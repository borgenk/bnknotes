//! Worker lanes: the threads that make the editor's storage calls, so the frame
//! thread never waits on storage or another process. A lane is a thread, a bounded
//! request queue, an answer queue and a core that serves one request at a time.
//!
//!   frame thread                         lane thread
//!   ------------                         -----------
//!   send(tag, request) --[requests]-->   recv, Call::begin(tag)
//!                                        core.serve(request)
//!   next_answer(pass)  <--[answers]---   send(answer), signal the wake
//!   poll wakes on the eventfd            Call::end, recv the next

#![allow(
    clippy::disallowed_methods,
    reason = "the lanes are where storage calls and blocking waits run"
)]

pub(crate) mod ai;
mod disk;
pub(crate) mod file;
pub(crate) mod image;
pub(crate) mod resolve;
pub(crate) mod search;
pub(crate) mod state;
pub(crate) mod vault;

use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::thread;
use std::time::{Duration, Instant};

use crate::platform::error::{Error, Result};
use crate::platform::ffi;

/// How long one call for a vault the user has left may run before its lane is
/// replaced. Replacing is safe at any moment, so this only decides how long a
/// switch waits behind storage that stopped answering.
pub(crate) const HELD_AFTER: Duration = Duration::from_secs(2);

/// Most retired threads one lane may have running. Each stands for a vault left
/// on storage that stopped answering; past this a switch waits for the lane.
const MAX_RETIRED: usize = 4;

/// Most answers taken from one lane in one pass of the frame loop, so a lane with a
/// long backlog cannot hold off input and painting.
const ANSWERS_PER_PASS: usize = 64;

/// The eventfd the lanes signal after each answer. The frame thread owns it and
/// polls it; each lane thread and AI job holds a duplicate to signal through.
pub(crate) struct Wake {
    fd: OwnedFd,
    /// Answers the lanes have queued and the frame thread has not taken. A lane
    /// counts an answer before it queues it, so the count is never below what is
    /// queued, and a pass that reads zero has nothing to take from any lane.
    queued: Arc<AtomicUsize>,
}

impl Wake {
    pub fn new() -> Result<Self> {
        Ok(Self {
            fd: ffi::eventfd()?,
            queued: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// The descriptor to poll.
    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// A duplicate for another thread to signal through. It stays valid however
    /// long that thread outlives this Wake.
    pub fn signal_fd(&self) -> Result<OwnedFd> {
        Ok(self.fd.try_clone()?)
    }

    pub fn signal(&self) {
        ffi::event_signal(self.fd.as_raw_fd());
    }

    /// Reset the count, so the poll stops reporting signals already acted on.
    pub fn drain(&self) {
        ffi::event_drain(self.fd.as_raw_fd());
    }
}

/// What a lane's thread runs: one request in, its answers out through out, in
/// order.
pub(crate) trait Core: Send + Sized + 'static {
    type Request: Send + 'static;
    type Answer: Send + 'static;

    /// Whether the thread parks in a poll over its inbox's ready fd, which the
    /// frame thread then signals after each request.
    const POLLS: bool = false;

    fn serve(&mut self, request: Self::Request, out: &Outbox<Self::Answer>);

    /// The thread's body: serve each request in order until the queue is closed and
    /// empty. A core that polls runs its own loop.
    fn run(mut self, inbox: Inbox<Self::Request>, out: Outbox<Self::Answer>) {
        while let Ok(Tagged { tag, request }) = inbox.queue.recv() {
            out.begin(tag);
            self.serve(request, &out);
            out.end();
            out.served();
        }
    }
}

/// A request and the vault generation it was made under.
struct Tagged<R> {
    tag: u64,
    request: R,
}

/// The lane thread's end of its request queue.
pub(crate) struct Inbox<R> {
    queue: Receiver<Tagged<R>>,
    /// Signaled by the frame thread after each request, for a core that polls.
    ready: Option<OwnedFd>,
}

/// What Inbox::next found.
pub(crate) enum Next<R> {
    Request {
        tag: u64,
        request: R,
    },
    Empty,
    /// The queue is closed and empty: the thread is done.
    Closed,
}

impl<R> Inbox<R> {
    /// The next request without waiting.
    pub fn next(&self) -> Next<R> {
        match self.queue.try_recv() {
            Ok(Tagged { tag, request }) => Next::Request { tag, request },
            Err(TryRecvError::Empty) => Next::Empty,
            Err(TryRecvError::Disconnected) => Next::Closed,
        }
    }

    /// The fd to poll for new requests, for a core that polls.
    pub fn ready_fd(&self) -> Option<RawFd> {
        self.ready.as_ref().map(AsRawFd::as_raw_fd)
    }

    /// Reset the ready count. Called before taking requests, so a request queued
    /// after the take fires the next poll.
    pub fn drain(&self) {
        if let Some(fd) = &self.ready {
            ffi::event_drain(fd.as_raw_fd());
        }
    }
}

/// The lane thread's end of the answer queue, and the call it publishes for the
/// frame thread's held check.
pub(crate) struct Outbox<A> {
    answers: SyncSender<A>,
    wake: OwnedFd,
    queued: Arc<AtomicUsize>,
    call: Arc<Call>,
    epoch: Instant,
}

impl<A> Outbox<A> {
    /// Queue answer and wake the frame loop. Waits while the answer queue is full,
    /// which holds the lane until the frame thread catches up.
    pub fn send(&self, answer: A) {
        self.queued.fetch_add(1, Ordering::SeqCst);
        // The answer queue closes only when the editor is exiting.
        if self.answers.send(answer).is_ok() {
            ffi::event_signal(self.wake.as_raw_fd());
        } else {
            self.queued.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Mark the thread as inside a call for work made under vault generation tag.
    pub fn begin(&self, tag: u64) {
        self.call.begin(tag, self.epoch);
    }

    pub fn end(&self) {
        self.call.end();
    }

    /// Count the request the thread took last as served to its end.
    pub fn served(&self) {
        self.call.served();
    }
}

/// What a look at a lane's thread found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    /// Nothing is queued on it or running.
    Idle,
    /// It has requests to serve, and no call made for a vault left behind has held
    /// it past the limit.
    Busy,
    /// Such a call held it, and the lane moved to a new thread.
    Replaced,
}

/// The call a lane thread is in, published for the frame thread's held check: the
/// tag of its request, and when the call began as nanoseconds after the lane's
/// epoch plus one. Zero is an idle thread.
#[derive(Default)]
struct Call {
    tag: AtomicU64,
    began: AtomicU64,
    /// The requests queued on the thread that it has not served to their end. The
    /// frame thread counts one before it queues it, so the count is never below
    /// what is left to serve.
    waiting: AtomicUsize,
}

impl Call {
    fn begin(&self, tag: u64, epoch: Instant) {
        let nanos = u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX - 1);
        self.tag.store(tag, Ordering::SeqCst);
        self.began.store(nanos + 1, Ordering::SeqCst);
    }

    fn end(&self) {
        self.began.store(0, Ordering::SeqCst);
    }

    fn served(&self) {
        let _ = self
            .waiting
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
    }

    /// Whether the call in progress was made under a generation older than current
    /// and has run HELD_AFTER. The start is read on both sides of the tag, so two
    /// calls are not mistaken for one long one.
    fn held(&self, epoch: Instant, now: Instant, current: u64) -> bool {
        let began = self.began.load(Ordering::SeqCst);
        let tag = self.tag.load(Ordering::SeqCst);
        if began == 0 || self.began.load(Ordering::SeqCst) != began || tag >= current {
            return false;
        }
        let start = epoch + Duration::from_nanos(began - 1);
        now.saturating_duration_since(start) >= HELD_AFTER
    }
}

/// Counts a lane's running threads, and lowers the count as the thread ends.
struct Live(Arc<AtomicUsize>);

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One lane as the frame thread holds it: the sending end of its thread's request
/// queue, the receiving end of the answer queue every thread of the lane shares,
/// and what it takes to start a thread again.
pub(crate) struct Lane<C: Core> {
    name: &'static str,
    capacity: usize,
    make: Box<dyn Fn() -> C>,
    requests: SyncSender<Tagged<C::Request>>,
    /// The current thread's ready fd, for a core that polls.
    ready: Option<OwnedFd>,
    answer_tx: SyncSender<C::Answer>,
    answers: Receiver<C::Answer>,
    /// A duplicate of the wake, cloned again for each thread started.
    wake: OwnedFd,
    queued: Arc<AtomicUsize>,
    call: Arc<Call>,
    /// The lane's running threads: the current one plus the retired ones still
    /// working through their backlog.
    threads: Arc<AtomicUsize>,
    epoch: Instant,
}

impl<C: Core> Lane<C> {
    /// Start the lane's thread, named name, with a request queue of capacity and an
    /// answer queue of answers. make builds the core, here and again for every
    /// thread a replacement starts, so a new thread starts with fresh state.
    pub fn start(
        name: &'static str,
        capacity: usize,
        answers: usize,
        wake: &Wake,
        make: impl Fn() -> C + 'static,
    ) -> Result<Self> {
        let (requests, queue) = mpsc::sync_channel(capacity);
        let (answer_tx, answers) = mpsc::sync_channel(answers);
        let mut lane = Self {
            name,
            capacity,
            make: Box::new(make),
            requests,
            ready: None,
            answer_tx,
            answers,
            wake: wake.signal_fd()?,
            queued: wake.queued.clone(),
            call: Arc::new(Call::default()),
            threads: Arc::new(AtomicUsize::new(0)),
            epoch: Instant::now(),
        };
        lane.ready = lane
            .spawn(queue, lane.call.clone())
            .map_err(|e| Error::msg(format!("could not start the {name} lane: {e}")))?;
        Ok(lane)
    }

    /// Start one thread serving queue, and return the frame side's copy of its
    /// ready fd when the core polls. The handle is dropped: a lane thread is never
    /// joined, and it ends when its queue is closed and empty.
    fn spawn(
        &self,
        queue: Receiver<Tagged<C::Request>>,
        call: Arc<Call>,
    ) -> Result<Option<OwnedFd>> {
        let core = (self.make)();
        let (ready, signal) = if C::POLLS {
            let ready = ffi::eventfd()?;
            let signal = ready.try_clone()?;
            (Some(ready), Some(signal))
        } else {
            (None, None)
        };
        let inbox = Inbox { queue, ready };
        let out = Outbox {
            answers: self.answer_tx.clone(),
            wake: self.wake.try_clone()?,
            queued: self.queued.clone(),
            call,
            epoch: self.epoch,
        };
        let threads = self.threads.clone();
        threads.fetch_add(1, Ordering::SeqCst);
        let live = Live(threads);
        thread::Builder::new()
            .name(self.name.to_string())
            .spawn(move || {
                let _live = live;
                core.run(inbox, out);
            })?;
        Ok(signal)
    }

    /// Queue request, made under vault generation tag. A full queue hands it back:
    /// it was not accepted, and nothing will answer it.
    pub fn send(&self, tag: u64, request: C::Request) -> std::result::Result<(), C::Request> {
        self.call.waiting.fetch_add(1, Ordering::SeqCst);
        self.requests
            .try_send(Tagged { tag, request })
            .map_err(|e| {
                self.call.served();
                match e {
                    TrySendError::Full(t) | TrySendError::Disconnected(t) => t.request,
                }
            })?;
        if let Some(ready) = &self.ready {
            ffi::event_signal(ready.as_raw_fd());
        }
        Ok(())
    }

    /// The next answer waiting, if any.
    pub fn try_answer(&self) -> Option<C::Answer> {
        self.answers.try_recv().ok()
    }

    /// Whether the current thread is inside a call made under a generation older
    /// than current that has run past the held limit by now.
    pub fn held(&self, now: Instant, current: u64) -> bool {
        self.call.held(self.epoch, now, current)
    }

    /// Look at the current thread: move the lane to a new one when a call made
    /// under a generation older than current has held it past the limit by now,
    /// and say otherwise whether it has requests left to serve.
    pub fn look(&mut self, now: Instant, current: u64) -> Look {
        if self.held(now, current) && self.replace() {
            return Look::Replaced;
        }
        match self.call.waiting.load(Ordering::SeqCst) {
            0 => Look::Idle,
            _ => Look::Busy,
        }
    }

    /// Move the lane onto a new thread and request queue. The old thread's queue is
    /// closed: it finishes what it was given, in order, and ends. False at the
    /// retired limit, or when no thread can be started.
    pub fn replace(&mut self) -> bool {
        if self.retired() >= MAX_RETIRED {
            return false;
        }
        let (requests, queue) = mpsc::sync_channel(self.capacity);
        let call = Arc::new(Call::default());
        let ready = match self.spawn(queue, call.clone()) {
            Ok(ready) => ready,
            Err(e) => {
                eprintln!("bnknotes: could not start a new {} thread: {e}", self.name);
                return false;
            }
        };
        self.requests = requests;
        self.call = call;
        // The old thread may be parked in its poll: wake it to find its queue closed.
        if let Some(old) = std::mem::replace(&mut self.ready, ready) {
            ffi::event_signal(old.as_raw_fd());
        }
        true
    }

    /// How many retired threads are still working through their backlog.
    pub fn retired(&self) -> usize {
        self.threads.load(Ordering::SeqCst).saturating_sub(1)
    }
}

impl<C: Core> Drop for Lane<C> {
    /// Close the request queue, and wake a thread parked in its poll to find it
    /// closed, so the thread ends once its backlog is done.
    fn drop(&mut self) {
        let (closed, _) = mpsc::sync_channel(0);
        drop(std::mem::replace(&mut self.requests, closed));
        if let Some(ready) = &self.ready {
            ffi::event_signal(ready.as_raw_fd());
        }
    }
}

/// Every lane, and the wake they share. Owned by the frame thread.
pub(crate) struct Lanes {
    wake: Wake,
    state: Lane<state::Core>,
    vault: vault::VaultLane,
    file: Lane<file::Core>,
    image: Lane<image::Core>,
    search: Lane<search::Core>,
    /// The query generation the search lane's scans read, stored by its desk.
    search_current: Arc<AtomicU64>,
    resolvers: resolve::Resolvers,
}

/// One answer taken by Lanes::next_answer, by the lane it came from.
pub(crate) enum Answer {
    State(state::Answer),
    Vault(vault::Event),
    File(file::Answer),
    Image(image::Answer),
    Search(search::Answer),
    Resolved(resolve::Resolved),
}

/// The answers taken in one pass of the frame loop, against the per-pass bounds.
#[derive(Default)]
pub(crate) struct Pass {
    state: usize,
    vault: usize,
    file: usize,
    image: usize,
    search: usize,
    resolved: usize,
    resignaled: bool,
}

impl Lanes {
    /// Start every lane. config_dir is where the state lane keeps the session, the
    /// config and the chip pictures; None keeps nothing.
    pub fn start(config_dir: Option<PathBuf>) -> Result<Self> {
        let wake = Wake::new()?;
        let state = Lane::start("state", state::QUEUE, ANSWERS_PER_PASS, &wake, move || {
            state::Core::new(config_dir.clone())
        })?;
        let vault = vault::VaultLane::start(&wake)?;
        let file = Lane::start("file", file::QUEUE, file::ANSWERS, &wake, || file::Core)?;
        let image = Lane::start("image", image::QUEUE, image::ANSWERS, &wake, || image::Core)?;
        let search_current = Arc::new(AtomicU64::new(0));
        let shared = search_current.clone();
        let search = Lane::start("search", search::QUEUE, search::ANSWERS, &wake, move || {
            search::Core::new(shared.clone())
        })?;
        let resolvers = resolve::Resolvers::new(&wake)?;
        Ok(Self {
            wake,
            state,
            vault,
            file,
            image,
            search,
            search_current,
            resolvers,
        })
    }

    /// The query generation the search lane reads, for its desk to store.
    pub fn search_generation(&self) -> Arc<AtomicU64> {
        self.search_current.clone()
    }

    pub fn wake(&self) -> &Wake {
        &self.wake
    }

    pub fn vault(&mut self) -> &mut vault::VaultLane {
        &mut self.vault
    }

    /// When the frame loop should look again for a vault lane held by a vault the
    /// user has left.
    pub fn vault_check_at(&self) -> Option<Instant> {
        self.vault.check_at()
    }

    /// Resolve path, which subject names, on a thread of its own.
    pub fn resolve(&mut self, subject: resolve::Subject, path: PathBuf) {
        self.resolvers.start(subject, path);
    }

    /// Whether any path is still being resolved.
    pub fn resolving(&self) -> bool {
        self.resolvers.pending()
    }

    /// Queue request on the state lane. A full queue hands it back unanswered.
    pub fn send_state(&self, request: state::Request) -> std::result::Result<(), state::Request> {
        self.state.send(state::TAG, request)
    }

    /// Queue request on the file lane, made under vault generation tag. A full
    /// queue hands it back unanswered.
    pub fn send_file(
        &self,
        tag: u64,
        request: file::Request,
    ) -> std::result::Result<(), file::Request> {
        self.file.send(tag, request)
    }

    /// Queue request on the image lane, made under vault generation tag. A full
    /// queue hands it back unanswered.
    pub fn send_image(
        &self,
        tag: u64,
        request: image::Request,
    ) -> std::result::Result<(), image::Request> {
        self.image.send(tag, request)
    }

    /// Queue request on the search lane, made under vault generation tag. A full
    /// queue hands it back unanswered.
    pub fn send_search(
        &self,
        tag: u64,
        request: search::Request,
    ) -> std::result::Result<(), search::Request> {
        self.search.send(tag, request)
    }

    /// Look at the search lane, moving it to a new thread when a call made under a
    /// vault generation older than current has held it past the limit. The new
    /// thread keeps no notes.
    pub fn look_search(&mut self, now: Instant, current: u64) -> Look {
        self.search.look(now, current)
    }

    /// Look at the image lane, moving it to a new thread when a call made under a
    /// vault generation older than current has held it past the limit.
    pub fn look_image(&mut self, now: Instant, current: u64) -> Look {
        self.image.look(now, current)
    }

    /// Look at the file lane, moving it to a new thread when a call made under a
    /// vault generation older than current has held it past the limit. The old
    /// thread finishes what it was given, and its answers still arrive.
    pub fn look_file(&mut self, now: Instant, current: u64) -> Look {
        self.file.look(now, current)
    }

    /// The next answer to apply this pass, taking the lanes in a fixed order. None
    /// when every lane is empty or at its bound for the pass; a lane stopped by its
    /// bound signals the wake once, to bring the loop back.
    pub fn next_answer(&mut self, pass: &mut Pass) -> Option<Answer> {
        if self.wake.queued.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let (wake, resignaled) = (&self.wake, &mut pass.resignaled);
        // The file lane goes first, so a save's own answer is applied before the
        // watch event the save caused.
        if let Some(answer) = bounded(
            || self.file.try_answer(),
            ANSWERS_PER_PASS,
            wake,
            &mut pass.file,
            resignaled,
        ) {
            return Some(Answer::File(answer));
        }
        if let Some(answer) = bounded(
            || self.state.try_answer(),
            ANSWERS_PER_PASS,
            wake,
            &mut pass.state,
            resignaled,
        ) {
            return Some(Answer::State(answer));
        }
        let resolvers = &mut self.resolvers;
        if let Some(answer) = bounded(
            || resolvers.try_answer(),
            ANSWERS_PER_PASS,
            wake,
            &mut pass.resolved,
            resignaled,
        ) {
            return Some(Answer::Resolved(answer));
        }
        while let Some(answer) = bounded(
            || self.vault.lane().try_answer(),
            vault::PER_PASS,
            wake,
            &mut pass.vault,
            resignaled,
        ) {
            if let Some(event) = self.vault.take(answer) {
                return Some(Answer::Vault(event));
            }
        }
        if let Some(answer) = bounded(
            || self.image.try_answer(),
            ANSWERS_PER_PASS,
            wake,
            &mut pass.image,
            resignaled,
        ) {
            return Some(Answer::Image(answer));
        }
        bounded(
            || self.search.try_answer(),
            search::PER_PASS,
            wake,
            &mut pass.search,
            resignaled,
        )
        .map(Answer::Search)
    }
}

/// One answer from take while taken is under bound. At the bound the wake is
/// signaled, once per pass, since the queue may still hold answers.
fn bounded<A>(
    take: impl FnOnce() -> Option<A>,
    bound: usize,
    wake: &Wake,
    taken: &mut usize,
    resignaled: &mut bool,
) -> Option<A> {
    if *taken >= bound {
        if !*resignaled {
            *resignaled = true;
            wake.signal();
        }
        return None;
    }
    let answer = take()?;
    wake.queued.fetch_sub(1, Ordering::SeqCst);
    *taken += 1;
    Some(answer)
}

/// An outbox for a test that drives a core on its own thread, and the receiving end
/// of its answers.
#[cfg(test)]
pub(crate) fn test_outbox<A>(capacity: usize) -> (Outbox<A>, Receiver<A>, Wake) {
    let wake = Wake::new().expect("wake");
    let (answers, receiver) = mpsc::sync_channel(capacity);
    let out = Outbox {
        answers,
        wake: wake.signal_fd().expect("a duplicate of the wake"),
        queued: wake.queued.clone(),
        call: Arc::new(Call::default()),
        epoch: Instant::now(),
    };
    (out, receiver, wake)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use crate::lane::*;
    use crate::platform::ffi::PollSet;

    /// A core that answers each request with its id, after taking the request's gate
    /// if it carries one. A test that holds the gate holds the lane inside a call.
    struct Gated;

    struct Req {
        id: u32,
        gate: Option<Arc<Mutex<()>>>,
        /// Set as the call begins, before the gate is taken.
        began: Arc<AtomicBool>,
    }

    impl Core for Gated {
        type Request = Req;
        type Answer = u32;

        fn serve(&mut self, request: Req, out: &Outbox<u32>) {
            request.began.store(true, Ordering::SeqCst);
            let _held = request.gate.as_ref().map(|g| g.lock());
            out.send(request.id);
        }
    }

    fn lane(wake: &Wake) -> Lane<Gated> {
        Lane::start("test", 8, 64, wake, || Gated).expect("start the lane")
    }

    fn gated(id: u32, gate: &Arc<Mutex<()>>) -> Req {
        Req {
            id,
            gate: Some(gate.clone()),
            began: Arc::default(),
        }
    }

    fn free(id: u32) -> Req {
        Req {
            id,
            gate: None,
            began: Arc::default(),
        }
    }

    /// Wait until cond holds, failing after 10 s. The deadline bounds a failure; it
    /// does not pace the test.
    fn until(what: &str, mut cond: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::yield_now();
        }
    }

    /// The next answer, parked on the wake as the frame loop parks.
    fn next(lane: &Lane<Gated>, wake: &Wake) -> u32 {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut poll = PollSet::new();
        loop {
            if let Some(answer) = lane.try_answer() {
                return answer;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "no answer within 10 s");
            poll.clear();
            poll.add(wake.fd());
            poll.wait(Some(left)).expect("poll the wake");
            wake.drain();
        }
    }

    /// Send request and wait until the current thread is inside its call.
    fn hold(lane: &Lane<Gated>, tag: u64, request: Req) {
        assert!(lane.send(tag, request).is_ok(), "queued");
        let far = Instant::now() + Duration::from_secs(3600);
        until("the call to begin", || lane.held(far, tag + 1));
    }

    #[test]
    fn a_replaced_lane_serves_new_requests_while_the_old_thread_is_held() {
        let wake = Wake::new().expect("wake");
        let mut lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        assert!(lane.replace(), "a held lane under the limit is replaced");
        assert!(lane.send(2, free(2)).is_ok());
        assert_eq!(
            next(&lane, &wake),
            2,
            "the new thread answers past the held call"
        );
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
    }

    #[test]
    fn a_held_calls_answer_arrives_once_after_release() {
        let wake = Wake::new().expect("wake");
        let mut lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        assert!(lane.replace());
        assert_eq!(
            lane.try_answer(),
            None,
            "nothing answers while the call is held"
        );
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
        until("the retired thread to end", || lane.retired() == 0);
        assert_eq!(lane.try_answer(), None, "the held call answers once");
    }

    #[test]
    fn a_retired_thread_finishes_its_backlog_in_order_and_ends() {
        let wake = Wake::new().expect("wake");
        let mut lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        for id in 2..=5 {
            assert!(lane.send(1, free(id)).is_ok());
        }
        assert!(lane.replace());
        assert_eq!(lane.retired(), 1);
        drop(held);
        let answers: Vec<u32> = (0..5).map(|_| next(&lane, &wake)).collect();
        assert_eq!(answers, [1, 2, 3, 4, 5]);
        until("the retired thread to end", || lane.retired() == 0);
    }

    #[test]
    fn a_busy_lane_under_the_limit_is_not_replaced() {
        let wake = Wake::new().expect("wake");
        let lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        assert!(
            !lane.held(Instant::now(), 2),
            "a call just begun is busy, not held"
        );
        assert!(
            lane.held(Instant::now() + HELD_AFTER, 2),
            "held once it has run 2 s"
        );
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
        until("the call to end", || {
            !lane.held(Instant::now() + HELD_AFTER, 2)
        });
    }

    #[test]
    fn a_look_finds_work_queued_behind_a_call_and_the_call_that_then_holds() {
        let wake = Wake::new().expect("wake");
        let mut lane = lane(&wake);
        assert_eq!(lane.look(Instant::now(), 2), Look::Idle);
        // Two requests made for the vault left: the second is queued behind the
        // first at the look, and is the one that holds the thread after it.
        let (first, second) = (Arc::new(Mutex::new(())), Arc::new(Mutex::new(())));
        let held_first = first.lock().expect("hold the first gate");
        let held_second = second.lock().expect("hold the second gate");
        hold(&lane, 1, gated(1, &first));
        let queued = gated(2, &second);
        let second_began = queued.began.clone();
        assert!(lane.send(1, queued).is_ok());
        assert_eq!(lane.look(Instant::now(), 2), Look::Busy);
        drop(held_first);
        assert_eq!(next(&lane, &wake), 1);
        assert_eq!(
            lane.look(Instant::now(), 2),
            Look::Busy,
            "the queued call is still to be served"
        );
        // The first call answers before it ends, so a held check can still see the
        // first call.
        until("the second call to begin", || {
            second_began.load(Ordering::SeqCst)
        });
        assert_eq!(lane.look(Instant::now() + HELD_AFTER, 2), Look::Replaced);
        assert_eq!(
            lane.look(Instant::now(), 2),
            Look::Idle,
            "the new thread has nothing"
        );
        drop(held_second);
        assert_eq!(next(&lane, &wake), 2);
        until("the retired thread to end", || lane.retired() == 0);
    }

    #[test]
    fn a_request_the_queue_refuses_is_not_counted_as_work() {
        let wake = Wake::new().expect("wake");
        let mut lane = Lane::start("test", 1, 64, &wake, || Gated).expect("start");
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        assert!(lane.send(1, free(2)).is_ok());
        assert!(lane.send(1, free(3)).is_err(), "the queue is full");
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
        assert_eq!(next(&lane, &wake), 2);
        until("the thread to count both served", || {
            lane.look(Instant::now(), 1) == Look::Idle
        });
    }

    #[test]
    fn a_call_for_the_open_vault_is_never_replaced() {
        let wake = Wake::new().expect("wake");
        let lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 3, gated(1, &gate));
        let hour = Instant::now() + Duration::from_secs(3600);
        assert!(
            !lane.held(hour, 3),
            "a call for the vault in use is never held"
        );
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
    }

    #[test]
    fn no_more_than_four_threads_are_retired() {
        let wake = Wake::new().expect("wake");
        let mut lane = lane(&wake);
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        for tag in 1..=4 {
            hold(&lane, tag, gated(tag as u32, &gate));
            assert!(lane.replace(), "retired thread {tag} is under the limit");
        }
        hold(&lane, 5, gated(5, &gate));
        assert!(!lane.replace(), "a fifth retired thread is refused");
        assert_eq!(lane.retired(), 4);
        drop(held);
        let mut answers: Vec<u32> = (0..5).map(|_| next(&lane, &wake)).collect();
        answers.sort_unstable();
        assert_eq!(answers, [1, 2, 3, 4, 5]);
        until("the retired threads to end", || lane.retired() == 0);
    }

    #[test]
    fn a_full_queue_hands_the_request_back() {
        let wake = Wake::new().expect("wake");
        let lane = Lane::start("test", 1, 64, &wake, || Gated).expect("start");
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        hold(&lane, 1, gated(1, &gate));
        assert!(lane.send(1, free(2)).is_ok(), "one waits in the queue");
        let refused = lane.send(1, free(3)).expect_err("the queue is full");
        assert_eq!(refused.id, 3);
        drop(held);
        assert_eq!(next(&lane, &wake), 1);
        assert_eq!(next(&lane, &wake), 2);
    }

    #[test]
    fn every_queued_answer_is_taken_and_the_count_returns_to_zero() {
        let mut lanes = Lanes::start(None).expect("start the lanes");
        assert!(lanes.next_answer(&mut Pass::default()).is_none());
        for _ in 0..3 {
            let clear = state::Request::ClearIcon {
                vault: PathBuf::from("/home/user/notes"),
                source: PathBuf::from("/home/user/icon.png"),
            };
            assert!(lanes.send_state(clear).is_ok());
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut poll = PollSet::new();
        let mut taken = 0;
        loop {
            let mut pass = Pass::default();
            while lanes.next_answer(&mut pass).is_some() {
                taken += 1;
            }
            if taken == 3 {
                break;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "{taken} of 3 answers taken");
            poll.clear();
            poll.add(lanes.wake().fd());
            poll.wait(Some(left)).expect("poll the wake");
            lanes.wake().drain();
        }
        assert_eq!(lanes.wake.queued.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_pass_stops_at_its_bound_and_signals_the_wake() {
        let wake = Wake::new().expect("wake");
        let mut lane =
            Lane::start("test", 8, 2 * ANSWERS_PER_PASS, &wake, || Gated).expect("start");
        // Tagged past the held check, so only the gated call below reads as held.
        for id in 0..ANSWERS_PER_PASS as u32 {
            until("room in the queue", || {
                lane.send(u64::MAX, free(id)).is_ok()
            });
        }
        // The last sends can leave the queue full, and hold needs room for the gated call.
        until("the queue to empty", || {
            lane.look(Instant::now(), 2) == Look::Idle
        });
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().expect("hold the gate");
        // Inside the gated call, every answer before it is queued.
        hold(&lane, 1, gated(u32::MAX, &gate));
        wake.drain();
        let (mut taken, mut resignaled) = (0, false);
        let mut answers = 0;
        while bounded(
            || lane.try_answer(),
            ANSWERS_PER_PASS,
            &wake,
            &mut taken,
            &mut resignaled,
        )
        .is_some()
        {
            answers += 1;
        }
        assert_eq!(answers, ANSWERS_PER_PASS);
        let mut poll = PollSet::new();
        let slot = poll.add(wake.fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(
            poll.readable(slot),
            "the loop comes straight back for the rest"
        );
        drop(held);
        assert_eq!(next(&lane, &wake), u32::MAX);
    }
}
