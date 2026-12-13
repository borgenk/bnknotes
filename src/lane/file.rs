//! The file lane: note reads, writes and checks, one request at a time. On the
//! frame side each document holds what it wants and has in flight, and FileDesk
//! sends it within its caps and routes each answer back.

use std::io::{ErrorKind, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::file::{self, DiskSnapshot, FileFormat};
use crate::lane::vault::Moved;
use crate::lane::{HELD_AFTER, Outbox};
use crate::pane::{DocId, EditorPane, PaneGroup};
use crate::platform::error::{Error, Result};
use crate::platform::ffi::O_NONBLOCK;
use crate::rope::Rope;

/// The largest note the editor opens. A bigger file is refused by its size before
/// a byte of it is read.
pub(crate) const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Requests the lane's queue holds. The desk keeps at most MAX_OUTSTANDING in
/// flight, which leaves the rest for one-shot work.
pub(crate) const QUEUE: usize = 64;

/// Answers the lane may queue before it waits for the frame thread.
pub(crate) const ANSWERS: usize = 64;

/// Most requests the desk keeps in flight.
const MAX_OUTSTANDING: usize = 32;

/// Most loads the desk keeps in flight, so the note the user is waiting for is
/// never queued behind every restored tab.
const MAX_LOADS: usize = 4;

const _: () = assert!(MAX_OUTSTANDING < QUEUE, "room for one-shot requests");

/// A note's text as read, with what it takes to write it back.
#[derive(Debug)]
pub(crate) struct Loaded {
    pub text: String,
    pub format: FileFormat,
    /// The file's identity as read. None for a note that does not exist yet, which
    /// opens empty and is made by its first save.
    pub disk: Option<DiskSnapshot>,
}

/// A save as the lane runs it: the text as it was when the job was cut, and the
/// identity the file must still have.
pub(crate) struct SaveJob {
    pub doc: DocId,
    pub ticket: u32,
    pub path: PathBuf,
    pub text: Rope,
    pub format: FileFormat,
    /// The identity the buffer last agreed with. A file found with another one was
    /// written by someone else, and is left alone. A missing file is written.
    pub expect: Option<DiskSnapshot>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum SaveOutcome {
    /// The text is on disk, and the file has this identity now.
    Written(DiskSnapshot),
    /// The file changed since the buffer agreed with it, to this identity. Nothing
    /// was written.
    Conflict(DiskSnapshot),
    Failed(String),
}

/// What a check of an open note found.
#[derive(Debug)]
pub(crate) enum Seen {
    /// The file has the identity the request named.
    Same,
    /// The file has another identity. Its text is read when the request said the
    /// buffer was clean, so a reload costs one round trip.
    Changed {
        disk: DiskSnapshot,
        text: Option<std::result::Result<Loaded, String>>,
    },
    Deleted,
}

pub(crate) enum Request {
    Load {
        doc: DocId,
        ticket: u32,
        path: PathBuf,
    },
    Save(SaveJob),
    Check {
        doc: DocId,
        ticket: u32,
        path: PathBuf,
        known: Option<DiskSnapshot>,
        clean: bool,
    },
    Follow {
        doc: DocId,
        ticket: u32,
        from: PathBuf,
        to: PathBuf,
        known: DiskSnapshot,
    },
}

#[derive(Debug)]
pub(crate) enum Answer {
    Loaded {
        doc: DocId,
        ticket: u32,
        result: std::result::Result<Loaded, String>,
    },
    Saved {
        doc: DocId,
        ticket: u32,
        outcome: SaveOutcome,
    },
    Checked {
        doc: DocId,
        ticket: u32,
        seen: Seen,
    },
    /// Whether the file at the move's end is the one the document tracks.
    Followed {
        doc: DocId,
        ticket: u32,
        same_file: bool,
    },
}

impl Request {
    /// The request in flight, as the desk counts it.
    fn sent(&self) -> Sent {
        let (doc, ticket, load) = match self {
            Request::Load { doc, ticket, .. } => (*doc, *ticket, true),
            Request::Save(job) => (job.doc, job.ticket, false),
            Request::Check { doc, ticket, .. } | Request::Follow { doc, ticket, .. } => {
                (*doc, *ticket, false)
            }
        };
        Sent { doc, ticket, load }
    }
}

impl Answer {
    pub fn doc(&self) -> DocId {
        match self {
            Answer::Loaded { doc, .. }
            | Answer::Saved { doc, .. }
            | Answer::Checked { doc, .. }
            | Answer::Followed { doc, .. } => *doc,
        }
    }

    fn ticket(&self) -> u32 {
        match self {
            Answer::Loaded { ticket, .. }
            | Answer::Saved { ticket, .. }
            | Answer::Checked { ticket, .. }
            | Answer::Followed { ticket, .. } => *ticket,
        }
    }
}

/// Serve request with the lane's work, as the lane thread does.
pub(crate) fn serve(request: Request) -> Answer {
    match request {
        Request::Load { doc, ticket, path } => Answer::Loaded {
            doc,
            ticket,
            result: load(&path),
        },
        Request::Save(job) => Answer::Saved {
            doc: job.doc,
            ticket: job.ticket,
            outcome: save(&job),
        },
        Request::Check {
            doc,
            ticket,
            path,
            known,
            clean,
        } => Answer::Checked {
            doc,
            ticket,
            seen: check(&path, known, clean),
        },
        Request::Follow {
            doc,
            ticket,
            from,
            to,
            known,
        } => Answer::Followed {
            doc,
            ticket,
            same_file: follow(&from, &to, &known),
        },
    }
}

/// The lane's core. The file lane keeps nothing between requests.
pub(crate) struct Core;

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        out.send(serve(request));
    }
}

/// Read the note at path. A path with no file opens empty, so a note named before
/// it exists can be written by its first save. Anything that is not a regular file
/// is refused.
pub(crate) fn load(path: &Path) -> std::result::Result<Loaded, String> {
    read(path).map_err(|e| e.to_string())
}

fn read(path: &Path) -> Result<Loaded> {
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(path);
    let mut f = match opened {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Ok(Loaded {
                text: String::new(),
                format: FileFormat::default(),
                disk: None,
            });
        }
        Err(e) => return Err(e.into()),
    };
    let meta = f.metadata()?;
    if !meta.is_file() {
        return Err(Error::msg("not a regular file"));
    }
    let too_big = || {
        Error::msg(format!(
            "the file is larger than {} MiB",
            MAX_FILE_BYTES / (1024 * 1024)
        ))
    };
    if meta.len() > MAX_FILE_BYTES {
        return Err(too_big());
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    (&mut f).take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_big());
    }
    let (text, format) = file::decode(&bytes)?;
    Ok(Loaded {
        text,
        format,
        disk: Some(DiskSnapshot::from_metadata(&meta)),
    })
}

/// Write job's text, atomically and in the file's own format. The file's identity
/// is checked here, right before the write, so a change made after the job was cut
/// is still caught and the other writer's bytes are left alone.
pub(crate) fn save(job: &SaveJob) -> SaveOutcome {
    if let Some(current) = DiskSnapshot::of(&job.path)
        && Some(current) != job.expect
    {
        return SaveOutcome::Conflict(current);
    }
    let bytes = file::encode(&job.text.to_string(), &job.format);
    match file::save_atomic(&job.path, &bytes) {
        Ok(disk) => SaveOutcome::Written(disk),
        Err(e) => SaveOutcome::Failed(e.to_string()),
    }
}

/// Compare the file at path with known, the identity the buffer last agreed with.
/// clean says the buffer had no edits when the check was asked for, and then a
/// changed file's text comes back with the answer.
pub(crate) fn check(path: &Path, known: Option<DiskSnapshot>, clean: bool) -> Seen {
    let current = DiskSnapshot::of(path);
    if current == known {
        return Seen::Same;
    }
    match current {
        None => Seen::Deleted,
        Some(disk) => Seen::Changed {
            disk,
            text: clean.then(|| load(path)),
        },
    }
}

/// Whether a move from from to to carried the file known: nothing is left at from,
/// and the file at to is the same one (same device and inode). A stale event, or
/// another file taking the name, moves nothing.
pub(crate) fn follow(from: &Path, to: &Path, known: &DiskSnapshot) -> bool {
    std::fs::symlink_metadata(from).is_err()
        && DiskSnapshot::of(to).is_some_and(|s| s.same_file(known))
}

/// A document that left its tab strip with a save wanted or in flight. It is held
/// here until the save answers: a write lets it go, and a conflict or a failure
/// brings it back as a tab in pane.
pub(crate) struct Departing {
    pub doc: EditorPane,
    pub pane: usize,
}

/// What an answer did to its document, for the window to act on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Settled {
    /// The document looks different: its text arrived or was reloaded, a conflict
    /// was raised, a write cleared its dot.
    pub changed: bool,
    /// It follows its file to a new path.
    pub moved: bool,
    /// Its edits are at risk: a save found a conflict or failed, or a check found
    /// the file changed under them.
    pub at_risk: bool,
    /// A departing document came back as a tab.
    pub returned: bool,
}

impl Settled {
    pub fn merge(&mut self, other: Settled) {
        self.changed |= other.changed;
        self.moved |= other.moved;
        self.at_risk |= other.at_risk;
        self.returned |= other.returned;
    }
}

/// The frame side of the file lane: the requests in flight on its thread, and the
/// documents that left their tabs with a save. The rules for "at most one" live on
/// each document; the desk caps the total and picks the order.
#[derive(Default)]
pub(crate) struct FileDesk {
    counts: Counts,
    departing: Vec<Departing>,
    /// The vault generation, counted by switches. Every request carries the one it
    /// was made for, so a call for a vault the window has left is known when it
    /// holds the lane.
    vault: u64,
    /// When to look next whether a call made for a vault left behind holds the
    /// lane. Set at a switch and when a request for such a vault goes out, and
    /// kept while requests are in flight.
    held_check: Option<Instant>,
}

/// What a document has for the lane of one kind, cut and marked in flight.
type Take = fn(&mut EditorPane) -> Option<Request>;

/// Hands a request made under a vault generation to the lane, or back when its
/// queue has no room.
pub(crate) type ToLane<'a> = dyn FnMut(u64, Request) -> std::result::Result<(), Request> + 'a;

/// One request in flight on the lane's current thread.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Sent {
    doc: DocId,
    ticket: u32,
    load: bool,
}

/// The requests in flight on the lane's current thread, at most MAX_OUTSTANDING.
/// An answer takes its own entry out. Those of a retired thread are dropped when
/// it is replaced.
#[derive(Default)]
struct Counts {
    sent: Vec<Sent>,
}

impl Counts {
    /// Send what take cuts from doc, under the vault generation tag. False once
    /// nothing more goes out this pass: the cap is reached, or the queue had no
    /// room.
    fn offer(&mut self, doc: &mut EditorPane, take: Take, tag: u64, send: &mut ToLane) -> bool {
        if self.sent.len() >= MAX_OUTSTANDING {
            return false;
        }
        let Some(request) = take(doc) else {
            return true;
        };
        let sent = request.sent();
        match send(tag, request) {
            Ok(()) => {
                self.sent.push(sent);
                true
            }
            Err(request) => {
                doc.refused(request);
                false
            }
        }
    }

    fn answered(&mut self, doc: DocId, ticket: u32) {
        if let Some(k) = self
            .sent
            .iter()
            .position(|s| s.doc == doc && s.ticket == ticket)
        {
            self.sent.swap_remove(k);
        }
    }

    fn loads_full(&self) -> bool {
        self.sent.iter().filter(|s| s.load).count() >= MAX_LOADS
    }
}

impl FileDesk {
    /// The vault changed at now: the requests made for the one left may hold the
    /// lane, and are looked at once HELD_AFTER has run.
    pub fn switched(&mut self, now: Instant) {
        self.vault = self.vault.wrapping_add(1);
        self.held_check = Some(now + HELD_AFTER);
    }

    /// When the frame loop should call check_due next.
    pub fn check_at(&self) -> Option<Instant> {
        self.held_check
    }

    /// When due, look for a call that holds the lane for a vault the window has
    /// left; replace moves the lane to a new thread when one has, and says whether
    /// it did.
    pub fn check_held(
        &mut self,
        now: Instant,
        groups: &mut [PaneGroup],
        replace: &mut dyn FnMut(u64) -> bool,
    ) {
        if self.check_due(now) && replace(self.vault) {
            self.replaced(groups);
        }
    }

    /// Whether to look now whether the lane is held. The look repeats every
    /// HELD_AFTER while requests are in flight.
    fn check_due(&mut self, now: Instant) -> bool {
        if !self.held_check.is_some_and(|at| now >= at) {
            return false;
        }
        self.held_check = (!self.counts.sent.is_empty()).then_some(now + HELD_AFTER);
        true
    }

    /// The lane moved to a new thread, the old one held by a call for a vault the
    /// window has left. What was in flight stays with the old thread, which still
    /// answers it, and the open documents ask for their reads again on the new one.
    fn replaced(&mut self, groups: &mut [PaneGroup]) {
        self.counts.sent.clear();
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
            doc.resend_reads();
        }
    }

    /// Ask the documents held for their saves to follow the moves made outside
    /// the editor.
    pub fn want_follows(&mut self, moves: &[Moved]) {
        for departing in &mut self.departing {
            departing.doc.want_follow(moves);
        }
    }

    /// Take the documents of group, which a vault switch replaces in pane: those
    /// with a save wanted or in flight are held until it answers, and the rest go.
    /// Called before switched, while the vault is still the one being left.
    pub fn leave(&mut self, group: PaneGroup, pane: usize) {
        for doc in group.into_docs().filter(EditorPane::saving) {
            self.depart(doc, pane);
        }
    }

    /// Hold doc, which left a tab of pane with a save wanted or in flight. Its
    /// requests carry the vault it left from now on.
    pub fn depart(&mut self, mut doc: EditorPane, pane: usize) {
        doc.leave_vault(self.vault);
        self.departing.push(Departing { doc, pane });
    }

    /// The documents held for their saves.
    pub fn departing(&self) -> impl Iterator<Item = &EditorPane> {
        self.departing.iter().map(|d| &d.doc)
    }

    /// How many documents, open or departing, have a save wanted or in flight.
    pub fn saving(&self, groups: &[PaneGroup]) -> usize {
        groups
            .iter()
            .flat_map(PaneGroup::docs)
            .chain(self.departing())
            .filter(|d| d.saving())
            .count()
    }

    /// Send what the documents want, within the caps: the open vault's saves,
    /// follows, checks and loads, the focused pane's active tab first, then the
    /// work of documents from a vault left behind.
    pub fn pump(
        &mut self,
        groups: &mut [PaneGroup],
        focused: usize,
        now: Instant,
        send: &mut ToLane,
    ) {
        let Self {
            counts,
            departing,
            vault,
            held_check,
        } = self;
        let vault = *vault;
        let takes: [Take; 3] = [
            EditorPane::take_save,
            EditorPane::take_follow,
            EditorPane::take_check,
        ];
        for take in takes {
            let docs = groups
                .iter_mut()
                .flat_map(PaneGroup::docs_mut)
                .chain(departing.iter_mut().map(|d| &mut d.doc))
                .filter(|doc| doc.vault_tag(vault) == vault);
            for doc in docs {
                if !counts.offer(doc, take, vault, send) {
                    return;
                }
            }
        }
        let other = usize::from(focused == 0);
        for g in [focused, other] {
            if counts.loads_full() {
                break;
            }
            if let Some(doc) = groups.get_mut(g).and_then(PaneGroup::shown_doc_mut)
                && doc.vault_tag(vault) == vault
                && !counts.offer(doc, EditorPane::take_load, vault, send)
            {
                return;
            }
        }
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
            if counts.loads_full() {
                break;
            }
            if doc.vault_tag(vault) == vault
                && !counts.offer(doc, EditorPane::take_load, vault, send)
            {
                return;
            }
        }
        // A document back from a vault left behind keeps that vault's tag; a reload
        // it asks for is its only read, within the load cap.
        let takes: [(Take, bool); 4] = [
            (EditorPane::take_save, false),
            (EditorPane::take_follow, false),
            (EditorPane::take_check, false),
            (EditorPane::take_load, true),
        ];
        for (take, load) in takes {
            let docs = groups
                .iter_mut()
                .flat_map(PaneGroup::docs_mut)
                .chain(departing.iter_mut().map(|d| &mut d.doc));
            for doc in docs {
                let tag = doc.vault_tag(vault);
                if tag == vault {
                    continue;
                }
                if load && counts.loads_full() {
                    break;
                }
                let before = counts.sent.len();
                if !counts.offer(doc, take, tag, send) {
                    return;
                }
                if counts.sent.len() > before {
                    held_check.get_or_insert(now + HELD_AFTER);
                }
            }
        }
    }

    /// Apply answer to its document, wherever it is now. An answer for a document
    /// that is gone, or that a newer request replaced, changes nothing. A departing
    /// document at risk comes back as the last tab of its pane.
    pub fn answer(&mut self, answer: Answer, groups: &mut [PaneGroup], shown: usize) -> Settled {
        let id = answer.doc();
        self.counts.answered(id, answer.ticket());
        if let Some(doc) = groups.iter_mut().find_map(|g| g.doc_by_id_mut(id)) {
            return doc.finish(answer);
        }
        let Some(k) = self.departing.iter().position(|d| d.doc.id == id) else {
            return Settled::default();
        };
        let Some(departing) = self.departing.get_mut(k) else {
            return Settled::default();
        };
        let mut settled = departing.doc.finish(answer);
        let saving = departing.doc.saving();
        if departing.doc.at_risk().is_some() && (settled.at_risk || !saving) {
            let Departing { doc, pane } = self.departing.remove(k);
            let last = shown.min(groups.len()).saturating_sub(1);
            if let Some(group) = groups.get_mut(pane.min(last)) {
                group.push_behind(doc);
                settled.returned = true;
            }
        } else if !saving {
            self.departing.remove(k);
        }
        settled
    }

    /// Whether every request the desk sent on the lane's current thread has been
    /// answered.
    #[cfg(test)]
    pub fn idle(&self) -> bool {
        self.counts.sent.is_empty()
    }

    /// Pump and answer inline, the lane's work run on this thread, until the
    /// documents want nothing more.
    #[cfg(test)]
    pub fn serve_inline(&mut self, groups: &mut [PaneGroup], focused: usize) -> Settled {
        let mut settled = Settled::default();
        loop {
            let mut sent = Vec::new();
            self.pump(groups, focused, Instant::now(), &mut |_, request| {
                sent.push(request);
                Ok(())
            });
            if sent.is_empty() {
                return settled;
            }
            for request in sent {
                settled.merge(self.answer(serve(request), groups, groups.len()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;

    use crate::confirm::{Subject, save_and_ask};
    use crate::lane::file::*;
    use crate::pane::{AtRisk, Closing, DiskConflict, PendingView, restore_group};
    use crate::store::PaneSession;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bnknotes-file-lane-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn something_that_is_not_a_file_is_refused() {
        let dir = temp_dir("not-a-file");
        let socket = dir.join("x.md");
        let _listener = UnixListener::bind(&socket).unwrap();
        assert!(load(&socket).is_err(), "a socket named like a note");
        let fifo = dir.join("y.md");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: c is a valid NUL-terminated path.
        assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0);
        // With no writer, a blocking open would never return.
        let err = load(&fifo).unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        std::fs::create_dir(dir.join("z.md")).unwrap();
        assert!(
            load(&dir.join("z.md")).is_err(),
            "a folder named like a note"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    unsafe extern "C" {
        fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
    }

    #[test]
    fn a_missing_note_loads_empty_and_a_large_one_is_refused() {
        let dir = temp_dir("load");
        let missing = load(&dir.join("new.md")).unwrap();
        assert_eq!((missing.text.as_str(), missing.disk), ("", None));
        let big = dir.join("big.md");
        let f = std::fs::File::create(&big).unwrap();
        f.set_len(MAX_FILE_BYTES + 1).unwrap();
        assert!(load(&big).unwrap_err().contains("larger than"));
        std::fs::write(dir.join("crlf.md"), "a\r\nb\r\n").unwrap();
        let crlf = load(&dir.join("crlf.md")).unwrap();
        assert_eq!(crlf.text, "a\nb\n");
        assert_eq!(crlf.disk, DiskSnapshot::of(&dir.join("crlf.md")));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_guard_runs_right_before_the_write() {
        let dir = temp_dir("guard");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let job = SaveJob {
            doc: DocId::from_raw(0),
            ticket: 1,
            path: path.clone(),
            text: Rope::from_str("mine\n"),
            format: FileFormat::default(),
            expect: DiskSnapshot::of(&path),
        };
        // Another writer replaces the note after the job was cut.
        std::fs::write(dir.join("tmp"), "theirs, longer\n").unwrap();
        std::fs::rename(dir.join("tmp"), &path).unwrap();
        let now = DiskSnapshot::of(&path).unwrap();
        assert_eq!(save(&job), SaveOutcome::Conflict(now));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
        // A job that expects what is there writes, and names the new identity.
        let job = SaveJob {
            expect: Some(now),
            ..job
        };
        let SaveOutcome::Written(after) = save(&job) else {
            panic!("written");
        };
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
        assert_eq!(Some(after), DiskSnapshot::of(&path));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_check_reads_the_text_only_for_a_clean_buffer() {
        let dir = temp_dir("check");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let known = DiskSnapshot::of(&path);
        assert!(matches!(check(&path, known, true), Seen::Same));
        std::fs::write(&path, "v2, longer\n").unwrap();
        let Seen::Changed {
            text: Some(Ok(loaded)),
            ..
        } = check(&path, known, true)
        else {
            panic!("changed, with its text");
        };
        assert_eq!(loaded.text, "v2, longer\n");
        assert!(matches!(
            check(&path, known, false),
            Seen::Changed { text: None, .. }
        ));
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(check(&path, known, true), Seen::Deleted));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_follow_needs_the_same_file_at_the_end_and_nothing_at_the_start() {
        let dir = temp_dir("follow");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        std::fs::write(&a, "x\n").unwrap();
        let known = DiskSnapshot::of(&a).unwrap();
        assert!(!follow(&a, &b, &known), "nothing moved yet");
        std::fs::rename(&a, &b).unwrap();
        assert!(follow(&a, &b, &known));
        // Another file taking the old name holds the tab where it is.
        std::fs::write(&a, "new\n").unwrap();
        assert!(!follow(&a, &b, &known));
        std::fs::remove_file(&a).unwrap();
        // Another file at the end is not this one.
        std::fs::remove_file(&b).unwrap();
        std::fs::write(&b, "other\n").unwrap();
        assert!(!follow(&a, &b, &known));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Pump once and hand back what went out, unanswered.
    fn pump(desk: &mut FileDesk, groups: &mut [PaneGroup]) -> Vec<Request> {
        let mut sent = Vec::new();
        desk.pump(groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        sent
    }

    /// Two panes, the first with the note at path open and loaded.
    fn open(path: &Path) -> [PaneGroup; 2] {
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(path);
        groups
    }

    #[test]
    fn a_saves_own_event_raises_no_conflict_in_either_order() {
        for check_answers_first in [true, false] {
            let dir = temp_dir(&format!("own-event-{check_answers_first}"));
            let path = dir.join("n.md");
            std::fs::write(&path, "v1\n").unwrap();
            let mut groups = open(&path);
            groups[0].active_doc_mut().text.insert_str("mine ");
            let mut desk = FileDesk::default();
            // A watch event asks for a check, then the autosave asks for a save.
            groups[0].want_checks();
            let check = pump(&mut desk, &mut groups);
            groups[0].want_saves();
            let save = pump(&mut desk, &mut groups);
            assert_eq!((check.len(), save.len()), (1, 1));
            // The worst order: the write lands before the check looks.
            let saved = serve(save.into_iter().next().unwrap());
            let checked = serve(check.into_iter().next().unwrap());
            let (first, second) = if check_answers_first {
                (checked, saved)
            } else {
                (saved, checked)
            };
            // No banner at any point, not even until the next answer.
            for answer in [first, second] {
                desk.answer(answer, &mut groups, 2);
                assert_eq!(
                    groups[0].conflict, None,
                    "check first: {check_answers_first}"
                );
            }
            desk.serve_inline(&mut groups, 0);
            let doc = groups[0].active_doc_mut();
            assert_eq!(doc.conflict, None, "check first: {check_answers_first}");
            assert!(!doc.text.is_modified());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
            assert!(desk.idle());
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn a_save_wanted_during_a_move_goes_to_the_new_path() {
        let dir = temp_dir("save-during-move");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        std::fs::write(&a, "x\n").unwrap();
        let mut groups = open(&a);
        groups[0].active_doc_mut().text.insert_str("y ");
        std::fs::rename(&a, &b).unwrap();
        let moves = [Moved {
            from: a.clone(),
            to: b.clone(),
        }];
        assert!(groups[0].want_follows(&moves));
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let sent = pump(&mut desk, &mut groups);
        assert!(
            matches!(sent.as_slice(), [Request::Follow { .. }]),
            "the save waits for the identity check"
        );
        let settled = desk.answer(serve(sent.into_iter().next().unwrap()), &mut groups, 2);
        assert!(settled.moved);
        desk.serve_inline(&mut groups, 0);
        assert!(!a.exists(), "no second note at the old name");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "y x\n");
        assert_eq!(groups[0].path.as_deref(), Some(b.as_path()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tab_follows_an_outside_move_only_after_the_identity_check() {
        let dir = temp_dir("follow-after-check");
        let (a, b, c) = (dir.join("a.md"), dir.join("b.md"), dir.join("c.md"));
        std::fs::write(&a, "mine\n").unwrap();
        let mut groups = open(&a);
        let mut desk = FileDesk::default();
        let moved = |from: &Path, to: &Path| Moved {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        };

        // Renamed twice in one burst: the tab stays until the answer, then follows
        // both to where the file is.
        std::fs::rename(&a, &b).unwrap();
        std::fs::rename(&b, &c).unwrap();
        assert!(groups[0].want_follows(&[moved(&a, &b), moved(&b, &c)]));
        let sent = pump(&mut desk, &mut groups);
        assert_eq!(sent.len(), 1);
        assert_eq!(groups[0].path.as_deref(), Some(a.as_path()), "withheld");
        for request in sent {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(groups[0].path.as_deref(), Some(c.as_path()));

        // The file is deleted and another takes the name it was moved to: the tab
        // stays put, and the check says the file is gone.
        std::fs::remove_file(&c).unwrap();
        std::fs::write(&a, "someone else's\n").unwrap();
        assert!(groups[0].want_follows(&[moved(&c, &a)]));
        let settled = desk.serve_inline(&mut groups, 0);
        assert!(!settled.moved);
        assert_eq!(groups[0].path.as_deref(), Some(c.as_path()));
        groups[0].want_checks();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(groups[0].conflict, Some(DiskConflict::Deleted));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_vault_switch_keeps_its_saves_and_surfaces_a_failure() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("switch");
        let (open_dir, locked) = (dir.join("open"), dir.join("locked"));
        std::fs::create_dir_all(&open_dir).unwrap();
        std::fs::create_dir_all(&locked).unwrap();
        let (a, b) = (open_dir.join("a.md"), locked.join("b.md"));
        std::fs::write(&a, "a\n").unwrap();
        std::fs::write(&b, "b\n").unwrap();
        let mut old = open(&a);
        old[1].open_loaded(&b);
        old[0].active_doc_mut().text.insert_str("edited ");
        old[1].active_doc_mut().text.insert_str("edited ");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let switch = Subject::Switch {
            root: dir.join("other"),
        };
        assert!(
            save_and_ask(switch, &mut old).is_none(),
            "nothing known at risk yet"
        );
        let [old_a, old_b] = old;
        let mut new = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        let settled = desk.serve_inline(&mut new, 0);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "edited a\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b\n");
        assert!(settled.returned && settled.at_risk);
        assert_eq!((new[0].tab_count(), new[1].tab_count()), (0, 1));
        assert!(matches!(new[1].at_risk(), Some(AtRisk::SaveFailed(_))));
        assert_eq!(new[1].text.text(), "edited b\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn undoing_during_a_save_then_closing_writes_the_undone_text() {
        let dir = temp_dir("undo-during-save");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("typed ");
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let first = pump(&mut desk, &mut groups);
        assert!(matches!(first.as_slice(), [Request::Save(_)]));
        // While that save is out the edit is undone, and the tab reads clean.
        assert!(groups[0].active_doc_mut().text.undo());
        assert!(!groups[0].text.is_modified());
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("the tab leaves with a save to make");
        };
        desk.depart(*doc, 0);
        for request in first {
            desk.answer(serve(request), &mut groups, 2);
        }
        desk.serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_during_a_save_leaves_text_for_the_autosave() {
        let dir = temp_dir("undo-autosave");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("typed ");
        assert_eq!(groups[0].poll_unsaved(), (true, true));
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let first = pump(&mut desk, &mut groups);
        assert_eq!(groups[0].poll_unsaved(), (false, false));
        // The edit is undone while its save is out. The tab reads clean and still
        // counts as unsaved, so the autosave is timed from the undo.
        assert!(groups[0].active_doc_mut().text.undo());
        assert!(!groups[0].text.is_modified());
        assert_eq!(groups[0].poll_unsaved(), (true, true));
        for request in first {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "typed v1\n");
        assert_eq!(groups[0].poll_unsaved(), (false, true));
        // The autosave asks, and the file holds the undone text again.
        groups[0].want_saves();
        for request in pump(&mut desk, &mut groups) {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");
        assert_eq!(groups[0].poll_unsaved(), (false, false));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_check_that_finds_the_file_changed_under_edits_brings_a_closed_tab_back() {
        let dir = temp_dir("check-under-edits");
        let (path, other) = (dir.join("n.md"), dir.join("other.md"));
        std::fs::write(&path, "v1\n").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        groups[0].want_checks();
        let mut desk = FileDesk::default();
        let check = pump(&mut desk, &mut groups);
        assert!(matches!(check.as_slice(), [Request::Check { .. }]));
        // Another writer changes the note, and the user closes it from behind
        // another tab before the check answers.
        std::fs::write(&path, "theirs, longer\n").unwrap();
        groups[0].open_loaded(&other);
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("nothing is known at risk at the close");
        };
        desk.depart(*doc, 0);
        let mut settled = Settled::default();
        for request in check {
            settled.merge(desk.answer(serve(request), &mut groups, 2));
        }
        assert!(settled.at_risk && settled.returned);
        assert!(desk.departing().next().is_none());
        // The tab comes back behind the one the user is in.
        assert_eq!(groups[0].tab_count(), 2);
        assert_eq!(groups[0].path.as_deref(), Some(other.as_path()));
        let back = groups[0]
            .docs()
            .find(|d| d.path.as_deref() == Some(path.as_path()));
        let back = back.expect("the note is a tab again");
        assert_eq!(back.text.text(), "mine v1\n");
        assert_eq!(back.conflict, Some(DiskConflict::Changed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn keep_mine_after_reload_keeps_the_edits() {
        let dir = temp_dir("keep-after-reload");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        std::fs::write(&path, "theirs, longer\n").unwrap();
        groups[0].want_checks();
        let mut desk = FileDesk::default();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(groups[0].conflict, Some(DiskConflict::Changed));
        // Reload goes out, then Keep mine is pressed before its text arrives.
        groups[0].active_doc_mut().want_reload();
        let reload = pump(&mut desk, &mut groups);
        assert!(matches!(reload.as_slice(), [Request::Load { .. }]));
        groups[0].active_doc_mut().keep_mine();
        for request in reload {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(groups[0].text.text(), "mine v1\n");
        assert_eq!(groups[0].conflict, None);
        groups[0].want_saves();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_change_seen_while_a_note_loads_is_checked_once_its_text_arrives() {
        let dir = temp_dir("check-after-load");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let tab = PaneSession {
            path: Some(path.clone()),
            ..PaneSession::default()
        };
        let mut groups = [restore_group(&[tab], 0, None, 0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let load = pump(&mut desk, &mut groups);
        assert!(matches!(load.as_slice(), [Request::Load { .. }]));
        groups[0].want_checks();
        assert!(
            pump(&mut desk, &mut groups).is_empty(),
            "no check before the text"
        );
        for request in load {
            desk.answer(serve(request), &mut groups, 2);
        }
        let check = pump(&mut desk, &mut groups);
        assert!(matches!(check.as_slice(), [Request::Check { .. }]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_lane_held_by_the_vault_left_does_not_hold_the_new_vaults_tabs() {
        let dir = temp_dir("held");
        let old_note = dir.join("old.md");
        std::fs::write(&old_note, "old\n").unwrap();
        let mut old = open(&old_note);
        old[0].active_doc_mut().text.insert_str("edited ");
        old[0].want_saves();
        let tabs: Vec<PaneSession> = (0..5)
            .map(|i| {
                let path = dir.join(format!("n{i}.md"));
                std::fs::write(&path, format!("{i}\n")).unwrap();
                PaneSession {
                    path: Some(path),
                    ..PaneSession::default()
                }
            })
            .collect();
        let [old_a, old_b] = old;
        let mut groups = [
            restore_group(&tabs, 0, None, old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(t0);
        // The open vault's loads go ahead of the old vault's save, which keeps the
        // generation it left under, so a call for it is known to hold the lane for
        // a vault left.
        let mut held = Vec::new();
        desk.pump(&mut groups, 0, t0, &mut |tag, request| {
            held.push((tag, request));
            Ok(())
        });
        let tags: Vec<(u64, bool)> = held
            .iter()
            .map(|(tag, r)| (*tag, matches!(r, Request::Save(_))))
            .collect();
        assert_eq!(
            tags,
            [(1, false), (1, false), (1, false), (1, false), (0, true)]
        );
        // The save holds the thread past the limit, and the lane moves to a new
        // one. The loads go again there, within the cap the held ones no longer
        // count against.
        let mut asked = Vec::new();
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |vault| {
            asked.push(vault);
            true
        });
        assert_eq!(asked, [1]);
        let mut fresh = Vec::new();
        desk.pump(&mut groups, 0, t0 + HELD_AFTER, &mut |_, request| {
            fresh.push(request);
            Ok(())
        });
        assert_eq!(fresh.len(), MAX_LOADS);
        assert!(fresh.iter().all(|r| matches!(r, Request::Load { .. })));
        let (old_save, old_loads): (Vec<Request>, Vec<Request>) = held
            .into_iter()
            .map(|(_, request)| request)
            .partition(|r| matches!(r, Request::Save(_)));
        // The old thread's loads answer first, for requests asked again: they
        // change nothing.
        for request in old_loads {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert!(groups[0].docs().all(|d| !d.is_ready()));
        for request in fresh {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert!(desk.idle(), "the held save is no longer counted");
        desk.serve_inline(&mut groups, 0);
        assert!(groups[0].docs().all(EditorPane::is_ready));
        assert_eq!(groups[0].text.text(), "0\n");
        // The old storage answers at last, and its save lands.
        for request in old_save {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&old_note).unwrap(), "edited old\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tab_back_from_the_vault_left_keeps_its_tag_and_is_watched_for_a_hold() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("back-from-left");
        let locked = dir.join("locked");
        std::fs::create_dir_all(&locked).unwrap();
        let note = locked.join("n.md");
        std::fs::write(&note, "n\n").unwrap();
        let mut old = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        old[1].open_loaded(&note);
        old[1].active_doc_mut().text.insert_str("edited ");
        old[1].want_saves();
        let [old_a, old_b] = old;
        let mut groups = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(t0);
        // The save fails with the second pane hidden, and the tab comes back into
        // the shown one.
        let sent = pump(&mut desk, &mut groups);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let mut settled = Settled::default();
        for request in sent {
            settled.merge(desk.answer(serve(request), &mut groups, 1));
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.returned);
        assert_eq!((groups[0].tab_count(), groups[1].tab_count()), (1, 0));
        // With nothing in flight the look for a hold lapses.
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| false);
        assert_eq!(desk.check_at(), None);
        // The retry goes out under the vault the note came from, and the look is
        // due again.
        groups[0].want_saves();
        let t1 = t0 + HELD_AFTER * 3;
        let mut tags = Vec::new();
        desk.pump(&mut groups, 0, t1, &mut |tag, request| {
            tags.push((tag, matches!(request, Request::Save(_))));
            Ok(())
        });
        assert_eq!(tags, [(0, true)]);
        assert_eq!(desk.check_at(), Some(t1 + HELD_AFTER));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn at_most_four_loads_are_outstanding_and_the_clicked_tab_is_next() {
        let dir = temp_dir("loads");
        let tabs: Vec<PaneSession> = (0..10)
            .map(|i| {
                let path = dir.join(format!("n{i}.md"));
                std::fs::write(&path, format!("{i}\n")).unwrap();
                PaneSession {
                    path: Some(path),
                    ..PaneSession::default()
                }
            })
            .collect();
        let mut groups = [restore_group(&tabs, 0, None, 0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let sent = pump(&mut desk, &mut groups);
        let paths: Vec<&Path> = sent
            .iter()
            .filter_map(|r| match r {
                Request::Load { path, .. } => Some(path.as_path()),
                _ => None,
            })
            .collect();
        assert_eq!(paths.len(), MAX_LOADS);
        assert_eq!(paths[0], dir.join("n0.md"), "the active tab first");
        // The user clicks the eighth tab while four loads are out.
        groups[0].activate(7);
        assert!(pump(&mut desk, &mut groups).is_empty());
        let mut sent = sent.into_iter();
        desk.answer(serve(sent.next().unwrap()), &mut groups, 2);
        let next = pump(&mut desk, &mut groups);
        assert!(
            matches!(next.as_slice(), [Request::Load { path, .. }] if *path == dir.join("n7.md"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_place_past_the_end_clamps_when_the_text_arrives() {
        let dir = temp_dir("pending");
        let path = dir.join("n.md");
        std::fs::write(&path, "abc\n").unwrap();
        let mut doc = EditorPane::pending(
            &path,
            PendingView {
                cursor: Some(99),
                ..PendingView::default()
            },
        );
        doc.serve_inline();
        assert_eq!(doc.text.cursor(), 4, "the caret clamps into the text");
        std::fs::remove_dir_all(&dir).ok();
    }
}
