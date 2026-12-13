//! An AI job: one provider run on a thread of its own, which spawns the child,
//! reads its answer, reaps it and removes its scratch files. The frame thread only
//! receives the outcome, and a cancel signals the child without waiting for it.
//!
//!   frame thread                  job thread
//!   ------------                  ----------
//!   Job::start  ----------------> reserve scratch, spawn, Killer::started
//!                                 write stdin, read stdout to its end
//!   drop (cancel): Killer::kill   wait_exited (the child stays unreaped)
//!                                 Killer::reaping, then reap
//!                                 read and remove the scratch files
//!   take_outcome <-[outcome]----  send, then Finished signals the wake

use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use crate::lane::disk;
use crate::lane::file::MAX_FILE_BYTES;
use crate::platform::error::{Error, Result};
use crate::platform::ffi;

/// How much of the end of the tool's stderr is read for the line shown when it
/// fails.
const STDERR_TAIL_BYTES: u64 = 64 * 1024;

/// Builds a job's command, given the file the provider writes its answer to.
pub(crate) type MakeCommand = Box<dyn FnOnce(Option<&Path>) -> Command + Send>;

/// What a job runs: a provider's command, built once the answer file's name is
/// known, the selection it reads on stdin, and where its scratch files go.
pub(crate) struct Run {
    /// The program's name, for the message when it cannot be started.
    pub program: &'static str,
    pub command: MakeCommand,
    /// Whether the answer is read from a file rather than stdout.
    pub file_answer: bool,
    pub input: String,
    pub dir: PathBuf,
}

/// A finished job: the revised text, or a one-line message to show the user.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Revised(String),
    Failed(String),
}

/// The jobs whose threads have not ended, which the quit waits for so each removes
/// its scratch files.
#[derive(Clone, Default)]
pub(crate) struct Running(Arc<AtomicUsize>);

impl Running {
    pub fn count(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

/// A running job, owned by the frame thread. Dropping it cancels the run.
pub(crate) struct Job {
    outcome: Receiver<Outcome>,
    killer: Killer,
}

impl Job {
    /// Start run on a thread of its own. The thread signals wake, a duplicate of the
    /// frame loop's eventfd, once its outcome is sent. Errors only when the thread
    /// cannot start; anything that goes wrong inside the run is its outcome.
    pub fn start(run: Run, wake: OwnedFd, running: &Running) -> Result<Job> {
        let (tx, outcome) = mpsc::channel();
        let killer = Killer::default();
        let theirs = killer.clone();
        running.0.fetch_add(1, Ordering::AcqRel);
        let finished = Finished {
            running: running.clone(),
            wake,
        };
        std::thread::Builder::new()
            .name("ai job".into())
            .spawn(move || {
                let _ = tx.send(run_job(run, &theirs));
                drop(finished);
            })
            .map_err(|e| Error::msg(format!("cannot start the AI job: {e}")))?;
        Ok(Job { outcome, killer })
    }

    /// The outcome once the thread has sent it.
    pub fn take_outcome(&mut self) -> Option<Outcome> {
        match self.outcome.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some(Outcome::Failed("the tool ended unexpectedly".into()))
            }
        }
    }
}

impl Drop for Job {
    /// A job dropped before it finished (a canceled preview, or the quit) kills its
    /// child and returns; the thread reaps it and removes the scratch files.
    fn drop(&mut self) {
        self.killer.kill();
    }
}

/// Counts the job out and wakes the frame loop as the job's thread ends, after its
/// outcome is sent, and also when the thread never starts.
struct Finished {
    running: Running,
    wake: OwnedFd,
}

impl Drop for Finished {
    fn drop(&mut self) {
        self.running.0.fetch_sub(1, Ordering::AcqRel);
        ffi::event_signal(self.wake.as_raw_fd());
    }
}

/// Where the job's child stands, as far as a kill may reach it. A process id names
/// the child only until it is reaped, so the job thread marks Reaping under the
/// lock before it reaps, and a kill never signals a reused id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ChildState {
    #[default]
    Starting,
    Running(u32),
    Canceled,
    Reaping,
}

#[derive(Clone, Default)]
struct Killer(Arc<Mutex<ChildState>>);

impl Killer {
    /// Kill the child if it runs, or keep it from starting.
    fn kill(&self) {
        let Ok(mut state) = self.0.lock() else {
            return;
        };
        match *state {
            ChildState::Starting => *state = ChildState::Canceled,
            ChildState::Running(pid) => {
                if let Err(e) = ffi::kill_group(pid) {
                    eprintln!("bnknotes: could not stop the AI tool: {e}");
                }
            }
            ChildState::Canceled | ChildState::Reaping => {}
        }
    }

    fn canceled(&self) -> bool {
        self.0
            .lock()
            .map_or(true, |state| *state == ChildState::Canceled)
    }

    /// The child with this id is spawned. False when a kill came first, and the
    /// caller kills it itself.
    fn started(&self, pid: u32) -> bool {
        let Ok(mut state) = self.0.lock() else {
            return false;
        };
        if *state != ChildState::Starting {
            return false;
        }
        *state = ChildState::Running(pid);
        true
    }

    /// The child has exited and is about to be reaped.
    fn reaping(&self) {
        if let Ok(mut state) = self.0.lock() {
            *state = ChildState::Reaping;
        }
    }
}

/// The job thread's whole run. The scratch files are removed on every path out.
fn run_job(run: Run, killer: &Killer) -> Outcome {
    if killer.canceled() {
        return Outcome::Failed("canceled".into());
    }
    let mut scratch = match Scratch::reserve_in(&run.dir) {
        Ok(scratch) => scratch,
        Err(e) => return Outcome::Failed(e.to_string()),
    };
    if run.file_answer {
        scratch.answer = Some(scratch.stderr_path.with_extension("answer"));
    }
    let outcome = run_child(run, killer, &mut scratch);
    scratch.remove();
    outcome
}

fn run_child(run: Run, killer: &Killer, scratch: &mut Scratch) -> Outcome {
    let mut cmd = (run.command)(scratch.answer.as_deref());
    // The answer file starts absent, so a file left behind by a killed job (or by
    // an earlier process that held this pid) can never be read back as this job's
    // answer when the child exits without writing one.
    if let Some(path) = &scratch.answer {
        let _ = std::fs::remove_file(path);
    }
    // stderr goes to a scratch file: reading two pipes from one thread could
    // deadlock, and the file is read only on failure.
    let Some(stderr) = scratch.stderr.take() else {
        return Outcome::Failed("the scratch file is gone".into());
    };
    // The tool leads a process group of its own, so a cancel also stops what it
    // started, which may hold its output open.
    let spawned = cmd
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr))
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => return Outcome::Failed(format!("cannot run {}: {e}", run.program)),
    };
    if !killer.started(child.id()) {
        let _ = ffi::kill_group(child.id());
        let _ = child.wait();
        return Outcome::Failed("canceled".into());
    }
    // The answer is stdout, or, for a provider that writes a file, that file (its
    // stdout being session chatter, read only to learn the child is done).
    let keep = scratch.answer.is_none().then_some(MAX_FILE_BYTES);
    let stdout = feed_and_read(&mut child, &run.input, keep);
    // The child stays unreaped until no kill can reach its id.
    if let Err(e) = ffi::wait_exited(child.id()) {
        eprintln!("bnknotes: waiting for the AI tool: {e}");
    }
    killer.reaping();
    let status = child.wait();
    let stdout = match stdout {
        Err(Unread::TooLarge) => {
            return Outcome::Failed("the answer is larger than a note can be".into());
        }
        Err(Unread::Failed(why)) => Err(why),
        Ok(text) => Ok(text),
    };
    let stderr = read_tail(&scratch.stderr_path, STDERR_TAIL_BYTES);
    // A tool that failed says why on stderr. That comes before what its failure
    // left unsent or unwritten.
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => {
            let summary = format!("the tool exited with {status}");
            return Outcome::Failed(fail_message(&stderr, &summary));
        }
        Err(e) => return Outcome::Failed(format!("the tool could not be reaped: {e}")),
    }
    let text = match (stdout, &scratch.answer) {
        (Err(why), _) => return Outcome::Failed(why),
        (Ok(text), None) => text,
        (Ok(_), Some(path)) => match read_answer(path) {
            Ok(text) => text,
            Err(e) => return Outcome::Failed(e.to_string()),
        },
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Outcome::Failed(fail_message(&stderr, "the tool returned nothing"))
    } else {
        Outcome::Revised(trimmed.to_string())
    }
}

/// Why the tool's stdout was not taken to its end.
#[derive(Debug, PartialEq, Eq)]
enum Unread {
    /// It ran past the bound, and the tool was stopped.
    TooLarge,
    Failed(String),
}

/// Write the selection to the child, close its stdin, then read its stdout to
/// the end: kept up to most bytes, or dropped with no bound given. The tool
/// holds its output until it exits, so writing first cannot deadlock.
fn feed_and_read(
    child: &mut Child,
    input: &str,
    most: Option<u64>,
) -> std::result::Result<String, Unread> {
    let (Some(mut stdin), Some(mut stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return Err(Unread::Failed("the tool has no stdin or stdout".into()));
    };
    let written = stdin
        .write_all(input.as_bytes())
        .and_then(|()| stdin.flush());
    drop(stdin);
    written.map_err(|e| Unread::Failed(format!("sending the selection failed: {e}")))?;
    let failed = |e: std::io::Error| Unread::Failed(format!("reading the answer failed: {e}"));
    let Some(most) = most else {
        std::io::copy(&mut stdout, &mut std::io::sink()).map_err(failed)?;
        return Ok(String::new());
    };
    let mut out = Vec::new();
    (&mut stdout)
        .take(most.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(failed)?;
    if out.len() as u64 > most {
        if let Err(e) = ffi::kill_group(child.id()) {
            eprintln!("bnknotes: could not stop the AI tool: {e}");
        }
        return Err(Unread::TooLarge);
    }
    String::from_utf8(out)
        .map_err(|_| Unread::Failed("reading the answer failed: it is not UTF-8 text".into()))
}

/// The text of the answer file a provider wrote. A file that is not there, is
/// not a regular file, or is larger than a note can be is a failure.
fn read_answer(path: &Path) -> Result<String> {
    let failed = |why: &str| Error::msg(format!("reading the answer failed: {why}"));
    match disk::read_regular(path, MAX_FILE_BYTES) {
        Ok(Some((bytes, _))) => {
            String::from_utf8(bytes).map_err(|_| failed("it is not UTF-8 text"))
        }
        Ok(None) => Err(failed("the tool wrote none")),
        Err(e) => Err(failed(&e.to_string())),
    }
}

/// The last max bytes of the file at path as text, empty when it cannot be read.
fn read_tail(path: &Path, max: u64) -> String {
    let read = || -> std::io::Result<Vec<u8>> {
        let mut file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        file.seek(SeekFrom::Start(len.saturating_sub(max)))?;
        let mut bytes = Vec::new();
        file.take(max).read_to_end(&mut bytes)?;
        Ok(bytes)
    };
    read()
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default()
}

/// A failure message: the given summary, plus the last non-empty stderr line when
/// there is one, so an auth or usage error the tool printed reaches the user.
fn fail_message(stderr: &str, summary: &str) -> String {
    match stderr.lines().rev().find(|l| !l.trim().is_empty()) {
        Some(line) => format!("{summary}: {}", line.trim()),
        None => summary.to_string(),
    }
}

/// The directory for scratch files: $XDG_RUNTIME_DIR when the session has one (a
/// per-user directory nobody else can reach, which a Wayland client always has),
/// else the shared temp directory.
pub(crate) fn scratch_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

/// One job's scratch files, bnknotes-ai-<pid>-<n>.stderr and .answer. Creating the
/// stderr file exclusively reserves n while the job holds it, so jobs alive at once
/// in one process never share a file; the pid keeps two editors apart.
struct Scratch {
    stderr_path: PathBuf,
    /// The open stderr file, until the child takes it.
    stderr: Option<std::fs::File>,
    answer: Option<PathBuf>,
}

impl Scratch {
    /// Names tried before giving up. Far more than one editor runs at once, so running
    /// out means the directory is full of leftovers.
    const SLOTS: u32 = 1024;

    fn reserve_in(dir: &Path) -> Result<Self> {
        let pid = std::process::id();
        for n in 0..Self::SLOTS {
            let stderr_path = dir.join(format!("bnknotes-ai-{pid}-{n}.stderr"));
            let created = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&stderr_path);
            match created {
                Ok(stderr) => {
                    return Ok(Self {
                        stderr_path,
                        stderr: Some(stderr),
                        answer: None,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(Error::msg(format!("cannot open a scratch file: {e}"))),
            }
        }
        Err(Error::msg(
            "cannot open a scratch file: every name is taken",
        ))
    }

    /// Remove the files, the answer first: the stderr file is the reservation, so
    /// the name frees only once nothing of this job's is left under it.
    fn remove(self) {
        if let Some(answer) = &self.answer {
            let _ = std::fs::remove_file(answer);
        }
        let _ = std::fs::remove_file(&self.stderr_path);
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::lane::Wake;
    use crate::lane::ai::*;

    /// A directory of the test's own, so a test that plants or deletes scratch files
    /// cannot touch the files of a job another test is running.
    fn private_dir(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bnknotes-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the test directory");
        dir
    }

    /// The files left in dir.
    fn left(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("list the directory")
            .map(|e| {
                e.expect("an entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    fn run(dir: &Path, input: &str, file_answer: bool, command: Command) -> Run {
        Run {
            program: "the test program",
            command: Box::new(move |_| command),
            file_answer,
            input: input.to_string(),
            dir: dir.to_path_buf(),
        }
    }

    /// A shell script run as the command, with the answer file's path as $1.
    fn script(dir: &Path, input: &str, file_answer: bool, body: &'static str) -> Run {
        Run {
            program: "sh",
            command: Box::new(move |answer| {
                let mut cmd = Command::new("sh");
                cmd.args(["-c", body, "sh"]);
                if let Some(path) = answer {
                    cmd.arg(path);
                }
                cmd
            }),
            file_answer,
            input: input.to_string(),
            dir: dir.to_path_buf(),
        }
    }

    /// Wait on the wake for the job's thread to end, and take what it sent.
    fn finish(job: &mut Job, wake: &Wake, running: &Running) -> Outcome {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut poll = crate::platform::ffi::PollSet::new();
            poll.add(wake.fd());
            poll.wait(Some(deadline.saturating_duration_since(Instant::now())))
                .expect("poll the wake");
            wake.drain();
            if running.count() == 0 {
                return job.take_outcome().expect("the outcome is sent first");
            }
            assert!(Instant::now() < deadline, "the job never ended");
        }
    }

    /// Wait on the wake until no job's thread is left.
    fn ended(wake: &Wake, running: &Running) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while running.count() > 0 {
            let mut poll = crate::platform::ffi::PollSet::new();
            poll.add(wake.fd());
            poll.wait(Some(deadline.saturating_duration_since(Instant::now())))
                .expect("poll the wake");
            wake.drain();
            assert!(Instant::now() < deadline, "the job never ended");
        }
    }

    fn start(run: Run, wake: &Wake, running: &Running) -> Job {
        Job::start(run, wake.signal_fd().expect("a wake"), running).expect("start the job")
    }

    /// A job whose child signals through a fifo that it runs, then sleeps until killed.
    /// The child is sleep itself (exec, not a fork), so nothing else holds its stdout
    /// once it is killed. Returns once the child is known to run.
    fn sleeper(dir: &Path, file_answer: bool, wake: &Wake, running: &Running) -> Job {
        waiting(
            dir,
            file_answer,
            "echo > \"$1\"; exec sleep 30",
            wake,
            running,
        )
    }

    /// A job running script, which writes a line to the fifo $1 once it runs.
    /// Returns once it has.
    fn waiting(dir: &Path, file_answer: bool, script: &str, wake: &Wake, running: &Running) -> Job {
        let fifo = dir.join("started");
        let c = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: c is a live NUL-terminated path.
        assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0, "make the fifo");
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script, "sh"]);
        cmd.arg(&fifo);
        let job = start(run(dir, "", file_answer, cmd), wake, running);
        // Opening the fifo waits for the child to open it.
        std::fs::read(&fifo).expect("the child starts");
        std::fs::remove_file(&fifo).expect("remove the fifo");
        job
    }

    unsafe extern "C" {
        fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
    }

    #[test]
    fn the_job_thread_reaps_the_child_and_reads_its_files() {
        // cat echoes stdin: a real program through the whole thread, wake and reap.
        let dir = private_dir("ai-stdout");
        let (wake, running) = (Wake::new().expect("wake"), Running::default());
        let mut job = start(
            run(&dir, "round trip\n", false, Command::new("cat")),
            &wake,
            &running,
        );
        assert_eq!(
            finish(&mut job, &wake, &running),
            Outcome::Revised("round trip".into())
        );
        // A provider that writes its answer to a file and chatter to stdout.
        let body = "cat > \"$1\"; echo session chatter";
        let mut job = start(script(&dir, "file answer\n", true, body), &wake, &running);
        assert_eq!(
            finish(&mut job, &wake, &running),
            Outcome::Revised("file answer".into())
        );
        // A failure reads the exit status and the last line of the stderr file.
        let body = "cat > /dev/null; echo first >&2; echo 'not signed in' >&2; exit 3";
        let mut job = start(script(&dir, "x", false, body), &wake, &running);
        let refused = Outcome::Failed("the tool exited with exit status: 3: not signed in".into());
        assert_eq!(finish(&mut job, &wake, &running), refused);
        // The same when the failure left the selection unread, or the answer file
        // unwritten: the tool's own words are what the user is told.
        let body = "echo 'not signed in' >&2; exit 3";
        let selection = "word ".repeat(200_000);
        let mut job = start(script(&dir, &selection, false, body), &wake, &running);
        assert_eq!(finish(&mut job, &wake, &running), refused);
        let mut job = start(script(&dir, "x", true, body), &wake, &running);
        assert_eq!(finish(&mut job, &wake, &running), refused);
        assert!(left(&dir).is_empty(), "left {:?}", left(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_answer_past_the_bound_stops_the_tool() {
        let piped = || {
            Command::new("cat")
                .process_group(0)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("cat")
        };
        let mut child = piped();
        assert_eq!(
            feed_and_read(&mut child, "four", Some(4)),
            Ok("four".to_string())
        );
        assert!(child.wait().expect("reap").success());
        // One byte more, and the tool is stopped with nothing kept.
        let mut child = piped();
        assert_eq!(
            feed_and_read(&mut child, "fives", Some(4)),
            Err(Unread::TooLarge)
        );
        child.wait().expect("reap");
        // Chatter read to learn the tool is done is not kept at all.
        let mut child = piped();
        assert_eq!(
            feed_and_read(&mut child, "chatter", None),
            Ok(String::new())
        );
        assert!(child.wait().expect("reap").success());
    }

    #[test]
    fn the_scratch_files_are_read_within_bounds() {
        let dir = private_dir("ai-bounds");
        let path = dir.join("stderr");
        std::fs::write(&path, b"a long run of progress\nnot signed in\n").expect("write");
        assert_eq!(read_tail(&path, 14), "not signed in\n");
        assert_eq!(read_tail(&dir.join("missing"), 14), "");
        // An answer that is not a file of text is refused before it is read in.
        assert!(read_answer(&dir.join("missing")).is_err());
        assert!(read_answer(&dir).is_err(), "a folder is no answer");
        let big = dir.join("big");
        let file = std::fs::File::create(&big).expect("create");
        file.set_len(MAX_FILE_BYTES + 1).expect("a sparse file");
        assert!(read_answer(&big).is_err());
        std::fs::write(&big, b"an answer\n").expect("write");
        assert_eq!(read_answer(&big).expect("read"), "an answer\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stale_answer_file_is_never_read_as_an_answer() {
        // A child that exits 0 without writing its answer, over a file a killed job
        // left under the name this one reserves: a failure, not the stale text.
        let dir = private_dir("ai-stale");
        let stale = dir.join(format!("bnknotes-ai-{}-0.answer", std::process::id()));
        std::fs::write(&stale, b"stale answer").expect("plant a stale answer");
        let (wake, running) = (Wake::new().expect("wake"), Running::default());
        let body = "cat > /dev/null; echo session chatter";
        let mut job = start(script(&dir, "input\n", true, body), &wake, &running);
        assert!(matches!(
            finish(&mut job, &wake, &running),
            Outcome::Failed(_)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_returns_without_waiting_for_the_child() {
        let dir = private_dir("ai-cancel");
        let (wake, running) = (Wake::new().expect("wake"), Running::default());
        let job = sleeper(&dir, false, &wake, &running);
        assert_eq!(left(&dir).len(), 1, "the stderr file is reserved");
        let canceled = Instant::now();
        drop(job);
        assert!(
            canceled.elapsed() < Duration::from_secs(1),
            "the cancel waited {:?}",
            canceled.elapsed()
        );
        // The thread reaps the killed child and removes the scratch file.
        ended(&wake, &running);
        assert!(left(&dir).is_empty(), "left {:?}", left(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cancel_stops_what_the_tool_started() {
        // The tool's own child keeps its output open: only once both are stopped
        // does the job's thread see the end of it, reap the tool and clean up.
        let dir = private_dir("ai-group");
        let (wake, running) = (Wake::new().expect("wake"), Running::default());
        let script = "sleep 30 & echo > \"$1\"; wait";
        let job = waiting(&dir, false, script, &wake, &running);
        drop(job);
        ended(&wake, &running);
        assert!(left(&dir).is_empty(), "left {:?}", left(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_kill_after_the_child_was_reaped_signals_nothing() {
        use std::os::unix::process::ExitStatusExt;

        // A process standing in for one that took the id after the job's child was
        // reaped: a kill from the job must not reach it. It is ended with SIGTERM,
        // so its exit says which signal reached it first.
        let mut other = Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("spawn sleep");
        let killer = Killer::default();
        assert!(killer.started(other.id()));
        killer.reaping();
        killer.kill();
        let pid = i32::try_from(other.id()).unwrap();
        // SAFETY: kill takes two ints.
        assert_eq!(unsafe { kill(pid, 15) }, 0);
        let status = other.wait().expect("wait");
        assert_eq!(status.signal(), Some(15), "the job's kill reached it");
        // While the child runs, the kill reaches it.
        let mut child = Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("spawn sleep");
        let killer = Killer::default();
        assert!(killer.started(child.id()));
        killer.kill();
        assert_eq!(child.wait().expect("wait").signal(), Some(9));
        // A kill before the child starts keeps it from starting.
        let killer = Killer::default();
        killer.kill();
        assert!(killer.canceled());
        assert!(!killer.started(1), "no child starts after a cancel");
    }

    #[test]
    fn scratch_files_are_removed_once_on_every_path() {
        let dir = private_dir("ai-scratch");
        let (wake, running) = (Wake::new().expect("wake"), Running::default());
        // A program that cannot start.
        let missing = Command::new("bnknotes-no-such-program");
        let mut job = start(run(&dir, "", false, missing), &wake, &running);
        assert!(matches!(
            finish(&mut job, &wake, &running),
            Outcome::Failed(m) if m.starts_with("cannot run")
        ));
        assert!(
            left(&dir).is_empty(),
            "after a failed start: {:?}",
            left(&dir)
        );
        // A cancel while the child runs, after it wrote half an answer.
        let job = sleeper(&dir, true, &wake, &running);
        let answer = dir.join(format!("bnknotes-ai-{}-0.answer", std::process::id()));
        std::fs::write(&answer, b"half an answer").expect("write the answer file");
        drop(job);
        ended(&wake, &running);
        assert!(left(&dir).is_empty(), "after a cancel: {:?}", left(&dir));
        // Two jobs at once keep their own files, and one's end leaves the other's.
        let first = sleeper(&dir, false, &wake, &running);
        let second = sleeper(&dir, false, &wake, &running);
        assert_eq!(left(&dir).len(), 2, "two reservations");
        drop(first);
        while running.count() > 1 {
            let mut poll = crate::platform::ffi::PollSet::new();
            poll.add(wake.fd());
            poll.wait(Some(Duration::from_secs(10))).expect("poll");
            wake.drain();
        }
        assert_eq!(left(&dir).len(), 1, "the second job's file stays");
        drop(second);
        ended(&wake, &running);
        assert!(left(&dir).is_empty(), "left {:?}", left(&dir));
        // A finished job dropped late leaves the name it freed to a newer job.
        let mut done = start(
            run(&dir, "done\n", false, Command::new("cat")),
            &wake,
            &running,
        );
        finish(&mut done, &wake, &running);
        let freed = dir.join(format!("bnknotes-ai-{}-0.stderr", std::process::id()));
        std::fs::write(&freed, b"a newer job's stderr").expect("write the newer file");
        drop(done);
        assert!(
            freed.exists(),
            "dropping the finished job deleted a newer file"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
