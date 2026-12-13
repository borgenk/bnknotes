//! The real locations of the paths a launch names: each configured vault and the
//! command-line path, each resolved on a short-lived thread of its own, so a
//! share that does not answer holds only its own thread.

use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::Instant;

use crate::config::MAX_VAULTS;
use crate::lane::{Outbox, Wake};
use crate::platform::error::Result;

/// Most resolutions outstanding at once: one per configured vault and one for the
/// command-line path. Each sends one answer, so the answer queue holds them all and
/// a thread never waits to send.
const MAX_OUTSTANDING: usize = MAX_VAULTS + 1;

/// What a path turned out to be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// The path with every link followed. A path that does not exist yet (a vault
    /// named before it is made, a note not written yet) is followed as far as the
    /// deepest folder above it that exists, and the rest kept as written.
    pub real: PathBuf,
    /// Whether real is a folder. False for a path that does not exist.
    pub is_dir: bool,
}

/// The facts about path.
pub(crate) fn resolve(path: &Path) -> Facts {
    if let Ok(real) = std::fs::canonicalize(path) {
        return Facts {
            is_dir: real.is_dir(),
            real,
        };
    }
    let real = path
        .ancestors()
        .skip(1)
        .find_map(|above| {
            let rest = path.strip_prefix(above).ok()?;
            Some(std::fs::canonicalize(above).ok()?.join(rest))
        })
        .unwrap_or_else(|| path.to_path_buf());
    Facts {
        real,
        is_dir: false,
    }
}

/// What a resolution was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Subject {
    /// A configured vault, by the path the config names it by.
    Vault(PathBuf),
    /// The path given on the command line.
    Arg,
}

/// One resolution's answer.
#[derive(Debug)]
pub(crate) struct Resolved {
    pub subject: Subject,
    pub facts: Facts,
}

/// The resolutions in flight, as the frame thread holds them. The answers share
/// the lanes' wake and count, so the frame loop takes them with the lanes' own.
pub(crate) struct Resolvers {
    outstanding: Vec<Subject>,
    answer_tx: SyncSender<Resolved>,
    answers: Receiver<Resolved>,
    wake: OwnedFd,
    queued: Arc<AtomicUsize>,
}

impl Resolvers {
    pub fn new(wake: &Wake) -> Result<Self> {
        let (answer_tx, answers) = mpsc::sync_channel(MAX_OUTSTANDING);
        Ok(Self {
            outstanding: Vec::new(),
            answer_tx,
            answers,
            wake: wake.signal_fd()?,
            queued: wake.queued.clone(),
        })
    }

    /// Resolve path for subject on a thread of its own. Nothing starts for a subject
    /// still outstanding, or past the limit; a thread that cannot start leaves the
    /// subject unresolved, as storage that never answers would.
    pub fn start(&mut self, subject: Subject, path: PathBuf) {
        if self.outstanding.contains(&subject) || self.outstanding.len() >= MAX_OUTSTANDING {
            return;
        }
        let out = match self.wake.try_clone() {
            Ok(wake) => Outbox {
                answers: self.answer_tx.clone(),
                wake,
                queued: self.queued.clone(),
                call: Arc::default(),
                epoch: Instant::now(),
            },
            Err(e) => {
                eprintln!("bnknotes: could not resolve {}: {e}", path.display());
                return;
            }
        };
        let asked = subject.clone();
        let display = path.display().to_string();
        let spawned = thread::Builder::new()
            .name("resolve".to_string())
            .spawn(move || {
                let facts = resolve(&path);
                out.send(Resolved {
                    subject: asked,
                    facts,
                });
            });
        match spawned {
            Ok(_) => self.outstanding.push(subject),
            Err(e) => eprintln!("bnknotes: could not resolve {display}: {e}"),
        }
    }

    /// The next answer waiting, if any. Its subject is no longer outstanding.
    pub fn try_answer(&mut self) -> Option<Resolved> {
        let answer = self.answers.try_recv().ok()?;
        self.outstanding.retain(|s| *s != answer.subject);
        Some(answer)
    }

    /// Whether any resolution has not answered.
    pub fn pending(&self) -> bool {
        !self.outstanding.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use crate::lane::resolve::*;

    fn temp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bnknotes-resolve-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_link_resolves_to_the_folder_it_names() {
        let dir = temp("link");
        let real = dir.join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, dir.join("link")).unwrap();
        let facts = resolve(&dir.join("link"));
        assert_eq!(facts.real, std::fs::canonicalize(&real).unwrap());
        assert!(facts.is_dir);
        let note = real.join("a.md");
        std::fs::write(&note, "a").unwrap();
        let facts = resolve(&dir.join("link").join("a.md"));
        assert_eq!(facts.real, std::fs::canonicalize(&note).unwrap());
        assert!(!facts.is_dir);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_path_not_written_yet_is_followed_through_the_folders_above_it() {
        // A new note in a vault reached through a link lands in the vault's real
        // folder, as it will once it is written.
        let dir = temp("new");
        let real = dir.join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, dir.join("link")).unwrap();
        let facts = resolve(&dir.join("link").join("sub").join("new.md"));
        assert_eq!(
            facts.real,
            std::fs::canonicalize(&real)
                .unwrap()
                .join("sub")
                .join("new.md")
        );
        assert!(!facts.is_dir);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_path_that_does_not_resolve_is_kept_as_written() {
        let path = Path::new("/nonexistent/bnknotes/vault");
        let facts = resolve(path);
        assert_eq!(facts.real, path);
        assert!(!facts.is_dir);
    }

    #[test]
    fn each_path_answers_once_and_an_outstanding_one_is_not_asked_again() {
        let dir = temp("answers");
        let wake = Wake::new().unwrap();
        let mut resolvers = Resolvers::new(&wake).unwrap();
        let (a, b) = (dir.join("a"), dir.join("b"));
        std::fs::create_dir(&a).unwrap();
        resolvers.start(Subject::Vault(a.clone()), a.clone());
        resolvers.start(Subject::Vault(a.clone()), a.clone());
        resolvers.start(Subject::Arg, b.clone());
        assert!(resolvers.pending());
        let mut answers = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while answers.len() < 2 && Instant::now() < deadline {
            match resolvers.try_answer() {
                Some(answer) => answers.push(answer),
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            resolvers.try_answer().is_none(),
            "a second start for a asked nothing"
        );
        assert!(!resolvers.pending());
        answers.sort_by_key(|r| r.subject == Subject::Arg);
        assert_eq!(answers[0].subject, Subject::Vault(a.clone()));
        assert!(answers[0].facts.is_dir);
        assert_eq!(answers[1].subject, Subject::Arg);
        assert_eq!(answers[1].facts.real, b);
        assert_eq!(wake.queued.load(std::sync::atomic::Ordering::SeqCst), 2);
        std::fs::remove_dir_all(&dir).ok();
    }
}
