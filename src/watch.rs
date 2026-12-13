//! Watching the vault and the open files for changes made outside the editor.
//!
//! An inotify watch covers one directory, and Linux has no recursive watch an
//! unprivileged process can use, so the watcher holds one watch per folder: every
//! folder of the active vault the tree can list, and the folder of each open file
//! outside it. A file is watched through its folder, not itself, so an
//! atomic-rename save, which swaps the file's inode, does not slip past the watch.
//!
//! A drain answers three questions: did anything happen that warrants re-checking
//! the open files against disk, did a folder gain or lose an entry the tree lists,
//! and which entries were renamed or moved. It does not decide what changed for a
//! file; EditorPane::recheck_disk re-stats and reloads or flags a conflict, and a
//! tab follows a move only once its file is found at the new path. inotify is
//! best-effort (it can drop events under load, and does not reach every
//! filesystem), so the re-stat is the source of truth and the events are the nudge.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use crate::platform::inotify::{
    IN_CREATE, IN_DELETE, IN_DELETE_SELF, IN_IGNORED, IN_ISDIR, IN_MOVE_SELF, IN_MOVED_FROM,
    IN_MOVED_TO, IN_Q_OVERFLOW, Inotify, Wd,
};
use crate::search::Budget;
use crate::tree;

/// An entry renamed or moved between two watched folders, paired from the kernel's
/// MOVED_FROM and MOVED_TO events by the cookie they share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Moved {
    pub(crate) from: PathBuf,
    pub(crate) to: PathBuf,
}

/// What one drain of the watcher found.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Changes {
    /// Something happened that warrants re-checking the open files against disk.
    pub(crate) any: bool,
    /// A watched folder gained, lost or renamed a note or a folder, or events were
    /// lost, so the tree re-reads.
    pub(crate) listing: bool,
    /// The renames and moves, in the order they happened.
    pub(crate) moves: Vec<Moved>,
}

pub(crate) struct FileWatcher {
    /// The kernel watches, or None when the kernel would not grant an inotify
    /// instance. The watcher then degrades to a no-op and the editor leans on the
    /// save-time guard alone (which is stat-based and needs no watch).
    watches: Option<Watches>,
    /// The folders of open files, keyed by the parent path of the files in them.
    file_dirs: HashMap<PathBuf, FileDir>,
    /// The file paths currently watched (through their folders), so a sync can
    /// diff the new desired set against it. Each carries the last watches_exactly
    /// pass that yielded it, which is how that compare counts a path once when two
    /// panes hold it.
    files: HashMap<PathBuf, u64>,
    /// Bumped by every watches_exactly, so the stamps of the pass before it read as
    /// stale rather than as this pass's.
    pass: u64,
    /// The active vault's folders, None with no vault open.
    vault: Option<VaultDirs>,
    leaving: Leaving,
    /// Reusable read buffer, so draining a burst of events allocates nothing.
    buf: Vec<u8>,
}

/// The kernel watches and how many holders keep each. The kernel keys a watch by
/// inode and hands back the same descriptor for a folder watched twice (a vault
/// folder that also holds an open file, or one folder reached by two paths), so the
/// descriptor is what is counted, and the watch is removed only when its last
/// holder lets go.
struct Watches {
    inotify: Inotify,
    by_wd: HashMap<Wd, Watch>,
}

struct Watch {
    /// The folder the watch's events name entries of. A folder renamed under the
    /// watch keeps the descriptor, so this follows the rename.
    dir: PathBuf,
    holders: usize,
}

/// Rename halves waiting for the other half. The kernel queues a rename's
/// MOVED_FROM and MOVED_TO back to back, but a read can fall between them, so a
/// MOVED_FROM waits through the drain after its own before it counts as a move to
/// somewhere unwatched, which reads as a delete.
#[derive(Default)]
struct Leaving {
    /// Each MOVED_FROM's cookie, old path, and whether it already waited through a
    /// drain. Never longer than MAX_MOVES.
    waiting: Vec<(u32, PathBuf, bool)>,
}

/// The most rename halves held waiting, and the most moves one drain reports. A
/// burst past either reads its remaining moves as deletes, which the re-check
/// against disk handles.
const MAX_MOVES: usize = 1024;

impl Leaving {
    fn leave(&mut self, cookie: u32, from: PathBuf) {
        if self.waiting.len() < MAX_MOVES {
            self.waiting.push((cookie, from, false));
        }
    }

    /// The old path of the rename the MOVED_TO with this cookie completes.
    fn arrive(&mut self, cookie: u32) -> Option<PathBuf> {
        let i = self.waiting.iter().position(|(c, _, _)| *c == cookie)?;
        Some(self.waiting.swap_remove(i).1)
    }

    /// Close a drain: let go of the halves that already waited through one, and
    /// keep this drain's for the next.
    fn end_drain(&mut self) {
        self.waiting.retain(|(_, _, waited)| !waited);
        for (_, _, waited) in &mut self.waiting {
            *waited = true;
        }
    }
}

/// The folder of one or more open files, with the watch it holds.
struct FileDir {
    wd: Wd,
    files: usize,
}

/// The active vault's root and the watch each of its folders holds.
struct VaultDirs {
    root: PathBuf,
    dirs: HashMap<PathBuf, Wd>,
}

impl Watches {
    /// Watch dir, or take another hold on its watch when the folder is watched
    /// already.
    #[expect(clippy::disallowed_methods, reason = "moves to the vault lane")]
    fn acquire(&mut self, dir: &Path) -> io::Result<Wd> {
        let wd = self.inotify.add_dir(dir)?;
        let watch = self.by_wd.entry(wd).or_insert(Watch {
            dir: PathBuf::new(),
            holders: 0,
        });
        // The latest path wins: a folder renamed since it was first watched is
        // reached by its new path now.
        if watch.dir != dir {
            watch.dir = dir.to_path_buf();
        }
        watch.holders += 1;
        Ok(wd)
    }

    /// Let go of one hold on a watch, removing it with the last one.
    fn release(&mut self, wd: Wd) {
        let Some(watch) = self.by_wd.get_mut(&wd) else {
            return;
        };
        watch.holders = watch.holders.saturating_sub(1);
        if watch.holders == 0 {
            self.by_wd.remove(&wd);
            self.inotify.rm(wd);
        }
    }
}

impl FileWatcher {
    /// Open a watcher. A kernel that refuses an inotify instance is not fatal:
    /// the watcher becomes a no-op and live detection is simply off.
    pub(crate) fn new() -> Self {
        let watches = match Inotify::new() {
            Ok(inotify) => Some(Watches {
                inotify,
                by_wd: HashMap::new(),
            }),
            Err(e) => {
                eprintln!("bnknotes: file watching disabled: {e}");
                None
            }
        };
        Self {
            watches,
            file_dirs: HashMap::new(),
            files: HashMap::new(),
            pass: 0,
            vault: None,
            leaving: Leaving::default(),
            buf: vec![0u8; 8192],
        }
    }

    /// The inotify fd to poll alongside the compositor socket, or None when
    /// watching is off (nothing to wait on).
    pub(crate) fn fd(&self) -> Option<RawFd> {
        self.watches.as_ref().map(|w| w.inotify.fd())
    }

    /// Watch every folder of the vault at root, or no vault folder with None.
    /// Switching vaults lets go of the last vault's folders, except those an open
    /// file still holds.
    pub(crate) fn set_vault(&mut self, root: Option<&Path>) {
        if self.watches.is_none() || self.vault.as_ref().map(|v| v.root.as_path()) == root {
            return;
        }
        if let Some(old) = self.vault.take()
            && let Some(watches) = self.watches.as_mut()
        {
            for wd in old.dirs.into_values() {
                watches.release(wd);
            }
        }
        self.vault = root.map(|root| VaultDirs {
            root: root.to_path_buf(),
            dirs: HashMap::new(),
        });
        self.rescan_vault();
    }

    /// Whether the given open-file paths are exactly the set already watched, so
    /// the caller can skip a reconcile (and its allocation) in the steady state.
    /// A no-op watcher (no inotify) always reports in sync, so nothing churns.
    ///
    /// The paths arrive per tab, so one note open in two panes is yielded twice.
    /// Stamping each entry with this pass and counting it only the first time is
    /// what makes the compare see a set rather than a multiset: a raw count would
    /// never match, and the reconcile would then run on every loop pass forever.
    pub(crate) fn watches_exactly<'a, I: Iterator<Item = &'a Path>>(&mut self, paths: I) -> bool {
        if self.watches.is_none() {
            return true;
        }
        self.pass += 1;
        let pass = self.pass;
        let mut distinct = 0;
        for p in paths {
            let Some(seen) = self.files.get_mut(p) else {
                return false;
            };
            if *seen != pass {
                *seen = pass;
                distinct += 1;
            }
        }
        distinct == self.files.len()
    }

    /// Reconcile the watched folders with the current set of open file paths:
    /// watch the folder of a newly opened file, and let go of a folder no open file
    /// needs any more. Idempotent, so it is safe to call on every open, close, or
    /// reload.
    pub(crate) fn sync<'a, I: Iterator<Item = &'a Path>>(&mut self, paths: I) {
        if self.watches.is_none() {
            return;
        }
        let desired: HashMap<PathBuf, u64> = paths.map(|p| (p.to_path_buf(), 0)).collect();
        let added: Vec<PathBuf> = desired
            .keys()
            .filter(|f| !self.files.contains_key(*f))
            .cloned()
            .collect();
        let removed: Vec<PathBuf> = self
            .files
            .keys()
            .filter(|f| !desired.contains_key(*f))
            .cloned()
            .collect();
        // Watch before letting go, so a folder shared by an outgoing and an incoming
        // file never drops to no holders in between.
        for f in added {
            self.watch_file(&f);
        }
        for f in removed {
            self.unwatch_file(&f);
        }
        self.files = desired;
    }

    /// Drain every queued event and say what it found. A watch the kernel dropped
    /// (its folder went away) is forgotten here so the next sync re-arms it, and a
    /// folder that appeared in the vault, or left it, is watched or let go of
    /// before this returns, so nothing made in it afterwards goes unseen.
    pub(crate) fn drain(&mut self) -> Changes {
        let mut changes = Changes::default();
        let Some(watches) = self.watches.as_mut() else {
            return changes;
        };
        let by_wd = &mut watches.by_wd;
        let leaving = &mut self.leaving;
        let mut rescan = false;
        let mut dropped: Vec<Wd> = Vec::new();
        let result = watches.inotify.for_each_event(&mut self.buf, |e| {
            if e.mask & IN_IGNORED != 0 {
                dropped.push(e.wd);
            }
            // A bare IGNORED is a drop confirming itself, not a reason to re-check.
            if e.mask & !IN_IGNORED == 0 {
                return;
            }
            changes.any = true;
            if e.mask & IN_Q_OVERFLOW != 0 {
                changes.listing = true;
                rescan = true;
                return;
            }
            if e.name.is_empty() {
                // The watched folder itself went away. Its parent reports that as
                // well, unless the folder is the vault's root.
                if e.mask & (IN_DELETE_SELF | IN_MOVE_SELF) != 0 {
                    changes.listing = true;
                    rescan = true;
                }
                return;
            }
            let is_dir = e.mask & IN_ISDIR != 0;
            let shown = e.name.to_str().is_some_and(|name| {
                !tree::is_hidden(name) && (is_dir || tree::is_markdown(Path::new(name)))
            });
            if e.mask & (IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO) != 0 && shown {
                changes.listing = true;
                rescan |= is_dir;
            }
            if e.mask & (IN_MOVED_FROM | IN_MOVED_TO) == 0 {
                return;
            }
            let Some(path) = by_wd.get(&e.wd).map(|w| w.dir.join(e.name)) else {
                return;
            };
            if e.mask & IN_MOVED_FROM != 0 {
                leaving.leave(e.cookie, path);
            } else if let Some(from) = leaving.arrive(e.cookie) {
                if is_dir {
                    // The watches inside a renamed folder stay on it, so the events
                    // still to come name entries by its new path.
                    for watch in by_wd.values_mut() {
                        if let Some(dir) = tree::renamed_path(&watch.dir, &from, &path) {
                            watch.dir = dir;
                        }
                    }
                }
                if changes.moves.len() < MAX_MOVES {
                    changes.moves.push(Moved { from, to: path });
                }
            }
        });
        leaving.end_drain();
        if let Err(e) = result {
            eprintln!("bnknotes: inotify drain failed: {e}");
        }
        for wd in dropped {
            self.forget_watch(wd);
        }
        if rescan {
            self.rescan_vault();
        }
        changes
    }

    /// Bring the vault's watches in line with its folders on disk: watch the ones
    /// that appeared, let go of the ones that are gone. A renamed folder is found
    /// under its new path and keeps the watch it had.
    fn rescan_vault(&mut self) {
        let (Some(watches), Some(vault)) = (self.watches.as_mut(), self.vault.as_mut()) else {
            return;
        };
        let found = vault_folders(&vault.root, Budget::VAULT);
        // Watch the new paths before letting go of the old ones, so a renamed
        // folder's watch, held under both for a moment, never drops to no holders.
        for dir in &found {
            if vault.dirs.contains_key(dir) {
                continue;
            }
            match watches.acquire(dir) {
                Ok(wd) => {
                    vault.dirs.insert(dir.clone(), wd);
                }
                // The per-user watch limit is spent: the folders past it go
                // unwatched, and the tree still re-reads on every click.
                Err(e) if e.kind() == io::ErrorKind::StorageFull => {
                    eprintln!(
                        "bnknotes: inotify watch limit reached, some folders of {} are not watched",
                        vault.root.display()
                    );
                    break;
                }
                // A folder gone since the walk listed it, or one that cannot be
                // read, which the tree cannot list either.
                Err(_) => {}
            }
        }
        let found: HashSet<&PathBuf> = found.iter().collect();
        vault.dirs.retain(|dir, wd| {
            let keep = found.contains(dir);
            if !keep {
                watches.release(*wd);
            }
            keep
        });
    }

    /// Begin watching file's folder, sharing a watch that already covers it.
    fn watch_file(&mut self, file: &Path) {
        let Some(watches) = self.watches.as_mut() else {
            return;
        };
        let dir = file_dir(file);
        if let Some(fd) = self.file_dirs.get_mut(dir) {
            fd.files += 1;
            return;
        }
        match watches.acquire(dir) {
            Ok(wd) => {
                self.file_dirs
                    .insert(dir.to_path_buf(), FileDir { wd, files: 1 });
            }
            Err(e) => eprintln!("bnknotes: cannot watch {}: {e}", dir.display()),
        }
    }

    /// Drop one reference to file's folder, letting go of its watch when the last
    /// open file there is gone.
    fn unwatch_file(&mut self, file: &Path) {
        let dir = file_dir(file);
        let Some(fd) = self.file_dirs.get_mut(dir) else {
            return;
        };
        fd.files = fd.files.saturating_sub(1);
        if fd.files == 0
            && let Some(fd) = self.file_dirs.remove(dir)
            && let Some(watches) = self.watches.as_mut()
        {
            watches.release(fd.wd);
        }
    }

    /// Forget a watch the kernel already dropped, along with every holder of it.
    /// The open files under it are forgotten too, so a later sync watches their
    /// folder afresh if it comes back.
    fn forget_watch(&mut self, wd: Wd) {
        let Some(watches) = self.watches.as_mut() else {
            return;
        };
        watches.by_wd.remove(&wd);
        if let Some(vault) = self.vault.as_mut() {
            vault.dirs.retain(|_, held| *held != wd);
        }
        let gone: Vec<PathBuf> = self
            .file_dirs
            .iter()
            .filter(|(_, fd)| fd.wd == wd)
            .map(|(dir, _)| dir.clone())
            .collect();
        for dir in &gone {
            self.file_dirs.remove(dir);
        }
        self.files
            .retain(|f, _| !gone.iter().any(|dir| file_dir(f) == dir));
    }
}

/// The folder an open file is watched through: its parent, or the current
/// directory for a bare name.
fn file_dir(file: &Path) -> &Path {
    match file.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// The vault's folders to watch, root first and breadth first: every folder the
/// tree can list, so hidden folders (.git, .trash) are skipped and links are not
/// followed. The walk keeps to the vault search's depth and folder limits, so a
/// root holding far more than notes cannot spend the user's inotify watches, and
/// the list never grows past the folder limit.
#[expect(clippy::disallowed_methods, reason = "moves to the vault lane")]
fn vault_folders(root: &Path, budget: Budget) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut queue = VecDeque::from([(root.to_path_buf(), 0)]);
    while let Some((dir, level)) = queue.pop_front() {
        let entries = if level < budget.depth {
            std::fs::read_dir(&dir).ok()
        } else {
            None
        };
        out.push(dir);
        for entry in entries.into_iter().flatten().flatten() {
            if out.len() + queue.len() >= budget.dirs {
                break;
            }
            let shown = entry
                .file_name()
                .to_str()
                .is_some_and(|n| !tree::is_hidden(n));
            if shown && entry.file_type().is_ok_and(|t| t.is_dir()) {
                queue.push_back((entry.path(), level + 1));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::watch::*;
    use std::fs;

    /// A fresh scratch directory per test, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bnknotes-watch-{}-{}",
                std::process::id(),
                name
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Drain until something arrives or the budget runs out (inotify delivery is
    /// asynchronous, so a single drain can miss a just-made change), folding every
    /// drain's findings into one.
    fn drained(w: &mut FileWatcher) -> Changes {
        let mut all = Changes::default();
        for _ in 0..200 {
            let c = w.drain();
            all.any |= c.any;
            all.listing |= c.listing;
            all.moves.extend(c.moves);
            if all.any {
                // A rename's two halves can straddle reads; give them a moment.
                std::thread::sleep(std::time::Duration::from_millis(10));
                let c = w.drain();
                all.listing |= c.listing;
                all.moves.extend(c.moves);
                return all;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        all
    }

    /// Wait out the events already queued, so the next drained call sees only what
    /// follows.
    fn settle(w: &mut FileWatcher) {
        std::thread::sleep(std::time::Duration::from_millis(20));
        w.drain();
    }

    fn watch_count(w: &FileWatcher) -> usize {
        w.watches.as_ref().unwrap().by_wd.len()
    }

    fn moved(from: &Path, to: &Path) -> Moved {
        Moved {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        }
    }

    #[test]
    fn watches_an_open_files_directory_and_reports_a_change() {
        let s = Scratch::new("open");
        let file = s.0.join("note.md");
        fs::write(&file, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.sync([file.as_path()].into_iter());

        fs::write(&file, b"changed").unwrap();
        assert!(
            drained(&mut w).any,
            "a change to a watched file must wake the watcher"
        );
    }

    #[test]
    fn a_closed_file_stops_being_watched() {
        let s = Scratch::new("close");
        let file = s.0.join("note.md");
        fs::write(&file, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.sync([file.as_path()].into_iter());
        // Close every tab: the folder watch is dropped.
        w.sync(std::iter::empty());
        assert_eq!(watch_count(&w), 0, "no folder should remain watched");

        settle(&mut w);
        fs::write(&file, b"changed").unwrap();
        // Nothing is watched, so no event arrives; one drain is enough.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !w.drain().any,
            "a change to an unwatched file must not wake the watcher"
        );
    }

    #[test]
    fn one_file_open_twice_still_reads_as_in_sync() {
        let s = Scratch::new("twice");
        let file = s.0.join("note.md");
        fs::write(&file, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.sync([file.as_path()].into_iter());
        // The same note open in both panes yields its path once per tab. The fast
        // path must still hold, or every loop pass would re-run the reconcile.
        assert!(
            w.watches_exactly([file.as_path(), file.as_path()].into_iter()),
            "a path yielded twice must count once against the watched set"
        );
        assert!(
            w.watches_exactly([file.as_path(), file.as_path()].into_iter()),
            "the compare must hold on every later pass too"
        );
    }

    #[test]
    fn a_changed_open_set_breaks_the_fast_path() {
        let s = Scratch::new("changed");
        let (a, b) = (s.0.join("a.md"), s.0.join("b.md"));
        fs::write(&a, b"a").unwrap();
        fs::write(&b, b"b").unwrap();

        let mut w = FileWatcher::new();
        w.sync([a.as_path()].into_iter());
        assert!(
            !w.watches_exactly([a.as_path(), b.as_path()].into_iter()),
            "a newly opened file must fall through to the reconcile"
        );
        assert!(
            !w.watches_exactly(std::iter::empty()),
            "a closed file must fall through to the reconcile"
        );
    }

    #[test]
    fn tabs_in_one_directory_share_a_single_watch() {
        let s = Scratch::new("share");
        let a = s.0.join("a.md");
        let b = s.0.join("b.md");
        fs::write(&a, b"a").unwrap();
        fs::write(&b, b"b").unwrap();

        let mut w = FileWatcher::new();
        w.sync([a.as_path(), b.as_path()].into_iter());
        assert_eq!(watch_count(&w), 1, "two files in a folder share one watch");

        // Closing one tab keeps the watch alive for the other.
        w.sync([b.as_path()].into_iter());
        assert_eq!(
            watch_count(&w),
            1,
            "the watch survives while a file remains"
        );
    }

    #[test]
    fn a_note_moved_between_vault_folders_is_reported_as_a_move() {
        // The destination holds no open file, so only the vault's watch on it can
        // complete the pair.
        let s = Scratch::new("vault-move");
        fs::create_dir_all(s.0.join("inbox")).unwrap();
        fs::create_dir_all(s.0.join("archive/2026")).unwrap();
        let note = s.0.join("inbox/note.md");
        fs::write(&note, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.set_vault(Some(&s.0));
        w.sync([note.as_path()].into_iter());

        let to = s.0.join("archive/2026/note.md");
        fs::rename(&note, &to).unwrap();
        let c = drained(&mut w);
        assert_eq!(c.moves, [moved(&note, &to)]);
        assert!(c.listing, "both folders' listings changed");
    }

    #[test]
    fn a_note_moved_out_of_the_vault_is_not_a_move() {
        let s = Scratch::new("vault-out");
        let vault = s.0.join("vault");
        let outside = s.0.join("outside");
        fs::create_dir_all(&vault).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let note = vault.join("note.md");
        fs::write(&note, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.set_vault(Some(&vault));
        fs::rename(&note, outside.join("note.md")).unwrap();
        let c = drained(&mut w);
        assert!(c.any && c.listing);
        assert!(c.moves.is_empty(), "nothing watched saw where it went");
    }

    #[test]
    fn a_folder_made_in_the_vault_is_watched_at_once() {
        let s = Scratch::new("vault-mkdir");
        let mut w = FileWatcher::new();
        w.set_vault(Some(&s.0));

        // The folder is watched by the drain that reports it, so a note made in it
        // afterwards is seen.
        fs::create_dir_all(s.0.join("projects")).unwrap();
        assert!(drained(&mut w).listing);
        settle(&mut w);
        fs::write(s.0.join("projects/plan.md"), b"x").unwrap();
        assert!(
            drained(&mut w).listing,
            "a note made in a new folder changes a listing"
        );
    }

    #[test]
    fn a_rename_inside_a_renamed_folder_names_the_new_path() {
        // A folder renamed, then a note inside it renamed in the same burst: the
        // second move is reported under the folder's new name, which is where an
        // open tab on the note has just gone.
        let s = Scratch::new("vault-chain");
        fs::create_dir_all(s.0.join("drafts")).unwrap();
        fs::write(s.0.join("drafts/a.md"), b"x").unwrap();

        let mut w = FileWatcher::new();
        w.set_vault(Some(&s.0));
        fs::rename(s.0.join("drafts"), s.0.join("posts")).unwrap();
        fs::rename(s.0.join("posts/a.md"), s.0.join("posts/b.md")).unwrap();
        let c = drained(&mut w);
        assert_eq!(
            c.moves,
            [
                moved(&s.0.join("drafts"), &s.0.join("posts")),
                moved(&s.0.join("posts/a.md"), &s.0.join("posts/b.md")),
            ]
        );

        // A later drain still names entries by the new path.
        settle(&mut w);
        fs::rename(s.0.join("posts/b.md"), s.0.join("posts/c.md")).unwrap();
        assert_eq!(
            drained(&mut w).moves,
            [moved(&s.0.join("posts/b.md"), &s.0.join("posts/c.md"))]
        );
    }

    #[test]
    fn hidden_folders_are_not_watched_and_do_not_wake() {
        let s = Scratch::new("vault-hidden");
        fs::create_dir_all(s.0.join(".git/objects")).unwrap();
        let mut w = FileWatcher::new();
        w.set_vault(Some(&s.0));
        assert_eq!(
            watch_count(&w),
            1,
            "only the root is a folder the tree lists"
        );

        fs::write(s.0.join(".git/objects/blob"), b"x").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!w.drain().any, "churn under a hidden folder wakes nothing");
    }

    #[test]
    fn leaving_a_vault_keeps_the_folder_an_open_file_shares_with_it() {
        // The vault and the open file hold one kernel watch between them. Letting go
        // of the vault must not take the file's watch with it.
        let s = Scratch::new("vault-shared");
        let note = s.0.join("note.md");
        fs::write(&note, b"x").unwrap();

        let mut w = FileWatcher::new();
        w.set_vault(Some(&s.0));
        w.sync([note.as_path()].into_iter());
        assert_eq!(watch_count(&w), 1, "one folder, one watch");

        w.set_vault(None);
        assert_eq!(watch_count(&w), 1, "the open file still holds the watch");
        settle(&mut w);
        fs::write(&note, b"changed").unwrap();
        assert!(drained(&mut w).any, "the open file is still watched");

        w.sync(std::iter::empty());
        assert_eq!(watch_count(&w), 0, "the last holder removes the watch");
    }

    #[test]
    fn a_rename_split_across_two_drains_still_pairs() {
        let mut l = Leaving::default();
        l.leave(7, PathBuf::from("/v/a.md"));
        l.end_drain();
        assert_eq!(
            l.arrive(7),
            Some(PathBuf::from("/v/a.md")),
            "the next drain completes it"
        );
        l.leave(8, PathBuf::from("/v/b.md"));
        l.end_drain();
        l.end_drain();
        assert_eq!(
            l.arrive(8),
            None,
            "a drain later it moved somewhere unwatched"
        );
        assert!(l.waiting.is_empty());

        // A burst of moves out of the vault holds no more than the cap.
        for cookie in 0..2 * MAX_MOVES as u32 {
            l.leave(cookie, PathBuf::from("/v/c.md"));
        }
        assert_eq!(l.waiting.len(), MAX_MOVES);
    }

    #[test]
    fn the_vault_walk_keeps_to_its_folder_and_depth_limits() {
        let s = Scratch::new("vault-budget");
        fs::create_dir_all(s.0.join("a/deep/deeper")).unwrap();
        for name in ["b", "c", "d"] {
            fs::create_dir_all(s.0.join(name)).unwrap();
        }
        fs::create_dir_all(s.0.join(".trash/old")).unwrap();

        let all = vault_folders(
            &s.0,
            Budget {
                depth: 32,
                dirs: 100,
                notes: 0,
            },
        );
        assert_eq!(
            all.len(),
            7,
            "root, a, a/deep, a/deep/deeper, b, c, d: {all:?}"
        );
        assert_eq!(all[0], s.0, "the root comes first");

        let shallow = vault_folders(
            &s.0,
            Budget {
                depth: 1,
                dirs: 100,
                notes: 0,
            },
        );
        assert_eq!(
            shallow.len(),
            5,
            "the root and its four folders: {shallow:?}"
        );

        let few = vault_folders(
            &s.0,
            Budget {
                depth: 32,
                dirs: 3,
                notes: 0,
            },
        );
        assert_eq!(few.len(), 3, "the folder limit caps the walk: {few:?}");
    }
}
