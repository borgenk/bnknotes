//! The vault lane: one inotify watch per folder, the walk that arms them and reads
//! each listing, and the settle window that turns a burst of events into one
//! answer. inotify can drop events, so open files are checked on disk too.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::index::{Caps, Cut, Listing};
use crate::lane::disk;
use crate::lane::{HELD_AFTER, Inbox, Lane, Next, Outbox, Wake};
use crate::platform::error::Result;
use crate::platform::ffi::PollSet;
use crate::platform::inotify::{
    Event as Raw, IN_CREATE, IN_DELETE, IN_DELETE_SELF, IN_IGNORED, IN_ISDIR, IN_MOVE_SELF,
    IN_MOVED_FROM, IN_MOVED_TO, IN_Q_OVERFLOW, Inotify, Wd,
};
use crate::tree;

/// Requests the lane's queue holds.
pub(crate) const QUEUE: usize = 16;

/// Answers the lane may have waiting. A full queue holds the lane until the frame
/// thread drains it.
const ANSWERS: usize = 32;

/// Most vault answers the frame thread takes in one pass of its loop.
pub(crate) const PER_PASS: usize = 4;

/// The settle window: an answer goes this long after the last event...
const SETTLE_QUIET: Duration = Duration::from_millis(100);

/// ...and no later than this after the first one it holds, so steady churn still
/// reaches the tree.
const SETTLE_MOST: Duration = Duration::from_secs(1);

/// Most folders one settle window re-reads. Past this the window re-walks the vault.
const MAX_NAMED: usize = 256;

/// Most folders one Touched answer names. Past this every open file checks.
const MAX_TOUCHED: usize = 256;

/// The most rename halves held waiting, and the most moves one drain reports. A
/// burst past either reads its remaining moves as deletes, which the re-check
/// against disk handles.
const MAX_MOVES: usize = 1024;

/// Most folders waiting for another read after storage failed theirs. Fewer than
/// MAX_NAMED, so reading them again does not by itself re-walk the vault.
const MAX_UNREAD: usize = 64;
const _: () = assert!(MAX_UNREAD < MAX_NAMED);

/// A folder whose read storage failed is read again this long after, and no more
/// than this many times in a row. Past that it keeps what it listed until an event
/// names it or the tree opens it.
const REREAD_AFTER: Duration = Duration::from_secs(2);
const REREADS: u8 = 5;

/// A batch of listings goes out at this many folders, this many entries, or this
/// long after its first folder, whichever comes first.
const BATCH_FOLDERS: usize = 256;
const BATCH_ENTRIES: usize = 16_384;
const BATCH_AGE: Duration = Duration::from_millis(50);

/// An entry renamed or moved between two watched folders, paired from the kernel's
/// MOVED_FROM and MOVED_TO events by the cookie they share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Moved {
    pub(crate) from: PathBuf,
    pub(crate) to: PathBuf,
}

/// One folder as a walk or a re-read found it.
#[derive(Debug, PartialEq)]
pub(crate) struct FolderListing {
    pub dir: Arc<Path>,
    pub listing: Arc<Listing>,
    /// The walk it belongs to. The frame thread drops the folders a finished walk
    /// did not read again.
    pub epoch: u32,
}

pub(crate) enum Request {
    /// Watch the vault at root in place of the last one, arming the open folders
    /// right after the root.
    Open {
        generation: u64,
        root: PathBuf,
        open: Vec<PathBuf>,
    },
    /// Watch exactly these folders for the open files. Not answered: the frame
    /// thread holds nothing waiting on it.
    WatchFiles { dirs: Vec<(PathBuf, FileWatch)> },
    /// Read dir next, ahead of the rest of the walk: a folder opened in the tree
    /// before the walk reached it.
    Prioritize { generation: u64, dir: PathBuf },
}

/// An answer, under the generation of the Open it belongs to.
pub(crate) struct Answer {
    generation: u64,
    event: Event,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Event {
    /// Folders read, in the order they were read.
    Folders(Vec<FolderListing>),
    /// Vault folders that are gone: their watch was dropped, or they could not be
    /// found when read again.
    Gone(Vec<Arc<Path>>),
    /// The renames and moves one drain paired, in the order they happened.
    Moves(Vec<Moved>),
    /// Folders an event named an entry of, so the open files in them check the disk.
    Touched(Vec<PathBuf>),
    /// Events were lost, or named more folders than one answer holds: every open
    /// file checks.
    TouchedAll,
    /// A walk ended: the folders and notes it read, where it stopped short, and
    /// how many folders storage failed to read. With any of those, what the walk
    /// did not reach keeps the listing it had.
    Walked {
        epoch: u32,
        folders: usize,
        notes: usize,
        cut: Option<Cut>,
        unread: usize,
    },
    /// An Open the vault had moved past by the time the lane reached it, or a walk
    /// stopped by the next one.
    Abandoned,
}

/// Read dir's listing: its folders and notes, hidden names left out, and no more
/// entries than the caps hold in all. A read that fails partway is an error, so a
/// part of a folder is never taken for all of it.
pub(crate) fn read_listing(dir: &Path, caps: Caps) -> io::Result<Listing> {
    let most = caps.notes + caps.folders;
    let mut items = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        if items.len() >= most {
            break;
        }
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if tree::is_hidden(name) {
            continue;
        }
        let is_dir = entry.file_type().is_ok_and(|t| t.is_dir());
        if is_dir || tree::is_markdown(Path::new(name)) {
            items.push((name.to_string(), is_dir));
        }
    }
    Ok(Listing::new(items))
}

/// What reading a vault folder came to.
enum FolderRead {
    Listed(Listing),
    /// Nothing is at the path, or what is there is no folder.
    Gone,
    /// Storage failed the read (a share that dropped, a stale handle). What the
    /// folder listed before still stands, and the folder is read again later.
    Failed,
}

/// The vault folders whose read storage failed, waiting to be read again.
#[derive(Default)]
struct Unread {
    /// Each folder and how many reads of it failed in a row. Never longer than
    /// MAX_UNREAD.
    dirs: Vec<(PathBuf, u8)>,
    due: Option<Instant>,
}

impl Unread {
    /// dir's read failed at now. A folder past its rereads is let go of.
    fn failed(&mut self, dir: &Path, now: Instant) {
        if let Some((_, failures)) = self.dirs.iter_mut().find(|(d, _)| d == dir) {
            *failures += 1;
        } else if self.dirs.len() < MAX_UNREAD {
            self.dirs.push((dir.to_path_buf(), 1));
        }
        self.dirs.retain(|(_, failures)| *failures <= REREADS);
        if !self.dirs.is_empty() {
            self.due.get_or_insert(now + REREAD_AFTER);
        }
    }

    /// The folders in named were read again, all but those in failed.
    fn took(&mut self, named: &[PathBuf], failed: &[PathBuf], now: Instant) {
        self.dirs
            .retain(|(dir, _)| !named.contains(dir) || failed.contains(dir));
        for dir in failed {
            self.failed(dir, now);
        }
        if self.dirs.is_empty() {
            self.due = None;
        }
    }

    /// The vault is walked again from now. The folders waiting keep their counts,
    /// so a walk between two failed reads does not start the count over, and those
    /// the walk does not reach are read when the wait has run.
    fn rewalked(&mut self, now: Instant) {
        if !self.dirs.is_empty() {
            self.due.get_or_insert(now + REREAD_AFTER);
        }
    }

    /// Whether the wait has run by now, ending it if so.
    fn fired(&mut self, now: Instant) -> bool {
        self.due.take_if(|due| now >= *due).is_some()
    }

    fn deadline(&self) -> Option<Instant> {
        self.due
    }

    /// Carry the folders under from to to.
    fn follow(&mut self, from: &Path, to: &Path) {
        for (dir, _) in &mut self.dirs {
            if let Some(new) = tree::renamed_path(dir, from, to) {
                *dir = new;
            }
        }
    }
}

/// Listings waiting to go out together.
#[derive(Default)]
struct Batch {
    folders: Vec<FolderListing>,
    entries: usize,
    first: Option<Instant>,
}

impl Batch {
    fn push(&mut self, folder: FolderListing, now: Instant) {
        self.entries += folder.listing.len();
        self.first.get_or_insert(now);
        self.folders.push(folder);
    }

    fn due(&self, now: Instant) -> bool {
        self.folders.len() >= BATCH_FOLDERS
            || self.entries >= BATCH_ENTRIES
            || self.first.is_some_and(|first| now >= first + BATCH_AGE)
    }

    fn take(&mut self) -> Option<Vec<FolderListing>> {
        if self.folders.is_empty() {
            return None;
        }
        self.entries = 0;
        self.first = None;
        Some(std::mem::take(&mut self.folders))
    }
}

/// The folders events named an entry of since the last answer, for the open files
/// in them to check the disk.
#[derive(Default)]
struct Touched {
    dirs: Vec<PathBuf>,
    all: bool,
}

impl Touched {
    fn add(&mut self, dir: &Path) {
        if self.all || self.dirs.iter().any(|d| d == dir) {
            return;
        }
        if self.dirs.len() >= MAX_TOUCHED {
            self.everything();
            return;
        }
        self.dirs.push(dir.to_path_buf());
    }

    fn everything(&mut self) {
        self.all = true;
        self.dirs.clear();
    }

    fn is_empty(&self) -> bool {
        !self.all && self.dirs.is_empty()
    }

    fn take(&mut self) -> Option<Event> {
        if std::mem::take(&mut self.all) {
            return Some(Event::TouchedAll);
        }
        (!self.dirs.is_empty()).then(|| Event::Touched(std::mem::take(&mut self.dirs)))
    }
}

/// When the events held so far go out: SETTLE_QUIET after the last, and
/// SETTLE_MOST after the first at the latest. The clock is a parameter.
#[derive(Default)]
pub(crate) struct Settle {
    first: Option<Instant>,
    due: Option<Instant>,
}

impl Settle {
    pub fn touch(&mut self, now: Instant) {
        let first = *self.first.get_or_insert(now);
        self.due = Some((now + SETTLE_QUIET).min(first + SETTLE_MOST));
    }

    /// Whether the window has closed by now, opening a new one if so.
    pub fn fired(&mut self, now: Instant) -> bool {
        if self.due.is_some_and(|due| now >= due) {
            *self = Self::default();
            return true;
        }
        false
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.due
    }
}

/// The kernel watches and how many holders keep each. The kernel hands back the
/// same descriptor for a folder watched twice, so the descriptor is what is
/// counted, and the watch is removed when its last holder lets go.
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

impl Watches {
    /// Watch dir, or take another hold on its watch when the folder is watched
    /// already.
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

/// Rename halves waiting for the other half. A read can fall between a rename's
/// MOVED_FROM and MOVED_TO, so a MOVED_FROM waits through one more drain before
/// it counts as a move out of the watched folders.
#[derive(Default)]
struct Leaving {
    /// Each MOVED_FROM's cookie, old path, and whether it already waited through a
    /// drain. Never longer than MAX_MOVES.
    waiting: Vec<(u32, PathBuf, bool)>,
}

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

/// A vault folder a walk read: its watch, None when the watch limit was spent or
/// the folder could not be watched, and the walk that last read the folder.
#[derive(Clone, Copy)]
struct Armed {
    wd: Option<Wd>,
    walk: u32,
}

/// The active vault's root and the folders read in it, each with its watch.
struct VaultDirs {
    root: PathBuf,
    dirs: HashMap<PathBuf, Armed>,
}

/// What arming one vault folder came to.
#[derive(PartialEq, Eq)]
enum Arm {
    Armed,
    /// The per-user watch limit is spent.
    Limit,
    /// The vault already has its most folders watched.
    Full,
    /// No inotify, or a folder gone since it was listed, or one that cannot be
    /// read, which the tree cannot list either.
    Failed,
}

/// How an open file's folder is watched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileWatch {
    /// A file of the vault open: its folder is watched, armed if it is not yet.
    Arm,
    /// A file a vault switch left behind, on storage that may have stopped
    /// answering: a watch the thread already holds stays, and none is armed, since
    /// arming one there would hold the lane for the vault opened.
    Keep,
}

/// The lane's watches: the vault's folders and the open files' folders.
struct Watcher {
    /// The kernel watches, or None when the kernel would not grant an inotify
    /// instance. The lane then walks with no watch, and the editor leans on the
    /// save-time guard alone.
    watches: Option<Watches>,
    /// The open files' folders as the last WatchFiles named them, the watch each
    /// holds (None for one not watched) and how it is watched.
    file_dirs: HashMap<PathBuf, (Option<Wd>, FileWatch)>,
    vault: Option<VaultDirs>,
    leaving: Leaving,
    /// Reusable read buffer, so draining a burst of events allocates nothing.
    buf: Vec<u8>,
    /// Every folder read, in order, for the tests to see what a step cost.
    #[cfg(test)]
    read: Vec<PathBuf>,
    /// A per-user watch limit for the tests: past this many kernel watches, a new
    /// one is refused as the kernel refuses it.
    #[cfg(test)]
    watch_limit: Option<usize>,
    /// Folders whose read fails for the tests, as storage that dropped fails it.
    #[cfg(test)]
    failing: Vec<PathBuf>,
}

impl Watcher {
    fn new() -> Self {
        Self {
            watches: None,
            file_dirs: HashMap::new(),
            vault: None,
            leaving: Leaving::default(),
            buf: vec![0u8; 8192],
            #[cfg(test)]
            read: Vec::new(),
            #[cfg(test)]
            watch_limit: None,
            #[cfg(test)]
            failing: Vec::new(),
        }
    }

    /// Open the inotify instance. A kernel that refuses one is not fatal: the
    /// watcher arms nothing and live detection is off.
    fn open(&mut self) {
        match Inotify::new() {
            Ok(inotify) => {
                self.watches = Some(Watches {
                    inotify,
                    by_wd: HashMap::new(),
                });
            }
            Err(e) => eprintln!("bnknotes: file watching disabled: {e}"),
        }
    }

    fn fd(&self) -> Option<RawFd> {
        self.watches.as_ref().map(|w| w.inotify.fd())
    }

    fn root(&self) -> Option<&Path> {
        self.vault.as_ref().map(|v| v.root.as_path())
    }

    /// Read the vault folder dir. One the user may not read lists nothing.
    fn read(&mut self, dir: &Path, caps: Caps) -> FolderRead {
        #[cfg(test)]
        self.read.push(dir.to_path_buf());
        let listing = read_listing(dir, caps);
        #[cfg(test)]
        let listing = match self.failing.iter().any(|d| d == dir) {
            true => Err(io::Error::from_raw_os_error(5)),
            false => listing,
        };
        match listing {
            Ok(listing) => FolderRead::Listed(listing),
            Err(e) => match e.kind() {
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => FolderRead::Gone,
                io::ErrorKind::PermissionDenied => FolderRead::Listed(Listing::default()),
                _ => {
                    eprintln!("bnknotes: cannot read {}: {e}", dir.display());
                    FolderRead::Failed
                }
            },
        }
    }

    /// Watch the vault at root from now on. The last vault's folders are let go
    /// of, except those an open file still holds.
    fn set_vault(&mut self, root: &Path) {
        if let Some(old) = self.vault.take()
            && let Some(watches) = self.watches.as_mut()
        {
            for wd in old.dirs.into_values().filter_map(|armed| armed.wd) {
                watches.release(wd);
            }
        }
        self.vault = Some(VaultDirs {
            root: root.to_path_buf(),
            dirs: HashMap::new(),
        });
    }

    /// Whether walk has read dir already.
    fn visited(&self, dir: &Path, walk: u32) -> bool {
        self.vault
            .as_ref()
            .and_then(|v| v.dirs.get(dir))
            .is_some_and(|armed| armed.walk == walk)
    }

    /// Keep the vault folder dir as read by walk, unless the vault already keeps
    /// most folders. It is watched, when it is not yet, unless spent says the
    /// watch limit is used up.
    fn arm(&mut self, dir: &Path, walk: u32, most: usize, spent: bool) -> Arm {
        let Some(vault) = self.vault.as_mut() else {
            return Arm::Failed;
        };
        let held = match vault.dirs.get(dir) {
            Some(armed) => armed.wd,
            None if vault.dirs.len() >= most => return Arm::Full,
            None => None,
        };
        let (wd, arm) = match (held, self.watches.as_mut()) {
            (Some(wd), _) => (Some(wd), Arm::Armed),
            (None, _) if spent => (None, Arm::Armed),
            (None, None) => (None, Arm::Failed),
            #[cfg(test)]
            (None, Some(watches)) if self.watch_limit.is_some_and(|n| watches.by_wd.len() >= n) => {
                (None, Arm::Limit)
            }
            (None, Some(watches)) => match watches.acquire(dir) {
                Ok(wd) => (Some(wd), Arm::Armed),
                Err(e) if e.kind() == io::ErrorKind::StorageFull => (None, Arm::Limit),
                Err(_) => (None, Arm::Failed),
            },
        };
        match vault.dirs.get_mut(dir) {
            Some(armed) => *armed = Armed { wd, walk },
            None => {
                vault.dirs.insert(dir.to_path_buf(), Armed { wd, walk });
            }
        }
        arm
    }

    /// Watch the vault folder dir if it is kept with no watch: one that could not
    /// be watched when a walk reached it, and is read now.
    fn rewatch(&mut self, dir: &Path) {
        let (Some(watches), Some(vault)) = (self.watches.as_mut(), self.vault.as_mut()) else {
            return;
        };
        #[cfg(test)]
        if self.watch_limit.is_some_and(|n| watches.by_wd.len() >= n) {
            return;
        }
        if let Some(armed) = vault.dirs.get_mut(dir)
            && armed.wd.is_none()
            && let Ok(wd) = watches.acquire(dir)
        {
            armed.wd = Some(wd);
        }
    }

    /// Forget the vault folder dir, read with no watch and gone since: no event
    /// will report it.
    fn forget_unwatched(&mut self, dir: &Path) {
        if let Some(vault) = self.vault.as_mut()
            && vault.dirs.get(dir).is_some_and(|armed| armed.wd.is_none())
        {
            vault.dirs.remove(dir);
        }
    }

    /// How many vault folders are kept as read, watched or not.
    fn armed(&self) -> usize {
        self.vault.as_ref().map_or(0, |v| v.dirs.len())
    }

    /// Watch exactly dirs for the open files. Each new folder is watched before an
    /// old one is let go of, so a folder shared by an outgoing and an incoming file
    /// never drops to no holders in between.
    fn watch_files(&mut self, dirs: Vec<(PathBuf, FileWatch)>) {
        let Some(watches) = self.watches.as_mut() else {
            return;
        };
        let mut next = HashMap::with_capacity(dirs.len());
        for (dir, how) in dirs {
            let held = self.file_dirs.remove(&dir).and_then(|(wd, _)| wd);
            let wd = match (held, how) {
                (Some(wd), _) => Some(wd),
                (None, FileWatch::Arm) => watch_file_dir(watches, &dir),
                (None, FileWatch::Keep) => None,
            };
            next.insert(dir, (wd, how));
        }
        for wd in self.file_dirs.drain().filter_map(|(_, (wd, _))| wd) {
            watches.release(wd);
        }
        self.file_dirs = next;
    }

    /// Watch again the open files' folders whose watch the kernel dropped, for a
    /// folder removed and made again.
    fn rearm_files(&mut self) {
        let Some(watches) = self.watches.as_mut() else {
            return;
        };
        for (dir, (wd, how)) in &mut self.file_dirs {
            if wd.is_none() && *how == FileWatch::Arm {
                *wd = watch_file_dir(watches, dir);
            }
        }
    }

    /// Forget a watch the kernel already dropped, along with every holder of it,
    /// adding the vault folders it watched to gone.
    fn forget(&mut self, wd: Wd, gone: &mut Vec<Arc<Path>>) {
        let Some(watches) = self.watches.as_mut() else {
            return;
        };
        watches.by_wd.remove(&wd);
        if let Some(vault) = self.vault.as_mut() {
            let from = gone.len();
            vault.dirs.retain(|dir, armed| {
                let keep = armed.wd != Some(wd);
                if !keep {
                    gone.push(Arc::from(dir.as_path()));
                }
                keep
            });
            // The folders read beneath them with no watch went with them, and no
            // event of their own says so.
            let removed = &gone[from..];
            if !removed.is_empty() {
                vault.dirs.retain(|dir, armed| {
                    armed.wd.is_some() || !removed.iter().any(|top| dir.starts_with(top))
                });
            }
        }
        for (held, _) in self.file_dirs.values_mut() {
            if *held == Some(wd) {
                *held = None;
            }
        }
    }

    /// Carry the vault folders under from, renamed to to, keeping their watches. A
    /// folder moved out of the vault, or to where the tree lists nothing, is let
    /// go of instead.
    fn follow(&mut self, from: &Path, to: &Path) {
        let (Some(watches), Some(vault)) = (self.watches.as_mut(), self.vault.as_mut()) else {
            return;
        };
        let under: Vec<PathBuf> = vault
            .dirs
            .keys()
            .filter(|dir| dir.starts_with(from))
            .cloned()
            .collect();
        for dir in under {
            let Some(armed) = vault.dirs.remove(&dir) else {
                continue;
            };
            let new = tree::renamed_path(&dir, from, to)
                .filter(|new| tree::shown_below(&vault.root, new));
            match new {
                Some(new) => {
                    // A walk that reached the new path first armed it, holding the
                    // same watch once more, and marked it as read by that walk.
                    let mut armed = armed;
                    if let Some(old) = vault.dirs.remove(&new) {
                        if let Some(wd) = old.wd {
                            watches.release(wd);
                        }
                        armed.walk = old.walk;
                    }
                    vault.dirs.insert(new, armed);
                }
                None => {
                    if let Some(wd) = armed.wd {
                        watches.release(wd);
                    }
                }
            }
        }
    }

    /// Read each named vault folder again: its listing goes to listings, new
    /// subfolders to fresh, and watched subfolders it no longer lists are let go.
    /// A folder that is gone goes to gone, one whose read failed to failed.
    fn reconcile(
        &mut self,
        named: &[PathBuf],
        caps: Caps,
        listings: &mut Vec<(PathBuf, Listing)>,
        fresh: &mut Vec<PathBuf>,
        gone: &mut Vec<Arc<Path>>,
        failed: &mut Vec<PathBuf>,
    ) {
        let Some(root) = self.root().map(Path::to_path_buf) else {
            return;
        };
        let mut released = Vec::new();
        let start = listings.len();
        for dir in named {
            if !dir.starts_with(&root) {
                continue;
            }
            let listing = match self.read(dir, caps) {
                FolderRead::Listed(listing) => listing,
                FolderRead::Gone => {
                    // A folder whose watch is already dropped was reported gone then.
                    if self
                        .vault
                        .as_ref()
                        .is_some_and(|v| v.dirs.contains_key(dir))
                    {
                        released.push(dir.clone());
                        gone.push(Arc::from(dir.as_path()));
                    }
                    continue;
                }
                FolderRead::Failed => {
                    failed.push(dir.clone());
                    continue;
                }
            };
            self.rewatch(dir);
            let Some(vault) = self.vault.as_ref() else {
                return;
            };
            let mut child = dir.clone();
            for name in listing.folders() {
                child.push(name);
                if !vault.dirs.contains_key(&child) {
                    fresh.push(child.clone());
                }
                child.pop();
            }
            listings.push((dir.clone(), listing));
        }
        if let Some(vault) = self.vault.as_ref() {
            let read: HashMap<&Path, &Listing> = listings[start..]
                .iter()
                .map(|(dir, listing)| (dir.as_path(), listing))
                .collect();
            for watched in vault.dirs.keys() {
                if let (Some(parent), Some(name)) = (
                    watched.parent(),
                    watched.file_name().and_then(|n| n.to_str()),
                ) && read.get(parent).is_some_and(|l| !l.has(name, true))
                {
                    released.push(watched.clone());
                }
            }
        }
        self.release_under(&released);
    }

    /// Let go of every vault folder at or under one of tops.
    fn release_under(&mut self, tops: &[PathBuf]) {
        if tops.is_empty() {
            return;
        }
        let (Some(watches), Some(vault)) = (self.watches.as_mut(), self.vault.as_mut()) else {
            return;
        };
        vault.dirs.retain(|dir, armed| {
            let keep = !tops.iter().any(|top| dir.starts_with(top));
            if let (false, Some(wd)) = (keep, armed.wd) {
                watches.release(wd);
            }
            keep
        });
    }

    /// Let go of the vault folders walk did not read: after a full re-walk, the
    /// folders gone while events were lost.
    fn release_unvisited(&mut self, walk: u32) {
        let (Some(watches), Some(vault)) = (self.watches.as_mut(), self.vault.as_mut()) else {
            return;
        };
        vault.dirs.retain(|_, armed| {
            let keep = armed.walk == walk;
            if let (false, Some(wd)) = (keep, armed.wd) {
                watches.release(wd);
            }
            keep
        });
    }
}

/// Watch an open file's folder, or None with a message when it cannot be.
fn watch_file_dir(watches: &mut Watches, dir: &Path) -> Option<Wd> {
    watches
        .acquire(dir)
        .map_err(|e| eprintln!("bnknotes: cannot watch {}: {e}", dir.display()))
        .ok()
}

/// The folder an open file is watched through: its parent, or the current
/// directory for a bare name.
pub(crate) fn file_dir(file: &Path) -> &Path {
    match file.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// What one step of a walk did.
#[derive(Debug, PartialEq)]
pub(crate) enum Step {
    /// A folder armed, with its listing, or with None for one gone since its
    /// parent listed it or past the note cap.
    Read(Option<(PathBuf, Listing)>),
    /// Storage failed the folder's read, so it is not listed yet.
    Unread(PathBuf),
    /// The folder was read earlier in the same walk, or is past the depth cap.
    Skipped,
    /// The vault has its most folders watched; the folder is not.
    Full,
    Done,
}

/// A folder waiting for a walk to read it, level folders below the root.
struct Queued {
    dir: PathBuf,
    level: usize,
    /// The tree asked for it, holding no listing of it: it is read even where
    /// this walk went already, as a folder whose read failed there is.
    asked: bool,
}

/// A breadth-first walk of vault folders that arms and reads one folder per step.
/// Hidden folders are skipped, links are not followed, and the queue stays within
/// the folder limit. Past the watch limit it reads without watching.
#[derive(Default)]
pub(crate) struct Walker {
    queue: VecDeque<Queued>,
    /// Most folders this walk reads and queues together.
    limit: usize,
    caps: Caps,
    read: usize,
    notes: usize,
    cut: Option<Cut>,
    /// The watch limit was reached in this walk, so it arms nothing more.
    spent: bool,
    /// The folders whose read storage failed in this walk.
    unread: usize,
}

impl Walker {
    /// A walk of the vault at root: the root first, then the open folders inside
    /// it, then everything else breadth first.
    pub fn seed(root: &Path, open: &[PathBuf], caps: Caps) -> Self {
        let mut queue = VecDeque::new();
        queue.push_back(Queued {
            dir: root.to_path_buf(),
            level: 0,
            asked: false,
        });
        for dir in open {
            if queue.len() >= caps.folders {
                break;
            }
            if let Ok(below) = dir.strip_prefix(root)
                && !below.as_os_str().is_empty()
            {
                let level = below.components().count().min(caps.depth);
                queue.push_back(Queued {
                    dir: dir.clone(),
                    level,
                    asked: false,
                });
            }
        }
        Self {
            queue,
            limit: caps.folders,
            caps,
            ..Self::default()
        }
    }

    /// Add the subtrees under dirs, folders of the vault at root that appeared
    /// since it was walked, with room for that many more folders in all.
    fn add(&mut self, root: &Path, dirs: Vec<PathBuf>, room: usize, caps: Caps) {
        if self.queue.is_empty() {
            // A new round of walks: what earlier ones counted no longer applies.
            *self = Self::default();
        }
        self.caps = caps;
        // The folders still queued take their part of the room.
        self.limit = self.read + room;
        for dir in dirs {
            if self.read + self.queue.len() >= self.limit {
                self.cut = Some(Cut::Folders);
                break;
            }
            if let Ok(below) = dir.strip_prefix(root) {
                let level = below.components().count();
                self.queue.push_back(Queued {
                    dir,
                    level,
                    asked: false,
                });
            }
        }
    }

    /// Read dir next, a folder of the vault at root.
    fn prioritize(&mut self, root: &Path, dir: PathBuf) {
        let Ok(below) = dir.strip_prefix(root) else {
            return;
        };
        let level = below.components().count().min(self.caps.depth);
        self.queue.retain(|queued| queued.dir != dir);
        self.queue.push_front(Queued {
            dir,
            level,
            asked: true,
        });
    }

    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Carry the queued folders under from to to.
    fn follow(&mut self, from: &Path, to: &Path) {
        for queued in &mut self.queue {
            if let Some(new) = tree::renamed_path(&queued.dir, from, to) {
                queued.dir = new;
            }
        }
    }

    /// Arm and read the next folder, and queue its subfolders.
    fn step(&mut self, watcher: &mut Watcher, walk: u32) -> Step {
        let Some(Queued { dir, level, asked }) = self.queue.pop_front() else {
            return Step::Done;
        };
        if level > self.caps.depth || (!asked && watcher.visited(&dir, walk)) {
            return Step::Skipped;
        }
        // Armed before it is read, so an entry made after the read still wakes.
        // Past the watch limit the folder is kept as read all the same, so the
        // walk does not read it twice.
        match watcher.arm(&dir, walk, self.caps.folders, self.spent) {
            Arm::Limit => self.spent = true,
            Arm::Full => {
                self.cut = Some(Cut::Folders);
                return Step::Full;
            }
            Arm::Armed | Arm::Failed => {}
        }
        self.read += 1;
        let listing = match watcher.read(&dir, self.caps) {
            FolderRead::Listed(listing) => listing,
            FolderRead::Gone => {
                watcher.forget_unwatched(&dir);
                return Step::Read(None);
            }
            FolderRead::Failed => {
                self.unread += 1;
                return Step::Unread(dir);
            }
        };
        self.notes += listing.notes();
        if self.notes > self.caps.notes {
            self.cut = Some(Cut::Notes);
            self.queue.clear();
            return Step::Read(None);
        }
        if level < self.caps.depth {
            for name in listing.folders() {
                if self.read + self.queue.len() >= self.limit {
                    self.cut = Some(Cut::Folders);
                    break;
                }
                self.queue.push_back(Queued {
                    dir: dir.join(name),
                    level: level + 1,
                    asked: false,
                });
            }
        }
        Step::Read(Some((dir, listing)))
    }
}

/// The open vault's walk.
struct Walk {
    generation: u64,
    walker: Walker,
}

/// The events of one drain, as each is read.
struct Sink<'a> {
    by_wd: &'a mut HashMap<Wd, Watch>,
    leaving: &'a mut Leaving,
    root: Option<&'a Path>,
    touched: &'a mut Touched,
    named: &'a mut Vec<PathBuf>,
    rewalk: &'a mut bool,
    moves: Vec<Moved>,
    /// Folders renamed inside the watched set, whose vault watches follow.
    dir_moves: Vec<Moved>,
    dropped: Vec<Wd>,
}

impl Sink<'_> {
    fn take(&mut self, e: Raw<'_>) {
        if e.mask & IN_IGNORED != 0 {
            self.dropped.push(e.wd);
        }
        // A bare IGNORED is a drop confirming itself, not a reason to re-check.
        if e.mask & !IN_IGNORED == 0 {
            return;
        }
        if e.mask & IN_Q_OVERFLOW != 0 {
            self.touched.everything();
            *self.rewalk = true;
            return;
        }
        let Some(dir) = self.by_wd.get(&e.wd).map(|w| w.dir.as_path()) else {
            return;
        };
        if e.name.is_empty() {
            // The watched folder itself went away. Its parent reports that as well,
            // unless the folder is the vault's root.
            if e.mask & (IN_DELETE_SELF | IN_MOVE_SELF) != 0 && self.root == Some(dir) {
                self.touched.everything();
                name(self.named, self.rewalk, dir);
            }
            return;
        }
        let is_dir = e.mask & IN_ISDIR != 0;
        if is_dir && e.mask & (IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO) != 0 {
            // Open files anywhere beneath a folder that went away or came back check
            // the disk.
            self.touched.everything();
        } else {
            self.touched.add(dir);
        }
        let shown = e.name.to_str().is_some_and(|name| {
            !tree::is_hidden(name) && (is_dir || tree::is_markdown(Path::new(name)))
        });
        if e.mask & (IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO) != 0
            && shown
            && self.root.is_some_and(|root| tree::shown_below(root, dir))
        {
            name(self.named, self.rewalk, dir);
        }
        if e.mask & (IN_MOVED_FROM | IN_MOVED_TO) == 0 {
            return;
        }
        let path = dir.join(e.name);
        if e.mask & IN_MOVED_FROM != 0 {
            // The file a save stages its bytes in, leaving for its target's name:
            // the target changed, and nothing was renamed.
            let temporary = !is_dir && e.name.to_str().is_some_and(disk::is_save_temp);
            if !temporary {
                self.leaving.leave(e.cookie, path);
            }
        } else if let Some(from) = self.leaving.arrive(e.cookie) {
            if is_dir {
                // The watches inside a renamed folder stay on it, so the events
                // still to come name entries by its new path.
                for watch in self.by_wd.values_mut() {
                    if let Some(dir) = tree::renamed_path(&watch.dir, &from, &path) {
                        watch.dir = dir;
                    }
                }
                if self.dir_moves.len() < MAX_MOVES {
                    self.dir_moves.push(Moved {
                        from: from.clone(),
                        to: path.clone(),
                    });
                }
            }
            if self.moves.len() < MAX_MOVES {
                self.moves.push(Moved { from, to: path });
            }
        }
    }
}

/// Mark dir for a re-read when the settle window closes. Past MAX_NAMED folders
/// the window re-walks the vault instead.
fn name(named: &mut Vec<PathBuf>, rewalk: &mut bool, dir: &Path) {
    if named.iter().any(|n| n == dir) {
        return;
    }
    if named.len() >= MAX_NAMED {
        *rewalk = true;
        return;
    }
    named.push(dir.to_path_buf());
}

/// The vault lane's thread: the watches, the walk, the settle window.
pub(crate) struct Core {
    /// The frame thread's vault generation, read before every folder a walk reads.
    current: Arc<AtomicU64>,
    /// The generation of the vault watched now.
    generation: u64,
    caps: Caps,
    watcher: Watcher,
    /// Bumped by every walk of the whole vault, to mark the folders it read. A
    /// listing goes out under it as its epoch.
    walks: u32,
    walk: Option<Walk>,
    /// The subtrees of folders that appeared, and folders asked for while no walk
    /// runs, walked ahead of the vault's walk.
    fresh: Walker,
    batch: Batch,
    settle: Settle,
    /// The folders events named since the settle window opened.
    named: Vec<PathBuf>,
    /// Events were lost, or too many folders named: the window re-walks the vault.
    rewalk: bool,
    touched: Touched,
    unread: Unread,
}

impl Core {
    pub fn new(current: Arc<AtomicU64>) -> Self {
        Self {
            current,
            generation: 0,
            caps: Caps::VAULT,
            watcher: Watcher::new(),
            walks: 0,
            walk: None,
            fresh: Walker::default(),
            batch: Batch::default(),
            settle: Settle::default(),
            named: Vec::new(),
            rewalk: false,
            touched: Touched::default(),
            unread: Unread::default(),
        }
    }

    fn walking(&self) -> bool {
        self.walk.is_some() || !self.fresh.is_empty()
    }

    fn answer(&self, out: &Outbox<Answer>, event: Event) {
        out.send(Answer {
            generation: self.generation,
            event,
        });
    }

    /// Send the listings waiting, ahead of any answer that must follow them.
    fn send_batch(&mut self, out: &Outbox<Answer>) {
        if let Some(folders) = self.batch.take() {
            self.answer(out, Event::Folders(folders));
        }
    }

    /// End the running walk with Abandoned, its listings read so far sent first.
    fn abandon(&mut self, out: &Outbox<Answer>) {
        if let Some(walk) = self.walk.take() {
            self.send_batch(out);
            out.send(Answer {
                generation: walk.generation,
                event: Event::Abandoned,
            });
        }
    }

    fn open(&mut self, generation: u64, root: &Path, open: &[PathBuf], out: &Outbox<Answer>) {
        self.abandon(out);
        self.send_batch(out);
        if generation != self.current.load(Ordering::SeqCst) {
            out.send(Answer {
                generation,
                event: Event::Abandoned,
            });
            return;
        }
        self.generation = generation;
        self.watcher.set_vault(root);
        self.fresh = Walker::default();
        self.settle = Settle::default();
        self.named.clear();
        self.rewalk = false;
        self.touched = Touched::default();
        self.unread = Unread::default();
        self.start_walk(open);
    }

    /// Walk the whole vault from the root, the open folders first.
    fn start_walk(&mut self, open: &[PathBuf]) {
        let Some(root) = self.watcher.root() else {
            return;
        };
        self.walks = self.walks.wrapping_add(1);
        self.walk = Some(Walk {
            generation: self.generation,
            walker: Walker::seed(root, open, self.caps),
        });
    }

    /// Read dir next. Ahead of the vault's walk while one runs, or on its own.
    fn prioritize(&mut self, generation: u64, dir: PathBuf) {
        if generation != self.generation {
            return;
        }
        let Some(root) = self.watcher.root().map(Path::to_path_buf) else {
            return;
        };
        if !dir.starts_with(&root) {
            return;
        }
        match self.walk.as_mut() {
            Some(walk) => walk.walker.prioritize(&root, dir),
            None => {
                let room = self.caps.folders.saturating_sub(self.watcher.armed());
                self.fresh.add(&root, Vec::new(), room, self.caps);
                self.fresh.prioritize(&root, dir);
            }
        }
    }

    /// Hold a listing for the next batch, sending the batch once it is due.
    fn keep(&mut self, dir: PathBuf, listing: Listing, now: Instant, out: &Outbox<Answer>) {
        let folder = FolderListing {
            dir: Arc::from(dir),
            listing: Arc::new(listing),
            epoch: self.walks,
        };
        self.batch.push(folder, now);
        if self.batch.due(now) {
            self.send_batch(out);
        }
    }

    /// One folder of whatever walk is in progress: a new folder's subtree first,
    /// then the vault's walk. current is the frame thread's vault generation; a
    /// walk for an older one stops here.
    fn step(&mut self, current: u64, now: Instant, out: &Outbox<Answer>) {
        if !self.fresh.is_empty() {
            if current != self.generation {
                self.fresh = Walker::default();
                return;
            }
            out.begin(self.generation);
            let step = self.fresh.step(&mut self.watcher, self.walks);
            out.end();
            match step {
                Step::Read(Some((dir, listing))) => self.keep(dir, listing, now, out),
                Step::Unread(dir) => self.unread.failed(&dir, now),
                Step::Read(None) | Step::Skipped | Step::Full | Step::Done => {}
            }
            return;
        }
        let Some(walk) = self.walk.as_mut() else {
            return;
        };
        if walk.generation != current {
            self.abandon(out);
            return;
        }
        out.begin(walk.generation);
        let step = walk.walker.step(&mut self.watcher, self.walks);
        out.end();
        match step {
            Step::Read(Some((dir, listing))) => {
                self.keep(dir, listing, now, out);
                return;
            }
            Step::Unread(dir) => {
                self.unread.failed(&dir, now);
                return;
            }
            Step::Read(None) | Step::Skipped | Step::Full => return,
            Step::Done => {}
        }
        let Some(walk) = self.walk.take() else {
            return;
        };
        // A folder storage failed to read hides the folders beneath it from the
        // walk, so only a walk that read everything it reached lets go of the rest.
        if walk.walker.unread == 0 {
            self.watcher.release_unvisited(self.walks);
        }
        self.send_batch(out);
        let cut = walk
            .walker
            .cut
            .or(walk.walker.spent.then_some(Cut::Watches));
        self.answer(
            out,
            Event::Walked {
                epoch: self.walks,
                folders: walk.walker.read,
                notes: walk.walker.notes,
                cut,
                unread: walk.walker.unread,
            },
        );
    }

    /// Read what the kernel has queued.
    fn read_events(&mut self, now: Instant, out: &Outbox<Answer>) {
        let Some(watches) = self.watcher.watches.as_mut() else {
            return;
        };
        let Watches { inotify, by_wd } = watches;
        let mut sink = Sink {
            by_wd,
            leaving: &mut self.watcher.leaving,
            root: self.watcher.vault.as_ref().map(|v| v.root.as_path()),
            touched: &mut self.touched,
            named: &mut self.named,
            rewalk: &mut self.rewalk,
            moves: Vec::new(),
            dir_moves: Vec::new(),
            dropped: Vec::new(),
        };
        let result = inotify.for_each_event(&mut self.watcher.buf, |e| sink.take(e));
        if let Err(e) = result {
            eprintln!("bnknotes: inotify drain failed: {e}");
        }
        let (moves, dir_moves, dropped) = (sink.moves, sink.dir_moves, sink.dropped);
        self.end_drain(moves, dir_moves, dropped, now, out);
    }

    /// Close a drain: forget dropped watches, carry renamed folders, send the moves
    /// at once, and hold the rest for the settle window. Listings read before the
    /// drain go out first, so the frame thread merges them under the old paths.
    fn end_drain(
        &mut self,
        moves: Vec<Moved>,
        dir_moves: Vec<Moved>,
        dropped: Vec<Wd>,
        now: Instant,
        out: &Outbox<Answer>,
    ) {
        self.watcher.leaving.end_drain();
        if !dropped.is_empty() {
            let mut gone = Vec::new();
            for wd in dropped {
                self.watcher.forget(wd, &mut gone);
            }
            self.watcher.rearm_files();
            if !gone.is_empty() {
                self.send_batch(out);
                self.answer(out, Event::Gone(gone));
            }
        }
        for Moved { from, to } in &dir_moves {
            self.watcher.follow(from, to);
            self.fresh.follow(from, to);
            if let Some(walk) = self.walk.as_mut() {
                walk.walker.follow(from, to);
            }
            for dir in &mut self.named {
                if let Some(new) = tree::renamed_path(dir, from, to) {
                    *dir = new;
                }
            }
            self.unread.follow(from, to);
        }
        if !moves.is_empty() {
            self.send_batch(out);
            self.answer(out, Event::Moves(moves));
        }
        if !self.touched.is_empty() || !self.named.is_empty() || self.rewalk {
            self.settle.touch(now);
        }
    }

    /// The settle window closed: read the named folders again and walk the new ones
    /// among their subfolders, or re-walk the vault when events were lost, then
    /// tell the open files in the touched folders to check the disk.
    fn flush(&mut self, now: Instant, out: &Outbox<Answer>) {
        if std::mem::take(&mut self.rewalk) {
            self.named.clear();
            self.unread.rewalked(now);
            self.fresh = Walker::default();
            // A walk still running is replaced, and the new walk's Walked ends it.
            self.send_batch(out);
            self.start_walk(&[]);
            self.touched.everything();
        } else if !self.named.is_empty() {
            let named = std::mem::take(&mut self.named);
            let (mut listings, mut fresh, mut gone) = (Vec::new(), Vec::new(), Vec::new());
            let mut failed = Vec::new();
            out.begin(self.generation);
            self.watcher.reconcile(
                &named,
                self.caps,
                &mut listings,
                &mut fresh,
                &mut gone,
                &mut failed,
            );
            out.end();
            self.unread.took(&named, &failed, now);
            for (dir, listing) in listings {
                self.keep(dir, listing, now, out);
            }
            self.send_batch(out);
            if !gone.is_empty() {
                self.answer(out, Event::Gone(gone));
            }
            if !fresh.is_empty()
                && let Some(root) = self.watcher.root().map(Path::to_path_buf)
            {
                let room = self.caps.folders.saturating_sub(self.watcher.armed());
                self.fresh.add(&root, fresh, room, self.caps);
            }
        }
        if let Some(event) = self.touched.take() {
            self.answer(out, event);
        }
    }

    /// Close the settle window if it is due by now.
    fn settle_due(&mut self, now: Instant, out: &Outbox<Answer>) {
        if self.settle.fired(now) {
            self.flush(now, out);
        }
    }

    /// When the lane next has work with no event to wake it: the settle window's
    /// end, or the end of the wait before folders are read again.
    fn deadline(&self) -> Option<Instant> {
        [self.settle.deadline(), self.unread.deadline()]
            .into_iter()
            .flatten()
            .min()
    }

    /// Do what has come due by now.
    fn due(&mut self, now: Instant, out: &Outbox<Answer>) {
        self.reread_due(now);
        self.settle_due(now, out);
    }

    /// Name the folders whose read storage failed for another read, once their wait
    /// has run by now.
    fn reread_due(&mut self, now: Instant) {
        if !self.unread.fired(now) {
            return;
        }
        for (dir, _) in &self.unread.dirs {
            name(&mut self.named, &mut self.rewalk, dir);
        }
        self.settle.touch(now);
    }

    /// Take a read's worth of raw event bytes as if the kernel had queued them.
    #[cfg(test)]
    fn take_bytes(&mut self, bytes: &[u8], now: Instant, out: &Outbox<Answer>) {
        let Some(watches) = self.watcher.watches.as_mut() else {
            return;
        };
        let mut sink = Sink {
            by_wd: &mut watches.by_wd,
            leaving: &mut self.watcher.leaving,
            root: self.watcher.vault.as_ref().map(|v| v.root.as_path()),
            touched: &mut self.touched,
            named: &mut self.named,
            rewalk: &mut self.rewalk,
            moves: Vec::new(),
            dir_moves: Vec::new(),
            dropped: Vec::new(),
        };
        crate::platform::inotify::parse_events(bytes, &mut |e| sink.take(e));
        let (moves, dir_moves, dropped) = (sink.moves, sink.dir_moves, sink.dropped);
        self.end_drain(moves, dir_moves, dropped, now, out);
    }
}

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    const POLLS: bool = true;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        match request {
            Request::Open {
                generation,
                root,
                open,
            } => self.open(generation, &root, &open, out),
            Request::WatchFiles { dirs } => self.watcher.watch_files(dirs),
            Request::Prioritize { generation, dir } => self.prioritize(generation, dir),
        }
    }

    /// Park in a poll over the request wake and the inotify fd; between them, one
    /// folder of a walk per pass while one runs, and the settle window's deadline.
    fn run(mut self, inbox: Inbox<Request>, out: Outbox<Answer>) {
        self.watcher.open();
        let mut poll = PollSet::new();
        loop {
            let timeout = if self.walking() {
                Some(Duration::ZERO)
            } else {
                self.deadline()
                    .map(|due| due.saturating_duration_since(Instant::now()))
            };
            poll.clear();
            let ready = inbox.ready_fd().map(|fd| poll.add(fd));
            let events = self.watcher.fd().map(|fd| poll.add(fd));
            if let Err(e) = poll.wait(timeout) {
                eprintln!("bnknotes: the vault lane stopped: {e}");
                return;
            }
            if ready.is_some_and(|slot| poll.readable(slot)) {
                inbox.drain();
            }
            loop {
                match inbox.next() {
                    Next::Request { tag, request } => {
                        out.begin(tag);
                        self.serve(request, &out);
                        out.end();
                        out.served();
                    }
                    Next::Empty => break,
                    Next::Closed => {
                        self.abandon(&out);
                        return;
                    }
                }
            }
            let now = Instant::now();
            if events.is_some_and(|slot| poll.readable(slot)) {
                out.begin(self.generation);
                self.read_events(now, &out);
                out.end();
            }
            self.due(now, &out);
            if self.walking() {
                self.step(self.current.load(Ordering::SeqCst), now, &out);
            }
            if !self.walking() || self.batch.due(Instant::now()) {
                self.send_batch(&out);
            }
        }
    }
}

/// The frame thread's record of the vault lane: the generation of the vault open
/// now, and when to look again for a lane held by the vault left behind.
#[derive(Default)]
pub(crate) struct VaultDesk {
    generation: u64,
    /// None once the open vault has answered.
    check_at: Option<Instant>,
}

impl VaultDesk {
    /// A new vault, or the same one on a new thread: the next generation.
    fn open(&mut self, now: Instant) -> u64 {
        self.generation += 1;
        self.check_at = Some(now + HELD_AFTER);
        self.generation
    }

    /// Whether the held check is due by now, setting the next one if so.
    fn check_due(&mut self, now: Instant) -> bool {
        if self.check_at.is_some_and(|at| now >= at) {
            self.check_at = Some(now + HELD_AFTER);
            return true;
        }
        false
    }

    /// Whether an answer under generation is for the vault open now.
    fn accept(&mut self, generation: u64) -> bool {
        if generation != self.generation {
            return false;
        }
        self.check_at = None;
        true
    }
}

/// The open files, as the frame thread last sent them, so a pass with no tab
/// opened or closed costs a compare and no allocation.
#[derive(Default)]
pub(crate) struct OpenFiles {
    files: HashMap<PathBuf, Sent>,
    pass: u64,
}

/// An open file as last sent: how its folder is watched, and the last same pass
/// that counted it and that yielded it as armed.
struct Sent {
    how: FileWatch,
    seen: u64,
    armed: u64,
}

impl OpenFiles {
    /// Whether paths are exactly the set last sent, each watched the same way.
    /// One note open in two panes is yielded twice, so each entry is stamped with
    /// this pass and counted once. A path yielded both armed and kept is armed.
    pub fn same<'a>(&mut self, paths: impl Iterator<Item = (&'a Path, FileWatch)>) -> bool {
        self.pass += 1;
        let pass = self.pass;
        let mut distinct = 0;
        for (p, how) in paths {
            let Some(sent) = self.files.get_mut(p) else {
                return false;
            };
            if sent.seen != pass {
                sent.seen = pass;
                distinct += 1;
            }
            if how == FileWatch::Arm {
                sent.armed = pass;
            }
        }
        distinct == self.files.len()
            && self
                .files
                .values()
                .all(|sent| (sent.how == FileWatch::Arm) == (sent.armed == pass))
    }

    /// Take paths as the set sent, and return the folders they are watched
    /// through, each once, armed when any file in it is.
    pub fn replace<'a>(
        &mut self,
        paths: impl Iterator<Item = (&'a Path, FileWatch)>,
    ) -> Vec<(PathBuf, FileWatch)> {
        self.files.clear();
        for (p, how) in paths {
            let sent = self.files.entry(p.to_path_buf()).or_insert(Sent {
                how,
                seen: 0,
                armed: 0,
            });
            if how == FileWatch::Arm {
                sent.how = how;
            }
        }
        let mut dirs: HashMap<&Path, FileWatch> = HashMap::new();
        for (file, sent) in &self.files {
            let how = dirs.entry(file_dir(file)).or_insert(sent.how);
            if sent.how == FileWatch::Arm {
                *how = FileWatch::Arm;
            }
        }
        dirs.into_iter()
            .map(|(dir, how)| (dir.to_path_buf(), how))
            .collect()
    }
}

/// The frame thread's end of the vault lane.
pub(crate) struct VaultLane {
    lane: Lane<Core>,
    /// The generation the lane's walks check, stored before each Open is queued.
    current: Arc<AtomicU64>,
    desk: VaultDesk,
    files: OpenFiles,
    /// The vault open and its open folders, and the open files' folders: what a
    /// new thread is sent when the lane is replaced.
    root: Option<(PathBuf, Vec<PathBuf>)>,
    dirs: Vec<(PathBuf, FileWatch)>,
    /// Requests the queue had no room for, sent again each pass of the loop.
    waiting_open: Option<Request>,
    waiting_files: Option<Request>,
}

impl VaultLane {
    pub fn start(wake: &Wake) -> Result<Self> {
        let current = Arc::new(AtomicU64::new(0));
        let shared = current.clone();
        let lane = Lane::start("vault", QUEUE, ANSWERS, wake, move || {
            Core::new(shared.clone())
        })?;
        Ok(Self {
            lane,
            current,
            desk: VaultDesk::default(),
            files: OpenFiles::default(),
            root: None,
            dirs: Vec::new(),
            waiting_open: None,
            waiting_files: None,
        })
    }

    pub fn lane(&self) -> &Lane<Core> {
        &self.lane
    }

    /// Watch the vault at root from now on, arming the open folders first. A lane
    /// held by the vault being left is replaced first, and the next watch_files
    /// sends the new thread the open files' folders.
    pub fn open(&mut self, root: &Path, open: Vec<PathBuf>, now: Instant) {
        self.root = Some((root.to_path_buf(), open));
        let generation = self.desk.open(now);
        self.current.store(generation, Ordering::SeqCst);
        if self.lane.held(now, generation) && self.lane.replace() {
            self.files = OpenFiles::default();
            self.dirs.clear();
            self.waiting_files = None;
        }
        self.send_open();
    }

    /// Keep the watched folders in line with the open files. paths yields every
    /// open file's path and how its folder is watched; a pass with no tab opened
    /// or closed allocates nothing.
    pub fn watch_files<'a, I>(&mut self, paths: impl Fn() -> I)
    where
        I: Iterator<Item = (&'a Path, FileWatch)>,
    {
        self.retry();
        if self.files.same(paths()) {
            return;
        }
        self.dirs = self.files.replace(paths());
        self.send_files();
    }

    /// Ask for dir to be read next, a folder opened in the tree before the walk
    /// reached it. A request the queue has no room for is dropped: the walk reaches
    /// the folder in its turn.
    pub fn prioritize(&mut self, dir: &Path) {
        let generation = self.desk.generation;
        let request = Request::Prioritize {
            generation,
            dir: dir.to_path_buf(),
        };
        let _ = self.lane.send(generation, request);
    }

    /// When the frame loop should call check_held next.
    pub fn check_at(&self) -> Option<Instant> {
        self.desk.check_at
    }

    /// Move the lane to a new thread when a call for a vault the user has left has
    /// held it past the limit, and send the new thread the vault and the open files.
    /// The old thread's answers then carry an older generation and are dropped.
    pub fn check_held(&mut self, now: Instant) {
        if !self.desk.check_due(now) {
            return;
        }
        if self.lane.held(now, self.desk.generation) && self.lane.replace() {
            let generation = self.desk.open(now);
            self.current.store(generation, Ordering::SeqCst);
            self.send_open();
            self.send_files();
        }
    }

    /// The event answer carries, when it is for the vault open now.
    pub fn take(&mut self, answer: Answer) -> Option<Event> {
        self.desk.accept(answer.generation).then_some(answer.event)
    }

    fn send_open(&mut self) {
        let Some((root, open)) = &self.root else {
            return;
        };
        let generation = self.desk.generation;
        let request = Request::Open {
            generation,
            root: root.clone(),
            open: open.clone(),
        };
        self.waiting_open = self.lane.send(generation, request).err();
    }

    fn send_files(&mut self) {
        let request = Request::WatchFiles {
            dirs: self.dirs.clone(),
        };
        self.waiting_files = self.lane.send(self.desk.generation, request).err();
    }

    /// Send again what the queue had no room for.
    fn retry(&mut self) {
        let generation = self.desk.generation;
        if let Some(request) = self.waiting_open.take() {
            self.waiting_open = self.lane.send(generation, request).err();
        }
        if let Some(request) = self.waiting_files.take() {
            self.waiting_files = self.lane.send(generation, request).err();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::mpsc::Receiver;

    use crate::index::{Below, Index, Progress};
    use crate::lane::Core as _;
    use crate::lane::test_outbox;
    use crate::lane::vault::*;

    /// A fresh scratch directory per test, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bnknotes-vault-{}-{}",
                std::process::id(),
                name
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn dirs(&self, names: &[&str]) {
            for name in names {
                fs::create_dir_all(self.0.join(name)).unwrap();
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A core driven on the test's thread, as the lane's thread drives it, with its
    /// answers and the generation the frame thread would hold.
    struct Driven {
        core: Core,
        out: Outbox<Answer>,
        answers: Receiver<Answer>,
        _wake: Wake,
        current: Arc<AtomicU64>,
    }

    impl Driven {
        fn new() -> Self {
            let current = Arc::new(AtomicU64::new(0));
            let mut core = Core::new(current.clone());
            core.watcher.open();
            let (out, answers, wake) = test_outbox(1024);
            Self {
                core,
                out,
                answers,
                _wake: wake,
                current,
            }
        }

        /// Open the vault at root as the next generation and walk all of it.
        fn open(&mut self, root: &Path, open: &[PathBuf]) {
            let generation = self.current.load(Ordering::SeqCst) + 1;
            self.current.store(generation, Ordering::SeqCst);
            self.core.serve(
                Request::Open {
                    generation,
                    root: root.to_path_buf(),
                    open: open.to_vec(),
                },
                &self.out,
            );
            self.walk();
        }

        /// Step every walk to its end, then send what is batched, as the lane's
        /// loop does once it has no walk.
        fn walk(&mut self) {
            let current = self.current.load(Ordering::SeqCst);
            while self.core.walking() {
                self.core.step(current, Instant::now(), &self.out);
            }
            self.core.send_batch(&self.out);
        }

        /// One folder of a walk, with the frame thread at generation current.
        fn step(&mut self, current: u64) {
            self.core.step(current, Instant::now(), &self.out);
        }

        fn files(&mut self, files: &[&Path]) {
            self.files_as(
                &files
                    .iter()
                    .map(|f| (*f, FileWatch::Arm))
                    .collect::<Vec<_>>(),
            );
        }

        fn files_as(&mut self, files: &[(&Path, FileWatch)]) {
            let mut open = OpenFiles::default();
            let dirs = open.replace(files.iter().copied());
            self.core.serve(Request::WatchFiles { dirs }, &self.out);
        }

        /// Wait until the kernel has queued events, failing after 10 s. The bound is
        /// for a failure; the operation that made the events has already returned.
        fn await_events(&self) {
            let mut poll = PollSet::new();
            let slot = poll.add(self.core.watcher.fd().expect("inotify"));
            poll.wait(Some(Duration::from_secs(10))).expect("poll");
            assert!(poll.readable(slot), "no event within 10 s");
        }

        /// Read what is queued, close the settle window, walk what it starts, and
        /// fold every answer into one summary.
        fn settled(&mut self) -> Summary {
            self.await_events();
            self.quiet()
        }

        /// The same without waiting, for when nothing may have happened.
        fn quiet(&mut self) -> Summary {
            Summary::of(self.quiet_events())
        }

        /// The answers themselves.
        fn quiet_events(&mut self) -> Vec<Event> {
            let now = Instant::now();
            self.core.read_events(now, &self.out);
            self.core.settle_due(now + SETTLE_MOST, &self.out);
            self.walk();
            self.events()
        }

        fn events(&self) -> Vec<Event> {
            self.answers.try_iter().map(|a| a.event).collect()
        }

        /// Run the wait after a failed read to its end, read the folders again,
        /// and walk what that starts.
        fn reread_events(&mut self) -> Vec<Event> {
            let waited = self.core.deadline().expect("a read waiting");
            self.core.due(waited, &self.out);
            let settled = self.core.deadline().expect("the settle window");
            self.core.due(settled, &self.out);
            self.walk();
            self.events()
        }

        fn watch_count(&self) -> usize {
            self.core
                .watcher
                .watches
                .as_ref()
                .expect("inotify")
                .by_wd
                .len()
        }

        fn watched(&self) -> Vec<PathBuf> {
            let mut dirs: Vec<PathBuf> = self
                .core
                .watcher
                .vault
                .as_ref()
                .map(|v| v.dirs.keys().cloned().collect())
                .unwrap_or_default();
            dirs.sort();
            dirs
        }

        fn take_reads(&mut self) -> Vec<PathBuf> {
            std::mem::take(&mut self.core.watcher.read)
        }
    }

    /// What a run of answers came to.
    #[derive(Debug, Default)]
    struct Summary {
        /// Folders whose listing was sent, and folders reported gone, each sorted.
        listed: Vec<PathBuf>,
        gone: Vec<PathBuf>,
        moves: Vec<Moved>,
        /// Folders whose open files were told to check the disk.
        touched: Vec<PathBuf>,
        touched_all: bool,
        walked: usize,
        abandoned: usize,
    }

    impl Summary {
        fn of(events: Vec<Event>) -> Self {
            let mut all = Self::default();
            for event in events {
                match event {
                    Event::Folders(folders) => {
                        all.listed
                            .extend(folders.iter().map(|f| f.dir.to_path_buf()));
                    }
                    Event::Gone(dirs) => all.gone.extend(dirs.iter().map(|d| d.to_path_buf())),
                    Event::Moves(moves) => all.moves.extend(moves),
                    Event::Touched(dirs) => all.touched.extend(dirs),
                    Event::TouchedAll => all.touched_all = true,
                    Event::Walked { .. } => all.walked += 1,
                    Event::Abandoned => all.abandoned += 1,
                }
            }
            all.listed.sort();
            all.gone.sort();
            all
        }

        fn any(&self) -> bool {
            !self.listed.is_empty()
                || !self.gone.is_empty()
                || !self.moves.is_empty()
                || !self.touched.is_empty()
                || self.touched_all
                || self.walked + self.abandoned > 0
        }
    }

    /// The kernel's overflow record: wd -1, IN_Q_OVERFLOW, no cookie, no name.
    fn overflow() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(-1i32).to_ne_bytes());
        bytes.extend_from_slice(&IN_Q_OVERFLOW.to_ne_bytes());
        bytes.extend_from_slice(&0u32.to_ne_bytes());
        bytes.extend_from_slice(&0u32.to_ne_bytes());
        bytes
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
        let mut d = Driven::new();
        d.files(&[&file]);
        fs::write(&file, b"changed").unwrap();
        assert_eq!(
            d.settled().touched,
            std::slice::from_ref(&s.0),
            "a change to a watched file has its folder's open files check the disk"
        );
    }

    #[test]
    fn a_closed_file_stops_being_watched() {
        let s = Scratch::new("close");
        let file = s.0.join("note.md");
        fs::write(&file, b"x").unwrap();
        let mut d = Driven::new();
        d.files(&[&file]);
        // Close every tab: the folder watch is dropped.
        d.files(&[]);
        assert_eq!(d.watch_count(), 0, "no folder should remain watched");
        d.quiet();
        fs::write(&file, b"changed").unwrap();
        assert!(
            !d.quiet().any(),
            "a change to an unwatched file must not wake the watcher"
        );
    }

    #[test]
    fn one_file_open_twice_still_reads_as_in_sync() {
        let file = Path::new("/home/user/notes/note.md");
        let mut open = OpenFiles::default();
        open.replace(arm(&[file]));
        // The same note open in both panes yields its path once per tab. The fast
        // path must still hold, or every loop pass would send the folders again.
        assert!(
            open.same(arm(&[file, file])),
            "a path yielded twice must count once against the watched set"
        );
        assert!(
            open.same(arm(&[file, file])),
            "the compare must hold on every later pass too"
        );
    }

    #[test]
    fn a_changed_open_set_breaks_the_fast_path() {
        let (a, b) = (Path::new("/v/a.md"), Path::new("/v/b.md"));
        let mut open = OpenFiles::default();
        open.replace(arm(&[a]));
        assert!(!open.same(arm(&[a, b])), "a newly opened file must be sent");
        assert!(!open.same(std::iter::empty()), "a closed file must be sent");
    }

    fn arm<'a>(paths: &[&'a Path]) -> impl Iterator<Item = (&'a Path, FileWatch)> {
        paths.iter().map(|p| (*p, FileWatch::Arm))
    }

    #[test]
    fn a_file_left_behind_keeps_a_held_watch_and_arms_none() {
        let s = Scratch::new("keep");
        s.dirs(&["a", "b"]);
        let (a, b) = (s.0.join("a"), s.0.join("b"));
        let (in_a, in_b) = (a.join("n.md"), b.join("n.md"));
        fs::write(&in_a, b"a").unwrap();
        fs::write(&in_b, b"b").unwrap();
        let mut d = Driven::new();
        d.files(&[&in_a]);
        // A vault switch leaves both files behind. The watch the thread holds stays
        // and reports a change; the folder not watched yet is not armed.
        let left = [
            (in_a.as_path(), FileWatch::Keep),
            (in_b.as_path(), FileWatch::Keep),
        ];
        d.files_as(&left);
        assert_eq!(d.watch_count(), 1);
        fs::write(&in_a, b"changed").unwrap();
        assert_eq!(d.settled().touched, std::slice::from_ref(&a));
        // A thread the lane moved to holds no watch, and arms none for them.
        let mut moved = Driven::new();
        moved.files_as(&left);
        assert_eq!(moved.watch_count(), 0);
        // Opened again in the vault open, a file's folder is armed.
        moved.files_as(&[(in_b.as_path(), FileWatch::Arm)]);
        assert_eq!(moved.watch_count(), 1);
    }

    #[test]
    fn a_folder_made_again_is_watched_again_only_for_a_file_of_the_open_vault() {
        for how in [FileWatch::Arm, FileWatch::Keep] {
            let s = Scratch::new(&format!("rearm-{how:?}"));
            s.dirs(&["inbox"]);
            let inbox = s.0.join("inbox");
            let note = inbox.join("n.md");
            fs::write(&note, b"x").unwrap();
            let mut d = Driven::new();
            d.files(&[&note]);
            d.files_as(&[(&note, how)]);
            assert_eq!(d.watch_count(), 1);
            // The folder goes and comes back before the lane reads the events, so the
            // kernel's dropped watch is seen with the folder there again.
            fs::remove_dir_all(&inbox).unwrap();
            fs::create_dir(&inbox).unwrap();
            d.settled();
            let expected = usize::from(how == FileWatch::Arm);
            assert_eq!(d.watch_count(), expected, "{how:?}");
        }
    }

    #[test]
    fn a_folder_with_a_file_left_behind_and_one_open_is_armed() {
        let (kept, open) = (
            Path::new("/home/user/notes/a.md"),
            Path::new("/home/user/notes/b.md"),
        );
        // The folders are gathered from a map, so the order varies with each one.
        for _ in 0..32 {
            let mut files = OpenFiles::default();
            assert_eq!(
                files.replace([(kept, FileWatch::Keep), (open, FileWatch::Arm)].into_iter()),
                [(PathBuf::from("/home/user/notes"), FileWatch::Arm)]
            );
        }
    }

    #[test]
    fn a_file_both_open_and_left_behind_is_armed_and_stays_in_sync() {
        let file = Path::new("/home/user/notes/note.md");
        let both = [(file, FileWatch::Keep), (file, FileWatch::Arm)];
        let mut open = OpenFiles::default();
        assert_eq!(
            open.replace(both.into_iter()),
            [(PathBuf::from("/home/user/notes"), FileWatch::Arm)]
        );
        assert!(open.same(both.into_iter()));
        assert!(
            !open.same([(file, FileWatch::Keep)].into_iter()),
            "a file no longer open in the vault is sent as kept"
        );
    }

    #[test]
    fn tabs_in_one_directory_share_a_single_watch() {
        let s = Scratch::new("share");
        let (a, b) = (s.0.join("a.md"), s.0.join("b.md"));
        fs::write(&a, b"a").unwrap();
        fs::write(&b, b"b").unwrap();
        let mut open = OpenFiles::default();
        assert_eq!(
            open.replace(arm(&[a.as_path(), b.as_path()])),
            [(s.0.clone(), FileWatch::Arm)],
            "two files in a folder name it once"
        );
        let mut d = Driven::new();
        d.files(&[&a, &b]);
        assert_eq!(d.watch_count(), 1, "two files in a folder share one watch");
        // Closing one tab keeps the watch alive for the other.
        d.files(&[&b]);
        assert_eq!(
            d.watch_count(),
            1,
            "the watch survives while a file remains"
        );
    }

    #[test]
    fn a_note_moved_between_vault_folders_is_reported_as_a_move() {
        // The destination holds no open file, so only the vault's watch on it can
        // complete the pair.
        let s = Scratch::new("vault-move");
        s.dirs(&["inbox", "archive/2026"]);
        let note = s.0.join("inbox/note.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.files(&[&note]);
        d.events();
        let to = s.0.join("archive/2026/note.md");
        fs::rename(&note, &to).unwrap();
        let c = d.settled();
        assert_eq!(c.moves, [moved(&note, &to)]);
        assert_eq!(
            c.listed,
            [s.0.join("archive/2026"), s.0.join("inbox")],
            "both folders are read again"
        );
    }

    #[test]
    fn a_note_moved_out_of_the_vault_is_not_a_move() {
        let s = Scratch::new("vault-out");
        s.dirs(&["vault", "outside"]);
        let vault = s.0.join("vault");
        let note = vault.join("note.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&vault, &[]);
        d.events();
        fs::rename(&note, s.0.join("outside/note.md")).unwrap();
        let c = d.settled();
        assert_eq!(c.listed, std::slice::from_ref(&vault));
        assert!(c.moves.is_empty(), "nothing watched saw where it went");
    }

    #[test]
    fn a_folder_made_in_the_vault_is_watched_at_once() {
        let s = Scratch::new("vault-mkdir");
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        // The folder is watched before the answer that reports it, so a note made
        // in it afterwards is seen.
        fs::create_dir_all(s.0.join("projects")).unwrap();
        assert_eq!(d.settled().listed, [s.0.clone(), s.0.join("projects")]);
        fs::write(s.0.join("projects/plan.md"), b"x").unwrap();
        assert_eq!(
            d.settled().listed,
            [s.0.join("projects")],
            "a note made in a new folder changes its listing"
        );
    }

    #[test]
    fn a_rename_inside_a_renamed_folder_names_the_new_path() {
        // A folder renamed, then a note inside it renamed in the same burst: the
        // second move is reported under the folder's new name, which is where an
        // open tab on the note has just gone.
        let s = Scratch::new("vault-chain");
        s.dirs(&["drafts"]);
        fs::write(s.0.join("drafts/a.md"), b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        fs::rename(s.0.join("drafts"), s.0.join("posts")).unwrap();
        fs::rename(s.0.join("posts/a.md"), s.0.join("posts/b.md")).unwrap();
        assert_eq!(
            d.settled().moves,
            [
                moved(&s.0.join("drafts"), &s.0.join("posts")),
                moved(&s.0.join("posts/a.md"), &s.0.join("posts/b.md")),
            ]
        );
        assert_eq!(
            d.watched(),
            [s.0.clone(), s.0.join("posts")],
            "the renamed folder keeps its watch under its new path"
        );
        // A later drain still names entries by the new path.
        fs::rename(s.0.join("posts/b.md"), s.0.join("posts/c.md")).unwrap();
        assert_eq!(
            d.settled().moves,
            [moved(&s.0.join("posts/b.md"), &s.0.join("posts/c.md"))]
        );
    }

    #[test]
    fn hidden_folders_are_not_watched_and_do_not_wake() {
        let s = Scratch::new("vault-hidden");
        s.dirs(&[".git/objects"]);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        assert_eq!(
            d.watch_count(),
            1,
            "only the root is a folder the tree lists"
        );
        d.events();
        fs::write(s.0.join(".git/objects/blob"), b"x").unwrap();
        assert!(
            !d.quiet().any(),
            "churn under a hidden folder wakes nothing"
        );
    }

    #[test]
    fn leaving_a_vault_keeps_the_folder_an_open_file_shares_with_it() {
        // The vault and the open file hold one kernel watch between them, and the
        // two sets arrive in separate messages. Letting go of the vault must not
        // take the file's watch with it.
        let s = Scratch::new("vault-shared");
        s.dirs(&["vault", "other"]);
        let note = s.0.join("vault/note.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0.join("vault"), &[]);
        d.files(&[&note]);
        assert_eq!(d.watch_count(), 1, "one folder, one watch");
        d.open(&s.0.join("other"), &[]);
        assert_eq!(d.watch_count(), 2, "the open file still holds the old root");
        d.quiet();
        fs::write(&note, b"changed").unwrap();
        assert_eq!(
            d.settled().touched,
            [s.0.join("vault")],
            "the open file is still watched"
        );
        d.files(&[]);
        assert_eq!(d.watch_count(), 1, "the last holder removes the watch");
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
        s.dirs(&["a/deep/deeper", "b", "c", "d", ".trash/old"]);
        let walked = |caps: Caps| {
            let mut d = Driven::new();
            d.core.caps = caps;
            d.open(&s.0, &[]);
            let walked = d.events();
            assert!(
                matches!(walked.last(), Some(Event::Walked { .. })),
                "the walk ends in Walked: {walked:?}"
            );
            d.watched()
        };
        let all = walked(Caps {
            depth: 32,
            folders: 100,
            notes: 100,
        });
        assert_eq!(
            all.len(),
            7,
            "root, a, a/deep, a/deep/deeper, b, c, d: {all:?}"
        );
        let shallow = walked(Caps {
            depth: 1,
            folders: 100,
            notes: 100,
        });
        assert_eq!(
            shallow.len(),
            5,
            "the root and its four folders: {shallow:?}"
        );
        let few = walked(Caps {
            depth: 32,
            folders: 3,
            notes: 100,
        });
        assert_eq!(few.len(), 3, "the folder limit caps the walk: {few:?}");
    }

    #[test]
    fn a_walk_stops_at_the_next_folder_when_the_vault_switches() {
        let s = Scratch::new("vault-switch");
        s.dirs(&["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
        let mut d = Driven::new();
        d.current.store(1, Ordering::SeqCst);
        d.core.serve(
            Request::Open {
                generation: 1,
                root: s.0.clone(),
                open: Vec::new(),
            },
            &d.out,
        );
        for _ in 0..3 {
            d.step(1);
        }
        // The frame thread has moved to the next vault.
        for _ in 0..5 {
            d.step(2);
        }
        assert_eq!(d.take_reads().len(), 3, "the walk reads no further");
        assert!(!d.core.walking());
        let answers: Vec<(u64, Event)> = d
            .answers
            .try_iter()
            .map(|a| (a.generation, a.event))
            .collect();
        assert!(
            matches!(&answers[..], [(1, Event::Folders(f)), (1, Event::Abandoned)] if f.len() == 3),
            "the listings read so far, then the end of the walk: {answers:?}"
        );
    }

    #[test]
    fn open_folders_are_armed_first() {
        let s = Scratch::new("vault-first");
        s.dirs(&["a/x", "b/y", "c"]);
        let mut d = Driven::new();
        d.open(&s.0, &[s.0.join("c"), s.0.join("b/y")]);
        let reads = d.take_reads();
        assert_eq!(
            reads[..3],
            [s.0.clone(), s.0.join("c"), s.0.join("b/y")],
            "the root, then the open folders: {reads:?}"
        );
        assert_eq!(reads.len(), 6, "each folder is read once: {reads:?}");
    }

    #[test]
    fn a_folder_made_outside_reads_only_its_own_subtree() {
        let s = Scratch::new("vault-subtree");
        let many: Vec<String> = (0..30).map(|i| format!("f{i:02}/inner")).collect();
        let names: Vec<&str> = many.iter().map(String::as_str).collect();
        s.dirs(&names);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        assert_eq!(d.take_reads().len(), 61);
        d.events();
        fs::create_dir_all(s.0.join("new/sub")).unwrap();
        assert_eq!(
            d.settled().listed,
            [s.0.clone(), s.0.join("new"), s.0.join("new/sub")]
        );
        assert_eq!(
            d.take_reads(),
            [s.0.clone(), s.0.join("new"), s.0.join("new/sub")],
            "the folder the event named, and the new subtree"
        );
        assert!(d.watched().contains(&s.0.join("new/sub")));
    }

    /// Feed answers into index, as the frame thread does.
    fn fold(events: Vec<Event>, index: &mut Index) -> Summary {
        for event in &events {
            index.apply(event);
        }
        Summary::of(events)
    }

    #[test]
    fn an_overflow_rewalks_and_drops_what_it_lost() {
        let s = Scratch::new("vault-overflow");
        s.dirs(&["a", "b", "out"]);
        let vault = s.0.join("v");
        fs::create_dir_all(vault.join("a")).unwrap();
        fs::create_dir_all(vault.join("b")).unwrap();
        let mut d = Driven::new();
        let mut index = Index::new(vault.clone(), Caps::VAULT);
        d.open(&vault, &[]);
        fold(d.events(), &mut index);
        // Events the kernel then loses: a folder made, another moved out.
        fs::create_dir_all(vault.join("c")).unwrap();
        fs::rename(vault.join("b"), s.0.join("out/b")).unwrap();
        d.await_events();
        let fd = d.core.watcher.fd().expect("inotify");
        while crate::platform::ffi::read_once(fd, &mut d.core.watcher.buf)
            .expect("read")
            .is_some_and(|n| n > 0)
        {}
        let now = Instant::now();
        d.core.take_bytes(&overflow(), now, &d.out);
        d.core.settle_due(now + SETTLE_MOST, &d.out);
        d.walk();
        let c = fold(d.events(), &mut index);
        assert!(c.touched_all, "every open file checks the disk");
        assert_eq!(c.walked, 1, "the re-walk ends once: {c:?}");
        let names: Vec<&str> = index
            .listing(&vault)
            .expect("the root")
            .iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["a", "c"]);
        assert!(index.listing(&vault.join("b")).is_none(), "b is dropped");
        assert_eq!(
            d.watched(),
            [vault.clone(), vault.join("a"), vault.join("c")],
            "the made folder is watched and the moved one let go of"
        );
    }

    #[test]
    fn the_index_the_lane_streams_matches_a_fresh_read_after_outside_changes() {
        let s = Scratch::new("vault-mirror");
        s.dirs(&["a/x", "b/y/z", "c"]);
        fs::write(s.0.join("a/x/one.md"), b"1").unwrap();
        fs::write(s.0.join("b/y/z/two.md"), b"2").unwrap();
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        // Outside the editor: a folder moves into another, a subtree loses its only
        // note, and a new subtree arrives with one.
        fs::rename(s.0.join("a"), s.0.join("c/a")).unwrap();
        fs::remove_file(s.0.join("b/y/z/two.md")).unwrap();
        fs::create_dir_all(s.0.join("d/e")).unwrap();
        fs::write(s.0.join("d/e/three.md"), b"3").unwrap();
        d.await_events();
        let c = fold(d.quiet_events(), &mut index);
        assert_eq!(c.moves, [moved(&s.0.join("a"), &s.0.join("c/a"))]);
        assert!(
            !c.listed.contains(&s.0.join("c/a/x")),
            "the moved subtree is carried, not read: {c:?}"
        );
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        assert_eq!(index.below(&s.0.join("b")), Below::Empty);
        assert_eq!(index.below(&s.0.join("c")), Below::Notes);
    }

    #[test]
    fn each_open_ends_in_exactly_one_terminal() {
        let s = Scratch::new("vault-terminal");
        s.dirs(&["one/a", "two/b", "three/c"]);
        let wake = Wake::new().expect("wake");
        let current = Arc::new(AtomicU64::new(0));
        let shared = current.clone();
        // One answer at a time: the lane waits on the frame side between answers.
        let lane = Lane::start("vault", QUEUE, 1, &wake, move || Core::new(shared.clone()))
            .expect("start the lane");
        current.store(3, Ordering::SeqCst);
        for (generation, name) in [(1, "one"), (2, "two"), (3, "three")] {
            let open = Request::Open {
                generation,
                root: s.0.join(name),
                open: Vec::new(),
            };
            assert!(lane.send(generation, open).is_ok(), "queued");
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut poll = PollSet::new();
        let mut terminals = Vec::new();
        while terminals.len() < 3 {
            if let Some(answer) = lane.try_answer() {
                if matches!(answer.event, Event::Walked { .. } | Event::Abandoned) {
                    terminals.push((answer.generation, answer.event));
                }
                continue;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "terminals so far: {terminals:?}");
            poll.clear();
            poll.add(wake.fd());
            poll.wait(Some(left)).expect("poll the wake");
            wake.drain();
        }
        assert!(
            matches!(
                &terminals[..],
                [
                    (1, Event::Abandoned),
                    (2, Event::Abandoned),
                    (
                        3,
                        Event::Walked {
                            folders: 2,
                            notes: 0,
                            cut: None,
                            ..
                        }
                    ),
                ]
            ),
            "{terminals:?}"
        );
    }

    #[test]
    fn answers_from_an_older_generation_are_dropped() {
        let now = Instant::now();
        let mut desk = VaultDesk::default();
        let first = desk.open(now);
        assert!(desk.accept(first));
        let second = desk.open(now);
        assert!(
            !desk.accept(first),
            "the old vault's answer re-reads nothing"
        );
        assert!(desk.accept(second));
    }

    #[test]
    fn a_rewalk_that_takes_over_the_open_walk_ends_it_once() {
        let s = Scratch::new("vault-takeover");
        s.dirs(&["a", "b", "c"]);
        let mut d = Driven::new();
        d.current.store(1, Ordering::SeqCst);
        let open = Request::Open {
            generation: 1,
            root: s.0.clone(),
            open: Vec::new(),
        };
        d.core.serve(open, &d.out);
        d.step(1);
        let now = Instant::now();
        d.core.take_bytes(&overflow(), now, &d.out);
        d.core.settle_due(now + SETTLE_MOST, &d.out);
        d.walk();
        let events = d.events();
        let walked = events
            .iter()
            .filter(|e| matches!(e, Event::Walked { folders: 4, .. }))
            .count();
        assert_eq!(walked, 1, "the open ends in one Walked: {events:?}");
        let c = Summary::of(events);
        assert_eq!((c.walked, c.abandoned), (1, 0), "{c:?}");
        assert!(c.touched_all);
    }

    #[test]
    fn changes_go_out_when_new_folders_are_past_the_budget() {
        let s = Scratch::new("vault-full");
        s.dirs(&["a", "b", "c", "d"]);
        let note = s.0.join("a/note.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.core.caps = Caps {
            depth: 32,
            folders: 3,
            notes: 100,
        };
        d.open(&s.0, &[]);
        d.files(&[&note]);
        d.events();
        fs::write(s.0.join("new.md"), b"x").unwrap();
        assert_eq!(
            d.settled().listed,
            std::slice::from_ref(&s.0),
            "a change in the root goes out"
        );
        fs::write(&note, b"changed").unwrap();
        assert_eq!(
            d.settled().touched,
            [s.0.join("a")],
            "and so does a later one in an open folder"
        );
        assert_eq!(d.watched().len(), 3, "the budget holds");
    }

    #[test]
    fn new_folders_found_mid_walk_keep_to_the_budget() {
        let s = Scratch::new("vault-midwalk");
        let names: Vec<String> = (0..10).map(|i| format!("d{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        s.dirs(&names);
        let mut d = Driven::new();
        d.core.caps = Caps {
            depth: 32,
            folders: 4,
            notes: 100,
        };
        d.current.store(1, Ordering::SeqCst);
        let open = Request::Open {
            generation: 1,
            root: s.0.clone(),
            open: Vec::new(),
        };
        d.core.serve(open, &d.out);
        d.step(1);
        // The root is watched and three subfolders wait in the walk. A folder made
        // now has the root re-read and its unwatched subfolders walked first.
        fs::create_dir(s.0.join("new")).unwrap();
        d.settled();
        assert_eq!(d.watched().len(), 4, "at most four folders watched");
    }

    #[test]
    fn a_rename_pair_goes_out_at_once_and_a_new_folder_after_the_window() {
        let s = Scratch::new("vault-pairfirst");
        let note = s.0.join("a.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        fs::create_dir(s.0.join("new")).unwrap();
        fs::rename(&note, s.0.join("b.md")).unwrap();
        d.await_events();
        let now = Instant::now();
        d.core.read_events(now, &d.out);
        assert!(
            matches!(&d.events()[..], [Event::Moves(m)] if m.len() == 1),
            "the pair goes out at once"
        );
        d.core.settle_due(now + SETTLE_MOST, &d.out);
        d.walk();
        assert_eq!(
            Summary::of(d.events()).listed,
            [s.0.clone(), s.0.join("new")],
            "the root and the new folder are read once the window closes"
        );
    }

    #[test]
    fn a_folder_renamed_after_a_folder_was_made_in_it_watches_the_new_one() {
        let s = Scratch::new("vault-namedmove");
        s.dirs(&["a"]);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        fs::create_dir(s.0.join("a/new")).unwrap();
        fs::rename(s.0.join("a"), s.0.join("b")).unwrap();
        d.settled();
        assert_eq!(d.watched(), [s.0.clone(), s.0.join("b"), s.0.join("b/new")]);
    }

    #[test]
    fn a_rename_a_rewalk_reached_first_holds_the_watch_once() {
        let s = Scratch::new("vault-rewalkmove");
        let v = s.0.join("v");
        fs::create_dir_all(v.join("a")).unwrap();
        let other = s.0.join("other");
        fs::create_dir_all(&other).unwrap();
        let mut d = Driven::new();
        d.open(&v, &[]);
        d.events();
        fs::rename(v.join("a"), v.join("b")).unwrap();
        d.await_events();
        let now = Instant::now();
        d.core.take_bytes(&overflow(), now, &d.out);
        d.core.settle_due(now + SETTLE_MOST, &d.out);
        let current = d.current.load(Ordering::SeqCst);
        // The re-walk reads the root, then arms b, the folder a still is to the
        // watcher, before the rename pair is drained.
        d.step(current);
        d.step(current);
        d.core.read_events(Instant::now(), &d.out);
        d.walk();
        assert_eq!(d.watched(), [v.clone(), v.join("b")]);
        d.open(&other, &[]);
        assert_eq!(d.watch_count(), 1, "only the next vault's root is watched");
    }

    #[test]
    fn a_retired_thread_ends_its_open_once() {
        let s = Scratch::new("vault-retire");
        let names: Vec<String> = (0..300).map(|i| format!("d{i}/e")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        s.dirs(&names);
        let wake = Wake::new().expect("wake");
        let mut vault = VaultLane::start(&wake).expect("start the lane");
        vault.open(&s.0, Vec::new(), Instant::now());
        assert!(vault.lane.replace(), "a new thread");
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut terminals = Vec::new();
        loop {
            let done = vault.lane.retired() == 0;
            while let Some(answer) = vault.lane.try_answer() {
                if matches!(answer.event, Event::Walked { .. } | Event::Abandoned) {
                    terminals.push(answer.generation);
                }
            }
            if done {
                break;
            }
            assert!(Instant::now() < deadline, "the old thread ends");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(terminals, [1], "one terminal answer for the open");
    }

    #[test]
    fn a_held_check_runs_until_the_open_vault_answers() {
        let now = Instant::now();
        let mut desk = VaultDesk::default();
        let generation = desk.open(now);
        assert!(!desk.check_due(now), "a call just begun is not held");
        assert!(desk.check_due(now + HELD_AFTER));
        assert!(
            desk.check_due(now + 2 * HELD_AFTER),
            "a lane that stays quiet is looked at again"
        );
        desk.accept(generation);
        assert_eq!(
            desk.check_at, None,
            "an answer for the open vault ends the checks"
        );
    }

    #[test]
    fn a_burst_is_one_reread_after_the_settle_window() {
        let s = Scratch::new("vault-burst");
        s.dirs(&["inbox"]);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.take_reads();
        d.events();
        for i in 0..200 {
            fs::write(s.0.join(format!("inbox/{i:03}.md")), b"x").unwrap();
        }
        d.await_events();
        let start = Instant::now();
        d.core.read_events(start, &d.out);
        d.core.settle_due(start + SETTLE_QUIET / 2, &d.out);
        assert!(d.events().is_empty(), "nothing goes inside the window");
        d.core.settle_due(start + SETTLE_QUIET, &d.out);
        d.walk();
        let c = Summary::of(d.events());
        assert_eq!(c.listed, [s.0.join("inbox")], "one listing for the burst");
        assert_eq!(c.touched, [s.0.join("inbox")]);
        assert_eq!(d.take_reads(), [s.0.join("inbox")], "one re-read");
    }

    #[test]
    fn the_settle_window_ends_under_steady_churn() {
        let start = Instant::now();
        let mut settle = Settle::default();
        let mut fired = None;
        for tick in 0..40u32 {
            let now = start + Duration::from_millis(50) * tick;
            if settle.fired(now) {
                fired = Some(now - start);
                break;
            }
            settle.touch(now);
        }
        assert_eq!(fired, Some(SETTLE_MOST), "events every 50 ms still flush");
    }

    #[test]
    fn a_rename_pair_is_sent_before_the_settle_window_ends() {
        let s = Scratch::new("vault-pair");
        let note = s.0.join("a.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        fs::rename(&note, s.0.join("b.md")).unwrap();
        d.await_events();
        d.core.read_events(Instant::now(), &d.out);
        let events = d.events();
        assert!(
            matches!(&events[..], [Event::Moves(m)] if *m == [moved(&note, &s.0.join("b.md"))]),
            "the pair goes out with no window passed: {events:?}"
        );
    }

    #[test]
    fn a_folder_opened_early_is_read_next() {
        let s = Scratch::new("vault-early");
        s.dirs(&["a", "b", "c", "z/deep"]);
        let mut d = Driven::new();
        d.current.store(1, Ordering::SeqCst);
        let open = Request::Open {
            generation: 1,
            root: s.0.clone(),
            open: Vec::new(),
        };
        d.core.serve(open, &d.out);
        d.step(1);
        // The tree opens z/deep while the walk has only read the root.
        let early = Request::Prioritize {
            generation: 1,
            dir: s.0.join("z/deep"),
        };
        d.core.serve(early, &d.out);
        d.step(1);
        assert_eq!(d.take_reads(), [s.0.clone(), s.0.join("z/deep")]);
        d.walk();
        assert_eq!(d.take_reads().len(), 4, "the rest of the walk: a, b, c, z");

        // Past the depth cap the walk reads nothing, but a folder the tree opens is
        // read on its own, without its subfolders.
        let s = Scratch::new("vault-early-deep");
        s.dirs(&["a/b/c"]);
        fs::write(s.0.join("a/b/note.md"), b"x").unwrap();
        let mut d = Driven::new();
        d.core.caps = Caps {
            depth: 1,
            folders: 100,
            notes: 100,
        };
        d.open(&s.0, &[]);
        assert_eq!(d.take_reads(), [s.0.clone(), s.0.join("a")]);
        d.events();
        let generation = d.current.load(Ordering::SeqCst);
        let deep = Request::Prioritize {
            generation,
            dir: s.0.join("a/b"),
        };
        d.core.serve(deep, &d.out);
        d.walk();
        assert_eq!(d.take_reads(), [s.0.join("a/b")]);
        assert_eq!(Summary::of(d.events()).listed, [s.0.join("a/b")]);
    }

    #[test]
    fn a_folder_renamed_outside_is_carried_without_reading_it() {
        let s = Scratch::new("vault-carry");
        s.dirs(&["a/x", "a/y"]);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.take_reads();
        d.events();
        fs::rename(s.0.join("a"), s.0.join("b")).unwrap();
        let c = d.settled();
        assert_eq!(c.moves, [moved(&s.0.join("a"), &s.0.join("b"))]);
        assert_eq!(
            d.take_reads(),
            std::slice::from_ref(&s.0),
            "only the root is read again"
        );
        assert_eq!(
            d.watched(),
            [s.0.clone(), s.0.join("b"), s.0.join("b/x"), s.0.join("b/y")]
        );
    }

    #[test]
    fn an_open_note_in_a_folder_that_comes_back_checks_the_disk() {
        let s = Scratch::new("vault-back");
        s.dirs(&["vault/work/notes", "out"]);
        let (vault, away) = (s.0.join("vault"), s.0.join("out/work"));
        let (work, note) = (vault.join("work"), vault.join("work/notes/a.md"));
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&vault, &[]);
        d.files(&[&note]);
        d.events();
        fs::rename(&work, &away).unwrap();
        assert!(d.settled().touched_all);
        fs::rename(&away, &work).unwrap();
        assert!(d.settled().touched_all, "moved back");
        // Deleted, then made again with its notes in one burst.
        fs::remove_dir_all(&work).unwrap();
        assert!(d.settled().touched_all);
        fs::create_dir_all(work.join("notes")).unwrap();
        fs::write(&note, b"x").unwrap();
        assert!(d.settled().touched_all, "made again");
    }

    #[test]
    fn a_folder_deleted_outside_is_gone() {
        let s = Scratch::new("vault-gone");
        s.dirs(&["a/x"]);
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        fs::remove_dir_all(s.0.join("a")).unwrap();
        let c = d.settled();
        // The kernel reports a/x's own removal only once nothing holds it open. While
        // another process reads it, the re-read of a lets a/x go without naming it.
        let a = s.0.join("a");
        assert!(
            c.gone == [a.clone()] || c.gone == [a.clone(), a.join("x")],
            "{c:?}"
        );
        assert_eq!(c.listed, std::slice::from_ref(&s.0));
        assert_eq!(d.watched(), std::slice::from_ref(&s.0));
    }

    #[test]
    fn a_walk_past_the_watch_limit_still_lists_every_folder() {
        let s = Scratch::new("vault-limit");
        s.dirs(&["a/x", "b", "c"]);
        fs::write(s.0.join("c/n.md"), b"x").unwrap();
        let mut d = Driven::new();
        d.core.watcher.watch_limit = Some(2);
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        let c = fold(d.events(), &mut index);
        assert_eq!(c.walked, 1);
        assert_eq!(d.watch_count(), 2, "the limit holds");
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        assert_eq!(
            index.progress(),
            Progress::Complete {
                cut: Some(Cut::Watches)
            }
        );
    }

    #[test]
    fn an_open_note_in_a_folder_moved_out_of_the_vault_checks_the_disk() {
        let s = Scratch::new("vault-trash");
        s.dirs(&["v/a/b", "trash"]);
        let vault = s.0.join("v");
        let note = vault.join("a/b/n.md");
        fs::write(&note, b"x").unwrap();
        let mut d = Driven::new();
        d.open(&vault, &[]);
        d.files(&[&note]);
        d.events();
        fs::rename(vault.join("a"), s.0.join("trash/a")).unwrap();
        assert!(
            d.settled().touched_all,
            "the tab two folders down re-checks"
        );
    }

    #[test]
    fn a_folder_whose_reread_fails_keeps_its_listing_and_is_read_again() {
        let s = Scratch::new("vault-unread");
        s.dirs(&["a/x"]);
        fs::write(s.0.join("a/x/one.md"), b"1").unwrap();
        let a = s.0.join("a");
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        // Storage fails the read an event asks for.
        d.core.watcher.failing = vec![a.clone()];
        fs::write(a.join("two.md"), b"2").unwrap();
        d.await_events();
        let c = fold(d.quiet_events(), &mut index);
        assert!(c.listed.is_empty() && c.gone.is_empty(), "{c:?}");
        assert_eq!(d.watched(), [s.0.clone(), a.clone(), a.join("x")]);
        assert_eq!(
            index.below(&a),
            Below::Notes,
            "the folder keeps what it listed"
        );
        assert!(index.listing(&a.join("x")).is_some());
        // Storage answers again: the wait ends in a read that lists the new note.
        d.core.watcher.failing.clear();
        let c = fold(d.reread_events(), &mut index);
        assert_eq!(c.listed, std::slice::from_ref(&a));
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        assert_eq!(d.core.unread.deadline(), None);
    }

    /// Lose the kernel's queue as an overflow does, and run the re-walk it starts.
    fn rewalk_after_an_overflow(d: &mut Driven) -> Vec<Event> {
        let now = Instant::now();
        d.core.take_bytes(&overflow(), now, &d.out);
        d.core.settle_due(now + SETTLE_MOST, &d.out);
        d.walk();
        d.events()
    }

    #[test]
    fn a_rewalk_that_cannot_read_a_folder_keeps_what_is_beneath_it() {
        let s = Scratch::new("vault-unread-rewalk");
        s.dirs(&["a/x", "b"]);
        fs::write(s.0.join("a/x/one.md"), b"1").unwrap();
        let a = s.0.join("a");
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        let before = index.dump();
        // Events are lost while storage fails the folder's read.
        d.core.watcher.failing = vec![a.clone()];
        let c = fold(rewalk_after_an_overflow(&mut d), &mut index);
        assert_eq!(c.walked, 1, "the re-walk ends once: {c:?}");
        assert_eq!(index.dump(), before, "nothing the walk missed is dropped");
        assert_eq!(
            d.watched(),
            [s.0.clone(), a.clone(), a.join("x"), s.0.join("b")]
        );
        // Storage answers again, and a folder gone meanwhile is dropped then.
        fs::remove_dir_all(a.join("x")).unwrap();
        d.core.watcher.failing.clear();
        fold(d.reread_events(), &mut index);
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        assert!(index.listing(&a.join("x")).is_none());
    }

    #[test]
    fn a_rewalk_between_failed_reads_does_not_start_the_count_over() {
        let s = Scratch::new("vault-unread-count");
        s.dirs(&["a"]);
        let a = s.0.join("a");
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        d.core.watcher.failing = vec![a.clone()];
        fs::write(a.join("one.md"), b"1").unwrap();
        d.await_events();
        fold(d.quiet_events(), &mut index);
        assert_eq!(d.core.unread.dirs, [(a.clone(), 1)]);
        fold(rewalk_after_an_overflow(&mut d), &mut index);
        assert_eq!(d.core.unread.dirs, [(a.clone(), 2)]);
        assert!(d.core.deadline().is_some(), "the folder is read again");
    }

    #[test]
    fn the_folders_waiting_for_another_read_are_capped() {
        let mut unread = Unread::default();
        let now = Instant::now();
        for i in 0..MAX_UNREAD + 8 {
            unread.failed(&PathBuf::from(format!("/home/user/notes/{i}")), now);
        }
        assert_eq!(unread.dirs.len(), MAX_UNREAD);
    }

    #[test]
    fn a_folder_a_walk_cannot_read_is_read_once_storage_answers() {
        let s = Scratch::new("vault-unread-walk");
        s.dirs(&["a/x", "b"]);
        fs::write(s.0.join("a/x/one.md"), b"1").unwrap();
        let a = s.0.join("a");
        let mut d = Driven::new();
        d.core.watcher.failing = vec![a.clone()];
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        let c = fold(d.events(), &mut index);
        assert_eq!(c.walked, 1);
        assert_eq!(c.listed, [s.0.clone(), s.0.join("b")]);
        assert!(index.listing(&a).is_none(), "not listed as an empty folder");
        d.core.watcher.failing.clear();
        fold(d.reread_events(), &mut index);
        assert_eq!(index.dump(), crate::index::read(&s.0).dump());
        assert_eq!(
            d.watched(),
            [s.0.clone(), a.clone(), a.join("x"), s.0.join("b")]
        );
    }

    #[test]
    fn a_folder_whose_read_failed_is_read_when_the_tree_opens_it() {
        let s = Scratch::new("vault-asked");
        s.dirs(&["a/x"]);
        fs::write(s.0.join("a/n.md"), b"x").unwrap();
        let a = s.0.join("a");
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.core.watcher.failing = vec![a.clone()];
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        assert!(index.listing(&a).is_none());
        // Storage answers again, and the tree opens the folder before the wait
        // for another read has run.
        d.core.watcher.failing.clear();
        let generation = d.current.load(Ordering::SeqCst);
        let asked = Request::Prioritize {
            generation,
            dir: a.clone(),
        };
        d.core.serve(asked, &d.out);
        d.walk();
        fold(d.events(), &mut index);
        assert!(index.listing(&a).is_some_and(|l| l.has("n.md", false)));
        assert!(
            index.listing(&a.join("x")).is_some(),
            "and the folders beneath it are walked"
        );
    }

    #[test]
    fn a_folder_read_again_after_it_could_not_be_watched_is_watched() {
        let s = Scratch::new("vault-rewatch");
        s.dirs(&["a"]);
        let a = s.0.join("a");
        let mut d = Driven::new();
        d.core.watcher.watch_limit = Some(1);
        d.core.watcher.failing = vec![a.clone()];
        d.open(&s.0, &[]);
        d.events();
        assert_eq!(d.watch_count(), 1, "only the root could be watched");
        // The read that failed is made again, with room for a watch by then.
        d.core.watcher.watch_limit = None;
        d.core.watcher.failing.clear();
        let summary = Summary::of(d.reread_events());
        assert_eq!(summary.listed, std::slice::from_ref(&a));
        assert_eq!(d.watch_count(), 2);
        fs::write(a.join("n.md"), b"x").unwrap();
        assert_eq!(d.settled().listed, [a]);
    }

    #[test]
    fn a_walk_past_the_watch_limit_reads_each_folder_once() {
        let s = Scratch::new("vault-limit-once");
        s.dirs(&["a/x", "b"]);
        let (a, b) = (s.0.join("a"), s.0.join("b"));
        let mut d = Driven::new();
        d.core.watcher.watch_limit = Some(1);
        // The open folders are queued ahead of the walk, which reaches them again
        // through their parents.
        d.open(&s.0, &[a.clone(), a.join("x")]);
        d.events();
        let mut reads = d.take_reads();
        reads.sort();
        assert_eq!(reads, [s.0.clone(), a.clone(), a.join("x"), b]);
        // A change in the root reads the root again, and none of the folders
        // beneath it that hold no watch: they are not new.
        fs::write(s.0.join("n.md"), b"x").unwrap();
        assert_eq!(d.settled().listed, std::slice::from_ref(&s.0));
        assert_eq!(d.take_reads(), std::slice::from_ref(&s.0));
    }

    #[test]
    fn folders_already_queued_take_their_part_of_the_room() {
        let root = Path::new("/home/user/v");
        let mut walker = Walker::default();
        walker.add(root, vec![root.join("a"), root.join("b")], 2, Caps::VAULT);
        assert_eq!((walker.queue.len(), walker.cut), (2, None));
        walker.add(root, vec![root.join("c"), root.join("d")], 2, Caps::VAULT);
        assert_eq!((walker.queue.len(), walker.cut), (2, Some(Cut::Folders)));
    }

    #[test]
    fn a_note_written_through_a_temporary_file_is_no_rename() {
        let s = Scratch::new("vault-temporary");
        let note = s.0.join("a.md");
        fs::write(&note, b"x").unwrap();
        fs::write(s.0.join(".draft.md"), b"x").unwrap();
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        // An atomic save: a hidden file beside the note, renamed over it.
        crate::lane::disk::save_atomic(&note, b"saved").unwrap();
        let saved = d.settled();
        assert_eq!(saved.moves, []);
        assert_eq!(saved.touched, std::slice::from_ref(&s.0));
        assert_eq!(saved.listed, std::slice::from_ref(&s.0));
        // A hidden file given a shown name is a rename all the same, a note or
        // not: a tab open on it follows.
        fs::rename(s.0.join(".draft.md"), s.0.join("draft.md")).unwrap();
        assert_eq!(
            d.settled().moves,
            [moved(&s.0.join(".draft.md"), &s.0.join("draft.md"))]
        );
        fs::write(s.0.join(".todo.txt"), b"x").unwrap();
        d.settled();
        fs::rename(s.0.join(".todo.txt"), s.0.join("todo.txt")).unwrap();
        assert_eq!(
            d.settled().moves,
            [moved(&s.0.join(".todo.txt"), &s.0.join("todo.txt"))]
        );
    }

    #[test]
    fn folders_read_with_no_watch_go_with_the_watched_folder_over_them() {
        let s = Scratch::new("vault-unwatched-gone");
        s.dirs(&["a/x"]);
        let a = s.0.join("a");
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        // Room for the root's watch and a's: a/x is read and kept with none.
        d.core.watcher.watch_limit = Some(2);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        assert_eq!(d.watched(), [s.0.clone(), a.clone(), a.join("x")]);
        fs::remove_dir_all(&a).unwrap();
        d.await_events();
        fold(d.quiet_events(), &mut index);
        assert_eq!(d.watched(), std::slice::from_ref(&s.0));
        // Made again, the folder and what is in it are read as new.
        s.dirs(&["a/x"]);
        fs::write(a.join("x/n.md"), b"x").unwrap();
        d.await_events();
        fold(d.quiet_events(), &mut index);
        assert!(
            index
                .listing(&a.join("x"))
                .is_some_and(|l| l.has("n.md", false))
        );
    }

    #[test]
    fn a_folder_renamed_to_a_hidden_name_lets_go_of_its_watches() {
        let s = Scratch::new("vault-hidden-move");
        s.dirs(&["a/x", "b"]);
        let b = s.0.join("b");
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        assert_eq!(d.watch_count(), 4);
        // Both halves of the rename are seen, the new name through b's watch.
        fs::rename(s.0.join("a"), b.join(".a")).unwrap();
        d.settled();
        assert_eq!(d.watched(), [s.0.clone(), b]);
        assert_eq!(d.watch_count(), 2);
    }

    #[test]
    fn a_folder_that_keeps_failing_is_let_go_of_after_its_rereads() {
        let s = Scratch::new("vault-unread-for-good");
        s.dirs(&["a/x"]);
        let a = s.0.join("a");
        let mut d = Driven::new();
        d.open(&s.0, &[]);
        d.events();
        d.core.watcher.failing = vec![a.clone()];
        fs::write(a.join("n.md"), b"x").unwrap();
        d.await_events();
        d.quiet_events();
        d.take_reads();
        for _ in 0..REREADS {
            assert!(d.reread_events().is_empty());
        }
        assert_eq!(d.take_reads().len(), usize::from(REREADS));
        assert_eq!(d.core.unread.deadline(), None, "no read is left waiting");
        assert_eq!(d.watched(), [s.0.clone(), a.clone(), a.join("x")]);
    }

    #[test]
    fn a_folder_the_user_may_not_read_lists_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let s = Scratch::new("vault-denied");
        s.dirs(&["a/x"]);
        fs::write(s.0.join("a/n.md"), b"x").unwrap();
        let a = s.0.join("a");
        fs::set_permissions(&a, fs::Permissions::from_mode(0o000)).unwrap();
        let mut d = Driven::new();
        let mut index = Index::new(s.0.clone(), Caps::VAULT);
        d.open(&s.0, &[]);
        fold(d.events(), &mut index);
        fs::set_permissions(&a, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(index.listing(&a).map(Listing::len), Some(0));
        assert_eq!(d.core.unread.deadline(), None, "it is not read again");
    }
}
