//! The vault's index on the frame thread: each folder the vault lane has read, as
//! the listing the tree draws, and whether any note sits beneath it. The lane
//! streams listings and the frame thread merges them; nothing here reads the disk.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::lane::vault::{Event, FolderListing, Moved};
use crate::tree::{renamed_path, shown_below, shown_level};

/// Limits on one vault's index, so a root that is not a notes folder (a home
/// folder, a mount) cannot fill memory or the user's inotify watches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Caps {
    pub folders: usize,
    pub notes: usize,
    /// Folders deeper than this many levels below the root are not read.
    pub depth: usize,
}

impl Caps {
    pub const VAULT: Caps = Caps {
        folders: 20_000,
        notes: 500_000,
        depth: 32,
    };
}

/// Why a walk stopped before the end of the vault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    Folders,
    Notes,
    /// The per-user inotify watch limit is spent.
    Watches,
}

/// Whether the vault's walk has ended, and where it stopped short if it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Progress {
    Walking,
    Complete { cut: Option<Cut> },
}

/// Whether any note sits beneath a folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Below {
    /// Some folder beneath it is not read yet.
    Unknown,
    Notes,
    Empty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    start: u32,
    len: u16,
    is_dir: bool,
}

/// One folder's entries as the tree lists them: its folders, then its notes, each
/// sorted by the lowercased name the tree shows. Names are stored end to end in one
/// string. Hidden entries and files that are not notes are never in it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Listing {
    names: Box<str>,
    entries: Box<[Entry]>,
    notes: u32,
}

impl Listing {
    /// Sort and pack items, each an entry's file name and whether it is a folder.
    /// The caller has already left out what the tree does not list.
    pub fn new(mut items: Vec<(String, bool)>) -> Self {
        items.sort_by(|a, b| order((&a.0, a.1), (&b.0, b.1)));
        let mut names = String::with_capacity(items.iter().map(|(n, _)| n.len()).sum());
        let mut entries = Vec::with_capacity(items.len());
        let mut notes = 0;
        for (name, is_dir) in &items {
            let (Ok(start), Ok(len)) = (u32::try_from(names.len()), u16::try_from(name.len()))
            else {
                break;
            };
            names.push_str(name);
            entries.push(Entry {
                start,
                len,
                is_dir: *is_dir,
            });
            notes += u32::from(!is_dir);
        }
        Self {
            names: names.into_boxed_str(),
            entries: entries.into_boxed_slice(),
            notes,
        }
    }

    fn name(&self, entry: Entry) -> &str {
        let start = entry.start as usize;
        self.names
            .get(start..start + usize::from(entry.len))
            .unwrap_or("")
    }

    /// Each entry's file name and whether it is a folder, in the tree's order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, bool)> + '_ {
        self.entries.iter().map(|&e| (self.name(e), e.is_dir))
    }

    /// The folders' names, which come first.
    pub fn folders(&self) -> impl Iterator<Item = &str> + '_ {
        self.iter()
            .take_while(|&(_, is_dir)| is_dir)
            .map(|(name, _)| name)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn notes(&self) -> usize {
        self.notes as usize
    }

    /// Whether it holds an entry named name that is a folder (is_dir) or a note.
    pub fn has(&self, name: &str, is_dir: bool) -> bool {
        let key = (name, is_dir);
        let at = self
            .entries
            .partition_point(|&e| order((self.name(e), e.is_dir), key) == Ordering::Less);
        self.entries[at..]
            .iter()
            .take_while(|&&e| order((self.name(e), e.is_dir), key) == Ordering::Equal)
            .any(|&e| self.name(e) == name)
    }

    /// The same listing with the entry name added.
    fn with(&self, name: &str, is_dir: bool) -> Self {
        let mut items: Vec<(String, bool)> = self.iter().map(|(n, d)| (n.to_string(), d)).collect();
        items.push((name.to_string(), is_dir));
        Self::new(items)
    }

    /// The same listing without the entry name.
    fn without(&self, name: &str) -> Self {
        let items = self
            .iter()
            .filter(|&(n, _)| n != name)
            .map(|(n, d)| (n.to_string(), d))
            .collect();
        Self::new(items)
    }
}

/// The name the tree shows for an entry: a note's file name without its suffix.
pub(crate) fn shown(name: &str, is_dir: bool) -> &str {
    if is_dir {
        return name;
    }
    name.len()
        .checked_sub(3)
        .filter(|&at| {
            name.get(at..)
                .is_some_and(|ext| ext.eq_ignore_ascii_case(".md"))
        })
        .and_then(|at| name.get(..at))
        .unwrap_or(name)
}

/// The tree's order: folders first, then by the lowercased shown name.
fn order(a: (&str, bool), b: (&str, bool)) -> Ordering {
    b.1.cmp(&a.1)
        .then_with(|| lower(shown(a.0, a.1)).cmp(lower(shown(b.0, b.1))))
}

fn lower(s: &str) -> impl Iterator<Item = char> + '_ {
    s.chars().flat_map(char::to_lowercase)
}

struct Node {
    listing: Arc<Listing>,
    below: Below,
    /// Listed child folders whose subtree is not read to its end.
    pending: u32,
    /// Listed child folders with a note beneath them.
    noted: u32,
    /// The walk that last sent the listing.
    epoch: u32,
}

/// Every folder of one vault the lane has read, keyed by path. A node finds its
/// parent by its path, so dropping a subtree needs no fix-up of other nodes.
pub(crate) struct Index {
    root: PathBuf,
    caps: Caps,
    nodes: HashMap<Arc<Path>, Node>,
    notes: usize,
    progress: Progress,
    /// A cap a merge ran into.
    full: Option<Cut>,
    /// The path of the child folder being counted, reused across counts.
    child: PathBuf,
    /// Moves whenever a folder's listing is added, changed or dropped.
    version: u64,
}

impl Index {
    pub fn new(root: PathBuf, caps: Caps) -> Self {
        Self {
            root,
            caps,
            nodes: HashMap::new(),
            notes: 0,
            progress: Progress::Walking,
            full: None,
            child: PathBuf::new(),
            version: 0,
        }
    }

    /// A number that moves whenever the folders or their listings change, so a copy
    /// of them taken at one version is the index as long as the number stays.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The folders the index holds in the order the walk reads them, nearest the
    /// root first. The flag says whether a folder at the depth cap lists folders
    /// the index does not hold.
    pub fn walk_order(&self) -> (Vec<FolderListing>, bool) {
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut levels = Vec::with_capacity(self.nodes.len());
        let mut past_depth = false;
        let folder = |(dir, node): (&Arc<Path>, &Node)| FolderListing {
            dir: dir.clone(),
            listing: node.listing.clone(),
            epoch: node.epoch,
        };
        let Some(root) = self.nodes.get_key_value(self.root.as_path()) else {
            return (order, past_depth);
        };
        order.push(folder(root));
        levels.push(0);
        let mut child = PathBuf::new();
        let mut at = 0;
        while let (Some(parent), Some(&level)) = (order.get(at), levels.get(at)) {
            let (dir, listing) = (parent.dir.clone(), parent.listing.clone());
            child.as_mut_os_string().clear();
            child.push(&*dir);
            for name in listing.folders() {
                child.push(name);
                match self.nodes.get_key_value(child.as_path()) {
                    Some(found) => {
                        order.push(folder(found));
                        levels.push(level + 1);
                    }
                    None => past_depth |= level >= self.caps.depth,
                }
                child.pop();
            }
            at += 1;
        }
        (order, past_depth)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn progress(&self) -> Progress {
        self.progress
    }

    /// Where the index stopped short of the vault: a cap a merge ran into since the
    /// last walk ended, or the one that walk reported.
    pub fn cut(&self) -> Option<Cut> {
        match self.progress {
            Progress::Complete { cut } => self.full.or(cut),
            Progress::Walking => self.full,
        }
    }

    #[cfg(any(test, feature = "dev"))]
    pub fn folders(&self) -> usize {
        self.nodes.len()
    }

    #[cfg(any(test, feature = "dev"))]
    pub fn notes(&self) -> usize {
        self.notes
    }

    /// The bytes the listings hold.
    #[cfg(any(test, feature = "dev"))]
    pub fn bytes(&self) -> usize {
        self.nodes
            .iter()
            .map(|(dir, n)| {
                dir.as_os_str().len()
                    + n.listing.names.len()
                    + n.listing.entries.len() * std::mem::size_of::<Entry>()
                    + std::mem::size_of::<Node>()
            })
            .sum()
    }

    /// Every folder with its entries and what lies beneath it, sorted by path.
    #[cfg(test)]
    #[expect(clippy::type_complexity, reason = "a test's whole-index comparison")]
    pub fn dump(&self) -> Vec<(PathBuf, Vec<(String, bool)>, Below)> {
        let mut all: Vec<_> = self
            .nodes
            .iter()
            .map(|(dir, n)| {
                let entries = n.listing.iter().map(|(name, d)| (name.to_string(), d));
                (dir.to_path_buf(), entries.collect(), n.below)
            })
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }

    pub fn listing(&self, dir: &Path) -> Option<&Listing> {
        self.nodes.get(dir).map(|n| &*n.listing)
    }

    pub fn below(&self, dir: &Path) -> Below {
        self.nodes.get(dir).map_or(Below::Unknown, |n| n.below)
    }

    /// Whether folder dir is known to hold an entry named name, a note or a folder.
    pub fn has_entry(&self, dir: &Path, name: &str) -> bool {
        self.listing(dir)
            .is_some_and(|l| l.has(name, true) || l.has(name, false))
    }

    /// Take what the vault lane sent about the folders. Returns whether the index
    /// changed; answers about the open files change nothing here.
    pub fn apply(&mut self, event: &Event) -> bool {
        match event {
            Event::Folders(folders) => {
                for folder in folders {
                    self.merge(folder.dir.clone(), folder.listing.clone(), folder.epoch);
                }
                true
            }
            Event::Gone(dirs) => {
                for dir in dirs {
                    self.gone(dir);
                }
                true
            }
            Event::Moves(moves) => {
                for Moved { from, to } in moves {
                    self.moved(from, to);
                }
                true
            }
            Event::Walked {
                epoch, cut, unread, ..
            } => {
                // A walk storage failed in did not reach what lies beneath the
                // folders it could not read, so those keep their listings.
                match unread {
                    0 => self.walked(*epoch, *cut),
                    _ => self.ended(*cut),
                }
                true
            }
            Event::Touched(_) | Event::TouchedAll | Event::Abandoned => false,
        }
    }

    /// Take dir's listing as read by the walk epoch. Child folders it no longer
    /// lists are dropped with their subtrees. Refused past a cap, which the index
    /// then reports.
    pub fn merge(&mut self, dir: Arc<Path>, listing: Arc<Listing>, epoch: u32) -> bool {
        let Some(level) = shown_level(&self.root, &dir) else {
            return false;
        };
        let old_notes = self.nodes.get(&*dir).map_or(0, |n| n.listing.notes());
        if !self.nodes.contains_key(&*dir) && self.nodes.len() >= self.caps.folders {
            self.full = Some(Cut::Folders);
            return false;
        }
        if self.notes.saturating_sub(old_notes) + listing.notes() > self.caps.notes {
            self.full = Some(Cut::Notes);
            return false;
        }
        let dropped: Vec<PathBuf> = self
            .nodes
            .get(&*dir)
            .map(|old| {
                old.listing
                    .folders()
                    .filter(|name| !listing.has(name, true))
                    .map(|name| dir.join(name))
                    .collect()
            })
            .unwrap_or_default();
        for child in &dropped {
            self.drop_subtree(child);
        }
        if self
            .nodes
            .get(&*dir)
            .is_none_or(|old| *old.listing != *listing)
        {
            self.version = self.version.wrapping_add(1);
        }
        let (pending, noted) = self.count(&dir, level, &listing);
        let before = self.below(&dir);
        let below = settle(listing.notes(), pending, noted);
        self.notes = self.notes.saturating_sub(old_notes) + listing.notes();
        self.nodes.insert(
            dir.clone(),
            Node {
                listing,
                below,
                pending,
                noted,
                epoch,
            },
        );
        self.changed(&dir, before, below);
        true
    }

    /// A walk ended, with every listing left as it is. A cap the index ran into is
    /// measured again from here.
    fn ended(&mut self, cut: Option<Cut>) {
        self.progress = Progress::Complete { cut };
        self.full = None;
    }

    /// The walk epoch ended: drop what it did not read again.
    pub fn walked(&mut self, epoch: u32, cut: Option<Cut>) {
        self.ended(cut);
        let mut stale: Vec<Arc<Path>> = self
            .nodes
            .iter()
            .filter(|(_, n)| n.epoch != epoch)
            .map(|(dir, _)| dir.clone())
            .collect();
        stale.sort_by_key(|dir| dir.components().count());
        for dir in stale {
            self.gone(&dir);
        }
    }

    /// Carry the subtree at from to to, listings and all, reading nothing. A folder
    /// moved out of the vault, or to a hidden name, is dropped. A note's move
    /// changes nothing here; the folders' listings follow when they are read again.
    pub fn moved(&mut self, from: &Path, to: &Path) {
        if !self.nodes.contains_key(from) {
            return;
        }
        self.version = self.version.wrapping_add(1);
        if !shown_below(&self.root, to) {
            self.gone(from);
            return;
        }
        let mut carried = Vec::new();
        let mut stack = vec![from.to_path_buf()];
        while let Some(at) = stack.pop() {
            let Some(node) = self.nodes.remove(at.as_path()) else {
                continue;
            };
            stack.extend(node.listing.folders().map(|name| at.join(name)));
            match renamed_path(&at, from, to) {
                Some(new) => carried.push((Arc::<Path>::from(new), node)),
                None => self.notes = self.notes.saturating_sub(node.listing.notes()),
            }
        }
        self.drop_subtree(to);
        let releveled = self.level(from) != self.level(to);
        if releveled {
            // Deepest first, so each folder counts children already counted at their
            // new depth.
            carried.sort_by_key(|(dir, _)| std::cmp::Reverse(dir.components().count()));
        }
        let recount: Vec<Arc<Path>> = match releveled {
            true => carried.iter().map(|(key, _)| key.clone()).collect(),
            false => Vec::new(),
        };
        for (key, node) in carried {
            self.nodes.insert(key, node);
        }
        for key in &recount {
            self.recount(key);
        }
        for dir in [from.parent(), to.parent()].into_iter().flatten() {
            self.recount(dir);
        }
    }

    /// Drop the subtree at dir, a folder that is gone from the disk.
    pub fn gone(&mut self, dir: &Path) {
        if !self.nodes.contains_key(dir) {
            return;
        }
        self.drop_subtree(dir);
        if let Some(parent) = dir.parent() {
            self.recount(parent);
        }
    }

    /// List an entry the editor just made in dir, before the watch reports it. A
    /// folder starts out empty.
    pub fn insert_entry(&mut self, dir: &Path, name: &str, is_dir: bool) {
        self.list_entry(dir, name, is_dir, true);
    }

    /// List name in dir. A folder just made is known to be empty; one that came
    /// from elsewhere keeps the listing it brought, or none when it was never
    /// read, so the tree still asks for it.
    fn list_entry(&mut self, dir: &Path, name: &str, is_dir: bool, made: bool) {
        let Some(node) = self.nodes.get(dir) else {
            return;
        };
        if node.listing.has(name, is_dir) {
            return;
        }
        let (epoch, listing) = (node.epoch, node.listing.with(name, is_dir));
        if is_dir && made {
            let child = dir.join(name);
            if !self.nodes.contains_key(child.as_path()) {
                self.merge(Arc::from(child), Arc::new(Listing::default()), epoch);
            }
        }
        self.merge(Arc::from(dir), Arc::new(listing), epoch);
    }

    /// Follow an entry the editor renamed or moved from from to to: its listings
    /// move with it and the two folders list it under its new name.
    pub fn relocate(&mut self, from: &Path, to: &Path, is_dir: bool) {
        self.moved(from, to);
        if let (Some(dir), Some(name)) = (from.parent(), from.file_name().and_then(|n| n.to_str()))
            && let Some(node) = self.nodes.get(dir)
        {
            let (epoch, listing) = (node.epoch, node.listing.without(name));
            self.merge(Arc::from(dir), Arc::new(listing), epoch);
        }
        if let (Some(dir), Some(name)) = (to.parent(), to.file_name().and_then(|n| n.to_str())) {
            self.list_entry(dir, name, is_dir, false);
        }
    }

    /// How many folders below the root dir sits.
    fn level(&self, dir: &Path) -> usize {
        dir.strip_prefix(&self.root)
            .map_or(0, |rel| rel.components().count())
    }

    /// Drop the node at dir and every node beneath it, found through the listings
    /// so the cost is the subtree's, not the vault's.
    fn drop_subtree(&mut self, dir: &Path) {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(at) = stack.pop() {
            let Some(node) = self.nodes.remove(at.as_path()) else {
                continue;
            };
            self.version = self.version.wrapping_add(1);
            self.notes = self.notes.saturating_sub(node.listing.notes());
            stack.extend(node.listing.folders().map(|name| at.join(name)));
        }
    }

    /// Count dir's child folders again, after one of them came or went.
    fn recount(&mut self, dir: &Path) {
        let Some(node) = self.nodes.get(dir) else {
            return;
        };
        let listing = node.listing.clone();
        let (pending, noted) = self.count(dir, self.level(dir), &listing);
        let Some(node) = self.nodes.get_mut(dir) else {
            return;
        };
        let before = node.below;
        node.pending = pending;
        node.noted = noted;
        node.below = settle(listing.notes(), pending, noted);
        let after = node.below;
        self.changed(dir, before, after);
    }

    /// How many of listing's folders, in dir at level, are not read to their end,
    /// and how many have a note beneath them. Folders past the depth cap are read
    /// only when the tree opens one, and count as holding nothing.
    fn count(&mut self, dir: &Path, level: usize, listing: &Listing) -> (u32, u32) {
        if level >= self.caps.depth {
            return (0, 0);
        }
        let (mut pending, mut noted) = (0, 0);
        let child = &mut self.child;
        child.as_mut_os_string().clear();
        child.push(dir);
        for name in listing.folders() {
            child.push(name);
            match self
                .nodes
                .get(child.as_path())
                .map_or(Below::Unknown, |n| n.below)
            {
                Below::Unknown => pending += 1,
                Below::Notes => noted += 1,
                Below::Empty => {}
            }
            child.pop();
        }
        (pending, noted)
    }

    /// Carry a folder's change from before to after up the chain of folders that
    /// list it, as far as it changes anything.
    fn changed(&mut self, dir: &Path, mut before: Below, mut after: Below) {
        if self.level(dir) > self.caps.depth {
            return;
        }
        let mut at = dir;
        while before != after {
            let (Some(parent), Some(name)) = (at.parent(), at.file_name().and_then(|n| n.to_str()))
            else {
                return;
            };
            let Some(node) = self.nodes.get_mut(parent) else {
                return;
            };
            if !node.listing.has(name, true) {
                return;
            }
            match before {
                Below::Unknown => node.pending = node.pending.saturating_sub(1),
                Below::Notes => node.noted = node.noted.saturating_sub(1),
                Below::Empty => {}
            }
            match after {
                Below::Unknown => node.pending += 1,
                Below::Notes => node.noted += 1,
                Below::Empty => {}
            }
            before = node.below;
            node.below = settle(node.listing.notes(), node.pending, node.noted);
            after = node.below;
            at = parent;
        }
    }
}

fn settle(notes: usize, pending: u32, noted: u32) -> Below {
    if notes > 0 || noted > 0 {
        Below::Notes
    } else if pending == 0 {
        Below::Empty
    } else {
        Below::Unknown
    }
}

/// The vault at root read whole on the calling thread, each folder with the
/// listing the vault lane builds for it.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn read(root: &Path) -> Index {
    let caps = Caps::VAULT;
    let mut index = Index::new(root.to_path_buf(), caps);
    let mut queue = std::collections::VecDeque::from([(root.to_path_buf(), 0)]);
    let mut cut = None;
    while let Some((dir, level)) = queue.pop_front() {
        let listing = crate::lane::vault::read_listing(&dir, caps).unwrap_or_default();
        if level < caps.depth {
            queue.extend(listing.folders().map(|name| (dir.join(name), level + 1)));
        }
        if !index.merge(Arc::from(dir), Arc::new(listing), 1) {
            cut = index.full;
            break;
        }
    }
    index.walked(1, cut);
    index
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::index::*;

    /// A fresh scratch directory per test, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bnknotes-index-{}-{}",
                std::process::id(),
                name
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn files(&self, paths: &[&str]) {
            for path in paths {
                let path = self.0.join(path);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                if path.extension().is_some() {
                    fs::write(path, b"x").unwrap();
                } else {
                    fs::create_dir_all(path).unwrap();
                }
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn listing(items: &[(&str, bool)]) -> Arc<Listing> {
        Arc::new(Listing::new(
            items.iter().map(|&(n, d)| (n.to_string(), d)).collect(),
        ))
    }

    fn at(root: &Path, rel: &str) -> Arc<Path> {
        Arc::from(root.join(rel))
    }

    #[test]
    fn a_listing_sorts_folders_first_then_by_shown_name() {
        let l = listing(&[
            ("b.md", false),
            ("Zed", true),
            ("A.md", false),
            ("alpha", true),
            ("c.MD", false),
        ]);
        let names: Vec<&str> = l.iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["alpha", "Zed", "A.md", "b.md", "c.MD"]);
        assert_eq!(l.notes(), 3);
        assert!(l.has("Zed", true) && !l.has("Zed", false));
        assert!(l.has("c.MD", false) && !l.has("c.md", false));
        assert_eq!(shown("c.MD", false), "c");
        assert_eq!(shown("notes.md", true), "notes.md");
    }

    #[test]
    fn the_version_moves_when_the_folders_change_and_not_when_one_is_read_again_unchanged() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        let mut last = index.version();
        let mut moved = |index: &Index| {
            let now = index.version();
            let changed = now != last;
            last = now;
            changed
        };
        index.merge(at(&root, ""), listing(&[("a", true), ("n.md", false)]), 1);
        assert!(moved(&index), "a new folder");
        index.merge(at(&root, "a"), listing(&[("m.md", false)]), 1);
        assert!(moved(&index), "another new folder");
        index.merge(at(&root, ""), listing(&[("a", true), ("n.md", false)]), 2);
        assert!(!moved(&index), "the same listing read again");
        index.walked(2, None);
        assert!(
            moved(&index),
            "the walk dropped the folder it did not read again"
        );
        index.merge(at(&root, "a"), listing(&[("m.md", false)]), 2);
        index.merge(at(&root, ""), listing(&[("a", true), ("o.md", false)]), 2);
        assert!(moved(&index), "a note renamed");
        index.moved(&root.join("a"), &root.join("b"));
        assert!(moved(&index), "a folder moved");
        index.moved(&root.join("gone"), &root.join("c"));
        assert!(!moved(&index), "a move of a folder the index does not hold");
        index.gone(&root.join("b"));
        assert!(moved(&index), "a folder gone");
        index.insert_entry(&root, "new.md", false);
        assert!(moved(&index), "a note the editor made");
    }

    #[test]
    fn walk_order_lists_the_folders_nearest_the_root_first() {
        let s = Scratch::new("walkorder");
        s.files(&["z.md", "b/deep/d.md", "a/x.md", "a/y/y.md", "c"]);
        let index = read(&s.0);
        let (order, past_depth) = index.walk_order();
        let dirs: Vec<String> = order
            .iter()
            .map(|f| f.dir.strip_prefix(&s.0).unwrap().display().to_string())
            .collect();
        assert_eq!(dirs, ["", "a", "b", "c", "a/y", "b/deep"]);
        assert!(!past_depth);
    }

    #[test]
    fn walk_order_says_when_the_depth_cap_leaves_folders_out() {
        let s = Scratch::new("pastdepth");
        s.files(&["a.md", "x/b.md", "x/y/c.md"]);
        let caps = Caps {
            depth: 1,
            ..Caps::VAULT
        };
        let mut index = Index::new(s.0.clone(), caps);
        for dir in [s.0.clone(), s.0.join("x")] {
            let l = crate::lane::vault::read_listing(&dir, caps).unwrap();
            index.merge(Arc::from(dir), Arc::new(l), 1);
        }
        index.walked(1, None);
        let (order, past_depth) = index.walk_order();
        assert_eq!(order.len(), 2);
        assert!(past_depth, "x lists y, which is past the cap");
        // A folder the tree opened past the cap is in the set, and its own
        // subfolders still are not.
        let y = s.0.join("x/y");
        let l = crate::lane::vault::read_listing(&y, caps).unwrap();
        index.merge(Arc::from(y), Arc::new(l), 1);
        let (order, past_depth) = index.walk_order();
        assert_eq!(order.len(), 3);
        assert!(!past_depth, "nothing below the cap is left out");
    }

    #[test]
    fn below_settles_as_subtrees_complete() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[("a", true), ("e", true)]), 1);
        index.merge(at(&root, "a"), listing(&[("b", true)]), 1);
        index.merge(at(&root, "e"), listing(&[]), 1);
        index.merge(at(&root, "a/b"), listing(&[("c", true)]), 1);
        assert_eq!(index.below(&root.join("a")), Below::Unknown);
        assert_eq!(index.below(&root), Below::Unknown);
        assert_eq!(index.below(&root.join("e")), Below::Empty);
        index.merge(at(&root, "a/b/c"), listing(&[("deep.md", false)]), 1);
        assert_eq!(index.below(&root.join("a/b")), Below::Notes);
        assert_eq!(index.below(&root.join("a")), Below::Notes);
        assert_eq!(index.below(&root), Below::Notes);
    }

    #[test]
    fn a_note_deleted_outside_empties_its_folders_up_the_chain() {
        let s = Scratch::new("deleted");
        s.files(&["a/b/n.md", "keep.md"]);
        let mut index = read(&s.0);
        assert_eq!(index.below(&s.0.join("a")), Below::Notes);
        fs::remove_file(s.0.join("a/b/n.md")).unwrap();
        let dir = s.0.join("a/b");
        let reread = crate::lane::vault::read_listing(&dir, Caps::VAULT).unwrap();
        index.merge(Arc::from(dir), Arc::new(reread), 2);
        assert_eq!(index.below(&s.0.join("a/b")), Below::Empty);
        assert_eq!(index.below(&s.0.join("a")), Below::Empty);
        assert_eq!(
            index.below(&s.0),
            Below::Notes,
            "the root keeps its own note"
        );
        assert_eq!(index.notes(), 1);
    }

    #[test]
    fn a_note_made_outside_brings_its_folders_back() {
        let s = Scratch::new("made");
        s.files(&["a/b"]);
        let mut index = read(&s.0);
        assert_eq!(index.below(&s.0.join("a")), Below::Empty);
        s.files(&["a/b/n.md"]);
        let dir = s.0.join("a/b");
        let reread = crate::lane::vault::read_listing(&dir, Caps::VAULT).unwrap();
        index.merge(Arc::from(dir), Arc::new(reread), 2);
        assert_eq!(index.below(&s.0.join("a")), Below::Notes);
        assert_eq!(index.below(&s.0), Below::Notes);
    }

    #[test]
    fn a_relocated_folder_that_was_never_read_stays_unread() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[("a", true), ("b", true)]), 1);
        index.merge(at(&root, "a"), listing(&[("n.md", false)]), 1);
        // b was never read. Renamed, the root lists it under its new name, and it
        // holds no listing, so the tree asks for one when it is opened.
        index.relocate(&root.join("b"), &root.join("c"), true);
        let listed = index.listing(&root).unwrap();
        assert!(listed.has("c", true) && !listed.has("b", true));
        assert!(index.listing(&root.join("c")).is_none());
        // a was read, and brings its listing.
        index.relocate(&root.join("a"), &root.join("z"), true);
        assert!(
            index
                .listing(&root.join("z"))
                .is_some_and(|l| l.has("n.md", false))
        );
        // A folder just made is known to be empty.
        index.insert_entry(&root, "new", true);
        assert!(
            index
                .listing(&root.join("new"))
                .is_some_and(|l| l.len() == 0)
        );
    }

    #[test]
    fn moved_rekeys_a_subtree_and_reads_nothing() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[("a", true)]), 1);
        index.merge(at(&root, "a"), listing(&[("b", true)]), 1);
        index.merge(at(&root, "a/b"), listing(&[("n.md", false)]), 1);
        index.moved(&root.join("a"), &root.join("z"));
        assert!(index.listing(&root.join("a")).is_none());
        assert!(
            index
                .listing(&root.join("z/b"))
                .is_some_and(|l| l.has("n.md", false))
        );
        assert_eq!(index.below(&root.join("z")), Below::Notes);
        // The root still lists a until its own listing is read again.
        assert_eq!(index.below(&root), Below::Unknown);
        index.merge(at(&root, ""), listing(&[("z", true)]), 1);
        assert_eq!(index.below(&root), Below::Notes);
        assert_eq!(index.folders(), 3);
    }

    #[test]
    fn a_folder_moved_out_of_the_vault_is_dropped() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[("a", true)]), 1);
        index.merge(at(&root, "a"), listing(&[("n.md", false)]), 1);
        index.moved(&root.join("a"), Path::new("/home/user/elsewhere"));
        assert_eq!(index.folders(), 1);
        assert_eq!(index.notes(), 0);
        // A folder moved to a hidden name leaves the tree as well.
        index.merge(at(&root, ""), listing(&[("b", true)]), 1);
        index.merge(at(&root, "b"), listing(&[("n.md", false)]), 1);
        index.moved(&root.join("b"), &root.join(".trash/b"));
        assert_eq!(index.folders(), 1);
        assert_eq!(index.notes(), 0);
    }

    #[test]
    fn the_index_stops_at_its_caps_and_says_which() {
        let root = PathBuf::from("/home/user/notes");
        let caps = Caps {
            folders: 2,
            notes: 3,
            depth: 32,
        };
        let mut index = Index::new(root.clone(), caps);
        assert!(index.merge(at(&root, ""), listing(&[("a", true), ("b", true)]), 1));
        assert!(index.merge(
            at(&root, "a"),
            listing(&[("1.md", false), ("2.md", false)]),
            1
        ));
        assert!(
            !index.merge(at(&root, "b"), listing(&[]), 1),
            "a third folder"
        );
        assert_eq!(index.cut(), Some(Cut::Folders));
        let mut index = Index::new(root.clone(), caps);
        index.merge(
            at(&root, ""),
            listing(&[("a", true), ("1.md", false), ("2.md", false)]),
            1,
        );
        assert!(!index.merge(
            at(&root, "a"),
            listing(&[("3.md", false), ("4.md", false)]),
            1
        ));
        assert_eq!(index.cut(), Some(Cut::Notes));
        assert_eq!(index.notes(), 2);
    }

    #[test]
    fn a_rewalk_drops_folders_it_did_not_see_again() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[("a", true), ("gone", true)]), 1);
        index.merge(at(&root, "a"), listing(&[("n.md", false)]), 1);
        index.merge(at(&root, "gone"), listing(&[("old.md", false)]), 1);
        index.walked(1, None);
        // Events were lost while gone was deleted; the re-walk reads what is left.
        index.merge(at(&root, "a"), listing(&[("n.md", false)]), 2);
        index.merge(at(&root, ""), listing(&[("a", true), ("gone", true)]), 2);
        index.walked(2, None);
        assert!(index.listing(&root.join("gone")).is_none());
        assert_eq!(index.notes(), 1);
        assert_eq!(index.below(&root), Below::Notes);
    }

    #[test]
    fn a_vault_back_under_its_cap_stops_saying_so() {
        let root = PathBuf::from("/home/user/notes");
        let caps = Caps {
            folders: 2,
            notes: 100,
            depth: 32,
        };
        let mut index = Index::new(root.clone(), caps);
        index.merge(at(&root, ""), listing(&[("a", true), ("b", true)]), 1);
        index.merge(at(&root, "a"), listing(&[]), 1);
        assert!(!index.merge(at(&root, "b"), listing(&[]), 1));
        index.walked(1, Some(Cut::Folders));
        assert_eq!(index.cut(), Some(Cut::Folders));
        // b is deleted, and the next walk reads the whole vault.
        index.merge(at(&root, ""), listing(&[("a", true)]), 2);
        index.merge(at(&root, "a"), listing(&[]), 2);
        index.walked(2, None);
        assert_eq!(index.cut(), None);
    }

    #[test]
    fn a_folder_moved_above_the_depth_cap_counts_its_folders_again() {
        let root = PathBuf::from("/home/user/notes");
        let caps = Caps {
            folders: 100,
            notes: 100,
            depth: 2,
        };
        let mut index = Index::new(root.clone(), caps);
        index.merge(at(&root, ""), listing(&[("p", true)]), 1);
        index.merge(at(&root, "p"), listing(&[("d", true)]), 1);
        // d sits at the cap, so its folder s is never read and counts as empty.
        index.merge(at(&root, "p/d"), listing(&[("s", true)]), 1);
        assert_eq!(index.below(&root.join("p/d")), Below::Empty);
        index.moved(&root.join("p/d"), &root.join("d"));
        index.merge(at(&root, ""), listing(&[("d", true), ("p", true)]), 1);
        assert_eq!(
            index.below(&root.join("d")),
            Below::Unknown,
            "s is within the cap now and not read yet"
        );
        assert_eq!(index.below(&root), Below::Unknown);
    }

    #[test]
    fn an_entry_made_by_the_editor_shows_before_its_watch_event() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), Caps::VAULT);
        index.merge(at(&root, ""), listing(&[]), 1);
        index.insert_entry(&root, "new", true);
        assert!(index.has_entry(&root, "new"));
        assert_eq!(index.below(&root.join("new")), Below::Empty);
        assert_eq!(index.below(&root), Below::Empty);
        index.insert_entry(&root.join("new"), "n.md", false);
        assert_eq!(index.below(&root), Below::Notes);
        index.relocate(&root.join("new"), &root.join("renamed"), true);
        assert!(!index.has_entry(&root, "new"));
        assert!(index.has_entry(&root, "renamed"));
        assert!(index.has_entry(&root.join("renamed"), "n.md"));
        assert_eq!(index.below(&root), Below::Notes);
    }
}
