//! The file-tree sidebar's model: a directory rooted at some folder plus the
//! set of expanded sub-directories, flattened on demand into the visible rows
//! the pane renders and hit-tests. Directories are read lazily (only expanded
//! ones are walked) and each level is sorted directories-first, then
//! case-insensitively by name. Only Markdown files are listed, shown without
//! their .md suffix; hidden entries (dotfiles and dot-folders like .git) are skipped.
//! A folder holding no note anywhere beneath it can be hidden too, the sidebar
//! footer's toggle. Pure filesystem + data; the pane owns the pixels.
//!
//! The tree's context menu makes notes and folders and renames them; EntryEdit is
//! that change, checked and carried out once a name is typed for it. A new entry is
//! named in a pending row, the first child of the folder it goes in, before it
//! exists on disk.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::platform::ffi;

/// How deep [`has_notes`] descends looking for a note. A vault nests a handful of
/// levels; this only bounds the stack on a pathological tree.
const MAX_SCAN_DEPTH: usize = 32;

/// The longest name a Linux filesystem takes for one entry, in bytes.
const MAX_NAME_BYTES: usize = 255;

/// One visible row in the flattened tree: enough to draw it (name, indent,
/// folder-vs-file, open-vs-closed) and to act on a click (its path).
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub path: PathBuf,
    pub name: String,
    pub depth: usize,
    pub is_dir: bool,
    pub expanded: bool,
    /// The row a new entry is named in. It has no name yet, and its path is the
    /// folder the entry goes in.
    pub pending: bool,
}

/// A new note or folder waiting on its name: the folder it goes in, and which of
/// the two it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pending {
    pub dir: PathBuf,
    pub is_dir: bool,
}

/// A directory tree rooted at `root`, remembering which folders are open. The
/// flattened `rows` are rebuilt whenever the expansion set or the folder filter
/// changes; the pane reads them each frame.
pub struct Tree {
    root: PathBuf,
    expanded: BTreeSet<PathBuf>,
    show_empty_dirs: bool,
    /// Folders made through the tree since it was rooted or filtered, listed even
    /// while the filter hides empty folders, so a new folder has a row to put a
    /// note in.
    made: BTreeSet<PathBuf>,
    pending: Option<Pending>,
    rows: Vec<Row>,
}

/// What a walk of the tree keeps in hand at every level: which folders are open,
/// and whether a folder with no note beneath it is listed at all.
struct View<'a> {
    expanded: &'a BTreeSet<PathBuf>,
    show_empty_dirs: bool,
    made: &'a BTreeSet<PathBuf>,
    pending: Option<&'a Pending>,
}

impl Tree {
    /// Build a tree at `root` with `expanded` folders already open and the folder
    /// filter in `show_empty_dirs` (both as restored from the session). Reads the
    /// visible folders immediately.
    pub fn new(root: PathBuf, expanded: BTreeSet<PathBuf>, show_empty_dirs: bool) -> Self {
        let mut tree = Self {
            root,
            expanded,
            show_empty_dirs,
            made: BTreeSet::new(),
            pending: None,
            rows: Vec::new(),
        };
        tree.rebuild();
        tree
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The row showing `path`, if it is currently visible. Lets a caller hold on to
    /// a row across a rebuild that shifts the indices under it.
    pub fn index_of(&self, path: &Path) -> Option<usize> {
        self.rows.iter().position(|r| !r.pending && r.path == path)
    }

    /// The pending row, while a new entry is being named.
    pub fn pending_index(&self) -> Option<usize> {
        self.rows.iter().position(|r| r.pending)
    }

    /// Show (or with None, take away) the pending row a new entry is named in,
    /// opening every folder down to the one it goes in.
    pub fn set_pending(&mut self, pending: Option<Pending>) {
        if let Some(p) = &pending {
            self.open_down_to(&p.dir);
        }
        self.pending = pending;
        self.rebuild();
    }

    /// The open folders, for persisting to the session file.
    pub fn expanded_dirs(&self) -> Vec<PathBuf> {
        self.expanded.iter().cloned().collect()
    }

    /// Whether folders with no note beneath them are listed.
    pub fn show_empty_dirs(&self) -> bool {
        self.show_empty_dirs
    }

    /// List (or hide) the folders that hold no note, and re-flatten. A folder made
    /// through the tree is held to the filter again from here on.
    pub fn set_show_empty_dirs(&mut self, show: bool) {
        if self.show_empty_dirs != show {
            self.show_empty_dirs = show;
            self.made.clear();
            self.rebuild();
        }
    }

    /// Toggle a folder open/closed and re-flatten. A no-op on files.
    pub fn toggle(&mut self, path: &Path) {
        if !self.expanded.remove(path) {
            self.expanded.insert(path.to_path_buf());
        }
        self.rebuild();
    }

    /// Give path a row: open every folder from the root down to the one holding it,
    /// then re-read. With made set, path is a folder just made, which the filter
    /// lists while it is still empty.
    pub fn reveal(&mut self, path: &Path, made: bool) {
        if let Some(parent) = path.parent() {
            self.open_down_to(parent);
        }
        if made {
            self.made.insert(path.to_path_buf());
        }
        self.rebuild();
    }

    /// Open every folder from the root down to dir, dir included. A dir outside
    /// the root opens nothing.
    fn open_down_to(&mut self, dir: &Path) {
        let Ok(rel) = dir.strip_prefix(&self.root) else {
            return;
        };
        let mut open = self.root.clone();
        for part in rel.components() {
            open.push(part);
            self.expanded.insert(open.clone());
        }
    }

    /// Follow a rename on disk: a renamed open folder stays open, and so do the open
    /// folders inside it. Then re-read.
    pub fn renamed(&mut self, from: &Path, to: &Path) {
        self.follow(from, to);
        self.rebuild();
    }

    /// Carry what the tree remembers by path across a rename on disk (the open
    /// folders, the folders made through it, the folder a new entry is being named
    /// in) without re-reading, so a batch of renames re-reads once.
    pub fn follow(&mut self, from: &Path, to: &Path) {
        for set in [&mut self.expanded, &mut self.made] {
            if set.iter().any(|p| p.starts_with(from)) {
                *set = std::mem::take(set)
                    .into_iter()
                    .map(|p| renamed_path(&p, from, to).unwrap_or(p))
                    .collect();
            }
        }
        if let Some(p) = &mut self.pending
            && let Some(dir) = renamed_path(&p.dir, from, to)
        {
            p.dir = dir;
        }
    }

    /// Re-read the open folders from disk and re-flatten, picking up entries that
    /// appeared or vanished since the last build. Returns whether the rows changed.
    pub fn rebuild(&mut self) -> bool {
        let view = View {
            expanded: &self.expanded,
            show_empty_dirs: self.show_empty_dirs,
            made: &self.made,
            pending: self.pending.as_ref(),
        };
        let mut rows = Vec::new();
        // The root itself is not a row (it is the pane); its children are depth 0.
        walk(&self.root, 0, &view, &mut rows);
        let changed = rows != self.rows;
        self.rows = rows;
        changed
    }
}

fn walk(dir: &Path, depth: usize, view: &View, out: &mut Vec<Row>) {
    if let Some(p) = view.pending.filter(|p| p.dir == dir) {
        out.push(Row {
            path: p.dir.clone(),
            name: String::new(),
            depth,
            is_dir: p.is_dir,
            expanded: false,
            pending: true,
        });
    }
    for (path, name, is_dir) in read_dir_sorted(dir) {
        // A folder with no note beneath it is dropped whole when the filter is on,
        // children and all, so its subtree cannot come back through an open folder.
        if is_dir && !view.show_empty_dirs && !view.made.contains(&path) && !has_notes(&path, 0) {
            continue;
        }
        let is_expanded = is_dir && view.expanded.contains(&path);
        out.push(Row {
            path: path.clone(),
            name,
            depth,
            is_dir,
            expanded: is_expanded,
            pending: false,
        });
        if is_expanded {
            walk(&path, depth + 1, view, out);
        }
    }
}

/// Whether `dir` holds a note anywhere beneath it, so the tree lists it under the
/// folder filter. A folder whose own notes sit in a sub-folder still counts, so the
/// filter never hides the path to a note; the scan stops at the first one found.
/// Hidden entries are skipped, as they are in the tree itself.
#[expect(clippy::disallowed_methods, reason = "the tree reads the vault index")]
fn has_notes(dir: &Path, depth: usize) -> bool {
    if depth >= MAX_SCAN_DEPTH {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let raw = entry.file_name();
        if raw.to_str().is_none_or(is_hidden) {
            continue;
        }
        let path = entry.path();
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            if has_notes(&path, depth + 1) {
                return true;
            }
        } else if is_markdown(&path) {
            return true;
        }
    }
    false
}

/// Read one directory into `(path, name, is_dir)`, folders first, then
/// case-insensitively by name. Only folders and Markdown files are kept; a file's
/// name drops the .md suffix, while its path keeps it. Hidden entries are skipped.
/// An unreadable directory (permissions, a race) yields nothing rather than
/// failing, so one bad folder cannot blank the tree.
#[expect(clippy::disallowed_methods, reason = "the tree reads the vault index")]
fn read_dir_sorted(dir: &Path) -> Vec<(PathBuf, String, bool)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items: Vec<(PathBuf, String, bool)> = entries
        .flatten()
        .filter_map(|e| {
            let raw = e.file_name();
            let raw = raw.to_str()?;
            if is_hidden(raw) {
                return None;
            }
            let path = e.path();
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                Some((path, raw.to_string(), true))
            } else if is_markdown(&path) {
                let name = path.file_stem().and_then(|s| s.to_str())?.to_string();
                Some((path, name, false))
            } else {
                None
            }
        })
        .collect();
    // Directories (is_dir = true) sort ahead of files, then by lowercased name.
    items.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase()))
    });
    items
}

/// Whether the tree lists this file: a Markdown document, matched on the .md
/// extension case-insensitively.
pub(crate) fn is_markdown(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
}

/// A dotfile or dot-directory (.git, .trash): never listed by the tree,
/// and never walked by a vault search either, so the two agree on what a vault holds.
pub(crate) fn is_hidden(name: &str) -> bool {
    name.starts_with('.')
}

/// Where path is once from is renamed to to: the new name itself, the same place
/// under it for a path inside a renamed folder, or None when the rename does not
/// move it. Paths compare by whole components, so renaming notes leaves notes2
/// where it is.
pub fn renamed_path(path: &Path, from: &Path, to: &Path) -> Option<PathBuf> {
    let rest = path.strip_prefix(from).ok()?;
    Some(if rest.as_os_str().is_empty() {
        to.to_path_buf()
    } else {
        to.join(rest)
    })
}

/// A change to the vault's notes and folders that waits on a name: the tree's
/// context menu starts it, and the name typed into the tree row finishes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryEdit {
    /// Make an empty note in folder dir.
    NewNote { dir: PathBuf },
    /// Make a folder in folder dir.
    NewFolder { dir: PathBuf },
    /// Rename the note or folder at path, keeping it in its folder.
    Rename { path: PathBuf, is_dir: bool },
}

impl EntryEdit {
    /// The pending row a new entry is named in, or None for a rename, which is
    /// named in its own row.
    pub fn pending(&self) -> Option<Pending> {
        match self {
            EntryEdit::NewNote { dir } => Some(Pending {
                dir: dir.clone(),
                is_dir: false,
            }),
            EntryEdit::NewFolder { dir } => Some(Pending {
                dir: dir.clone(),
                is_dir: true,
            }),
            EntryEdit::Rename { .. } => None,
        }
    }

    /// Follow a rename on disk, so the edit still names the folder it makes an
    /// entry in, or the entry it renames.
    pub fn follow(&mut self, from: &Path, to: &Path) {
        let (EntryEdit::NewNote { dir: path }
        | EntryEdit::NewFolder { dir: path }
        | EntryEdit::Rename { path, .. }) = self;
        if let Some(moved) = renamed_path(path, from, to) {
            *path = moved;
        }
    }

    /// The name the field opens with: a renamed entry's name as the tree shows it,
    /// and nothing for a new one.
    pub fn current_name(&self) -> Option<&str> {
        let EntryEdit::Rename { path, is_dir } = self else {
            return None;
        };
        let name = if *is_dir {
            path.file_name()
        } else {
            path.file_stem()
        };
        name.and_then(|n| n.to_str())
    }

    /// Carry the change out under name, returning the path it made or renamed to.
    /// Nothing on disk is replaced: a name already taken is EntryError::Exists. A
    /// note's name gets the .md suffix (a typed one is not doubled), and a renamed
    /// note keeps the suffix it had. A rename to the name it already has changes
    /// nothing, checked before the name is trimmed, so an entry whose name the
    /// checks would tidy is left alone when its name comes back untouched.
    #[expect(clippy::disallowed_methods, reason = "moves to the file lane")]
    pub fn apply(&self, name: &str) -> Result<PathBuf, EntryError> {
        match self {
            EntryEdit::NewNote { dir } => {
                let path = dir.join(format!("{}.md", note_name(name)?));
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                Ok(path)
            }
            EntryEdit::NewFolder { dir } => {
                let path = dir.join(checked_name(name, MAX_NAME_BYTES)?);
                std::fs::create_dir(&path)?;
                Ok(path)
            }
            EntryEdit::Rename { path, .. } if self.current_name() == Some(name) => Ok(path.clone()),
            EntryEdit::Rename { path, is_dir } => {
                let to = if *is_dir {
                    path.with_file_name(checked_name(name, MAX_NAME_BYTES)?)
                } else {
                    let mut file = OsString::from(note_name(name)?);
                    file.push(".");
                    file.push(path.extension().unwrap_or("md".as_ref()));
                    path.with_file_name(file)
                };
                if to != *path {
                    ffi::rename_no_replace(path, &to)?;
                }
                Ok(to)
            }
        }
    }
}

/// The folder an entry dragged from from lands in when dropped on row: inside a
/// folder row, beside a note row, and at the vault's top level, root, below the
/// rows. None when the drop would leave it where it is, or put a folder inside
/// itself.
pub fn drop_dir(from: &Path, row: Option<&Row>, root: &Path) -> Option<PathBuf> {
    let dir = match row {
        Some(row) if row.is_dir => row.path.as_path(),
        Some(row) => row.path.parent()?,
        None => root,
    };
    if Some(dir) == from.parent() || dir.starts_with(from) {
        return None;
    }
    Some(dir.to_path_buf())
}

/// Move the entry at from into folder dir under the same name, returning where it
/// went. Nothing there is replaced: a name already taken is EntryError::Exists.
#[expect(clippy::disallowed_methods, reason = "moves to the file lane")]
pub fn move_entry(from: &Path, dir: &Path) -> Result<PathBuf, EntryError> {
    let name = from.file_name().ok_or(EntryError::Empty)?;
    let to = dir.join(name);
    ffi::rename_no_replace(from, &to)?;
    Ok(to)
}

/// The reason the entry at path cannot be renamed or moved, when one of vaults is
/// rooted at it or inside it. A vault is known by its path, so a rename or a move
/// would leave that path pointing at nothing.
pub fn pinned<'a>(path: &Path, vaults: impl IntoIterator<Item = &'a Path>) -> Option<EntryError> {
    let mut holds = false;
    for vault in vaults {
        if vault == path {
            return Some(EntryError::Vault);
        }
        holds |= vault.starts_with(path);
    }
    holds.then_some(EntryError::HoldsVault)
}

/// Why an entry was not made, renamed or moved. It reads as a short note under the
/// entry's row.
#[derive(Debug)]
pub enum EntryError {
    Empty,
    /// A dot-name, which the tree never lists.
    Hidden,
    /// A slash, which would reach into another folder.
    Slash,
    Control,
    /// More bytes than a filesystem takes for one entry's name.
    TooLong,
    Exists,
    /// The entry is a vault's root folder.
    Vault,
    /// A vault's root folder is somewhere inside the entry.
    HoldsVault,
    Io(std::io::Error),
}

impl fmt::Display for EntryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EntryError::Empty => f.write_str("Type a name"),
            EntryError::Hidden => f.write_str("Can't start with a dot"),
            EntryError::Slash => f.write_str("Can't contain /"),
            EntryError::Control => f.write_str("Can't contain control characters"),
            EntryError::TooLong => f.write_str("Too long"),
            EntryError::Exists => f.write_str("Already exists"),
            EntryError::Vault => f.write_str("Is a vault"),
            EntryError::HoldsVault => f.write_str("Holds a vault"),
            EntryError::Io(e) => write!(f, "{}", e.kind()),
        }
    }
}

impl From<std::io::Error> for EntryError {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            EntryError::Exists
        } else {
            EntryError::Io(e)
        }
    }
}

/// The name trimmed and checked as one entry's name: not empty, not a dot-name the
/// tree would hide (which covers . and ..), no slash, no control character, and at
/// most room bytes.
fn checked_name(name: &str, room: usize) -> Result<&str, EntryError> {
    let name = name.trim();
    if name.is_empty() {
        Err(EntryError::Empty)
    } else if is_hidden(name) {
        Err(EntryError::Hidden)
    } else if name.contains('/') {
        Err(EntryError::Slash)
    } else if name.chars().any(char::is_control) {
        Err(EntryError::Control)
    } else if name.len() > room {
        Err(EntryError::TooLong)
    } else {
        Ok(name)
    }
}

/// A note's name without the suffix its file gets, checked: a typed .md, in any
/// case, is the suffix and not part of the name. The suffix takes three bytes of
/// the room the file's name has.
fn note_name(name: &str) -> Result<&str, EntryError> {
    let name = name.trim();
    let stem = name
        .len()
        .checked_sub(3)
        .and_then(|at| Some((at, name.get(at..)?)))
        .filter(|(_, ext)| ext.eq_ignore_ascii_case(".md"))
        .map_or(name, |(at, _)| &name[..at]);
    checked_name(stem, MAX_NAME_BYTES - ".md".len())
}

#[cfg(test)]
mod tests {
    use crate::tree::*;

    /// A throwaway directory tree under the temp dir, removed on drop.
    struct Fixture(PathBuf);

    impl Fixture {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("bnknotes_tree_{}_{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("zeta")).expect("mkdir zeta");
            std::fs::create_dir_all(dir.join("alpha/nested")).expect("mkdir alpha/nested");
            std::fs::create_dir_all(dir.join(".git")).expect("mkdir .git");
            std::fs::write(dir.join("readme.md"), b"r").expect("write readme");
            std::fs::write(dir.join("notes.txt"), b"n").expect("write notes");
            std::fs::write(dir.join(".secret.md"), b"s").expect("write secret");
            std::fs::write(dir.join("alpha/a.md"), b"a").expect("write a");
            std::fs::write(dir.join("alpha/nested/deep.md"), b"d").expect("write deep");
            Self(dir)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The tree as the app first shows it: every folder listed, none expanded.
    fn tree_at(root: &Path) -> Tree {
        Tree::new(root.to_path_buf(), BTreeSet::new(), true)
    }

    /// The names of the visible rows, in order.
    fn names(tree: &Tree) -> Vec<&str> {
        tree.rows().iter().map(|r| r.name.as_str()).collect()
    }

    #[test]
    fn lists_folders_before_files_each_sorted() {
        let fx = Fixture::new("sort");
        let tree = tree_at(&fx.0);
        // Folders (alpha, zeta) before the file (readme, .md dropped); collapsed,
        // so no children. The non-Markdown and hidden entries are absent.
        assert_eq!(names(&tree), ["alpha", "zeta", "readme"]);
    }

    #[test]
    fn hides_non_markdown_and_dotfiles() {
        let fx = Fixture::new("filter");
        // A Markdown file's row keeps the full path but shows without the suffix.
        std::fs::write(fx.0.join("Loud.MD"), b"u").expect("write Loud");
        let tree = tree_at(&fx.0);
        let rows: Vec<(&str, &std::path::Path)> = tree
            .rows()
            .iter()
            .map(|r| (r.name.as_str(), r.path.as_path()))
            .collect();
        // notes.txt, .secret.md, and .git are all gone; Loud.MD matches case-insensitively.
        assert_eq!(
            rows,
            [
                ("alpha", fx.0.join("alpha").as_path()),
                ("zeta", fx.0.join("zeta").as_path()),
                ("Loud", fx.0.join("Loud.MD").as_path()),
                ("readme", fx.0.join("readme.md").as_path()),
            ]
        );
    }

    #[test]
    fn expanding_a_folder_reveals_its_children_indented() {
        let fx = Fixture::new("expand");
        let mut tree = tree_at(&fx.0);
        tree.toggle(&fx.0.join("alpha"));
        let rows: Vec<(&str, usize, bool)> = tree
            .rows()
            .iter()
            .map(|r| (r.name.as_str(), r.depth, r.expanded))
            .collect();
        assert_eq!(
            rows,
            [
                ("alpha", 0, true),
                ("nested", 1, false),
                ("a", 1, false),
                ("zeta", 0, false),
                ("readme", 0, false),
            ]
        );
    }

    #[test]
    fn toggle_collapses_and_persists_the_expanded_set() {
        let fx = Fixture::new("toggle");
        let alpha = fx.0.join("alpha");
        let mut tree = tree_at(&fx.0);
        tree.toggle(&alpha);
        assert_eq!(tree.expanded_dirs(), vec![alpha.clone()]);
        tree.toggle(&alpha);
        assert!(tree.expanded_dirs().is_empty());
        assert_eq!(tree.rows().iter().filter(|r| r.depth > 0).count(), 0);
    }

    #[test]
    fn nested_expansion_restored_from_the_session() {
        let fx = Fixture::new("restore");
        let expanded: BTreeSet<PathBuf> = [fx.0.join("alpha"), fx.0.join("alpha/nested")]
            .into_iter()
            .collect();
        let tree = Tree::new(fx.0.clone(), expanded, true);
        let deep = tree.rows().iter().any(|r| r.name == "deep" && r.depth == 2);
        assert!(
            deep,
            "restored expansion should reveal the deeply nested file"
        );
    }

    #[test]
    fn index_of_locates_a_visible_row() {
        let fx = Fixture::new("index");
        let tree = tree_at(&fx.0);
        assert_eq!(tree.index_of(&fx.0.join("readme.md")), Some(2));
        // A file inside a collapsed folder has no row.
        assert_eq!(tree.index_of(&fx.0.join("alpha/a.md")), None);
    }

    #[test]
    fn the_filter_hides_a_folder_with_no_notes() {
        let fx = Fixture::new("empty");
        // zeta holds nothing; a folder of non-notes is just as empty to the tree.
        std::fs::create_dir_all(fx.0.join("assets")).expect("mkdir assets");
        std::fs::write(fx.0.join("assets/pic.png"), b"p").expect("write pic");
        let tree = Tree::new(fx.0.clone(), BTreeSet::new(), false);
        assert_eq!(names(&tree), ["alpha", "readme"]);
    }

    #[test]
    fn the_filter_keeps_a_folder_whose_notes_are_nested() {
        let fx = Fixture::new("nested");
        // outer holds no note itself, only a folder that (deeply) does; hiding it
        // would hide the path to that note.
        std::fs::create_dir_all(fx.0.join("outer/inner")).expect("mkdir outer/inner");
        std::fs::write(fx.0.join("outer/inner/note.md"), b"n").expect("write note");
        let expanded: BTreeSet<PathBuf> = [fx.0.join("outer")].into_iter().collect();
        let tree = Tree::new(fx.0.clone(), expanded, false);
        assert_eq!(names(&tree), ["alpha", "outer", "inner", "readme"]);
    }

    #[test]
    fn the_filter_hides_an_empty_folder_nested_in_a_kept_one() {
        let fx = Fixture::new("deep_empty");
        // alpha stays (it has notes), but the drafts folder inside it has none.
        std::fs::create_dir_all(fx.0.join("alpha/drafts")).expect("mkdir drafts");
        let expanded: BTreeSet<PathBuf> = [fx.0.join("alpha")].into_iter().collect();
        let tree = Tree::new(fx.0.clone(), expanded, false);
        assert_eq!(names(&tree), ["alpha", "nested", "a", "readme"]);
    }

    #[test]
    fn toggling_the_filter_relists_the_empty_folders() {
        let fx = Fixture::new("relist");
        let mut tree = tree_at(&fx.0);
        assert!(tree.show_empty_dirs());
        tree.set_show_empty_dirs(false);
        assert!(!tree.show_empty_dirs());
        assert_eq!(names(&tree), ["alpha", "readme"]);
        tree.set_show_empty_dirs(true);
        assert_eq!(names(&tree), ["alpha", "zeta", "readme"]);
    }

    #[test]
    fn a_hidden_note_does_not_keep_its_folder() {
        let fx = Fixture::new("hidden_note");
        // The tree never lists a dotfile, so a folder holding only one is empty as
        // far as the filter is concerned, as is one holding only a dot-directory.
        std::fs::create_dir_all(fx.0.join("stash/.trash")).expect("mkdir stash/.trash");
        std::fs::write(fx.0.join("stash/.draft.md"), b"d").expect("write draft");
        std::fs::write(fx.0.join("stash/.trash/gone.md"), b"g").expect("write gone");
        let tree = Tree::new(fx.0.clone(), BTreeSet::new(), false);
        assert_eq!(names(&tree), ["alpha", "readme"]);
    }

    /// The names in dir, sorted, hidden ones included: what is really on disk.
    fn on_disk(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("read the fixture")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_new_note_is_made_empty_with_the_md_suffix() {
        let fx = Fixture::new("new_note");
        let new = EntryEdit::NewNote { dir: fx.0.clone() };
        let path = new.apply("Ideas").expect("make Ideas");
        assert_eq!(path, fx.0.join("Ideas.md"));
        assert_eq!(std::fs::read(&path).expect("read Ideas"), b"");
        // A typed suffix, in any case, is not doubled; spaces around the name go.
        assert_eq!(
            new.apply("Plan.MD").expect("make Plan"),
            fx.0.join("Plan.md")
        );
        assert_eq!(
            new.apply("  Spaced  ").expect("make Spaced"),
            fx.0.join("Spaced.md")
        );
    }

    #[test]
    fn a_new_note_never_replaces_one_already_there() {
        let fx = Fixture::new("new_note_taken");
        let err = EntryEdit::NewNote { dir: fx.0.clone() }.apply("readme");
        assert!(matches!(err, Err(EntryError::Exists)));
        assert_eq!(
            std::fs::read(fx.0.join("readme.md")).expect("read readme"),
            b"r"
        );
    }

    #[test]
    fn a_new_folder_is_made_and_never_replaces_one() {
        let fx = Fixture::new("new_folder");
        let new = EntryEdit::NewFolder {
            dir: fx.0.join("alpha"),
        };
        let path = new.apply("drafts").expect("make drafts");
        assert!(path.is_dir());
        assert_eq!(path, fx.0.join("alpha/drafts"));
        assert!(matches!(new.apply("nested"), Err(EntryError::Exists)));
        assert!(fx.0.join("alpha/nested/deep.md").exists());
    }

    #[test]
    fn a_name_the_tree_could_not_list_is_refused_and_nothing_is_made() {
        let fx = Fixture::new("bad_names");
        let before = on_disk(&fx.0);
        let edits = [
            EntryEdit::NewNote { dir: fx.0.clone() },
            EntryEdit::NewFolder { dir: fx.0.clone() },
        ];
        for edit in &edits {
            assert!(matches!(edit.apply(""), Err(EntryError::Empty)));
            assert!(matches!(edit.apply("   "), Err(EntryError::Empty)));
            assert!(matches!(edit.apply(".hidden"), Err(EntryError::Hidden)));
            assert!(matches!(edit.apply(".."), Err(EntryError::Hidden)));
            assert!(matches!(edit.apply("a/b"), Err(EntryError::Slash)));
            assert!(matches!(edit.apply("a\tb"), Err(EntryError::Control)));
        }
        // A note named only by its suffix has no name at all.
        assert!(matches!(edits[0].apply(".md"), Err(EntryError::Empty)));
        assert_eq!(on_disk(&fx.0), before);
    }

    #[test]
    fn a_name_past_the_filesystem_limit_is_refused_and_nothing_is_made() {
        let fx = Fixture::new("long_names");
        let note = EntryEdit::NewNote { dir: fx.0.clone() };
        let folder = EntryEdit::NewFolder { dir: fx.0.clone() };
        // A note's file carries the suffix, so its name has three bytes less room,
        // and a typed suffix is counted once.
        let fits = "n".repeat(MAX_NAME_BYTES - 3);
        let made = note.apply(&fits).expect("make the longest note");
        assert_eq!(made, fx.0.join(format!("{fits}.md")));
        // A folder's name is the whole entry.
        let wide = "f".repeat(MAX_NAME_BYTES);
        assert!(
            folder
                .apply(&wide)
                .expect("make the longest folder")
                .is_dir()
        );

        let before = on_disk(&fx.0);
        let rename = EntryEdit::Rename {
            path: fx.0.join("readme.md"),
            is_dir: false,
        };
        for refused in [
            note.apply(&format!("{fits}x")),
            note.apply(&format!("{fits}x.md")),
            folder.apply(&format!("{wide}x")),
            rename.apply(&format!("{fits}x")),
        ] {
            assert!(matches!(refused, Err(EntryError::TooLong)), "{refused:?}");
        }
        assert_eq!(on_disk(&fx.0), before);
    }

    #[test]
    fn a_renamed_note_keeps_the_suffix_it_had() {
        let fx = Fixture::new("rename_note");
        std::fs::write(fx.0.join("Loud.MD"), b"u").expect("write Loud");
        let loud = EntryEdit::Rename {
            path: fx.0.join("Loud.MD"),
            is_dir: false,
        };
        assert_eq!(loud.current_name(), Some("Loud"));
        let to = loud.apply("Quiet").expect("rename Loud");
        assert_eq!(to, fx.0.join("Quiet.MD"));
        assert_eq!(std::fs::read(&to).expect("read Quiet"), b"u");
        assert!(!fx.0.join("Loud.MD").exists());
        // A typed suffix is the note's own, not part of the name.
        let readme = EntryEdit::Rename {
            path: fx.0.join("readme.md"),
            is_dir: false,
        };
        assert_eq!(
            readme.apply("intro.md").expect("rename readme"),
            fx.0.join("intro.md")
        );
    }

    #[test]
    fn renaming_onto_a_taken_name_changes_nothing() {
        let fx = Fixture::new("rename_taken");
        std::fs::write(fx.0.join("other.md"), b"o").expect("write other");
        let before = on_disk(&fx.0);
        let note = EntryEdit::Rename {
            path: fx.0.join("readme.md"),
            is_dir: false,
        };
        assert!(matches!(note.apply("other"), Err(EntryError::Exists)));
        // zeta is an empty folder, which a plain rename would quietly replace.
        let folder = EntryEdit::Rename {
            path: fx.0.join("alpha"),
            is_dir: true,
        };
        assert_eq!(folder.current_name(), Some("alpha"));
        assert!(matches!(folder.apply("zeta"), Err(EntryError::Exists)));
        assert_eq!(on_disk(&fx.0), before);
        assert_eq!(
            std::fs::read(fx.0.join("other.md")).expect("read other"),
            b"o"
        );
        assert!(fx.0.join("alpha/a.md").exists());
    }

    #[test]
    fn renaming_to_the_same_name_changes_nothing() {
        let fx = Fixture::new("rename_same");
        let path = fx.0.join("readme.md");
        let same = EntryEdit::Rename {
            path: path.clone(),
            is_dir: false,
        };
        assert_eq!(same.apply("readme").expect("rename to itself"), path);
        assert_eq!(std::fs::read(&path).expect("read readme"), b"r");
        assert_eq!(
            EntryEdit::NewNote { dir: fx.0.clone() }.current_name(),
            None
        );
    }

    #[test]
    fn an_untouched_name_leaves_an_untidy_entry_alone() {
        let fx = Fixture::new("rename_untidy");
        std::fs::write(fx.0.join("x.md.md"), b"x").expect("write x.md.md");
        std::fs::write(fx.0.join("x.md"), b"y").expect("write x.md");
        std::fs::create_dir_all(fx.0.join("drafts ")).expect("mkdir drafts");
        let before = on_disk(&fx.0);
        for (path, is_dir) in [(fx.0.join("x.md.md"), false), (fx.0.join("drafts "), true)] {
            let edit = EntryEdit::Rename {
                path: path.clone(),
                is_dir,
            };
            let name = edit.current_name().expect("a name").to_string();
            assert_eq!(edit.apply(&name).expect("keep the name"), path);
        }
        assert_eq!(on_disk(&fx.0), before);
    }

    #[test]
    fn reveal_opens_the_folders_down_to_a_new_entry() {
        let fx = Fixture::new("reveal");
        let mut tree = tree_at(&fx.0);
        let path = EntryEdit::NewNote {
            dir: fx.0.join("alpha/nested"),
        }
        .apply("fresh")
        .expect("make fresh");
        tree.reveal(&path, false);
        assert_eq!(
            tree.expanded_dirs(),
            vec![fx.0.join("alpha"), fx.0.join("alpha/nested")]
        );
        let row = tree.index_of(&path).map(|i| &tree.rows()[i]);
        assert_eq!(row.map(|r| (r.name.as_str(), r.depth)), Some(("fresh", 2)));
    }

    /// The row showing path, for asking where a drop on it lands.
    fn row_at<'a>(tree: &'a Tree, path: &Path) -> &'a Row {
        &tree.rows()[tree.index_of(path).expect("a listed row")]
    }

    #[test]
    fn a_drop_lands_in_a_folder_beside_a_note_or_at_the_top() {
        let fx = Fixture::new("drop_dir");
        let expanded = [fx.0.join("alpha"), fx.0.join("alpha/nested")];
        let tree = Tree::new(fx.0.clone(), expanded.into_iter().collect(), true);
        let readme = fx.0.join("readme.md");
        let (alpha, zeta) = (fx.0.join("alpha"), fx.0.join("zeta"));
        // Onto a folder: inside it. Onto a note: beside it, in its folder.
        assert_eq!(
            drop_dir(&readme, Some(row_at(&tree, &zeta)), &fx.0),
            Some(zeta.clone())
        );
        let deep = fx.0.join("alpha/nested/deep.md");
        assert_eq!(
            drop_dir(&readme, Some(row_at(&tree, &deep)), &fx.0),
            Some(alpha.join("nested"))
        );
        // Below the rows: the top level, which for a nested note is a move.
        let a = alpha.join("a.md");
        assert_eq!(drop_dir(&a, None, &fx.0), Some(fx.0.clone()));
        // Where it already is: onto its own row, a sibling, its own folder, or the
        // top level for a top-level entry.
        assert_eq!(drop_dir(&readme, Some(row_at(&tree, &readme)), &fx.0), None);
        assert_eq!(drop_dir(&a, Some(row_at(&tree, &alpha)), &fx.0), None);
        assert_eq!(drop_dir(&zeta, None, &fx.0), None);
        // A folder into itself or a folder inside it.
        assert_eq!(drop_dir(&alpha, Some(row_at(&tree, &alpha)), &fx.0), None);
        let nested = alpha.join("nested");
        assert_eq!(drop_dir(&alpha, Some(row_at(&tree, &nested)), &fx.0), None);
        assert_eq!(drop_dir(&alpha, Some(row_at(&tree, &deep)), &fx.0), None);
    }

    #[test]
    fn a_folder_drops_beside_a_folder_sharing_its_name_prefix() {
        let fx = Fixture::new("drop_prefix");
        std::fs::create_dir_all(fx.0.join("alpha2")).expect("mkdir alpha2");
        let tree = tree_at(&fx.0);
        let alpha2 = fx.0.join("alpha2");
        assert_eq!(
            drop_dir(&fx.0.join("alpha"), Some(row_at(&tree, &alpha2)), &fx.0),
            Some(alpha2),
            "alpha2 is not inside alpha"
        );
    }

    #[test]
    fn a_move_never_replaces_an_entry_of_the_same_name() {
        let fx = Fixture::new("move");
        let zeta = fx.0.join("zeta");
        let to = move_entry(&fx.0.join("readme.md"), &zeta).expect("move readme");
        assert_eq!(to, zeta.join("readme.md"));
        assert_eq!(std::fs::read(&to).expect("read moved"), b"r");
        assert!(!fx.0.join("readme.md").exists());
        // Another readme moved in after it is refused, and both stay as they were.
        std::fs::write(fx.0.join("readme.md"), b"second").expect("write second");
        assert!(matches!(
            move_entry(&fx.0.join("readme.md"), &zeta),
            Err(EntryError::Exists)
        ));
        assert_eq!(std::fs::read(&to).expect("read first"), b"r");
        assert_eq!(
            std::fs::read(fx.0.join("readme.md")).expect("read second"),
            b"second"
        );
        // A folder moves with everything in it.
        let to = move_entry(&fx.0.join("alpha"), &zeta).expect("move alpha");
        assert_eq!(
            std::fs::read(to.join("nested/deep.md")).expect("read deep"),
            b"d"
        );
    }

    #[test]
    fn a_vault_pins_its_own_folder_and_the_folders_above_it() {
        let vaults = ["/home/user/notes", "/home/user/notes/work/log"].map(Path::new);
        let pinned = |path: &str| pinned(Path::new(path), vaults);
        assert!(matches!(
            pinned("/home/user/notes/work/log"),
            Some(EntryError::Vault)
        ));
        assert!(matches!(
            pinned("/home/user/notes/work"),
            Some(EntryError::HoldsVault)
        ));
        // Free: a sibling sharing the name's prefix, a note beside the vault, a
        // folder inside the nested vault, and a folder of the vault that holds them.
        for free in [
            "/home/user/notes/work2",
            "/home/user/notes/work/log.md",
            "/home/user/notes/work/log/day",
            "/home/user/notes/journal",
        ] {
            assert!(pinned(free).is_none(), "{free}");
        }
    }

    #[test]
    fn a_pending_row_is_the_first_child_of_its_folder_which_opens() {
        let fx = Fixture::new("pending");
        let mut tree = tree_at(&fx.0);
        tree.set_pending(Some(Pending {
            dir: fx.0.join("alpha/nested"),
            is_dir: false,
        }));
        // Both folders above it open, and it sits above the note already there.
        assert_eq!(
            names(&tree),
            ["alpha", "nested", "", "deep", "a", "zeta", "readme"]
        );
        let at = tree.pending_index().expect("a pending row");
        let row = &tree.rows()[at];
        assert_eq!((at, row.depth, row.is_dir), (2, 2, false));
        // The folder it goes in is still found as itself, not as the pending row
        // that shares its path.
        assert_eq!(tree.index_of(&fx.0.join("alpha/nested")), Some(1));
        // Taken away, the row goes and the folders stay open.
        tree.set_pending(None);
        assert_eq!(tree.pending_index(), None);
        assert_eq!(
            names(&tree),
            ["alpha", "nested", "deep", "a", "zeta", "readme"]
        );
    }

    #[test]
    fn a_pending_folder_at_the_top_level_heads_the_tree() {
        let fx = Fixture::new("pending_top");
        let mut tree = tree_at(&fx.0);
        tree.set_pending(Some(Pending {
            dir: fx.0.clone(),
            is_dir: true,
        }));
        assert_eq!(tree.pending_index(), Some(0));
        let row = &tree.rows()[0];
        assert_eq!((row.depth, row.is_dir, row.expanded), (0, true, false));
        assert!(
            tree.expanded_dirs().is_empty(),
            "the root is no folder to open"
        );
    }

    #[test]
    fn a_folder_made_under_the_filter_stays_listed_until_the_filter_changes() {
        let fx = Fixture::new("made_filtered");
        let mut tree = Tree::new(fx.0.clone(), BTreeSet::new(), false);
        let path = EntryEdit::NewFolder { dir: fx.0.clone() }
            .apply("drafts")
            .expect("make drafts");
        tree.reveal(&path, true);
        // Empty, yet listed, so it has a row to put a note in.
        assert_eq!(names(&tree), ["alpha", "drafts", "readme"]);
        // Showing every folder and hiding them again holds it to the filter.
        tree.set_show_empty_dirs(true);
        tree.set_show_empty_dirs(false);
        assert_eq!(names(&tree), ["alpha", "readme"]);
    }

    #[test]
    fn a_renamed_open_folder_stays_open() {
        let fx = Fixture::new("rename_open");
        std::fs::create_dir_all(fx.0.join("alpha2")).expect("mkdir alpha2");
        let expanded: BTreeSet<PathBuf> = [
            fx.0.join("alpha"),
            fx.0.join("alpha/nested"),
            fx.0.join("alpha2"),
        ]
        .into_iter()
        .collect();
        let mut tree = Tree::new(fx.0.clone(), expanded, true);
        let from = fx.0.join("alpha");
        let to = EntryEdit::Rename {
            path: from.clone(),
            is_dir: true,
        }
        .apply("beta")
        .expect("rename alpha");
        tree.renamed(&from, &to);
        // alpha2 only shares a prefix, so it stays open under its own name.
        assert_eq!(
            tree.expanded_dirs(),
            vec![fx.0.join("alpha2"), to.clone(), to.join("nested")]
        );
        assert_eq!(
            names(&tree),
            ["alpha2", "beta", "nested", "deep", "a", "zeta", "readme"]
        );
    }
}
