//! The file-tree sidebar's model: the vault's index plus the set of expanded
//! folders, flattened on demand into the visible rows. EntryEdit is a change the
//! context menu makes, carried out once a name is typed for it.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::index::{Below, Index, Progress, shown};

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
    /// The row standing in for a folder the vault lane has not read yet. It has no
    /// name, and its path is that folder.
    pub loading: bool,
}

/// A new note or folder waiting on its name: the folder it goes in, and which of
/// the two it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pending {
    pub dir: PathBuf,
    pub is_dir: bool,
}

/// The vault's index and which of its folders are open. The flattened rows are
/// rebuilt whenever the index, the expansion set or the folder filter changes; the
/// pane reads them each frame.
pub struct Tree {
    index: Index,
    expanded: BTreeSet<PathBuf>,
    show_empty_dirs: bool,
    /// Folders made through the tree since it was rooted or filtered, listed even
    /// while the filter hides empty folders, so a new folder has a row to put a
    /// note in.
    made: BTreeSet<PathBuf>,
    pending: Option<Pending>,
    rows: Vec<Row>,
}

/// What a walk of the tree keeps in hand at every level: the index, which folders
/// are open, and whether a folder with no note beneath it is listed at all.
struct View<'a> {
    index: &'a Index,
    expanded: &'a BTreeSet<PathBuf>,
    show_empty_dirs: bool,
    made: &'a BTreeSet<PathBuf>,
    pending: Option<&'a Pending>,
}

impl Tree {
    /// A tree over the vault index with expanded folders open and the folder filter
    /// in show_empty_dirs (both as restored from the session).
    pub fn new(index: Index, expanded: BTreeSet<PathBuf>, show_empty_dirs: bool) -> Self {
        let mut tree = Self {
            index,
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
        self.index.root()
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// The index, for merging what the vault lane sent. The rows catch up at the
    /// next rebuild.
    pub fn index_mut(&mut self) -> &mut Index {
        &mut self.index
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The row showing `path`, if it is currently visible. Lets a caller hold on to
    /// a row across a rebuild that shifts the indices under it.
    pub fn index_of(&self, path: &Path) -> Option<usize> {
        self.rows
            .iter()
            .position(|r| !r.pending && !r.loading && r.path == path)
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

    /// Whether path is an open folder.
    pub fn is_expanded(&self, path: &Path) -> bool {
        self.expanded.contains(path)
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
    /// then re-flatten. With made set, path is a folder just made, which the filter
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
        let Ok(rel) = dir.strip_prefix(self.index.root()) else {
            return;
        };
        let mut open = self.index.root().to_path_buf();
        for part in rel.components() {
            open.push(part);
            self.expanded.insert(open.clone());
        }
    }

    /// Follow a rename made through the editor: the index lists the entry under its
    /// new name, and a renamed open folder stays open, as do the open folders inside
    /// it. Then re-flatten.
    pub fn renamed(&mut self, from: &Path, to: &Path, is_dir: bool) {
        self.index.relocate(from, to, is_dir);
        self.follow(from, to);
        self.rebuild();
    }

    /// Whether the index already lists the entry edit would make or rename to
    /// under name. The file lane's exclusive create and no-replace rename stay the
    /// authority; this refuses at once what the index already knows is taken.
    pub fn taken(&self, edit: &EntryEdit, name: &str) -> bool {
        let Ok(Some(to)) = edit.target(name) else {
            return false;
        };
        let (Some(dir), Some(name)) = (to.parent(), to.file_name().and_then(|n| n.to_str())) else {
            return false;
        };
        self.index.has_entry(dir, name)
    }

    /// Whether the index still lists what edit works on: the entry a rename
    /// renames, or the folder a new entry goes in. A row a closed folder hides is
    /// still listed.
    pub fn holds(&self, edit: &EntryEdit) -> bool {
        let path = match edit {
            EntryEdit::NewNote { dir } | EntryEdit::NewFolder { dir } => dir,
            EntryEdit::Rename { path, .. } => path,
        };
        if path == self.index.root() {
            return true;
        }
        match (path.parent(), path.file_name().and_then(|n| n.to_str())) {
            (Some(dir), Some(name)) => self.index.has_entry(dir, name),
            _ => false,
        }
    }

    /// List an entry the editor just made, before the watch reports it.
    pub fn made(&mut self, path: &Path, is_dir: bool) {
        if let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str()))
        {
            self.index.insert_entry(dir, name, is_dir);
        }
    }

    /// Carry what the tree remembers by path across a rename on disk (the open
    /// folders, the folders made through it, the folder a new entry is being named
    /// in) without re-flattening, so a batch of renames re-flattens once.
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

    /// Re-flatten the open folders from the index. Returns whether the rows changed.
    pub fn rebuild(&mut self) -> bool {
        let view = View {
            index: &self.index,
            expanded: &self.expanded,
            show_empty_dirs: self.show_empty_dirs,
            made: &self.made,
            pending: self.pending.as_ref(),
        };
        let mut rows = Vec::with_capacity(self.rows.len());
        // The root itself is not a row (it is the pane); its children are depth 0.
        walk(view.index.root(), 0, &view, &mut rows);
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
            loading: false,
        });
    }
    let Some(listing) = view.index.listing(dir) else {
        // A folder the walk has not reached yet. Once the walk has ended, one with no
        // listing is gone or past a cap, and lists nothing.
        if view.index.progress() != Progress::Walking {
            return;
        }
        out.push(Row {
            path: dir.to_path_buf(),
            name: String::new(),
            depth,
            is_dir: false,
            expanded: false,
            pending: false,
            loading: true,
        });
        return;
    };
    for (name, is_dir) in listing.iter() {
        let path = dir.join(name);
        // A folder with no note beneath it is dropped whole when the filter is on,
        // children and all, so its subtree cannot come back through an open folder.
        // One not read to its end yet is listed, since it may lead to a note.
        if is_dir
            && !view.show_empty_dirs
            && !view.made.contains(&path)
            && view.index.below(&path) == Below::Empty
        {
            continue;
        }
        let is_expanded = is_dir && view.expanded.contains(&path);
        let open = is_expanded.then(|| path.clone());
        out.push(Row {
            path,
            name: shown(name, is_dir).to_string(),
            depth,
            is_dir,
            expanded: is_expanded,
            pending: false,
            loading: false,
        });
        if let Some(open) = open {
            walk(&open, depth + 1, view, out);
        }
    }
}

/// Whether path is root or a folder or file inside it that the tree can list:
/// nothing on the way down from root is hidden.
pub(crate) fn shown_below(root: &Path, path: &Path) -> bool {
    shown_level(root, path).is_some()
}

/// How many levels below root path sits, when the tree can list it.
pub(crate) fn shown_level(root: &Path, path: &Path) -> Option<usize> {
    let mut level = 0;
    for part in path.strip_prefix(root).ok()?.components() {
        if part.as_os_str().to_str().is_none_or(is_hidden) {
            return None;
        }
        level += 1;
    }
    Some(level)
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

    /// The path the change makes or renames to under name, checked as apply checks
    /// it, or None for a rename that leaves the entry where it is. A note's name
    /// gets the .md suffix, and a renamed note keeps the suffix it had.
    pub fn target(&self, name: &str) -> Result<Option<PathBuf>, EntryError> {
        match self {
            EntryEdit::NewNote { dir } => Ok(Some(dir.join(format!("{}.md", note_name(name)?)))),
            EntryEdit::NewFolder { dir } => Ok(Some(dir.join(checked_name(name, MAX_NAME_BYTES)?))),
            EntryEdit::Rename { .. } if self.current_name() == Some(name) => Ok(None),
            EntryEdit::Rename { path, is_dir } => {
                let to = if *is_dir {
                    path.with_file_name(checked_name(name, MAX_NAME_BYTES)?)
                } else {
                    let mut file = OsString::from(note_name(name)?);
                    file.push(".");
                    file.push(path.extension().unwrap_or("md".as_ref()));
                    path.with_file_name(file)
                };
                Ok((to != *path).then_some(to))
            }
        }
    }

    /// The change to make under name, its paths worked out and checked, or None
    /// for a rename that leaves the entry where it is.
    pub fn op(&self, name: &str) -> Result<Option<EntryOp>, EntryError> {
        let Some(to) = self.target(name)? else {
            return Ok(None);
        };
        Ok(Some(match self {
            EntryEdit::NewNote { .. } => EntryOp::NewNote(to),
            EntryEdit::NewFolder { .. } => EntryOp::NewFolder(to),
            EntryEdit::Rename { path, is_dir } => EntryOp::Rename {
                from: path.clone(),
                to,
                is_dir: *is_dir,
            },
        }))
    }
}

/// A change to the vault's notes and folders with its paths worked out, as the
/// file lane carries it out. Nothing on disk is replaced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryOp {
    /// Make an empty note at the path.
    NewNote(PathBuf),
    NewFolder(PathBuf),
    /// Rename the entry at from to to, in its own folder.
    Rename {
        from: PathBuf,
        to: PathBuf,
        is_dir: bool,
    },
    /// Move the entry at from into another folder, as to.
    Move {
        from: PathBuf,
        to: PathBuf,
        is_dir: bool,
    },
}

impl EntryOp {
    /// Move the entry at from into folder dir under the same name.
    pub fn moving(from: &Path, dir: &Path, is_dir: bool) -> Result<Self, EntryError> {
        let name = from.file_name().ok_or(EntryError::Empty)?;
        Ok(EntryOp::Move {
            from: from.to_path_buf(),
            to: dir.join(name),
            is_dir,
        })
    }

    /// The entry a rename or move takes from its place, and where it goes.
    pub fn renames(&self) -> Option<(&Path, &Path)> {
        match self {
            EntryOp::Rename { from, to, .. } | EntryOp::Move { from, to, .. } => Some((from, to)),
            EntryOp::NewNote(_) | EntryOp::NewFolder(_) => None,
        }
    }
}

/// The folder an entry dragged from from lands in when dropped on row: inside a folder row, beside
/// a note row, and at the vault's top level below the rows. None when the drop would leave it where
/// it is, or put a folder inside itself.
pub fn drop_dir(from: &Path, row: Option<&Row>, root: &Path) -> Option<PathBuf> {
    let dir = match row {
        Some(row) if row.is_dir || row.loading => row.path.as_path(),
        Some(row) => row.path.parent()?,
        None => root,
    };
    if Some(dir) == from.parent() || dir.starts_with(from) {
        return None;
    }
    Some(dir.to_path_buf())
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
    use crate::platform::test_dir::TestDir;
    use crate::tree::*;

    /// Carry an edit out under a name through the file lane's own work. A rename
    /// to the name the entry has goes nowhere and names the entry.
    trait Apply {
        fn apply(&self, name: &str) -> Result<PathBuf, EntryError>;
    }

    impl Apply for EntryEdit {
        fn apply(&self, name: &str) -> Result<PathBuf, EntryError> {
            match (self.op(name)?, self) {
                (Some(op), _) => crate::lane::file::entry(&op),
                (None, EntryEdit::Rename { path, .. }) => Ok(path.clone()),
                (None, _) => Err(EntryError::Empty),
            }
        }
    }

    fn move_entry(from: &Path, dir: &Path) -> Result<PathBuf, EntryError> {
        crate::lane::file::entry(&EntryOp::moving(from, dir, from.is_dir())?)
    }

    /// A throwaway directory tree under the temp dir, removed on drop.
    struct Fixture(TestDir);

    impl Fixture {
        fn new(tag: &str) -> Self {
            let dir = TestDir::new(tag);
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

    /// The tree as the app first shows it: every folder listed, none expanded.
    fn tree_at(root: &Path) -> Tree {
        Tree::new(crate::index::read(root), BTreeSet::new(), true)
    }

    /// The names of the visible rows, in order.
    fn names(tree: &Tree) -> Vec<&str> {
        tree.rows().iter().map(|r| r.name.as_str()).collect()
    }

    #[test]
    fn a_rename_the_watch_reported_first_lists_the_entry_once() {
        let fx = Fixture::new("watch-first");
        let mut tree = tree_at(&fx.0);
        let (from, to) = (fx.0.join("alpha"), fx.0.join("omega"));
        std::fs::rename(&from, &to).expect("rename alpha");
        tree.renamed(&from, &to, true);
        let once: Vec<String> = names(&tree).into_iter().map(String::from).collect();
        // The lane's answer arrives after the watch's report and changes nothing.
        tree.renamed(&from, &to, true);
        assert_eq!(names(&tree), once);
        assert_eq!(once, ["omega", "zeta", "readme"]);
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
        let tree = Tree::new(crate::index::read(&fx.0), expanded, true);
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
        let tree = Tree::new(crate::index::read(&fx.0), BTreeSet::new(), false);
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
        let tree = Tree::new(crate::index::read(&fx.0), expanded, false);
        assert_eq!(names(&tree), ["alpha", "outer", "inner", "readme"]);
    }

    #[test]
    fn the_filter_hides_an_empty_folder_nested_in_a_kept_one() {
        let fx = Fixture::new("deep_empty");
        // alpha stays (it has notes), but the drafts folder inside it has none.
        std::fs::create_dir_all(fx.0.join("alpha/drafts")).expect("mkdir drafts");
        let expanded: BTreeSet<PathBuf> = [fx.0.join("alpha")].into_iter().collect();
        let tree = Tree::new(crate::index::read(&fx.0), expanded, false);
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
        let tree = Tree::new(crate::index::read(&fx.0), BTreeSet::new(), false);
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
        let new = EntryEdit::NewNote {
            dir: fx.0.to_path_buf(),
        };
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
        let err = EntryEdit::NewNote {
            dir: fx.0.to_path_buf(),
        }
        .apply("readme");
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
            EntryEdit::NewNote {
                dir: fx.0.to_path_buf(),
            },
            EntryEdit::NewFolder {
                dir: fx.0.to_path_buf(),
            },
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
        let note = EntryEdit::NewNote {
            dir: fx.0.to_path_buf(),
        };
        let folder = EntryEdit::NewFolder {
            dir: fx.0.to_path_buf(),
        };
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
            EntryEdit::NewNote {
                dir: fx.0.to_path_buf()
            }
            .current_name(),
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
        tree.made(&path, false);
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
        let tree = Tree::new(
            crate::index::read(&fx.0),
            expanded.into_iter().collect(),
            true,
        );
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
        assert_eq!(drop_dir(&a, None, &fx.0), Some(fx.0.to_path_buf()));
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
            dir: fx.0.to_path_buf(),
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
        let mut tree = Tree::new(crate::index::read(&fx.0), BTreeSet::new(), false);
        let path = EntryEdit::NewFolder {
            dir: fx.0.to_path_buf(),
        }
        .apply("drafts")
        .expect("make drafts");
        tree.made(&path, true);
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
        let mut tree = Tree::new(crate::index::read(&fx.0), expanded, true);
        let from = fx.0.join("alpha");
        let to = EntryEdit::Rename {
            path: from.clone(),
            is_dir: true,
        }
        .apply("beta")
        .expect("rename alpha");
        tree.renamed(&from, &to, true);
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

    #[test]
    fn a_taken_name_is_refused_from_the_index() {
        let fx = Fixture::new("taken");
        let mut tree = tree_at(&fx.0);
        // The index lists a note the disk does not hold yet, as it does for one the
        // editor has just made.
        tree.made(&fx.0.join("plan.md"), false);
        let new = EntryEdit::NewNote {
            dir: fx.0.to_path_buf(),
        };
        assert!(tree.taken(&new, "plan"));
        assert!(
            !tree.taken(&new, "Plan"),
            "a name differing in case is another file"
        );
        assert!(tree.taken(
            &EntryEdit::NewFolder {
                dir: fx.0.to_path_buf()
            },
            "alpha"
        ));
        assert!(!tree.taken(&new, "other"));
        let rename = EntryEdit::Rename {
            path: fx.0.join("readme.md"),
            is_dir: false,
        };
        assert!(tree.taken(&rename, "plan"), "a rename onto a listed note");
        assert!(!tree.taken(&rename, "readme"), "a rename to its own name");
        assert!(
            !tree.taken(&rename, "Readme"),
            "a rename that changes only case"
        );
        assert!(
            !fx.0.join("plan.md").exists(),
            "nothing asked the disk to make it"
        );
    }

    #[test]
    fn a_folder_not_read_yet_is_shown_under_the_filter() {
        let root = PathBuf::from("/home/user/notes");
        let mut index = Index::new(root.clone(), crate::index::Caps::VAULT);
        let expanded: BTreeSet<PathBuf> = [root.join("open")].into_iter().collect();
        let mut tree = Tree::new(index, expanded.clone(), false);
        let rows: Vec<(bool, &Path)> = tree
            .rows()
            .iter()
            .map(|r| (r.loading, r.path.as_path()))
            .collect();
        assert_eq!(rows, [(true, root.as_path())], "the vault is being read");

        let listing = |items: &[(&str, bool)]| {
            std::sync::Arc::new(crate::index::Listing::new(
                items.iter().map(|&(n, d)| (n.to_string(), d)).collect(),
            ))
        };
        index = Index::new(root.clone(), crate::index::Caps::VAULT);
        index.merge(
            std::sync::Arc::from(root.as_path()),
            listing(&[("empty", true), ("open", true), ("unread", true)]),
            1,
        );
        index.merge(std::sync::Arc::from(root.join("empty")), listing(&[]), 1);
        tree = Tree::new(index, expanded, false);
        let rows: Vec<(&str, bool)> = tree
            .rows()
            .iter()
            .map(|r| (r.name.as_str(), r.loading))
            .collect();
        assert_eq!(
            rows,
            [("open", false), ("", true), ("unread", false)],
            "folders not read yet stay listed, and an open one says it is being read"
        );
        // A drop on the row reading a folder lands in that folder.
        let reading = &tree.rows()[1];
        assert_eq!(
            drop_dir(Path::new("/home/user/notes/x.md"), Some(reading), &root),
            Some(root.join("open"))
        );
        tree.index_mut().merge(
            std::sync::Arc::from(root.join("open")),
            listing(&[("n.md", false)]),
            1,
        );
        tree.rebuild();
        assert_eq!(names(&tree), ["open", "n", "unread"]);
        // Once the walk has ended, a folder with no listing is gone or past a cap,
        // and says nothing.
        tree.index_mut().gone(&root.join("open"));
        tree.index_mut().walked(1, None);
        tree.rebuild();
        assert!(!tree.rows().iter().any(|r| r.loading));
    }
}
