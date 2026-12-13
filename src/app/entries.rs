use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::app::State;
use crate::app::clipboard::CLIPBOARD_MIMES;
use crate::keymap::KeyAction;
use crate::lane::file::FileDesk;
use crate::lane::vault::Moved;
use crate::menu::{MenuAction, MenuItem};
use crate::paint::tree_field_offset_at;
use crate::pane::{Focus, Hit, Naming, PaneGroup, TreeNotice, TreePane};
use crate::platform::geom::Rect;
use crate::tree::{self, EntryEdit, EntryError, EntryOp, Row};

/// What a right-click on a tree row offers: a new note and a new folder inside a
/// folder or beside a note, and a rename of the row. With no row (the space below
/// them) it offers the new note and folder at the vault's top level, root.
fn tree_menu(row: Option<&Row>, root: &Path) -> Vec<MenuItem> {
    let dir = match row {
        Some(row) if row.is_dir => row.path.clone(),
        Some(row) => row.path.parent().unwrap_or(root).to_path_buf(),
        None => root.to_path_buf(),
    };
    let mut items = vec![
        MenuItem {
            label: "New note".to_string(),
            action: MenuAction::EditEntry(EntryEdit::NewNote { dir: dir.clone() }),
        },
        MenuItem {
            label: "New folder".to_string(),
            action: MenuAction::EditEntry(EntryEdit::NewFolder { dir }),
        },
    ];
    if let Some(row) = row {
        items.push(MenuItem {
            label: "Rename".to_string(),
            action: MenuAction::EditEntry(EntryEdit::Rename {
                path: row.path.clone(),
                is_dir: row.is_dir,
            }),
        });
    }
    items
}

/// What taking the typed name did.
enum Commit {
    /// The name was refused, and the field stays up with the reason.
    Refused,
    /// Another tree edit is in flight, and the field stays up as it was.
    Busy,
    /// A rename to the name the entry has: the field closed, and nothing changes.
    Unchanged,
    /// The edit went to the file lane, and the field waits for its answer.
    Sent(EntryOp),
}

/// The panes whose tab strips the answer to op reshapes: a new note's tab opens
/// in pane opens_in, and the tabs on a renamed or moved note take its new name.
fn strips_reshaped(op: &EntryOp, opens_in: usize, groups: &[PaneGroup]) -> [bool; 2] {
    let mut reshaped = [false; 2];
    for (g, slot) in reshaped.iter_mut().enumerate() {
        *slot = match op {
            EntryOp::NewNote(_) => g == opens_in,
            EntryOp::NewFolder(_) => false,
            EntryOp::Rename { from, .. } | EntryOp::Move { from, .. } => {
                groups.get(g).is_some_and(|group| {
                    group
                        .docs()
                        .any(|d| d.path.as_deref().is_some_and(|p| p.starts_with(from)))
                })
            }
        };
    }
    reshaped
}

/// Whether a press off the name field that sent the edit is used up. It is decided
/// before the lane answers, from what the answer will move: the tree's rows, and
/// the tab strips it reshapes.
fn press_swallowed(aimed: &Hit, reshaped: [bool; 2]) -> bool {
    match aimed {
        Hit::Tree(_) => true,
        Hit::Tab(g, _) | Hit::TabClose(g, _) | Hit::NewTab(g) | Hit::TabStrip(g) => {
            reshaped.get(*g).copied().unwrap_or(false)
        }
        _ => false,
    }
}

/// Take the name field away with its pending row, handing back what was typed. A
/// tree edit the name went out with goes too while it has not reached the lane.
fn close_naming(tree: &mut TreePane, files: &mut FileDesk) -> Option<Naming> {
    let naming = tree.naming.take()?;
    if naming.edit.pending().is_some() {
        tree.set_pending(None);
    }
    if let Some(op) = naming.sent {
        files.cancel_entry(op);
    }
    Some(naming)
}

/// Carry the tree across moves made outside the editor, returning whether its
/// rows changed. A name field whose entry is gone takes its unsent tree edit
/// with it; one hidden by a closed folder goes and its edit goes ahead.
pub(super) fn apply_moves(tree: &mut TreePane, files: &mut FileDesk, moves: &[Moved]) -> bool {
    let sent = tree
        .naming
        .as_ref()
        .and_then(|naming| naming.sent.map(|op| (op, naming.edit.clone())));
    let changed = tree.apply(moves);
    if tree.naming.is_none()
        && let Some((op, mut edit)) = sent
    {
        for Moved { from, to } in moves {
            edit.follow(from, to);
        }
        if !tree.tree.as_ref().is_some_and(|tree| tree.holds(&edit)) {
            files.cancel_entry(op);
        }
    }
    changed
}

impl State {
    /// What a right-click in the file tree at window y py offers. A row under the
    /// pointer becomes the active one, so the tree marks what the menu acts on.
    /// With no vault open there is nowhere to make an entry, and it offers nothing.
    pub(super) fn tree_menu_items(&mut self, rect: Rect, py: f32) -> Vec<MenuItem> {
        let Some(root) = self.tree.root() else {
            return Vec::new();
        };
        let idx = self.tree_row_at(rect, py);
        let items = tree_menu(idx.and_then(|i| self.tree.rows().get(i)), root);
        if idx.is_some() {
            self.tree.selected = idx;
        }
        items
    }

    /// The reason the entry at path cannot be renamed or moved, when it is the root
    /// of a vault on the rail or holds one.
    pub(super) fn entry_pinned(&self, path: &Path) -> Option<EntryError> {
        tree::pinned(path, self.vaults.iter().map(|v| v.path.as_path()))
    }

    /// Show a note under the entry's row saying it could not be renamed or moved,
    /// and why. verb names the action: rename or move.
    pub(super) fn refuse_tree_entry(&mut self, path: &Path, verb: &str, why: &EntryError) {
        let rows = self.tree.rows();
        let name = self
            .tree
            .index_of(path)
            .and_then(|i| rows.get(i))
            .map_or("", |row| row.name.as_str());
        let text = format!("Can't {verb} {name}: {why}");
        self.tree.notice = Some(TreeNotice {
            path: path.to_path_buf(),
            text,
        });
        self.dirty = true;
    }

    /// Start typing the name edit waits on, in the tree row it names: the renamed
    /// entry's own row, or a pending row at the top of the folder a new entry goes
    /// in. The tree takes the keyboard, and the row becomes the active one. A rename
    /// of a folder that is or holds a vault is refused here, before a field opens.
    /// With no vault open there is no tree to name an entry in, and while a tree
    /// edit is in flight no other starts.
    pub(super) fn open_tree_field(&mut self, edit: EntryEdit) {
        if self.tree.tree.is_none() || self.files.entry_pending() {
            return;
        }
        if let EntryEdit::Rename { path, .. } = &edit
            && let Some(why) = self.entry_pinned(path)
        {
            self.refuse_tree_entry(path, "rename", &why);
            return;
        }
        self.close_palette();
        let return_to = self
            .tree
            .selected
            .and_then(|i| self.tree.rows().get(i))
            .map(|row| row.path.clone());
        if let Some(pending) = edit.pending() {
            self.tree.set_pending(Some(pending));
        }
        self.tree.naming = Some(Naming::new(edit, return_to));
        self.tree.selected = self.tree.naming_row();
        self.tree.hovered = None;
        self.focus = Focus::Tree;
        self.reveal_tree_selection();
        self.update_cursor_shape();
        self.dirty = true;
    }

    /// A key while a name is being typed into the tree. The field holds the
    /// keyboard: Enter takes the name, Escape drops it, the rest edit it. While the
    /// file lane has the entry it takes no edits and Escape closes it.
    pub(super) fn tree_field_key(&mut self, action: KeyAction) {
        if let Some(op) = self.tree.naming.as_ref().and_then(|naming| naming.sent) {
            if action == KeyAction::Escape {
                if self.files.cancel_entry(op) {
                    self.cancel_tree_field();
                } else if let Some(naming) = &mut self.tree.naming {
                    naming.dropped = true;
                }
            }
            return;
        }
        match action {
            KeyAction::Enter => {
                self.commit_tree_field();
                return;
            }
            KeyAction::Escape => {
                self.cancel_tree_field();
                return;
            }
            KeyAction::Copy | KeyAction::Cut => {
                let Some(naming) = &mut self.tree.naming else {
                    return;
                };
                let Some(text) = naming.field.selected_text() else {
                    return;
                };
                let bytes = text.as_bytes().to_vec();
                if action == KeyAction::Cut {
                    naming.field.backspace();
                    naming.error = None;
                    self.dirty = true;
                }
                self.set_clipboard(bytes, CLIPBOARD_MIMES.to_vec());
                return;
            }
            KeyAction::Paste | KeyAction::PastePlain => {
                let pasted = match self.clipboard_text() {
                    Ok(Some(pasted)) => pasted,
                    Ok(None) => return,
                    Err(e) => {
                        eprintln!("bnknotes: paste failed: {e}");
                        return;
                    }
                };
                if let Some(naming) = &mut self.tree.naming
                    && naming.field.insert(&pasted)
                {
                    naming.error = None;
                    self.dirty = true;
                }
                return;
            }
            _ => {}
        }
        let extend = self.xkb.shift_active();
        let Some(naming) = &mut self.tree.naming else {
            return;
        };
        let field = &mut naming.field;
        let edited = match action {
            KeyAction::Char(c) => field.insert(c.encode_utf8(&mut [0; 4])),
            KeyAction::Backspace => field.backspace(),
            KeyAction::Delete => field.delete(),
            KeyAction::DeleteWordBack => field.delete_word_back(),
            KeyAction::DeleteWordForward => field.delete_word_forward(),
            KeyAction::Left => {
                field.left(extend);
                false
            }
            KeyAction::Right => {
                field.right(extend);
                false
            }
            KeyAction::WordLeft => {
                field.word_left(extend);
                false
            }
            KeyAction::WordRight => {
                field.word_right(extend);
                false
            }
            // The field is one line, so the keys that move up and down a document go
            // to its two ends.
            KeyAction::Home | KeyAction::DocStart | KeyAction::Up | KeyAction::PageUp => {
                field.home(extend);
                false
            }
            KeyAction::End | KeyAction::DocEnd | KeyAction::Down | KeyAction::PageDown => {
                field.end(extend);
                false
            }
            KeyAction::SelectAll => {
                field.select_all();
                false
            }
            _ => return,
        };
        if edited {
            naming.error = None;
        }
        self.dirty = true;
    }

    /// A left press while a name is being typed, reporting whether the press is used
    /// up. One on the field places the caret (Shift extends the selection, a
    /// double-click takes a word, a triple the whole name) and holds for a drag.
    /// Anywhere else the name is taken first, as a press off the field means the
    /// typing is done.
    pub(super) fn tree_field_press(&mut self, px: f32, py: f32) -> bool {
        let Some(naming) = &self.tree.naming else {
            return false;
        };
        if naming.sent.is_some() {
            // The name is with the lane: the field takes no edits, a press on it
            // gives it the keyboard back for Escape, and a press off it acts on what
            // it lands on, which takes the keyboard there.
            let on = self.on_tree_field(px, py);
            if on {
                self.focus = Focus::Tree;
            }
            return on;
        }
        if !self.on_tree_field(px, py) {
            return self.press_ends_tree_field(px, py);
        }
        let Some(column) = self.columns().tree else {
            return true;
        };
        let (scale, body_size) = (self.scale(), self.body_size);
        let offset = tree_field_offset_at(&self.tree, &self.fonts, column, body_size, scale, px);
        let (count, _) = self.tree.clicks.register(px, py, Instant::now());
        let shift = self.xkb.shift_active();
        if let (Some(naming), Some(offset)) = (&mut self.tree.naming, offset) {
            match count {
                1 => naming.field.place(offset, shift),
                2 => naming.field.select_word_at(offset),
                _ => naming.field.select_all(),
            }
            naming.dragging = count == 1;
        }
        self.focus = Focus::Tree;
        self.bump_caret();
        self.dirty = true;
        true
    }

    /// Whether window point (px, py) is on the row a name is being typed into.
    pub(super) fn on_tree_field(&self, px: f32, py: f32) -> bool {
        if self.tree.naming.is_none() {
            return false;
        }
        match self.hit_test(px, py) {
            Hit::Tree(rect) => {
                let at = self.tree_row_at(rect, py);
                at.is_some() && at == self.tree.naming_row()
            }
            _ => false,
        }
    }

    /// A press off the name field takes the name as typed. Returns whether the press
    /// is used up: when the name was refused, and when what it was aimed at may move
    /// (the tree's rows, a tab strip).
    pub(super) fn press_ends_tree_field(&mut self, px: f32, py: f32) -> bool {
        let Some(naming) = &self.tree.naming else {
            return false;
        };
        if naming.sent.is_some() {
            return false;
        }
        let empty = naming.field.text().trim().is_empty();
        let aimed = self.hit_test(px, py);
        if !empty {
            match self.commit_tree_field() {
                Commit::Refused | Commit::Busy => return true,
                Commit::Sent(op) => {
                    let reshaped = strips_reshaped(&op, self.active_editor(), &self.editors);
                    return press_swallowed(&aimed, reshaped);
                }
                Commit::Unchanged => {}
            }
        } else {
            self.cancel_tree_field();
        }
        // The rows under the pointer may have moved, so what it lights is measured
        // again.
        self.update_tree_hover();
        self.update_tab_hover();
        let lands = self.hit_test(px, py);
        matches!(lands, Hit::Tree(_)) || lands != aimed
    }

    /// The pointer moved with a press on the name field held: select from where the
    /// press landed to the pointer.
    pub(super) fn drag_tree_field(&mut self, px: f32) {
        let Some(column) = self.columns().tree else {
            return;
        };
        let (scale, body_size) = (self.scale(), self.body_size);
        let offset = tree_field_offset_at(&self.tree, &self.fonts, column, body_size, scale, px);
        if let (Some(naming), Some(offset)) = (&mut self.tree.naming, offset) {
            let before = naming.field.selection();
            let caret = naming.field.caret();
            naming.field.place(offset, true);
            if naming.field.selection() != before || naming.field.caret() != caret {
                self.bump_caret();
                self.dirty = true;
            }
        }
    }

    /// Send the edit under the typed name to the file lane, where the entry is made
    /// or renamed. A name refused here, or one the index already lists, leaves the
    /// field up with the reason under it; a sent one leaves it up, waiting.
    fn commit_tree_field(&mut self) -> Commit {
        let Some(naming) = &self.tree.naming else {
            return Commit::Unchanged;
        };
        if naming.sent.is_some() {
            return Commit::Busy;
        }
        let name = naming.field.text();
        let op = if self.tree.taken(&naming.edit, name) {
            Err(EntryError::Exists)
        } else {
            naming.edit.op(name)
        };
        let op = match op {
            Ok(Some(op)) => op,
            Ok(None) => {
                if let Some(naming) = self.close_tree_field()
                    && let EntryEdit::Rename { path, .. } = &naming.edit
                {
                    self.select_tree_path(path);
                }
                self.dirty = true;
                return Commit::Unchanged;
            }
            Err(e) => {
                if let Some(naming) = &mut self.tree.naming {
                    naming.error = Some(e.to_string());
                }
                self.dirty = true;
                return Commit::Refused;
            }
        };
        let Some(sent) = self.files.start_entry(op.clone()) else {
            return Commit::Busy;
        };
        if let Some(naming) = &mut self.tree.naming {
            naming.sent = Some(sent);
            naming.dragging = false;
        }
        self.update_cursor_shape();
        self.dirty = true;
        Commit::Sent(op)
    }

    /// Send the move of the entry at from into folder dir to the file lane, dimming
    /// its row until the lane answers. A folder that is or holds a vault is refused
    /// at once.
    pub(super) fn drop_tree_entry(&mut self, from: &Path, dir: &Path) {
        if self.files.entry_pending() {
            return;
        }
        let op = self.entry_pinned(from).map_or_else(
            || EntryOp::moving(from, dir, self.tree.is_folder(from)),
            Err,
        );
        let op = match op {
            Ok(op) => op,
            Err(e) => {
                self.refuse_tree_entry(from, "move", &e);
                return;
            }
        };
        if let Some(sent) = self.files.start_entry(op) {
            self.tree.moving = Some((sent, from.to_path_buf()));
            self.dirty = true;
        }
    }

    /// The file lane answered tree edit op. The field or dimmed row that waited on
    /// it closes, a new note opens, and a new or moved entry becomes the active
    /// row. A refused name leaves the field up with the reason under it.
    pub(super) fn entry_done(&mut self, op: u32, result: Result<PathBuf, EntryError>) {
        let Some(edit) = self.files.entry_done(op, &result, &mut self.editors) else {
            return;
        };
        let named = self
            .tree
            .naming
            .as_ref()
            .is_some_and(|n| n.sent == Some(op));
        let dropped = self
            .tree
            .moving
            .as_ref()
            .is_some_and(|(sent, _)| *sent == op);
        if dropped {
            self.tree.moving = None;
        }
        let closes = match self.tree.naming.as_mut().filter(|_| named) {
            Some(naming) => naming.answered(result.as_ref().err()),
            None => false,
        };
        self.dirty = true;
        let path = match result {
            Ok(path) => path,
            Err(e) => {
                if let EntryError::Io(io) = &e {
                    eprintln!("bnknotes: cannot change the entry: {io}");
                }
                if closes {
                    self.cancel_tree_field();
                } else if named {
                    self.restore_tree_field();
                } else if dropped && let Some((from, _)) = edit.renames() {
                    self.refuse_tree_entry(from, "move", &e);
                }
                self.update_cursor_shape();
                return;
            }
        };
        if closes {
            self.close_tree_field();
        }
        // The vault may have changed since the edit went out, and then only the
        // documents follow it.
        let shown = named || dropped;
        match &edit {
            EntryOp::NewNote(_) => {
                self.tree.made(&path, false);
                if shown {
                    self.tree.reveal(&path, false);
                    self.select_tree_path(&path);
                    self.open_file(&path);
                }
            }
            EntryOp::NewFolder(_) => {
                self.tree.made(&path, true);
                if shown {
                    self.tree.reveal(&path, true);
                    self.select_tree_path(&path);
                }
                self.save_session();
            }
            EntryOp::Rename { from, is_dir, .. } | EntryOp::Move { from, is_dir, .. } => {
                self.tree.renamed(from, &path, *is_dir);
                if shown {
                    if matches!(edit, EntryOp::Move { .. }) {
                        self.tree.reveal(&path, false);
                    }
                    self.select_tree_path(&path);
                }
                self.refresh_title();
                self.save_session();
            }
        }
    }

    /// Drop the name being typed: nothing changes on disk, and the row that was
    /// active before is again.
    pub(super) fn cancel_tree_field(&mut self) {
        let Some(naming) = self.close_tree_field() else {
            return;
        };
        self.tree.selected = naming.return_to.and_then(|path| self.tree.index_of(&path));
        self.dirty = true;
    }

    /// Close the name field and take away its pending row, handing back what was
    /// typed.
    fn close_tree_field(&mut self) -> Option<Naming> {
        let naming = close_naming(&mut self.tree, &mut self.files)?;
        self.update_cursor_shape();
        Some(naming)
    }

    /// Give a refused name its field back with the keyboard: the folders closed
    /// over its row open and the row scrolls into view. With no row to show it in,
    /// the field is dropped.
    fn restore_tree_field(&mut self) {
        if self.columns().tree.is_none() || !self.tree.show_naming() {
            self.cancel_tree_field();
            return;
        }
        self.focus = Focus::Tree;
        self.reveal_tree_selection();
        self.bump_caret();
    }

    /// Make the row showing path the tree's active one and scroll it into view.
    fn select_tree_path(&mut self, path: &Path) {
        self.tree.selected = self.tree.index_of(path);
        self.tree.hovered = None;
        self.reveal_tree_selection();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use crate::app::entries::*;
    use crate::lane::file::{Answer, FileDesk, serve};
    use crate::tree::Tree;

    /// The menu's rows as label and action, for comparing whole.
    fn rows(items: Vec<MenuItem>) -> Vec<(String, MenuAction)> {
        items.into_iter().map(|i| (i.label, i.action)).collect()
    }

    fn new_items(dir: PathBuf) -> Vec<(String, MenuAction)> {
        vec![
            (
                "New note".to_string(),
                MenuAction::EditEntry(EntryEdit::NewNote { dir: dir.clone() }),
            ),
            (
                "New folder".to_string(),
                MenuAction::EditEntry(EntryEdit::NewFolder { dir }),
            ),
        ]
    }

    #[test]
    fn a_press_off_the_field_is_swallowed_by_kind_not_by_result() {
        let root = PathBuf::from("/home/user/vault");
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_or_focus(&root.join("alpha/a.md"));
        let rows = Hit::Tree(Rect {
            x: 0,
            y: 0,
            w: 200,
            h: 400,
        });
        let editor = Hit::Editor(
            1,
            Rect {
                x: 200,
                y: 0,
                w: 400,
                h: 400,
            },
        );
        // A new note: the rows, and the strip of the pane it opens in.
        let note = EntryOp::NewNote(root.join("new.md"));
        let reshaped = strips_reshaped(&note, 1, &groups);
        assert_eq!(reshaped, [false, true]);
        assert!(press_swallowed(&rows, reshaped));
        assert!(press_swallowed(&Hit::Tab(1, 0), reshaped));
        assert!(press_swallowed(&Hit::NewTab(1), reshaped));
        assert!(!press_swallowed(&Hit::Tab(0, 0), reshaped));
        assert!(!press_swallowed(&editor, reshaped));
        // A new folder: only the rows.
        let folder = EntryOp::NewFolder(root.join("new"));
        let reshaped = strips_reshaped(&folder, 1, &groups);
        assert_eq!(reshaped, [false, false]);
        assert!(press_swallowed(&rows, reshaped));
        assert!(!press_swallowed(&Hit::TabStrip(1), reshaped));
        // A renamed folder: the rows, and the strip holding a tab inside it.
        let rename = EntryOp::Rename {
            from: root.join("alpha"),
            to: root.join("omega"),
            is_dir: true,
        };
        let reshaped = strips_reshaped(&rename, 1, &groups);
        assert_eq!(reshaped, [true, false]);
        assert!(press_swallowed(&Hit::TabClose(0, 0), reshaped));
        assert!(!press_swallowed(&Hit::TabStrip(1), reshaped));
    }

    #[test]
    fn a_refusal_from_the_lane_reopens_the_field_with_its_reason() {
        let root =
            std::env::temp_dir().join(format!("bnknotes_lane_refusal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("mkdir");
        std::fs::write(root.join("a.md"), b"a").expect("write a");
        let tree = Tree::new(crate::index::read(&root), BTreeSet::new(), true);
        let edit = EntryEdit::Rename {
            path: root.join("a.md"),
            is_dir: false,
        };
        let mut naming = Naming::new(edit.clone(), None);
        naming.field.insert("b");
        assert!(!tree.taken(&edit, naming.field.text()));
        let mut desk = FileDesk::default();
        let mut sent = Vec::new();
        let op = edit
            .op(naming.field.text())
            .expect("a good name")
            .expect("a rename");
        naming.sent = desk.start_entry(op);
        desk.pump(&mut [], 0, std::time::Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        // Another program takes the name while the rename is on its way.
        std::fs::write(root.join("b.md"), b"theirs").expect("write b");
        let Some(Answer::EntryDone { op, result }) = sent.pop().map(serve) else {
            panic!("the rename's answer");
        };
        assert!(desk.entry_done(op, &result, &mut []).is_some());
        let refusal = result.as_ref().err();
        assert!(!naming.answered(refusal), "the field stays up");
        assert_eq!(naming.error.as_deref(), Some("Already exists"));
        assert_eq!(naming.sent, None, "and takes edits again");
        assert_eq!(naming.field.text(), "b");
        assert_eq!(std::fs::read(root.join("a.md")).expect("read a"), b"a");
        // Escape pressed while it waited closes it whatever the answer.
        naming.dropped = true;
        assert!(naming.answered(refusal));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A sidebar over root with alpha open, as a rename of alpha/a.md is typed.
    fn naming_pane(root: &Path) -> (TreePane, EntryEdit) {
        let expanded: BTreeSet<PathBuf> = [root.join("alpha")].into_iter().collect();
        let mut pane = TreePane {
            tree: Some(Tree::new(crate::index::read(root), expanded, true)),
            scroll_y: 0,
            content_height: 0,
            scrollbar: crate::platform::scroll::Scrollbar::hidden(),
            hovered: None,
            selected: None,
            filter_hovered: false,
            naming: None,
            clicks: crate::pane::ClickChain::new(),
            notice: None,
            moving: None,
        };
        let edit = EntryEdit::Rename {
            path: root.join("alpha/a.md"),
            is_dir: false,
        };
        pane.naming = Some(Naming::new(edit.clone(), None));
        pane.selected = pane.naming_row();
        (pane, edit)
    }

    fn naming_vault(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("bnknotes_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("alpha")).expect("mkdir alpha");
        std::fs::write(root.join("alpha/a.md"), b"a").expect("write a");
        root
    }

    #[test]
    fn a_field_that_goes_takes_its_unsent_edit_with_it() {
        let root = naming_vault("field_goes");
        let (mut pane, edit) = naming_pane(&root);
        let op = edit.op("b").expect("a good name").expect("a rename");
        let mut desk = FileDesk::default();
        let sent = desk.start_entry(op.clone());
        pane.naming.as_mut().expect("the field").sent = sent;
        // The field is closed from under the edit, which has not gone out.
        assert!(close_naming(&mut pane, &mut desk).is_some());
        assert!(!desk.entry_pending(), "the tree takes its next edit");
        let mut out = Vec::new();
        desk.pump(&mut [], 0, std::time::Instant::now(), &mut |_, request| {
            out.push(request);
            Ok(())
        });
        assert!(out.is_empty(), "and nothing is renamed");

        // The same when the entry is deleted outside the editor and its row goes.
        let (mut pane, _) = naming_pane(&root);
        pane.naming.as_mut().expect("the field").sent = desk.start_entry(op.clone());
        std::fs::remove_file(root.join("alpha/a.md")).expect("remove a");
        let alpha = root.join("alpha");
        let listing = crate::lane::vault::read_listing(&alpha, crate::index::Caps::VAULT)
            .expect("list alpha");
        let tree = pane.tree.as_mut().expect("a tree");
        tree.index_mut().merge(
            std::sync::Arc::from(alpha.as_path()),
            std::sync::Arc::new(listing),
            1,
        );
        assert!(apply_moves(&mut pane, &mut desk, &[]));
        assert!(pane.naming.is_none());
        assert!(!desk.entry_pending());

        // A press closes the folder over the row: the field goes at the next
        // change of the rows, and the name taken with Enter is still made.
        std::fs::write(root.join("alpha/a.md"), b"a").expect("write a");
        let (mut pane, _) = naming_pane(&root);
        let held = desk.start_entry(op.clone());
        pane.naming.as_mut().expect("the field").sent = held;
        pane.toggle(&root.join("alpha"));
        std::fs::write(root.join("new.md"), b"n").expect("write new");
        let listing =
            crate::lane::vault::read_listing(&root, crate::index::Caps::VAULT).expect("list root");
        let tree = pane.tree.as_mut().expect("a tree");
        tree.index_mut().merge(
            std::sync::Arc::from(root.as_path()),
            std::sync::Arc::new(listing),
            1,
        );
        assert!(apply_moves(&mut pane, &mut desk, &[]));
        assert!(pane.naming.is_none());
        assert!(desk.entry_pending(), "the rename still goes out");
        assert!(desk.cancel_entry(held.expect("started")));

        // An edit the lane already has is ended by its answer.
        std::fs::write(root.join("alpha/a.md"), b"a").expect("write a");
        let (mut pane, _) = naming_pane(&root);
        pane.naming.as_mut().expect("the field").sent = desk.start_entry(op);
        desk.pump(&mut [], 0, std::time::Instant::now(), &mut |_, request| {
            out.push(request);
            Ok(())
        });
        assert!(close_naming(&mut pane, &mut desk).is_some());
        assert!(desk.entry_pending());
        let Some(Answer::EntryDone { op, result }) = out.pop().map(serve) else {
            panic!("the rename's answer");
        };
        assert!(desk.entry_done(op, &result, &mut []).is_some());
        assert!(!desk.entry_pending());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_refused_name_is_shown_again_under_a_folder_closed_over_it() {
        let root = naming_vault("field_shown");
        let (mut pane, _) = naming_pane(&root);
        // A press closes the folder while the name is with the lane.
        pane.toggle(&root.join("alpha"));
        assert_eq!(pane.naming_row(), None);
        assert!(pane.show_naming());
        assert_eq!(pane.naming_row(), Some(1));
        assert_eq!(pane.selected, Some(1));

        // The pending row of a new note comes back the same way.
        let edit = EntryEdit::NewNote {
            dir: root.join("alpha"),
        };
        pane.set_pending(edit.pending());
        pane.naming = Some(Naming::new(edit, None));
        pane.toggle(&root.join("alpha"));
        assert_eq!(pane.naming_row(), None);
        assert!(pane.show_naming());
        assert_eq!(pane.naming_row(), Some(1));
        assert!(pane.rows()[1].pending);

        // An entry that is gone has no row to show the field in.
        let edit = EntryEdit::Rename {
            path: root.join("alpha/gone.md"),
            is_dir: false,
        };
        pane.set_pending(None);
        pane.naming = Some(Naming::new(edit, None));
        assert!(!pane.show_naming());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_tree_menu_makes_entries_where_the_click_landed() {
        let root = std::env::temp_dir().join(format!("bnknotes_tree_menu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("alpha")).expect("mkdir alpha");
        std::fs::write(root.join("alpha/a.md"), b"a").expect("write a");
        let expanded: BTreeSet<PathBuf> = [root.join("alpha")].into_iter().collect();
        let tree = Tree::new(crate::index::read(&root), expanded, true);
        let (folder, note) = (&tree.rows()[0], &tree.rows()[1]);

        // A folder: inside it, and the folder is what Rename renames.
        let mut want = new_items(root.join("alpha"));
        want.push((
            "Rename".to_string(),
            MenuAction::EditEntry(EntryEdit::Rename {
                path: root.join("alpha"),
                is_dir: true,
            }),
        ));
        assert_eq!(rows(tree_menu(Some(folder), &root)), want);

        // A note: beside it, in its folder.
        let mut want = new_items(root.join("alpha"));
        want.push((
            "Rename".to_string(),
            MenuAction::EditEntry(EntryEdit::Rename {
                path: root.join("alpha/a.md"),
                is_dir: false,
            }),
        ));
        assert_eq!(rows(tree_menu(Some(note), &root)), want);

        // Below the rows: at the top of the vault, with nothing to rename.
        assert_eq!(rows(tree_menu(None, &root)), new_items(root.clone()));

        let _ = std::fs::remove_dir_all(&root);
    }
}
