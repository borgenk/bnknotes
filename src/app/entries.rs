use std::path::Path;
use std::time::Instant;

use crate::app::State;
use crate::app::clipboard::CLIPBOARD_MIMES;
use crate::keymap::KeyAction;
use crate::menu::{MenuAction, MenuItem};
use crate::paint::tree_field_offset_at;
use crate::pane::{Focus, Hit, Naming, TreeNotice};
use crate::platform::geom::Rect;
use crate::tree::{self, EntryEdit, EntryError, Row};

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
    /// With no vault open there is no tree to name an entry in.
    pub(super) fn open_tree_field(&mut self, edit: EntryEdit) {
        if self.tree.tree.is_none() {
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

    /// A key while a name is being typed into the tree. The field holds the keyboard
    /// the way the palette does, so no shortcut reaches the tree or a document from
    /// under it: Enter takes the name, Escape drops it, and the rest edit the field.
    pub(super) fn tree_field_key(&mut self, action: KeyAction) {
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
        if self.tree.naming.is_none() {
            return false;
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

    /// A press (either button) off the name field takes the name as typed, reporting
    /// whether the press is used up. It is when the name was refused and the field
    /// stays up with the reason, and when what the press was aimed at may have moved
    /// since it was drawn: the tree's rows change under a new or renamed entry, and a
    /// new note's tab reshapes its pane's strip. Empty, the edit is dropped, since
    /// nothing was named.
    pub(super) fn press_ends_tree_field(&mut self, px: f32, py: f32) -> bool {
        let Some(naming) = &self.tree.naming else {
            return false;
        };
        let empty = naming.field.text().trim().is_empty();
        let aimed = self.hit_test(px, py);
        let closed = if empty {
            self.cancel_tree_field();
            true
        } else {
            self.commit_tree_field()
        };
        if !closed {
            return true;
        }
        // The rows and tabs under the pointer may have moved, so what it lights is
        // measured again.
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

    /// Carry out the edit under the typed name, reporting whether the field closed.
    /// A new note opens in the last-focused pane, a new folder or a renamed entry
    /// becomes the tree's active row, and every tab on a renamed note, or on a note
    /// inside a renamed folder, follows it. A refused name leaves the field up with
    /// the reason under it.
    fn commit_tree_field(&mut self) -> bool {
        let Some(naming) = &self.tree.naming else {
            return true;
        };
        let edit = naming.edit.clone();
        let name = naming.field.text();
        // A name the index already lists is refused without asking the disk.
        let result = if self.tree.taken(&edit, name) {
            Err(EntryError::Exists)
        } else {
            edit.apply(name)
        };
        let path = match result {
            Ok(path) => path,
            Err(e) => {
                if let EntryError::Io(io) = &e {
                    eprintln!("bnknotes: cannot name the entry: {io}");
                }
                if let Some(naming) = &mut self.tree.naming {
                    naming.error = Some(e.to_string());
                }
                self.dirty = true;
                return false;
            }
        };
        self.close_tree_field();
        match &edit {
            EntryEdit::NewNote { .. } => {
                self.tree.made(&path, false);
                self.tree.reveal(&path, false);
                self.select_tree_path(&path);
                self.open_file(&path);
            }
            EntryEdit::NewFolder { .. } => {
                self.tree.made(&path, true);
                self.tree.reveal(&path, true);
                self.select_tree_path(&path);
                self.save_session();
            }
            EntryEdit::Rename { path: from, is_dir } => {
                self.tree.renamed(from, &path, *is_dir);
                for group in &mut self.editors {
                    group.relocate(from, &path);
                }
                self.refresh_title();
                self.select_tree_path(&path);
                self.save_session();
            }
        }
        self.dirty = true;
        true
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
        let naming = self.tree.naming.take()?;
        if naming.edit.pending().is_some() {
            self.tree.set_pending(None);
        }
        self.update_cursor_shape();
        Some(naming)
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
    use std::path::PathBuf;

    use crate::app::entries::*;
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
