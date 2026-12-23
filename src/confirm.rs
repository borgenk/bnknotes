//! The panel that asks before text is let go: a tab closing, the window closing or
//! the vault switching while a document holds text its save cannot keep. It names
//! each document at risk, and the focus starts on Cancel.

use std::path::PathBuf;

use crate::history::Way;
use crate::keymap::KeyAction;
use crate::pane::{AtRisk, DocId, EditorPane, PaneGroup};

/// Most documents the panel lists by name; the rest are counted.
pub(crate) const MAX_LISTED: usize = 16;

/// What letting go of the listed documents would do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Subject {
    /// One tab closing.
    Tab,
    /// The window closing.
    Quit,
    /// A second close while the window waits for saves to be written.
    Saving,
    /// A switch to the vault rooted here, by a step this way when there is one.
    Switch { root: PathBuf, way: Option<Way> },
}

/// One document at risk: which, the name its tab shows, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub doc: DocId,
    pub name: String,
    pub risk: AtRisk,
}

impl Item {
    /// The document as an item, when its text is at risk.
    pub fn of(doc: &EditorPane) -> Option<Self> {
        doc.at_risk().map(|risk| Self {
            doc: doc.id,
            name: doc.tab_name().to_string(),
            risk,
        })
    }
}

/// Every document in groups whose text its save could not keep, in tab order.
pub(crate) fn at_risk(groups: &[PaneGroup]) -> impl Iterator<Item = Item> + '_ {
    groups.iter().flat_map(PaneGroup::docs).filter_map(Item::of)
}

/// Ask for a save from every document in groups whose text a save can keep. A
/// document at risk gets none and loses the one it still wants, since its text
/// waits on a panel's answer.
pub(crate) fn save_the_rest(groups: &mut [PaneGroup]) {
    for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
        match doc.at_risk() {
            None => {
                doc.want_save();
            }
            Some(_) => doc.drop_save(),
        }
    }
}

/// Ask for the documents in groups to be saved, then the panel about those whose
/// text no save can keep. None means every document can go once its save is
/// written. The window's close and a vault switch both start here.
pub(crate) fn save_and_ask(subject: Subject, groups: &mut [PaneGroup]) -> Option<Confirm> {
    save_the_rest(groups);
    Confirm::new(subject, at_risk(groups))
}

/// Ask for every document with unsaved edits to be written, a failed save tried
/// again with the rest. The idle autosave and the focus leaving call this. While
/// a panel is open, the documents at risk are left to it, and the ones it names
/// wait for its answer even when their risk is over.
pub(crate) fn save_all(open: Option<&Confirm>, groups: &mut [PaneGroup]) {
    match open {
        Some(open) => {
            save_the_rest(groups);
            for item in open.items() {
                if let Some(doc) = groups.iter_mut().find_map(|g| g.doc_by_id_mut(item.doc)) {
                    doc.put_off_save();
                }
            }
        }
        None => {
            for group in groups {
                group.want_saves();
            }
        }
    }
}

/// Every document, open or held for its save, whose save is wanted or in flight.
pub(crate) fn saving<'a>(
    groups: &'a [PaneGroup],
    departing: impl Iterator<Item = &'a EditorPane> + 'a,
) -> impl Iterator<Item = Item> + 'a {
    groups
        .iter()
        .flat_map(PaneGroup::docs)
        .chain(departing)
        .filter(|doc| doc.saving())
        .map(|doc| Item {
            doc: doc.id,
            name: doc.tab_name().to_string(),
            risk: AtRisk::Saving,
        })
}

/// A choice the panel offers. Its label depends on the risk and the subject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    /// Write the text anyway: over another writer's version, to a file that is gone,
    /// or again after a failed save.
    Save,
    /// Let the text go: close the tab, quit, or switch without saving.
    Discard,
    Cancel,
}

pub(crate) struct Confirm {
    subject: Subject,
    items: Vec<Item>,
    /// Documents at risk past MAX_LISTED.
    more: usize,
    choices: &'static [Choice],
    focus: usize,
    /// The choice under the pointer.
    hover: Option<usize>,
}

impl Confirm {
    /// A panel about items, or None when nothing is at risk. Items past
    /// MAX_LISTED are counted, not kept.
    pub fn new(subject: Subject, items: impl IntoIterator<Item = Item>) -> Option<Self> {
        let mut listed = Vec::new();
        let mut more = 0;
        for item in items {
            if listed.len() < MAX_LISTED {
                listed.push(item);
            } else {
                more += 1;
            }
        }
        let first = listed.first()?;
        let choices: &'static [Choice] = match (&subject, &first.risk) {
            (Subject::Tab, AtRisk::Scratch) => &[Choice::Discard, Choice::Cancel],
            (Subject::Tab, _) => &[Choice::Save, Choice::Discard, Choice::Cancel],
            (Subject::Quit | Subject::Saving | Subject::Switch { .. }, _) => {
                &[Choice::Discard, Choice::Cancel]
            }
        };
        Some(Self {
            subject,
            items: listed,
            more,
            choices,
            focus: choices.len() - 1,
            hover: None,
        })
    }

    pub fn subject(&self) -> &Subject {
        &self.subject
    }

    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// How many documents at risk the list leaves out.
    pub fn more(&self) -> usize {
        self.more
    }

    pub fn choices(&self) -> &'static [Choice] {
        self.choices
    }

    /// The index of the choice Enter takes.
    pub fn focused(&self) -> usize {
        self.focus
    }

    pub fn hover(&self) -> Option<usize> {
        self.hover
    }

    /// Light the choice at index hover, reporting whether that changed anything.
    pub fn set_hover(&mut self, hover: Option<usize>) -> bool {
        let changed = self.hover != hover;
        self.hover = hover;
        changed
    }

    /// Take a key. Escape cancels, Enter takes the focused choice, and Tab, Shift+Tab
    /// and the arrows move the focus round the choices. Every other key is held here
    /// and does nothing.
    pub fn key(&mut self, action: &KeyAction, shift: bool) -> Option<Choice> {
        let n = self.choices.len();
        match action {
            KeyAction::Escape => return Some(Choice::Cancel),
            KeyAction::Enter => return self.choices.get(self.focus).copied(),
            KeyAction::Tab if !shift => self.focus = (self.focus + 1) % n,
            KeyAction::Right | KeyAction::Down => self.focus = (self.focus + 1) % n,
            KeyAction::Tab | KeyAction::Left | KeyAction::Up => {
                self.focus = (self.focus + n - 1) % n
            }
            _ => {}
        }
        None
    }

    /// The line the panel opens with.
    pub fn heading(&self) -> String {
        let risk = self.items.first().map(|i| &i.risk);
        match (&self.subject, risk) {
            (Subject::Tab, Some(AtRisk::Scratch)) => {
                "This tab has text that is not saved to a file.".to_string()
            }
            (Subject::Tab, Some(AtRisk::Changed)) => {
                "This note changed on disk and has unsaved edits.".to_string()
            }
            (Subject::Tab, Some(AtRisk::Deleted)) => {
                "This note was deleted on disk and has unsaved edits.".to_string()
            }
            (Subject::Tab, Some(AtRisk::SaveFailed(why))) => {
                format!("This note could not be saved: {why}")
            }
            (Subject::Quit | Subject::Tab, _) => {
                "Closing the window loses the unsaved text in:".to_string()
            }
            (Subject::Saving, _) => "Quitting now loses the text still being saved in:".to_string(),
            (Subject::Switch { .. }, _) => {
                "Switching the vault loses the unsaved text in:".to_string()
            }
        }
    }

    /// The list's line for item: its name, and for the window or a switch the
    /// reason it is at risk.
    pub fn line(&self, item: &Item) -> String {
        match self.subject {
            Subject::Tab => item.name.clone(),
            Subject::Quit | Subject::Saving | Subject::Switch { .. } => {
                format!("{}: {}", item.name, reason(&item.risk))
            }
        }
    }

    /// The label choice wears on this panel.
    pub fn label(&self, choice: Choice) -> &'static str {
        let risk = self.items.first().map(|i| &i.risk);
        match choice {
            Choice::Cancel => match self.subject {
                Subject::Saving => "Keep waiting",
                _ => "Cancel",
            },
            Choice::Discard => match (&self.subject, risk) {
                (Subject::Tab, Some(AtRisk::Deleted)) => "Don't save",
                (Subject::Tab, _) => "Discard",
                (Subject::Quit | Subject::Saving, _) => "Quit without saving",
                (Subject::Switch { .. }, _) => "Switch without saving",
            },
            Choice::Save => match risk {
                Some(AtRisk::SaveFailed(_)) => "Try again",
                Some(AtRisk::Deleted) => "Save",
                _ => "Overwrite",
            },
        }
    }
}

/// Why an item is at risk, as its line in a list says it.
fn reason(risk: &AtRisk) -> String {
    match risk {
        AtRisk::Scratch => "not saved to a file".to_string(),
        AtRisk::Changed => "changed on disk".to_string(),
        AtRisk::Deleted => "deleted on disk".to_string(),
        AtRisk::SaveFailed(why) => format!("could not be saved: {why}"),
        AtRisk::Saving => "still being saved".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use crate::confirm::*;

    fn item(n: u64, risk: AtRisk) -> Item {
        Item {
            doc: DocId::from_raw(n),
            name: format!("note {n}"),
            risk,
        }
    }

    #[test]
    fn nothing_at_risk_asks_nothing() {
        assert!(Confirm::new(Subject::Quit, []).is_none());
        assert!(Confirm::new(Subject::Tab, []).is_none());
    }

    #[test]
    fn enter_never_discards_by_default() {
        for (subject, risk) in [
            (Subject::Tab, AtRisk::Scratch),
            (Subject::Tab, AtRisk::Changed),
            (Subject::Tab, AtRisk::Deleted),
            (Subject::Tab, AtRisk::SaveFailed("Permission denied".into())),
            (Subject::Quit, AtRisk::Scratch),
            (
                Subject::Switch {
                    root: PathBuf::from("/home/user/work"),
                    way: None,
                },
                AtRisk::Scratch,
            ),
        ] {
            let mut c = Confirm::new(subject, [item(0, risk)]).unwrap();
            assert_eq!(c.key(&KeyAction::Enter, false), Some(Choice::Cancel));
        }
    }

    #[test]
    fn the_choices_follow_the_risk() {
        let c = Confirm::new(Subject::Tab, [item(0, AtRisk::Scratch)]).unwrap();
        assert_eq!(c.choices(), [Choice::Discard, Choice::Cancel]);
        let c = Confirm::new(Subject::Tab, [item(0, AtRisk::Changed)]).unwrap();
        assert_eq!(c.choices(), [Choice::Save, Choice::Discard, Choice::Cancel]);
        assert_eq!(c.label(Choice::Save), "Overwrite");
        let c = Confirm::new(Subject::Tab, [item(0, AtRisk::Deleted)]).unwrap();
        let labels: Vec<_> = c.choices().iter().map(|&choice| c.label(choice)).collect();
        assert_eq!(labels, ["Save", "Don't save", "Cancel"]);
        let c = Confirm::new(
            Subject::Tab,
            [item(0, AtRisk::SaveFailed("Read-only".into()))],
        )
        .unwrap();
        assert_eq!(c.label(Choice::Save), "Try again");
        assert_eq!(c.heading(), "This note could not be saved: Read-only");
        let c = Confirm::new(Subject::Quit, [item(0, AtRisk::Changed)]).unwrap();
        assert_eq!(c.choices(), [Choice::Discard, Choice::Cancel]);
        assert_eq!(c.label(Choice::Discard), "Quit without saving");
        assert_eq!(c.line(&c.items()[0]), "note 0: changed on disk");
    }

    #[test]
    fn the_confirm_holds_the_keyboard() {
        let mut c = Confirm::new(Subject::Tab, [item(0, AtRisk::Changed)]).unwrap();
        // Shortcuts and typing are held: none of them answers, and the focus stays.
        for key in [
            KeyAction::Char('x'),
            KeyAction::CloseTab,
            KeyAction::Palette,
            KeyAction::Backspace,
            KeyAction::Paste,
            KeyAction::None,
        ] {
            assert_eq!(c.key(&key, false), None);
            assert_eq!(c.focused(), 2);
        }
        // Tab, Shift+Tab and the arrows move the focus round the choices.
        assert_eq!(c.key(&KeyAction::Tab, false), None);
        assert_eq!(c.focused(), 0);
        assert_eq!(c.key(&KeyAction::Tab, true), None);
        assert_eq!(c.focused(), 2);
        c.key(&KeyAction::Left, false);
        assert_eq!(c.key(&KeyAction::Enter, false), Some(Choice::Discard));
        assert_eq!(c.key(&KeyAction::Escape, false), Some(Choice::Cancel));
    }

    #[test]
    fn a_confirm_lists_sixteen_notes_and_counts_the_rest() {
        let items = (0..40).map(|n| item(n, AtRisk::Scratch));
        let c = Confirm::new(Subject::Quit, items).unwrap();
        assert_eq!(c.items().len(), MAX_LISTED);
        assert_eq!(c.more(), 40 - MAX_LISTED);
        assert_eq!(c.items()[0].doc, DocId::from_raw(0));
    }
}
