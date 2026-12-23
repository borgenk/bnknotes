//! Where the window has been, for going back and forward. A step is a pane showing
//! another note, a jump to another place in one, or the window entering another
//! vault. Going back puts the pane a step changed on what it showed before.
//!
//! ```text
//!   back [ A B ]   shown C   forward [ ]
//!   back [ A ]     shown B   forward [ C ]     after going back
//!   back [ A B ]   shown D   forward [ ]       after opening D from B
//! ```

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use crate::pane::{DocId, EditorPane, Opening, PaneGroup, SavedView};
use crate::tree::renamed_path;

/// Most steps kept each way. The oldest goes first.
const MAX_STEPS: usize = 100;

/// Which way a step goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    Back,
    Forward,
}

impl Way {
    fn reverse(self) -> Self {
        match self {
            Way::Back => Way::Forward,
            Way::Forward => Way::Back,
        }
    }
}

/// Where a step led.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Led {
    /// There is no step that way.
    Nowhere,
    /// This pane shows the note it leads to.
    Pane(usize),
    /// It leads into the vault at this root. The step is taken by entered, once the
    /// window is there.
    Vault(PathBuf),
}

/// A note as a pane showed it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Note {
    path: PathBuf,
    view: SavedView,
    preview: bool,
}

impl Note {
    /// Follow a move of the note or of a folder over it. One that changes the note's
    /// suffix is a save's backup, and the note is still where it was.
    fn follow(&mut self, from: &Path, to: &Path) {
        if let Some(new) = renamed_path(&self.path, from, to)
            && new.extension() == self.path.extension()
        {
            self.path = new;
        }
    }
}

/// What a pane showed in the vault at root. Only a vault left with no note open has
/// none.
#[derive(Debug, PartialEq, Eq)]
struct Place {
    root: PathBuf,
    pane: usize,
    note: Option<Note>,
}

/// The note a pane shows, or showed last when it shows none.
#[derive(Debug)]
struct Shown {
    doc: DocId,
    note: Note,
}

impl Shown {
    fn of(doc: &EditorPane, path: &Path, preview: bool) -> Self {
        let mut view = SavedView::default();
        doc.copy_view(&mut view);
        Self {
            doc: doc.id,
            note: Note {
                path: path.to_path_buf(),
                view,
                preview,
            },
        }
    }

    /// Take the note as the pane shows it now. Allocates only when its path changed.
    fn refresh(&mut self, doc: &EditorPane, path: &Path, preview: bool) {
        self.doc = doc.id;
        if self.note.path != path {
            self.note.path = path.to_path_buf();
        }
        doc.copy_view(&mut self.note.view);
        self.note.preview = preview;
    }
}

#[derive(Default)]
pub(crate) struct History {
    back: VecDeque<Place>,
    forward: VecDeque<Place>,
    /// Per pane, kept through a scratch tab, a diff review and an empty pane, so
    /// going back from one leads to the note before it.
    shown: [Option<Shown>; 2],
    /// A pane's note as it was before a jump inside it, until the jump has landed.
    jump: Option<(usize, Note)>,
}

impl History {
    /// Find the steps in what the panes on screen show, once per pass of the frame
    /// loop, so every way of opening a note counts. Only the focused pane makes one:
    /// the other changes when a tab is dragged out of it.
    pub(crate) fn watch(&mut self, root: Option<&Path>, groups: &[PaneGroup], focused: usize) {
        for (pane, (group, slot)) in groups.iter().zip(&mut self.shown).enumerate() {
            let Some((doc, path, preview)) = group.shown_note() else {
                // A note only the other pane has now is no longer this one's to go
                // back to: its place is the one it has there.
                slot.take_if(|Shown { note, .. }| {
                    !group.holds(&note.path) && groups.iter().any(|other| other.holds(&note.path))
                });
                continue;
            };
            let left = match slot {
                // A note that was renamed keeps its document, and one that was closed
                // and opened again keeps its path.
                Some(shown) if shown.doc == doc.id || shown.note.path == path => {
                    shown.refresh(doc, path, preview);
                    let landed = !doc.seeks_heading();
                    self.jump
                        .take_if(|(at, _)| *at == pane && landed)
                        .map(|(_, note)| note)
                        .filter(|note| note.view != shown.note.view)
                }
                _ => {
                    self.jump.take_if(|(at, _)| *at == pane);
                    slot.replace(Shown::of(doc, path, preview))
                        .map(|shown| shown.note)
                }
            };
            if let (Some(note), Some(root)) = (left, root)
                && pane == focused
            {
                self.forward.clear();
                let root = root.to_path_buf();
                let note = Some(note);
                push(&mut self.back, Place { root, pane, note });
            }
        }
    }

    /// A question turned down brought the note it asked about to the front. That is a
    /// step, and the steps forward stay, since the one turned down can be the next.
    pub(crate) fn fronted(&mut self, root: Option<&Path>, groups: &[PaneGroup], focused: usize) {
        let forward = std::mem::take(&mut self.forward);
        self.watch(root, groups, focused);
        self.forward = forward;
    }

    /// A link or a search hit is about to move inside the note pane shows. The place
    /// left becomes a step once the caret or the scroll has moved.
    pub(crate) fn jumps(&mut self, pane: usize) {
        let shown = self.shown.get(pane).and_then(Option::as_ref);
        self.jump = shown.map(|shown| (pane, shown.note.clone()));
    }

    /// Take a step in the vault at root. groups are the panes on screen, watched just
    /// before. A step into a vault that known does not have is dropped.
    pub(crate) fn go(
        &mut self,
        way: Way,
        root: Option<&Path>,
        groups: &mut [PaneGroup],
        focused: usize,
        known: impl Fn(&Path) -> bool,
    ) -> Led {
        self.jump = None;
        // Going back from what is no note leads to the last note its pane showed.
        if way == Way::Back
            && groups
                .get(focused)
                .is_some_and(|g| g.shown_note().is_none())
            && let Some(shown) = self.shown.get(focused).and_then(Option::as_ref)
        {
            let note = shown.note.clone();
            self.show(groups, focused, note);
            return Led::Pane(focused);
        }
        while let Some(place) = self.steps(way).pop_back() {
            if Some(place.root.as_path()) != root {
                if known(&place.root) {
                    let root = place.root.clone();
                    self.steps(way).push_back(place);
                    return Led::Vault(root);
                }
                continue;
            }
            let Some(note) = place.note else {
                continue;
            };
            let pane = pane_for(groups, place.pane, &note.path);
            if let Some(here) = self.shown.get_mut(pane).and_then(Option::take) {
                let place = Place {
                    root: place.root,
                    pane,
                    note: Some(here.note),
                };
                push(self.steps(way.reverse()), place);
            }
            self.show(groups, pane, note);
            return Led::Pane(pane);
        }
        Led::Nowhere
    }

    /// The window left the vault at left, focused on pane, for the one at root, whose
    /// panes on screen are groups: on its own way, or by a step this way. Returns the
    /// pane the step leads to.
    pub(crate) fn entered(
        &mut self,
        (left, pane): (Option<&Path>, usize),
        root: &Path,
        way: Option<Way>,
        groups: &mut [PaneGroup],
    ) -> Option<usize> {
        let mut shown = std::mem::take(&mut self.shown);
        self.jump = None;
        let here = left.map(|root| Place {
            root: root.to_path_buf(),
            pane,
            note: shown
                .get_mut(pane)
                .and_then(Option::take)
                .map(|shown| shown.note),
        });
        let step = way.and_then(|way| self.steps(way).pop_back_if(|place| place.root == root));
        if way.is_none() {
            self.forward.clear();
        }
        if let Some(here) = here {
            push(self.steps(way.map_or(Way::Back, Way::reverse)), here);
        }
        let Place { pane, note, .. } = step?;
        let note = note?;
        let pane = pane_for(groups, pane, &note.path);
        self.show(groups, pane, note);
        Some(pane)
    }

    /// The launch moved the window to another vault, which is no step.
    pub(crate) fn landed(&mut self) {
        self.shown = Default::default();
        self.jump = None;
    }

    /// The file or folder at from is at to now. A note still open is put right by
    /// watch, from the path its document has.
    pub(crate) fn follow(&mut self, from: &Path, to: &Path) {
        for place in self.back.iter_mut().chain(&mut self.forward) {
            if let Some(new) = renamed_path(&place.root, from, to) {
                place.root = new;
            }
            if let Some(note) = &mut place.note {
                note.follow(from, to);
            }
        }
        let shown = self.shown.iter_mut().flatten().map(|shown| &mut shown.note);
        let jump = self.jump.iter_mut().map(|(_, note)| note);
        for note in shown.chain(jump) {
            note.follow(from, to);
        }
    }

    fn steps(&mut self, way: Way) -> &mut VecDeque<Place> {
        match way {
            Way::Back => &mut self.back,
            Way::Forward => &mut self.forward,
        }
    }

    /// Show note in pane as it was left.
    fn show(&mut self, groups: &mut [PaneGroup], pane: usize, note: Note) {
        if let (Some(group), Some(slot)) = (groups.get_mut(pane), self.shown.get_mut(pane)) {
            let opening = if note.preview {
                Opening::Preview
            } else {
                Opening::Keep
            };
            group.return_to(&note.path, &note.view, opening);
            *slot = Some(Shown {
                doc: group.id,
                note,
            });
        }
    }
}

fn push(steps: &mut VecDeque<Place>, place: Place) {
    if steps.len() >= MAX_STEPS {
        steps.pop_front();
    }
    steps.push_back(place);
}

/// The pane to show the note at path in, which pane showed before: that one, or the
/// first when it is off screen, unless only the other has a tab for the note.
fn pane_for(groups: &[PaneGroup], pane: usize, path: &Path) -> usize {
    let holds = |g: &usize| groups.get(*g).is_some_and(|group| group.holds(path));
    let own = if pane < groups.len() { pane } else { 0 };
    Some(own)
        .filter(holds)
        .or_else(|| (0..groups.len()).find(holds))
        .unwrap_or(own)
}

#[cfg(test)]
mod tests {
    use crate::history::*;
    use crate::lane::vault::Moved;
    use crate::markdown;
    use crate::platform::freetype::Fonts;
    use crate::platform::geom::Rect;
    use crate::platform::test_dir::TestDir;
    use crate::scale::Scale;
    use crate::theme::FONT_SIZE;

    const RECT: Rect = Rect {
        x: 0,
        y: 0,
        w: 600,
        h: 200,
    };

    /// The panes and the history as the window holds them, on a real vault. Each
    /// helper ends in the watch the frame loop does after a pass's events.
    struct Window {
        root: PathBuf,
        groups: [PaneGroup; 2],
        focused: usize,
        history: History,
    }

    impl Window {
        fn new(root: &Path) -> Self {
            Self {
                root: root.to_path_buf(),
                groups: [PaneGroup::with_seed(0), PaneGroup::with_seed(1)],
                focused: 0,
                history: History::default(),
            }
        }

        fn watch(&mut self) {
            self.history
                .watch(Some(&self.root), &self.groups, self.focused);
        }

        fn pane(&mut self) -> &mut PaneGroup {
            &mut self.groups[self.focused]
        }

        fn open(&mut self, name: &str, opening: Opening) {
            let path = self.root.join(name);
            self.pane().open_or_focus(&path, opening);
            self.pane().serve_inline();
            self.watch();
        }

        /// Take a step with every vault on the rail, and focus the pane it led to.
        fn step(&mut self, way: Way) -> Led {
            self.watch();
            let (root, groups) = (Some(self.root.as_path()), &mut self.groups[..]);
            let led = self.history.go(way, root, groups, self.focused, |_| true);
            if let Led::Pane(pane) = led {
                self.focused = pane;
                self.pane().serve_inline();
                self.watch();
            }
            led
        }

        /// Switch to the vault at root with name open, or nothing.
        fn enter(&mut self, root: &Path, name: Option<&str>, way: Option<Way>) {
            self.watch();
            let left = std::mem::replace(&mut self.root, root.to_path_buf());
            for group in &mut self.groups {
                *group = PaneGroup::with_seed(group.next_seed());
            }
            if let Some(name) = name {
                self.groups[0].open_loaded(&root.join(name));
            }
            let left = (Some(left.as_path()), self.focused);
            let led = self.history.entered(left, root, way, &mut self.groups);
            self.focused = led.unwrap_or(0);
            self.pane().serve_inline();
            self.watch();
        }

        fn shown(&self) -> String {
            self.groups[self.focused]
                .shown_note()
                .and_then(|(_, path, _)| path.strip_prefix(&self.root).ok())
                .map_or_else(String::new, |path| path.display().to_string())
        }

        /// The notes the steps this way lead through, taking them all.
        fn walk(&mut self, way: Way) -> Vec<String> {
            let mut seen = Vec::new();
            while let Led::Pane(_) = self.step(way) {
                seen.push(self.shown());
            }
            seen
        }
    }

    /// A folder of notes, each a page of lines under its own name.
    fn vault(names: &[&str]) -> TestDir {
        let dir = TestDir::new("history");
        for name in names {
            write(&dir, name);
        }
        dir
    }

    fn write(dir: &Path, name: &str) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("# {name}\n{}", "line\n".repeat(80))).unwrap();
    }

    #[test]
    fn steps_lead_back_and_forward_until_another_note_is_opened() {
        let dir = vault(&["a.md", "b.md", "c.md", "d.md"]);
        let mut window = Window::new(&dir);
        assert_eq!(window.step(Way::Back), Led::Nowhere);
        for name in ["a.md", "b.md", "c.md"] {
            window.open(name, Opening::Keep);
        }
        assert_eq!(window.walk(Way::Back), ["b.md", "a.md"]);
        assert_eq!(window.walk(Way::Forward), ["b.md", "c.md"]);
        assert_eq!(window.groups[0].tab_count(), 3, "each in its own tab");

        window.step(Way::Back);
        window.open("d.md", Opening::Keep);
        assert_eq!(window.step(Way::Forward), Led::Nowhere);
        assert_eq!(window.walk(Way::Back), ["b.md", "a.md"]);
    }

    #[test]
    fn the_first_note_a_pane_shows_is_no_step() {
        let dir = vault(&["a.md", "b.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.focused = 1;
        window.open("b.md", Opening::Keep);
        assert_eq!(window.step(Way::Back), Led::Nowhere);
    }

    #[test]
    fn a_step_changes_the_pane_it_was_made_in_and_a_focus_change_is_none() {
        let dir = vault(&["a.md", "b.md", "x.md", "y.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.focused = 1;
        window.open("x.md", Opening::Keep);
        window.focused = 0;
        window.open("b.md", Opening::Keep);
        window.focused = 1;
        window.watch();
        window.open("y.md", Opening::Keep);
        window.focused = 0;
        window.watch();

        assert_eq!(window.step(Way::Back), Led::Pane(1));
        assert_eq!(window.shown(), "x.md");
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(window.shown(), "a.md");
        assert_eq!(window.step(Way::Back), Led::Nowhere);
        assert_eq!(window.walk(Way::Forward), ["b.md", "y.md"]);
        assert_eq!(window.focused, 1);
    }

    #[test]
    fn a_note_of_the_second_pane_comes_back_in_the_first_while_that_is_all_there_is() {
        let dir = vault(&["a.md", "x.md", "y.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.focused = 1;
        window.open("x.md", Opening::Keep);
        window.open("y.md", Opening::Keep);
        let root = Some(&*window.root);
        let shown = &mut window.groups[..1];
        let led = window.history.go(Way::Back, root, shown, 0, |_| true);
        assert_eq!(led, Led::Pane(0));
        window.focused = 0;
        assert_eq!(window.shown(), "x.md");
    }

    #[test]
    fn a_tab_dragged_across_the_split_is_followed_to_its_pane() {
        let dir = vault(&["a.md", "b.md", "x.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.focused = 1;
        window.open("x.md", Opening::Keep);
        let doc = window.groups[0].detach(0).unwrap();
        window.groups[1].insert_tab(0, doc);
        window.watch();
        assert_eq!(window.step(Way::Back), Led::Pane(1));
        assert_eq!(window.shown(), "x.md");
        assert_eq!(window.step(Way::Back), Led::Pane(1), "where a.md is now");
        assert_eq!(window.shown(), "a.md");
        assert!(!window.groups[0].holds(&dir.join("a.md")), "opened once");
    }

    #[test]
    fn a_pane_the_tab_it_showed_is_dragged_out_of_makes_no_step() {
        let dir = vault(&["a.md", "b.md", "x.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.focused = 1;
        window.open("x.md", Opening::Keep);
        let doc = window.groups[0].detach(1).unwrap();
        window.groups[1].insert_tab(1, doc);
        window.watch();
        assert_eq!(window.shown(), "b.md");
        assert_eq!(window.step(Way::Back), Led::Pane(1));
        assert_eq!(window.shown(), "x.md");
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(window.shown(), "a.md");
        assert_eq!(window.step(Way::Back), Led::Nowhere);
    }

    #[test]
    fn a_closed_note_comes_back_where_it_was_left() {
        let dir = vault(&["a.md", "b.md"]);
        std::fs::write(
            dir.join("a.md"),
            "# One\nhid\n# Two\n".to_string() + &"l\n".repeat(80),
        )
        .unwrap();
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let doc = window.pane().active_doc_mut();
        doc.ensure_layout(&fonts, RECT);
        assert!(doc.toggle_fold_at(&fonts, RECT, 0));
        doc.text.set_cursor(40, false);
        doc.scroll_y = 120;
        window.watch();
        window.pane().close_tab(0);
        window.watch();
        window.open("b.md", Opening::Keep);

        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(window.shown(), "a.md");
        let doc = window.pane().active_doc_mut();
        assert_eq!((doc.text.cursor(), doc.scroll_y), (40, 120));
        assert_eq!(doc.folds.lines().collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn a_caret_a_change_put_in_a_folded_section_opens_it() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        for closed in [true, false] {
            let dir = vault(&["b.md"]);
            let path = dir.join("a.md");
            let rest = "# Two\n".to_string() + &"line\n".repeat(80);
            std::fs::write(&path, format!("# One\nhid\n{rest}")).unwrap();
            let mut window = Window::new(&dir);
            window.open("a.md", Opening::Keep);
            let doc = window.pane().active_doc_mut();
            doc.ensure_layout(&fonts, RECT);
            assert!(doc.toggle_fold_at(&fonts, RECT, 0));
            doc.text.set_cursor(40, false);
            window.watch();
            window.open("b.md", Opening::Keep);

            let more = "hid\n".repeat(20);
            std::fs::write(&path, format!("# One\n{more}{rest}")).unwrap();
            if closed {
                window.pane().close_tab(0);
            } else {
                let doc = window.pane().docs_mut().next().unwrap();
                doc.want_check();
                doc.serve_inline();
            }
            assert_eq!(window.step(Way::Back), Led::Pane(0));
            let doc = window.pane().active_doc_mut();
            doc.ensure_layout(&fonts, RECT);
            assert_eq!(doc.text.cursor(), 40);
            assert!(doc.cursor_in_window(), "closed: {closed}");
        }
    }

    #[test]
    fn a_note_read_again_after_the_step_to_it_keeps_the_place() {
        let dir = vault(&["b.md"]);
        let path = dir.join("a.md");
        std::fs::write(&path, "one\ntwo\nthree\n").unwrap();
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.pane().active_doc_mut().text.set_cursor(10, false);
        window.watch();
        window.open("b.md", Opening::Keep);

        std::fs::write(&path, "zero\none\ntwo\nthree\n").unwrap();
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        let doc = window.pane().active_doc_mut();
        assert_eq!(doc.text.cursor(), 10);
        doc.want_check();
        doc.serve_inline();
        assert_eq!(doc.text.text(), "zero\none\ntwo\nthree\n");
        assert_eq!(doc.text.cursor(), 15);
    }

    #[test]
    fn looking_through_previews_and_back_leaves_one_tab() {
        let dir = vault(&["a.md", "b.md", "c.md"]);
        let mut window = Window::new(&dir);
        for name in ["a.md", "b.md", "c.md"] {
            window.open(name, Opening::Preview);
        }
        assert_eq!(window.walk(Way::Back), ["b.md", "a.md"]);
        assert_eq!(window.walk(Way::Forward), ["b.md", "c.md"]);
        assert_eq!(window.groups[0].tab_count(), 1);
    }

    #[test]
    fn a_deleted_note_says_so_is_not_written_and_is_stepped_past() {
        let dir = vault(&["a.md", "b.md", "c.md"]);
        let mut window = Window::new(&dir);
        for name in ["a.md", "b.md", "c.md"] {
            window.open(name, Opening::Preview);
        }
        let gone = dir.join("b.md");
        std::fs::remove_file(&gone).unwrap();
        window.step(Way::Back);
        assert_eq!(window.pane().missing_path(), Some(gone.as_path()));
        window.pane().text.insert_str("typed");
        window.pane().want_saves();
        window.pane().serve_inline();
        assert!(!gone.exists());

        assert_eq!(window.walk(Way::Back), ["a.md"]);
        assert_eq!(window.walk(Way::Forward), ["b.md", "c.md"]);
    }

    #[test]
    fn back_from_what_is_no_note_leads_to_the_last_one() {
        let dir = vault(&["a.md", "b.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.pane().new_tab(Scale::ONE, FONT_SIZE);
        window.watch();
        // The pane's own tab is the one, wherever else the note is open.
        window.groups[1].open_loaded(&dir.join("b.md"));
        window.watch();
        assert_eq!(window.step(Way::Forward), Led::Nowhere);
        assert_eq!(window.walk(Way::Back), ["b.md", "a.md"]);
        assert_eq!(window.focused, 0);

        while window.pane().has_tabs() {
            window.pane().close(0);
        }
        window.watch();
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(window.shown(), "a.md", "the note closed last");
    }

    #[test]
    fn a_note_dragged_to_the_other_pane_is_left_where_it_is_there() {
        let dir = vault(&["a.md", "b.md"]);
        let mut window = Window::new(&dir);
        window.open("b.md", Opening::Preview);
        window.open("a.md", Opening::Preview);
        let mut doc = window.pane().detach(0).unwrap();
        doc.text.set_cursor(40, false);
        doc.scroll_y = 120;
        window.groups[1].insert_tab(0, doc);
        window.focused = 1;
        window.watch();
        let place = |window: &Window| (window.groups[1].text.cursor(), window.groups[1].scroll_y);

        window.focused = 0;
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(
            (window.shown().as_str(), place(&window)),
            ("b.md", (40, 120))
        );
        window.pane().close(0);
        window.watch();
        assert_eq!(window.step(Way::Back), Led::Pane(0), "closed here");
        assert_eq!(
            (window.shown().as_str(), place(&window)),
            ("b.md", (40, 120))
        );
        assert_eq!(window.step(Way::Forward), Led::Nowhere);
        assert_eq!(place(&window), (40, 120));
    }

    #[test]
    fn a_vault_left_from_a_pane_whose_note_went_to_the_other_is_come_back_to_as_it_is() {
        let (dir, other) = (vault(&["a.md"]), vault(&["x.md"]));
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        let doc = window.pane().detach(0).unwrap();
        window.groups[1].insert_tab(0, doc);
        window.watch();
        assert_eq!(window.step(Way::Back), Led::Nowhere);
        window.enter(&other, Some("x.md"), None);
        assert_eq!(window.step(Way::Back), Led::Vault(dir.to_path_buf()));
        window.enter(&dir, None, Some(Way::Back));
        assert_eq!(window.shown(), "", "the tabs the vault has, untouched");
    }

    #[test]
    fn a_jump_in_a_note_is_a_step_once_it_has_moved() {
        let dir = vault(&[]);
        let text = format!("# Top\n{}# Below\n{0}", "line\n".repeat(60));
        std::fs::write(dir.join("a.md"), &text).unwrap();
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.pane().ensure_layout(&fonts, RECT);
        // Following a link moves no caret, so the scroll says where the reader was.
        window.pane().scroll_y = 90;
        window.watch();
        let path = dir.join("a.md");
        let follow = |window: &mut Window, heading: &str| {
            window.history.jumps(0);
            let heading = Some(heading.to_string());
            let now = std::time::Instant::now();
            window.pane().follow_note(&path, heading, (0.0, 0.0), now);
            window.watch();
            window.pane().ensure_layout(&fonts, RECT);
            window.watch();
        };

        follow(&mut window, "nowhere");
        window.pane().text.set_cursor(3, false);
        assert_eq!(window.step(Way::Back), Led::Nowhere, "it moved nothing");

        follow(&mut window, "below");
        let below = text.find("# Below").unwrap();
        let landed = window.pane().scroll_y;
        assert_eq!(window.pane().text.cursor(), below);
        assert!(landed > 90);
        assert_eq!(window.step(Way::Back), Led::Pane(0));
        assert_eq!(
            (window.pane().text.cursor(), window.pane().scroll_y),
            (3, 90)
        );
        assert_eq!(window.step(Way::Forward), Led::Pane(0));
        let at = (window.pane().text.cursor(), window.pane().scroll_y);
        assert_eq!(at, (below, landed));
        assert_eq!(window.groups[0].tab_count(), 1);
    }

    #[test]
    fn going_back_from_a_jump_into_a_folded_section_folds_it_again() {
        let dir = vault(&[]);
        let path = dir.join("a.md");
        let text = format!("# Part\n{}## Inner\n{0}", "line\n".repeat(60));
        std::fs::write(&path, text).unwrap();
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Keep);
        window.pane().ensure_layout(&fonts, RECT);
        assert!(window.pane().toggle_fold_at(&fonts, RECT, 0));
        window.pane().ensure_layout(&fonts, RECT);
        window.watch();
        let folded = window.pane().content_height;

        window.history.jumps(0);
        let heading = Some("inner".to_string());
        let now = std::time::Instant::now();
        window.pane().follow_note(&path, heading, (0.0, 0.0), now);
        window.pane().ensure_layout(&fonts, RECT);
        window.pane().ensure_layout(&fonts, RECT);
        assert!(window.pane().content_height > folded, "the jump opened it");

        assert_eq!(window.step(Way::Back), Led::Pane(0));
        window.pane().ensure_layout(&fonts, RECT);
        assert_eq!(window.pane().content_height, folded);
    }

    #[test]
    fn a_note_left_before_a_jump_landed_comes_back_where_it_was() {
        let dir = vault(&["b.md"]);
        let path = dir.join("a.md");
        let text = format!("# Top\n{}# Below\n{0}", "line\n".repeat(60));
        std::fs::write(&path, text).unwrap();
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let mut window = Window::new(&dir);
        window.open("b.md", Opening::Keep);
        window.open("a.md", Opening::Keep);
        window.pane().ensure_layout(&fonts, RECT);
        window.pane().scroll_y = 90;
        window.watch();
        window.history.jumps(0);
        let heading = Some("below".to_string());
        let now = std::time::Instant::now();
        window.pane().follow_note(&path, heading, (0.0, 0.0), now);

        assert_eq!(window.walk(Way::Back), ["b.md"]);
        assert_eq!(window.walk(Way::Forward), ["a.md"]);
        window.pane().ensure_layout(&fonts, RECT);
        assert_eq!(
            (window.pane().text.cursor(), window.pane().scroll_y),
            (0, 90)
        );
    }

    #[test]
    fn steps_cross_vaults_and_wait_for_the_window_to_get_there() {
        let (one, two) = (vault(&["a.md", "b.md"]), vault(&["x.md", "y.md"]));
        let mut window = Window::new(&one);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.enter(&two, Some("x.md"), None);
        window.open("y.md", Opening::Keep);

        assert_eq!(window.walk(Way::Back), ["x.md"]);
        // A switch turned down leaves the step to be taken again.
        let across = Led::Vault(one.to_path_buf());
        assert_eq!(window.step(Way::Back), across);
        assert_eq!(window.step(Way::Back), across);
        assert_eq!(window.shown(), "x.md");

        // The vault comes back with another note in front than the step leads to.
        window.enter(&one, Some("a.md"), Some(Way::Back));
        assert_eq!(window.shown(), "b.md");
        assert_eq!(window.walk(Way::Back), ["a.md"]);
        assert_eq!(window.walk(Way::Forward), ["b.md"]);
        assert_eq!(window.step(Way::Forward), Led::Vault(two.to_path_buf()));
        window.enter(&two, None, Some(Way::Forward));
        assert_eq!(window.shown(), "x.md");
        assert_eq!(window.walk(Way::Forward), ["y.md"]);

        // A switch made any other way leads on from here.
        assert_eq!(window.walk(Way::Back), ["x.md"]);
        window.enter(&one, Some("b.md"), None);
        assert_eq!(window.step(Way::Forward), Led::Nowhere);
    }

    #[test]
    fn a_vault_left_from_the_second_pane_comes_back_in_the_first_while_that_is_all_there_is() {
        let (one, two) = (vault(&["a.md"]), vault(&["x.md"]));
        let mut window = Window::new(&one);
        window.focused = 1;
        window.open("a.md", Opening::Keep);
        window.enter(&two, Some("x.md"), None);
        assert_eq!(window.step(Way::Back), Led::Vault(one.to_path_buf()));
        window.groups = [PaneGroup::with_seed(8), PaneGroup::with_seed(9)];
        let left = (Some(&*two), 0);
        let shown = &mut window.groups[..1];
        let led = window.history.entered(left, &one, Some(Way::Back), shown);
        assert_eq!(led, Some(0));
        assert!(window.groups[0].holds(&one.join("a.md")));
    }

    #[test]
    fn a_question_turned_down_keeps_the_steps_forward() {
        let (one, two) = (vault(&["a.md", "b.md"]), vault(&["x.md"]));
        let mut window = Window::new(&one);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.enter(&two, Some("x.md"), None);
        window.enter(&one, Some("b.md"), Some(Way::Back));
        let across = Led::Vault(two.to_path_buf());
        assert_eq!(window.step(Way::Forward), across);

        // The switch asks about a.md, and Cancel brings it to the front.
        window.pane().open_loaded(&one.join("a.md"));
        window.history.fronted(Some(&one), &window.groups, 0);
        window.watch();
        assert_eq!(window.step(Way::Forward), across);
        assert_eq!(window.walk(Way::Back), ["b.md", "a.md"]);
    }

    #[test]
    fn a_vault_left_with_nothing_open_is_a_step() {
        let (one, two) = (vault(&["a.md", "b.md"]), vault(&[]));
        let mut window = Window::new(&one);
        window.open("a.md", Opening::Keep);
        window.open("b.md", Opening::Keep);
        window.enter(&two, None, None);
        window.enter(&one, Some("b.md"), None);
        assert_eq!(window.step(Way::Back), Led::Vault(two.to_path_buf()));
        window.enter(&two, None, Some(Way::Back));
        assert_eq!(window.shown(), "");
        assert_eq!(window.step(Way::Back), Led::Vault(one.to_path_buf()));
        window.enter(&one, Some("b.md"), Some(Way::Back));
        assert_eq!(window.shown(), "b.md");
        assert_eq!(window.walk(Way::Back), ["a.md"]);
    }

    #[test]
    fn a_step_into_a_vault_off_the_rail_is_dropped() {
        let (one, two) = (vault(&["a.md"]), vault(&["x.md"]));
        let mut window = Window::new(&one);
        window.open("a.md", Opening::Keep);
        window.enter(&two, Some("x.md"), None);
        let root = Some(window.root.as_path());
        let groups = &mut window.groups;
        let led = window.history.go(Way::Back, root, groups, 0, |_| false);
        assert_eq!(led, Led::Nowhere);
        assert_eq!(window.shown(), "x.md");
    }

    #[test]
    fn a_vault_the_launch_moves_to_is_no_step() {
        let (one, two) = (vault(&["a.md"]), vault(&["x.md"]));
        let mut window = Window::new(&one);
        window.open("a.md", Opening::Keep);
        window.history.landed();
        window.root = two.to_path_buf();
        window.groups = [PaneGroup::with_seed(8), PaneGroup::with_seed(9)];
        window.open("x.md", Opening::Keep);
        assert_eq!(window.step(Way::Back), Led::Nowhere);
    }

    #[test]
    fn steps_follow_notes_folders_and_vaults_to_their_new_names() {
        let dir = vault(&["work/a.md", "work/b.md", "c.md"]);
        let mut window = Window::new(&dir);
        window.open("work/a.md", Opening::Preview);
        window.open("work/b.md", Opening::Preview);
        window.open("c.md", Opening::Preview);
        std::fs::rename(dir.join("work"), dir.join("done")).unwrap();
        window.history.follow(&dir.join("work"), &dir.join("done"));
        assert_eq!(window.walk(Way::Back), ["done/b.md", "done/a.md"]);
        assert!(window.pane().is_ready());

        // An open note that is renamed is still the same note.
        let (from, to) = (dir.join("done/a.md"), dir.join("a.md"));
        std::fs::rename(&from, &to).unwrap();
        window.pane().active_doc_mut().relocate(&from, &to);
        window.watch();
        assert_eq!(window.step(Way::Back), Led::Nowhere);
        assert_eq!(window.walk(Way::Forward), ["done/b.md", "c.md"]);

        // The vault turned out to be a link to another folder.
        let real = vault(&["done/b.md", "a.md"]);
        window.history.follow(&dir, &real);
        window.root = real.to_path_buf();
        window.pane().rename_root(&dir, &real);
        assert_eq!(window.walk(Way::Back), ["done/b.md", "a.md"]);
        assert!(window.pane().is_ready());
    }

    /// Take a move made outside the editor the way the vault lane's answer is taken.
    fn moved_outside(window: &mut Window, from: &Path, to: &Path) {
        let (from, to) = (from.to_path_buf(), to.to_path_buf());
        window.groups[0].want_follows(&[Moved {
            from: from.clone(),
            to: to.clone(),
        }]);
        window.history.follow(&from, &to);
        window.watch();
    }

    #[test]
    fn a_step_stays_on_a_note_another_editor_saves_through_a_backup() {
        let dir = vault(&["a.md", "b.md"]);
        let mut window = Window::new(&dir);
        window.open("a.md", Opening::Preview);
        window.open("b.md", Opening::Preview);
        let (note, backup) = (dir.join("a.md"), dir.join("a.md~"));
        std::fs::rename(&note, &backup).unwrap();
        write(&dir, "a.md");
        std::fs::remove_file(&backup).unwrap();
        moved_outside(&mut window, &note, &backup);
        assert_eq!(window.walk(Way::Back), ["a.md"]);
        assert!(window.pane().is_ready());
    }

    #[test]
    fn a_note_left_while_its_move_is_checked_comes_back_from_its_new_place() {
        for opening in [Opening::Keep, Opening::Preview] {
            let dir = vault(&["a.md", "b.md"]);
            let mut window = Window::new(&dir);
            window.open("a.md", opening);
            let (from, to) = (dir.join("a.md"), dir.join("z.md"));
            std::fs::rename(&from, &to).unwrap();
            moved_outside(&mut window, &from, &to);
            // The file lane has not answered whether the note is there.
            window.pane().open_or_focus(&dir.join("b.md"), opening);
            window.watch();
            window.pane().serve_inline();
            assert_eq!(window.walk(Way::Back), ["z.md"]);
            assert!(window.pane().is_ready());
        }
    }

    #[test]
    fn the_oldest_steps_go_past_the_cap() {
        let dir = vault(&["a.md", "b.md"]);
        let mut window = Window::new(&dir);
        for name in ["a.md", "b.md"].iter().cycle().take(MAX_STEPS + 20) {
            window.open(name, Opening::Keep);
        }
        assert_eq!(window.walk(Way::Back).len(), MAX_STEPS);
        assert_eq!(window.walk(Way::Forward).len(), MAX_STEPS);
    }
}
