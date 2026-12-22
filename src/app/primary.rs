//! The primary selection: selecting text in a note offers it to other programs with
//! no copy command, and a middle click pastes what was last selected anywhere.

use std::ops::Range;

use crate::app::State;
use crate::app::clipboard::{CLIPBOARD_MIMES, PasteMode, PasteTarget, Payload, Spot, Which};
use crate::pane::Hit;
use crate::rope::Rope;
use crate::text::TextBuffer;

/// The text a key selected, held until the key comes up if it repeats. It is what
/// was selected then, whatever is shown or selected since.
#[derive(Default)]
pub(super) struct Unsettled(Option<(Rope, Range<usize>)>);

impl Unsettled {
    /// A key changed text's selection.
    pub(super) fn changed(&mut self, text: &TextBuffer) {
        self.0 = selected(text);
    }

    /// The text to offer, once, now that no key repeats.
    fn settle(&mut self, repeating: bool) -> Option<(Rope, Range<usize>)> {
        if repeating {
            return None;
        }
        self.0.take()
    }
}

/// The selected range of text, in the text as it is now.
fn selected(text: &TextBuffer) -> Option<(Rope, Range<usize>)> {
    text.selection()
        .map(|(start, end)| (text.rope().clone(), start..end))
}

impl State {
    /// Offer what a key selected to other programs, if it has settled. Called once
    /// per loop pass.
    pub(super) fn offer_settled(&mut self) {
        let repeating = self.key_repeat.key.is_some();
        if let Some(text) = self.unsettled.settle(repeating) {
            self.offer_primary(text);
        }
    }

    /// Offer what a drag or a multi-click in pane i selected, now that it ended.
    pub(super) fn offer_dragged(&mut self, i: usize) {
        if let Some(text) = selected(&self.editors[i].text) {
            self.unsettled = Unsettled::default();
            self.offer_primary(text);
        }
    }

    fn offer_primary(&mut self, (rope, range): (Rope, Range<usize>)) {
        let mimes = CLIPBOARD_MIMES.to_vec();
        self.own_selection(Which::Primary, Payload::Text(rope, range), mimes);
    }

    /// A middle press: over a note's text it pastes the primary selection at the
    /// pointer. With nothing to paste the caret stays where it is. A drag under way
    /// keeps the pointer until its button comes up.
    pub(super) fn on_middle_press(&mut self) {
        if self.editors.iter().any(|group| group.dragging()) {
            return;
        }
        let (px, py) = (self.pointer_x, self.pointer_y);
        self.clear_tree_notice();
        if self.on_tree_field(px, py) || self.press_ends_tree_field(px, py) {
            return;
        }
        let Hit::Editor(i, rect) = self.hit_test(px, py) else {
            return;
        };
        if self.on_scrollbar(px, py)
            || self.on_conflict_banner(i, rect, px, py)
            || !self.editors[i].has_tabs()
            || self.editors[i].active_is_diff()
            || !self.editors[i].is_ready()
            || !self.selections[Which::Primary].has_text()
            || self.paste_arriving()
        {
            return;
        }
        self.caret_from_pointer = true;
        self.focus_pane(i);
        self.keep_shown(i);
        let doc = self.editors[i].active_doc_mut();
        doc.find.close();
        doc.goal_x = None;
        doc.caret_at(&self.fonts, rect, px, py);
        doc.settle_raw_pin();
        let target = PasteTarget::Text {
            doc: doc.id,
            mode: PasteMode::Fit,
            at: Spot::of(&doc.text),
        };
        self.begin_paste_from(Which::Primary, target);
    }
}

#[cfg(test)]
mod tests {
    use crate::app::primary::*;
    use crate::markdown;
    use crate::pane::EditorPane;
    use crate::platform::freetype::Fonts;
    use crate::platform::geom::Rect;
    use crate::scale::Scale;
    use crate::theme::FONT_SIZE;

    #[test]
    fn a_selection_is_offered_once_when_it_settles() {
        let mut text = TextBuffer::from_text("one two three".to_string());
        let mut unsettled = Unsettled::default();
        text.select_range(4, 7);
        assert!(unsettled.settle(false).is_none(), "no key changed it");
        unsettled.changed(&text);
        assert!(unsettled.settle(true).is_none(), "a key still repeats");
        // A match the find bar lands on before the key comes up is not the user's.
        text.select_range(8, 13);
        let (rope, range) = unsettled.settle(false).expect("settled");
        assert_eq!(rope.byte_slice(range), "two");
        assert!(unsettled.settle(false).is_none(), "offered already");
    }

    #[test]
    fn a_selection_let_go_before_it_settles_is_not_offered() {
        let mut text = TextBuffer::from_text("one two three".to_string());
        let mut unsettled = Unsettled::default();
        text.select_range(4, 7);
        unsettled.changed(&text);
        text.set_cursor(0, false);
        unsettled.changed(&text);
        text.select_range(8, 13);
        assert!(unsettled.settle(false).is_none());
    }

    #[test]
    fn a_middle_click_moves_the_caret_and_drops_the_selection() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut note = EditorPane::empty();
        note.set_scale(Scale::ONE, FONT_SIZE);
        note.text = TextBuffer::from_text("alpha\nbeta".to_string());
        note.text.select_all();
        note.caret_at(&fonts, rect, 790.0, 590.0);
        assert_eq!((note.text.cursor(), note.text.selection()), (10, None));
        note.caret_at(&fonts, rect, 0.0, 0.0);
        assert_eq!(note.text.cursor(), 0);
    }
}
