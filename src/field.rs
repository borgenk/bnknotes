//! A one-line text field: its text, a caret, and a selection anchored where it
//! started. The caret and anchor are byte offsets that sit on grapheme cluster
//! boundaries, so a step or a delete never splits a character a person sees as one.
//! Word motion follows the editor's rule: a word is a run of alphanumerics and
//! underscores, and a step skips the separators before the word it crosses.

use crate::platform::grapheme;

/// The longest text a field holds, in bytes: the longest name a Linux filesystem
/// takes for one entry.
pub(crate) const MAX_FIELD_BYTES: usize = 255;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TextField {
    text: String,
    /// Where typing goes.
    caret: usize,
    /// The selection's fixed end; equal to the caret when nothing is selected.
    anchor: usize,
}

impl TextField {
    /// A field holding text (cut to the field's cap), wholly selected, so typing
    /// replaces it and an arrow keeps it.
    pub(crate) fn selected(text: &str) -> Self {
        let mut field = Self {
            text: String::with_capacity(MAX_FIELD_BYTES),
            caret: 0,
            anchor: 0,
        };
        field.insert(text);
        field.select_all();
        field
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn caret(&self) -> usize {
        self.caret
    }

    /// The selected byte range, start before end, or None when nothing is selected.
    pub(crate) fn selection(&self) -> Option<(usize, usize)> {
        (self.anchor != self.caret)
            .then(|| (self.anchor.min(self.caret), self.anchor.max(self.caret)))
    }

    pub(crate) fn selected_text(&self) -> Option<&str> {
        self.selection().map(|(a, b)| &self.text[a..b])
    }

    /// Replace the selection, or insert at the caret, with s. Control characters are
    /// dropped (the field is one line, and a pasted newline has no place in it), and
    /// what would run past the cap is left out whole characters at a time. Reports
    /// whether the text changed.
    pub(crate) fn insert(&mut self, s: &str) -> bool {
        let removed = self.delete_selection();
        let mut room = MAX_FIELD_BYTES - self.text.len();
        let mut at = self.caret;
        for c in s.chars().filter(|c| !c.is_control()) {
            let len = c.len_utf8();
            if len > room {
                break;
            }
            self.text.insert(at, c);
            at += len;
            room -= len;
        }
        let inserted = at != self.caret;
        self.caret = at;
        self.anchor = at;
        removed || inserted
    }

    /// Delete the selection, or the cluster before the caret.
    pub(crate) fn backspace(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let to = grapheme::prev_boundary(&self.text, self.caret);
        self.delete_back_to(to)
    }

    /// Delete the selection, or the cluster after the caret.
    pub(crate) fn delete(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let to = self.next_boundary(self.caret);
        self.delete_forward_to(to)
    }

    /// Delete the selection, or back to the start of the word before the caret.
    pub(crate) fn delete_word_back(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let to = self.prev_word(self.caret);
        self.delete_back_to(to)
    }

    /// Delete the selection, or on to the end of the word after the caret.
    pub(crate) fn delete_word_forward(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let to = self.next_word(self.caret);
        self.delete_forward_to(to)
    }

    /// One cluster left. Without extend, a selection collapses to its start.
    pub(crate) fn left(&mut self, extend: bool) {
        match self.selection() {
            Some((start, _)) if !extend => self.place(start, false),
            _ => self.place(grapheme::prev_boundary(&self.text, self.caret), extend),
        }
    }

    /// One cluster right. Without extend, a selection collapses to its end.
    pub(crate) fn right(&mut self, extend: bool) {
        match self.selection() {
            Some((_, end)) if !extend => self.place(end, false),
            _ => self.place(self.next_boundary(self.caret), extend),
        }
    }

    pub(crate) fn word_left(&mut self, extend: bool) {
        self.place(self.prev_word(self.caret), extend);
    }

    pub(crate) fn word_right(&mut self, extend: bool) {
        self.place(self.next_word(self.caret), extend);
    }

    pub(crate) fn home(&mut self, extend: bool) {
        self.place(0, extend);
    }

    pub(crate) fn end(&mut self, extend: bool) {
        self.place(self.text.len(), extend);
    }

    pub(crate) fn select_all(&mut self) {
        self.anchor = 0;
        self.caret = self.text.len();
    }

    /// Put the caret at the cluster boundary nearest at or before offset, as a click
    /// does, extending the selection from its anchor when extend is set.
    pub(crate) fn place(&mut self, offset: usize, extend: bool) {
        let offset = self.boundary_at_or_before(offset);
        self.caret = offset;
        if !extend {
            self.anchor = offset;
        }
    }

    /// Select the word, or the run of separators, the cluster at offset belongs to,
    /// as a double-click does. At the text's end it is the last cluster's run.
    pub(crate) fn select_word_at(&mut self, offset: usize) {
        let offset = self.boundary_at_or_before(offset);
        let probe = if offset == self.text.len() {
            grapheme::prev_boundary(&self.text, offset)
        } else {
            offset
        };
        let Some(word) = self.cluster_is_word(probe) else {
            return;
        };
        let mut start = probe;
        while start > 0 {
            let before = grapheme::prev_boundary(&self.text, start);
            if self.cluster_is_word(before) != Some(word) {
                break;
            }
            start = before;
        }
        let mut end = probe;
        while end < self.text.len() && self.cluster_is_word(end) == Some(word) {
            end = self.next_boundary(end);
        }
        self.anchor = start;
        self.caret = end;
    }

    fn delete_selection(&mut self) -> bool {
        let Some((start, end)) = self.selection() else {
            return false;
        };
        self.text.replace_range(start..end, "");
        self.caret = start;
        self.anchor = start;
        true
    }

    fn delete_back_to(&mut self, to: usize) -> bool {
        if to == self.caret {
            return false;
        }
        self.text.replace_range(to..self.caret, "");
        self.caret = to;
        self.anchor = to;
        true
    }

    fn delete_forward_to(&mut self, to: usize) -> bool {
        if to == self.caret {
            return false;
        }
        self.text.replace_range(self.caret..to, "");
        true
    }

    fn next_boundary(&self, at: usize) -> usize {
        if at >= self.text.len() {
            return self.text.len();
        }
        grapheme::next_boundary(&self.text, at)
    }

    /// The last cluster boundary at or before offset, clamped into the text.
    fn boundary_at_or_before(&self, offset: usize) -> usize {
        if offset >= self.text.len() {
            return self.text.len();
        }
        grapheme::graphemes(&self.text)
            .map(|(at, _)| at)
            .take_while(|&at| at <= offset)
            .last()
            .unwrap_or(0)
    }

    /// Whether the cluster starting at at is part of a word, or None past the end.
    fn cluster_is_word(&self, at: usize) -> Option<bool> {
        self.text[at..].chars().next().map(grapheme::is_word_char)
    }

    /// The end of the word after at, past any separators before it.
    fn next_word(&self, at: usize) -> usize {
        let mut in_word = false;
        for (off, cluster) in grapheme::graphemes(&self.text).filter(|&(off, _)| off >= at) {
            let word = cluster.chars().next().is_some_and(grapheme::is_word_char);
            if in_word && !word {
                return off;
            }
            in_word |= word;
        }
        self.text.len()
    }

    /// The start of the word before at, past any separators after it.
    fn prev_word(&self, at: usize) -> usize {
        let mut start = at;
        let mut in_word = false;
        let mut pos = at;
        while pos > 0 {
            let before = grapheme::prev_boundary(&self.text, pos);
            let word = self.cluster_is_word(before) == Some(true);
            if in_word && !word {
                return start;
            }
            if word {
                in_word = true;
                start = before;
            }
            pos = before;
        }
        if in_word { start } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use crate::field::*;

    /// A field holding text with the caret at its end and nothing selected.
    fn at_end(text: &str) -> TextField {
        let mut f = TextField::selected(text);
        f.end(false);
        f
    }

    #[test]
    fn a_selected_field_is_replaced_by_typing_and_kept_by_an_arrow() {
        let mut f = TextField::selected("draft");
        assert_eq!(f.selection(), Some((0, 5)));
        assert!(f.insert("x"));
        assert_eq!((f.text(), f.caret(), f.selection()), ("x", 1, None));

        let mut f = TextField::selected("draft");
        f.left(false);
        assert_eq!(
            (f.caret(), f.selection()),
            (0, None),
            "left collapses to the start"
        );
        let mut f = TextField::selected("draft");
        f.right(false);
        assert_eq!(
            (f.caret(), f.selection()),
            (5, None),
            "right collapses to the end"
        );
        let mut f = TextField::selected("draft");
        assert!(f.backspace());
        assert_eq!(f.text(), "", "backspace clears a selection whole");
    }

    #[test]
    fn edits_land_at_the_caret_mid_text() {
        let mut f = at_end("draft");
        f.left(false);
        f.left(false);
        f.insert("_");
        assert_eq!((f.text(), f.caret()), ("dra_ft", 4));
        f.backspace();
        f.delete();
        assert_eq!((f.text(), f.caret()), ("drat", 3));
        f.home(false);
        f.delete();
        assert_eq!(f.text(), "rat");
        f.end(false);
        assert!(!f.delete(), "nothing after the end to delete");
        f.home(false);
        assert!(!f.backspace(), "nothing before the start to delete");
    }

    #[test]
    fn steps_and_deletes_never_split_a_cluster() {
        // e + combining acute, a flag (two regional indicators), and a ZWJ family.
        let text = "e\u{301}\u{1f1f3}\u{1f1f4}\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}";
        let mut f = at_end(text);
        f.left(false);
        assert_eq!(
            &f.text()[f.caret()..],
            "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}"
        );
        f.backspace();
        assert_eq!(
            f.text(),
            "e\u{301}\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}"
        );
        f.home(false);
        f.delete();
        assert_eq!(f.text(), "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}");
        f.right(false);
        assert_eq!(f.caret(), f.text().len(), "the family is one step");
        // A click inside a cluster lands on its start.
        f.place(3, false);
        assert_eq!(f.caret(), 0);
    }

    #[test]
    fn shift_steps_grow_a_selection_from_its_anchor() {
        let mut f = at_end("one two");
        f.word_left(true);
        assert_eq!(f.selection(), Some((4, 7)));
        assert_eq!(f.selected_text(), Some("two"));
        f.left(true);
        assert_eq!(f.selection(), Some((3, 7)));
        f.home(true);
        assert_eq!(f.selection(), Some((0, 7)));
        f.end(true);
        assert_eq!(f.selection(), None, "back at the anchor selects nothing");
    }

    #[test]
    fn word_motion_skips_separators_then_the_word() {
        let mut f = at_end("meeting notes - 2026");
        f.home(false);
        f.word_right(false);
        assert_eq!(f.caret(), 7);
        f.word_right(false);
        assert_eq!(f.caret(), 13);
        f.word_right(false);
        assert_eq!(f.caret(), 20, "the dash is skipped with the spaces");
        f.word_left(false);
        assert_eq!(f.caret(), 16);
        f.word_left(false);
        assert_eq!(f.caret(), 8);
    }

    #[test]
    fn word_deletes_take_a_word_and_the_separators_beside_it() {
        let mut f = at_end("meeting notes  ");
        assert!(f.delete_word_back());
        assert_eq!(f.text(), "meeting ");
        f.home(false);
        assert!(f.delete_word_forward());
        assert_eq!(f.text(), " ");
    }

    #[test]
    fn a_double_click_selects_the_word_or_the_separators_under_it() {
        let mut f = at_end("one  two");
        f.select_word_at(1);
        assert_eq!(f.selected_text(), Some("one"));
        f.select_word_at(4);
        assert_eq!(f.selected_text(), Some("  "));
        f.select_word_at(8);
        assert_eq!(
            f.selected_text(),
            Some("two"),
            "past the end takes the last word"
        );
        let mut empty = at_end("");
        empty.select_word_at(0);
        assert_eq!(empty.selection(), None);
    }

    #[test]
    fn a_paste_drops_control_characters_and_stops_at_the_cap() {
        let mut f = at_end("");
        f.insert("a\nb\tc\u{7f}");
        assert_eq!(f.text(), "abc");
        // Fill to one byte short of the cap, then paste a two-byte character: it
        // does not fit, and is left out whole.
        let mut f = at_end(&"x".repeat(MAX_FIELD_BYTES - 1));
        assert!(!f.insert("é"));
        assert_eq!(f.text().len(), MAX_FIELD_BYTES - 1);
        assert!(f.insert("y"));
        assert_eq!(f.text().len(), MAX_FIELD_BYTES);
        assert!(!f.insert("z"), "a full field takes nothing more");
        // A prefill longer than the cap is cut on a character boundary.
        let f = TextField::selected(&"é".repeat(200));
        assert_eq!(f.text().len(), MAX_FIELD_BYTES - 1);
    }

    #[test]
    fn typing_over_a_selection_in_a_full_field_fits() {
        let mut f = at_end(&"x".repeat(MAX_FIELD_BYTES));
        f.left(true);
        assert!(f.insert("y"), "the selected byte makes room");
        assert!(f.text().ends_with('y'));
    }
}
