//! Which list items are open above a line, and so what an item there nests in.

use crate::markdown::LIST_INDENT_SPACES;

/// The column an item whose marker starts at column counts as being at: the margin,
/// for one too near it to be nested.
pub fn item_column(column: usize) -> usize {
    if column < LIST_INDENT_SPACES {
        0
    } else {
        column
    }
}

/// Whether a line starting at column is nested in an item whose marker starts at
/// item.
pub fn nests_under(column: usize, item: usize) -> bool {
    column >= item_column(item) + LIST_INDENT_SPACES
}

/// The list items open at a line, one bit for each column an item's marker is at. An
/// item nests in the closest one it is indented past, however far, and closes the
/// rest. Bit 0 is set whenever a list is open.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct OpenItems(u32);

impl OpenItems {
    /// The deepest column told apart, which bounds the set. Items past it are
    /// siblings.
    const LAST_COLUMN: usize = u32::BITS as usize - 1;

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn clear(&mut self) {
        self.0 = 0;
    }

    /// Open the item whose marker starts at column. False for an indented one with
    /// no list to be in, which is no item.
    pub fn open(&mut self, column: usize) -> bool {
        let parents = self.containing(column);
        let column = item_column(column).min(Self::LAST_COLUMN);
        if parents.is_empty() && column > 0 {
            return false;
        }
        self.0 = parents.0 | 1 << column;
        true
    }

    /// The open items a line whose text starts at column is inside of.
    pub fn containing(self, column: usize) -> Self {
        let end = (column.min(Self::LAST_COLUMN) + 1).saturating_sub(LIST_INDENT_SPACES);
        Self(self.0 & ((1 << end) - 1))
    }

    /// The nesting depth of the innermost item, 0 for one at the top level.
    pub fn depth(self) -> Option<usize> {
        self.len().checked_sub(1)
    }

    /// The column a line has to reach to be inside the innermost item.
    pub fn text_column(self) -> Option<usize> {
        Some(self.column_at(self.depth()?)? + LIST_INDENT_SPACES)
    }

    /// The column an item moves to from column to nest one level deeper: under the
    /// item above it, lined up with what is already nested there. None with nothing
    /// to nest under.
    pub fn deeper(self, column: usize) -> Option<usize> {
        let depth = self.containing(column).len();
        let above = self.column_at(depth)?;
        let target = self
            .column_at(depth + 1)
            .unwrap_or(above + LIST_INDENT_SPACES);
        (self.containing(target).len() > depth).then_some(target)
    }

    /// The column an item moves to from column to leave the item it is in: beside
    /// that one. None for one at the margin.
    pub fn shallower(self, column: usize) -> Option<usize> {
        let parents = self.containing(column);
        match parents.depth() {
            Some(depth) => parents.column_at(depth),
            None => (column > 0).then_some(0),
        }
    }

    fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// The column of the open item at a nesting depth.
    fn column_at(self, depth: usize) -> Option<usize> {
        let bits = (0..depth).fold(self.0, |bits, _| bits & bits.wrapping_sub(1));
        (bits != 0).then_some(bits.trailing_zeros() as usize)
    }
}

#[cfg(test)]
mod tests {
    use crate::nesting::*;

    /// The depth each item gets, opened in turn at columns; None for no item.
    fn depths(columns: &[usize]) -> Vec<Option<usize>> {
        let mut items = OpenItems::default();
        columns
            .iter()
            .map(|&column| items.open(column).then(|| items.depth()).flatten())
            .collect()
    }

    fn opened(columns: &[usize]) -> OpenItems {
        let mut items = OpenItems::default();
        for &column in columns {
            assert!(items.open(column), "{column} in {columns:?}");
        }
        items
    }

    #[test]
    fn an_item_nests_in_the_closest_one_two_columns_left_of_it() {
        for (columns, expected) in [
            (&[0, 2, 4, 2, 0][..], &[0, 1, 2, 1, 0][..]),
            (&[0, 4, 4, 8, 4, 0], &[0, 1, 1, 2, 1, 0]),
            (&[0, 3, 6, 3], &[0, 1, 2, 1]),
            // However far in, it is one level down.
            (&[0, 9, 11, 9], &[0, 1, 2, 1]),
            // One column is no nesting, at the margin or below it.
            (&[0, 1, 0, 3, 4], &[0, 0, 0, 1, 1]),
            // Left of its siblings but still inside their parent.
            (&[0, 4, 2, 6], &[0, 1, 1, 2]),
            (&[1, 2], &[0, 1]),
        ] {
            let expected: Vec<_> = expected.iter().copied().map(Some).collect();
            assert_eq!(depths(columns), expected, "{columns:?}");
        }
    }

    #[test]
    fn what_nests_under_an_item_is_what_opens_inside_it() {
        for item in 0..8 {
            for column in 0..12 {
                let mut items = opened(&[0]);
                items.open(item);
                let depth = items.depth();
                items.open(column);
                let inside = items.depth() > depth;
                assert_eq!(nests_under(column, item), inside, "{column} under {item}");
            }
        }
    }

    #[test]
    fn an_indented_item_with_no_list_open_is_no_item() {
        assert_eq!(depths(&[2, 4, 0, 2]), [None, None, Some(0), Some(1)]);
    }

    #[test]
    fn items_past_the_last_column_are_siblings() {
        let mut columns: Vec<usize> = (0..=30).step_by(2).collect();
        columns.extend([32, 34, 500, usize::MAX, 30, 0]);
        let depths = depths(&columns);
        assert_eq!(depths[15], Some(15), "column 30 is told apart");
        assert_eq!(depths[16..], [15, 15, 15, 15, 15, 0].map(Some));
    }

    #[test]
    fn nesting_deeper_goes_under_the_item_above_and_no_further() {
        assert_eq!(opened(&[0]).deeper(0), Some(2));
        assert_eq!(opened(&[0]).deeper(2), None, "nothing beside it to nest in");
        assert_eq!(opened(&[0, 4]).deeper(4), Some(6));
        assert_eq!(
            opened(&[0, 4]).deeper(0),
            Some(4),
            "in line with its new siblings"
        );
        assert_eq!(opened(&[0, 4]).deeper(2), Some(6), "nested in the one at 4");
        assert_eq!(OpenItems::default().deeper(0), None);
        let full: Vec<usize> = (0..=30).step_by(2).collect();
        assert_eq!(opened(&full).deeper(30), None, "no column left to nest at");
    }

    #[test]
    fn nesting_shallower_goes_beside_the_parent() {
        assert_eq!(opened(&[0, 4, 8]).shallower(8), Some(4));
        assert_eq!(opened(&[0, 4, 8]).shallower(4), Some(0));
        assert_eq!(opened(&[0, 4]).shallower(0), None);
        assert_eq!(
            opened(&[0]).shallower(1),
            Some(0),
            "a stray column goes too"
        );
        assert_eq!(OpenItems::default().shallower(4), Some(0));
    }
}
