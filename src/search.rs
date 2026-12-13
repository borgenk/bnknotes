//! Search across a vault: the scan behind the palette's Ctrl+Shift+F, and what the
//! frame thread knows of a search the search lane runs. Matching folds ASCII
//! letters only, so a hit's offset still points at the text it matched.

use std::path::{Path, PathBuf};

/// Cap on collected hits. A short query against a big vault would otherwise build a
/// row per matching line of a common word, which is neither navigable nor worth the
/// memory; collection stops here and the palette says the count is a floor.
pub const MAX_HITS: usize = 2000;

/// Shortest query that scans. A single character matches most of a vault, so the
/// rows would be noise and the scan pure waste; the palette shows nothing until the
/// query says something.
pub const MIN_QUERY: usize = 2;

/// One matching line: the note it is in, where its first match starts, and the line
/// itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub path: PathBuf,
    /// Byte offset of the line's first match, for the caret to land on.
    pub offset: usize,
    /// The line, counting from 1, as an editor numbers lines.
    pub line: usize,
    /// The heading level of the line the match is on, 1 to 6, or None when it is
    /// not a heading.
    pub heading: Option<u8>,
    /// The line's text, whitespace-trimmed, for the row to show.
    pub text: String,
}

/// What one note's scan found: whether the query is in it, and whether a matching
/// line fell past the room for hits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scanned {
    pub matched: bool,
    pub capped: bool,
}

/// Append text's matching lines for query to hits, at most room of them.
///
/// One hit per line, not per occurrence: a line holding the query twice ("ckeditor"
/// and "rich-text-editor" both matching "editor") would otherwise be two rows reading
/// exactly alike, since a row shows the line. The hit points at the line's first
/// match, and the scan resumes on the next line.
///
/// With no room left the scan stops at the first match, which is all it takes to
/// know the note matched: the notes a query matched are what a longer query reads,
/// so a capped scan still names every one.
pub fn scan(path: &Path, text: &str, query: &str, hits: &mut Vec<Hit>, room: usize) -> Scanned {
    let (hay, needle) = (text.as_bytes(), query.as_bytes());
    let mut found = Scanned::default();
    if needle.is_empty() || hay.len() < needle.len() {
        return found;
    }
    let (mut at, mut recorded) = (0, 0);
    while at + needle.len() <= hay.len() {
        if !hay[at..at + needle.len()].eq_ignore_ascii_case(needle) {
            at += 1;
            continue;
        }
        found.matched = true;
        if recorded == room {
            found.capped = true;
            return found;
        }
        let (line, start, end) = line_at(hay, at);
        // Classify the raw line the way the editor does, so a match on a heading line
        // reads as a heading here exactly when it renders as one there (an indented
        // hash is not a heading to either).
        let raw = String::from_utf8_lossy(&hay[start..end]);
        let heading = match crate::markdown::classify(&raw).0 {
            crate::markdown::LineStyle::Heading(level) => Some(level),
            _ => None,
        };
        hits.push(Hit {
            path: path.to_path_buf(),
            offset: at,
            line,
            heading,
            text: raw.trim().to_string(),
        });
        recorded += 1;
        // On to the next line: this one has its row.
        at = end + 1;
    }
    found
}

/// The 1-based line holding at, and that line's byte range without its newline.
fn line_at(hay: &[u8], at: usize) -> (usize, usize, usize) {
    let line = 1 + hay[..at].iter().filter(|&&b| b == b'\n').count();
    let start = hay[..at]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1);
    let end = hay[at..]
        .iter()
        .position(|&b| b == b'\n')
        .map_or(hay.len(), |i| at + i);
    (line, start, end)
}

/// A hit's note relative to root, for a row that names the note rather than the
/// machine it is on. Falls back to the whole path when it is somehow outside.
pub fn relative<'a>(path: &'a Path, root: &Path) -> &'a Path {
    path.strip_prefix(root).unwrap_or(path)
}

/// How much of the vault a search's notes are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cover {
    #[default]
    Vault,
    /// The vault's first walk was still reading folders when the query went out.
    ReadSoFar,
    /// The index stopped at its folder, note or depth limit.
    Limits,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Scanning,
    Done,
}

/// What the frame thread knows of the search in the palette: the hits that have
/// arrived, ranked, and how far the scan has come through the notes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Results {
    pub hits: Vec<Hit>,
    pub scanned: usize,
    pub of: usize,
    /// A matching line fell past MAX_HITS, so the rows are not every line.
    pub capped: bool,
    pub cover: Cover,
    pub state: State,
}

impl Results {
    /// A search of of notes that cover the vault as cover says, before any answer.
    pub fn scanning(of: usize, cover: Cover) -> Self {
        Self {
            of,
            cover,
            ..Self::default()
        }
    }

    /// Add hit after the hits of its rank and return where it went. A heading match
    /// ranks above a body match and a shallower heading above a deeper one; hits of
    /// one rank stay in the order they arrived, which is the scan's order.
    pub fn insert(&mut self, hit: Hit) -> usize {
        let rank = |h: &Hit| h.heading.unwrap_or(u8::MAX);
        let at = self.hits.partition_point(|h| rank(h) <= rank(&hit));
        self.hits.insert(at, hit);
        at
    }

    /// The field's corner text: how far a running scan has come, how many lines
    /// matched, whether the cap stopped the count, and whether the notes searched
    /// are less than the vault. A query too short or with no hits says so.
    pub fn note(&self, query: &str) -> String {
        if query.chars().count() < MIN_QUERY {
            return format!("type {MIN_QUERY} characters");
        }
        let (scanned, of) = (grouped(self.scanned), notes(self.of));
        if self.state == State::Scanning {
            return match self.cover {
                Cover::ReadSoFar => format!("searching, {scanned} of the {of} read so far"),
                Cover::Vault | Cover::Limits => format!("searching, {scanned} of {of}"),
            };
        }
        let lines = match (self.hits.len(), self.capped) {
            (1, false) => "1 line".to_string(),
            (n, false) => format!("{} lines", grouped(n)),
            (n, true) => format!("first {} lines", grouped(n)),
        };
        match (self.cover, self.hits.is_empty(), self.of) {
            (Cover::Vault, true, _) => "no matches".to_string(),
            (Cover::Vault, false, _) => lines,
            (Cover::ReadSoFar, true, 0) => "no notes read so far".to_string(),
            (Cover::ReadSoFar, true, _) => format!("no matches in the {of} read so far"),
            (Cover::ReadSoFar, false, _) => format!("{lines} in the {of} read so far"),
            (Cover::Limits, true, 0) => "no notes within the search limits".to_string(),
            (Cover::Limits, true, 1) => "no matches in the first note".to_string(),
            (Cover::Limits, true, _) => format!("no matches in the first {of}"),
            (Cover::Limits, false, 1) => format!("first note, {lines}"),
            (Cover::Limits, false, _) => format!("first {of}, {lines}"),
        }
    }
}

/// A count of notes, "1 note" or "12,400 notes".
fn notes(n: usize) -> String {
    match n {
        1 => "1 note".to_string(),
        n => format!("{} notes", grouped(n)),
    }
}

/// n with its thousands set apart by commas.
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::search::*;

    /// Every hit of query in text, as "line: text", with no cap.
    fn rows(text: &str, query: &str) -> Vec<String> {
        let mut hits = Vec::new();
        scan(Path::new("a.md"), text, query, &mut hits, MAX_HITS);
        hits.iter()
            .map(|h| format!("{}: {}", h.line, h.text))
            .collect()
    }

    fn hit(heading: Option<u8>, text: &str) -> Hit {
        Hit {
            path: PathBuf::from("a.md"),
            offset: 0,
            line: 1,
            heading,
            text: text.into(),
        }
    }

    #[test]
    fn a_query_finds_its_matches_with_the_line_they_are_on() {
        assert_eq!(
            rows("alpha beta\ngamma delta\nbeta again\n", "beta"),
            ["1: alpha beta", "3: beta again"]
        );
    }

    #[test]
    fn a_hits_offset_points_at_the_text_it_matched() {
        // The offset is what the caret lands on, so it has to index the match itself.
        let text = "alpha beta\ngamma\n";
        let mut hits = Vec::new();
        scan(Path::new("a.md"), text, "gamma", &mut hits, MAX_HITS);
        let at = hits[0].offset;
        assert_eq!(&text[at..at + 5], "gamma");
    }

    #[test]
    fn an_offset_is_a_byte_index_past_a_multibyte_character() {
        // A char count would place the caret short of the match.
        let text = "æøå hello\nworld\n";
        let mut hits = Vec::new();
        scan(Path::new("a.md"), text, "hello", &mut hits, MAX_HITS);
        let at = hits[0].offset;
        assert_eq!(&text[at..at + 5], "hello");
    }

    #[test]
    fn the_search_is_case_insensitive_either_way() {
        for query in ["beta", "BETA", "alpha", "ALPHA"] {
            assert_eq!(rows("Alpha BETA\n", query), ["1: Alpha BETA"], "{query}");
        }
    }

    #[test]
    fn a_non_ascii_letter_matches_only_itself() {
        // The fold is ASCII-only, so an accented letter is not its plain twin.
        assert_eq!(rows("Ærlig\n", "Ærlig"), ["1: Ærlig"]);
        assert!(rows("Ærlig\n", "aerlig").is_empty());
    }

    #[test]
    fn a_line_matched_twice_is_one_row_pointing_at_its_first_match() {
        // A row shows the line, so a second row for the same line would read exactly
        // like the first. The offset takes the caret to the first match on it.
        let mut hits = Vec::new();
        scan(
            Path::new("a.md"),
            "ckeditor and rich-text-editor\nplain\n",
            "editor",
            &mut hits,
            MAX_HITS,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].line, hits[0].offset), (1, 2));
    }

    #[test]
    fn every_matching_line_of_a_note_gets_its_own_row() {
        assert_eq!(
            rows("target one\nno\ntarget two\n", "target"),
            ["1: target one", "3: target two"]
        );
    }

    #[test]
    fn an_overlapping_match_does_not_double_count_a_line() {
        assert_eq!(rows("aaaa\n", "aa"), ["1: aaaa"]);
    }

    #[test]
    fn a_rows_text_is_the_matched_line_trimmed() {
        assert_eq!(
            rows("    indented target here   \n", "target"),
            ["1: indented target here"]
        );
    }

    #[test]
    fn a_match_on_the_last_line_without_a_newline_still_reads() {
        assert_eq!(rows("first\nlast target", "target"), ["2: last target"]);
    }

    #[test]
    fn a_heading_line_is_classified_as_the_editor_draws_it() {
        let mut hits = Vec::new();
        let text = "# Gamma\n  # gamma indented\n### deep gamma\n";
        scan(Path::new("a.md"), text, "gamma", &mut hits, MAX_HITS);
        let levels: Vec<_> = hits.iter().map(|h| h.heading).collect();
        assert_eq!(levels, [Some(1), None, Some(3)]);
    }

    #[test]
    fn past_its_room_a_scan_says_the_note_matched_and_was_capped() {
        let mut hits = Vec::new();
        let found = scan(Path::new("a.md"), "aa\naa\naa\n", "aa", &mut hits, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(
            found,
            Scanned {
                matched: true,
                capped: true
            }
        );
        // With no room at all the note still reads as matched.
        let found = scan(Path::new("a.md"), "x aa\n", "aa", &mut hits, 0);
        assert_eq!(hits.len(), 2);
        assert!(found.matched && found.capped);
        // Room for exactly every line is not capped.
        let mut hits = Vec::new();
        let found = scan(Path::new("a.md"), "aa\naa\n", "aa", &mut hits, 2);
        assert!(found.matched && !found.capped);
    }

    #[test]
    fn a_heading_match_ranks_above_a_body_match_and_a_shallower_above_a_deeper() {
        let mut results = Results::default();
        for h in [
            hit(None, "body one"),
            hit(Some(2), "sub"),
            hit(None, "body two"),
            hit(Some(1), "top"),
            hit(Some(2), "sub two"),
        ] {
            results.insert(h);
        }
        let order: Vec<_> = results.hits.iter().map(|h| h.text.as_str()).collect();
        assert_eq!(order, ["top", "sub", "sub two", "body one", "body two"]);
    }

    #[test]
    fn insert_says_where_the_hit_went() {
        let mut results = Results::default();
        assert_eq!(results.insert(hit(None, "body")), 0);
        assert_eq!(results.insert(hit(Some(1), "head")), 0);
        assert_eq!(results.insert(hit(None, "body two")), 2);
    }

    fn done(n: usize, capped: bool, cover: Cover, of: usize) -> Results {
        let mut results = Results {
            capped,
            cover,
            of,
            scanned: of,
            state: State::Done,
            ..Results::default()
        };
        for _ in 0..n {
            results.insert(hit(None, "x"));
        }
        results
    }

    #[test]
    fn the_search_note_counts_the_matching_lines() {
        // A row is a line, so the count is lines: calling them matches would overcount
        // a line the query hits twice.
        assert_eq!(done(1, false, Cover::Vault, 9).note("gamma"), "1 line");
        assert_eq!(done(64, false, Cover::Vault, 9).note("gamma"), "64 lines");
        assert_eq!(done(0, false, Cover::Vault, 9).note("gamma"), "no matches");
    }

    #[test]
    fn the_search_note_says_when_the_cap_cut_the_answer_short() {
        assert_eq!(
            done(2000, true, Cover::Vault, 9).note("the"),
            "first 2,000 lines"
        );
    }

    #[test]
    fn the_search_note_says_when_the_index_stopped_short_of_the_vault() {
        // Notes past the index's limits were never scanned, so neither a count nor
        // "no matches" may read as the answer for the whole vault.
        let cut = |n, capped| done(n, capped, Cover::Limits, 500_000);
        assert_eq!(
            cut(12, false).note("gamma"),
            "first 500,000 notes, 12 lines"
        );
        assert_eq!(cut(1, false).note("gamma"), "first 500,000 notes, 1 line");
        assert_eq!(
            cut(2000, true).note("the"),
            "first 500,000 notes, first 2,000 lines"
        );
        assert_eq!(
            cut(0, false).note("gamma"),
            "no matches in the first 500,000 notes"
        );
        // An index can spend its folder limit on a tree with one note or none, as a
        // filesystem root does.
        let few = |of, n| done(n, false, Cover::Limits, of);
        assert_eq!(few(0, 0).note("gamma"), "no notes within the search limits");
        assert_eq!(few(1, 0).note("gamma"), "no matches in the first note");
        assert_eq!(few(1, 3).note("gamma"), "first note, 3 lines");
    }

    #[test]
    fn the_search_note_says_how_far_a_running_scan_has_come() {
        let mut results = Results::scanning(100_001, Cover::Vault);
        results.scanned = 12_400;
        assert_eq!(results.note("gamma"), "searching, 12,400 of 100,001 notes");
        let mut results = Results::scanning(31_000, Cover::ReadSoFar);
        results.scanned = 900;
        assert_eq!(
            results.note("gamma"),
            "searching, 900 of the 31,000 notes read so far"
        );
    }

    #[test]
    fn the_search_note_tells_a_short_query_what_it_is_waiting_for() {
        // An empty panel cannot say the difference between "nothing matched" and
        // "not scanning yet" on its own.
        let results = done(0, false, Cover::Vault, 9);
        assert_eq!(results.note("g"), "type 2 characters");
        assert_eq!(results.note(""), "type 2 characters");
        assert_eq!(Results::default().note("é"), "type 2 characters");
    }

    #[test]
    fn digits_group_in_threes() {
        let cases = [
            (0, "0"),
            (999, "999"),
            (1_000, "1,000"),
            (12_400, "12,400"),
            (100_001, "100,001"),
            (1_234_567, "1,234,567"),
        ];
        for (n, text) in cases {
            assert_eq!(grouped(n), text);
        }
    }
}
