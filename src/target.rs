//! What a clicked link opens: a note in a tab, or a URL handed to the desktop. A
//! pure function of the destination and the note it is written in, so the pointer
//! can ask on every move. Whether the file is there shows when it is opened.

use std::path::{Component, Path, PathBuf};

use crate::markdown::{self, InlineScratch, SpanKind};
use crate::platform::browser;
use crate::tree;

/// What following a link does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// Hand this URL to the desktop's opener.
    Url(String),
    /// Open the note at path, at the heading the link names if it names one.
    Note {
        path: PathBuf,
        heading: Option<String>,
    },
}

impl Target {
    /// Whether a link showing text is honest about this target: a web address in the
    /// text is the one that opens. A note is at no web address.
    pub(crate) fn agrees_with(&self, text: &str) -> bool {
        match self {
            Target::Url(url) => browser::text_agrees(text, url),
            Target::Note { .. } => browser::text_agrees(text, ""),
        }
    }
}

/// What dest opens when a link in the note at from is followed, or None for a
/// destination the editor does not open. A path is read against the note's folder.
pub(crate) fn resolve(dest: &str, from: Option<&Path>) -> Option<Target> {
    if browser::can_open(dest) {
        return Some(Target::Url(dest.to_string()));
    }
    if has_scheme(dest) || dest.starts_with("//") {
        return None;
    }
    let from = from?;
    let (file, fragment) = match dest.split_once('#') {
        Some((file, fragment)) => (file, Some(fragment)),
        None => (dest, None),
    };
    let heading = fragment.map(decoded).filter(|name| !name.is_empty());
    if heading.as_deref().is_some_and(browser::hides_a_character) {
        return None;
    }
    if file.is_empty() {
        return heading.is_some().then(|| Target::Note {
            path: from.to_path_buf(),
            heading,
        });
    }
    let file = decoded(file);
    if browser::hides_a_character(&file) {
        return None;
    }
    let path = flattened(&from.parent()?.join(file));
    if tree::is_markdown(&path) {
        return Some(Target::Note { path, heading });
    }
    let mut url = browser::file_url(&path)?;
    if let Some(fragment) = fragment {
        url.push('#');
        url.push_str(fragment);
    }
    browser::can_open(&url).then_some(Target::Url(url))
}

/// Whether line, a heading's source, is the heading a link calls name. Both are
/// compared the way an anchor is made from the text a heading draws, so its text
/// and its anchor match. A name with nothing to compare is no heading's.
pub(crate) fn names_heading(name: &str, line: &str) -> bool {
    let (_, marker) = markdown::classify(line);
    let text = line[marker..].trim_end().trim_end_matches('#');
    let mut spans = Vec::new();
    markdown::inline_spans_append(text, &mut InlineScratch::default(), &mut spans);
    let drawn: String = spans
        .iter()
        .filter(|span| span.kind != SpanKind::Marker)
        .map(|span| &text[span.start..span.end])
        .collect();
    anchor(name).next().is_some() && anchor(name).eq(anchor(&drawn))
}

/// The anchor of a heading's text: letters and digits in lowercase, hyphens and
/// underscores, a hyphen for each space, and no other punctuation.
fn anchor(text: &str) -> impl Iterator<Item = char> + '_ {
    text.trim()
        .chars()
        .filter(|&c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
        .map(|c| if c == ' ' { '-' } else { c })
        .flat_map(char::to_lowercase)
}

/// Whether dest starts with a URL scheme, so it is no path. A file name holding a
/// colon is written with ./ in front.
fn has_scheme(dest: &str) -> bool {
    dest.split_once(':').is_some_and(|(scheme, _)| {
        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    })
}

/// text with its percent escapes decoded, or as written when it holds a percent
/// sign that is no escape or one that decodes to bytes that are not UTF-8.
fn decoded(text: &str) -> String {
    browser::percent_decoded(text)
        .collect::<Option<Vec<u8>>>()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_else(|| text.to_string())
}

/// path with its . and .. parts worked out by name, so a note has one path however
/// a link reaches it and the tab already holding it is found.
fn flattened(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            part => out.push(part),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::target::*;

    const FROM: &str = "/home/user/notes/specs/links.md";

    fn note(path: &str, heading: Option<&str>) -> Option<Target> {
        Some(Target::Note {
            path: PathBuf::from(path),
            heading: heading.map(str::to_string),
        })
    }

    #[test]
    fn a_path_to_a_note_resolves_against_the_folder_of_the_note_it_is_in() {
        for (dest, path, heading) in [
            ("tabs.md", "/home/user/notes/specs/tabs.md", None),
            ("./tabs.md", "/home/user/notes/specs/tabs.md", None),
            ("../plans/a.md", "/home/user/notes/plans/a.md", None),
            ("../specs/./tabs.md", "/home/user/notes/specs/tabs.md", None),
            ("../../../../../up.md", "/up.md", None),
            ("/srv/shared/a.MD", "/srv/shared/a.MD", None),
            ("my%20day.md", "/home/user/notes/specs/my day.md", None),
            ("my day.md", "/home/user/notes/specs/my day.md", None),
            ("100%.md", "/home/user/notes/specs/100%.md", None),
            ("./a: b.md", "/home/user/notes/specs/a: b.md", None),
            (
                "tabs.md#the-strip",
                "/home/user/notes/specs/tabs.md",
                Some("the-strip"),
            ),
            (
                "tabs.md#The%20strip",
                "/home/user/notes/specs/tabs.md",
                Some("The strip"),
            ),
            ("tabs.md#", "/home/user/notes/specs/tabs.md", None),
            ("#cases", FROM, Some("cases")),
        ] {
            assert_eq!(
                resolve(dest, Some(Path::new(FROM))),
                note(path, heading),
                "{dest:?}"
            );
        }
    }

    #[test]
    fn a_path_to_any_other_file_goes_to_the_desktop_as_a_file_url() {
        for (dest, url) in [
            ("report.pdf", "file:///home/user/notes/specs/report.pdf"),
            (
                "../my files/a 100%.pdf#page=3",
                "file:///home/user/notes/my%20files/a%20100%25.pdf#page=3",
            ),
            ("https://example.com/a.md", "https://example.com/a.md"),
        ] {
            assert_eq!(
                resolve(dest, Some(Path::new(FROM))),
                Some(Target::Url(url.to_string())),
                "{dest:?}"
            );
        }
    }

    #[test]
    fn a_destination_that_is_no_path_or_hides_a_character_opens_nothing() {
        for dest in [
            "javascript:alert(1)",
            "ftp://example.com/a.md",
            "//example.com/a.md",
            "#",
            "a\u{202E}dm.exe",
            "a%E2%80%AEfdp.md",
            "tabs.md#a\u{202E}b",
            "a%0A.md",
            "a\\b.pdf",
        ] {
            assert_eq!(resolve(dest, Some(Path::new(FROM))), None, "{dest:?}");
        }
        // A buffer with no file has no folder to read a path against.
        assert_eq!(resolve("tabs.md", None), None);
    }

    #[test]
    fn a_heading_answers_to_its_text_and_to_its_anchor() {
        for (name, line) in [
            ("the-measurement-caveat", "## The measurement caveat"),
            ("The measurement caveat", "## The measurement caveat"),
            ("conformance--acceptance", "## Conformance & acceptance"),
            ("whats-new", "# What's `new`?"),
            ("usage", "## Usage ##"),
            ("blåbær-på-tur", "### Blåbær på tur"),
            ("see-the-docs", "## See [the docs](docs.md)"),
            ("the-real-one", "## The _real_ one"),
            (
                "100---2024-01-01",
                "## [1.0.0](https://example.com/1) - 2024-01-01",
            ),
        ] {
            assert!(names_heading(name, line), "{name:?} is {line:?}");
        }
        assert!(!names_heading("usage", "## Usage notes"));
        assert!(!names_heading("usage-notes", "## Usage"));
        // A name that comes to nothing is no heading's.
        assert!(!names_heading("!!!", "## "));
        assert!(!names_heading("!!!", "## ???"));
    }
}
