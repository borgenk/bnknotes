//! Which of the crate's modules a source file names, for the tests that keep each
//! layer from reaching above itself.

use std::path::{Path, PathBuf};

/// Every place under dir, subfolders included, that names a module of this crate
/// outside allowed, as "file:line: module".
pub(crate) fn offenders(dir: &str, allowed: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    let mut folders = vec![PathBuf::from(dir)];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("read a source folder") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let source = std::fs::read_to_string(&path).expect("read a source file");
                let name = path.strip_prefix(dir).unwrap_or(Path::new("")).display();
                found.extend(
                    named_modules(&source)
                        .into_iter()
                        .filter(|(_, module)| !allowed.contains(&module.as_str()))
                        .map(|(line, module)| format!("{name}:{line}: {module}")),
                );
            }
        }
    }
    found.sort();
    found
}

/// The top-level modules source names through crate paths, each with its line. A
/// grouped import names every item inside its braces, and a glob names "*". Lines
/// that are only a comment may name anything.
fn named_modules(source: &str) -> Vec<(usize, String)> {
    let code: String = source
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("//") {
                ""
            } else {
                line
            }
        })
        .flat_map(|line| [line, "\n"])
        .collect();
    let mut named = Vec::new();
    for (at, root) in code.match_indices("crate::") {
        if code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let path = at + root.len();
        let mut depth = 0;
        // Whether the next word starts an item of the group, or the path itself.
        let mut item = true;
        let mut chars = code[path..].char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 1 => item = true,
                c if c.is_whitespace() => continue,
                c if item && (c.is_alphanumeric() || c == '_' || c == '*') => {
                    let start = path + i;
                    let mut end = start + c.len_utf8();
                    while let Some((j, c)) =
                        chars.next_if(|(_, c)| c.is_alphanumeric() || *c == '_')
                    {
                        end = path + j + c.len_utf8();
                    }
                    let line = code[..start].matches('\n').count() + 1;
                    named.push((line, code[start..end].to_string()));
                    item = false;
                }
                _ => item = false,
            }
            if depth <= 0 {
                break;
            }
        }
    }
    named
}

#[cfg(test)]
mod tests {
    use crate::platform::layering::*;

    /// The modules named by source, where @ stands for the crate root: this file is
    /// read by the layer test too.
    fn named(source: &str) -> Vec<(usize, String)> {
        named_modules(&source.replace('@', "crate"))
    }

    fn modules(source: &str) -> Vec<String> {
        named(source)
            .into_iter()
            .map(|(_, module)| module)
            .collect()
    }

    #[test]
    fn a_plain_path_names_its_module() {
        assert_eq!(modules("use @::app::State;"), ["app"]);
        assert_eq!(
            modules("fn f(x: @::pane::Pane, y: @::app::App)"),
            ["pane", "app"]
        );
        assert_eq!(modules("pub(@) mod wire; my_@::app; \"@::\""), [""; 0]);
        assert_eq!(modules("    // see @::app\n/// @::pane"), [""; 0]);
    }

    #[test]
    fn a_grouped_import_names_every_module_inside_the_braces() {
        assert_eq!(modules("use @::{app, pane};"), ["app", "pane"]);
        assert_eq!(
            modules("use @::{platform::{wire, conn::{self, Fill}}, app::State as S};"),
            ["platform", "app"],
            "only the first name of each item is a module of the crate"
        );
        assert_eq!(
            named("use @::{\n    platform::wire,\n    // note\n    app,\n};\nuse @::pane;"),
            [
                (2, "platform".to_string()),
                (4, "app".to_string()),
                (6, "pane".to_string())
            ]
        );
    }

    #[test]
    fn a_glob_of_the_crate_root_is_named() {
        assert_eq!(modules("use @::*;"), ["*"]);
        assert_eq!(modules("use @::{platform::*, *};"), ["platform", "*"]);
    }
}
