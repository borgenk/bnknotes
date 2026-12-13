//! The window's way out once its close is taken. Note saves and pasted pictures
//! in flight are waited for with no time limit, then the last layout snapshot for
//! LAYOUT_WAIT and the worker threads for WORKERS_WAIT.

use std::time::{Duration, Instant};

use crate::confirm::{self, Choice, Confirm, Subject};
use crate::pane::{EditorPane, PaneGroup};

/// How long the last layout snapshot may hold the quit. The layout is convenience,
/// never content, so storage that does not answer in that time costs the last
/// layout change.
pub(crate) const LAYOUT_WAIT: Duration = Duration::from_secs(2);

/// How long the worker threads may hold the quit once the layout is done. A
/// transfer cut off hands its target a truncated selection, and an AI job cut off
/// leaves its scratch files.
pub(crate) const WORKERS_WAIT: Duration = Duration::from_secs(2);

/// How long the notice says only "Saving" before it names the notes and says the
/// storage is not answering.
pub(crate) const STALLED_AFTER: Duration = Duration::from_secs(10);

/// What a pass of the wait asks the window to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Nothing,
    /// The notice turns to name the notes.
    Repaint,
    /// Every note is written: send the last layout snapshot, and stop what the
    /// workers are doing for the window.
    SaveLayout,
    /// The wait is over: end the loop.
    Exit,
}

/// What a close, or an answer to a panel the quit raised, comes to.
pub(crate) enum Next {
    /// The wait goes on, or has just begun.
    Wait,
    Ask(Confirm),
    /// End the loop now.
    Exit,
    /// The quit is called off and the window stays, at the first note the panel
    /// listed.
    Stay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quit {
    Running,
    /// The close was taken at since, and note saves are being waited for. stalled
    /// once the wait has run STALLED_AFTER.
    Saving {
        since: Instant,
        stalled: bool,
    },
    /// Every note is written; the last layout snapshot has until until.
    Layout {
        until: Instant,
    },
    /// The layout is done; the worker threads have until until.
    Workers {
        until: Instant,
    },
    Done,
}

impl Quit {
    pub fn is_running(&self) -> bool {
        matches!(self, Quit::Running)
    }

    /// Start waiting for the note saves.
    pub fn begin(&mut self, now: Instant) {
        if self.is_running() {
            *self = Quit::Saving {
                since: now,
                stalled: false,
            };
        }
    }

    /// Quit without waiting for the saves or the layout: the worker threads still
    /// get WORKERS_WAIT from now, or what is left of a wait for them begun earlier.
    pub fn exit(&mut self, now: Instant) {
        if !matches!(self, Quit::Workers { .. } | Quit::Done) {
            *self = Quit::Workers {
                until: now + WORKERS_WAIT,
            };
        }
    }

    /// The window was asked to close at now. The first close saves the documents
    /// and asks about text no save can keep. A close while saves are out asks
    /// whether to quit without them, and one with only the layout left quits.
    pub fn close<'a>(
        &mut self,
        now: Instant,
        groups: &'a mut [PaneGroup],
        departing: impl Iterator<Item = &'a EditorPane> + 'a,
    ) -> Next {
        match *self {
            Quit::Running => match confirm::save_and_ask(Subject::Quit, groups) {
                Some(confirm) => Next::Ask(confirm),
                None => {
                    self.begin(now);
                    Next::Wait
                }
            },
            Quit::Saving { .. } => {
                match Confirm::new(Subject::Saving, confirm::saving(groups, departing)) {
                    Some(confirm) => Next::Ask(confirm),
                    None => Next::Exit,
                }
            }
            Quit::Layout { .. } | Quit::Workers { .. } | Quit::Done => Next::Exit,
        }
    }

    /// Carry out choice on a panel the quit raised. On the wait's own panel, Quit
    /// without saving exits and Keep waiting waits. On the panel about text at
    /// risk, Discard lets those notes go and Cancel calls the quit off.
    pub fn answer(
        &mut self,
        asked: &Confirm,
        choice: Choice,
        now: Instant,
        groups: &mut [PaneGroup],
    ) -> Next {
        match (asked.subject(), choice) {
            (Subject::Saving, Choice::Discard) => Next::Exit,
            (Subject::Quit, Choice::Discard) => {
                confirm::save_the_rest(groups);
                self.begin(now);
                Next::Wait
            }
            (Subject::Quit, _) => {
                *self = Quit::Running;
                Next::Stay
            }
            _ => Next::Wait,
        }
    }

    /// The panel to raise when a save answers with a conflict or a failure. A panel
    /// about letting text go is asked again with that text listed, so its Discard
    /// lets go of nothing it did not name. A wait with no panel up becomes one.
    pub fn ask(&self, open: Option<&Subject>, groups: &[PaneGroup]) -> Option<Confirm> {
        let subject = match open {
            Some(Subject::Switch { root }) => Subject::Switch { root: root.clone() },
            Some(Subject::Quit | Subject::Saving) => Subject::Quit,
            None if matches!(self, Quit::Saving { .. }) => Subject::Quit,
            Some(Subject::Tab) | None => return None,
        };
        Confirm::new(subject, confirm::at_risk(groups))
    }

    /// Take a pass of the wait: saving and pasting count the notes and pasted
    /// pictures still on their way, layout_idle says the last layout snapshot is
    /// written, workers counts the threads waited for, and open is the panel up.
    pub fn step(
        &mut self,
        now: Instant,
        (saving, pasting): (usize, usize),
        layout_idle: bool,
        workers: usize,
        open: Option<&Subject>,
    ) -> Step {
        let asking = open.is_some_and(|subject| *subject != Subject::Saving);
        match *self {
            Quit::Saving { .. } if saving == 0 && pasting == 0 && !asking => {
                *self = Quit::Layout {
                    until: now + LAYOUT_WAIT,
                };
                Step::SaveLayout
            }
            Quit::Saving {
                since,
                stalled: false,
            } if now >= since + STALLED_AFTER => {
                *self = Quit::Saving {
                    since,
                    stalled: true,
                };
                Step::Repaint
            }
            Quit::Layout { until } if layout_idle || now >= until => {
                if !layout_idle {
                    eprintln!("bnknotes: the layout was not saved before quitting");
                }
                if workers == 0 {
                    *self = Quit::Done;
                    return Step::Exit;
                }
                *self = Quit::Workers {
                    until: now + WORKERS_WAIT,
                };
                Step::Nothing
            }
            Quit::Workers { until } if workers == 0 || now >= until => {
                if workers > 0 {
                    eprintln!(
                        "bnknotes: quitting with {workers} clipboard transfers or AI jobs unfinished"
                    );
                }
                *self = Quit::Done;
                Step::Exit
            }
            _ => Step::Nothing,
        }
    }

    /// When the wait next needs a pass without any other wake: the notice turning
    /// to name the notes, or the end of the layout's time.
    pub fn deadline(&self) -> Option<Instant> {
        match *self {
            Quit::Saving {
                since,
                stalled: false,
            } => Some(since + STALLED_AFTER),
            Quit::Layout { until } | Quit::Workers { until } => Some(until),
            Quit::Saving { stalled: true, .. } | Quit::Running | Quit::Done => None,
        }
    }

    /// What the window says while it waits, given the names of the notes still being
    /// saved and how many pasted pictures are on their way: one line, and after
    /// STALLED_AFTER a second naming the notes.
    pub fn notice<'a>(
        &self,
        names: impl Iterator<Item = &'a str>,
        pasting: usize,
    ) -> Option<(String, Option<String>)> {
        let Quit::Saving { stalled, .. } = *self else {
            return None;
        };
        let names: Vec<&str> = names.collect();
        let heading = match (names.len(), pasting) {
            (0, 1) => "Saving 1 pasted picture".to_string(),
            (0, n) if n > 1 => format!("Saving {n} pasted pictures"),
            (1, _) => "Saving 1 note".to_string(),
            (n, _) => format!("Saving {n} notes"),
        };
        let detail = stalled.then(|| match names.is_empty() {
            true => "The storage is not answering.".to_string(),
            false => format!(
                "The storage is not answering. Still saving: {}",
                names.join(", ")
            ),
        });
        Some((heading, detail))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use crate::lane::file::{self, FileDesk};
    use crate::lane::state::{Request, SessionDesk};
    use crate::pane::AtRisk;
    use crate::quit::*;
    use crate::store::Session;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bnknotes-quit-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Two panes, the first with the note at path open, loaded and edited.
    fn edited(path: &Path) -> [PaneGroup; 2] {
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(path);
        groups[0].active_doc_mut().text.insert_str("typed ");
        groups
    }

    #[test]
    fn quit_waits_for_saves_and_a_second_close_asks() {
        let dir = temp_dir("waits");
        let path = dir.join("Plans.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = edited(&path);
        let mut desk = FileDesk::default();
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        assert!(matches!(
            quit.close(t0, &mut groups, desk.departing()),
            Next::Wait
        ));
        // The save goes out and the lane holds it.
        let mut sent = Vec::new();
        desk.pump(&mut groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        assert_eq!(sent.len(), 1);
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::Nothing
        );

        // A second close asks, naming the note still being saved.
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("a second close asks");
        };
        assert_eq!(*asked.subject(), Subject::Saving);
        assert_eq!(asked.items()[0].name, "Plans");
        assert_eq!(asked.label(Choice::Discard), "Quit without saving");
        assert_eq!(asked.label(Choice::Cancel), "Keep waiting");
        let mut forced = quit;
        assert!(matches!(
            forced.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Exit
        ));
        assert!(matches!(
            quit.answer(&asked, Choice::Cancel, t0, &mut groups),
            Next::Wait
        ));
        assert!(matches!(quit, Quit::Saving { .. }));

        // The save's answer ends the wait.
        for request in sent {
            desk.answer(file::serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "typed v1\n");
        // Had the wait's own panel still been up, the end of the saves would not
        // wait for it: it asks only whether to stop waiting.
        let mut under_its_panel = quit;
        assert_eq!(
            under_its_panel.step(t0, (0, 0), true, 0, Some(&Subject::Saving)),
            Step::SaveLayout
        );
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_save_that_fails_during_the_quit_wait_asks() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("fails");
        let path = dir.join("Plans.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = edited(&path);
        let mut desk = FileDesk::default();
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        assert!(
            quit.ask(None, &groups).is_none(),
            "nothing to ask before the close"
        );
        assert!(matches!(
            quit.close(t0, &mut groups, desk.departing()),
            Next::Wait
        ));
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let settled = desk.serve_inline(&mut groups, 0);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.at_risk);
        let Some(asked) = quit.ask(None, &groups) else {
            panic!("the wait turns into the confirm");
        };
        assert_eq!(*asked.subject(), Subject::Quit);
        let line = asked.line(&asked.items()[0]);
        assert!(matches!(asked.items()[0].risk, AtRisk::SaveFailed(_)));
        assert!(line.starts_with("Plans: could not be saved"), "{line}");
        // No save is out now, but the wait holds while the panel asks.
        assert_eq!(desk.saving(&groups), 0);
        assert_eq!(
            quit.step(t0, (0, 0), true, 0, Some(asked.subject())),
            Step::Nothing
        );
        assert_eq!(
            quit.step(
                t0 + STALLED_AFTER * 2,
                (0, 0),
                true,
                0,
                Some(asked.subject())
            ),
            Step::Repaint
        );
        assert_eq!(
            quit.step(
                t0 + STALLED_AFTER * 2,
                (0, 0),
                true,
                0,
                Some(asked.subject())
            ),
            Step::Nothing
        );
        // Discard lets the note go, and the wait ends with nothing written.
        assert!(matches!(
            quit.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Wait
        ));
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_save_that_fails_while_the_close_asks_is_listed_before_discard() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("fails-while-asking");
        let path = dir.join("Plans.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = edited(&path);
        groups[1].new_tab(crate::scale::Scale::ONE, crate::theme::FONT_SIZE);
        groups[1].active_doc_mut().text.insert_str("a thought");
        let mut desk = FileDesk::default();
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        // The close asks about the scratch tab, and wants the note saved.
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("the scratch tab is asked about");
        };
        assert_eq!(asked.items().len(), 1);
        // The note's save fails while the panel is up.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let settled = desk.serve_inline(&mut groups, 0);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.at_risk);
        let Some(again) = quit.ask(Some(asked.subject()), &groups) else {
            panic!("the panel is asked again");
        };
        let names: Vec<&str> = again.items().iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, ["Plans", "untitled"]);
        // The same holds for a vault switch.
        let switch = Subject::Switch {
            root: dir.join("other"),
        };
        let again = quit.ask(Some(&switch), &groups).unwrap();
        assert_eq!((again.subject(), again.items().len()), (&switch, 2));
        // A tab's own panel is left alone.
        assert!(quit.ask(Some(&Subject::Tab), &groups).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn quitting_without_saving_waits_for_no_save_of_a_note_it_asked_about() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("failed-before");
        let (locked, open) = (dir.join("locked"), dir.join("open"));
        std::fs::create_dir_all(&locked).unwrap();
        std::fs::create_dir_all(&open).unwrap();
        let (plans, inbox) = (locked.join("Plans.md"), open.join("Inbox.md"));
        std::fs::write(&plans, "v1\n").unwrap();
        std::fs::write(&inbox, "v1\n").unwrap();
        // The save of Plans fails before the close.
        let mut groups = edited(&plans);
        let mut desk = FileDesk::default();
        groups[0].want_saves();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let settled = desk.serve_inline(&mut groups, 0);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.at_risk);
        groups[1].open_loaded(&inbox);
        groups[1].active_doc_mut().text.insert_str("typed ");

        // The close asks about Plans. Under the question only the save of Inbox
        // goes out, and the lane holds it.
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("the note whose save failed is asked about");
        };
        let names: Vec<&str> = asked.items().iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, ["Plans"]);
        let mut sent = Vec::new();
        desk.pump(&mut groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        assert!(
            matches!(sent.as_slice(), [file::Request::Save(job)] if job.path == inbox),
            "no save goes out for the note asked about"
        );

        // Quit without saving waits for Inbox alone, and Plans is not written.
        assert!(matches!(
            quit.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Wait
        ));
        assert_eq!(desk.saving(&groups), 1);
        for request in sent {
            let settled = desk.answer(file::serve(request), &mut groups, 2);
            assert!(!settled.at_risk);
        }
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        assert_eq!(std::fs::read_to_string(&plans).unwrap(), "v1\n");
        assert_eq!(std::fs::read_to_string(&inbox).unwrap(), "typed v1\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A note in locked whose save has failed, open and edited in the first of
    /// two panes. The folder is writable again.
    fn failed(locked: &Path, desk: &mut FileDesk) -> (PathBuf, [PaneGroup; 2]) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(locked).unwrap();
        let path = locked.join("Plans.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = edited(&path);
        groups[0].want_saves();
        std::fs::set_permissions(locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let settled = desk.serve_inline(&mut groups, 0);
        std::fs::set_permissions(locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.at_risk);
        (path, groups)
    }

    /// The requests a pass sends, which the lane then holds.
    fn sent(desk: &mut FileDesk, groups: &mut [PaneGroup]) -> Vec<file::Request> {
        let mut sent = Vec::new();
        desk.pump(groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        sent
    }

    #[test]
    fn the_autosave_leaves_a_note_alone_while_a_panel_asks_about_it() {
        let dir = temp_dir("autosave-under");
        let mut desk = FileDesk::default();
        let (path, mut groups) = failed(&dir.join("locked"), &mut desk);
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("the note whose save failed is asked about");
        };
        // The idle autosave fires, or the focus leaves, with the panel up.
        confirm::save_all(Some(&asked), &mut groups);
        assert!(sent(&mut desk, &mut groups).is_empty());
        assert!(matches!(
            quit.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Wait
        ));
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");

        // With no panel up, the autosave tries the failed save again.
        let (path, mut groups) = failed(&dir.join("again"), &mut desk);
        confirm::save_all(None, &mut groups);
        let retry = sent(&mut desk, &mut groups);
        assert!(matches!(retry.as_slice(), [file::Request::Save(job)] if job.path == path));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_whose_save_lands_while_the_close_asks_is_saved_before_the_quit() {
        let dir = temp_dir("lands-under");
        let mut desk = FileDesk::default();
        let (path, mut groups) = failed(&dir.join("locked"), &mut desk);
        // The autosave tries again, the lane holds that save, and more is typed.
        confirm::save_all(None, &mut groups);
        let retry = sent(&mut desk, &mut groups);
        assert_eq!(retry.len(), 1);
        groups[0].active_doc_mut().text.insert_str("more ");
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("the note whose save failed is asked about");
        };
        assert!(sent(&mut desk, &mut groups).is_empty());
        // The save in flight is written under the panel, without the last words.
        for request in retry {
            let settled = desk.answer(file::serve(request), &mut groups, 2);
            assert!(!settled.at_risk);
        }
        assert!(confirm::at_risk(&groups).next().is_none());
        // The answer finds the note no longer at risk, and the quit waits for the
        // save of what was typed since.
        assert!(matches!(
            quit.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Wait
        ));
        assert_eq!(desk.saving(&groups), 1);
        assert!(!desk.serve_inline(&mut groups, 0).at_risk);
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            groups[0].text.text()
        );
        assert!(groups[0].text.text().contains("more "));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn quitting_without_saving_lets_go_of_the_notes_the_panel_only_counted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("counted");
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        for n in 0..=confirm::MAX_LISTED {
            let path = dir.join(format!("Note {n:02}.md"));
            std::fs::write(&path, "v1\n").unwrap();
            groups[0].open_loaded(&path);
        }
        for doc in groups[0].docs_mut() {
            doc.text.insert_str("typed ");
        }
        // Every save fails, and the idle autosave asks for them all again just
        // before the close.
        let mut desk = FileDesk::default();
        groups[0].want_saves();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let settled = desk.serve_inline(&mut groups, 0);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.at_risk);
        groups[0].want_saves();

        let mut quit = Quit::Running;
        let t0 = Instant::now();
        let Next::Ask(asked) = quit.close(t0, &mut groups, desk.departing()) else {
            panic!("the notes are asked about");
        };
        assert_eq!(
            (asked.items().len(), asked.more()),
            (confirm::MAX_LISTED, 1)
        );
        assert!(matches!(
            quit.answer(&asked, Choice::Discard, t0, &mut groups),
            Next::Wait
        ));
        assert_eq!(desk.saving(&groups), 0, "the counted note is let go too");
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_quit_waits_for_a_pasted_picture_and_says_so() {
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        quit.begin(t0);
        // No note is saving, and one pasted picture is still being written.
        assert_eq!(quit.step(t0, (0, 1), true, 0, None), Step::Nothing);
        let (heading, detail) = quit.notice(std::iter::empty(), 1).unwrap();
        assert_eq!(heading, "Saving 1 pasted picture");
        assert_eq!(detail, None);
        assert_eq!(
            quit.notice(std::iter::empty(), 3).unwrap().0,
            "Saving 3 pasted pictures"
        );
        // A note saving is what the notice counts, with or without a picture.
        assert_eq!(
            quit.notice(["Plans"].into_iter(), 1).unwrap().0,
            "Saving 1 note"
        );
        assert_eq!(
            quit.step(t0 + STALLED_AFTER, (0, 1), true, 0, None),
            Step::Repaint
        );
        let (_, detail) = quit.notice(std::iter::empty(), 1).unwrap();
        assert_eq!(detail.as_deref(), Some("The storage is not answering."));
        // The picture lands and its note is saved: the wait moves on.
        assert_eq!(
            quit.step(t0 + STALLED_AFTER, (0, 0), true, 0, None),
            Step::SaveLayout
        );
    }

    #[test]
    fn the_saving_notice_names_the_notes_after_ten_seconds() {
        let t0 = Instant::now();
        let mut quit = Quit::Running;
        quit.begin(t0);
        let names = ["Plans", "Inbox"];
        let (heading, detail) = quit.notice(names.into_iter(), 0).unwrap();
        assert_eq!((heading.as_str(), detail), ("Saving 2 notes", None));
        assert_eq!(quit.deadline(), Some(t0 + STALLED_AFTER));
        assert_eq!(
            quit.step(t0 + STALLED_AFTER / 2, (2, 0), true, 0, None),
            Step::Nothing
        );
        assert_eq!(
            quit.step(t0 + STALLED_AFTER, (2, 0), true, 0, None),
            Step::Repaint
        );
        let (_, detail) = quit.notice(names.into_iter(), 0).unwrap();
        assert_eq!(
            detail.as_deref(),
            Some("The storage is not answering. Still saving: Plans, Inbox")
        );
        assert_eq!(quit.deadline(), None, "nothing more to wake for");
        // No time limit ends the wait while a save is out.
        let much_later = t0 + Duration::from_secs(3600);
        assert_eq!(quit.step(much_later, (2, 0), true, 0, None), Step::Nothing);
        assert!(matches!(quit, Quit::Saving { .. }));
    }

    #[test]
    fn the_session_snapshot_holds_the_quit_for_two_seconds_at_most() {
        let t0 = Instant::now();
        let mut quit = Quit::Running;
        quit.begin(t0);
        let mut sessions = SessionDesk::default();
        assert_eq!(
            quit.step(t0, (0, 0), sessions.is_idle(), 0, None),
            Step::SaveLayout
        );
        sessions.want(Session::default());
        let Some(Request::SaveSession { seq, .. }) = sessions.next() else {
            panic!("the snapshot goes out");
        };
        // The state lane holds it and never answers: the quit waits, then goes.
        let half = t0 + LAYOUT_WAIT / 2;
        assert_eq!(
            quit.step(half, (0, 0), sessions.is_idle(), 0, None),
            Step::Nothing
        );
        assert_eq!(quit.deadline(), Some(t0 + LAYOUT_WAIT));
        assert_eq!(
            quit.step(t0 + LAYOUT_WAIT, (0, 0), sessions.is_idle(), 0, None),
            Step::Exit
        );
        assert_eq!(quit, Quit::Done);
        // A snapshot that is written ends the wait at once.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.step(t0, (0, 0), true, 0, None);
        sessions.saved(seq);
        assert_eq!(
            quit.step(t0, (0, 0), sessions.is_idle(), 0, None),
            Step::Exit
        );
    }

    #[test]
    fn the_workers_hold_the_quit_for_two_seconds_at_most() {
        let t0 = Instant::now();
        let mut quit = Quit::Running;
        quit.begin(t0);
        assert_eq!(quit.step(t0, (0, 0), true, 1, None), Step::SaveLayout);
        // The layout is written and a transfer is still running.
        assert_eq!(quit.step(t0, (0, 0), true, 1, None), Step::Nothing);
        assert_eq!(quit.deadline(), Some(t0 + WORKERS_WAIT));
        let half = t0 + WORKERS_WAIT / 2;
        assert_eq!(quit.step(half, (0, 0), true, 1, None), Step::Nothing);
        assert_eq!(
            quit.step(t0 + WORKERS_WAIT, (0, 0), true, 1, None),
            Step::Exit
        );
        // A worker that ends lets the quit go at once.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.step(t0, (0, 0), true, 1, None);
        quit.step(t0, (0, 0), true, 1, None);
        assert_eq!(quit.step(half, (0, 0), true, 0, None), Step::Exit);
        // With none, the layout's end is the quit's.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.step(t0, (0, 0), true, 0, None);
        assert_eq!(quit.step(t0, (0, 0), true, 0, None), Step::Exit);
        // A second close while the workers run quits without asking.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.step(t0, (0, 0), true, 1, None);
        quit.step(t0, (0, 0), true, 1, None);
        assert!(matches!(
            quit.close(t0, &mut [], std::iter::empty()),
            Next::Exit
        ));
    }

    #[test]
    fn a_quit_that_leaves_without_waiting_still_waits_for_the_workers() {
        let t0 = Instant::now();
        // Quit without saving, chosen while saves are out.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.exit(t0);
        assert_eq!(quit.deadline(), Some(t0 + WORKERS_WAIT));
        assert_eq!(quit.step(t0, (2, 0), false, 1, None), Step::Nothing);
        assert_eq!(
            quit.step(t0 + WORKERS_WAIT, (2, 0), false, 1, None),
            Step::Exit
        );
        // With no worker running, the next pass leaves.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.exit(t0);
        assert_eq!(quit.step(t0, (2, 0), false, 0, None), Step::Exit);
        // A second close during the wait keeps its deadline.
        let mut quit = Quit::Running;
        quit.begin(t0);
        quit.exit(t0);
        quit.exit(t0 + WORKERS_WAIT / 2);
        assert_eq!(quit.deadline(), Some(t0 + WORKERS_WAIT));
    }
}
