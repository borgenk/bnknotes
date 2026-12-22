//! The file lane: note reads, writes and checks, tree edits, pasted pictures and file link targets,
//! one request at a time. On the frame side each document holds what it wants and has in flight,
//! and FileDesk sends it within its caps and routes each answer back.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::file::{self, DiskSnapshot, FileFormat};
use crate::lane::vault::{FileWatch, Moved};
use crate::lane::{HELD_AFTER, Look, MAX_RETIRED, Outbox, disk};
use crate::pane::{DocId, EditorPane, PaneGroup};
use crate::platform::browser;
use crate::platform::error::Result;
use crate::platform::ffi;
use crate::render::image::{ATTACHMENT_DIRS, Image};
use crate::rope::Rope;
use crate::tree::{EntryError, EntryOp};

/// The largest note the editor opens. A bigger file is refused by its size before
/// a byte of it is read.
pub(crate) const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Requests the lane's queue holds. The desk keeps at most MAX_OUTSTANDING in
/// flight, which leaves the rest for one-shot work.
pub(crate) const QUEUE: usize = 64;

/// Answers the lane may queue before it waits for the frame thread.
pub(crate) const ANSWERS: usize = 64;

/// Most requests the desk keeps in flight.
const MAX_OUTSTANDING: usize = 32;

/// Most loads the desk keeps in flight, so the note the user is waiting for is
/// never queued behind every restored tab.
const MAX_LOADS: usize = 4;

const _: () = assert!(MAX_OUTSTANDING < QUEUE, "room for one-shot requests");

/// How many same-second names a pasted picture tries before giving up. A second
/// paste inside one second takes the first counter; a hundred of them is not a
/// person pasting.
const MAX_ATTACHMENT_TRIES: u32 = 100;

/// A note's text as read, with what it takes to write it back.
#[derive(Debug)]
pub(crate) struct Loaded {
    pub text: String,
    pub format: FileFormat,
    /// The file's identity as read. None for a note that does not exist yet, which
    /// opens empty and is made by its first save.
    pub disk: Option<DiskSnapshot>,
}

/// A save as the lane runs it: the text as it was when the job was cut, and the
/// identity the file must still have.
pub(crate) struct SaveJob {
    pub doc: DocId,
    pub ticket: u32,
    pub path: PathBuf,
    pub text: Rope,
    pub format: FileFormat,
    /// The identity the buffer last agreed with. A file found with another one was
    /// written by someone else, and is left alone.
    pub expect: Option<DiskSnapshot>,
    /// Whether to make a file that is gone again, with the folders over it: the user
    /// asked for the save.
    pub remake: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) enum SaveOutcome {
    /// The text is on disk, and the file has this identity now.
    Written(DiskSnapshot),
    /// The file changed since the buffer agreed with it, to this identity. Nothing
    /// was written.
    Conflict(DiskSnapshot),
    /// The file the buffer agreed with is gone, and the job was not to make it again.
    Deleted,
    Failed(String),
}

/// A pasted picture to file in a vault.
pub(crate) struct PictureJob {
    /// The paste's number, which the answer carries back.
    pub op: u32,
    /// The document whose caret the embed goes at once the file is written.
    pub doc: DocId,
    /// The text version and the selection the paste was made over, if any. The
    /// answer carries it back for the embed.
    pub replaces: Option<(u64, (usize, usize))>,
    pub vault: PathBuf,
    pub bytes: Vec<u8>,
    /// The extension of the bytes' own format.
    pub ext: &'static str,
    /// The local time of the paste, YYYYMMDDHHMMSS.
    pub stamp: String,
    /// The bytes decoded, handed back with the answer so the embed draws without
    /// reading the file again.
    pub image: Image,
}

/// What a check of an open note found.
#[derive(Debug)]
pub(crate) enum Seen {
    /// The file has the identity the request named.
    Same,
    /// The file has another identity. Its text is read when the request said the
    /// buffer was clean, so a reload costs one round trip.
    Changed {
        disk: DiskSnapshot,
        text: Option<std::result::Result<Loaded, String>>,
    },
    Deleted,
    /// The storage did not say whether the file is there.
    Unknown,
}

pub(crate) enum Request {
    Load {
        doc: DocId,
        ticket: u32,
        path: PathBuf,
    },
    Save(SaveJob),
    Check {
        doc: DocId,
        ticket: u32,
        path: PathBuf,
        known: Option<DiskSnapshot>,
        clean: bool,
    },
    /// known is None for a document whose text was never read.
    Follow {
        doc: DocId,
        ticket: u32,
        from: PathBuf,
        to: PathBuf,
        known: Option<DiskSnapshot>,
    },
    /// Work asked for once, sent at once outside the documents' caps.
    WritePicture(Box<PictureJob>),
    /// A tree edit, numbered op.
    Entry {
        op: u32,
        edit: EntryOp,
    },
    /// A file: link to check on disk and open, with the compositor's activation
    /// token for the click when it gave one.
    OpenLink {
        url: String,
        token: Option<String>,
    },
}

#[derive(Debug)]
pub(crate) enum Answer {
    Loaded {
        doc: DocId,
        ticket: u32,
        result: std::result::Result<Loaded, String>,
    },
    Saved {
        doc: DocId,
        ticket: u32,
        outcome: SaveOutcome,
    },
    Checked {
        doc: DocId,
        ticket: u32,
        seen: Seen,
    },
    /// Whether the file at the move's end is the one the document tracks.
    Followed {
        doc: DocId,
        ticket: u32,
        same_file: bool,
    },
    /// The name a pasted picture was filed under and the file written, for the
    /// embed in doc over the selection the paste replaces.
    PictureWritten {
        op: u32,
        doc: DocId,
        replaces: Option<(u64, (usize, usize))>,
        image: Image,
        result: std::result::Result<(String, PathBuf), String>,
    },
    /// The path tree edit op made or renamed to.
    EntryDone {
        op: u32,
        result: std::result::Result<PathBuf, EntryError>,
    },
    /// A file: link's opener started, or why the link was refused.
    LinkOpened {
        result: std::result::Result<(), String>,
    },
}

impl Request {
    /// The document request in flight, as the desk counts it. None for work asked
    /// for once, which the desk does not count.
    fn sent(&self, tag: u64) -> Option<Sent> {
        let (doc, ticket, load) = match self {
            Request::Load { doc, ticket, .. } => (*doc, *ticket, true),
            Request::Save(job) => (job.doc, job.ticket, false),
            Request::Check { doc, ticket, .. } | Request::Follow { doc, ticket, .. } => {
                (*doc, *ticket, false)
            }
            Request::WritePicture(_) | Request::Entry { .. } | Request::OpenLink { .. } => {
                return None;
            }
        };
        Some(Sent {
            doc,
            ticket,
            load,
            tag,
        })
    }
}

impl Answer {
    /// The document and ticket a document request's answer carries.
    fn ticket(&self) -> Option<(DocId, u32)> {
        match self {
            Answer::Loaded { doc, ticket, .. }
            | Answer::Saved { doc, ticket, .. }
            | Answer::Checked { doc, ticket, .. }
            | Answer::Followed { doc, ticket, .. } => Some((*doc, *ticket)),
            Answer::PictureWritten { .. }
            | Answer::EntryDone { .. }
            | Answer::LinkOpened { .. } => None,
        }
    }
}

/// Serve request with the lane's work, as the lane thread does.
pub(crate) fn serve(request: Request) -> Answer {
    match request {
        Request::Load { doc, ticket, path } => Answer::Loaded {
            doc,
            ticket,
            result: load(&path),
        },
        Request::Save(job) => Answer::Saved {
            doc: job.doc,
            ticket: job.ticket,
            outcome: save(&job),
        },
        Request::Check {
            doc,
            ticket,
            path,
            known,
            clean,
        } => Answer::Checked {
            doc,
            ticket,
            seen: check(&path, known, clean),
        },
        Request::Follow {
            doc,
            ticket,
            from,
            to,
            known,
        } => Answer::Followed {
            doc,
            ticket,
            same_file: follow(&from, &to, known.as_ref()),
        },
        Request::WritePicture(job) => {
            let result = write_picture(&job);
            let PictureJob {
                op,
                doc,
                replaces,
                image,
                ..
            } = *job;
            Answer::PictureWritten {
                op,
                doc,
                replaces,
                image,
                result,
            }
        }
        Request::Entry { op, edit } => Answer::EntryDone {
            op,
            result: entry(&edit),
        },
        Request::OpenLink { url, token } => Answer::LinkOpened {
            result: link_target(&url).and_then(|target| {
                browser::launch(&target, token.as_deref()).map_err(|e| e.to_string())
            }),
        },
    }
}

/// The lane's core. The file lane keeps nothing between requests.
pub(crate) struct Core;

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        out.send(serve(request));
    }
}

/// Read the note at path. A path with no file opens empty, so a note named before
/// it exists can be written by its first save. Anything that is not a regular file
/// is refused.
pub(crate) fn load(path: &Path) -> std::result::Result<Loaded, String> {
    read(path).map_err(|e| e.to_string())
}

fn read(path: &Path) -> Result<Loaded> {
    let Some((bytes, meta)) = disk::read_regular(path, MAX_FILE_BYTES)? else {
        return Ok(Loaded {
            text: String::new(),
            format: FileFormat::default(),
            disk: None,
        });
    };
    let (text, format) = file::decode(&bytes)?;
    Ok(Loaded {
        text,
        format,
        disk: Some(DiskSnapshot::from_metadata(&meta)),
    })
}

/// Write job's text, atomically and in the file's own format. The file's identity
/// is checked here, right before the write, so a change made after the job was cut
/// is still caught and the other writer's bytes are left alone.
pub(crate) fn save(job: &SaveJob) -> SaveOutcome {
    match DiskSnapshot::look(&job.path) {
        Ok(Some(current)) if Some(current) != job.expect => return SaveOutcome::Conflict(current),
        Ok(Some(_)) => {}
        Ok(None) if job.remake => {
            if let Some(Err(e)) = job.path.parent().map(std::fs::create_dir_all) {
                return SaveOutcome::Failed(e.to_string());
            }
        }
        Ok(None) if job.expect.is_some() => return SaveOutcome::Deleted,
        Ok(None) => {}
        Err(e) => return SaveOutcome::Failed(e.to_string()),
    }
    let bytes = file::encode(&job.text.to_string(), &job.format);
    match disk::save_atomic(&job.path, &bytes) {
        Ok(disk) => SaveOutcome::Written(disk),
        Err(e) => SaveOutcome::Failed(e.to_string()),
    }
}

/// Compare the file at path with known, the identity the buffer last agreed with.
/// clean says the buffer had no edits when the check was asked for, and then a
/// changed file's text comes back with the answer.
pub(crate) fn check(path: &Path, known: Option<DiskSnapshot>, clean: bool) -> Seen {
    let Ok(current) = DiskSnapshot::look(path) else {
        return Seen::Unknown;
    };
    if current == known {
        return Seen::Same;
    }
    match current {
        None => Seen::Deleted,
        Some(disk) => Seen::Changed {
            disk,
            text: clean.then(|| load(path)),
        },
    }
}

/// Whether a move from from to to carried the file known: nothing is left at from,
/// and the file at to has its device, inode, size and mtime, since a deleted file's
/// inode number can pass to a new one. With no file known, any file at to is read.
pub(crate) fn follow(from: &Path, to: &Path, known: Option<&DiskSnapshot>) -> bool {
    std::fs::symlink_metadata(from).is_err()
        && DiskSnapshot::of(to).is_some_and(|s| known.is_none_or(|k| s == *k))
}

/// Carry out a tree edit, returning the path it made or renamed to. Nothing on
/// disk is replaced: a name already taken is EntryError::Exists.
pub(crate) fn entry(op: &EntryOp) -> std::result::Result<PathBuf, EntryError> {
    match op {
        EntryOp::NewNote(path) => {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?;
            Ok(path.clone())
        }
        EntryOp::NewFolder(path) => {
            std::fs::create_dir(path)?;
            Ok(path.clone())
        }
        EntryOp::Rename { from, to, .. } | EntryOp::Move { from, to, .. } => {
            ffi::rename_no_replace(from, to)?;
            Ok(to.clone())
        }
    }
}

/// What a file: link reaches on disk, as the opener is handed it, or why it is
/// refused: a launcher, a program, or nothing at all.
pub(crate) fn link_target(url: &str) -> std::result::Result<String, String> {
    browser::vet(url).map_err(|e| e.to_string())
}

/// File job's picture in the attachment folder its vault keeps, under a name no
/// file there has yet, and return that name and the file's path. The write is
/// atomic.
pub(crate) fn write_picture(job: &PictureJob) -> std::result::Result<(String, PathBuf), String> {
    let dir = attachment_dir(&job.vault);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (name, path) = free_attachment_name(&dir, &job.stamp, job.ext)
        .ok_or_else(|| "no free name for the pasted image".to_string())?;
    disk::save_atomic(&path, &job.bytes).map_err(|e| e.to_string())?;
    Ok((name, path))
}

/// The folder vault files pasted pictures in: the first of the folders searched
/// for embeds that the vault already has, so a picture lands beside the vault's
/// others, or the first of them for a vault with none.
fn attachment_dir(vault: &Path) -> PathBuf {
    ATTACHMENT_DIRS
        .iter()
        .map(|name| vault.join(name))
        .find(|dir| dir.is_dir())
        .unwrap_or_else(|| vault.join(ATTACHMENT_DIRS[0]))
}

/// A name no file in dir has yet, and the path to write it at: "Pasted image
/// <stamp>.<ext>", then the same with a counter, since the stamp counts only to
/// the second. None past MAX_ATTACHMENT_TRIES of them.
fn free_attachment_name(dir: &Path, stamp: &str, ext: &str) -> Option<(String, PathBuf)> {
    (0..MAX_ATTACHMENT_TRIES)
        .map(|n| match n {
            0 => format!("Pasted image {stamp}.{ext}"),
            _ => format!("Pasted image {stamp} {n}.{ext}"),
        })
        .map(|name| {
            let path = dir.join(&name);
            (name, path)
        })
        .find(|(_, path)| !path.exists())
}

/// A document that left its tab strip with a save wanted or in flight. It is held
/// here until the save answers: a write lets it go, and a conflict or a failure
/// brings it back as a tab in pane.
pub(crate) struct Departing {
    pub doc: EditorPane,
    pub pane: usize,
}

/// What an answer did to its document, for the window to act on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Settled {
    /// The document looks different: its text arrived or was reloaded, a conflict
    /// was raised, a write cleared its dot.
    pub changed: bool,
    /// It follows its file to a new path.
    pub moved: bool,
    /// Its edits are at risk: a save found a conflict or failed, or a check found
    /// the file changed under them.
    pub at_risk: bool,
    /// A departing document came back as a tab.
    pub returned: bool,
}

impl Settled {
    pub fn merge(&mut self, other: Settled) {
        self.changed |= other.changed;
        self.moved |= other.moved;
        self.at_risk |= other.at_risk;
        self.returned |= other.returned;
    }
}

/// The frame side of the file lane: the requests in flight on its thread, and the
/// documents that left their tabs with a save. The rules for "at most one" live on
/// each document; the desk caps the total and picks the order.
#[derive(Default)]
pub(crate) struct FileDesk {
    counts: Counts,
    departing: Vec<Departing>,
    /// The vault generation, counted by switches. Every request carries the one it
    /// was made for, so a call for a vault the window has left is known when it
    /// holds the lane.
    vault: u64,
    /// When to look next whether a call made for a vault left behind holds the
    /// lane. Set at a switch and when a request for such a vault goes out, and
    /// kept while the lane's thread has requests left to serve.
    held_check: Option<Instant>,
    /// The tree edit started, at most one. The documents inside an entry it renames
    /// or moves hold their loads, saves and checks until it answers, then make them
    /// at their new paths.
    entry: Option<EntryWork>,
    /// The tree edits on threads the lane has left, at most one a thread. Each
    /// still answers, and holds the documents inside its entry until then, but no
    /// longer keeps the tree from its next edit.
    left: Vec<EntryWork>,
    /// The notes that documents from a vault left behind want saved and have
    /// not sent yet, refilled each pump. A tab of the open vault reads such a
    /// note once that save is on the lane, so the read queues behind the write.
    leaving: Vec<PathBuf>,
    next_op: u32,
}

/// A tree edit, numbered op. It goes to the lane once no document inside its
/// entry has a save in flight and nothing for a vault left behind is in flight,
/// since a save landing after the rename would make a note at the old path.
struct EntryWork {
    op: u32,
    edit: EntryOp,
    sent: bool,
}

impl EntryWork {
    /// Whether doc is inside the entry this edit renames or moves.
    fn holds(&self, doc: &EditorPane) -> bool {
        self.edit
            .renames()
            .is_some_and(|(from, _)| doc.path.as_deref().is_some_and(|p| p.starts_with(from)))
    }
}

/// What a document has for the lane of one kind, cut and marked in flight.
type Take = fn(&mut EditorPane) -> Option<Request>;

/// Hands a request made under a vault generation to the lane, or back when its
/// queue has no room.
pub(crate) type ToLane<'a> = dyn FnMut(u64, Request) -> std::result::Result<(), Request> + 'a;

/// One request in flight on the lane's current thread, made under vault
/// generation tag.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Sent {
    doc: DocId,
    ticket: u32,
    load: bool,
    tag: u64,
}

/// The requests in flight on the lane's current thread, at most MAX_OUTSTANDING.
/// An answer takes its own entry out. Those of a retired thread are dropped when
/// it is replaced.
#[derive(Default)]
struct Counts {
    sent: Vec<Sent>,
}

impl Counts {
    /// Send what take cuts from doc, under the vault generation tag. False once
    /// nothing more goes out this pass: the cap is reached, or the queue had no
    /// room.
    fn offer(&mut self, doc: &mut EditorPane, take: Take, tag: u64, send: &mut ToLane) -> bool {
        if self.sent.len() >= MAX_OUTSTANDING {
            return false;
        }
        let Some(request) = take(doc) else {
            return true;
        };
        let sent = request.sent(tag);
        match send(tag, request) {
            Ok(()) => {
                self.sent.extend(sent);
                true
            }
            Err(request) => {
                doc.refused(request);
                false
            }
        }
    }

    fn answered(&mut self, doc: DocId, ticket: u32) {
        if let Some(k) = self
            .sent
            .iter()
            .position(|s| s.doc == doc && s.ticket == ticket)
        {
            self.sent.swap_remove(k);
        }
    }

    fn loads_full(&self) -> bool {
        self.sent.iter().filter(|s| s.load).count() >= MAX_LOADS
    }

    /// Whether a request made for a vault other than current is in flight.
    fn left_behind(&self, current: u64) -> bool {
        self.sent.iter().any(|s| s.tag != current)
    }
}

impl FileDesk {
    /// The vault changed at now: requests made for the one left may hold the
    /// lane, and are looked at once HELD_AFTER has run. A tree edit that has not
    /// gone to the lane yet is dropped and handed back.
    pub fn switched(&mut self, now: Instant) -> Option<EntryOp> {
        self.vault = self.vault.wrapping_add(1);
        self.held_check = Some(now + HELD_AFTER);
        self.entry.take_if(|work| !work.sent).map(|work| work.edit)
    }

    /// When the frame loop should call check_held next.
    pub fn check_at(&self) -> Option<Instant> {
        self.held_check
    }

    /// When due, look for a call that holds the lane for a vault the window has
    /// left; look moves the lane to a new thread when one has. Repeats while the
    /// thread has requests left. Returns whether the lane moved.
    pub fn check_held(
        &mut self,
        now: Instant,
        groups: &mut [PaneGroup],
        look: &mut dyn FnMut(u64) -> Look,
    ) -> bool {
        if !self.held_check.is_some_and(|at| now >= at) {
            return false;
        }
        let found = look(self.vault);
        self.held_check = (found != Look::Idle).then_some(now + HELD_AFTER);
        if found == Look::Replaced {
            self.replaced(groups);
        }
        found == Look::Replaced
    }

    /// The lane moved to a new thread. What was in flight stays with the old
    /// thread, which still answers it. The open documents ask for their reads
    /// again, and a tree edit out on the old thread makes way for the next.
    fn replaced(&mut self, groups: &mut [PaneGroup]) {
        self.counts.sent.clear();
        let room = self.left.len() < MAX_RETIRED;
        if let Some(work) = self.entry.take_if(|work| work.sent && room) {
            self.left.push(work);
        }
        let vault = self.vault;
        let here = self
            .departing
            .iter_mut()
            .map(|d| &mut d.doc)
            .filter(|doc| doc.vault_tag(vault) == vault);
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut).chain(here) {
            doc.resend_reads();
        }
    }

    /// The open vault's folder at from turned out to be the one at to: the
    /// documents held for their saves write under to from now on.
    pub fn rename_root(&mut self, from: &Path, to: &Path) {
        for departing in &mut self.departing {
            departing.doc.rename_root(from, to);
        }
    }

    /// Ask the documents held for their saves to follow the moves made outside
    /// the editor.
    pub fn want_follows(&mut self, moves: &[Moved]) {
        for departing in &mut self.departing {
            departing.doc.want_follow(moves);
        }
    }

    /// Take the documents of group, which a vault switch replaces in pane: those
    /// with a save wanted or in flight are held until it answers, and the rest go.
    /// Called before switched, while the vault is still the one being left.
    pub fn leave(&mut self, group: PaneGroup, pane: usize) {
        for doc in group.into_docs().filter(EditorPane::saving) {
            self.depart(doc, pane);
        }
    }

    /// Hold doc, which left a tab of pane with a save wanted or in flight. Its
    /// requests carry the vault it left from now on.
    pub fn depart(&mut self, mut doc: EditorPane, pane: usize) {
        doc.leave_vault(self.vault);
        self.departing.push(Departing { doc, pane });
    }

    /// Send request, work asked for once, under the open vault and outside the
    /// documents' caps. False when the lane's queue has no room for it.
    pub fn send_once(&mut self, request: Request, send: &mut ToLane) -> bool {
        send(self.vault, request).is_ok()
    }

    /// Start a tree edit, returning its number. None while another is pending. It
    /// goes to the lane from pump.
    pub fn start_entry(&mut self, edit: EntryOp) -> Option<u32> {
        if self.entry.is_some() {
            return None;
        }
        let op = self.next_op;
        self.next_op = op.wrapping_add(1);
        self.entry = Some(EntryWork {
            op,
            edit,
            sent: false,
        });
        Some(op)
    }

    /// Drop tree edit op if it has not gone to the lane yet. False once it has,
    /// when only its answer ends it.
    pub fn cancel_entry(&mut self, op: u32) -> bool {
        self.entry
            .take_if(|work| work.op == op && !work.sent)
            .is_some()
    }

    /// Whether a tree edit is started and not answered.
    pub fn entry_pending(&self) -> bool {
        self.entry.is_some()
    }

    /// Tree edit op answered with result: the edit it was, now out of flight. A
    /// rename or move that happened carries the documents inside the entry, open
    /// and departing, to their new paths, where their held work goes next.
    pub fn entry_done(
        &mut self,
        op: u32,
        result: &std::result::Result<PathBuf, EntryError>,
        groups: &mut [PaneGroup],
    ) -> Option<EntryOp> {
        let EntryWork { edit, .. } = match self.entry.take_if(|work| work.sent && work.op == op) {
            Some(work) => work,
            None => {
                let k = self.left.iter().position(|work| work.op == op)?;
                self.left.swap_remove(k)
            }
        };
        if result.is_ok()
            && let Some((from, to)) = edit.renames()
        {
            let docs = groups
                .iter_mut()
                .flat_map(PaneGroup::docs_mut)
                .chain(self.departing.iter_mut().map(|d| &mut d.doc));
            for doc in docs {
                doc.relocate(from, to);
            }
        }
        Some(edit)
    }

    /// The documents held for their saves.
    pub fn departing(&self) -> impl Iterator<Item = &EditorPane> {
        self.departing.iter().map(|d| &d.doc)
    }

    /// Every open tab's and held document's path, with how the vault lane watches
    /// its folder: armed for a document of the vault open, kept for one a vault
    /// switch left behind.
    pub fn watched<'a>(
        &'a self,
        groups: &'a [PaneGroup],
    ) -> impl Iterator<Item = (&'a Path, FileWatch)> {
        let vault = self.vault;
        groups
            .iter()
            .flat_map(PaneGroup::docs)
            .chain(self.departing())
            .filter_map(move |doc| {
                let how = if doc.vault_tag(vault) == vault {
                    FileWatch::Arm
                } else {
                    FileWatch::Keep
                };
                Some((doc.path.as_deref()?, how))
            })
    }

    /// How many documents, open or departing, have a save wanted or in flight.
    pub fn saving(&self, groups: &[PaneGroup]) -> usize {
        groups
            .iter()
            .flat_map(PaneGroup::docs)
            .chain(self.departing())
            .filter(|d| d.saving())
            .count()
    }

    /// Send what the documents want, within the caps: a tree edit first, then the
    /// open vault's saves, follows, checks and loads, the focused pane's active tab
    /// first, then the work of documents from a vault left behind.
    pub fn pump(
        &mut self,
        groups: &mut [PaneGroup],
        focused: usize,
        now: Instant,
        send: &mut ToLane,
    ) {
        let Self {
            counts,
            departing,
            vault,
            held_check,
            entry,
            left,
            leaving,
            ..
        } = self;
        let vault = *vault;
        // A document inside an entry being renamed or moved reads and writes at its
        // new path once the lane says where that is. A follow is an identity check,
        // and goes as it is.
        let ready = entry.as_ref().is_some_and(|work| {
            !work.sent
                && !counts.left_behind(vault)
                && !groups
                    .iter()
                    .flat_map(PaneGroup::docs)
                    .chain(departing.iter().map(|d| &d.doc))
                    .any(|doc| work.holds(doc) && doc.save_in_flight())
        });
        if ready && let Some(work) = entry.as_mut() {
            let request = Request::Entry {
                op: work.op,
                edit: work.edit.clone(),
            };
            work.sent = send(vault, request).is_ok();
        }
        let held = |doc: &EditorPane| entry.iter().chain(left.iter()).any(|work| work.holds(doc));
        leaving.clear();
        leaving.extend(
            groups
                .iter()
                .flat_map(PaneGroup::docs)
                .chain(departing.iter().map(|d| &d.doc))
                .filter(|doc| {
                    doc.vault_tag(vault) != vault && doc.saving() && !doc.save_in_flight()
                })
                .filter_map(|doc| doc.path.clone()),
        );
        let awaited =
            |doc: &EditorPane| doc.path.as_ref().is_some_and(|path| leaving.contains(path));
        let takes: [(Take, bool); 3] = [
            (EditorPane::take_save, true),
            (EditorPane::take_follow, false),
            (EditorPane::take_check, true),
        ];
        for (take, holds) in takes {
            let docs = groups
                .iter_mut()
                .flat_map(PaneGroup::docs_mut)
                .chain(departing.iter_mut().map(|d| &mut d.doc))
                .filter(|doc| doc.vault_tag(vault) == vault && !(holds && held(doc)));
            for doc in docs {
                if !counts.offer(doc, take, vault, send) {
                    return;
                }
            }
        }
        let other = usize::from(focused == 0);
        for g in [focused, other] {
            if counts.loads_full() {
                break;
            }
            if let Some(doc) = groups.get_mut(g).and_then(PaneGroup::shown_doc_mut)
                && doc.vault_tag(vault) == vault
                && !held(doc)
                && !awaited(doc)
                && !counts.offer(doc, EditorPane::take_load, vault, send)
            {
                return;
            }
        }
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
            if counts.loads_full() {
                break;
            }
            if doc.vault_tag(vault) == vault
                && !held(doc)
                && !awaited(doc)
                && !counts.offer(doc, EditorPane::take_load, vault, send)
            {
                return;
            }
        }
        // A document back from a vault left behind keeps that vault's tag; a reload
        // it asks for is its only read, within the load cap.
        // Each take, whether it is a load, and whether an entry move holds it.
        let takes: [(Take, bool, bool); 4] = [
            (EditorPane::take_save, false, true),
            (EditorPane::take_follow, false, false),
            (EditorPane::take_check, false, true),
            (EditorPane::take_load, true, true),
        ];
        for (take, load, holds) in takes {
            let docs = groups
                .iter_mut()
                .flat_map(PaneGroup::docs_mut)
                .chain(departing.iter_mut().map(|d| &mut d.doc));
            for doc in docs {
                let tag = doc.vault_tag(vault);
                if tag == vault || (holds && held(doc)) {
                    continue;
                }
                if load && counts.loads_full() {
                    break;
                }
                let before = counts.sent.len();
                if !counts.offer(doc, take, tag, send) {
                    return;
                }
                if counts.sent.len() > before {
                    held_check.get_or_insert(now + HELD_AFTER);
                }
            }
        }
    }

    /// Apply answer to its document, wherever it is now. An answer for a document
    /// that is gone, or that a newer request replaced, changes nothing. A departing
    /// document at risk comes back as the last tab of its pane.
    pub fn answer(&mut self, answer: Answer, groups: &mut [PaneGroup], shown: usize) -> Settled {
        let Some((id, ticket)) = answer.ticket() else {
            return Settled::default();
        };
        self.counts.answered(id, ticket);
        if let Some(doc) = groups.iter_mut().find_map(|g| g.doc_by_id_mut(id)) {
            return doc.finish(answer);
        }
        let Some(k) = self.departing.iter().position(|d| d.doc.id == id) else {
            return Settled::default();
        };
        let Some(departing) = self.departing.get_mut(k) else {
            return Settled::default();
        };
        let mut settled = departing.doc.finish(answer);
        let saving = departing.doc.saving();
        if departing.doc.at_risk().is_some() && (settled.at_risk || !saving) {
            let Departing { mut doc, pane } = self.departing.remove(k);
            // Decodes answered while it was away found no pane to land in.
            doc.images.ask_again();
            let last = shown.min(groups.len()).saturating_sub(1);
            if let Some(group) = groups.get_mut(pane.min(last)) {
                group.push_behind(doc);
                settled.returned = true;
            }
        } else if !saving {
            self.departing.remove(k);
        }
        settled
    }

    /// Whether every request the desk sent on the lane's current thread has been
    /// answered.
    #[cfg(test)]
    pub fn idle(&self) -> bool {
        self.counts.sent.is_empty()
    }

    /// Pump and answer inline, the lane's work run on this thread, until the
    /// documents want nothing more.
    #[cfg(test)]
    pub fn serve_inline(&mut self, groups: &mut [PaneGroup], focused: usize) -> Settled {
        let mut settled = Settled::default();
        loop {
            let mut sent = Vec::new();
            self.pump(groups, focused, Instant::now(), &mut |_, request| {
                sent.push(request);
                Ok(())
            });
            if sent.is_empty() {
                return settled;
            }
            for request in sent {
                settled.merge(self.answer(serve(request), groups, groups.len()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;

    use crate::confirm::{Subject, save_and_ask, save_the_rest};
    use crate::lane::file::*;
    use crate::pane::{AtRisk, Closing, DiskConflict, Opening, PendingView, restore_group};
    use crate::store::PaneSession;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bnknotes-file-lane-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn something_that_is_not_a_file_is_refused() {
        let dir = temp_dir("not-a-file");
        let socket = dir.join("x.md");
        let _listener = UnixListener::bind(&socket).unwrap();
        assert!(load(&socket).is_err(), "a socket named like a note");
        let fifo = dir.join("y.md");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: c is a valid NUL-terminated path.
        assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0);
        // With no writer, a blocking open would never return.
        let err = load(&fifo).unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        std::fs::create_dir(dir.join("z.md")).unwrap();
        assert!(
            load(&dir.join("z.md")).is_err(),
            "a folder named like a note"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    unsafe extern "C" {
        fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
    }

    #[test]
    fn a_name_free_in_the_index_and_taken_on_disk_is_refused_by_the_lane() {
        let vault = temp_dir("taken-on-disk");
        let tree = crate::tree::Tree::new(crate::index::read(&vault), Default::default(), true);
        // The index read the vault before another program made the note.
        std::fs::write(vault.join("Plan.md"), "theirs\n").unwrap();
        let edit = crate::tree::EntryEdit::NewNote { dir: vault.clone() };
        assert!(!tree.taken(&edit, "Plan"));
        let op = edit.op("Plan").unwrap().unwrap();
        assert!(matches!(entry(&op), Err(EntryError::Exists)));
        assert_eq!(
            std::fs::read_to_string(vault.join("Plan.md")).unwrap(),
            "theirs\n"
        );
        // A rename onto it is refused the same way.
        std::fs::write(vault.join("draft.md"), "mine\n").unwrap();
        let rename = EntryOp::Rename {
            from: vault.join("draft.md"),
            to: vault.join("Plan.md"),
            is_dir: false,
        };
        assert!(matches!(entry(&rename), Err(EntryError::Exists)));
        assert_eq!(
            std::fs::read_to_string(vault.join("Plan.md")).unwrap(),
            "theirs\n"
        );
        assert_eq!(
            std::fs::read_to_string(vault.join("draft.md")).unwrap(),
            "mine\n"
        );
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn one_entry_edit_at_a_time() {
        let vault = temp_dir("one-edit");
        let mut desk = FileDesk::default();
        let edit = EntryOp::NewNote(vault.join("a.md"));
        let first = desk.start_entry(edit.clone()).unwrap();
        let folder = EntryOp::NewFolder(vault.join("b"));
        assert!(desk.start_entry(folder.clone()).is_none());
        // A queue with no room keeps it on the desk, and a vault switch drops it,
        // since nothing of it was made.
        desk.pump(&mut [], 0, Instant::now(), &mut |_, r| Err(r));
        assert!(desk.entry_pending());
        assert_eq!(desk.switched(Instant::now()), Some(edit.clone()));
        assert!(!desk.entry_pending());

        let second = desk.start_entry(edit.clone()).unwrap();
        assert_ne!(second, first);
        let mut sent = pump(&mut desk, &mut []);
        assert_eq!(sent.len(), 1);
        assert!(pump(&mut desk, &mut []).is_empty(), "sent once");
        assert!(
            !desk.cancel_entry(second),
            "it is out, and only its answer ends it"
        );
        assert_eq!(desk.switched(Instant::now()), None);
        // An answer under another number is not this edit's.
        let made = Ok(vault.join("a.md"));
        assert!(
            desk.entry_done(second.wrapping_add(1), &made, &mut [])
                .is_none()
        );
        assert!(desk.entry_pending());
        let Some(Answer::EntryDone { op, result }) = sent.pop().map(serve) else {
            panic!("the edit's answer");
        };
        assert_eq!(op, second);
        assert_eq!(desk.entry_done(op, &result, &mut []), Some(edit));

        // One that has not gone out is dropped by Escape, and never goes.
        let third = desk.start_entry(folder).unwrap();
        assert!(desk.cancel_entry(third));
        assert!(!desk.entry_pending());
        assert!(pump(&mut desk, &mut []).is_empty());
        assert!(!vault.join("b").exists());
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_tree_edit_waits_for_a_save_in_flight_inside_it() {
        let vault = temp_dir("rename-waits");
        let notes = vault.join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        std::fs::write(notes.join("a.md"), "a\n").unwrap();
        std::fs::write(vault.join("other.md"), "o\n").unwrap();
        let mut groups = open(&notes.join("a.md"));
        groups[1].open_loaded(&vault.join("other.md"));
        for group in &mut groups {
            group.active_doc_mut().text.insert_str("edited ");
            group.want_saves();
        }
        let mut desk = FileDesk::default();
        let saves = pump(&mut desk, &mut groups);
        assert_eq!(saves.len(), 2);
        let mut saves = saves.into_iter();
        let (Some(inside), Some(outside)) = (saves.next(), saves.next()) else {
            panic!("two saves");
        };
        let journal = vault.join("journal");
        desk.start_entry(EntryOp::Rename {
            from: notes.clone(),
            to: journal.clone(),
            is_dir: true,
        })
        .unwrap();
        // The save of a.md is on the lane. On a thread the lane has since left, it
        // could run after the rename and make a.md again at the old path, so the
        // rename waits for its answer.
        assert!(pump(&mut desk, &mut groups).is_empty());
        desk.answer(serve(inside), &mut groups, 2);
        // A save outside the folder does not hold it.
        let sent = pump(&mut desk, &mut groups);
        assert!(
            matches!(sent.as_slice(), [Request::Entry { .. }]),
            "{} sent",
            sent.len()
        );
        let Some(Answer::EntryDone { op, result }) = sent.into_iter().next().map(serve) else {
            panic!("the rename's answer");
        };
        desk.entry_done(op, &result, &mut groups).unwrap();
        desk.answer(serve(outside), &mut groups, 2);
        assert_eq!(
            std::fs::read_to_string(journal.join("a.md")).unwrap(),
            "edited a\n"
        );
        assert!(!notes.exists(), "nothing is made at the old path");
        assert_eq!(
            groups[0].path.as_deref(),
            Some(journal.join("a.md").as_path())
        );
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_tree_edit_waits_while_a_call_for_a_vault_left_behind_is_in_flight() {
        let old = temp_dir("left-call");
        std::fs::write(old.join("a.md"), "a\n").unwrap();
        let new = temp_dir("left-call-new");
        let mut groups = open(&old.join("a.md"));
        groups[0].active_doc_mut().text.insert_str("edited ");
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let save = pump(&mut desk, &mut groups);
        assert_eq!(save.len(), 1);
        // The window moves to another vault while the save is out, and a note is
        // made there. Queued behind a call that may hold the lane, it would stay
        // with that thread when the lane moves to a new one.
        let now = Instant::now();
        let [left, _] = std::mem::replace(
            &mut groups,
            [PaneGroup::with_seed(4), PaneGroup::with_seed(5)],
        );
        desk.leave(left, 0);
        assert_eq!(desk.switched(now), None);
        desk.start_entry(EntryOp::NewNote(new.join("n.md")))
            .unwrap();
        assert!(pump(&mut desk, &mut groups).is_empty());
        // Held past the limit, the lane moves to a new thread, and the edit goes
        // there.
        desk.check_held(now + HELD_AFTER, &mut groups, &mut |_| Look::Replaced);
        let sent = pump(&mut desk, &mut groups);
        assert!(
            matches!(sent.as_slice(), [Request::Entry { .. }]),
            "{} sent",
            sent.len()
        );
        std::fs::remove_dir_all(&old).ok();
        std::fs::remove_dir_all(&new).ok();
    }

    #[test]
    fn tabs_under_a_renamed_folder_repoint_on_the_answer_and_their_saves_wait() {
        let vault = temp_dir("rename-holds");
        let notes = vault.join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        for (name, text) in [("a.md", "a\n"), ("b.md", "b\n"), ("c.md", "c\n")] {
            std::fs::write(notes.join(name), text).unwrap();
        }
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&notes.join("a.md"));
        groups[0].active_doc_mut().text.insert_str("edited ");
        groups[0].want_saves();
        // A tab still loading, and a closed tab held for its save.
        groups[1].open_or_focus(&notes.join("b.md"), Opening::Keep);
        let mut gone = PaneGroup::with_seed(2);
        gone.open_loaded(&notes.join("c.md"));
        gone.active_doc_mut().text.insert_str("closed ");
        let Closing::Departs(doc) = gone.close_tab(0) else {
            panic!("the closed tab leaves with its save");
        };
        let mut desk = FileDesk::default();
        desk.depart(*doc, 1);
        let journal = vault.join("journal");
        let rename = EntryOp::Rename {
            from: notes.clone(),
            to: journal.clone(),
            is_dir: true,
        };
        desk.start_entry(rename).unwrap();
        // Nothing inside the folder reads or writes while the rename is out: run
        // behind it on the lane, a save would make a second note at the old path.
        let mut sent = pump(&mut desk, &mut groups);
        assert!(
            matches!(sent.as_slice(), [Request::Entry { .. }]),
            "{} sent",
            sent.len()
        );
        assert!(pump(&mut desk, &mut groups).is_empty());
        let Some(Answer::EntryDone { op, result }) = sent.pop().map(serve) else {
            panic!("the rename's answer");
        };
        desk.entry_done(op, &result, &mut groups).unwrap();
        assert_eq!(
            groups[0].path.as_deref(),
            Some(journal.join("a.md").as_path())
        );
        assert_eq!(
            groups[1].path.as_deref(),
            Some(journal.join("b.md").as_path())
        );
        desk.serve_inline(&mut groups, 0);
        assert_eq!(
            std::fs::read_to_string(journal.join("a.md")).unwrap(),
            "edited a\n"
        );
        assert_eq!(
            std::fs::read_to_string(journal.join("c.md")).unwrap(),
            "closed c\n"
        );
        assert_eq!(groups[1].text.text(), "b\n");
        assert!(!notes.exists(), "nothing is made at the old path");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_file_link_is_judged_on_the_lane() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("link");
        let write = |name: &str, content: &[u8], mode: u32| {
            let path = dir.join(name);
            std::fs::write(&path, content).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        write("evil.desktop", b"x", 0o644);
        write("tool", b"\x7fELF\x02\x01", 0o755);
        write("report.pdf", b"%PDF-1.7\n", 0o755);
        std::os::unix::fs::symlink(dir.join("evil.desktop"), dir.join("diagram.png")).unwrap();
        let url = |name: &str| format!("file://{}/{name}", dir.display());
        // A refused target answers why, and no opener starts.
        for (name, why) in [
            ("evil.desktop", "desktop launcher"),
            ("diagram.png", "desktop launcher"),
            ("tool", "executable"),
            ("absent.txt", "names no file"),
        ] {
            let request = Request::OpenLink {
                url: url(name),
                token: None,
            };
            let Answer::LinkOpened { result: Err(e) } = serve(request) else {
                panic!("{name} is refused");
            };
            assert!(e.contains(why), "{name}: {e}");
        }
        // A document opens under the path it resolves to, exec bit or not.
        let target = link_target(&url("report.pdf")).unwrap();
        assert!(
            target.starts_with("file://") && target.ends_with("/report.pdf"),
            "{target}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_pasted_picture_takes_a_free_name_in_the_vaults_own_folder() {
        let vault = temp_dir("picture");
        std::fs::create_dir_all(vault.join("assets")).unwrap();
        std::fs::write(
            vault.join("assets/Pasted image 20260717041530.png"),
            b"first",
        )
        .unwrap();
        let job = PictureJob {
            op: 0,
            doc: DocId::from_raw(1),
            replaces: None,
            vault: vault.clone(),
            bytes: b"second".to_vec(),
            ext: "png",
            stamp: "20260717041530".to_string(),
            image: Image {
                pixels: vec![0],
                width: 1,
                height: 1,
            },
        };
        // The vault's own folder, and a counter past the name the second has taken.
        let (name, path) = write_picture(&job).unwrap();
        assert_eq!(name, "Pasted image 20260717041530 1.png");
        assert_eq!(path, vault.join("assets").join(&name));
        assert_eq!(
            std::fs::read(vault.join("assets").join(&name)).unwrap(),
            b"second"
        );
        assert_eq!(
            std::fs::read(vault.join("assets/Pasted image 20260717041530.png")).unwrap(),
            b"first"
        );
        // A vault with no attachment folder gets the first one made.
        let fresh = temp_dir("picture-fresh");
        let job = PictureJob {
            vault: fresh.clone(),
            ..job
        };
        let (name, _) = write_picture(&job).unwrap();
        assert_eq!(
            std::fs::read(fresh.join(ATTACHMENT_DIRS[0]).join(&name)).unwrap(),
            b"second"
        );
        std::fs::remove_dir_all(&vault).ok();
        std::fs::remove_dir_all(&fresh).ok();
    }

    #[test]
    fn an_attachment_goes_where_the_vault_already_files_them() {
        // A vault keeps its own convention: whichever folder it has is the one the
        // next paste joins, so no second attachment folder appears beside it.
        let vault = temp_dir("attach-existing");
        std::fs::create_dir_all(vault.join("@attachment")).unwrap();
        assert_eq!(attachment_dir(&vault), vault.join("@attachment"));
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_vault_with_no_attachment_folder_gets_the_default() {
        let vault = temp_dir("attach-fresh");
        assert_eq!(attachment_dir(&vault), vault.join(ATTACHMENT_DIRS[0]));
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn the_search_order_decides_between_two_attachment_folders() {
        // A vault with more than one only decides which the next paste joins; the read
        // side still finds an embed in either.
        let vault = temp_dir("attach-both");
        std::fs::create_dir_all(vault.join("@attachment")).unwrap();
        std::fs::create_dir_all(vault.join("assets")).unwrap();
        assert_eq!(attachment_dir(&vault), vault.join("assets"));
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_file_named_like_an_attachment_folder_is_not_one() {
        // A note called attachments must not become the place pictures are written.
        let vault = temp_dir("attach-file-not-dir");
        std::fs::write(vault.join(ATTACHMENT_DIRS[0]), b"not a folder").unwrap();
        std::fs::create_dir_all(vault.join("@attachment")).unwrap();
        assert_eq!(attachment_dir(&vault), vault.join("@attachment"));
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn an_attachment_is_named_pasted_image_and_a_stamp() {
        let dir = temp_dir("attach-name");
        let (name, path) = free_attachment_name(&dir, "20260717041530", "png").unwrap();
        assert_eq!(name, "Pasted image 20260717041530.png");
        assert_eq!(path, dir.join(&name));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_second_paste_in_the_same_second_takes_a_counter() {
        // The stamp only counts to the second, so two quick pastes would otherwise
        // write the same name twice and the first picture would be gone.
        let dir = temp_dir("attach-counter");
        std::fs::write(dir.join("Pasted image 20260717041530.png"), b"first").unwrap();
        let (name, _) = free_attachment_name(&dir, "20260717041530", "png").unwrap();
        assert_eq!(name, "Pasted image 20260717041530 1.png");
        std::fs::write(dir.join(&name), b"second").unwrap();
        let (name, _) = free_attachment_name(&dir, "20260717041530", "png").unwrap();
        assert_eq!(name, "Pasted image 20260717041530 2.png");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_name_carries_the_images_own_extension() {
        let dir = temp_dir("attach-ext");
        let (name, _) = free_attachment_name(&dir, "20260717041530", "jpg").unwrap();
        assert!(name.ends_with(".jpg"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_note_loads_empty_and_a_large_one_is_refused() {
        let dir = temp_dir("load");
        let missing = load(&dir.join("new.md")).unwrap();
        assert_eq!((missing.text.as_str(), missing.disk), ("", None));
        let big = dir.join("big.md");
        let f = std::fs::File::create(&big).unwrap();
        f.set_len(MAX_FILE_BYTES + 1).unwrap();
        assert!(load(&big).unwrap_err().contains("larger than"));
        std::fs::write(dir.join("crlf.md"), "a\r\nb\r\n").unwrap();
        let crlf = load(&dir.join("crlf.md")).unwrap();
        assert_eq!(crlf.text, "a\nb\n");
        assert_eq!(crlf.disk, DiskSnapshot::of(&dir.join("crlf.md")));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_guard_runs_right_before_the_write() {
        let dir = temp_dir("guard");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let job = SaveJob {
            doc: DocId::from_raw(0),
            ticket: 1,
            path: path.clone(),
            text: Rope::from_str("mine\n"),
            format: FileFormat::default(),
            expect: DiskSnapshot::of(&path),
            remake: false,
        };
        // Another writer replaces the note after the job was cut.
        std::fs::write(dir.join("tmp"), "theirs, longer\n").unwrap();
        std::fs::rename(dir.join("tmp"), &path).unwrap();
        let now = DiskSnapshot::of(&path).unwrap();
        assert_eq!(save(&job), SaveOutcome::Conflict(now));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
        // A job that expects what is there writes, and names the new identity.
        let job = SaveJob {
            expect: Some(now),
            ..job
        };
        let SaveOutcome::Written(after) = save(&job) else {
            panic!("written");
        };
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
        assert_eq!(Some(after), DiskSnapshot::of(&path));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_save_makes_a_deleted_note_again_only_when_asked_to() {
        let dir = temp_dir("remake");
        let path = dir.join("work/plans/n.md");
        std::fs::create_dir_all(dir.join("work/plans")).unwrap();
        std::fs::write(&path, "v1\n").unwrap();
        let job = SaveJob {
            doc: DocId::from_raw(0),
            ticket: 1,
            path: path.clone(),
            text: Rope::from_str("mine\n"),
            format: FileFormat::default(),
            expect: DiskSnapshot::of(&path),
            remake: false,
        };
        std::fs::remove_dir_all(dir.join("work")).unwrap();
        assert_eq!(save(&job), SaveOutcome::Deleted);
        assert!(!dir.join("work").exists());
        // Asked to, it makes the folders that went with the note too.
        let job = SaveJob {
            remake: true,
            ..job
        };
        assert!(matches!(save(&job), SaveOutcome::Written(_)));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_that_cannot_be_looked_at_is_not_taken_for_deleted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("unknown");
        let (folder, path) = (dir.join("work"), dir.join("work/n.md"));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o000)).unwrap();
        groups[0].recheck_now();
        let after_check = (groups[0].conflict, groups[0].file_gone());
        groups[0].want_saves();
        groups[0].serve_inline();
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(after_check, (None, false));
        assert!(matches!(
            groups[0].at_risk(),
            Some(AtRisk::SaveFailed(why)) if why.contains("ermission denied")
        ));
        // The next autosave tries again, and lands.
        groups[0].want_saves();
        groups[0].serve_inline();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_check_reads_the_text_only_for_a_clean_buffer() {
        let dir = temp_dir("check");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let known = DiskSnapshot::of(&path);
        assert!(matches!(check(&path, known, true), Seen::Same));
        std::fs::write(&path, "v2, longer\n").unwrap();
        let Seen::Changed {
            text: Some(Ok(loaded)),
            ..
        } = check(&path, known, true)
        else {
            panic!("changed, with its text");
        };
        assert_eq!(loaded.text, "v2, longer\n");
        assert!(matches!(
            check(&path, known, false),
            Seen::Changed { text: None, .. }
        ));
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(check(&path, known, true), Seen::Deleted));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_follow_needs_the_same_file_at_the_end_and_nothing_at_the_start() {
        let dir = temp_dir("follow");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        std::fs::write(&a, "x\n").unwrap();
        let known = DiskSnapshot::of(&a).unwrap();
        let known = Some(&known);
        assert!(!follow(&a, &b, known), "nothing moved yet");
        assert!(!follow(&a, &b, None), "nothing moved yet");
        std::fs::rename(&a, &b).unwrap();
        assert!(follow(&a, &b, known));
        // Another file taking the old name holds the tab where it is.
        std::fs::write(&a, "new\n").unwrap();
        assert!(!follow(&a, &b, known));
        assert!(!follow(&a, &b, None));
        std::fs::remove_file(&a).unwrap();
        // A file written since the tab read it is not followed, even in place.
        std::fs::write(&b, "changed\n").unwrap();
        assert!(!follow(&a, &b, known));
        // Another file at the end is not this one. A document that never read its
        // text tracks none, and reads whichever is there.
        std::fs::remove_file(&b).unwrap();
        std::fs::write(&b, "other\n").unwrap();
        assert!(!follow(&a, &b, known));
        assert!(follow(&a, &b, None));
        std::fs::remove_file(&b).unwrap();
        assert!(!follow(&a, &b, None), "nothing is at the end");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Pump once and hand back what went out, unanswered.
    fn pump(desk: &mut FileDesk, groups: &mut [PaneGroup]) -> Vec<Request> {
        let mut sent = Vec::new();
        desk.pump(groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        sent
    }

    /// Two panes, the first with the note at path open and loaded.
    fn open(path: &Path) -> [PaneGroup; 2] {
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(path);
        groups
    }

    #[test]
    fn a_tab_closed_over_a_requested_save_that_does_not_land_comes_back() {
        use std::os::unix::fs::PermissionsExt;
        // Ctrl+S on an unedited deleted note, the last copy of its text, then a
        // close before the answer: the folder is locked, or another file landed.
        for locked in [true, false] {
            let dir = temp_dir(&format!("requested-close-{locked}"));
            let path = dir.join("n.md");
            std::fs::write(&path, "last copy\n").unwrap();
            let mut groups = open(&path);
            std::fs::remove_file(&path).unwrap();
            groups[0].recheck_now();
            if locked {
                std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
            } else {
                std::fs::write(&path, "theirs\n").unwrap();
            }
            groups[0].active_doc_mut().save_on_request();
            let Closing::Departs(doc) = groups[0].close_tab(0) else {
                panic!("the tab goes with its save");
            };
            let mut desk = FileDesk::default();
            desk.depart(*doc, 0);
            assert!(desk.serve_inline(&mut groups, 0).at_risk);
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(groups[0].tab_count(), 1);
            assert_eq!(groups[0].text.text(), "last copy\n");
            // The window's close asks about it too.
            assert!(save_and_ask(Subject::Quit, &mut groups).is_some());
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn a_save_requested_while_an_autosave_finds_the_file_gone_makes_it_again() {
        let dir = temp_dir("requested-during");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        std::fs::remove_file(&path).unwrap();
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let autosave = pump(&mut desk, &mut groups).pop().unwrap();
        groups[0].active_doc_mut().save_on_request();
        desk.answer(serve(autosave), &mut groups, 2);
        assert!(!path.exists());
        desk.serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
        assert!(!groups[0].file_gone());

        // Asked for while a save that lands is out, it writes nothing more, and does
        // not make a file deleted later.
        let doc = groups[0].active_doc_mut();
        doc.text.insert_str("and ");
        doc.want_save();
        let autosave = pump(&mut desk, &mut groups).pop().unwrap();
        groups[0].active_doc_mut().save_on_request();
        desk.answer(serve(autosave), &mut groups, 2);
        assert!(pump(&mut desk, &mut groups).is_empty());
        std::fs::remove_file(&path).unwrap();
        groups[0].want_checks();
        desk.serve_inline(&mut groups, 0);
        assert!(groups[0].file_gone());
        assert!(!path.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_saves_own_event_raises_no_conflict_in_either_order() {
        for check_answers_first in [true, false] {
            let dir = temp_dir(&format!("own-event-{check_answers_first}"));
            let path = dir.join("n.md");
            std::fs::write(&path, "v1\n").unwrap();
            let mut groups = open(&path);
            groups[0].active_doc_mut().text.insert_str("mine ");
            let mut desk = FileDesk::default();
            // A watch event asks for a check, then the autosave asks for a save.
            groups[0].want_checks();
            let check = pump(&mut desk, &mut groups);
            groups[0].want_saves();
            let save = pump(&mut desk, &mut groups);
            assert_eq!((check.len(), save.len()), (1, 1));
            // The worst order: the write lands before the check looks.
            let saved = serve(save.into_iter().next().unwrap());
            let checked = serve(check.into_iter().next().unwrap());
            let (first, second) = if check_answers_first {
                (checked, saved)
            } else {
                (saved, checked)
            };
            // No banner at any point, not even until the next answer.
            for answer in [first, second] {
                desk.answer(answer, &mut groups, 2);
                assert_eq!(
                    groups[0].conflict, None,
                    "check first: {check_answers_first}"
                );
            }
            desk.serve_inline(&mut groups, 0);
            let doc = groups[0].active_doc_mut();
            assert_eq!(doc.conflict, None, "check first: {check_answers_first}");
            assert!(!doc.text.is_modified());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
            assert!(desk.idle());
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn a_save_wanted_during_a_move_goes_to_the_new_path() {
        let dir = temp_dir("save-during-move");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        std::fs::write(&a, "x\n").unwrap();
        let mut groups = open(&a);
        groups[0].active_doc_mut().text.insert_str("y ");
        std::fs::rename(&a, &b).unwrap();
        let moves = [Moved {
            from: a.clone(),
            to: b.clone(),
        }];
        assert!(groups[0].want_follows(&moves));
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let sent = pump(&mut desk, &mut groups);
        assert!(
            matches!(sent.as_slice(), [Request::Follow { .. }]),
            "the save waits for the identity check"
        );
        let settled = desk.answer(serve(sent.into_iter().next().unwrap()), &mut groups, 2);
        assert!(settled.moved);
        desk.serve_inline(&mut groups, 0);
        assert!(!a.exists(), "no second note at the old name");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "y x\n");
        assert_eq!(groups[0].path.as_deref(), Some(b.as_path()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tab_follows_an_outside_move_only_after_the_identity_check() {
        let dir = temp_dir("follow-after-check");
        let (a, b, c) = (dir.join("a.md"), dir.join("b.md"), dir.join("c.md"));
        std::fs::write(&a, "mine\n").unwrap();
        let mut groups = open(&a);
        let mut desk = FileDesk::default();
        let moved = |from: &Path, to: &Path| Moved {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        };

        // Renamed twice in one burst: the tab stays until the answer, then follows
        // both to where the file is.
        std::fs::rename(&a, &b).unwrap();
        std::fs::rename(&b, &c).unwrap();
        assert!(groups[0].want_follows(&[moved(&a, &b), moved(&b, &c)]));
        let sent = pump(&mut desk, &mut groups);
        assert_eq!(sent.len(), 1);
        assert_eq!(groups[0].path.as_deref(), Some(a.as_path()), "withheld");
        for request in sent {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(groups[0].path.as_deref(), Some(c.as_path()));

        // The file is deleted and another takes the name it was moved to: the tab
        // stays put, and the check says the file is gone.
        std::fs::remove_file(&c).unwrap();
        std::fs::write(&a, "someone else's\n").unwrap();
        assert!(groups[0].want_follows(&[moved(&c, &a)]));
        let settled = desk.serve_inline(&mut groups, 0);
        assert!(!settled.moved);
        assert_eq!(groups[0].path.as_deref(), Some(c.as_path()));
        groups[0].want_checks();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(groups[0].conflict, Some(DiskConflict::Deleted));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_document_a_vault_switch_left_behind_is_watched_only_as_kept() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("watched");
        let locked = dir.join("locked");
        std::fs::create_dir_all(&locked).unwrap();
        let (a, b, c, d) = (
            dir.join("a.md"),
            dir.join("b.md"),
            dir.join("c.md"),
            locked.join("d.md"),
        );
        for path in [&a, &b, &c, &d] {
            std::fs::write(path, "x\n").unwrap();
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let mut desk = FileDesk::default();
        // Each note closes from a group seeded apart, so the documents' ids differ.
        let close_edited = |desk: &mut FileDesk, path: &Path, seed: u64| {
            let mut groups = [PaneGroup::with_seed(seed), PaneGroup::with_seed(seed + 1)];
            groups[0].open_loaded(path);
            groups[0].active_doc_mut().text.insert_str("edited ");
            groups[0].want_saves();
            let Closing::Departs(doc) = groups[0].close_tab(0) else {
                panic!("the tab leaves with a save to make");
            };
            desk.depart(*doc, 0);
        };
        let watched = |desk: &FileDesk, groups: &[PaneGroup]| -> Vec<(PathBuf, FileWatch)> {
            desk.watched(groups)
                .map(|(path, how)| (path.to_path_buf(), how))
                .collect()
        };
        close_edited(&mut desk, &a, 100);
        close_edited(&mut desk, &d, 200);
        let mut groups = open(&c);
        assert_eq!(
            watched(&desk, &groups),
            [
                (c.clone(), FileWatch::Arm),
                (a.clone(), FileWatch::Arm),
                (d.clone(), FileWatch::Arm)
            ]
        );
        // The window moves to another vault with a and d still held for their saves.
        // d's save fails and it comes back as a tab, still a note of the vault left.
        // b is closed in the vault opened, where c is open.
        desk.switched(Instant::now());
        let mut settled = Settled::default();
        for request in pump(&mut desk, &mut groups) {
            if matches!(&request, Request::Save(job) if job.path == d) {
                settled.merge(desk.answer(serve(request), &mut groups, 2));
            }
        }
        assert!(settled.returned);
        close_edited(&mut desk, &b, 300);
        assert_eq!(
            watched(&desk, &groups),
            [
                (c, FileWatch::Arm),
                (d, FileWatch::Keep),
                (a, FileWatch::Keep),
                (b, FileWatch::Arm)
            ]
        );
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_closed_tabs_follow_goes_again_when_the_lane_moves_to_a_new_thread() {
        let dir = temp_dir("held-follow");
        let (left, opened) = (dir.join("left"), dir.join("opened"));
        std::fs::create_dir_all(&left).unwrap();
        std::fs::create_dir_all(&opened).unwrap();
        let (a, a2, a3) = (left.join("a.md"), left.join("a2.md"), left.join("a3.md"));
        let (b, c) = (opened.join("b.md"), opened.join("c.md"));
        for path in [&a, &a2, &b] {
            std::fs::write(path, "x\n").unwrap();
        }
        let mut old = open(&a);
        old[0].active_doc_mut().text.insert_str("left ");
        old[0].want_saves();
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        // The save for the vault being left goes out, and holds the lane's thread.
        let held = pump(&mut desk, &mut old);
        assert!(matches!(held.as_slice(), [Request::Save(_)]));
        old[1].open_loaded(&a2);
        old[1].active_doc_mut().text.insert_str("left ");
        old[1].want_saves();
        let [old_a, old_b] = old;
        let mut groups = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(t0);
        // In the vault opened, a note is edited and closed, and then it and a note
        // left behind are moved outside. Each one's save waits for its follow,
        // which queues behind the held save.
        groups[0].open_loaded(&b);
        groups[0].active_doc_mut().text.insert_str("kept ");
        groups[0].want_saves();
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("the tab leaves with a save to make");
        };
        desk.depart(*doc, 0);
        std::fs::rename(&b, &c).unwrap();
        std::fs::rename(&a2, &a3).unwrap();
        desk.want_follows(&[
            Moved {
                from: b.clone(),
                to: c.clone(),
            },
            Moved {
                from: a2.clone(),
                to: a3.clone(),
            },
        ]);
        let tagged = |desk: &mut FileDesk, groups: &mut [PaneGroup]| {
            let mut sent = Vec::new();
            desk.pump(groups, 0, t0, &mut |tag, request| {
                sent.push((tag, request));
                Ok(())
            });
            sent
        };
        let behind = tagged(&mut desk, &mut groups);
        let tags: Vec<(u64, bool)> = behind
            .iter()
            .map(|(tag, r)| (*tag, matches!(r, Request::Follow { .. })))
            .collect();
        assert_eq!(tags, [(1, true), (0, true)]);
        // The lane moves to a new thread. The open vault's follow is asked again
        // there and the one left behind stays with the old thread. The save goes
        // out after the follow, at the path the file moved to.
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| Look::Replaced);
        let again = tagged(&mut desk, &mut groups);
        assert!(
            matches!(again.as_slice(), [(1, Request::Follow { .. })]),
            "{} sent",
            again.len()
        );
        for (_, request) in again {
            desk.answer(serve(request), &mut groups, 2);
        }
        let save = pump(&mut desk, &mut groups);
        assert!(matches!(save.as_slice(), [Request::Save(_)]));
        for request in save {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&c).unwrap(), "kept x\n");
        assert!(!b.exists(), "nothing is made at the old path");
        assert_eq!(desk.saving(&groups), 2, "the two left behind");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_vault_switch_keeps_its_saves_and_surfaces_a_failure() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("switch");
        let (open_dir, locked) = (dir.join("open"), dir.join("locked"));
        std::fs::create_dir_all(&open_dir).unwrap();
        std::fs::create_dir_all(&locked).unwrap();
        let (a, b) = (open_dir.join("a.md"), locked.join("b.md"));
        std::fs::write(&a, "a\n").unwrap();
        std::fs::write(&b, "b\n").unwrap();
        let mut old = open(&a);
        old[1].open_loaded(&b);
        old[0].active_doc_mut().text.insert_str("edited ");
        old[1].active_doc_mut().text.insert_str("edited ");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let switch = Subject::Switch {
            root: dir.join("other"),
        };
        assert!(
            save_and_ask(switch, &mut old).is_none(),
            "nothing known at risk yet"
        );
        let [old_a, old_b] = old;
        let mut new = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        let settled = desk.serve_inline(&mut new, 0);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "edited a\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b\n");
        assert!(settled.returned && settled.at_risk);
        assert_eq!((new[0].tab_count(), new[1].tab_count()), (0, 1));
        assert!(matches!(new[1].at_risk(), Some(AtRisk::SaveFailed(_))));
        assert_eq!(new[1].text.text(), "edited b\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_switch_without_saving_leaves_behind_the_note_it_asked_about() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("switch-let-go");
        let (open_dir, locked) = (dir.join("open"), dir.join("locked"));
        std::fs::create_dir_all(&open_dir).unwrap();
        std::fs::create_dir_all(&locked).unwrap();
        let (a, b) = (open_dir.join("a.md"), locked.join("b.md"));
        std::fs::write(&a, "a\n").unwrap();
        std::fs::write(&b, "b\n").unwrap();
        let mut old = open(&a);
        old[1].open_loaded(&b);
        // The save of b fails before the switch, and its folder stays locked.
        old[1].active_doc_mut().text.insert_str("edited ");
        old[1].want_saves();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let mut desk = FileDesk::default();
        assert!(desk.serve_inline(&mut old, 0).at_risk);
        old[0].active_doc_mut().text.insert_str("edited ");

        // The switch asks about b. Under the question only the save of a goes
        // out, and the lane holds it.
        let switch = Subject::Switch {
            root: dir.join("other"),
        };
        let asked = save_and_ask(switch, &mut old).expect("b is asked about");
        assert_eq!(asked.items().len(), 1);
        let sent = pump(&mut desk, &mut old);
        assert!(
            matches!(sent.as_slice(), [Request::Save(job)] if job.path == a),
            "no save goes out for the note asked about"
        );

        // Switch without saving: a is held for its save, and b is let go.
        save_the_rest(&mut old);
        let [old_a, old_b] = old;
        let mut new = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        assert_eq!(desk.departing().count(), 1);
        for request in sent {
            let settled = desk.answer(serve(request), &mut new, 2);
            assert!(!settled.returned && !settled.at_risk);
        }
        assert!(pump(&mut desk, &mut new).is_empty(), "nothing more to send");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            (new[0].tab_count(), new[1].tab_count()),
            (0, 0),
            "the note let go does not come back"
        );
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "edited a\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn undoing_during_a_save_then_closing_writes_the_undone_text() {
        let dir = temp_dir("undo-during-save");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("typed ");
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let first = pump(&mut desk, &mut groups);
        assert!(matches!(first.as_slice(), [Request::Save(_)]));
        // While that save is out the edit is undone, and the tab reads clean.
        assert!(groups[0].active_doc_mut().text.undo());
        assert!(!groups[0].text.is_modified());
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("the tab leaves with a save to make");
        };
        desk.depart(*doc, 0);
        for request in first {
            desk.answer(serve(request), &mut groups, 2);
        }
        desk.serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_a_vault_left_behind_is_saving_is_read_after_that_save() {
        let dir = temp_dir("read-after-left-save");
        let (path, other) = (dir.join("n.md"), dir.join("other.md"));
        std::fs::write(&path, "v1\n").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let [mut old_a, old_b] = open(&path);
        old_a.active_doc_mut().text.insert_str("typed ");
        old_a.want_saves();
        // The window moves to a vault that holds the same note, with it open in a
        // tab, before the save has gone out.
        let mut desk = FileDesk::default();
        let mut new = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(Instant::now());
        new[0].open_or_focus(&other, Opening::Keep);
        new[0].open_or_focus(&path, Opening::Keep);
        let first = pump(&mut desk, &mut new);
        assert!(
            matches!(first.as_slice(), [Request::Load { path: read, .. }, Request::Save(job)]
                if *read == other && job.path == path),
            "the note being saved is not read yet"
        );
        // With the save on the lane the read goes out behind it, and the lane
        // serves them in that order. It does not wait for the save's answer, which
        // a held thread may never give.
        let second = pump(&mut desk, &mut new);
        assert!(matches!(second.as_slice(), [Request::Load { path: read, .. }] if *read == path));
        for request in first.into_iter().chain(second) {
            desk.answer(serve(request), &mut new, 2);
        }
        assert_eq!(new[0].text.text(), "typed v1\n");
        assert!(!new[0].text.is_modified());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_during_a_save_leaves_text_for_the_autosave() {
        let dir = temp_dir("undo-autosave");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("typed ");
        assert_eq!(groups[0].poll_unsaved(), (true, true));
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let first = pump(&mut desk, &mut groups);
        assert_eq!(groups[0].poll_unsaved(), (false, false));
        // The edit is undone while its save is out. The tab reads clean and still
        // counts as unsaved, so the autosave is timed from the undo.
        assert!(groups[0].active_doc_mut().text.undo());
        assert!(!groups[0].text.is_modified());
        assert_eq!(groups[0].poll_unsaved(), (true, true));
        for request in first {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "typed v1\n");
        assert_eq!(groups[0].poll_unsaved(), (false, true));
        // The autosave asks, and the file holds the undone text again.
        groups[0].want_saves();
        for request in pump(&mut desk, &mut groups) {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");
        assert_eq!(groups[0].poll_unsaved(), (false, false));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_check_that_finds_the_file_changed_under_edits_brings_a_closed_tab_back() {
        let dir = temp_dir("check-under-edits");
        let (path, other) = (dir.join("n.md"), dir.join("other.md"));
        std::fs::write(&path, "v1\n").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        groups[0].want_checks();
        let mut desk = FileDesk::default();
        let check = pump(&mut desk, &mut groups);
        assert!(matches!(check.as_slice(), [Request::Check { .. }]));
        // Another writer changes the note, and the user closes it from behind
        // another tab before the check answers.
        std::fs::write(&path, "theirs, longer\n").unwrap();
        groups[0].open_loaded(&other);
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("nothing is known at risk at the close");
        };
        desk.depart(*doc, 0);
        let mut settled = Settled::default();
        for request in check {
            settled.merge(desk.answer(serve(request), &mut groups, 2));
        }
        assert!(settled.at_risk && settled.returned);
        assert!(desk.departing().next().is_none());
        // The tab comes back behind the one the user is in.
        assert_eq!(groups[0].tab_count(), 2);
        assert_eq!(groups[0].path.as_deref(), Some(other.as_path()));
        let back = groups[0]
            .docs()
            .find(|d| d.path.as_deref() == Some(path.as_path()));
        let back = back.expect("the note is a tab again");
        assert_eq!(back.text.text(), "mine v1\n");
        assert_eq!(back.conflict, Some(DiskConflict::Changed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_closed_tab_that_comes_back_asks_again_for_its_pictures() {
        use crate::lane::image::{self, ImageDesk};
        use crate::render::image::Lookup;
        let dir = temp_dir("pictures-come-back");
        let (path, other) = (dir.join("n.md"), dir.join("other.md"));
        std::fs::write(&path, "![](pic.png)\n").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        std::fs::write(
            dir.join("pic.png"),
            include_bytes!("../../testdata/images/tiny.png"),
        )
        .unwrap();
        let mut groups = open(&path);
        let doc = groups[0].active_doc_mut();
        doc.text.set_cursor("![](pic.png)\n".len(), false);
        doc.text.insert_str("mine");
        doc.scan_images();
        let mut pictures = ImageDesk::default();
        let mut decodes = Vec::new();
        pictures.pump(&mut groups, 2, Instant::now(), &mut |_, request| {
            decodes.push(request);
            Ok(())
        });
        assert_eq!(decodes.len(), 1);
        groups[0].want_checks();
        let mut desk = FileDesk::default();
        let check = pump(&mut desk, &mut groups);
        // The note changes on disk, and the user closes it before either answer.
        std::fs::write(&path, "theirs, longer\n").unwrap();
        groups[0].open_loaded(&other);
        let Closing::Departs(doc) = groups[0].close_tab(0) else {
            panic!("the tab leaves with its edits");
        };
        desk.depart(*doc, 0);
        for request in decodes {
            if let image::Answer::Decoded {
                store,
                key,
                epoch,
                ticket,
                result,
            } = image::serve(request)
            {
                assert!(!pictures.decoded(store, &key, epoch, ticket, result, &mut groups));
            }
        }
        let mut settled = Settled::default();
        for request in check {
            settled.merge(desk.answer(serve(request), &mut groups, 2));
        }
        assert!(settled.returned);
        // Back as a tab, it asks for its picture again, and the picture arrives.
        pictures.serve_inline(&mut groups);
        let back = groups[0]
            .docs()
            .find(|d| d.path.as_deref() == Some(path.as_path()))
            .expect("the note is a tab again");
        assert_eq!(back.images.lookup("pic.png"), Lookup::Ready);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn keep_mine_after_reload_keeps_the_edits() {
        let dir = temp_dir("keep-after-reload");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let mut groups = open(&path);
        groups[0].active_doc_mut().text.insert_str("mine ");
        std::fs::write(&path, "theirs, longer\n").unwrap();
        groups[0].want_checks();
        let mut desk = FileDesk::default();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(groups[0].conflict, Some(DiskConflict::Changed));
        // Reload goes out, then Keep mine is pressed before its text arrives.
        groups[0].active_doc_mut().want_reload();
        let reload = pump(&mut desk, &mut groups);
        assert!(matches!(reload.as_slice(), [Request::Load { .. }]));
        groups[0].active_doc_mut().keep_mine();
        for request in reload {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(groups[0].text.text(), "mine v1\n");
        assert_eq!(groups[0].conflict, None);
        groups[0].want_saves();
        desk.serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_change_seen_while_a_note_loads_is_checked_once_its_text_arrives() {
        let dir = temp_dir("check-after-load");
        let path = dir.join("n.md");
        std::fs::write(&path, "v1\n").unwrap();
        let tab = PaneSession {
            path: Some(path.clone()),
            ..PaneSession::default()
        };
        let mut groups = [restore_group(&[tab], 0, None, 0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let load = pump(&mut desk, &mut groups);
        assert!(matches!(load.as_slice(), [Request::Load { .. }]));
        groups[0].want_checks();
        assert!(
            pump(&mut desk, &mut groups).is_empty(),
            "no check before the text"
        );
        for request in load {
            desk.answer(serve(request), &mut groups, 2);
        }
        let check = pump(&mut desk, &mut groups);
        assert!(matches!(check.as_slice(), [Request::Check { .. }]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_look_for_a_hold_repeats_while_the_lane_has_work_the_desk_does_not_count() {
        // A tree edit made in the vault left is still queued at the first look, so
        // no call has held the lane yet, and the desk counts nothing in flight.
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        desk.switched(t0);
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| Look::Busy);
        assert_eq!(desk.check_at(), Some(t0 + HELD_AFTER * 2));
        desk.check_held(t0 + HELD_AFTER * 2, &mut groups, &mut |_| Look::Idle);
        assert_eq!(desk.check_at(), None);
    }

    #[test]
    fn a_tab_whose_text_is_not_read_yet_follows_an_outside_rename() {
        let moved = |from: &Path, to: &Path| Moved {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        };
        // The rename lands before the tab's read goes out, and after.
        for read_sent in [false, true] {
            let dir = temp_dir(&format!("follow-unread-{read_sent}"));
            let (a, b) = (dir.join("a.md"), dir.join("b.md"));
            std::fs::write(&a, "mine\n").unwrap();
            let tab = PaneSession {
                path: Some(a.clone()),
                ..PaneSession::default()
            };
            let mut groups = [restore_group(&[tab], 0, None, 0), PaneGroup::with_seed(1)];
            let mut desk = FileDesk::default();
            let read = match read_sent {
                true => pump(&mut desk, &mut groups),
                false => Vec::new(),
            };
            std::fs::rename(&a, &b).unwrap();
            assert!(groups[0].want_follows(&[moved(&a, &b)]));
            let follow = pump(&mut desk, &mut groups);
            assert!(
                matches!(follow.as_slice(), [Request::Follow { known: None, .. }]),
                "the read waits for the move: {read_sent}"
            );
            // The lane answers in the order it was asked: a read sent first finds
            // nothing at the old name.
            for request in read.into_iter().chain(follow) {
                desk.answer(serve(request), &mut groups, 2);
            }
            assert_eq!(groups[0].path.as_deref(), Some(b.as_path()));
            desk.serve_inline(&mut groups, 0);
            assert_eq!(groups[0].text.text(), "mine\n", "read sent: {read_sent}");
            assert!(!groups[0].text.is_modified());
            assert!(!a.exists(), "nothing is made at the old name");
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn reads_asked_under_a_link_answer_after_the_vault_takes_its_real_path() {
        let dir = std::fs::canonicalize(temp_dir("carry-in-flight")).unwrap();
        let (real, link) = (dir.join("real"), dir.join("link"));
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        std::fs::write(real.join("a.md"), "a\n").unwrap();
        std::fs::write(real.join("b.md"), "b\n").unwrap();
        // The window is at the link. The note b is read, renamed outside the editor,
        // and asked to follow; the note a is opened, and its read is asked for.
        let tab = PaneSession {
            path: Some(link.join("b.md")),
            ..PaneSession::default()
        };
        let mut groups = [
            restore_group(&[tab], 0, Some(&link), 0),
            PaneGroup::with_seed(1),
        ];
        let mut desk = FileDesk::default();
        desk.serve_inline(&mut groups, 0);
        std::fs::rename(real.join("b.md"), real.join("c.md")).unwrap();
        assert!(groups[0].want_follows(&[Moved {
            from: link.join("b.md"),
            to: link.join("c.md"),
        }]));
        groups[0].open_or_focus(&link.join("a.md"), Opening::Keep);
        let asked = pump(&mut desk, &mut groups);
        assert_eq!(asked.len(), 2, "a follow and a read are in flight");
        // The link resolves, and the tabs go on under the folder's real path.
        let [old_a, old_b] = groups;
        let mut groups = [
            restore_group(&[], 0, Some(&real), old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        groups[0].carry(old_a, &link, &real);
        groups[1].carry(old_b, &link, &real);
        desk.rename_root(&link, &real);
        for request in asked {
            desk.answer(serve(request), &mut groups, 2);
        }
        desk.serve_inline(&mut groups, 0);
        let open: Vec<(Option<PathBuf>, String)> = groups[0]
            .docs()
            .map(|d| (d.path.clone(), d.text.text()))
            .collect();
        assert_eq!(
            open,
            [
                (Some(real.join("c.md")), "b\n".to_string()),
                (Some(real.join("a.md")), "a\n".to_string()),
            ]
        );
        assert!(
            !real.join("b.md").exists(),
            "nothing is made at the old name"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_held_for_its_save_goes_on_under_the_real_path() {
        let dir = std::fs::canonicalize(temp_dir("carry-departing")).unwrap();
        let (real, link) = (dir.join("real"), dir.join("link"));
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        std::fs::write(real.join("a.md"), "a\n").unwrap();
        // A tab closed under the link with its save still to go, and a tab left
        // behind by an earlier vault.
        let mut groups = open(&link.join("a.md"));
        groups[0].active_doc_mut().text.insert_str("edited ");
        groups[0].want_saves();
        let mut desk = FileDesk::default();
        let closed = groups[0].detach(0).expect("the tab");
        desk.depart(closed, 0);
        let elsewhere = PathBuf::from("/home/user/other/b.md");
        desk.depart(EditorPane::pending(&elsewhere, PendingView::default()), 0);
        desk.rename_root(&link, &real);
        let held: Vec<Option<&Path>> = desk.departing().map(|d| d.path.as_deref()).collect();
        assert_eq!(held, [Some(real.join("a.md").as_path()), Some(&*elsewhere)]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_typed_into_while_its_move_is_checked_stays_at_its_name() {
        let dir = temp_dir("follow-typed");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        std::fs::write(&a, "mine\n").unwrap();
        let tab = PaneSession {
            path: Some(a.clone()),
            ..PaneSession::default()
        };
        let mut groups = [restore_group(&[tab], 0, None, 0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let read = pump(&mut desk, &mut groups);
        std::fs::rename(&a, &b).unwrap();
        assert!(groups[0].want_follows(&[Moved {
            from: a.clone(),
            to: b.clone(),
        }]));
        let follow = pump(&mut desk, &mut groups);
        // The read finds nothing at the old name, so the tab shows an empty note,
        // and the user types into it before the move's check answers.
        for request in read {
            desk.answer(serve(request), &mut groups, 2);
        }
        groups[0].active_doc_mut().text.insert_str("new");
        for request in follow {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(groups[0].path.as_deref(), Some(a.as_path()));
        assert_eq!(groups[0].text.text(), "new");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "mine\n");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_note_being_written_where_no_file_was_stays_at_its_name() {
        let dir = temp_dir("follow-new-note");
        let (a, b) = (dir.join("a.md"), dir.join("b.md"));
        let mut groups = open(&a);
        groups[0].active_doc_mut().text.insert_str("draft");
        // Another file is made at the name and moved away.
        std::fs::write(&b, "other\n").unwrap();
        let moves = [Moved {
            from: a.clone(),
            to: b.clone(),
        }];
        assert!(!groups[0].want_follows(&moves));
        assert_eq!(groups[0].path.as_deref(), Some(a.as_path()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tree_edit_on_a_thread_the_lane_left_makes_way_and_still_answers() {
        let dir = temp_dir("left-edit");
        let (old_vault, new_vault) = (dir.join("old"), dir.join("new"));
        let notes = old_vault.join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        std::fs::create_dir_all(&new_vault).unwrap();
        std::fs::write(notes.join("a.md"), "a\n").unwrap();
        let mut old = open(&notes.join("a.md"));
        let mut desk = FileDesk::default();
        // A folder's rename goes out, and then the note inside it is edited: its
        // save waits for the rename's answer.
        let journal = old_vault.join("journal");
        let rename = EntryOp::Rename {
            from: notes.clone(),
            to: journal.clone(),
            is_dir: true,
        };
        let renaming = desk.start_entry(rename.clone()).unwrap();
        let mut out = pump(&mut desk, &mut old);
        assert!(matches!(out.as_slice(), [Request::Entry { .. }]));
        old[0].active_doc_mut().text.insert_str("edited ");
        old[0].want_saves();
        // The vault is switched with the rename still out on storage that does not
        // answer. The edit is not handed back, and holds the tree for now.
        let [old_a, old_b] = old;
        let mut groups = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let t0 = Instant::now();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        assert_eq!(desk.switched(t0), None);
        assert!(desk.entry_pending());
        assert!(!desk.check_held(t0, &mut groups, &mut |_| Look::Replaced));
        // The lane moves to a new thread, and the tree takes its next edit, which
        // goes out there.
        assert!(desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| { Look::Replaced }));
        assert!(!desk.entry_pending());
        let made = EntryOp::NewNote(new_vault.join("b.md"));
        let making = desk.start_entry(made.clone()).unwrap();
        let mut fresh = pump(&mut desk, &mut groups);
        assert!(
            matches!(fresh.as_slice(), [Request::Entry { op, .. }] if *op == making),
            "the note left inside the rename keeps its save back"
        );
        let Some(Answer::EntryDone { op, result }) = fresh.pop().map(serve) else {
            panic!("the new note's answer");
        };
        assert_eq!(desk.entry_done(op, &result, &mut groups), Some(made));
        assert!(new_vault.join("b.md").exists());
        // The storage answers at last: the rename is made, the note held for its
        // save follows it, and the save is written at the new path.
        let Some(Answer::EntryDone { op, result }) = out.pop().map(serve) else {
            panic!("the rename's answer");
        };
        assert_eq!(op, renaming);
        assert_eq!(desk.entry_done(op, &result, &mut groups), Some(rename));
        desk.serve_inline(&mut groups, 0);
        assert_eq!(desk.saving(&groups), 0);
        assert_eq!(
            std::fs::read_to_string(journal.join("a.md")).unwrap(),
            "edited a\n"
        );
        assert!(!notes.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_lane_held_by_the_vault_left_does_not_hold_the_new_vaults_tabs() {
        let dir = temp_dir("held");
        let old_note = dir.join("old.md");
        std::fs::write(&old_note, "old\n").unwrap();
        let mut old = open(&old_note);
        old[0].active_doc_mut().text.insert_str("edited ");
        old[0].want_saves();
        let tabs: Vec<PaneSession> = (0..5)
            .map(|i| {
                let path = dir.join(format!("n{i}.md"));
                std::fs::write(&path, format!("{i}\n")).unwrap();
                PaneSession {
                    path: Some(path),
                    ..PaneSession::default()
                }
            })
            .collect();
        let [old_a, old_b] = old;
        let mut groups = [
            restore_group(&tabs, 0, None, old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(t0);
        // The open vault's loads go ahead of the old vault's save, which keeps the
        // generation it left under, so a call for it is known to hold the lane for
        // a vault left.
        let mut held = Vec::new();
        desk.pump(&mut groups, 0, t0, &mut |tag, request| {
            held.push((tag, request));
            Ok(())
        });
        let tags: Vec<(u64, bool)> = held
            .iter()
            .map(|(tag, r)| (*tag, matches!(r, Request::Save(_))))
            .collect();
        assert_eq!(
            tags,
            [(1, false), (1, false), (1, false), (1, false), (0, true)]
        );
        // The save holds the thread past the limit, and the lane moves to a new
        // one. The loads go again there, within the cap the held ones no longer
        // count against.
        let mut asked = Vec::new();
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |vault| {
            asked.push(vault);
            Look::Replaced
        });
        assert_eq!(asked, [1]);
        let mut fresh = Vec::new();
        desk.pump(&mut groups, 0, t0 + HELD_AFTER, &mut |_, request| {
            fresh.push(request);
            Ok(())
        });
        assert_eq!(fresh.len(), MAX_LOADS);
        assert!(fresh.iter().all(|r| matches!(r, Request::Load { .. })));
        let (old_save, old_loads): (Vec<Request>, Vec<Request>) = held
            .into_iter()
            .map(|(_, request)| request)
            .partition(|r| matches!(r, Request::Save(_)));
        // The old thread's loads answer first, for requests asked again: they
        // change nothing.
        for request in old_loads {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert!(groups[0].docs().all(|d| !d.is_ready()));
        for request in fresh {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert!(desk.idle(), "the held save is no longer counted");
        desk.serve_inline(&mut groups, 0);
        assert!(groups[0].docs().all(EditorPane::is_ready));
        assert_eq!(groups[0].text.text(), "0\n");
        // The old storage answers at last, and its save lands.
        for request in old_save {
            desk.answer(serve(request), &mut groups, 2);
        }
        assert_eq!(std::fs::read_to_string(&old_note).unwrap(), "edited old\n");
        assert!(desk.departing().next().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tab_back_from_the_vault_left_keeps_its_tag_and_is_watched_for_a_hold() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("back-from-left");
        let locked = dir.join("locked");
        std::fs::create_dir_all(&locked).unwrap();
        let note = locked.join("n.md");
        std::fs::write(&note, "n\n").unwrap();
        let mut old = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        old[1].open_loaded(&note);
        old[1].active_doc_mut().text.insert_str("edited ");
        old[1].want_saves();
        let [old_a, old_b] = old;
        let mut groups = [
            PaneGroup::with_seed(old_a.next_seed()),
            PaneGroup::with_seed(old_b.next_seed()),
        ];
        let mut desk = FileDesk::default();
        let t0 = Instant::now();
        desk.leave(old_a, 0);
        desk.leave(old_b, 1);
        desk.switched(t0);
        // The save fails with the second pane hidden, and the tab comes back into
        // the shown one.
        let sent = pump(&mut desk, &mut groups);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let mut settled = Settled::default();
        for request in sent {
            settled.merge(desk.answer(serve(request), &mut groups, 1));
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(settled.returned);
        assert_eq!((groups[0].tab_count(), groups[1].tab_count()), (1, 0));
        // With nothing left on the lane's thread the look for a hold lapses.
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| Look::Idle);
        assert_eq!(desk.check_at(), None);
        // The retry goes out under the vault the note came from, and the look is
        // due again.
        groups[0].want_saves();
        let t1 = t0 + HELD_AFTER * 3;
        let mut tags = Vec::new();
        desk.pump(&mut groups, 0, t1, &mut |tag, request| {
            tags.push((tag, matches!(request, Request::Save(_))));
            Ok(())
        });
        assert_eq!(tags, [(0, true)]);
        assert_eq!(desk.check_at(), Some(t1 + HELD_AFTER));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn at_most_four_loads_are_outstanding_and_the_clicked_tab_is_next() {
        let dir = temp_dir("loads");
        let tabs: Vec<PaneSession> = (0..10)
            .map(|i| {
                let path = dir.join(format!("n{i}.md"));
                std::fs::write(&path, format!("{i}\n")).unwrap();
                PaneSession {
                    path: Some(path),
                    ..PaneSession::default()
                }
            })
            .collect();
        let mut groups = [restore_group(&tabs, 0, None, 0), PaneGroup::with_seed(1)];
        let mut desk = FileDesk::default();
        let sent = pump(&mut desk, &mut groups);
        let paths: Vec<&Path> = sent
            .iter()
            .filter_map(|r| match r {
                Request::Load { path, .. } => Some(path.as_path()),
                _ => None,
            })
            .collect();
        assert_eq!(paths.len(), MAX_LOADS);
        assert_eq!(paths[0], dir.join("n0.md"), "the active tab first");
        // The user clicks the eighth tab while four loads are out.
        groups[0].activate(7);
        assert!(pump(&mut desk, &mut groups).is_empty());
        let mut sent = sent.into_iter();
        desk.answer(serve(sent.next().unwrap()), &mut groups, 2);
        let next = pump(&mut desk, &mut groups);
        assert!(
            matches!(next.as_slice(), [Request::Load { path, .. }] if *path == dir.join("n7.md"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_search_hit_opened_in_a_note_still_loading_lands_when_its_text_arrives() {
        let dir = temp_dir("hit-pending");
        let path = dir.join("n.md");
        std::fs::write(&path, "first line\nsecond target\n").unwrap();
        let mut doc = EditorPane::pending(&path, PendingView::default());
        doc.place_cursor(18);
        assert_eq!(doc.text.cursor(), 0, "no text to place it in yet");
        doc.serve_inline();
        assert_eq!(doc.text.cursor(), 18, "on the match");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_place_past_the_end_clamps_when_the_text_arrives() {
        let dir = temp_dir("pending");
        let path = dir.join("n.md");
        std::fs::write(&path, "abc\n").unwrap();
        let mut doc = EditorPane::pending(
            &path,
            PendingView {
                cursor: Some(99),
                ..PendingView::default()
            },
        );
        doc.serve_inline();
        assert_eq!(doc.text.cursor(), 4, "the caret clamps into the text");
        std::fs::remove_dir_all(&dir).ok();
    }
}
