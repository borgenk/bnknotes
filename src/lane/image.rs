//! The image lane: the thread that reads and decodes the pictures notes embed.
//! ImageDesk, on the frame side, hands the stores' wants to it, at most MAX_DECODES
//! at a time with the notes on screen first.

use std::path::PathBuf;
use std::time::Instant;

use crate::lane::{HELD_AFTER, Look, Outbox, disk};
use crate::pane::{DocId, EditorPane, PaneGroup};
use crate::render::image::{Image, Limits, Want};

/// The request queue: the decodes in flight, and room above them for a paste's
/// decode and a copy's read.
pub(crate) const QUEUE: usize = 16;
/// Answers waiting for the frame thread before the lane waits for it.
pub(crate) const ANSWERS: usize = 16;
/// Decodes in flight on the lane at once.
pub(crate) const MAX_DECODES: usize = 8;
/// Pastes on their way at once, from the decode of their bytes to the write of
/// their file, each holding its bytes and its decoded picture.
const MAX_PASTES: usize = 4;
const _: () = assert!(
    QUEUE >= MAX_DECODES + MAX_PASTES + 2,
    "room for the pastes and the copies"
);
/// The largest picture file the lane reads. A larger one is refused before a byte
/// of it is read.
pub(crate) const MAX_PICTURE_BYTES: u64 = 64 * 1024 * 1024;

/// The store an answer goes back to: the document that holds it. An answer for a
/// document that has closed is dropped.
pub(crate) type StoreId = DocId;

pub(crate) enum Request {
    /// Decode the first of candidates that is a picture, for key in store's
    /// epoch. ticket counts the decode on the desk.
    Decode {
        store: StoreId,
        key: String,
        epoch: u32,
        ticket: u32,
        candidates: Vec<PathBuf>,
        limits: Limits,
    },
    /// Decode a pasted picture's bytes, before they are written.
    DecodeBytes {
        op: u32,
        bytes: Vec<u8>,
        limits: Limits,
    },
    /// Read a picture file's bytes, for Copy image.
    Bytes { op: u32, path: PathBuf },
    /// Resolve a picture file's path, for Copy image path.
    RealPath { op: u32, path: PathBuf },
}

/// What a decode found.
pub(crate) enum Decoded {
    /// The picture, and the file it was read from.
    Found(Image, PathBuf),
    /// No candidate file exists.
    Missing,
    /// No candidate that exists could be read as a picture: the last reason.
    Failed(String),
}

pub(crate) enum Answer {
    Decoded {
        store: StoreId,
        key: String,
        epoch: u32,
        ticket: u32,
        result: Decoded,
    },
    /// The pasted bytes, handed back with their picture for the write.
    BytesDecoded {
        op: u32,
        result: Result<(Image, Vec<u8>), String>,
    },
    Bytes {
        op: u32,
        result: Result<Vec<u8>, String>,
    },
    RealPath {
        op: u32,
        result: Result<PathBuf, String>,
    },
}

/// Do one request's work.
pub(crate) fn serve(request: Request) -> Answer {
    match request {
        Request::Decode {
            store,
            key,
            epoch,
            ticket,
            candidates,
            limits,
        } => Answer::Decoded {
            store,
            key,
            epoch,
            ticket,
            result: decode_first(&candidates, limits),
        },
        Request::DecodeBytes { op, bytes, limits } => Answer::BytesDecoded {
            op,
            result: decode_bytes(&bytes, limits).map(|image| (image, bytes)),
        },
        Request::Bytes { op, path } => Answer::Bytes {
            op,
            result: read_bytes(&path),
        },
        Request::RealPath { op, path } => Answer::RealPath {
            op,
            result: real_path(&path),
        },
    }
}

pub(crate) struct Core;

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        out.send(serve(request));
    }
}

/// Decode the first of candidates that is a picture under limits. A missing file
/// is passed over. So is one that is too large, not a regular file, or not a
/// picture, with its reason kept, so a later candidate can still answer.
pub(crate) fn decode_first(candidates: &[PathBuf], limits: Limits) -> Decoded {
    let mut failed = None;
    for path in candidates {
        match disk::read_regular(path, MAX_PICTURE_BYTES) {
            Ok(None) => {}
            Ok(Some((bytes, _))) => match Image::decode(&bytes, limits) {
                Ok(image) => return Decoded::Found(image, path.clone()),
                Err(e) => failed = Some(e.to_string()),
            },
            Err(e) => failed = Some(e.to_string()),
        }
    }
    failed.map_or(Decoded::Missing, Decoded::Failed)
}

pub(crate) fn decode_bytes(bytes: &[u8], limits: Limits) -> Result<Image, String> {
    Image::decode(bytes, limits).map_err(|e| e.to_string())
}

/// The bytes of the picture file at path, under the same cap a decode reads at.
pub(crate) fn read_bytes(path: &std::path::Path) -> Result<Vec<u8>, String> {
    match disk::read_regular(path, MAX_PICTURE_BYTES) {
        Ok(Some((bytes, _))) => Ok(bytes),
        Ok(None) => Err(format!("{} is gone", path.display())),
        Err(e) => Err(e.to_string()),
    }
}

/// The absolute path of the file at path, with symlinks and climbs resolved.
pub(crate) fn real_path(path: &std::path::Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| e.to_string())
}

/// Hands a request made under a vault generation to the lane, or back when its
/// queue has no room.
pub(crate) type ToLane<'a> = dyn FnMut(u64, Request) -> Result<(), Request> + 'a;

/// One decode in flight on the lane's current thread.
struct Sent {
    store: StoreId,
    key: String,
    ticket: u32,
}

/// What a copy puts on the clipboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Copying {
    /// The picture file's bytes.
    Picture,
    /// The picture file's path, as text.
    Path,
}

/// A pasted picture whose bytes are decoding: where its file and its embed go once
/// they have.
pub(crate) struct Paste {
    pub doc: DocId,
    /// The text version and the selection the paste was made over, if any.
    pub replaces: Option<(u64, (usize, usize))>,
    pub vault: PathBuf,
    /// The local time of the paste, YYYYMMDDHHMMSS.
    pub stamp: String,
}

/// A pasted picture on its way into a note.
struct Pending {
    op: u32,
    /// The paste, until its bytes are decoded and its write is asked for.
    paste: Option<Paste>,
    /// Whether its request is on a thread its lane has left. It may still answer,
    /// and no longer counts against MAX_PASTES.
    left: bool,
}

/// The frame side of the image lane: the decodes in flight on its thread, and the
/// copies and pastes waiting for their answers.
#[derive(Default)]
pub(crate) struct ImageDesk {
    sent: Vec<Sent>,
    /// The wants taken from a store and not yet sent, reused across passes.
    wants: Vec<Want>,
    /// The vault generation, counted by switches, that every request carries.
    vault: u64,
    /// When to look next whether a call made for a vault left behind holds the
    /// lane: set at a switch, and kept while the lane's thread has requests left to
    /// serve.
    held_check: Option<Instant>,
    next_ticket: u32,
    next_op: u32,
    /// The latest copy asked for. An earlier one's answer is dropped.
    copy: Option<u32>,
    /// The pasted pictures decoding on this lane or being written on the file
    /// lane. Past the MAX_PASTES that count, it holds only those on threads the
    /// lanes have left, which the cap on such threads bounds.
    pastes: Vec<Pending>,
}

impl ImageDesk {
    /// Send the stores' wants, the documents on screen first, at most MAX_DECODES
    /// in flight. A want the queue has no room for goes back to its store. A
    /// document back from a vault the window has left asks under that vault.
    pub fn pump(
        &mut self,
        groups: &mut [PaneGroup],
        shown: usize,
        now: Instant,
        send: &mut ToLane,
    ) {
        for g in 0..shown.min(groups.len()) {
            if !self.offer(groups[g].active_doc_mut(), now, send) {
                return;
            }
        }
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
            if !self.offer(doc, now, send) {
                return;
            }
        }
    }

    /// Send doc's wants within the cap. False once nothing more goes out this pass.
    fn offer(&mut self, doc: &mut EditorPane, now: Instant, send: &mut ToLane) -> bool {
        let tag = doc.vault_tag(self.vault);
        while doc.images.has_wants() {
            let room = MAX_DECODES.saturating_sub(self.sent.len());
            if room == 0 {
                return false;
            }
            doc.images.take_wants(&mut self.wants, room);
            let limits = doc.images.limits();
            let mut wants = std::mem::take(&mut self.wants);
            let mut full = false;
            for want in wants.drain(..) {
                if full {
                    doc.images.want_again(&want.key);
                    continue;
                }
                let ticket = self.next_ticket;
                let key = want.key.clone();
                let request = Request::Decode {
                    store: doc.id,
                    key: want.key,
                    epoch: want.epoch,
                    ticket,
                    candidates: want.candidates,
                    limits,
                };
                match send(tag, request) {
                    Ok(()) => {
                        if tag != self.vault {
                            self.held_check.get_or_insert(now + HELD_AFTER);
                        }
                        self.next_ticket = ticket.wrapping_add(1);
                        self.sent.push(Sent {
                            store: doc.id,
                            key,
                            ticket,
                        });
                    }
                    Err(_) => {
                        full = true;
                        doc.images.want_again(&key);
                    }
                }
            }
            self.wants = wants;
            if full {
                return false;
            }
        }
        true
    }

    /// Take a decode's answer to its store: the picture arrives, or the key is
    /// recorded as missing. Returns whether a document changed.
    pub fn decoded(
        &mut self,
        store: StoreId,
        key: &str,
        epoch: u32,
        ticket: u32,
        result: Decoded,
        groups: &mut [PaneGroup],
    ) -> bool {
        if let Some(k) = self.sent.iter().position(|s| s.ticket == ticket) {
            self.sent.swap_remove(k);
        }
        let Some(doc) = groups.iter_mut().find_map(|g| g.doc_by_id_mut(store)) else {
            return false;
        };
        let found = match result {
            Decoded::Found(image, source) => Some((image, source)),
            Decoded::Missing => None,
            Decoded::Failed(why) => {
                eprintln!("bnknotes: could not show the picture {key}: {why}");
                None
            }
        };
        doc.picture_arrived(key, epoch, found)
    }

    /// The vault changed at now: a decode made for the one left may hold the lane,
    /// and is looked at once HELD_AFTER has run.
    pub fn switched(&mut self, now: Instant) {
        self.vault = self.vault.wrapping_add(1);
        self.held_check = Some(now + HELD_AFTER);
    }

    /// When the frame loop should call check_held next.
    pub fn check_at(&self) -> Option<Instant> {
        self.held_check
    }

    /// When due, look for a call that holds the lane for a vault the window has
    /// left; look moves the lane to a new thread when one has, and the decodes in
    /// flight are wanted again there. Repeats while the thread has requests left.
    pub fn check_held(
        &mut self,
        now: Instant,
        groups: &mut [PaneGroup],
        look: &mut dyn FnMut(u64) -> Look,
    ) {
        if !self.held_check.is_some_and(|at| now >= at) {
            return;
        }
        let found = look(self.vault);
        self.held_check = (found != Look::Idle).then_some(now + HELD_AFTER);
        if found != Look::Replaced {
            return;
        }
        for sent in self.sent.drain(..) {
            if let Some(doc) = groups.iter_mut().find_map(|g| g.doc_by_id_mut(sent.store)) {
                doc.images.want_again(&sent.key);
            }
        }
        // A paste's bytes went with its request, so its decode stays with the old
        // thread.
        for pending in self.pastes.iter_mut().filter(|p| p.paste.is_some()) {
            pending.left = true;
        }
    }

    /// The file lane moved to a new thread: the pictures being written stay with
    /// the old one.
    pub fn file_lane_moved(&mut self) {
        for pending in self.pastes.iter_mut().filter(|p| p.paste.is_none()) {
            pending.left = true;
        }
    }

    fn op(&mut self) -> u32 {
        let op = self.next_op;
        self.next_op = op.wrapping_add(1);
        op
    }

    /// Ask for the picture file at path, or its real path, for the clipboard. It
    /// replaces any copy still waiting. False when the lane's queue has no room.
    pub fn copy(&mut self, path: PathBuf, what: Copying, send: &mut ToLane) -> bool {
        let op = self.op();
        let request = match what {
            Copying::Picture => Request::Bytes { op, path },
            Copying::Path => Request::RealPath { op, path },
        };
        let sent = send(self.vault, request).is_ok();
        self.copy = sent.then_some(op);
        sent
    }

    /// Whether op is the latest copy, taking it.
    pub fn copied(&mut self, op: u32) -> bool {
        self.copy.take_if(|latest| *latest == op).is_some()
    }

    /// Drop the copy still waiting, so its answer sets nothing: the clipboard was
    /// set since, or the window lost the keyboard.
    pub fn cancel_copy(&mut self) {
        self.copy = None;
    }

    /// Send a pasted picture's bytes to be decoded before they are written, or say
    /// why not: MAX_PASTES are on their way already, or the lane's queue has no
    /// room.
    pub fn paste(
        &mut self,
        paste: Paste,
        bytes: Vec<u8>,
        limits: Limits,
        send: &mut ToLane,
    ) -> Result<(), &'static str> {
        if self.pasting() >= MAX_PASTES {
            return Err("four pasted pictures are still being decoded or written");
        }
        let op = self.op();
        let request = Request::DecodeBytes { op, bytes, limits };
        send(self.vault, request).map_err(|_| "the image lane is busy")?;
        self.pastes.push(Pending {
            op,
            paste: Some(paste),
            left: false,
        });
        Ok(())
    }

    /// The paste whose bytes op decoded, its write asked for next. It counts
    /// against MAX_PASTES until paste_done.
    pub fn pasted(&mut self, op: u32) -> Option<Paste> {
        let pending = self.pastes.iter_mut().find(|p| p.op == op)?;
        let paste = pending.paste.take()?;
        pending.left = false;
        Some(paste)
    }

    /// Paste op, taken by pasted, is written, or failed before its write.
    pub fn paste_done(&mut self, op: u32) {
        self.pastes.retain(|p| p.op != op);
    }

    /// How many pasted pictures are decoding or being written, their embeds not
    /// yet in a note. One on a thread its lane has left is not counted: storage
    /// that never answers would hold its place for good.
    pub fn pasting(&self) -> usize {
        self.pastes.iter().filter(|p| !p.left).count()
    }

    /// Pump and answer the decodes inline, the lane's work run on this thread,
    /// until the stores want nothing more. Returns whether a document changed.
    #[cfg(test)]
    pub fn serve_inline(&mut self, groups: &mut [PaneGroup]) -> bool {
        let mut changed = false;
        loop {
            let mut sent = Vec::new();
            self.pump(groups, groups.len(), Instant::now(), &mut |_, request| {
                sent.push(request);
                Ok(())
            });
            if sent.is_empty() {
                return changed;
            }
            for request in sent {
                if let Answer::Decoded {
                    store,
                    key,
                    epoch,
                    ticket,
                    result,
                } = serve(request)
                {
                    changed |= self.decoded(store, &key, epoch, ticket, result, groups);
                }
            }
        }
    }
}

/// Fulfill every want of store inline, the lane's decode run on this thread, so a
/// test sees the store as the lane leaves it.
#[cfg(test)]
pub(crate) fn load(store: &mut crate::render::image::ImageStore) {
    let mut wants = Vec::new();
    while store.has_wants() {
        store.take_wants(&mut wants, usize::MAX);
        for want in wants.drain(..) {
            let found = match decode_first(&want.candidates, store.limits()) {
                Decoded::Found(image, source) => Some((image, source)),
                Decoded::Missing | Decoded::Failed(_) => None,
            };
            store.fulfill(&want.key, want.epoch, found);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path;
    use std::time::Duration;

    use crate::lane::image::*;
    use crate::render::image::{ImageStore, Lookup, Waiting};

    // A 2x2 PNG and a 16x16 JPEG.
    const TINY_PNG: &[u8] = include_bytes!("../../testdata/images/tiny.png");
    const TINY_JPEG: &[u8] = include_bytes!("../../testdata/images/tiny.jpg");

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bnknotes-image-lane-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A store for a note in vault/notes, with key looked up and answered by the
    /// lane's decode, run inline.
    fn loaded(vault: &Path, key: &str) -> ImageStore {
        let mut store = ImageStore::new(Some(vault.join("notes")));
        store.set_vault(Some(vault.to_path_buf()));
        store.ensure(key, Waiting::Placeholder);
        load(&mut store);
        store
    }

    #[test]
    fn candidates_are_tried_in_order() {
        let vault = temp_dir("order");
        let places = [
            vault.join("notes"),
            vault.clone(),
            vault.join("attachments"),
            vault.join("assets"),
            vault.join("@attachment"),
        ];
        for place in &places {
            std::fs::create_dir_all(place).unwrap();
            std::fs::write(place.join("cat.png"), TINY_PNG).unwrap();
        }
        // Each place answers while it holds the picture, and the next one once it
        // does not.
        for place in &places {
            let store = loaded(&vault, "cat.png");
            assert_eq!(
                store.source("cat.png"),
                Some(place.join("cat.png").as_path())
            );
            std::fs::remove_file(place.join("cat.png")).unwrap();
        }
        assert_eq!(loaded(&vault, "cat.png").lookup("cat.png"), Lookup::Missing);
        std::fs::remove_dir_all(&vault).ok();
    }

    #[test]
    fn a_file_that_is_not_a_picture_is_passed_over_for_the_next() {
        let dir = temp_dir("not-a-picture");
        let (text, pic) = (dir.join("a.png"), dir.join("b.png"));
        std::fs::write(&text, b"not an image").unwrap();
        std::fs::write(&pic, TINY_PNG).unwrap();
        let limits = Limits::default();
        assert!(matches!(
            decode_first(&[text.clone(), pic.clone()], limits),
            Decoded::Found(image, from) if from == pic && image.width == 2
        ));
        assert!(matches!(
            decode_first(std::slice::from_ref(&text), limits),
            Decoded::Failed(_)
        ));
        assert!(matches!(
            decode_first(&[dir.join("none.png")], limits),
            Decoded::Missing
        ));
        // A folder is not a picture either.
        assert!(matches!(
            decode_first(std::slice::from_ref(&dir), limits),
            Decoded::Failed(_)
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_picture_file_over_the_size_cap_is_refused_before_it_is_read() {
        let dir = temp_dir("cap");
        let big = dir.join("big.png");
        // A real picture padded, sparsely, to one byte past the cap.
        let mut f = std::fs::File::create(&big).unwrap();
        f.write_all(TINY_PNG).unwrap();
        f.set_len(MAX_PICTURE_BYTES + 1).unwrap();
        drop(f);
        let limits = Limits::default();
        // Read in full, the bytes are a picture the decoder takes.
        assert!(Image::decode(&std::fs::read(&big).unwrap(), limits).is_ok());
        match decode_first(std::slice::from_ref(&big), limits) {
            Decoded::Failed(why) => assert!(why.contains("larger than 64 MiB"), "{why}"),
            _ => panic!("a picture file over the cap was taken"),
        }
        assert!(read_bytes(&big).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn copy_image_reads_the_file_that_answered_the_key() {
        let vault = temp_dir("copy");
        for folder in ["notes", "attachments", "img"] {
            std::fs::create_dir_all(vault.join(folder)).unwrap();
        }
        std::fs::write(vault.join("notes/cat.png"), b"not an image").unwrap();
        std::fs::write(vault.join("attachments/cat.png"), TINY_JPEG).unwrap();
        std::fs::write(vault.join("img/dog.jpg"), TINY_JPEG).unwrap();
        let store = loaded(&vault, "cat.png");
        // A picture appears where the search looks first. The copy still reads the
        // file the note draws.
        std::fs::write(vault.join("notes/cat.png"), TINY_PNG).unwrap();
        let source = store.source("cat.png").unwrap();
        let root = std::fs::canonicalize(&vault).unwrap();
        assert!(matches!(
            serve(Request::Bytes { op: 7, path: source.to_path_buf() }),
            Answer::Bytes { op: 7, result: Ok(bytes) } if bytes == TINY_JPEG
        ));
        assert_eq!(real_path(source), Ok(root.join("attachments/cat.png")));
        // A path that climbs out of the note's folder comes back without the climb.
        let store = loaded(&vault, "../img/dog.jpg");
        let source = store.source("../img/dog.jpg").unwrap();
        assert!(matches!(
            serve(Request::RealPath { op: 8, path: source.to_path_buf() }),
            Answer::RealPath { op: 8, result: Ok(path) } if path == root.join("img/dog.jpg")
        ));
        std::fs::remove_dir_all(&vault).ok();
    }

    /// Groups holding notes whose pictures are looked up and not decoded: in group
    /// 0 a tab behind with twenty and the active tab with three, and in group 1 one
    /// note with two.
    fn wanting(dir: &Path) -> [PaneGroup; 2] {
        let note = |name: &str, pictures: usize| {
            let text: String = (0..pictures)
                .map(|n| format!("![]({name}-{n}.png)\n"))
                .collect();
            let path = dir.join(format!("{name}.md"));
            std::fs::write(&path, text).unwrap();
            path
        };
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(100)];
        groups[0].open_loaded(&note("back", 20));
        groups[0].open_loaded(&note("front", 3));
        groups[1].open_loaded(&note("other", 2));
        for doc in groups.iter_mut().flat_map(PaneGroup::docs_mut) {
            doc.scan_images();
        }
        groups
    }

    fn pump(desk: &mut ImageDesk, groups: &mut [PaneGroup], shown: usize) -> Vec<Request> {
        let mut sent = Vec::new();
        desk.pump(groups, shown, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        sent
    }

    fn answer(desk: &mut ImageDesk, groups: &mut [PaneGroup], request: Request) {
        if let Answer::Decoded {
            store,
            key,
            epoch,
            ticket,
            result,
        } = serve(request)
        {
            desk.decoded(store, &key, epoch, ticket, result, groups);
        }
    }

    fn store_of(request: &Request) -> Option<StoreId> {
        match request {
            Request::Decode { store, .. } => Some(*store),
            _ => None,
        }
    }

    #[test]
    fn at_most_eight_decodes_are_outstanding_and_the_visible_note_goes_first() {
        let dir = temp_dir("desk");
        let mut groups = wanting(&dir);
        let (front, back) = (groups[0].id, groups[0].docs().next().unwrap().id);
        let mut desk = ImageDesk::default();
        let mut sent = pump(&mut desk, &mut groups, 1);
        assert_eq!(sent.len(), MAX_DECODES);
        let stores: Vec<_> = sent.iter().filter_map(store_of).collect();
        assert_eq!(stores[..3], [front; 3], "the note on screen first");
        assert!(stores[3..].iter().all(|&s| s == back), "then in tab order");
        assert!(pump(&mut desk, &mut groups, 1).is_empty(), "the cap holds");
        // An answer frees one place.
        answer(&mut desk, &mut groups, sent.remove(0));
        let mut more = pump(&mut desk, &mut groups, 1);
        assert_eq!(more.len(), 1);
        sent.append(&mut more);
        // A full queue hands a want back to its store, and it goes out later: once
        // everything is answered, no picture is left waiting.
        answer(&mut desk, &mut groups, sent.remove(0));
        let mut refused = 0;
        desk.pump(&mut groups, 1, Instant::now(), &mut |_, request| {
            refused += 1;
            Err(request)
        });
        assert_eq!(refused, 1);
        for request in sent {
            answer(&mut desk, &mut groups, request);
        }
        desk.serve_inline(&mut groups);
        for doc in groups.iter().flat_map(PaneGroup::docs) {
            let text = doc.text.text();
            for line in text.lines() {
                let key = &line[4..line.len() - 1];
                assert_eq!(doc.images.lookup(key), Lookup::Missing, "{key}");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tab_back_from_a_vault_left_asks_under_that_vault_and_is_watched_for_a_hold() {
        let dir = temp_dir("tab-back");
        let mut groups = wanting(&dir);
        let mut desk = ImageDesk::default();
        let t0 = Instant::now();
        desk.switched(t0);
        desk.check_held(t0 + HELD_AFTER, &mut groups, &mut |_| Look::Idle);
        assert_eq!(desk.check_at(), None, "nothing in flight to watch");
        // The note behind the front tab came back from the vault left at the switch.
        let back = groups[0].docs_mut().next().expect("the note behind");
        back.leave_vault(0);
        let back = back.id;
        let t1 = t0 + 2 * HELD_AFTER;
        let mut tags = Vec::new();
        desk.pump(&mut groups, 2, t1, &mut |tag, request| {
            tags.push((tag, store_of(&request)));
            Ok(())
        });
        assert!(tags.iter().any(|(_, store)| *store == Some(back)));
        for (tag, store) in &tags {
            let left = *store == Some(back);
            assert_eq!(*tag, if left { 0 } else { 1 }, "{store:?}");
        }
        assert_eq!(desk.check_at(), Some(t1 + HELD_AFTER));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_paste_counts_against_the_cap_until_its_file_is_written() {
        let mut desk = ImageDesk::default();
        let mut sent = Vec::new();
        let paste = |desk: &mut ImageDesk, sent: &mut Vec<Request>| {
            let paste = Paste {
                doc: DocId::from_raw(1),
                replaces: None,
                vault: PathBuf::from("/home/user/vault"),
                stamp: "20261206120000".to_string(),
            };
            desk.paste(
                paste,
                TINY_PNG.to_vec(),
                Limits::default(),
                &mut |_, request| {
                    sent.push(request);
                    Ok(())
                },
            )
            .is_ok()
        };
        for _ in 0..MAX_PASTES {
            assert!(paste(&mut desk, &mut sent));
        }
        assert!(
            !paste(&mut desk, &mut sent),
            "the cap holds while they decode"
        );
        let ops: Vec<u32> = sent
            .iter()
            .filter_map(|request| match request {
                Request::DecodeBytes { op, .. } => Some(*op),
                _ => None,
            })
            .collect();
        for op in &ops {
            assert!(desk.pasted(*op).is_some());
        }
        assert!(
            !paste(&mut desk, &mut sent),
            "and while their files are written"
        );
        desk.paste_done(ops[0]);
        assert!(paste(&mut desk, &mut sent), "a written one makes room");
        assert_eq!(desk.pasting(), MAX_PASTES);
    }

    #[test]
    fn pastes_on_a_thread_a_lane_left_make_room_and_still_land() {
        let mut desk = ImageDesk::default();
        let mut sent = Vec::new();
        let mut paste = |desk: &mut ImageDesk| {
            let paste = Paste {
                doc: DocId::from_raw(1),
                replaces: None,
                vault: PathBuf::from("/home/user/vault"),
                stamp: "20261206120000".to_string(),
            };
            let bytes = TINY_PNG.to_vec();
            desk.paste(paste, bytes, Limits::default(), &mut |_, request| {
                sent.push(request);
                Ok(())
            })
            .is_ok()
        };
        // Two decoded and out for their writes, two still decoding: the cap is met.
        let first = desk.next_op;
        for _ in 0..MAX_PASTES {
            assert!(paste(&mut desk));
        }
        let (writing, decoding) = ([first, first + 1], [first + 2, first + 3]);
        for op in writing {
            assert!(desk.pasted(op).is_some());
        }
        assert!(!paste(&mut desk));
        // The file lane moves off a thread that storage holds: the two writes stay
        // with that thread, and their places are free.
        desk.file_lane_moved();
        assert_eq!(desk.pasting(), 2);
        assert!(paste(&mut desk) && paste(&mut desk) && !paste(&mut desk));
        // The image lane moves too: every decode out stays with its old thread.
        desk.switched(Instant::now());
        let at = Instant::now() + HELD_AFTER;
        desk.check_held(at, &mut [], &mut |_| Look::Replaced);
        assert_eq!(desk.pasting(), 0);
        // A decode the old thread still answers goes on to its write, and counts
        // again until that is done. A write the old thread answers ends as any.
        assert!(desk.pasted(decoding[0]).is_some());
        assert_eq!(desk.pasting(), 1);
        desk.paste_done(decoding[0]);
        desk.paste_done(writing[0]);
        assert_eq!(desk.pasting(), 0);
        assert!(desk.pasted(writing[1]).is_none(), "a paste is decoded once");
    }

    #[test]
    fn a_replaced_lane_asks_again_for_the_decodes_it_held() {
        let dir = temp_dir("replaced");
        let mut groups = wanting(&dir);
        let mut desk = ImageDesk::default();
        let held = pump(&mut desk, &mut groups, 1);
        assert_eq!(held.len(), MAX_DECODES);
        let now = Instant::now();
        desk.switched(now);
        // Not looked at before the limit, and not moved while the lane is free.
        let mut asked = 0;
        desk.check_held(now, &mut groups, &mut |_| {
            asked += 1;
            Look::Replaced
        });
        assert_eq!(asked, 0);
        desk.check_held(now + HELD_AFTER, &mut groups, &mut |_| Look::Busy);
        assert!(pump(&mut desk, &mut groups, 1).is_empty());
        // Moved: the new thread is asked for what the old one holds, in the order the
        // stores wanted it.
        let later = now + HELD_AFTER * 2 + Duration::from_millis(1);
        desk.check_held(later, &mut groups, &mut |_| Look::Replaced);
        let resent = pump(&mut desk, &mut groups, 1);
        assert_eq!(resent.len(), MAX_DECODES);
        // The old thread's late answer still fills its key, and the second answer
        // for it is dropped.
        let key_of = |request: &Request| match request {
            Request::Decode { key, .. } => key.clone(),
            _ => String::new(),
        };
        let first = key_of(&held[0]);
        assert_eq!(first, key_of(&resent[0]));
        let mut held = held;
        answer(&mut desk, &mut groups, held.remove(0));
        assert_eq!(groups[0].images.lookup(&first), Lookup::Missing);
        let mut resent = resent;
        answer(&mut desk, &mut groups, resent.remove(0));
        assert_eq!(groups[0].images.lookup(&first), Lookup::Missing);
        assert_eq!(pump(&mut desk, &mut groups, 1).len(), 1, "one place freed");
        std::fs::remove_dir_all(&dir).ok();
    }
}
