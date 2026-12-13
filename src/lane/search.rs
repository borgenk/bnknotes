//! The search lane matches the palette's query against the notes the vault index
//! lists and sends the hits in batches. It keeps what the last query matched, for
//! one that only grew, and stops a scan once SearchDesk moves the generation.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::index::{Cut, Index, Listing, Progress};
use crate::lane::file::MAX_FILE_BYTES;
use crate::lane::vault::FolderListing;
use crate::lane::{HELD_AFTER, Look, Outbox, disk};
use crate::palette::{Palette, PaletteAction, PaletteRow};
use crate::search::{self, Cover, Hit, MAX_HITS, MIN_QUERY, Results, State};

/// The request queue. A query the lane has not started gives up as soon as it
/// starts, so a few are enough.
pub(crate) const QUEUE: usize = 4;
/// Answers waiting for the frame thread before the lane waits for it.
pub(crate) const ANSWERS: usize = 8;
/// Answers taken from the lane in one pass of the frame loop.
pub(crate) const PER_PASS: usize = 2;
/// Hits sent in one answer, unless one note holds more.
const BATCH: usize = 256;
/// How long a scan runs before it sends what it has, so the rows and the count
/// move while a long scan reads.
const PROGRESS_EVERY: Duration = Duration::from_millis(100);
/// Most bytes of note text kept between queries.
pub(crate) const KEPT_BYTES: usize = 64 * 1024 * 1024;
/// Most touched folders held for the next query. Past it every kept note goes.
const MAX_STALE: usize = 256;

/// The folders whose notes a query reads, in the index's walk order.
pub(crate) type NoteSet = Arc<[FolderListing]>;

pub(crate) struct Query {
    pub generation: u64,
    /// The vault generation the set was taken under.
    pub vault: u64,
    pub set: NoteSet,
    /// Counts the sets the desk has taken, so one number names one set.
    pub set_version: u64,
    pub query: String,
    /// The notes with unsaved edits, searched as their buffers.
    pub open: Vec<(PathBuf, String)>,
    /// The folders outside changes touched since the previous query.
    pub stale: Stale,
}

/// Folders whose notes changed outside the editor.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stale {
    Dirs(Vec<PathBuf>),
    All,
}

impl Default for Stale {
    fn default() -> Self {
        Self::Dirs(Vec::new())
    }
}

impl Stale {
    fn add(&mut self, dirs: &[PathBuf]) {
        for dir in dirs {
            let Self::Dirs(held) = self else {
                return;
            };
            if held.contains(dir) {
                continue;
            }
            if held.len() >= MAX_STALE {
                *self = Self::All;
                return;
            }
            held.push(dir.clone());
        }
    }

    fn merge(&mut self, other: Stale) {
        match other {
            Self::All => *self = Self::All,
            Self::Dirs(dirs) => self.add(&dirs),
        }
    }
}

pub(crate) enum Request {
    Query(Query),
    /// The palette closed: the kept notes go.
    Close,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    Hits {
        generation: u64,
        hits: Vec<Hit>,
        scanned: usize,
        of: usize,
    },
    Done {
        generation: u64,
        scanned: usize,
        of: usize,
        capped: bool,
    },
    Abandoned {
        generation: u64,
    },
}

/// The notes the last query matched, as the candidates for a longer one. A kept
/// note may no longer match, since a touched folder's notes are put back to be
/// checked, so a scan over them checks every one.
pub(crate) struct Kept {
    query: String,
    vault: u64,
    set_version: u64,
    notes: Vec<KeptNote>,
    bytes: usize,
    scanned: usize,
    /// The unsaved buffers the scan read in place of their files. A query with
    /// other buffers reads the whole set again.
    open: Vec<(PathBuf, String)>,
}

struct KeptNote {
    /// Its place in the set's note order.
    at: usize,
    path: PathBuf,
    /// The text it was scanned in, while the budget lasted. None is read again
    /// from the file.
    text: Option<String>,
}

impl Kept {
    /// Read the notes of dirs again: a kept one from its file, and one the scan
    /// passed and did not keep is put back to be checked.
    fn touched(&mut self, set: &[FolderListing], dirs: &[PathBuf]) {
        let dirs: HashSet<&Path> = dirs.iter().map(PathBuf::as_path).collect();
        let mut back = Vec::new();
        let mut at = 0;
        for folder in set {
            if at >= self.scanned {
                break;
            }
            if dirs.contains(&*folder.dir) {
                for (n, name) in (at..self.scanned).zip(note_names(&folder.listing)) {
                    match self.notes.binary_search_by_key(&n, |note| note.at) {
                        Ok(i) => {
                            if let Some(note) = self.notes.get_mut(i) {
                                note.text = None;
                            }
                        }
                        Err(_) => back.push(KeptNote {
                            at: n,
                            path: folder.dir.join(name),
                            text: None,
                        }),
                    }
                }
            }
            at += folder.listing.notes();
        }
        if !back.is_empty() {
            self.notes.extend(back);
            self.notes.sort_unstable_by_key(|note| note.at);
        }
        self.bytes = text_bytes(&self.notes);
    }
}

fn text_bytes(notes: &[KeptNote]) -> usize {
    notes
        .iter()
        .filter_map(|note| note.text.as_ref())
        .map(String::len)
        .sum()
}

/// The names of a listing's notes, in its order.
fn note_names(listing: &Listing) -> impl Iterator<Item = &str> {
    listing
        .iter()
        .filter(|&(_, is_dir)| !is_dir)
        .map(|(name, _)| name)
}

/// Answer query: its hits in batches, then Done, or Abandoned once still says a
/// newer query has been made. still is asked before every note. kept holds the
/// previous query's notes and is left holding this one's, as far as it got.
pub(crate) fn scan_notes(
    query: Query,
    kept: &mut Option<Kept>,
    budget: usize,
    still: &mut dyn FnMut() -> bool,
    emit: &mut dyn FnMut(Answer),
) {
    let Query {
        generation,
        vault,
        set,
        set_version,
        query,
        open,
        stale,
    } = query;
    let of = set.iter().map(|folder| folder.listing.notes()).sum();
    // Outside changes apply first, even for a query that is then given up on, since
    // the next query does not carry them again. Notes kept from another set are
    // never read again: the desk numbers each set it takes.
    *kept = kept
        .take()
        .filter(|k| k.vault == vault && k.set_version == set_version);
    match stale {
        Stale::All => *kept = None,
        Stale::Dirs(dirs) => {
            if let Some(k) = kept.as_mut()
                && !dirs.is_empty()
            {
                k.touched(&set, &dirs);
            }
        }
    }
    if query.chars().count() < MIN_QUERY {
        emit(Answer::Done {
            generation,
            scanned: 0,
            of,
            capped: false,
        });
        return;
    }
    if !still() {
        emit(Answer::Abandoned { generation });
        return;
    }
    // A longer query can only match inside the notes its prefix matched, and those
    // are kept up to where the earlier scan reached.
    let prior = kept
        .take()
        .filter(|k| query.starts_with(&k.query) && k.open == open);
    let (from, candidates, bytes) =
        prior.map_or((0, Vec::new(), 0), |k| (k.scanned, k.notes, k.bytes));
    let mut scan = Scan {
        generation,
        query: &query,
        open: &open,
        of,
        budget,
        batch: Vec::new(),
        sent: 0,
        capped: false,
        last: Instant::now(),
        notes: Vec::new(),
        bytes,
    };
    let mut candidates = candidates.into_iter();
    let mut stopped = None;
    while let Some(note) = candidates.next() {
        if !still() {
            // The notes not checked yet are still candidates for this query.
            scan.notes.push(note);
            scan.notes.extend(candidates.by_ref());
            stopped = Some(from);
            break;
        }
        let at = note.at;
        scan.candidate(note);
        scan.progress(at, emit);
    }
    if stopped.is_none() {
        stopped = scan.rest(&set, from, still, emit);
    }
    let Scan {
        notes,
        mut batch,
        capped,
        bytes,
        ..
    } = scan;
    let scanned = stopped.unwrap_or(of);
    *kept = Some(Kept {
        query,
        vault,
        set_version,
        notes,
        bytes,
        scanned,
        open,
    });
    if stopped.is_some() {
        emit(Answer::Abandoned { generation });
        return;
    }
    if !batch.is_empty() {
        emit(Answer::Hits {
            generation,
            hits: std::mem::take(&mut batch),
            scanned,
            of,
        });
    }
    emit(Answer::Done {
        generation,
        scanned,
        of,
        capped,
    });
}

/// One query's scan in progress: the hits not sent yet and the notes it keeps.
struct Scan<'a> {
    generation: u64,
    query: &'a str,
    open: &'a [(PathBuf, String)],
    of: usize,
    budget: usize,
    batch: Vec<Hit>,
    sent: usize,
    capped: bool,
    last: Instant,
    notes: Vec<KeptNote>,
    /// The text bytes held by the notes kept and the candidates not checked yet.
    bytes: usize,
}

impl Scan<'_> {
    /// Scan the set's notes from place from on. Returns where it stopped when a
    /// newer query stopped it.
    fn rest(
        &mut self,
        set: &[FolderListing],
        from: usize,
        still: &mut dyn FnMut() -> bool,
        emit: &mut dyn FnMut(Answer),
    ) -> Option<usize> {
        let mut path = PathBuf::new();
        let mut at = 0;
        for folder in set {
            let count = folder.listing.notes();
            if at + count <= from {
                at += count;
                continue;
            }
            let skip = from.saturating_sub(at);
            at += skip;
            for name in note_names(&folder.listing).skip(skip) {
                if !still() {
                    return Some(at);
                }
                path.as_mut_os_string().clear();
                path.push(&*folder.dir);
                path.push(name);
                self.note(at, &path);
                at += 1;
                self.progress(at, emit);
            }
        }
        None
    }

    /// Check a kept note again: as its buffer when it is open, else as the text
    /// kept with it, else from its file.
    fn candidate(&mut self, note: KeptNote) {
        let KeptNote { at, path, text } = note;
        if let Some(buffer) = open_text(self.open, &path) {
            self.release(text.as_ref());
            if self.matches(&path, buffer) {
                self.keep(at, path, None);
            }
            return;
        }
        match text {
            Some(text) if self.matches(&path, &text) => self.notes.push(KeptNote {
                at,
                path,
                text: Some(text),
            }),
            Some(text) => self.release(Some(&text)),
            None => self.note(at, &path),
        }
    }

    fn release(&mut self, text: Option<&String>) {
        self.bytes = self.bytes.saturating_sub(text.map_or(0, String::len));
    }

    /// Check the note at path, place at in the set, as its buffer or its file.
    fn note(&mut self, at: usize, path: &Path) {
        if let Some(buffer) = open_text(self.open, path) {
            if self.matches(path, buffer) {
                self.keep(at, path.to_path_buf(), None);
            }
            return;
        }
        if let Some(text) = read_note(path)
            && self.matches(path, &text)
        {
            self.keep(at, path.to_path_buf(), Some(text));
        }
    }

    fn matches(&mut self, path: &Path, text: &str) -> bool {
        let room = MAX_HITS.saturating_sub(self.sent + self.batch.len());
        let found = search::scan(path, text, self.query, &mut self.batch, room);
        self.capped |= found.capped;
        found.matched
    }

    /// Keep a matched note, with its text while the budget has room for it.
    fn keep(&mut self, at: usize, path: PathBuf, text: Option<String>) {
        let room = self.budget.saturating_sub(self.bytes);
        let text = text.filter(|t| t.len() <= room);
        self.bytes += text.as_ref().map_or(0, String::len);
        self.notes.push(KeptNote { at, path, text });
    }

    /// Send the hits found so far once a batch is full or a while has passed.
    fn progress(&mut self, scanned: usize, emit: &mut dyn FnMut(Answer)) {
        if self.batch.len() < BATCH && self.last.elapsed() < PROGRESS_EVERY {
            return;
        }
        self.sent += self.batch.len();
        self.last = Instant::now();
        emit(Answer::Hits {
            generation: self.generation,
            hits: std::mem::take(&mut self.batch),
            scanned,
            of: self.of,
        });
    }
}

fn open_text<'a>(open: &'a [(PathBuf, String)], path: &Path) -> Option<&'a str> {
    open.iter()
        .find(|(p, _)| p == path)
        .map(|(_, text)| text.as_str())
}

/// The text of the note at path. None when it is gone, not a regular file, past
/// the size cap, or not UTF-8: a search passes over a note it cannot read.
fn read_note(path: &Path) -> Option<String> {
    let (bytes, _) = disk::read_regular(path, MAX_FILE_BYTES).ok()??;
    String::from_utf8(bytes).ok()
}

pub(crate) struct Core {
    /// The frame thread's query generation.
    current: Arc<AtomicU64>,
    kept: Option<Kept>,
}

impl Core {
    pub fn new(current: Arc<AtomicU64>) -> Self {
        Self {
            current,
            kept: None,
        }
    }
}

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        match request {
            Request::Query(query) => {
                let (current, generation) = (&self.current, query.generation);
                scan_notes(
                    query,
                    &mut self.kept,
                    KEPT_BYTES,
                    &mut || current.load(Ordering::SeqCst) == generation,
                    &mut |answer| out.send(answer),
                );
            }
            Request::Close => self.kept = None,
        }
    }
}

/// Hands a request made under a vault generation to the lane, or back when its
/// queue has no room.
pub(crate) type ToLane<'a> = dyn FnMut(u64, Request) -> Result<(), Request> + 'a;

/// A note set the desk took from the index, and what it was taken at.
struct Taken {
    vault: u64,
    version: u64,
    id: u64,
    set: NoteSet,
    of: usize,
    past_depth: bool,
}

/// The frame side of the search lane: sends each query under a new generation,
/// holds a request the queue had no room for, and turns the latest query's answers
/// into results and palette rows.
pub(crate) struct SearchDesk {
    /// The query generation the lane's scan reads before every note.
    current: Arc<AtomicU64>,
    generation: u64,
    /// The vault generation, counted by switches, that every request carries.
    vault: u64,
    /// When to look next whether a call made for a vault left behind holds the
    /// lane: set at a switch, and kept while a query is in flight.
    held_check: Option<Instant>,
    set: Option<Taken>,
    sets: u64,
    /// The generation of the query the lane has not finished.
    in_flight: Option<u64>,
    /// A request the queue had no room for, sent again each pass.
    waiting: Option<Request>,
    /// The folders outside changes touched, for the next query.
    stale: Stale,
    /// A query has gone out since the last Close, so the lane may keep notes.
    keeping: bool,
    /// How much of the vault the last query's notes are.
    cover: Cover,
}

impl SearchDesk {
    pub fn new(current: Arc<AtomicU64>) -> Self {
        Self {
            current,
            generation: 0,
            vault: 0,
            held_check: None,
            set: None,
            sets: 0,
            in_flight: None,
            waiting: None,
            stale: Stale::default(),
            keeping: false,
            cover: Cover::Vault,
        }
    }

    /// Send query over the notes index lists, under a new generation that stops a
    /// scan still running. open holds the unsaved buffers. Returns the results to
    /// show until the answers come.
    pub fn query(
        &mut self,
        index: &Index,
        query: String,
        open: Vec<(PathBuf, String)>,
        send: &mut ToLane,
    ) -> Results {
        let generation = self.next_generation();
        let vault = self.vault;
        let taken = self.taken(index);
        let (set, set_version, of) = (taken.set.clone(), taken.id, taken.of);
        let cover = cover(index, taken.past_depth);
        let mut stale = std::mem::take(&mut self.stale);
        match self.waiting.take() {
            Some(Request::Query(earlier)) => stale.merge(earlier.stale),
            Some(Request::Close) => stale = Stale::All,
            None => {}
        }
        let request = Request::Query(Query {
            generation,
            vault,
            set,
            set_version,
            query,
            open,
            stale,
        });
        self.in_flight = Some(generation);
        self.keeping = true;
        self.cover = cover;
        if let Err(request) = send(vault, request) {
            self.waiting = Some(request);
        }
        Results::scanning(of, cover)
    }

    /// Stop the running scan with no query after it, for a query too short to
    /// search.
    pub fn stop(&mut self) {
        self.next_generation();
        self.in_flight = None;
        self.cover = Cover::Vault;
        match self.waiting.take() {
            Some(Request::Query(earlier)) => self.stale.merge(earlier.stale),
            other => self.waiting = other,
        }
    }

    /// The palette closed: stop the scan, and have the lane drop its kept notes.
    pub fn close(&mut self, send: &mut ToLane) {
        self.next_generation();
        self.in_flight = None;
        self.waiting = None;
        self.stale = Stale::default();
        self.cover = Cover::Vault;
        self.set = None;
        if std::mem::take(&mut self.keeping)
            && let Err(request) = send(self.vault, Request::Close)
        {
            self.waiting = Some(request);
        }
    }

    /// Send the request the queue had no room for.
    pub fn pump(&mut self, send: &mut ToLane) {
        if let Some(request) = self.waiting.take()
            && let Err(request) = send(self.vault, request)
        {
            self.waiting = Some(request);
        }
    }

    /// Outside changes touched the notes in dirs.
    pub fn touched(&mut self, dirs: &[PathBuf]) {
        if self.keeping {
            self.stale.add(dirs);
        }
    }

    /// Outside changes may have touched any note.
    pub fn touched_all(&mut self) {
        if self.keeping {
            self.stale = Stale::All;
        }
    }

    /// Whether the last query went out while the vault's first walk was reading,
    /// the palette is still open on it, and index says the walk has ended, so the
    /// query runs again over the whole index.
    pub fn walk_ended(&self, index: &Index) -> bool {
        self.keeping && self.cover == Cover::ReadSoFar && index.progress() != Progress::Walking
    }

    /// The vault changed at now: a scan for the one left stops, and a call made for
    /// it may hold the lane, which is looked at once HELD_AFTER has run.
    pub fn switched(&mut self, now: Instant) {
        self.vault = self.vault.wrapping_add(1);
        self.next_generation();
        self.in_flight = None;
        self.cover = Cover::Vault;
        if let Some(Request::Query(_)) = self.waiting {
            self.waiting = None;
        }
        self.held_check = Some(now + HELD_AFTER);
    }

    /// When the frame loop should call check_held next.
    pub fn check_at(&self) -> Option<Instant> {
        self.held_check
    }

    /// When due, look for a call that holds the lane for a vault the window has
    /// left; look moves the lane to a new thread when one has. Repeats while the
    /// thread has requests left. Returns whether a query in flight stayed behind.
    pub fn check_held(&mut self, now: Instant, look: &mut dyn FnMut(u64) -> Look) -> bool {
        if !self.held_check.is_some_and(|at| now >= at) {
            return false;
        }
        let found = look(self.vault);
        self.held_check = (found != Look::Idle).then_some(now + HELD_AFTER);
        if found != Look::Replaced {
            return false;
        }
        // The new thread keeps no notes, and what the old one still answers is for
        // an older generation from here on.
        self.next_generation();
        self.keeping = false;
        self.waiting = None;
        self.stale = Stale::default();
        self.in_flight.take().is_some()
    }

    /// Take one answer: hits join results in rank order, each with its row at the
    /// same place in palette, so the lit row stays on its hit. An answer to an
    /// older query changes nothing, and false says so.
    pub fn answer(
        &mut self,
        answer: Answer,
        results: &mut Results,
        palette: &mut Palette,
        root: &Path,
    ) -> bool {
        let (Answer::Hits { generation, .. }
        | Answer::Done { generation, .. }
        | Answer::Abandoned { generation }) = answer;
        if generation != self.generation {
            return false;
        }
        match answer {
            Answer::Hits {
                hits, scanned, of, ..
            } => {
                (results.scanned, results.of) = (scanned, of);
                for hit in hits {
                    let row = row(&hit, root);
                    let at = results.insert(hit);
                    palette.insert_row(at, row);
                }
            }
            Answer::Done {
                scanned,
                of,
                capped,
                ..
            } => {
                self.in_flight = None;
                (results.scanned, results.of, results.capped) = (scanned, of, capped);
                results.state = State::Done;
            }
            Answer::Abandoned { .. } => self.in_flight = None,
        }
        palette.set_note(results.note(palette.query()));
        true
    }

    fn next_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.current.store(self.generation, Ordering::SeqCst);
        self.generation
    }

    /// The note set for index, taken again only when the index or the vault has
    /// moved since the last.
    fn taken(&mut self, index: &Index) -> &Taken {
        let version = index.version();
        if self
            .set
            .as_ref()
            .is_some_and(|t| t.vault != self.vault || t.version != version)
        {
            self.set = None;
        }
        if self.set.is_none() {
            self.sets += 1;
        }
        let (vault, id) = (self.vault, self.sets);
        self.set.get_or_insert_with(|| {
            let (folders, past_depth) = index.walk_order();
            Taken {
                vault,
                version,
                id,
                of: folders.iter().map(|folder| folder.listing.notes()).sum(),
                set: folders.into(),
                past_depth,
            }
        })
    }
}

/// How much of the vault index holds.
fn cover(index: &Index, past_depth: bool) -> Cover {
    match (index.progress(), index.cut()) {
        (Progress::Walking, _) => Cover::ReadSoFar,
        (_, Some(Cut::Folders | Cut::Notes)) => Cover::Limits,
        _ if past_depth => Cover::Limits,
        _ => Cover::Vault,
    }
}

/// A hit as a palette row: the note relative to the vault and the line, then the
/// line's text.
fn row(hit: &Hit, root: &Path) -> PaletteRow {
    PaletteRow {
        label: format!(
            "{}:{}  {}",
            search::relative(&hit.path, root).display(),
            hit.line,
            hit.text
        ),
        action: PaletteAction::OpenMatch {
            path: hit.path.clone(),
            offset: hit.offset,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};

    use crate::index::{Caps, Index};
    use crate::lane::search::*;
    use crate::lane::test_outbox;
    use crate::palette::Rows;

    /// A vault of notes (relative path, contents) in a directory of this test's own,
    /// removed and written again each run.
    fn vault(name: &str, notes: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bnknotes-search-lane-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (path, text) in notes {
            write(&dir.join(path), text);
        }
        dir
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// The vault's notes as the index lists them.
    fn set_of(root: &Path) -> NoteSet {
        crate::index::read(root).walk_order().0.into()
    }

    fn query(set: &NoteSet, text: &str, generation: u64) -> Query {
        Query {
            generation,
            vault: 0,
            set: set.clone(),
            set_version: 1,
            query: text.into(),
            open: Vec::new(),
            stale: Stale::default(),
        }
    }

    /// The hits a run sent, and its one terminal answer, which comes last.
    fn split(answers: Vec<Answer>) -> (Vec<Hit>, Answer) {
        let (mut hits, mut terminal) = (Vec::new(), None);
        for answer in answers {
            assert!(terminal.is_none(), "nothing follows the terminal answer");
            match answer {
                Answer::Hits { hits: batch, .. } => hits.extend(batch),
                other => terminal = Some(other),
            }
        }
        (hits, terminal.expect("a terminal answer"))
    }

    /// Run q to its end over kept.
    fn run(q: Query, kept: &mut Option<Kept>, budget: usize) -> (Vec<Hit>, Answer) {
        let mut answers = Vec::new();
        scan_notes(q, kept, budget, &mut || true, &mut |a| answers.push(a));
        split(answers)
    }

    /// Run q over kept until still has said yes asks times.
    fn run_until(q: Query, kept: &mut Option<Kept>, asks: usize) -> Answer {
        let (mut asked, mut answers) = (0, Vec::new());
        let mut still = || {
            asked += 1;
            asked <= asks
        };
        scan_notes(q, kept, KEPT_BYTES, &mut still, &mut |a| answers.push(a));
        split(answers).1
    }

    /// The hits as "relative/path:line text".
    fn rows(hits: &[Hit], root: &Path) -> Vec<String> {
        hits.iter()
            .map(|h| {
                format!(
                    "{}:{} {}",
                    search::relative(&h.path, root).display(),
                    h.line,
                    h.text
                )
            })
            .collect()
    }

    /// A send that takes every request, and the end the test reads them from.
    fn taker() -> (
        impl FnMut(u64, Request) -> Result<(), Request>,
        std::sync::mpsc::Receiver<Request>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel();
        let send = move |_, request| {
            tx.send(request).unwrap();
            Ok(())
        };
        (send, rx)
    }

    fn sent_query(request: Request) -> Query {
        match request {
            Request::Query(q) => q,
            Request::Close => panic!("a query"),
        }
    }

    #[test]
    fn a_new_query_stops_the_scan_at_the_next_note() {
        let root = vault(
            "stop",
            &[
                ("a.md", "x ab\n"),
                ("b.md", "x ab\n"),
                ("c.md", "x ab\n"),
                ("d.md", "x ab\n"),
            ],
        );
        let set = set_of(&root);
        let (mut asked, mut answers, mut kept) = (0, Vec::new(), None);
        // Current at the start and for two notes; a newer query is made before the
        // third.
        let mut still = || {
            asked += 1;
            asked <= 3
        };
        scan_notes(
            query(&set, "ab", 7),
            &mut kept,
            KEPT_BYTES,
            &mut still,
            &mut |a| answers.push(a),
        );
        assert_eq!(asked, 4, "nothing is read once the query is stale");
        assert_eq!(answers, [Answer::Abandoned { generation: 7 }]);
        let kept = kept.expect("what it read is kept");
        assert_eq!((kept.scanned, kept.notes.len()), (2, 2));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_grown_query_reads_no_file() {
        let root = vault(
            "grown",
            &[
                ("a.md", "alpha beta\n"),
                ("b.md", "alpha gamma\n"),
                ("sub/c.md", "alphabet\n"),
            ],
        );
        let set = set_of(&root);
        let mut kept = None;
        let (first, _) = run(query(&set, "alp", 1), &mut kept, KEPT_BYTES);
        assert_eq!(first.len(), 3);
        // Every note is gone from the disk, and the longer query still answers.
        std::fs::remove_dir_all(&root).unwrap();
        let (hits, done) = run(query(&set, "alpha g", 2), &mut kept, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["b.md:1 alpha gamma"]);
        assert_eq!(
            done,
            Answer::Done {
                generation: 2,
                scanned: 3,
                of: 3,
                capped: false
            }
        );
    }

    #[test]
    fn past_the_text_budget_a_note_is_reread_not_lost() {
        let root = vault(
            "budget",
            &[("a.md", "alpha one\n"), ("b.md", "alpha two\n")],
        );
        let set = set_of(&root);
        // Room for the first note's ten bytes and not the second's.
        let mut kept = None;
        run(query(&set, "alpha", 1), &mut kept, 12);
        let held = kept.as_ref().unwrap();
        assert_eq!(held.notes.len(), 2, "both notes are kept");
        assert_eq!(held.bytes, 10, "only one with its text");
        assert!(held.notes[1].text.is_none());
        let (hits, _) = run(query(&set, "alpha t", 2), &mut kept, 12);
        assert_eq!(rows(&hits, &root), ["b.md:1 alpha two"]);
        assert!(kept.unwrap().bytes <= 12);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_note_changed_outside_is_read_again_by_the_next_query() {
        let root = vault(
            "changed",
            &[
                ("a.md", "alpha old\n"),
                ("b.md", "nothing\n"),
                ("sub/c.md", "alpha kept\n"),
            ],
        );
        let set = set_of(&root);
        let mut kept = None;
        run(query(&set, "alpha", 1), &mut kept, KEPT_BYTES);
        write(&root.join("a.md"), "nothing now\n");
        write(&root.join("b.md"), "alpha new\n");
        let q = Query {
            stale: Stale::Dirs(vec![root.clone()]),
            ..query(&set, "alpha ", 2)
        };
        let (hits, _) = run(q, &mut kept, KEPT_BYTES);
        assert_eq!(
            rows(&hits, &root),
            ["b.md:1 alpha new", "sub/c.md:1 alpha kept"]
        );
        // Every folder touched drops every kept note.
        write(&root.join("sub/c.md"), "nothing\n");
        write(&root.join("a.md"), "alpha kite\n");
        let q = Query {
            stale: Stale::All,
            ..query(&set, "alpha k", 3)
        };
        let (hits, _) = run(q, &mut kept, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["a.md:1 alpha kite"]);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hits_from_an_older_query_are_dropped() {
        let root = vault("older", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let current = Arc::new(AtomicU64::new(0));
        let mut desk = SearchDesk::new(current.clone());
        let (mut send, sent) = taker();
        desk.query(&index, "al".into(), Vec::new(), &mut send);
        let mut results = desk.query(&index, "alp".into(), Vec::new(), &mut send);
        let older = sent_query(sent.try_recv().unwrap()).generation;
        let newer = sent_query(sent.try_recv().unwrap()).generation;
        assert_eq!(
            current.load(Ordering::SeqCst),
            newer,
            "stored before the send"
        );
        let mut palette = Palette::new("Search", Rows::AsGiven, Vec::new());
        let hit = Hit {
            path: root.join("a.md"),
            offset: 0,
            line: 1,
            heading: None,
            text: "alpha".into(),
        };
        let stale = Answer::Hits {
            generation: older,
            hits: vec![hit.clone()],
            scanned: 1,
            of: 1,
        };
        assert!(!desk.answer(stale, &mut results, &mut palette, &root));
        let done = Answer::Done {
            generation: older,
            scanned: 1,
            of: 1,
            capped: false,
        };
        assert!(!desk.answer(done, &mut results, &mut palette, &root));
        assert!(results.hits.is_empty());
        assert_eq!(results.state, State::Scanning);
        assert_eq!(palette.visible_count(), 0);
        let fresh = Answer::Hits {
            generation: newer,
            hits: vec![hit],
            scanned: 1,
            of: 1,
        };
        assert!(desk.answer(fresh, &mut results, &mut palette, &root));
        assert_eq!(palette.visible_count(), 1);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn each_query_ends_in_one_terminal() {
        // Every note's matching lines fill a batch, so the scan sends after each note
        // and waits on an answer queue of one.
        let text = "alpha\n".repeat(300);
        let names: Vec<String> = (0..20).map(|i| format!("n{i:02}.md")).collect();
        let notes: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), text.as_str())).collect();
        let root = vault("terminal", &notes);
        let index = crate::index::read(&root);
        let current = Arc::new(AtomicU64::new(0));
        let (out, answers, _wake) = test_outbox(1);
        let (requests, inbox) = std::sync::mpsc::channel::<Request>();
        let shared = current.clone();
        let thread = std::thread::spawn(move || {
            let mut core = Core::new(shared);
            while let Ok(request) = inbox.recv() {
                crate::lane::Core::serve(&mut core, request, &out);
            }
        });
        let mut desk = SearchDesk::new(current);
        let accepted = std::cell::RefCell::new(Vec::new());
        let mut send = |_, request: Request| {
            if let Request::Query(q) = &request {
                accepted.borrow_mut().push(q.generation);
            }
            requests.send(request).unwrap();
            Ok(())
        };
        let wait = Duration::from_secs(10);
        desk.query(&index, "al".into(), Vec::new(), &mut send);
        // A first batch is out, so the scan is inside the vault.
        let mut got = vec![answers.recv_timeout(wait).expect("a first batch")];
        for q in ["alp", "alph", "be", "alpha"] {
            desk.query(&index, q.into(), Vec::new(), &mut send);
        }
        desk.close(&mut send);
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        let last = *accepted.borrow().last().unwrap();
        let generation = |a: &Answer| {
            let (Answer::Hits { generation, .. }
            | Answer::Done { generation, .. }
            | Answer::Abandoned { generation }) = a;
            *generation
        };
        let deadline = Instant::now() + wait;
        while !got
            .iter()
            .any(|a| generation(a) == last && !matches!(a, Answer::Hits { .. }))
        {
            assert!(Instant::now() < deadline, "the last query never ended");
            got.extend(answers.recv_timeout(wait).ok());
        }
        // Anything sent after the last terminal.
        got.extend(std::iter::from_fn(|| {
            answers.recv_timeout(Duration::from_millis(200)).ok()
        }));
        drop(requests);
        thread.join().unwrap();
        for &g in accepted.borrow().iter() {
            let of_g: Vec<&Answer> = got.iter().filter(|a| generation(a) == g).collect();
            let terminals = of_g
                .iter()
                .filter(|a| !matches!(a, Answer::Hits { .. }))
                .count();
            assert_eq!(terminals, 1, "generation {g}: {of_g:?}");
            assert!(
                !matches!(of_g.last(), Some(Answer::Hits { .. })),
                "the terminal comes last"
            );
        }
        let first = accepted.borrow()[0];
        let of_first: Vec<&Answer> = got.iter().filter(|a| generation(a) == first).collect();
        assert!(
            matches!(
                of_first.as_slice(),
                [Answer::Hits { .. }, .., Answer::Abandoned { .. }]
            ),
            "the first query stops inside the vault: {of_first:?}"
        );
        assert!(
            got.iter().any(|a| matches!(a,
                Answer::Done { generation, scanned: 20, of: 20, .. } if *generation == last)),
            "the latest query runs to its end"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn an_unsaved_buffer_is_searched_as_typed() {
        let root = vault(
            "buffer",
            &[("a.md", "on disk only\n"), ("b.md", "zz top\n")],
        );
        let set = set_of(&root);
        let open = vec![(root.join("a.md"), "typed but not saved\n".to_string())];
        let mut kept = None;
        let q = Query {
            open: open.clone(),
            ..query(&set, "typed", 1)
        };
        let (hits, _) = run(q, &mut kept, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["a.md:1 typed but not saved"]);
        let q = Query {
            open: open.clone(),
            ..query(&set, "on disk", 2)
        };
        assert!(run(q, &mut kept, KEPT_BYTES).0.is_empty());
        // The buffer changed between two queries, and now matches the longer one.
        let q = Query {
            open: open.clone(),
            ..query(&set, "zz", 3)
        };
        run(q, &mut kept, KEPT_BYTES);
        let q = Query {
            open: vec![(root.join("a.md"), "zz zz typed\n".to_string())],
            ..query(&set, "zz ", 4)
        };
        let (hits, _) = run(q, &mut kept, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["a.md:1 zz zz typed", "b.md:1 zz top"]);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_note_named_in_capitals_is_found() {
        let root = vault(
            "capitals",
            &[("Loud.MD", "alpha\n"), ("quiet.md", "beta\n")],
        );
        let index = crate::index::read(&root);
        assert!(index.has_entry(&root, "Loud.MD"), "the index lists it");
        let set: NoteSet = index.walk_order().0.into();
        let (hits, _) = run(query(&set, "alpha", 1), &mut None, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["Loud.MD:1 alpha"]);
        std::fs::remove_dir_all(&root).ok();
    }

    fn hit(root: &Path, name: &str, heading: Option<u8>, text: &str) -> Hit {
        Hit {
            path: root.join(name),
            offset: 0,
            line: 1,
            heading,
            text: text.into(),
        }
    }

    #[test]
    fn headings_sort_ahead_as_batches_arrive_and_the_lit_row_stays_put() {
        let root = vault("lit", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
        let (mut send, sent) = taker();
        let mut results = desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        let generation = sent_query(sent.try_recv().unwrap()).generation;
        let mut palette = Palette::new("Search", Rows::AsGiven, Vec::new());
        palette.push_str("alpha");
        let batch = |hits| Answer::Hits {
            generation,
            hits,
            scanned: 3,
            of: 9,
        };
        let first = batch(vec![
            hit(&root, "a.md", None, "alpha one"),
            hit(&root, "b.md", None, "alpha two"),
        ]);
        desk.answer(first, &mut results, &mut palette, &root);
        palette.move_selection(1);
        let lit = |p: &Palette| match p.activate() {
            Some(PaletteAction::OpenMatch { path, .. }) => path,
            other => panic!("a hit: {other:?}"),
        };
        assert_eq!(lit(&palette), root.join("b.md"));
        let second = batch(vec![
            hit(&root, "c.md", Some(1), "# alpha"),
            hit(&root, "d.md", None, "alpha three"),
        ]);
        desk.answer(second, &mut results, &mut palette, &root);
        let labels: Vec<&str> = palette.visible().map(|(_, r)| r.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "c.md:1  # alpha",
                "a.md:1  alpha one",
                "b.md:1  alpha two",
                "d.md:1  alpha three"
            ]
        );
        assert_eq!(
            lit(&palette),
            root.join("b.md"),
            "the lit row stays on its hit"
        );
        assert_eq!(palette.note(), "searching, 3 of 9 notes");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_search_during_the_walk_says_what_it_covers_and_runs_again_at_the_end() {
        let root = vault(
            "walking",
            &[
                ("a.md", "alpha\n"),
                ("b.md", "beta\n"),
                ("sub/c.md", "alpha deep\n"),
            ],
        );
        let caps = Caps::VAULT;
        let mut index = Index::new(root.clone(), caps);
        // The walk has read the root and not yet its folder.
        let listing = crate::lane::vault::read_listing(&root, caps).unwrap();
        index.merge(Arc::from(root.as_path()), Arc::new(listing), 1);
        let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
        let (mut send, sent) = taker();
        let mut results = desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        assert_eq!(results.cover, Cover::ReadSoFar);
        let q = sent_query(sent.try_recv().unwrap());
        let mut answers = Vec::new();
        scan_notes(q, &mut None, KEPT_BYTES, &mut || true, &mut |a| {
            answers.push(a)
        });
        let mut palette = Palette::new("Search", Rows::AsGiven, Vec::new());
        for answer in answers {
            desk.answer(answer, &mut results, &mut palette, &root);
        }
        assert_eq!(results.note("alpha"), "1 line in the 2 notes read so far");
        assert!(!desk.walk_ended(&index), "the walk is still reading");
        // The walk reads the folder and ends.
        let sub = root.join("sub");
        let listing = crate::lane::vault::read_listing(&sub, caps).unwrap();
        index.merge(Arc::from(sub.as_path()), Arc::new(listing), 1);
        index.walked(1, None);
        assert!(
            desk.walk_ended(&index),
            "the query went out during the walk"
        );
        let results = desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        assert_eq!((results.cover, results.of), (Cover::Vault, 3));
        let q = sent_query(sent.try_recv().unwrap());
        assert_eq!(q.set_version, 2, "the set is taken again");
        let (hits, _) = run(q, &mut None, KEPT_BYTES);
        assert_eq!(
            rows(&hits, &root),
            ["a.md:1 alpha", "sub/c.md:1 alpha deep"]
        );
        assert!(!desk.walk_ended(&index));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_search_over_an_index_its_caps_cut_says_so() {
        let root = vault(
            "limits",
            &[
                ("a.md", "alpha\n"),
                ("one/b.md", "alpha\n"),
                ("two/c.md", "alpha\n"),
            ],
        );
        let searched = |caps: Caps| {
            let mut index = Index::new(root.clone(), caps);
            let mut level = vec![root.clone()];
            for _ in 0..=caps.depth {
                let mut next = Vec::new();
                for dir in level {
                    let listing = crate::lane::vault::read_listing(&dir, caps).unwrap();
                    next.extend(listing.folders().map(|name| dir.join(name)));
                    if !index.merge(Arc::from(dir.as_path()), Arc::new(listing), 1) {
                        break;
                    }
                }
                level = next;
            }
            index.walked(1, index.cut());
            let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
            let (mut send, sent) = taker();
            let mut results = desk.query(&index, "alpha".into(), Vec::new(), &mut send);
            let mut answers = Vec::new();
            let q = sent_query(sent.try_recv().unwrap());
            scan_notes(q, &mut None, KEPT_BYTES, &mut || true, &mut |a| {
                answers.push(a)
            });
            let mut palette = Palette::new("Search", Rows::AsGiven, Vec::new());
            for answer in answers {
                desk.answer(answer, &mut results, &mut palette, &root);
            }
            results.note("alpha")
        };
        let folders = Caps {
            folders: 2,
            ..Caps::VAULT
        };
        assert_eq!(searched(folders), "first 2 notes, 2 lines");
        let depth = Caps {
            depth: 0,
            ..Caps::VAULT
        };
        assert_eq!(searched(depth), "first note, 1 line");
        let exact = Caps {
            folders: 3,
            notes: 3,
            depth: 1,
        };
        assert_eq!(searched(exact), "3 lines", "at every cap and past none");
        assert_eq!(searched(Caps::VAULT), "3 lines", "inside every cap");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn closing_the_palette_frees_the_kept_text() {
        let root = vault("close", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let current = Arc::new(AtomicU64::new(0));
        let mut desk = SearchDesk::new(current.clone());
        let (mut send, sent) = taker();
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        let (out, _answers, _wake) = test_outbox(16);
        let mut core = Core::new(current);
        crate::lane::Core::serve(&mut core, sent.try_recv().unwrap(), &out);
        assert!(core.kept.as_ref().is_some_and(|k| k.bytes > 0));
        desk.close(&mut send);
        let close = sent.try_recv().unwrap();
        assert!(matches!(close, Request::Close));
        crate::lane::Core::serve(&mut core, close, &out);
        assert!(core.kept.is_none());
        // A second close has nothing to free and sends nothing.
        desk.close(&mut send);
        assert!(sent.try_recv().is_err());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_close_the_queue_refused_goes_out_later_or_drops_the_kept_notes_with_the_next_query() {
        let root = vault("refused", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
        let (mut send, sent) = taker();
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        sent_query(sent.try_recv().unwrap());
        desk.close(&mut |_, r| Err(r));
        desk.pump(&mut send);
        assert!(matches!(sent.try_recv(), Ok(Request::Close)));
        // Refused again, then overtaken by a query, which drops every kept note.
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        sent_query(sent.try_recv().unwrap());
        desk.close(&mut |_, r| Err(r));
        desk.query(&index, "alph".into(), Vec::new(), &mut send);
        assert_eq!(sent_query(sent.try_recv().unwrap()).stale, Stale::All);
        assert!(sent.try_recv().is_err(), "the close went with the query");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn touched_folders_reach_the_next_query_even_past_a_refused_one() {
        let root = vault("touched", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
        let (mut send, sent) = taker();
        desk.touched(&[root.join("before")]);
        desk.query(&index, "al".into(), Vec::new(), &mut send);
        assert_eq!(
            sent_query(sent.try_recv().unwrap()).stale,
            Stale::Dirs(Vec::new()),
            "nothing is kept before the first query"
        );
        desk.touched(&[root.join("x")]);
        desk.query(&index, "alp".into(), Vec::new(), &mut |_, r| Err(r));
        desk.touched(&[root.join("y")]);
        desk.query(&index, "alph".into(), Vec::new(), &mut send);
        assert_eq!(
            sent_query(sent.try_recv().unwrap()).stale,
            Stale::Dirs(vec![root.join("y"), root.join("x")])
        );
        let many: Vec<PathBuf> = (0..=MAX_STALE)
            .map(|i| root.join(format!("d{i}")))
            .collect();
        desk.touched(&many);
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        assert_eq!(sent_query(sent.try_recv().unwrap()).stale, Stale::All);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_query_left_on_a_replaced_thread_is_made_again() {
        let root = vault("held", &[("a.md", "alpha\n")]);
        let index = crate::index::read(&root);
        let mut desk = SearchDesk::new(Arc::new(AtomicU64::new(0)));
        let (mut send, sent) = taker();
        let now = Instant::now();
        desk.switched(now);
        let mut results = desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        let left = sent_query(sent.try_recv().unwrap());
        assert!(!desk.check_held(now, &mut |_| panic!("not due yet")));
        let mut asked = None;
        let moved = desk.check_held(now + HELD_AFTER, &mut |vault| {
            asked = Some(vault);
            Look::Replaced
        });
        assert!(moved, "the query in flight is made again");
        assert_eq!(asked, Some(left.vault), "asked under the open vault");
        // What the old thread still sends belongs to an older query.
        let mut palette = Palette::new("Search", Rows::AsGiven, Vec::new());
        let done = Answer::Done {
            generation: left.generation,
            scanned: 1,
            of: 1,
            capped: false,
        };
        assert!(!desk.answer(done, &mut results, &mut palette, &root));
        // The new thread keeps nothing, so a close sends nothing to it.
        desk.close(&mut send);
        assert!(sent.try_recv().is_err());
        // The new thread is looked at while it has work, and no more once it is
        // idle.
        let later = now + HELD_AFTER + HELD_AFTER;
        assert!(!desk.check_held(later, &mut |_| Look::Busy));
        assert_eq!(desk.check_at(), Some(later + HELD_AFTER));
        assert!(!desk.check_held(later + HELD_AFTER, &mut |_| Look::Idle));
        assert_eq!(desk.check_at(), None);
        // A scan for the vault left that has not held the thread long enough is
        // looked at again, with no query made in the vault entered: one made
        // later would wait behind it.
        desk.switched(now);
        assert!(!desk.check_held(now + HELD_AFTER, &mut |_| Look::Busy));
        assert_eq!(desk.check_at(), Some(now + HELD_AFTER + HELD_AFTER));
        // A lane that is not held keeps its query, looked at again while it runs.
        desk.query(&index, "alpha".into(), Vec::new(), &mut send);
        assert!(!desk.check_held(now + HELD_AFTER + HELD_AFTER, &mut |_| Look::Busy));
        assert_eq!(desk.check_at(), Some(now + HELD_AFTER * 3));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_narrowed_scan_finds_exactly_what_a_full_scan_finds() {
        let notes: Vec<(String, String)> = (0..40)
            .map(|i| {
                let dir = ["", "x/", "x/y/", "z/"][i % 4];
                let text = match i % 5 {
                    0 => "# alpha beta\nalpha gamma\n".to_string(),
                    1 => "alpha\n".to_string(),
                    2 => "alphabet soup\nalpha beta\n".to_string(),
                    3 => "nothing here\n".to_string(),
                    _ => format!("beta {i}\nalpha beta {i}\n"),
                };
                (format!("{dir}n{i:02}.md"), text)
            })
            .collect();
        let refs: Vec<(&str, &str)> = notes
            .iter()
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .collect();
        let root = vault("narrow", &refs);
        let set = set_of(&root);
        let full = |text: &str| run(query(&set, text, 99), &mut None, KEPT_BYTES).0;
        // Grown, the same, shorter, and another word.
        let pairs = [
            ("al", "alp"),
            ("alp", "alpha"),
            ("alpha", "alpha b"),
            ("alpha b", "alpha be"),
            ("alpha", "alpha"),
            ("alpha be", "alpha"),
            ("beta", "alpha"),
        ];
        // Each first query stops after some notes, and the second runs to its end on
        // what was kept, at every stopping point.
        for stop in 0..45 {
            for (first, second) in pairs {
                let mut kept = None;
                run_until(query(&set, first, 1), &mut kept, stop);
                let (hits, _) = run(query(&set, second, 2), &mut kept, KEPT_BYTES);
                assert_eq!(
                    hits,
                    full(second),
                    "{first} then {second}, stopped at {stop}"
                );
            }
            // Stopped inside the kept notes of a finished query.
            let mut kept = None;
            run(query(&set, "al", 1), &mut kept, KEPT_BYTES);
            run_until(query(&set, "alpha", 2), &mut kept, stop);
            let (hits, _) = run(query(&set, "alpha be", 3), &mut kept, KEPT_BYTES);
            assert_eq!(
                hits,
                full("alpha be"),
                "stopped at {stop} in the kept notes"
            );
            // The same, after a first query that itself stopped partway.
            let mut kept = None;
            run_until(query(&set, "al", 1), &mut kept, 20);
            run_until(query(&set, "alpha", 2), &mut kept, stop);
            let (hits, _) = run(query(&set, "alpha be", 3), &mut kept, KEPT_BYTES);
            assert_eq!(
                hits,
                full("alpha be"),
                "stopped at {stop} after a partial scan"
            );
        }
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_cap_stops_the_rows_not_the_kept_notes() {
        let many = "aa\n".repeat(MAX_HITS + 10);
        let root = vault("cap", &[("a.md", &many), ("b.md", "aab\n")]);
        let set = set_of(&root);
        let mut kept = None;
        let (hits, done) = run(query(&set, "aa", 1), &mut kept, KEPT_BYTES);
        assert_eq!(hits.len(), MAX_HITS);
        assert!(matches!(done, Answer::Done { capped: true, .. }));
        let (hits, done) = run(query(&set, "aab", 2), &mut kept, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["b.md:1 aab"]);
        assert!(matches!(done, Answer::Done { capped: false, .. }));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn results_come_nearest_the_root_first_and_skip_what_the_tree_hides() {
        let root = vault(
            "order",
            &[
                ("z.md", "target\n"),
                ("a/x.md", "target\n"),
                ("M.md", "target\n"),
                ("a/b/deep.md", "target\n"),
                (".trash/gone.md", "target\n"),
                ("a/.hidden.md", "target\n"),
                ("d.txt", "target\n"),
                ("notes.md.bak", "target\n"),
            ],
        );
        let set = set_of(&root);
        let (hits, done) = run(query(&set, "target", 1), &mut None, KEPT_BYTES);
        assert_eq!(
            rows(&hits, &root),
            [
                "M.md:1 target",
                "z.md:1 target",
                "a/x.md:1 target",
                "a/b/deep.md:1 target"
            ]
        );
        assert!(matches!(done, Answer::Done { of: 4, .. }));
        std::fs::remove_dir_all(&root).ok();
    }

    unsafe extern "C" {
        fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
    }

    #[test]
    fn a_note_that_cannot_be_read_is_passed_over() {
        let root = vault("unreadable", &[("a.md", "target\n"), ("c.md", "target\n")]);
        let fifo = root.join("b.md");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: c is a valid NUL-terminated path.
        assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0);
        std::fs::write(root.join("d.md"), b"target \xff\n").unwrap();
        let set = set_of(&root);
        // With no writer, a blocking open of the FIFO would never return.
        let (hits, done) = run(query(&set, "target", 1), &mut None, KEPT_BYTES);
        assert_eq!(rows(&hits, &root), ["a.md:1 target", "c.md:1 target"]);
        assert!(matches!(done, Answer::Done { of: 4, .. }));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_query_too_short_to_search_reads_nothing() {
        let root = vault("short", &[("a.md", "alpha\n")]);
        let set = set_of(&root);
        let mut kept = None;
        let (hits, done) = run(query(&set, "a", 1), &mut kept, KEPT_BYTES);
        assert!(hits.is_empty() && kept.is_none());
        assert!(matches!(done, Answer::Done { scanned: 0, .. }));
        std::fs::remove_dir_all(&root).ok();
    }
}
