use std::borrow::Cow;
use std::ops::{Index, IndexMut, Range};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::app::State;
use crate::file;
use crate::lane::file::{PictureJob, Request};
use crate::lane::image::{Copying, Paste};
use crate::markdown;
use crate::pane::{DocId, PaneGroup};
use crate::paste::{self, Hold, Limits, Modifiers};
use crate::platform::error::{Error, Result};
use crate::platform::ffi;
use crate::platform::freetype::Fonts;
use crate::platform::geom::Rect;
use crate::platform::protocol::{
    wl_data_device, wl_data_device_manager, wl_data_offer, wl_data_source, wl_keyboard,
    xdg_toplevel, zwp_primary_selection_device_manager_v1, zwp_primary_selection_device_v1,
    zwp_primary_selection_offer_v1, zwp_primary_selection_source_v1,
};
use crate::platform::wire::{Arg, Message, Reader};
use crate::quit::Quit;
use crate::render::image;
use crate::rope::Rope;
use crate::text::TextBuffer;
use crate::tree::EntryEdit;

/// How pasted text meets the line it lands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PasteMode {
    /// Fitted to the caret's line: on a quote line every pasted line joins the
    /// quote (Ctrl+V).
    Fit,
    /// Exactly as copied (Ctrl+Shift+V).
    Verbatim,
}

/// MIME types we advertise when putting text on the clipboard, and accept when
/// pasting. The charset variant is listed first as the preferred form.
pub(super) const CLIPBOARD_MIMES: &[&str] = &["text/plain;charset=utf-8", "text/plain"];

/// The image types a paste accepts, in preference order: what the editor's decoder
/// reads, since a picture it cannot draw is one it should not file in the vault.
/// PNG first, the lossless form a screenshot tool and a browser both offer.
pub(super) const IMAGE_MIMES: &[&str] = &["image/png", "image/jpeg"];

/// What a paste lands in, named so it can be found again when the bytes arrive.
pub(super) enum PasteTarget {
    /// A note's text, where the paste was made.
    Text {
        doc: DocId,
        mode: PasteMode,
        at: Spot,
    },
    /// A picture filed in the vault and embedded in its note.
    Picture(Paste),
    /// A vault chip's picture.
    Icon { vault: PathBuf },
    /// The tree's name field, while it makes this edit.
    NameField(EntryEdit),
    /// The palette's query, while the palette open at the paste is.
    Palette { epoch: u64 },
    /// A note's find bar.
    Find { doc: DocId },
}

impl PasteTarget {
    fn wants_image(&self) -> bool {
        matches!(self, Self::Picture(_) | Self::Icon { .. })
    }
}

/// Where in a note a text paste was made: the caret and the selection's fixed end,
/// at the note's text version then.
#[derive(Clone, Copy, Debug)]
pub(super) struct Spot {
    version: u64,
    anchor: usize,
    cursor: usize,
}

impl Spot {
    pub(super) fn of(text: &TextBuffer) -> Self {
        Self {
            version: text.version(),
            anchor: text.selection_anchor(),
            cursor: text.cursor(),
        }
    }

    /// Put the caret and selection back where the paste was made, when the note is
    /// unedited since: a click or a selection made while the paste arrived does
    /// not move it. After an edit the offsets are stale, and the caret stays.
    fn restore(self, text: &mut TextBuffer) {
        if text.version() == self.version {
            text.set_cursor(self.anchor, false);
            text.set_cursor(self.cursor, true);
        }
    }
}

/// Transfers of our selection allowed in flight at once. Each is a thread blocked
/// on a target's pipe, so a target that never reads holds one until it closes.
const MAX_SERVES: usize = 8;

/// One of the two selections programs share. A copy sets the clipboard and a paste
/// reads it; selecting text sets the primary selection and a middle click reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Which {
    Clipboard,
    Primary,
}

/// The requests and events that differ between the two selections' protocols. The
/// exchange made with them is the same.
struct Ops {
    get_device: u16,
    create_source: u16,
    set_selection: u16,
    release_device: u16,
    /// The manager version that added release_device.
    release_since: u32,
    ev_data_offer: u16,
    ev_selection: u16,
    source_offer: u16,
    source_destroy: u16,
    ev_send: u16,
    ev_cancelled: u16,
    receive: u16,
    offer_destroy: u16,
    ev_offer: u16,
}

const CLIPBOARD_OPS: Ops = Ops {
    get_device: wl_data_device_manager::GET_DATA_DEVICE,
    create_source: wl_data_device_manager::CREATE_DATA_SOURCE,
    set_selection: wl_data_device::SET_SELECTION,
    release_device: wl_data_device::RELEASE,
    release_since: wl_data_device::VERSION_RELEASE,
    ev_data_offer: wl_data_device::EV_DATA_OFFER,
    ev_selection: wl_data_device::EV_SELECTION,
    source_offer: wl_data_source::OFFER,
    source_destroy: wl_data_source::DESTROY,
    ev_send: wl_data_source::EV_SEND,
    ev_cancelled: wl_data_source::EV_CANCELLED,
    receive: wl_data_offer::RECEIVE,
    offer_destroy: wl_data_offer::DESTROY,
    ev_offer: wl_data_offer::EV_OFFER,
};

const PRIMARY_OPS: Ops = Ops {
    get_device: zwp_primary_selection_device_manager_v1::GET_DEVICE,
    create_source: zwp_primary_selection_device_manager_v1::CREATE_SOURCE,
    set_selection: zwp_primary_selection_device_v1::SET_SELECTION,
    release_device: zwp_primary_selection_device_v1::DESTROY,
    release_since: 1,
    ev_data_offer: zwp_primary_selection_device_v1::EV_DATA_OFFER,
    ev_selection: zwp_primary_selection_device_v1::EV_SELECTION,
    source_offer: zwp_primary_selection_source_v1::OFFER,
    source_destroy: zwp_primary_selection_source_v1::DESTROY,
    ev_send: zwp_primary_selection_source_v1::EV_SEND,
    ev_cancelled: zwp_primary_selection_source_v1::EV_CANCELLED,
    receive: zwp_primary_selection_offer_v1::RECEIVE,
    offer_destroy: zwp_primary_selection_offer_v1::DESTROY,
    ev_offer: zwp_primary_selection_offer_v1::EV_OFFER,
};

/// What a selection we own serves.
#[derive(Clone)]
pub(super) enum Payload {
    Bytes(Arc<[u8]>),
    /// A range of a note's text as it was when it was selected. The rope shares its
    /// storage with the note, so nothing is copied until somebody pastes.
    Text(Rope, Range<usize>),
}

impl Payload {
    fn bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::Bytes(bytes) => Cow::Borrowed(bytes),
            Self::Text(rope, range) => Cow::Owned(rope.byte_slice(range.clone()).into_bytes()),
        }
    }
}

/// Which object of a selection an event is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Device,
    Source,
    Offer,
}

/// One selection: the objects it runs over, what we serve while we own it, and the
/// offers a paste reads. Its manager is None when the compositor has none, and then
/// copying to it and pasting from it do nothing.
pub(super) struct SelectionState {
    ops: &'static Ops,
    manager: Option<u32>,
    /// The bound manager's version, which its devices share.
    version: u32,
    device: u32,
    /// Our live source, 0 while another program owns the selection.
    source: u32,
    /// Our selection, shared with the threads serving it, so a transfer keeps the
    /// one it started with.
    data: Payload,
    /// The transfers of our selection now in flight.
    serving: Arc<AtomicUsize>,
    /// The types we advertise: text for text, the image's own for a copied image.
    mimes: Vec<&'static str>,
    /// An offer whose types are arriving, 0 once it becomes the selection.
    incoming_offer: u32,
    incoming_text_mime: Option<String>,
    /// The image type this offer carries, if it carries one we decode.
    incoming_image_mime: Option<String>,
    selection_offer: u32,
    selection_text_mime: Option<String>,
    selection_image_mime: Option<String>,
}

impl SelectionState {
    fn new(ops: &'static Ops) -> Self {
        Self {
            ops,
            manager: None,
            version: 0,
            device: 0,
            source: 0,
            data: Payload::Bytes(Arc::default()),
            serving: Arc::default(),
            mimes: Vec::new(),
            incoming_offer: 0,
            incoming_text_mime: None,
            incoming_image_mime: None,
            selection_offer: 0,
            selection_text_mime: None,
            selection_image_mime: None,
        }
    }

    /// Use the manager bound as id at version.
    pub(super) fn set_manager(&mut self, id: u32, version: u32) {
        self.manager = Some(id);
        self.version = version;
    }

    /// Our own selection's bytes, when it is an image or text as image asks.
    fn own_copy(&self, image: bool) -> Option<Cow<'_, [u8]>> {
        let has = |m: &&str| match image {
            true => IMAGE_MIMES.contains(m),
            false => is_text_mime(m),
        };
        (self.source != 0 && self.mimes.iter().any(has)).then(|| self.data.bytes())
    }

    /// Whether a paste of this selection has text to insert.
    pub(super) fn has_text(&self) -> bool {
        match self.source {
            0 => self.selection_offer != 0 && self.selection_text_mime.is_some(),
            _ => self.mimes.iter().any(|m| is_text_mime(m)),
        }
    }

    fn part_of(&self, object: u32) -> Option<Part> {
        match object {
            0 => None,
            _ if object == self.device => Some(Part::Device),
            _ if object == self.source => Some(Part::Source),
            _ if object == self.incoming_offer => Some(Part::Offer),
            _ => None,
        }
    }

    /// The compositor introduces an offer, whose types follow. Returns the offer to
    /// destroy: one that never became the selection, as a drag over the window makes.
    fn introduce(&mut self, offer: u32) -> Option<u32> {
        self.incoming_text_mime = None;
        self.incoming_image_mime = None;
        let unclaimed = std::mem::replace(&mut self.incoming_offer, offer);
        (unclaimed != 0).then_some(unclaimed)
    }

    /// Note one type of the incoming offer. An offer lists every flavor its source can
    /// produce, and which one a paste takes is decided at the paste.
    fn offer_mime(&mut self, mime: &str) {
        if is_text_mime(mime) && (self.incoming_text_mime.is_none() || mime == CLIPBOARD_MIMES[0]) {
            self.incoming_text_mime = Some(mime.to_string());
        }
        // The first image type we accept is kept unless the preferred one turns up
        // later.
        if let Some(image) = IMAGE_MIMES.iter().find(|m| **m == mime)
            && self.incoming_image_mime.as_deref() != Some(IMAGE_MIMES[0])
        {
            self.incoming_image_mime = Some((*image).to_string());
        }
    }

    /// The selection is now offer, or nothing for 0. Returns the offers to destroy: an
    /// incoming one that is not it, and the last selection's. Neither is remembered,
    /// since the compositor can give a destroyed offer's id to the other selection.
    fn select(&mut self, offer: u32) -> [Option<u32>; 2] {
        let incoming = std::mem::take(&mut self.incoming_offer);
        let ours = offer != 0 && offer == incoming;
        self.selection_text_mime = self.incoming_text_mime.take().filter(|_| ours);
        self.selection_image_mime = self.incoming_image_mime.take().filter(|_| ours);
        let last = std::mem::replace(&mut self.selection_offer, offer);
        [incoming, last].map(|id| (id != 0 && id != offer).then_some(id))
    }
}

/// The two selections, by Which.
pub(super) struct Selections {
    clipboard: SelectionState,
    primary: SelectionState,
}

impl Selections {
    pub(super) fn new() -> Self {
        Self {
            clipboard: SelectionState::new(&CLIPBOARD_OPS),
            primary: SelectionState::new(&PRIMARY_OPS),
        }
    }

    /// The transfers of our selections still in flight.
    pub(super) fn serving(&self) -> usize {
        [&self.clipboard, &self.primary]
            .iter()
            .map(|s| s.serving.load(Ordering::Acquire))
            .sum()
    }

    /// The selection object belongs to, and which part of it that is.
    pub(super) fn part_of(&self, object: u32) -> Option<(Which, Part)> {
        [Which::Clipboard, Which::Primary]
            .into_iter()
            .find_map(|which| Some((which, self[which].part_of(object)?)))
    }
}

impl Index<Which> for Selections {
    type Output = SelectionState;

    fn index(&self, which: Which) -> &SelectionState {
        match which {
            Which::Clipboard => &self.clipboard,
            Which::Primary => &self.primary,
        }
    }
}

impl IndexMut<Which> for Selections {
    fn index_mut(&mut self, which: Which) -> &mut SelectionState {
        match which {
            Which::Clipboard => &mut self.clipboard,
            Which::Primary => &mut self.primary,
        }
    }
}

impl State {
    /// Ask which's offer for mime, returning the pipe its source sends through. The
    /// request has to have reached the compositor before anything can arrive, so it
    /// is flushed, waiting on the socket for room if it has to.
    fn receive_offer(&mut self, which: Which, mime: &str) -> Result<paste::Receive> {
        let sel = &self.selections[which];
        let (read_end, write_end) = ffi::pipe()?;
        self.conn.request_with_fd(
            sel.selection_offer,
            sel.ops.receive,
            &[Arg::Str(mime)],
            write_end.as_raw_fd(),
        )?;
        drop(write_end);
        if !self.conn.flush_within(Limits::CLIPBOARD.idle)? {
            return Err(Error::msg(
                "the compositor is not reading, so the paste could not be asked for",
            ));
        }
        paste::Receive::new(read_end, Limits::CLIPBOARD, Instant::now())
    }

    /// Create the device that drives each selection, once both the seat and its
    /// manager are bound. Without the managers editing still works, just with no copy
    /// and paste.
    pub(super) fn bind_selections(&mut self) {
        let Some(seat) = self.seat else {
            return;
        };
        for which in [Which::Clipboard, Which::Primary] {
            let sel = &self.selections[which];
            let (Some(manager), 0) = (sel.manager, sel.device) else {
                continue;
            };
            let get_device = sel.ops.get_device;
            let device = self.alloc_id();
            self.conn.request(
                manager,
                get_device,
                &[Arg::NewId(device), Arg::Object(seat)],
            );
            self.selections[which].device = device;
        }
    }

    /// Let go of the selections' devices with their seat, and of what other programs
    /// offered through them. Our own selections stay, for pasting within the editor.
    pub(super) fn release_selections(&mut self) {
        for which in [Which::Clipboard, Which::Primary] {
            let sel = &mut self.selections[which];
            for offer in sel.select(0).into_iter().flatten() {
                self.conn.request(offer, sel.ops.offer_destroy, &[]);
            }
            let device = std::mem::take(&mut sel.device);
            if device != 0 && sel.version >= sel.ops.release_since {
                self.conn.request(device, sel.ops.release_device, &[]);
            }
        }
    }

    /// Handle an event for part of selection which.
    pub(super) fn on_selection(
        &mut self,
        (which, part): (Which, Part),
        opcode: u16,
        r: &mut Reader,
    ) -> Result<()> {
        let sel = &mut self.selections[which];
        let ops = sel.ops;
        match part {
            Part::Device => {
                let unused = if opcode == ops.ev_data_offer {
                    [sel.introduce(r.u32()?), None]
                } else if opcode == ops.ev_selection {
                    sel.select(r.u32()?)
                } else {
                    [None, None]
                };
                for offer in unused.into_iter().flatten() {
                    self.conn.request(offer, ops.offer_destroy, &[]);
                }
            }
            Part::Offer if opcode == ops.ev_offer => sel.offer_mime(r.string()?),
            // A target is pasting our data: write it to the supplied fd. Every MIME we
            // advertise maps to the same bytes (text encodings, or the one image
            // type), so the requested MIME does not change what we send.
            Part::Source if opcode == ops.ev_send => {
                let _mime = r.string()?;
                let fd = self
                    .conn
                    .take_fd()
                    .ok_or_else(|| Error::msg("a selection's send arrived without its fd"))?;
                self.serve_selection(which, fd);
            }
            // Another selection replaced ours; tear the source down.
            Part::Source if opcode == ops.ev_cancelled => self.destroy_source(which),
            Part::Offer | Part::Source => {}
        }
        Ok(())
    }

    /// Put the focused editor's selection on the clipboard. No-op without one.
    pub(super) fn copy_selection(&mut self) -> Result<()> {
        let i = self.active_editor();
        if let Some(text) = self.editors[i].text.selected_text() {
            self.set_clipboard(text.into_bytes(), CLIPBOARD_MIMES.to_vec());
        }
        Ok(())
    }

    /// Copy the focused editor's selection, then delete it.
    pub(super) fn cut_selection(&mut self) -> Result<()> {
        let i = self.active_editor();
        let Some(text) = self.editors[i].text.selected_text() else {
            return Ok(());
        };
        self.set_clipboard(text.into_bytes(), CLIPBOARD_MIMES.to_vec());
        if self.editors[i].text.backspace() {
            self.after_edit();
        }
        Ok(())
    }

    /// Put the selected image on the clipboard. No-op if nothing is selected.
    pub(super) fn copy_selected_image(&mut self) -> Result<()> {
        let i = self.active_editor();
        if let Some(ls) = self.editors[i].selected_picture() {
            self.copy_image(i, ls);
        }
        Ok(())
    }

    /// Put the file bytes of the image whose logical line starts at ls in editor i
    /// on the clipboard as image/png or image/jpeg. The image lane reads the file,
    /// and the clipboard is set when the bytes arrive.
    pub(super) fn copy_image(&mut self, i: usize, ls: usize) {
        self.copy_picture(i, ls, Copying::Picture);
    }

    /// Put the path of that same image's file on the clipboard as text, absolute
    /// and with symlinks resolved, however the note names it. No-op under the same
    /// conditions as copy_image.
    pub(super) fn copy_image_path(&mut self, i: usize, ls: usize) {
        self.copy_picture(i, ls, Copying::Path);
    }

    fn copy_picture(&mut self, i: usize, ls: usize, what: Copying) {
        let Some(raw) = self.image_path_at(i, ls) else {
            return;
        };
        let Some(path) = self.editors[i].images.source(&raw) else {
            return;
        };
        let lanes = &self.lanes;
        if !self
            .pictures
            .copy(path.to_path_buf(), what, &mut |tag, request| {
                lanes.send_image(tag, request)
            })
        {
            eprintln!("bnknotes: could not copy the image: the image lane is busy");
        }
    }

    /// A copied picture's file bytes arrived, or could not be read. Only the
    /// latest copy sets the clipboard.
    pub(super) fn picture_bytes(&mut self, op: u32, result: std::result::Result<Vec<u8>, String>) {
        if !self.pictures.copied(op) {
            return;
        }
        match result.and_then(|bytes| match image::mime(&bytes) {
            Some(mime) => Ok((bytes, mime)),
            None => Err("the file is no longer a PNG or a JPEG".to_string()),
        }) {
            Ok((bytes, mime)) => self.set_clipboard(bytes, vec![mime]),
            Err(e) => eprintln!("bnknotes: could not copy the image: {e}"),
        }
    }

    /// A copied picture's real path arrived, or could not be resolved. Only the
    /// latest copy sets the clipboard.
    pub(super) fn picture_path(&mut self, op: u32, result: std::result::Result<PathBuf, String>) {
        if !self.pictures.copied(op) {
            return;
        }
        match result {
            Ok(path) => self.copy_path(path),
            Err(e) => eprintln!("bnknotes: could not copy the image path: {e}"),
        }
    }

    /// Put path on the clipboard as text.
    pub(super) fn copy_path(&mut self, path: PathBuf) {
        self.set_clipboard(path.into_os_string().into_vec(), CLIPBOARD_MIMES.to_vec());
    }

    /// The raw destination path of the image whose logical line starts at `ls` in
    /// editor `i`, or `None` if that line is no longer a standalone image. An offset
    /// held across an edit (an open menu's) can land mid-line, which names no image.
    pub(super) fn image_path_at(&self, i: usize, ls: usize) -> Option<String> {
        let rope = self.editors[i].text.rope();
        let (start, le) = rope.line_content_range(rope.byte_to_line(ls));
        if start != ls {
            return None;
        }
        let line = rope.slice(ls..le).as_cow();
        let link = markdown::standalone_image(&line)?;
        Some(line[link.path.0..link.path.1].to_string())
    }

    /// Become the clipboard owner serving `data` under `mimes`. A picture copy still
    /// waiting is dropped, so the later copy stays on the clipboard.
    pub(super) fn set_clipboard(&mut self, data: Vec<u8>, mimes: Vec<&'static str>) {
        self.pictures.cancel_copy();
        self.own_selection(Which::Clipboard, Payload::Bytes(data.into()), mimes);
    }

    /// Become which's owner serving data under mimes, replacing any source we held.
    pub(super) fn own_selection(&mut self, which: Which, data: Payload, mimes: Vec<&'static str>) {
        let sel = &self.selections[which];
        let (Some(manager), true) = (sel.manager, sel.device != 0) else {
            return;
        };
        let ops = sel.ops;
        self.destroy_source(which);
        let source = self.alloc_id();
        self.conn
            .request(manager, ops.create_source, &[Arg::NewId(source)]);
        for mime in &mimes {
            self.conn
                .request(source, ops.source_offer, &[Arg::Str(mime)]);
        }
        let sel = &mut self.selections[which];
        self.conn.request(
            sel.device,
            ops.set_selection,
            &[Arg::Object(source), Arg::Uint(self.last_serial)],
        );
        sel.source = source;
        sel.data = data;
        sel.mimes = mimes;
    }

    /// Paste the clipboard at the caret: its text, fitted to the line or exactly as
    /// copied by the paste mode, or an image filed into the vault and embedded.
    ///
    /// Which one is not simply "an image if there is one". A source offers every
    /// flavor it can produce, so the flavors together say what was copied better
    /// than any one does: plain text alongside an image means text was copied and the
    /// image is a rendering of it (a spreadsheet cell, a formatted quote), while an
    /// image alongside only markup means the image was copied and the markup is a tag
    /// pointing at it (a browser's "Copy Image"). So plain text wins over an image,
    /// and an image wins over rich text alone.
    pub(super) fn paste(&mut self, mode: PasteMode) {
        self.keep_shown(self.active_editor());
        if self.clipboard_offers_image() && !self.clipboard_offers_plain_text() {
            // A paste that cannot be filed says so and stops, rather than quietly
            // pasting an <img> tag's markup instead of the picture it names.
            match self.picture_paste() {
                Ok(paste) => self.begin_paste(PasteTarget::Picture(paste)),
                Err(e) => eprintln!("bnknotes: could not paste the image: {e}"),
            }
            return;
        }
        let d = &self.editors[self.active_editor()];
        let (doc, at) = (d.id, Spot::of(&d.text));
        self.begin_paste(PasteTarget::Text { doc, mode, at });
    }

    /// Whether the clipboard holds an image this can decode.
    pub(super) fn clipboard_offers_image(&self) -> bool {
        let clipboard = &self.selections[Which::Clipboard];
        if clipboard.source != 0 {
            return clipboard.mimes.iter().any(|m| IMAGE_MIMES.contains(m));
        }
        clipboard.selection_image_mime.is_some() && clipboard.selection_offer != 0
    }

    /// Whether the clipboard holds plain text, as opposed to the rich text a source
    /// offers alongside an image to describe it.
    fn clipboard_offers_plain_text(&self) -> bool {
        let clipboard = &self.selections[Which::Clipboard];
        if clipboard.source != 0 {
            return clipboard.mimes.iter().any(|m| is_plain_text_mime(m));
        }
        clipboard
            .selection_text_mime
            .as_deref()
            .is_some_and(is_plain_text_mime)
    }

    /// Paste the clipboard into target.
    pub(super) fn begin_paste(&mut self, target: PasteTarget) {
        self.begin_paste_from(Which::Clipboard, target);
    }

    /// Paste which into target. The editor's own selection is answered from its own
    /// copy; another program's is received from the poll loop and lands when the last
    /// byte arrives. One paste is received at a time.
    pub(super) fn begin_paste_from(&mut self, which: Which, target: PasteTarget) {
        if self.paste_arriving() {
            return;
        }
        let image = target.wants_image();
        let sel = &self.selections[which];
        if sel.source != 0 {
            if let Some(bytes) = sel.own_copy(image).map(Cow::into_owned) {
                self.land_paste(target, Ok(bytes));
            }
            return;
        }
        let mime = match image {
            true => &sel.selection_image_mime,
            false => &sel.selection_text_mime,
        };
        let (Some(mime), true) = (mime.clone(), sel.selection_offer != 0) else {
            return;
        };
        match self.receive_offer(which, &mime) {
            Ok(receive) => {
                if self.pastes.begin(receive, target).is_err() {
                    eprintln!("bnknotes: a paste is still arriving, so this one is not made");
                }
            }
            Err(e) => eprintln!("bnknotes: paste failed: {e}"),
        }
    }

    /// Whether a paste is still being received, which keeps another from being made.
    pub(super) fn paste_arriving(&self) -> bool {
        let arriving = self.pastes.is_receiving();
        if arriving {
            eprintln!("bnknotes: a paste is still arriving, so this one is not made");
        }
        arriving
    }

    /// Read what the paste's sender has sent. A paste that is whole lands, one given
    /// up says why, and either way the keys typed behind it are applied after.
    pub(super) fn pump_paste(&mut self, now: Instant) -> Result<()> {
        let Some((target, result)) = self.pastes.read(now) else {
            return Ok(());
        };
        self.land_paste(target, result);
        self.replay_held()
    }

    /// Take a keyboard event, held while a paste is received so keys typed after
    /// the paste land after it. A keymap carries a descriptor and is taken at once.
    /// A change of modifiers is applied at once and also held.
    pub(super) fn take_keyboard(&mut self, event: Message) -> Result<()> {
        if event.opcode == wl_keyboard::EV_KEYMAP {
            return self.on_keyboard(event.opcode, &mut Reader::new(event.body()));
        }
        if event.opcode == wl_keyboard::EV_MODIFIERS && self.pastes.is_receiving() {
            let mut r = Reader::new(event.body());
            self.last_serial = r.u32()?;
            self.modifiers.ahead(Modifiers::read(&mut r)?, &self.xkb);
        }
        self.take_in_order(event)
    }

    /// Take an event that keeps its place behind a paste being received: a keyboard
    /// event, or the window's close, which would otherwise save and quit before the
    /// paste and the keys typed behind it land.
    pub(super) fn take_in_order(&mut self, event: Message) -> Result<()> {
        match self.pastes.hold(event) {
            Hold::Held => Ok(()),
            Hold::Now(event) => self.apply_in_order(&event),
            Hold::Full(event) => {
                eprintln!("bnknotes: paste given up: too many keys pressed while it arrived");
                self.replay_held()?;
                self.take_in_order(event)
            }
        }
    }

    fn apply_in_order(&mut self, event: &Message) -> Result<()> {
        if self.keyboard != 0 && event.object == self.keyboard {
            return self.on_keyboard(event.opcode, &mut Reader::new(event.body()));
        }
        if event.object == self.toplevel && event.opcode == xdg_toplevel::EV_CLOSE {
            self.request_quit();
        }
        Ok(())
    }

    /// Apply the events held behind a paste, in order, until none are left or one
    /// of them begins another paste.
    fn replay_held(&mut self) -> Result<()> {
        while let Some(event) = self.pastes.next_held(&mut self.modifiers, &self.xkb) {
            self.apply_in_order(&event)?;
        }
        Ok(())
    }

    /// Land a paste's bytes in its target, if the target is still there.
    fn land_paste(&mut self, target: PasteTarget, result: std::result::Result<Vec<u8>, String>) {
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(why) => {
                eprintln!("bnknotes: paste failed: {why}");
                return;
            }
        };
        // Text that is not UTF-8 pastes lossily, as our own selection does.
        let text = |bytes: Vec<u8>| {
            String::from_utf8(bytes)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
        };
        match target {
            PasteTarget::Text { doc, mode, at } => self.land_text(doc, mode, at, &text(bytes)),
            PasteTarget::Picture(paste) => {
                if let Err(e) = self.land_picture(paste, bytes) {
                    eprintln!("bnknotes: could not paste the image: {e}");
                }
            }
            PasteTarget::Icon { vault } => self.set_icon(&vault, bytes),
            PasteTarget::NameField(edit) => {
                let Some(naming) = self
                    .tree
                    .naming
                    .as_mut()
                    .filter(|n| n.edit == edit && n.sent.is_none())
                else {
                    eprintln!("bnknotes: the name field closed before the paste arrived");
                    return;
                };
                if naming.field.insert(&text(bytes)) {
                    naming.error = None;
                    self.dirty = true;
                }
            }
            PasteTarget::Palette { epoch } => {
                let Some(palette) = self
                    .palette
                    .as_mut()
                    .filter(|_| epoch == self.palette_epoch)
                else {
                    eprintln!("bnknotes: the palette closed before the paste arrived");
                    return;
                };
                palette.push_str(&text(bytes));
                self.answer_palette_query();
                self.dirty = true;
            }
            PasteTarget::Find { doc } => {
                let Some(d) = self
                    .editors
                    .iter_mut()
                    .find_map(|g| g.doc_by_id_mut(doc))
                    .filter(|d| d.find.is_open())
                else {
                    eprintln!("bnknotes: the find bar closed before the paste arrived");
                    return;
                };
                let target = d.find.push_str(&text(bytes), &d.text);
                if self.editors[self.active_editor()].id == doc {
                    self.land_on_match(target);
                } else {
                    self.dirty = true;
                }
            }
        }
    }

    /// The picture paste the clipboard's image would make, into the focused note.
    fn picture_paste(&self) -> Result<Paste> {
        let vault = self
            .tree
            .root()
            .ok_or_else(|| Error::msg("no vault is open to file the image in"))?
            .to_path_buf();
        let doc = &self.editors[self.active_editor()];
        if !doc.is_ready() {
            return Err(Error::msg("the note is still loading"));
        }
        let replaces = doc
            .text
            .selection()
            .map(|range| (doc.text.version(), range));
        Ok(Paste {
            doc: doc.id,
            replaces,
            vault,
            stamp: timestamp()?,
        })
    }

    /// Send a pasted image to be decoded on the image lane before it is filed in
    /// the vault's attachment folder, so a picture the editor cannot draw, or one
    /// past the dimension limits, is never written.
    fn land_picture(&mut self, paste: Paste, bytes: Vec<u8>) -> Result<()> {
        if image::extension(&bytes).is_none() {
            return Err(Error::msg("the clipboard's image is not a PNG or a JPEG"));
        }
        if !self
            .editors
            .iter()
            .any(|g| g.docs().any(|d| d.id == paste.doc))
        {
            return Err(Error::msg("its note was closed before it arrived"));
        }
        let lanes = &self.lanes;
        self.pictures
            .paste(
                paste,
                bytes,
                image::Limits::default(),
                &mut |tag, request| lanes.send_image(tag, request),
            )
            .map_err(Error::msg)
    }

    /// A pasted picture's bytes are decoded, or are not a picture the editor can
    /// draw: the file is written next, on the file lane.
    pub(super) fn picture_decoded(
        &mut self,
        op: u32,
        result: std::result::Result<(image::Image, Vec<u8>), String>,
    ) {
        let Some(paste) = self.pictures.pasted(op) else {
            return;
        };
        if let Err(e) = self.write_picture(op, paste, result) {
            self.pictures.paste_done(op);
            eprintln!("bnknotes: could not paste the image: {e}");
        }
    }

    fn write_picture(
        &mut self,
        op: u32,
        paste: Paste,
        result: std::result::Result<(image::Image, Vec<u8>), String>,
    ) -> std::result::Result<(), String> {
        let (image, bytes) = result?;
        let ext = image::extension(&bytes).ok_or("the image is not a PNG or a JPEG")?;
        let job = PictureJob {
            op,
            doc: paste.doc,
            replaces: paste.replaces,
            vault: paste.vault,
            bytes,
            ext,
            stamp: paste.stamp,
            image,
        };
        let lanes = &self.lanes;
        if self
            .files
            .send_once(Request::WritePicture(Box::new(job)), &mut |tag, request| {
                lanes.send_file(tag, request)
            })
        {
            Ok(())
        } else {
            Err("the file lane is busy".to_string())
        }
    }

    /// A pasted picture's file is written, or could not be. Its embed goes in at
    /// the caret of the note it was pasted into; a note closed since gets no
    /// embed, and the file stays in the vault.
    pub(super) fn picture_written(
        &mut self,
        op: u32,
        doc: DocId,
        replaces: Option<(u64, (usize, usize))>,
        image: image::Image,
        result: std::result::Result<(String, PathBuf), String>,
    ) {
        self.pictures.paste_done(op);
        let (name, path) = match result {
            Ok(written) => written,
            Err(e) => {
                eprintln!("bnknotes: could not paste the image: {e}");
                return;
            }
        };
        let written = (image, path);
        if !embed_picture(&mut self.editors, doc, &name, replaces, written, &self.quit) {
            eprintln!("bnknotes: the pasted image is saved as {name}, but its note is closed");
            return;
        }
        // The embed can be the first unsaved edit of a note no save goes out for.
        self.ask_again();
        if self.editors[self.active_editor()].id == doc {
            self.after_edit();
        } else {
            self.dirty = true;
        }
    }

    /// Destroy our source for which, if there is one, and let go of what it served. A
    /// send already on its way for it still carries an fd, so the source stays known
    /// as retired until the compositor confirms the deletion.
    fn destroy_source(&mut self, which: Which) {
        let sel = &mut self.selections[which];
        sel.data = Payload::Bytes(Arc::default());
        sel.mimes.clear();
        let source = std::mem::take(&mut sel.source);
        if source != 0 {
            self.conn.request(source, sel.ops.source_destroy, &[]);
            self.retired.retire(source, sel.ops.ev_send);
        }
    }

    fn serve_selection(&mut self, which: Which, fd: OwnedFd) {
        let sel = &self.selections[which];
        serve(
            sel.data.clone(),
            fd,
            &sel.serving,
            self.lanes.wake().signal_fd().ok(),
        );
    }

    /// Land pasted text in note doc, in whichever pane holds it.
    fn land_text(&mut self, doc: DocId, mode: PasteMode, at: Spot, text: &str) {
        let rects = [self.editor_rect(0), self.editor_rect(1)];
        let fonts = &self.fonts;
        if !paste_text_into(&mut self.editors, (&rects, fonts), doc, (mode, at), text) {
            eprintln!("bnknotes: the paste's note is closed or still loading");
            return;
        }
        // A paste is an edit like any other: the same settling every keystroke gets,
        // so the title's modified marker is not left reading clean over pasted text.
        if self.editors[self.active_editor()].id == doc {
            self.after_edit();
        } else {
            self.dirty = true;
        }
    }
}

/// Paste text into note doc where the paste was made, fitted to its line or
/// exactly as copied by mode. rects are the groups' editor columns, in order.
/// False when the note is closed or not loaded.
fn paste_text_into(
    groups: &mut [PaneGroup],
    (rects, fonts): (&[Rect], &Fonts),
    doc: DocId,
    (mode, at): (PasteMode, Spot),
    text: &str,
) -> bool {
    let Some((d, rect)) = groups
        .iter_mut()
        .zip(rects)
        .find_map(|(g, rect)| g.doc_by_id_mut(doc).map(|d| (d, *rect)))
        .filter(|(d, _)| d.is_ready())
    else {
        return false;
    };
    if text.is_empty() {
        return true;
    }
    at.restore(&mut d.text);
    // Pasted text can carry CRLF or lone CR (from another program or platform); the
    // buffer only ever holds '\n', as a file load makes it.
    let text = file::normalize_newlines(text);
    match mode {
        PasteMode::Fit => d.paste_text(fonts, rect, &text),
        PasteMode::Verbatim => d.insert_text(fonts, rect, &text),
    }
    true
}

/// Whether a clipboard MIME type carries text we can paste.
pub(super) fn is_text_mime(mime: &str) -> bool {
    mime.starts_with("text/") || mime == "UTF8_STRING"
}

/// Whether a clipboard MIME type carries text as text, rather than as markup
/// describing something else. What separates a copied paragraph from the `<img>` tag
/// a browser offers beside a copied image.
fn is_plain_text_mime(mime: &str) -> bool {
    mime.starts_with("text/plain") || mime == "UTF8_STRING"
}

/// The local wall-clock stamp a pasted image is named with: `YYYYMMDDHHMMSS`, to the
/// second. Local rather than UTC because the name is read by a person looking for
/// what they pasted this morning.
fn timestamp() -> Result<String> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| Error::msg("the system clock is before 1970"))?
        .as_secs();
    let now = i64::try_from(secs)
        .ok()
        .and_then(ffi::local_time)
        .ok_or_else(|| Error::msg("cannot read the local time"))?;
    Ok(format!(
        "{:04}{:02}{:02}{:02}{:02}{:02}",
        now.year, now.month, now.day, now.hour, now.minute, now.second
    ))
}

/// Put an embed of the picture filed as name at the caret of document doc, on a
/// line of its own, and hold the picture decoded from the file at its path under
/// that name. False when doc is no longer open, or cannot take an edit.
fn embed_picture(
    groups: &mut [PaneGroup],
    doc: DocId,
    name: &str,
    replaces: Option<(u64, (usize, usize))>,
    (image, path): (image::Image, PathBuf),
    quit: &Quit,
) -> bool {
    let Some(d) = groups
        .iter_mut()
        .find_map(|g| g.doc_by_id_mut(doc))
        .filter(|d| d.is_ready())
    else {
        return false;
    };
    d.insert_embed(name, replaces);
    d.images.insert_file(name.to_string(), image, path);
    // No autosave runs while the window waits to quit, so the note is asked for
    // its save here and the wait covers the embed.
    if !quit.is_running() {
        d.want_save();
    }
    true
}

/// Write data to a target's pipe on a worker thread, so a target that reads
/// slowly, or not at all, cannot stall the event loop. Past MAX_SERVES transfers in
/// flight a request is refused by closing its pipe, which the target reads as an
/// empty selection. The thread signals wake as it ends, for the quit's wait.
fn serve(data: Payload, fd: OwnedFd, serving: &Arc<AtomicUsize>, wake: Option<OwnedFd>) {
    let Some(slot) = ServeSlot::take(serving, wake) else {
        eprintln!("bnknotes: clipboard serve refused: {MAX_SERVES} already in flight");
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("clipboard-serve".into())
        .spawn(move || {
            // A target that closes its read end early makes the write fail
            // (EPIPE), which is reported and otherwise harmless. The pipe closes
            // when fd drops, which is the target's end of data.
            if let Err(e) = ffi::write_all(fd.as_raw_fd(), &data.bytes()) {
                eprintln!("bnknotes: clipboard serve failed: {e}");
            }
            drop(slot);
        });
    if let Err(e) = spawned {
        eprintln!("bnknotes: clipboard serve failed: {e}");
    }
}

/// One transfer's place in the in-flight count, given back when it drops: when the
/// transfer ends, or with the thread's closure if the thread never starts. The wake
/// is signaled after, so a quit waiting on the count sees it fall.
struct ServeSlot {
    serving: Arc<AtomicUsize>,
    wake: Option<OwnedFd>,
}

impl ServeSlot {
    fn take(serving: &Arc<AtomicUsize>, wake: Option<OwnedFd>) -> Option<Self> {
        serving
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_SERVES).then_some(n + 1)
            })
            .ok()
            .map(|_| Self {
                serving: Arc::clone(serving),
                wake,
            })
    }
}

impl Drop for ServeSlot {
    fn drop(&mut self) {
        self.serving.fetch_sub(1, Ordering::AcqRel);
        if let Some(wake) = &self.wake {
            ffi::event_signal(wake.as_raw_fd());
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::platform::test_dir::TestDir;
    use std::time::Duration;

    use crate::app::clipboard::*;
    use crate::render::image::{Lookup, Waiting};

    /// A decoded picture and the file it was written to.
    fn written(name: &str) -> (image::Image, PathBuf) {
        let image = image::Image {
            pixels: vec![0; 4],
            width: 2,
            height: 2,
        };
        (
            image,
            PathBuf::from("/home/user/vault/attachments").join(name),
        )
    }

    #[test]
    fn a_picture_pasted_into_a_tab_that_closed_is_kept_and_reported() {
        let dir = TestDir::new("embed");
        let (pasted, other) = (dir.join("pasted.md"), dir.join("other.md"));
        std::fs::write(&pasted, "text").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&pasted);
        groups[1].open_loaded(&other);
        let doc = groups[0].id;
        // Its note open, the embed goes at that note's caret, whichever pane has focus,
        // and draws the decoded picture with no read of the file.
        let name = "Pasted image 1.png";
        assert!(embed_picture(
            &mut groups,
            doc,
            name,
            None,
            written(name),
            &Quit::Running
        ));
        assert_eq!(groups[0].text.text(), "![[Pasted image 1.png]]\ntext");
        let store = &mut groups[0].images;
        assert_eq!(store.ensure(name, Waiting::Placeholder), Lookup::Ready);
        assert!(!store.has_wants());
        assert_eq!(store.source(name), Some(written(name).1.as_path()));
        // Its note closed, nothing is inserted anywhere.
        groups[0].close(0);
        let name = "Pasted image 2.png";
        assert!(!embed_picture(
            &mut groups,
            doc,
            name,
            None,
            written(name),
            &Quit::Running
        ));
        assert_eq!(groups[1].text.text(), "other\n");
    }

    #[test]
    fn an_embed_landing_while_the_window_waits_to_quit_is_saved_before_it_goes() {
        use crate::lane::file::FileDesk;
        use crate::quit::Step;
        let dir = TestDir::new("embed-quit");
        let note = dir.join("note.md");
        std::fs::write(&note, "text").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&note);
        let doc = groups[0].id;
        let mut desk = FileDesk::default();
        // The window was closed with the picture still on its way: no note is at
        // risk, so the wait begins, and it holds for the picture.
        let mut quit = Quit::Running;
        let t0 = Instant::now();
        assert!(matches!(
            quit.close(t0, &mut groups, desk.departing()),
            crate::quit::Next::Wait
        ));
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 1), true, 0, None),
            Step::Nothing
        );
        // The picture is written and its embed lands: the note has a save to wait
        // for, and the file on disk has the embed when the wait moves on.
        let name = "Pasted image 1.png";
        assert!(embed_picture(
            &mut groups,
            doc,
            name,
            None,
            written(name),
            &quit
        ));
        assert_eq!(desk.saving(&groups), 1);
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::Nothing
        );
        desk.serve_inline(&mut groups, 0);
        assert_eq!(
            quit.step(t0, (desk.saving(&groups), 0), true, 0, None),
            Step::SaveLayout
        );
        assert_eq!(
            std::fs::read_to_string(&note).unwrap(),
            "![[Pasted image 1.png]]\ntext"
        );
    }

    #[test]
    fn an_embed_landing_in_a_deleted_note_turns_the_wait_to_quit_into_the_panel() {
        let dir = TestDir::new("embed-gone");
        let note = dir.join("note.md");
        std::fs::write(&note, "text").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&note);
        std::fs::remove_file(&note).unwrap();
        groups[0].recheck_now();
        let doc = groups[0].id;
        // Nothing is at risk at the close, so the quit waits for the picture.
        let mut quit = Quit::Running;
        let next = quit.close(Instant::now(), &mut groups, std::iter::empty());
        assert!(matches!(next, crate::quit::Next::Wait));
        let name = "Pasted image 1.png";
        assert!(embed_picture(
            &mut groups,
            doc,
            name,
            None,
            written(name),
            &quit
        ));
        let asked = quit.ask(None, &groups).expect("the embed is unsaved");
        assert_eq!(asked.items()[0].risk, crate::pane::AtRisk::Deleted);
        assert!(!note.exists());
    }

    #[test]
    fn the_embed_takes_the_selection_it_was_pasted_over_and_no_other() {
        let dir = TestDir::new("embed-sel");
        let open = |seed: u64, text: &str| {
            let path = dir.join(format!("{seed}.md"));
            std::fs::write(&path, text).unwrap();
            let mut groups = [PaneGroup::with_seed(seed), PaneGroup::with_seed(seed + 100)];
            groups[0].open_loaded(&path);
            groups
        };
        let select = |groups: &mut [PaneGroup; 2], from: usize, to: usize| {
            groups[0].text.set_cursor(from, false);
            groups[0].text.set_cursor(to, true);
            let text = &groups[0].text;
            text.selection().map(|range| (text.version(), range))
        };
        // The selection the paste was made over, still there: the embed replaces it.
        let mut groups = open(1, "one two\nthree");
        let replaces = select(&mut groups, 4, 7);
        let doc = groups[0].id;
        assert!(embed_picture(
            &mut groups,
            doc,
            "a.png",
            replaces,
            written("a.png"),
            &Quit::Running
        ));
        assert_eq!(groups[0].text.text(), "one \n![[a.png]]\n\nthree");
        // No selection at the paste, and one made while the file was written: the
        // selected words stay, and the embed goes in at the caret.
        let mut groups = open(2, "one two\nthree");
        select(&mut groups, 4, 7);
        let doc = groups[0].id;
        assert!(embed_picture(
            &mut groups,
            doc,
            "b.png",
            None,
            written("b.png"),
            &Quit::Running
        ));
        assert_eq!(groups[0].text.text(), "one two\n![[b.png]]\n\nthree");
        // The same range selected again after an edit is not the paste's.
        let mut groups = open(3, "one two\nthree");
        let replaces = select(&mut groups, 4, 7);
        groups[0].text.set_cursor(13, false);
        groups[0].text.insert_str("!");
        select(&mut groups, 4, 7);
        let doc = groups[0].id;
        assert!(embed_picture(
            &mut groups,
            doc,
            "c.png",
            replaces,
            written("c.png"),
            &Quit::Running
        ));
        assert_eq!(groups[0].text.text(), "one two\n![[c.png]]\n\nthree!");
        // A selection that ends at a line's start leaves the embed a line of its own.
        let mut groups = open(4, "abc def\nghi");
        let replaces = select(&mut groups, 4, 8);
        let doc = groups[0].id;
        assert!(embed_picture(
            &mut groups,
            doc,
            "d.png",
            replaces,
            written("d.png"),
            &Quit::Running
        ));
        assert_eq!(groups[0].text.text(), "abc \n![[d.png]]\nghi");
    }

    #[test]
    fn a_paste_whose_document_closed_is_dropped() {
        let dir = TestDir::new("paste");
        let (pasted, other) = (dir.join("pasted.md"), dir.join("other.md"));
        std::fs::write(&pasted, "> quote").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&pasted);
        groups[1].open_loaded(&other);
        groups[0].text.set_cursor(7, false);
        let fonts = Fonts::new(&markdown::all_sizes(crate::theme::FONT_SIZE)).expect("a font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let doc = groups[0].id;
        let rects = [rect; 2];
        let paste = |groups: &mut [PaneGroup; 2], mode: PasteMode, text: &str| {
            let at = Spot::of(&groups[0].text);
            paste_text_into(groups, (&rects, &fonts), doc, (mode, at), text)
        };
        // Its note open, the text lands at that note's caret, fitted to the quote
        // or exactly as copied, with CRLF made plain.
        assert!(paste(&mut groups, PasteMode::Fit, " a\r\nb"));
        assert_eq!(groups[0].text.text(), "> quote a\n> b");
        assert!(paste(&mut groups, PasteMode::Verbatim, "\nc"));
        assert_eq!(groups[0].text.text(), "> quote a\n> b\nc");
        // Its note closed, nothing lands anywhere.
        groups[0].close(0);
        assert!(!paste(&mut groups, PasteMode::Fit, "lost"));
        assert_eq!(groups[1].text.text(), "other\n");
    }

    #[test]
    fn a_paste_lands_where_ctrl_v_was_pressed() {
        let dir = TestDir::new("spot");
        let path = dir.join("note.md");
        std::fs::write(&path, "one two three").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_loaded(&path);
        let fonts = Fonts::new(&markdown::all_sizes(crate::theme::FONT_SIZE)).expect("a font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let doc = groups[0].id;
        let rects = [rect; 2];
        let mode = PasteMode::Fit;
        // Ctrl+V with "two" selected; then, while the paste arrives, a click
        // selects "three". The paste replaces "two" and "three" stays.
        groups[0].text.select_range(4, 7);
        let at = Spot::of(&groups[0].text);
        groups[0].text.select_range(8, 13);
        assert!(paste_text_into(
            &mut groups,
            (&rects, &fonts),
            doc,
            (mode, at),
            "2"
        ));
        assert_eq!(groups[0].text.text(), "one 2 three");
        // An edit while it arrives makes the offsets stale: it lands at the caret.
        groups[0].text.set_cursor(0, false);
        let at = Spot::of(&groups[0].text);
        groups[0].text.set_cursor(11, false);
        groups[0].text.insert_str("!");
        assert!(paste_text_into(
            &mut groups,
            (&rects, &fonts),
            doc,
            (mode, at),
            "?"
        ));
        assert_eq!(groups[0].text.text(), "one 2 three!?");
    }

    #[test]
    fn the_editors_own_selection_is_pasted_from_its_own_copy() {
        let mut clipboard = SelectionState::new(&CLIPBOARD_OPS);
        clipboard.data = Payload::Bytes(Arc::from(&b"copied"[..]));
        clipboard.mimes = CLIPBOARD_MIMES.to_vec();
        // Another program's selection is received, not answered from here.
        assert_eq!(clipboard.own_copy(false), None);
        clipboard.source = 9;
        assert_eq!(clipboard.own_copy(false).as_deref(), Some(&b"copied"[..]));
        assert_eq!(clipboard.own_copy(true), None, "text is no picture");
        clipboard.mimes = IMAGE_MIMES.to_vec();
        assert_eq!(clipboard.own_copy(true).as_deref(), Some(&b"copied"[..]));
        assert_eq!(clipboard.own_copy(false), None, "a picture is no text");
    }

    #[test]
    fn selected_text_is_served_as_it_was_when_selected() {
        let mut text = TextBuffer::from_text("one two three".to_string());
        let mut primary = SelectionState::new(&PRIMARY_OPS);
        assert!(!primary.has_text());
        primary.source = 9;
        primary.mimes = CLIPBOARD_MIMES.to_vec();
        primary.data = Payload::Text(text.rope().clone(), 4..7);
        text.select_range(0, 13);
        text.insert_str("gone");
        assert!(primary.has_text());
        assert_eq!(primary.own_copy(false).as_deref(), Some(&b"two"[..]));
        // A target reads the same text through its pipe.
        let (read_end, write_end) = ffi::pipe().expect("pipe");
        serve(primary.data.clone(), write_end, &primary.serving, None);
        let mut got = String::new();
        std::io::Read::read_to_string(&mut std::fs::File::from(read_end), &mut got).expect("text");
        assert_eq!(got, "two");
    }

    #[test]
    fn a_cleared_offers_id_can_name_the_other_selections_next_offer() {
        let mut selections = Selections::new();
        let clipboard = &mut selections[Which::Clipboard];
        assert_eq!(clipboard.introduce(9), None);
        clipboard.offer_mime("text/plain");
        assert_eq!(clipboard.select(9), [None, None]);
        assert!(clipboard.has_text());
        assert_eq!(
            clipboard.select(0),
            [None, Some(9)],
            "destroyed as it is cleared"
        );
        assert!(!clipboard.has_text());
        // The compositor hands the freed id to the primary selection's offer.
        assert_eq!(selections[Which::Primary].introduce(9), None);
        assert_eq!(selections.part_of(9), Some((Which::Primary, Part::Offer)));
        assert_eq!(selections.part_of(0), None, "no object is not a part");
    }

    #[test]
    fn an_offer_that_never_became_the_selection_is_destroyed() {
        let mut clipboard = SelectionState::new(&CLIPBOARD_OPS);
        clipboard.introduce(5);
        clipboard.offer_mime("text/plain");
        clipboard.select(5);
        // A drag over the window makes an offer; the next copy makes another.
        assert_eq!(clipboard.introduce(6), None, "5 is still the selection");
        clipboard.offer_mime("image/png");
        assert_eq!(clipboard.introduce(7), Some(6));
        clipboard.offer_mime("text/plain");
        assert_eq!(clipboard.select(7), [None, Some(5)]);
        assert_eq!(clipboard.selection_image_mime, None, "6 carried the image");
        assert!(clipboard.has_text());
        // The selection is cleared with a drag's offer still unclaimed.
        clipboard.introduce(8);
        assert_eq!(clipboard.select(0), [Some(8), Some(7)]);
    }

    /// A copied image runs to megabytes, past a pipe's 64 KiB buffer, and the
    /// target may not read for a while. Serving must not wait for it, and the
    /// target must still get every byte and then the end of data.
    #[test]
    fn serving_a_large_selection_returns_at_once_and_delivers_it_whole() {
        let data: Arc<[u8]> = (0..1 << 20).map(|i| i as u8).collect();
        let (read_end, write_end) = ffi::pipe().expect("pipe");
        let serving = Arc::default();
        let wake = crate::lane::Wake::new().expect("wake");
        let started = std::time::Instant::now();
        serve(
            Payload::Bytes(Arc::clone(&data)),
            write_end,
            &serving,
            Some(wake.signal_fd().expect("a wake")),
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "serving does not block"
        );

        let mut got = Vec::new();
        std::io::Read::read_to_end(&mut std::fs::File::from(read_end), &mut got)
            .expect("the whole selection, then end of data");
        assert_eq!(&got[..], &data[..]);
        // The transfer's end wakes the loop, with the count already down.
        let mut poll = ffi::PollSet::new();
        let slot = poll.add(wake.fd());
        poll.wait(Some(Duration::from_secs(10))).expect("poll");
        assert!(
            poll.readable(slot),
            "the end of the transfer wakes the loop"
        );
        assert_eq!(serving.load(Ordering::Acquire), 0);
    }

    #[test]
    fn transfers_past_the_cap_are_refused_until_one_ends() {
        let serving = Arc::default();
        let slots: Vec<_> = (0..MAX_SERVES)
            .map(|_| ServeSlot::take(&serving, None).expect("a free slot"))
            .collect();
        assert!(ServeSlot::take(&serving, None).is_none(), "the cap holds");
        drop(slots);
        assert!(
            ServeSlot::take(&serving, None).is_some(),
            "an ended transfer frees its slot"
        );
    }

    #[test]
    fn plain_text_is_told_from_the_markup_beside_an_image() {
        // What decides whether a paste takes the picture or the words: a source
        // offering plain text was copied as text, one offering only markup beside an
        // image was not.
        assert!(is_plain_text_mime("text/plain"));
        assert!(is_plain_text_mime("text/plain;charset=utf-8"));
        assert!(is_plain_text_mime("UTF8_STRING"));
        assert!(!is_plain_text_mime("text/html"));
        assert!(!is_plain_text_mime("image/png"));
        // Every plain flavor is still a text flavor.
        assert!(CLIPBOARD_MIMES.iter().all(|m| is_plain_text_mime(m)));
        assert!(CLIPBOARD_MIMES.iter().all(|m| is_text_mime(m)));
    }

    #[test]
    fn rich_text_is_text_but_not_plain_text() {
        // text/html still pastes as text when it is all there is, so it must stay a
        // text mime while losing to an image.
        assert!(is_text_mime("text/html"));
        assert!(!is_plain_text_mime("text/html"));
    }

    #[test]
    fn the_timestamp_is_fourteen_digits() {
        // YYYYMMDDHHMMSS, so attachments sort by when they were pasted.
        let stamp = timestamp().expect("the local time");
        assert_eq!(stamp.len(), 14);
        assert!(stamp.chars().all(|c| c.is_ascii_digit()));
        // A plausible year, zero-padded rather than truncated.
        let year: i32 = stamp[..4].parse().expect("a year");
        assert!((2000..2200).contains(&year), "year was {year}");
    }
}
