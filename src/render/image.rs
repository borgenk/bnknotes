//! Decoding user-provided image bytes into a flat ARGB8888 buffer for inline
//! display. This is the single seam over the external decoders (`zune`, for PNG
//! and JPEG): the rest of the editor speaks only [`Image`] and never imports a
//! decoder crate, so a backend can be swapped by rewriting this one file.
//!
//! Image decoders parse hostile, attacker-controlled bytes, so this is the one
//! place the editor leans on memory-safe third-party code rather than an
//! in-tree decoder. [`Limits`] guards against decompression bombs: an image's declared
//! dimensions are read from its header and checked before any pixel buffer is
//! allocated. The zune decoders' own built-in dimension cap (16384 square) sits
//! above that as a hard backstop, so an absurd size is refused even sooner.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use zune_core::options::DecoderOptions;

use crate::platform::error::{Error, Result};

/// A decoded image: ARGB8888 pixels (`0xAARRGGBB`, the byte order of the editor's
/// xRGB8888 shm buffer) plus dimensions. One heap allocation, sampled by the
/// renderer without further copying.
pub struct Image {
    pub pixels: Vec<u32>,
    pub width: u32,
    pub height: u32,
}

/// Its size, without the pixels.
impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.width, self.height)
    }
}

/// Caps applied before decoding to bound work and memory on hostile or malformed
/// input. An image whose declared dimensions exceed these is rejected before its
/// pixel buffer is allocated.
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_width: u32,
    pub max_height: u32,
}

impl Default for Limits {
    fn default() -> Self {
        // 8K square. Comfortably covers any sane inline image; anything larger is
        // far more likely a decompression bomb or a mistake than a real picture.
        Self {
            max_width: 8192,
            max_height: 8192,
        }
    }
}

impl Image {
    /// Decode `bytes`, sniffing the format from its leading magic number (the
    /// file extension is not trusted). PNG and JPEG; any other signature is
    /// rejected. `limits` bounds the dimensions that are accepted.
    pub fn decode(bytes: &[u8], limits: Limits) -> Result<Image> {
        match Format::sniff(bytes) {
            Some(Format::Png) => decode_png(bytes, limits),
            Some(Format::Jpeg) => decode_jpeg(bytes, limits),
            None => Err(Error::msg("unsupported or unrecognized image format")),
        }
    }
}

impl Image {
    /// The square region `(x, y, side)` of this image, redrawn at `size` square: the
    /// crop and the resample in one pass, since doing them apart would build a
    /// full-size copy only to throw almost all of it away.
    ///
    /// Every source pixel a destination pixel covers is averaged into it (a box
    /// filter), which is what keeps a photo shrunk to a chip from breaking into the
    /// aliased speckle that picking one pixel per cell gives. The crop is clamped
    /// into the image, so a stored crop still works against a file that has since
    /// been edited to a different size.
    pub fn crop_scaled(&self, x: u32, y: u32, side: u32, size: u32) -> Option<Image> {
        if size == 0 || side == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let side = side.min(self.width).min(self.height);
        let x = x.min(self.width - side);
        let y = y.min(self.height - side);
        let mut pixels = Vec::with_capacity((size * size) as usize);
        for row in 0..size {
            // The source band this destination row covers, at least one pixel tall.
            let y0 = y + row * side / size;
            let y1 = (y + (row + 1) * side / size).max(y0 + 1).min(y + side);
            for col in 0..size {
                let x0 = x + col * side / size;
                let x1 = (x + (col + 1) * side / size).max(x0 + 1).min(x + side);
                pixels.push(self.average(x0, y0, x1, y1));
            }
        }
        Some(Image {
            pixels,
            width: size,
            height: size,
        })
    }

    /// The mean of the pixels in `[x0, x1) x [y0, y1)`, the box filter's inner loop.
    /// Alpha is the plain mean; each color channel is weighted by its pixel's alpha,
    /// so a transparent pixel's color (often black) does not bleed into the edge of
    /// what is drawn beside it. A band is at most 8192 by 8192 (see [`Limits`]), so
    /// the weighted sums need a `u64`.
    fn average(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> u32 {
        let (mut a, mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for yy in y0..y1 {
            let row = (yy * self.width) as usize;
            for xx in x0..x1 {
                let Some(&px) = self.pixels.get(row + xx as usize) else {
                    continue;
                };
                let px = u64::from(px);
                let alpha = (px >> 24) & 0xff;
                a += alpha;
                r += ((px >> 16) & 0xff) * alpha;
                g += ((px >> 8) & 0xff) * alpha;
                b += (px & 0xff) * alpha;
                n += 1;
            }
        }
        if a == 0 {
            return 0;
        }
        let channel = |sum: u64| (sum / a) as u32;
        (((a / n) as u32) << 24) | (channel(r) << 16) | (channel(g) << 8) | channel(b)
    }

    /// Clear the pixels outside a rounded rectangle of `radius` over the whole image,
    /// so a square picture can be drawn as a rounded one without the renderer knowing
    /// anything about it. Coverage is antialiased, which is what keeps the corner from
    /// reading as a staircase beside the crisp corners the GPU draws.
    pub fn round_corners(&mut self, radius: u32) {
        if radius == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let radius = radius.min(self.width / 2).min(self.height / 2) as f32;
        let (w, h) = (self.width as f32, self.height as f32);
        for y in 0..self.height {
            for x in 0..self.width {
                // Distance from the pixel's center to the rounded rectangle's edge,
                // the standard rounded-box signed distance: positive is outside.
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let dx = (radius - px).max(px - (w - radius)).max(0.0);
                let dy = (radius - py).max(py - (h - radius)).max(0.0);
                let d = (dx * dx + dy * dy).sqrt() - radius;
                // One pixel of falloff across the edge, so the corner is smooth
                // rather than stepped.
                let cover = (0.5 - d).clamp(0.0, 1.0);
                if cover < 1.0 {
                    let i = (y * self.width + x) as usize;
                    if let Some(pixel) = self.pixels.get_mut(i) {
                        let a = ((*pixel >> 24) & 0xff) as f32 * cover;
                        *pixel = (*pixel & 0x00ff_ffff) | ((a as u32) << 24);
                    }
                }
            }
        }
    }
}

/// The image formats the editor decodes, identified by their leading bytes.
/// Sniffing the content rather than trusting the path's extension is both more
/// robust (a mislabeled file still decodes) and the safer default.
enum Format {
    Png,
    Jpeg,
}

impl Format {
    const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];

    const ALL: [Format; 2] = [Format::Png, Format::Jpeg];

    fn sniff(bytes: &[u8]) -> Option<Format> {
        if bytes.starts_with(Self::PNG) {
            Some(Format::Png)
        } else if bytes.starts_with(Self::JPEG) {
            Some(Format::Jpeg)
        } else {
            None
        }
    }

    /// The file extension a file of this format is named with.
    fn extension(&self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpg",
        }
    }
}

/// Every extension [`extension`] can answer, for finding a file kept under any of
/// them.
pub fn extensions() -> impl Iterator<Item = &'static str> {
    Format::ALL.iter().map(Format::extension)
}

/// The extension to file `bytes` under, from what the bytes are rather than what
/// their source called them. `None` for anything this does not decode, which is how
/// a caller writing an image into the vault refuses one it could never draw back.
pub fn extension(bytes: &[u8]) -> Option<&'static str> {
    Format::sniff(bytes).map(|f| f.extension())
}

/// Reject a zero or over-limit image up front, so [`pack`] and the decoders only
/// ever see dimensions we are willing to allocate a buffer for.
fn check_dimensions(w: usize, h: usize, limits: Limits) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(Error::msg("image has a zero dimension"));
    }
    if w > limits.max_width as usize || h > limits.max_height as usize {
        return Err(Error::msg(format!(
            "image {w}x{h} exceeds the {}x{} limit",
            limits.max_width, limits.max_height
        )));
    }
    Ok(())
}

fn decode_png(bytes: &[u8], limits: Limits) -> Result<Image> {
    use zune_core::result::DecodingResult;
    use zune_png::PngDecoder;

    // `add_alpha` keeps palette/RGB transparency (tRNS) by emitting an alpha
    // channel rather than dropping it; `pack` then handles whatever channel
    // count comes out.
    let opts = DecoderOptions::default().png_set_add_alpha_channel(true);
    let mut decoder = PngDecoder::new_with_options(Cursor::new(bytes), opts);
    decoder
        .decode_headers()
        .map_err(|_| Error::msg("invalid png"))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| Error::msg("png has no dimensions"))?;
    check_dimensions(w, h, limits)?;
    let pixels = match decoder
        .decode()
        .map_err(|_| Error::msg("png decode failed"))?
    {
        DecodingResult::U8(px) => px,
        // Down-convert 16-bit channels to 8-bit; the editor renders at 8 bits.
        DecodingResult::U16(px) => px.iter().map(|&v| (v >> 8) as u8).collect(),
        _ => return Err(Error::msg("unsupported png sample type")),
    };
    pack(pixels, w as u32, h as u32)
}

fn decode_jpeg(bytes: &[u8], limits: Limits) -> Result<Image> {
    use zune_core::colorspace::ColorSpace;
    use zune_jpeg::JpegDecoder;

    // Ask zune for RGBA so it does the YCbCr/CMYK -> RGB conversion (the gnarly,
    // security-sensitive part) internally and we always pack a 4-channel buffer.
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(bytes), opts);
    decoder
        .decode_headers()
        .map_err(|_| Error::msg("invalid jpeg"))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| Error::msg("jpeg has no dimensions"))?;
    check_dimensions(w, h, limits)?;
    let pixels = decoder
        .decode()
        .map_err(|_| Error::msg("jpeg decode failed"))?;
    pack(pixels, w as u32, h as u32)
}

/// Fold decoded bytes into ARGB8888 `u32`s, inferring the channel count from the
/// buffer length so grayscale (1), grayscale+alpha (2), RGB (3), and RGBA (4) all
/// convert correctly. The single normalization point: every decoder funnels here,
/// so the rest of the editor only ever meets straight-alpha ARGB.
fn pack(bytes: Vec<u8>, w: u32, h: u32) -> Result<Image> {
    let count = (w as usize) * (h as usize);
    if count == 0 {
        return Err(Error::msg("image has a zero dimension"));
    }
    if bytes.is_empty() || !bytes.len().is_multiple_of(count) {
        return Err(Error::msg("decoded image size does not match dimensions"));
    }
    let channels = bytes.len() / count;
    let mut pixels = Vec::with_capacity(count);
    match channels {
        4 => pixels.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| argb(p[3], p[0], p[1], p[2])),
        ),
        3 => pixels.extend(
            bytes
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| argb(255, p[0], p[1], p[2])),
        ),
        2 => pixels.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| argb(p[1], p[0], p[0], p[0])),
        ),
        1 => pixels.extend(bytes.iter().map(|&g| argb(255, g, g, g))),
        _ => return Err(Error::msg("unexpected channel count")),
    }
    Ok(Image {
        pixels,
        width: w,
        height: h,
    })
}

const fn argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// What the store holds for a picture key, as a layout sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Decoded and in memory: the picture draws.
    Ready,
    /// Wanted or with the image lane, or decoded once and evicted for the budget:
    /// a placeholder holds the picture's place.
    Pending,
    /// No candidate file is a picture the editor can draw, or a name that came in
    /// by an edit is still being looked for: the line stays source text.
    Missing,
}

/// How a picture key lays out while the image lane looks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waiting {
    /// As a placeholder: a picture the note had when it was opened.
    Placeholder,
    /// As source text, the way a missing picture lays out: a name that came in by
    /// an edit, which may be half typed and name no file.
    Source,
}

/// What an answer from the image lane did to the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fulfilled {
    /// Nothing on screen changes: the answer was for an older epoch or for a key
    /// no longer pending, or a name laid out as source text turned out missing.
    Unchanged,
    /// A picture came back at the size it was laid out at: it draws, and the note
    /// keeps its geometry.
    Drawn,
    /// A picture arrived where a placeholder stood, or a key turned out missing:
    /// the note's geometry changed.
    Reshaped,
}

/// A picture key the store wants decoded: the candidate files in the order the
/// key resolves to them, under the store's epoch.
#[derive(Debug, PartialEq, Eq)]
pub struct Want {
    pub key: String,
    pub epoch: u32,
    pub candidates: Vec<PathBuf>,
}

/// One key's entry. source is the file that answered the key, for Copy image and
/// Copy image path; a picture made in memory has none.
enum Slot {
    /// Wanted or with the image lane. A picture decoded before and evicted keeps
    /// its size, so the note keeps its geometry while it is decoded again.
    Pending {
        size: Option<(u32, u32)>,
        source: Option<PathBuf>,
        waiting: Waiting,
    },
    Ready {
        image: Image,
        source: Option<PathBuf>,
    },
    /// Evicted for the budget, and asked for again when the viewport shows it.
    Evicted {
        size: (u32, u32),
        source: Option<PathBuf>,
    },
    Missing,
}

/// The decoded inline pictures of one note, keyed by the destination path as
/// written. The store does no I/O: a key seen for the first time becomes a want for
/// the image lane, whose answer fulfills it with a picture or a negative entry.
pub struct ImageStore {
    /// The document's directory, that relative image paths resolve against.
    /// None for an unsaved buffer, where only absolute paths resolve.
    dir: Option<PathBuf>,
    /// The vault root, the base for attachment lookups. A relative path missing
    /// beside the note is looked for here and under its attachment folders, so a
    /// bare embed name resolves. None disables the vault fallback.
    vault: Option<PathBuf>,
    cache: HashMap<String, Slot>,
    /// The keys of the decoded pictures, oldest first, and the pixels they hold:
    /// the accounting behind trim.
    order: VecDeque<String>,
    pixels: usize,
    /// Decoded pixels this store keeps before it evicts, PIXEL_BUDGET outside
    /// tests.
    budget: usize,
    /// Pending keys not yet handed to the lane, in the order they were asked for.
    wants: VecDeque<String>,
    /// How many keys are pending, at most MAX_PENDING.
    pending: usize,
    /// Moves on whenever the paths keys resolve to may have changed; an answer to
    /// a want of an older epoch is dropped.
    epoch: u32,
    limits: Limits,
}

/// Total decoded pixels the store holds before it starts evicting: 512 MiB of
/// ARGB8888. The pictures the viewport showed longest ago go first. An evicted
/// picture keeps its size and is decoded again when the viewport shows it.
const PIXEL_BUDGET: usize = 512 * 1024 * 1024 / 4;

/// The keys one store may have pending at once, which bounds what a note's text
/// can ask of the image lane. A key past it reads as missing, and is looked up
/// again at the next scan of the note.
const MAX_PENDING: usize = 4096;

/// Attachment subfolders tried under the vault root when a relative embed name is
/// not beside the note: the folder names notes apps commonly default to. The vault
/// root itself is tried before these.
pub(crate) const ATTACHMENT_DIRS: [&str; 3] = ["attachments", "assets", "@attachment"];

impl ImageStore {
    /// An empty store resolving relative paths against dir (or only absolute paths
    /// when dir is None). The cache allocates nothing until used.
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            vault: None,
            cache: HashMap::new(),
            order: VecDeque::new(),
            pixels: 0,
            budget: PIXEL_BUDGET,
            wants: VecDeque::new(),
            pending: 0,
            epoch: 0,
            limits: Limits::default(),
        }
    }

    /// Hold image under key for the renderer to find, for a picture that is made
    /// and not read, such as a vault chip's baked icon. key is the caller's to keep
    /// unique and to remove.
    pub fn insert(&mut self, key: String, image: Image) {
        self.store(key, Some((image, None)));
    }

    /// Hold image, already decoded from the file at source, under key: a pasted
    /// picture, drawn at once without a read.
    pub fn insert_file(&mut self, key: String, image: Image, source: PathBuf) {
        self.store(key, Some((image, Some(source))));
    }

    /// Drop what insert put under key, once nothing draws it.
    pub fn remove(&mut self, key: &str) {
        self.forget(key);
    }

    /// Put a decoded picture or a negative entry under key, replacing whatever was
    /// there, and evict down to the budget. The one way a picture enters the cache,
    /// so the pixel accounting cannot be bypassed.
    fn store(&mut self, key: String, decoded: Option<(Image, Option<PathBuf>)>) {
        self.forget(&key);
        let slot = match decoded {
            Some((image, source)) => {
                self.pixels += image.pixels.len();
                self.order.push_back(key.clone());
                Slot::Ready { image, source }
            }
            None => Slot::Missing,
        };
        self.cache.insert(key, slot);
        self.trim();
    }

    /// Drop key's entry and everything it accounted for.
    fn forget(&mut self, key: &str) {
        match self.cache.remove(key) {
            Some(Slot::Ready { image, .. }) => {
                self.pixels -= image.pixels.len();
                if let Some(i) = self.order.iter().position(|k| k == key) {
                    self.order.remove(i);
                }
            }
            Some(Slot::Pending { .. }) => self.pending -= 1,
            _ => {}
        }
    }

    /// Evict decoded pictures, oldest first, until the store is back inside its
    /// budget. The most recent picture is never evicted, so a single picture
    /// larger than the whole budget still draws.
    fn trim(&mut self) {
        while self.pixels > self.budget && self.order.len() > 1 {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(slot) = self.cache.get_mut(&oldest)
                && let Slot::Ready { image, source } = slot
            {
                self.pixels -= image.pixels.len();
                let size = (image.width, image.height);
                let source = source.take();
                *slot = Slot::Evicted { size, source };
            }
        }
    }

    /// Point the store at the vault root, the base for attachment lookups. A new
    /// root clears the cache, since a name may resolve differently under it.
    /// Returns whether the root is a new one.
    pub fn set_vault(&mut self, vault: Option<PathBuf>) -> bool {
        let changed = self.vault != vault;
        if changed {
            self.vault = vault;
            self.forget_all();
        }
        changed
    }

    /// The note, or a folder above it, was renamed from from to to: resolve paths
    /// against dir from now on. What is decoded stays, the files that answered are
    /// named by their new paths, and a key still pending is asked for again.
    pub fn follow_rename(&mut self, dir: Option<PathBuf>, from: &Path, to: &Path) {
        self.dir = dir;
        for slot in self.cache.values_mut() {
            let (Slot::Pending { source, .. }
            | Slot::Ready { source, .. }
            | Slot::Evicted { source, .. }) = slot
            else {
                continue;
            };
            if let Some(path) = source
                && let Ok(rest) = path.strip_prefix(from)
            {
                *path = to.join(rest);
            }
        }
        self.next_epoch();
    }

    /// The note, or a folder above it, moved to another folder: resolve paths
    /// against dir from now on, and look each one up again, since a relative path
    /// that reaches outside what moved may name another file there, or none.
    pub fn follow_move(&mut self, dir: Option<PathBuf>) {
        self.dir = dir;
        self.forget_all();
    }

    fn forget_all(&mut self) {
        self.cache.clear();
        self.order.clear();
        self.pixels = 0;
        self.wants.clear();
        self.pending = 0;
        self.next_epoch();
    }

    /// Move to a new epoch, so answers to the wants already handed out are
    /// dropped, and want every key still pending again.
    fn next_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.wants.clear();
        let pending = self
            .cache
            .iter()
            .filter(|(_, slot)| matches!(slot, Slot::Pending { .. }))
            .map(|(key, _)| key.clone());
        self.wants.extend(pending);
    }

    /// What the store holds for key, recording a want the first time it is asked,
    /// to lay out as waiting says until it is answered. Past MAX_PENDING a new key
    /// reads as missing and records nothing.
    pub fn ensure(&mut self, key: &str, waiting: Waiting) -> Lookup {
        if !self.cache.contains_key(key) && self.pending < MAX_PENDING {
            self.cache.insert(
                key.to_string(),
                Slot::Pending {
                    size: None,
                    source: None,
                    waiting,
                },
            );
            self.pending += 1;
            self.wants.push_back(key.to_string());
        }
        self.lookup(key)
    }

    /// The viewport shows key's picture. Decoded, it becomes the last in line to
    /// be evicted. Evicted, it is asked for again, within MAX_PENDING, and holds
    /// its place at its old size until it is back.
    pub fn shown(&mut self, key: &str) {
        match self.cache.get_mut(key) {
            Some(Slot::Ready { .. }) => {
                let last = self.order.len().saturating_sub(1);
                if let Some(k) = self.order.iter().position(|o| o == key)
                    && k != last
                    && let Some(name) = self.order.remove(k)
                {
                    self.order.push_back(name);
                }
            }
            Some(slot @ Slot::Evicted { .. }) if self.pending < MAX_PENDING => {
                if let Slot::Evicted { size, source } = slot {
                    let (size, source) = (*size, source.take());
                    *slot = Slot::Pending {
                        size: Some(size),
                        source,
                        waiting: Waiting::Placeholder,
                    };
                }
                self.pending += 1;
                self.wants.push_back(key.to_string());
            }
            _ => {}
        }
    }

    /// What the store holds for key, without recording anything. A key never
    /// asked for reads as missing.
    pub fn lookup(&self, key: &str) -> Lookup {
        match self.cache.get(key) {
            Some(Slot::Ready { .. }) => Lookup::Ready,
            Some(Slot::Pending {
                size: None,
                waiting: Waiting::Source,
                ..
            })
            | Some(Slot::Missing)
            | None => Lookup::Missing,
            Some(Slot::Pending { .. } | Slot::Evicted { .. }) => Lookup::Pending,
        }
    }

    /// Ask again for every key still pending, under a new epoch, for a note whose
    /// answers were dropped while it was not open in a pane.
    pub fn ask_again(&mut self) {
        self.next_epoch();
    }

    /// Whether any want waits to go to the image lane.
    pub fn has_wants(&self) -> bool {
        !self.wants.is_empty()
    }

    /// Hand at most room wants to out, oldest first, with their candidate files.
    pub fn take_wants(&mut self, out: &mut Vec<Want>, room: usize) {
        for _ in 0..room {
            let Some(key) = self.wants.pop_front() else {
                return;
            };
            if matches!(self.cache.get(&key), Some(Slot::Pending { .. })) {
                let candidates = self.candidates(&key);
                out.push(Want {
                    key,
                    epoch: self.epoch,
                    candidates,
                });
            }
        }
    }

    /// Want key again, still pending, when its request was lost with a lane
    /// thread that was replaced. A late answer from that thread is taken if it
    /// comes first; the second finds the key decoded and is dropped.
    pub fn want_again(&mut self, key: &str) {
        if matches!(self.cache.get(key), Some(Slot::Pending { .. }))
            && !self.wants.iter().any(|k| k == key)
        {
            self.wants.push_back(key.to_string());
        }
    }

    /// The image lane's answer to a want of epoch: the picture and the file it was
    /// read from, or None when no candidate was one.
    pub fn fulfill(&mut self, key: &str, epoch: u32, found: Option<(Image, PathBuf)>) -> Fulfilled {
        if epoch != self.epoch {
            return Fulfilled::Unchanged;
        }
        let Some(Slot::Pending { size, waiting, .. }) = self.cache.get(key) else {
            return Fulfilled::Unchanged;
        };
        let outcome = match (size, &found) {
            (None, None) if *waiting == Waiting::Source => Fulfilled::Unchanged,
            (Some(size), Some((image, _))) if *size == (image.width, image.height) => {
                Fulfilled::Drawn
            }
            _ => Fulfilled::Reshaped,
        };
        self.store(
            key.to_string(),
            found.map(|(image, source)| (image, Some(source))),
        );
        outcome
    }

    /// The limits a picture of this store is decoded under.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// The filesystem paths to try for raw_path, in order. A relative path resolves
    /// against the note's own folder, then the vault root and its attachment
    /// subfolders. Duplicate bases collapse to one try.
    fn candidates(&self, raw_path: &str) -> Vec<PathBuf> {
        let path = Path::new(raw_path);
        if path.is_absolute() {
            return vec![path.to_path_buf()];
        }
        let mut bases: Vec<PathBuf> = Vec::new();
        if let Some(dir) = &self.dir {
            bases.push(dir.clone());
        }
        if let Some(vault) = &self.vault {
            bases.push(vault.clone());
            bases.extend(ATTACHMENT_DIRS.iter().map(|sub| vault.join(sub)));
        }
        if bases.is_empty() {
            // Unsaved buffer with no vault: use the path as given.
            return vec![path.to_path_buf()];
        }
        let mut out: Vec<PathBuf> = Vec::with_capacity(bases.len());
        for base in bases {
            let candidate = base.join(path);
            if !out.contains(&candidate) {
                out.push(candidate);
            }
        }
        out
    }

    /// The decoded image for key, if it is in memory.
    pub fn get(&self, key: &str) -> Option<&Image> {
        match self.cache.get(key) {
            Some(Slot::Ready { image, .. }) => Some(image),
            _ => None,
        }
    }

    /// The pixel size key's picture is laid out at: decoded, or decoded once and
    /// evicted since. None for a picture not decoded yet or missing.
    pub fn dimensions(&self, key: &str) -> Option<(u32, u32)> {
        match self.cache.get(key)? {
            Slot::Ready { image, .. } => Some((image.width, image.height)),
            Slot::Pending { size, .. } => *size,
            Slot::Evicted { size, .. } => Some(*size),
            Slot::Missing => None,
        }
    }

    /// The file that answered key, for Copy image and Copy image path.
    pub fn source(&self, key: &str) -> Option<&Path> {
        match self.cache.get(key)? {
            Slot::Ready { source, .. }
            | Slot::Pending { source, .. }
            | Slot::Evicted { source, .. } => source.as_deref(),
            Slot::Missing => None,
        }
    }

    /// A store pre-populated with already-decoded images, bypassing the image
    /// lane: used by tests and the performance harness.
    #[cfg(any(test, feature = "dev"))]
    pub(crate) fn from_decoded(items: Vec<(String, Image)>) -> Self {
        let mut store = Self::new(None);
        for (key, image) in items {
            store.insert(key, image);
        }
        store
    }

    /// Test-only: a store whose budget is small enough to reach eviction without
    /// decoding half a gigabyte of pixels.
    #[cfg(test)]
    fn with_budget(budget: usize) -> Self {
        Self {
            budget,
            ..Self::new(None)
        }
    }

    /// Test-only: shrink the budget, for the same reason.
    #[cfg(test)]
    pub(crate) fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
    }
}

/// The MIME type of image bytes' own format, for the clipboard.
pub fn mime(bytes: &[u8]) -> Option<&'static str> {
    Some(match Format::sniff(bytes)? {
        Format::Png => "image/png",
        Format::Jpeg => "image/jpeg",
    })
}

#[cfg(test)]
mod tests {
    use crate::render::image::*;

    // Real, tiny fixtures generated offline (no external sources): a 2x2 RGBA PNG
    // and a 16x16 solid-red JPEG.
    const TINY_PNG: &[u8] = include_bytes!("../../testdata/images/tiny.png");
    const TINY_JPEG: &[u8] = include_bytes!("../../testdata/images/tiny.jpg");

    /// A `w` by `h` image whose pixels are `f(x, y)`, opaque unless `f` says
    /// otherwise.
    fn built(w: u32, h: u32, f: impl Fn(u32, u32) -> u32) -> Image {
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image {
            pixels,
            width: w,
            height: h,
        }
    }

    /// A solid image of one color.
    fn solid(w: u32, h: u32, color: u32) -> Image {
        built(w, h, |_, _| color)
    }

    #[test]
    fn the_store_evicts_the_oldest_images_past_its_budget() {
        // Room for two 4x4 images, so the third pushes the first out.
        let mut store = ImageStore::with_budget(2 * 16);
        for name in ["a", "b"] {
            store.insert(name.to_string(), solid(4, 4, 0xffff_ffff));
        }
        assert!(store.get("a").is_some() && store.get("b").is_some());
        store.insert("c".to_string(), solid(4, 4, 0xffff_ffff));
        assert!(store.get("a").is_none(), "the oldest went first");
        assert!(store.get("b").is_some() && store.get("c").is_some());
        assert_eq!(store.pixels, 2 * 16, "the accounting follows the eviction");
        // Re-inserting a held path replaces it rather than double-counting, and
        // takes its place at the back of the queue.
        store.insert("b".to_string(), solid(4, 4, 0));
        assert_eq!(store.pixels, 2 * 16);
        store.insert("d".to_string(), solid(4, 4, 0));
        assert!(store.get("c").is_none(), "c is now the oldest");
        assert!(store.get("b").is_some() && store.get("d").is_some());
        // Removing gives the space back.
        store.remove("b");
        assert_eq!(store.pixels, 16);
    }

    #[test]
    fn a_single_image_larger_than_the_budget_still_draws() {
        // The budget bounds a document that embeds many pictures; it must never
        // leave the one picture on screen undrawable.
        let mut store = ImageStore::with_budget(4);
        store.insert("big".to_string(), solid(8, 8, 0xffff_ffff));
        assert!(store.get("big").is_some());
        assert_eq!(store.pixels, 64);
    }

    #[test]
    fn a_crop_takes_the_square_it_was_asked_for() {
        // Four quadrants: the crop must bring back the one it names, not a corner of
        // another. Scaled 1:1, so the pixels are the source's own.
        let quad = built(4, 4, |x, y| match (x < 2, y < 2) {
            (true, true) => 0xff11_1111,
            (false, true) => 0xff22_2222,
            (true, false) => 0xff33_3333,
            (false, false) => 0xff44_4444,
        });
        let out = quad.crop_scaled(2, 0, 2, 2).expect("a crop");
        assert_eq!(out.width, 2);
        assert_eq!(out.height, 2);
        assert!(
            out.pixels.iter().all(|p| *p == 0xff22_2222),
            "the top-right quadrant, whole: {:x?}",
            out.pixels
        );
    }

    #[test]
    fn a_crop_averages_what_it_shrinks() {
        // Two halves, black and white, shrunk to one pixel: the pixel is the mean of
        // both, not whichever one a nearest-neighbor pick happened to land on. This
        // is what keeps a photo on a 34px chip from turning to speckle.
        let split = built(4, 4, |x, _| if x < 2 { 0xff00_0000 } else { 0xffff_ffff });
        let out = split.crop_scaled(0, 0, 4, 1).expect("a crop");
        assert_eq!(out.pixels.len(), 1);
        let px = out.pixels[0];
        for shift in [0, 8, 16] {
            let channel = (px >> shift) & 0xff;
            assert!(
                (0x7e..=0x80).contains(&channel),
                "channel {shift} averaged to {channel:x}, not the midpoint"
            );
        }
    }

    #[test]
    fn a_crop_keeps_transparent_pixels_out_of_the_color() {
        // White beside transparent black, shrunk to one pixel: half covered, and still
        // white. A plain per-channel mean gives a half-covered gray, a dark rim around
        // a light picture with transparent surroundings.
        let split = built(4, 4, |x, _| if x < 2 { 0x0000_0000 } else { 0xffff_ffff });
        let out = split.crop_scaled(0, 0, 4, 1).expect("a crop");
        let px = out.pixels[0];
        assert_eq!(
            px & 0x00ff_ffff,
            0x00ff_ffff,
            "the color is the opaque half's"
        );
        let alpha = px >> 24;
        assert!(
            (0x7e..=0x80).contains(&alpha),
            "half covered, not {alpha:x}"
        );
    }

    #[test]
    fn a_crop_is_clamped_into_the_picture() {
        // The crop is stored, the file is not: a picture edited to a smaller size
        // since the roll must still give a chip rather than an error or a panic.
        let img = solid(4, 4, 0xff30_60c0);
        let out = img.crop_scaled(3, 3, 999, 2).expect("a clamped crop");
        assert_eq!((out.width, out.height), (2, 2));
        assert!(out.pixels.iter().all(|p| *p == 0xff30_60c0));
    }

    #[test]
    fn a_crop_of_nothing_is_nothing() {
        let img = solid(4, 4, 0xffff_ffff);
        assert!(img.crop_scaled(0, 0, 4, 0).is_none(), "no size");
        assert!(img.crop_scaled(0, 0, 0, 4).is_none(), "no crop");
    }

    #[test]
    fn a_crop_scales_up_as_well_as_down() {
        // A tight crop of a small picture is the case that stretches: every
        // destination pixel must still come from inside the crop.
        let img = built(4, 4, |x, y| if x == 0 && y == 0 { 0xffaa_bbcc } else { 0 });
        let out = img.crop_scaled(0, 0, 1, 4).expect("a crop");
        assert_eq!(out.pixels.len(), 16);
        assert!(
            out.pixels.iter().all(|p| *p == 0xffaa_bbcc),
            "one pixel blown up is that pixel"
        );
    }

    #[test]
    fn rounding_clears_the_corners_and_keeps_the_middle() {
        let mut img = solid(16, 16, 0xffff_ffff);
        img.round_corners(6);
        let at = |x: u32, y: u32| img.pixels[(y * 16 + x) as usize] >> 24;
        assert_eq!(at(0, 0), 0, "the very corner is gone");
        assert_eq!(at(15, 0), 0);
        assert_eq!(at(0, 15), 0);
        assert_eq!(at(15, 15), 0);
        assert_eq!(at(8, 8), 0xff, "the middle is untouched");
        assert_eq!(at(8, 0), 0xff, "and so is the middle of an edge");
        // The color under a cleared corner is left alone; only its alpha goes, so a
        // blend never pulls a stray color in.
        assert_eq!(img.pixels[0] & 0x00ff_ffff, 0x00ff_ffff);
    }

    #[test]
    fn rounding_is_antialiased() {
        // A corner that steps rather than fades is the tell that a chip's picture was
        // masked by hand; somewhere along it there must be a partly-covered pixel.
        let mut img = solid(32, 32, 0xffff_ffff);
        img.round_corners(10);
        let partial = img
            .pixels
            .iter()
            .filter(|p| {
                let a = *p >> 24;
                a > 0 && a < 0xff
            })
            .count();
        assert!(partial > 8, "only {partial} pixels along the falloff");
    }

    #[test]
    fn rounding_by_nothing_changes_nothing() {
        let mut img = solid(8, 8, 0xff123456);
        let before = img.pixels.clone();
        img.round_corners(0);
        assert_eq!(img.pixels, before);
    }

    #[test]
    fn a_radius_past_the_middle_is_pulled_back_to_a_circle() {
        // An absurd radius must not wrap round and clear the middle too.
        let mut img = solid(16, 16, 0xffff_ffff);
        img.round_corners(999);
        assert_eq!(img.pixels[(8 * 16 + 8) as usize] >> 24, 0xff);
        assert_eq!(img.pixels[0] >> 24, 0, "still a corner");
    }

    #[test]
    fn an_extension_comes_from_the_bytes_not_their_source() {
        // What a pasted image is filed as: the clipboard's MIME is a claim, the magic
        // bytes are the fact, and the vault gets a name that matches the file.
        assert_eq!(extension(TINY_PNG), Some("png"));
        assert_eq!(extension(TINY_JPEG), Some("jpg"));
        // Nothing this cannot draw gets a name at all, so a paste refuses it.
        assert_eq!(extension(b"GIF89a...."), None);
        assert_eq!(extension(b""), None);
    }

    #[test]
    fn sniffs_png_and_jpeg_and_rejects_others() {
        assert!(matches!(Format::sniff(TINY_PNG), Some(Format::Png)));
        assert!(matches!(Format::sniff(TINY_JPEG), Some(Format::Jpeg)));
        assert!(Format::sniff(b"GIF89a....").is_none());
        // A WebP (a RIFF container) is not decoded, so it sniffs as nothing rather
        // than reaching a decoder.
        assert!(Format::sniff(b"RIFF\0\0\0\0WEBPVP8L").is_none());
        assert!(Format::sniff(b"").is_none());
        assert!(
            Format::sniff(&[0x89]).is_none(),
            "a truncated magic is not png"
        );
    }

    #[test]
    fn decodes_png_to_argb_preserving_alpha() {
        let img = Image::decode(TINY_PNG, Limits::default()).expect("decode png");
        assert_eq!((img.width, img.height), (2, 2));
        // The exact pixels the fixture was built from: red(opaque), green(half),
        // blue(opaque), transparent. Alpha survives the round trip.
        assert_eq!(img.pixels[0], argb(255, 255, 0, 0));
        assert_eq!(img.pixels[1], argb(128, 0, 255, 0));
        assert_eq!(img.pixels[2], argb(255, 0, 0, 255));
        assert_eq!(img.pixels[3], argb(0, 0, 0, 0));
    }

    #[test]
    fn decodes_jpeg_to_opaque_argb() {
        let img = Image::decode(TINY_JPEG, Limits::default()).expect("decode jpeg");
        assert_eq!((img.width, img.height), (16, 16));
        // JPEG is lossy, so assert the solid red reads back reddish and opaque
        // rather than an exact value.
        let px = img.pixels[0];
        let (a, r, g, b) = (px >> 24, (px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff);
        assert_eq!(a, 255, "jpeg has no alpha, so it packs opaque");
        assert!(r > 200, "red channel high, got {r}");
        assert!(g < 60 && b < 60, "green/blue low, got {g}/{b}");
    }

    #[test]
    fn rejects_image_over_the_limit() {
        // The 2x2 fixture exceeds a 1x1 cap, and is refused before allocation.
        let limits = Limits {
            max_width: 1,
            max_height: 1,
        };
        match Image::decode(TINY_PNG, limits) {
            Ok(_) => panic!("over-limit png should be rejected"),
            Err(e) => assert!(e.to_string().contains("exceeds"), "got: {e}"),
        }
    }

    #[test]
    fn rejects_unrecognized_bytes() {
        assert!(Image::decode(b"not an image at all", Limits::default()).is_err());
    }

    #[test]
    fn pack_infers_channels_from_length() {
        // RGB -> opaque ARGB.
        assert_eq!(
            pack(vec![255, 0, 0], 1, 1).unwrap().pixels,
            vec![argb(255, 255, 0, 0)]
        );
        // Grayscale -> opaque gray, replicated across channels.
        assert_eq!(
            pack(vec![128, 64], 2, 1).unwrap().pixels,
            vec![argb(255, 128, 128, 128), argb(255, 64, 64, 64)]
        );
        // Grayscale+alpha -> gray with its alpha.
        assert_eq!(
            pack(vec![200, 100], 1, 1).unwrap().pixels,
            vec![argb(100, 200, 200, 200)]
        );
        // RGBA -> ARGB, alpha preserved.
        assert_eq!(
            pack(vec![10, 20, 30, 40], 1, 1).unwrap().pixels,
            vec![argb(40, 10, 20, 30)]
        );
    }

    #[test]
    fn pack_rejects_size_mismatch_and_zero_dims() {
        assert!(
            pack(vec![1, 2, 3, 4, 5], 2, 1).is_err(),
            "5 bytes is not a whole channel count over 2 px"
        );
        assert!(pack(vec![], 1, 1).is_err(), "no bytes");
        assert!(pack(vec![1, 2, 3], 0, 1).is_err(), "zero width");
    }

    /// The candidates a store hands over for key, taking its want.
    fn wanted(store: &mut ImageStore) -> Vec<Want> {
        let mut out = Vec::new();
        store.take_wants(&mut out, usize::MAX);
        out
    }

    fn found(w: u32, h: u32, file: &str) -> Option<(Image, PathBuf)> {
        Some((solid(w, h, 0xffff_ffff), PathBuf::from(file)))
    }

    #[test]
    fn a_key_is_wanted_once_with_its_files_in_search_order() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user/vault/notes")));
        store.set_vault(Some(PathBuf::from("/home/user/vault")));
        assert_eq!(
            store.ensure("cat.png", Waiting::Placeholder),
            Lookup::Pending
        );
        assert_eq!(
            store.ensure("cat.png", Waiting::Placeholder),
            Lookup::Pending
        );
        let wants = wanted(&mut store);
        let files: Vec<&str> = wants[0]
            .candidates
            .iter()
            .filter_map(|p| p.to_str())
            .collect();
        assert_eq!(
            files,
            [
                "/home/user/vault/notes/cat.png",
                "/home/user/vault/cat.png",
                "/home/user/vault/attachments/cat.png",
                "/home/user/vault/assets/cat.png",
                "/home/user/vault/@attachment/cat.png",
            ]
        );
        assert_eq!(wants.len(), 1, "asked twice, wanted once");
        assert!(wanted(&mut store).is_empty());
        assert_eq!(
            store.ensure("cat.png", Waiting::Placeholder),
            Lookup::Pending
        );
        assert!(!store.has_wants(), "a pending key is not wanted again");
        // An absolute path is its own only candidate.
        store.ensure("/home/user/pic.png", Waiting::Placeholder);
        assert_eq!(
            wanted(&mut store)[0].candidates,
            [PathBuf::from("/home/user/pic.png")]
        );
    }

    #[test]
    fn an_answer_fills_its_key_and_a_missing_one_is_not_asked_again() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user")));
        store.ensure("cat.png", Waiting::Placeholder);
        store.ensure("nope.png", Waiting::Placeholder);
        let wants = wanted(&mut store);
        let epoch = wants[0].epoch;
        assert_eq!(
            store.fulfill("cat.png", epoch, found(2, 3, "/home/user/cat.png")),
            Fulfilled::Reshaped
        );
        assert_eq!(store.lookup("cat.png"), Lookup::Ready);
        assert_eq!(store.dimensions("cat.png"), Some((2, 3)));
        assert_eq!(
            store.source("cat.png"),
            Some(Path::new("/home/user/cat.png"))
        );
        assert_eq!(store.fulfill("nope.png", epoch, None), Fulfilled::Reshaped);
        assert_eq!(
            store.ensure("nope.png", Waiting::Placeholder),
            Lookup::Missing
        );
        assert!(!store.has_wants(), "the negative entry holds");
        // A second answer for a key no longer pending changes nothing.
        assert_eq!(
            store.fulfill("cat.png", epoch, found(9, 9, "/home/user/other.png")),
            Fulfilled::Unchanged
        );
        assert_eq!(store.dimensions("cat.png"), Some((2, 3)));
    }

    #[test]
    fn an_answer_from_an_older_epoch_is_dropped_and_the_key_wanted_again() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user/notes")));
        store.ensure("pic.png", Waiting::Placeholder);
        let old = wanted(&mut store).remove(0);
        store.follow_move(Some(PathBuf::from("/home/user/journal")));
        assert_eq!(
            store.fulfill(
                "pic.png",
                old.epoch,
                found(2, 2, "/home/user/notes/pic.png")
            ),
            Fulfilled::Unchanged
        );
        assert_eq!(
            store.ensure("pic.png", Waiting::Placeholder),
            Lookup::Pending
        );
        let new = wanted(&mut store).remove(0);
        assert_ne!(new.epoch, old.epoch);
        assert_eq!(
            new.candidates,
            [PathBuf::from("/home/user/journal/pic.png")]
        );
    }

    #[test]
    fn a_rename_keeps_the_pictures_and_their_files_follow_it() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user/notes")));
        store.ensure("pic.png", Waiting::Placeholder);
        store.ensure("later.png", Waiting::Placeholder);
        let wants = wanted(&mut store);
        store.fulfill(
            "pic.png",
            wants[0].epoch,
            found(2, 2, "/home/user/notes/pic.png"),
        );
        let (from, to) = (
            Path::new("/home/user/notes"),
            Path::new("/home/user/journal"),
        );
        store.follow_rename(Some(to.to_path_buf()), from, to);
        assert_eq!(store.lookup("pic.png"), Lookup::Ready);
        assert_eq!(
            store.source("pic.png"),
            Some(Path::new("/home/user/journal/pic.png"))
        );
        // The key still pending is asked for again under the new folder, and the
        // answer to the old ask is dropped.
        assert_eq!(
            store.fulfill(
                "later.png",
                wants[1].epoch,
                found(2, 2, "/home/user/notes/later.png")
            ),
            Fulfilled::Unchanged
        );
        let again = wanted(&mut store);
        assert_eq!(again.len(), 1);
        assert_eq!(
            again[0].candidates,
            [PathBuf::from("/home/user/journal/later.png")]
        );
    }

    #[test]
    fn setting_the_vault_asks_again_for_a_name_missing_before() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user/vault/notes")));
        store.ensure("cat.png", Waiting::Placeholder);
        let want = wanted(&mut store).remove(0);
        store.fulfill("cat.png", want.epoch, None);
        assert_eq!(
            store.ensure("cat.png", Waiting::Placeholder),
            Lookup::Missing
        );
        store.set_vault(Some(PathBuf::from("/home/user/vault")));
        assert_eq!(
            store.ensure("cat.png", Waiting::Placeholder),
            Lookup::Pending
        );
        assert!(
            wanted(&mut store)[0]
                .candidates
                .contains(&PathBuf::from("/home/user/vault/attachments/cat.png"))
        );
    }

    #[test]
    fn a_picture_the_viewport_shows_is_the_last_to_be_evicted() {
        let mut store = ImageStore::with_budget(32);
        store.dir = Some(PathBuf::from("/home/user"));
        for key in ["a.png", "b.png", "c.png"] {
            store.ensure(key, Waiting::Placeholder);
        }
        let wants = wanted(&mut store);
        store.fulfill("a.png", wants[0].epoch, found(4, 4, "/home/user/a.png"));
        store.fulfill("b.png", wants[1].epoch, found(4, 4, "/home/user/b.png"));
        // a is on screen when c arrives with room for two: b goes, the older a
        // stays.
        store.shown("a.png");
        store.fulfill("c.png", wants[2].epoch, found(4, 4, "/home/user/c.png"));
        assert!(store.get("a.png").is_some());
        assert!(store.get("b.png").is_none());
        assert!(store.get("c.png").is_some());
        assert!(!store.has_wants());
    }

    #[test]
    fn an_evicted_picture_keeps_its_size_and_is_wanted_once_when_shown() {
        let mut store = ImageStore::with_budget(16);
        store.dir = Some(PathBuf::from("/home/user"));
        store.ensure("a.png", Waiting::Placeholder);
        store.ensure("b.png", Waiting::Placeholder);
        let wants = wanted(&mut store);
        store.fulfill("a.png", wants[0].epoch, found(4, 4, "/home/user/a.png"));
        store.fulfill("b.png", wants[1].epoch, found(4, 4, "/home/user/b.png"));
        // b pushed a out: its pixels are gone, its size and file are not.
        assert!(store.get("a.png").is_none());
        assert_eq!(store.lookup("a.png"), Lookup::Pending);
        assert_eq!(store.dimensions("a.png"), Some((4, 4)));
        assert_eq!(store.source("a.png"), Some(Path::new("/home/user/a.png")));
        assert!(!store.has_wants(), "eviction alone asks for nothing");
        assert_eq!(store.ensure("a.png", Waiting::Placeholder), Lookup::Pending);
        assert!(!store.has_wants(), "nor does a scan of the note");
        // The viewport showing it asks for it, once.
        store.shown("a.png");
        store.shown("a.png");
        let again = wanted(&mut store);
        assert_eq!(again.len(), 1);
        // Back at its old size, it draws without moving the note.
        assert_eq!(
            store.fulfill("a.png", again[0].epoch, found(4, 4, "/home/user/a.png")),
            Fulfilled::Drawn
        );
        assert_eq!(store.pixels, 16);
    }

    #[test]
    fn a_name_from_an_edit_lays_out_as_source_until_it_is_found() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user")));
        assert_eq!(store.ensure("ca", Waiting::Source), Lookup::Missing);
        assert_eq!(store.ensure("cat.png", Waiting::Source), Lookup::Missing);
        let wants = wanted(&mut store);
        assert_eq!(wants.len(), 2, "both are looked for");
        assert_eq!(store.ensure("cat.png", Waiting::Source), Lookup::Missing);
        assert!(!store.has_wants(), "and only once");
        // A half-typed name that names no file changes nothing on screen.
        assert_eq!(
            store.fulfill("ca", wants[0].epoch, None),
            Fulfilled::Unchanged
        );
        assert_eq!(store.lookup("ca"), Lookup::Missing);
        assert_eq!(
            store.fulfill("cat.png", wants[1].epoch, found(2, 3, "/home/user/cat.png")),
            Fulfilled::Reshaped
        );
        assert_eq!(store.lookup("cat.png"), Lookup::Ready);
    }

    #[test]
    fn asking_again_wants_every_pending_key_under_a_new_epoch() {
        let mut store = ImageStore::new(Some(PathBuf::from("/home/user")));
        store.ensure("a.png", Waiting::Placeholder);
        store.ensure("b.png", Waiting::Placeholder);
        let first = wanted(&mut store);
        store.fulfill("a.png", first[0].epoch, found(2, 2, "/home/user/a.png"));
        store.ask_again();
        let again = wanted(&mut store);
        let keys: Vec<&str> = again.iter().map(|w| w.key.as_str()).collect();
        assert_eq!(keys, ["b.png"], "only what is still pending");
        assert_eq!(
            store.fulfill("b.png", first[1].epoch, None),
            Fulfilled::Unchanged,
            "the answer asked for before is dropped"
        );
        assert_eq!(
            store.fulfill("b.png", again[0].epoch, found(2, 2, "/home/user/b.png")),
            Fulfilled::Reshaped
        );
    }

    #[test]
    fn past_the_pending_cap_a_new_key_reads_as_missing() {
        let mut store = ImageStore::new(None);
        for n in 0..MAX_PENDING {
            assert_eq!(
                store.ensure(&format!("/p/{n}.png"), Waiting::Placeholder),
                Lookup::Pending
            );
        }
        assert_eq!(
            store.ensure("/p/over.png", Waiting::Placeholder),
            Lookup::Missing
        );
        assert_eq!(store.wants.len(), MAX_PENDING);
        let first = store.wants[0].clone();
        store.fulfill(&first, 0, None);
        assert_eq!(
            store.ensure("/p/over.png", Waiting::Placeholder),
            Lookup::Pending
        );
    }

    #[test]
    fn the_clipboard_type_comes_from_the_bytes() {
        assert_eq!(mime(TINY_PNG), Some("image/png"));
        assert_eq!(mime(TINY_JPEG), Some("image/jpeg"));
        assert_eq!(mime(b"not an image"), None);
    }
}
