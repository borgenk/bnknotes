//! Glyph rasterization backed by the system FreeType (libfreetype.so).
//!
//! FreeType turns a TrueType/OpenType outline into an anti-aliased coverage
//! bitmap, handling hinting, scan conversion, and per-size metrics. This is the
//! thin FFI layer over it: a small extern block, one struct owning the C-side
//! handles, a Drop impl, and methods returning owned data. FreeType maps the font
//! file itself, and coverage comes back as a byte vector.
//!
//! FreeType exposes glyph data as struct fields reached from the Face pointer
//! (face->glyph->bitmap, face->size->metrics), not accessors. The repr(C)
//! structs below mirror those layouts up to the last field this module reads;
//! FreeType allocates the full structs, we only read a prefix, so declaring it
//! with matching primitive types plus repr(C) padding is enough. The touched
//! fields are old and load-bearing for every FreeType consumer, so their
//! offsets have been ABI-stable for years.

use core::ffi::{c_char, c_int, c_long, c_short, c_uint, c_ulong, c_ushort, c_void};
use core::ptr::{self, NonNull};
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::fmt;
use std::hash::Hash;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::rc::Rc;

use crate::platform::emoji::{ColorGlyph, EmojiFont, has_color_strikes, wants_emoji};
use crate::platform::error::{Error, Result};
use crate::platform::fontconfig::{self, FontFile};

/// A font family resolved to its files.
///
/// Each [`FontFile`] retains the collection or variable instance index fontconfig
/// selected. A style the family has no cut of its own for is None and draws in the
/// regular face.
#[derive(Clone, Debug)]
pub struct FontFamily {
    pub regular: FontFile,
    pub bold: Option<FontFile>,
    pub italic: Option<FontFile>,
    pub bold_italic: Option<FontFile>,
    /// The names fontconfig gives the family, never empty for a real font.
    names: Vec<String>,
}

impl FontFamily {
    /// Resolve a real or generic family name, querying each style independently. A named
    /// family that is not installed or has no outlines returns `None`.
    pub fn resolve(name: &str) -> Option<Self> {
        let regular = text_match(name, FontStyle::Regular)?;
        let (regular, names) = (regular.file, regular.families);
        let cut = |style| {
            text_match(name, style)
                .and_then(|matched| style_file_in_family(matched, &names))
                .filter(|file| *file != regular)
        };
        let (bold, italic, bold_italic) = (
            cut(FontStyle::Bold),
            cut(FontStyle::Italic),
            cut(FontStyle::BoldItalic),
        );
        Some(Self {
            regular,
            bold,
            italic,
            bold_italic,
            names,
        })
    }

    /// The name fontconfig ranks this family's fallback fonts by.
    fn fallback_name(&self) -> &str {
        self.names.first().map_or("sans-serif", String::as_str)
    }
}

/// The font of a family in style, if it has the outlines text of any size needs.
fn text_match(name: &str, style: FontStyle) -> Option<fontconfig::FamilyMatch> {
    fontconfig::match_family(name, style).filter(|matched| matched.outline)
}

/// Keep a style match only when it shares a family name with the regular face.
fn style_file_in_family(
    matched: fontconfig::FamilyMatch,
    selected_families: &[String],
) -> Option<FontFile> {
    matched
        .families
        .iter()
        .any(|family| {
            selected_families
                .iter()
                .any(|selected| selected.eq_ignore_ascii_case(family))
        })
        .then_some(matched.file)
}

/// Which fonts the app opens, as family names fontconfig resolves on this machine.
///
/// The first installed family of a list is used, and with none installed the role's
/// generic alias stands in. The `Default` impl lives with the app config, so this layer
/// names no fonts of its own.
#[derive(Clone, Debug)]
pub struct FontConfig {
    /// The text of a document.
    pub families: Vec<String>,
    /// The interface around it.
    pub ui: Vec<String>,
    /// Code in a document. A family that resolves to the file of the text shares its face.
    pub code: Vec<String>,
    /// Families asked in order for a character the chosen face lacks, ahead of the fonts
    /// fontconfig finds: symbol fonts, whose private-use icons mean nothing in any other.
    /// One that is not installed is passed over.
    pub fallback: Vec<String>,
    /// Color emoji. Only a font with bitmap strikes counts as installed.
    pub emoji: Vec<String>,
}

/// A role none of whose configured families can be used, and the generic alias that
/// stands in for them, if it names a font that can.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unmet {
    pub names: Vec<String>,
    pub stand_in: Option<&'static str>,
}

impl fmt::Display for Unmet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "none of the fonts {:?} can be used", self.names)?;
        match self.stand_in {
            Some(generic) => write!(f, ", using {generic}"),
            None => write!(f, ", nor any other in their place"),
        }
    }
}

/// The first of names that find resolves, else what it makes of generic, noted in
/// unmet.
fn first_installed<T>(
    names: &[String],
    generic: &'static str,
    unmet: &mut Vec<Unmet>,
    find: impl Fn(&str) -> Option<T>,
) -> Option<T> {
    if let Some(found) = names.iter().find_map(|name| find(name)) {
        return Some(found);
    }
    let found = find(generic);
    unmet.push(Unmet {
        names: names.to_vec(),
        stand_in: found.as_ref().map(|_| generic),
    });
    found
}

/// Which variant of the font family a run renders in. Body text and syntax
/// markers use [`FontStyle::Regular`]; emphasis selects a heavier or slanted
/// file. Kept distinct from [`crate::markdown::Emphasis`] so this font layer
/// stays independent of the markdown vocabulary: an inline code span is its own
/// emphasis but still renders in the regular monospace face.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FontStyle {
    Regular,
    Bold,
    Italic,
    BoldItalic,
}

/// How a run of code is inked. Both draw in the same face at the same size; they
/// differ only in how much the renderer thins their anti-aliased edges. A block of
/// code sits at a reduced size where thin monospace stems are almost all edge, so
/// it takes a gentler mask gamma; an inline run sits at the prose size, in a line of
/// prose, so it thins with the prose beside it or it reads heavier than its own
/// sentence.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CodeInk {
    Inline,
    Block,
}

/// A self-contained description of which [`Face`] a run draws in, with no borrow
/// of [`Fonts`]. The display list stores this (rather than a `&Face`) so a built
/// frame outlives the borrow and can be diffed across frames; [`Fonts::face_for`]
/// resolves it back to a face at paint time. Each arm is one of the families
/// [`Fonts`] holds: the text of a document, its code, and the interface.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FaceKey {
    Prose { size: u32, style: FontStyle },
    Code { size: u32, ink: CodeInk },
    Ui { size: u32, style: FontStyle },
}

impl FaceKey {
    /// The pixel size this face is drawn at, carried by every arm.
    pub fn size(self) -> u32 {
        match self {
            FaceKey::Prose { size, .. } | FaceKey::Code { size, .. } | FaceKey::Ui { size, .. } => {
                size
            }
        }
    }

    /// The key a glyph's raster caches under. The ink class chooses how coverage is
    /// blended, not what is rasterized, so the two code inks share one atlas entry
    /// where they land on the same size.
    pub fn raster(self) -> Self {
        match self {
            FaceKey::Code { size, .. } => FaceKey::Code {
                size,
                ink: CodeInk::Inline,
            },
            other => other,
        }
    }
}

// ---------------------------------------------------------------------------
// FFI surface.
// ---------------------------------------------------------------------------

type FtError = c_int;
type FtLibrary = *mut c_void;
type FtFace = *mut FtFaceRec;

/// Also rasterize to an 8-bit gray coverage bitmap (FT_LOAD_RENDER).
pub(crate) const FT_LOAD_RENDER: i32 = 1 << 2;
/// Ignore embedded bitmap strikes so an outlined glyph renders to 8-bit gray
/// rather than a mono/color strike (FT_LOAD_NO_BITMAP).
const FT_LOAD_NO_BITMAP: i32 = 1 << 3;

/// How a glyph loads, to measure it or to draw it, so the pen moves by the advance
/// of the glyph whose ink is drawn. Drawing adds only FT_LOAD_RENDER.
const GLYPH_LOAD: i32 = FT_LOAD_NO_BITMAP;
/// Load embedded color bitmaps (the CBDT strikes a color emoji font ships)
/// rather than skipping them (FT_LOAD_COLOR).
pub(crate) const FT_LOAD_COLOR: i32 = 1 << 20;
/// One coverage byte per pixel: the only mode whose row width in bytes equals
/// its pixel width (FT_PIXEL_MODE_GRAY).
const FT_PIXEL_MODE_GRAY: u8 = 2;
/// The font has color glyphs.
const FT_FACE_FLAG_COLOR: c_long = 1 << 14;
/// Four bytes per pixel, blue-green-red-alpha, premultiplied: what a CBDT color
/// strike decodes to (FT_PIXEL_MODE_BGRA).
pub(crate) const FT_PIXEL_MODE_BGRA: u8 = 7;

#[link(name = "freetype")]
#[allow(non_snake_case)]
unsafe extern "C" {
    fn FT_Init_FreeType(alibrary: *mut FtLibrary) -> FtError;
    fn FT_Done_FreeType(library: FtLibrary) -> FtError;
    fn FT_New_Face(
        library: FtLibrary,
        filepathname: *const c_char,
        face_index: c_long,
        aface: *mut FtFace,
    ) -> FtError;
    fn FT_Done_Face(face: FtFace) -> FtError;
    fn FT_Set_Pixel_Sizes(face: FtFace, pixel_width: c_uint, pixel_height: c_uint) -> FtError;
    fn FT_Select_Size(face: FtFace, strike_index: c_int) -> FtError;
    fn FT_Load_Char(face: FtFace, char_code: c_ulong, load_flags: i32) -> FtError;
    pub(crate) fn FT_Load_Glyph(face: FtFace, glyph_index: c_uint, load_flags: i32) -> FtError;
    fn FT_Get_Char_Index(face: FtFace, charcode: c_ulong) -> c_uint;
}

// ---------------------------------------------------------------------------
// C struct layouts (read-only mirrors of the FreeType headers). Most fields
// exist only to place the ones we read at the right offset.
// ---------------------------------------------------------------------------

#[repr(C)]
#[allow(dead_code)]
struct FtGeneric {
    data: *mut c_void,
    finalizer: *mut c_void,
}

#[repr(C)]
#[allow(dead_code)]
struct FtVector {
    x: c_long,
    y: c_long,
}

#[repr(C)]
#[allow(dead_code)]
pub(crate) struct FtBitmap {
    pub(crate) rows: c_uint,
    pub(crate) width: c_uint,
    pub(crate) pitch: c_int,
    pub(crate) buffer: *const u8,
    num_grays: c_ushort,
    pub(crate) pixel_mode: u8,
    palette_mode: u8,
    palette: *mut c_void,
}

impl FtBitmap {
    /// The rows top down, the first row_bytes of each, or None when FreeType gave
    /// no buffer or a row would not fit in the pitch. A negative pitch stores the
    /// rows bottom up, with buffer at the last.
    pub(crate) fn rows_top_down(&self, row_bytes: usize) -> Option<impl Iterator<Item = &[u8]>> {
        let stride = self.pitch.unsigned_abs() as usize;
        if self.buffer.is_null() || row_bytes > stride {
            return None;
        }
        let rows = self.rows as usize;
        let bottom_up = self.pitch < 0;
        Some((0..rows).map(move |y| {
            let line = if bottom_up { rows - 1 - y } else { y };
            // SAFETY: FreeType's buffer holds rows lines of |pitch| bytes in memory
            // order, so line starts line * |pitch| bytes in and its first
            // row_bytes <= |pitch| bytes lie inside it. The slice borrows the
            // bitmap, whose buffer FreeType keeps until the glyph slot's next load.
            unsafe { std::slice::from_raw_parts(self.buffer.add(line * stride), row_bytes) }
        }))
    }
}

#[cfg(test)]
impl FtBitmap {
    /// A bitmap over buffer as FreeType describes one, for the copy tests.
    pub(crate) fn over(rows: c_uint, width: c_uint, pitch: c_int, buffer: *const u8) -> Self {
        Self {
            rows,
            width,
            pitch,
            buffer,
            num_grays: 256,
            pixel_mode: 0,
            palette_mode: 0,
            palette: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[allow(dead_code)]
struct FtSizeMetrics {
    x_ppem: c_ushort,
    y_ppem: c_ushort,
    x_scale: c_long,
    y_scale: c_long,
    ascender: c_long,
    descender: c_long,
    height: c_long,
    max_advance: c_long,
}

#[repr(C)]
#[allow(dead_code)]
pub(crate) struct FtGlyphSlotRec {
    library: *mut c_void,
    face: *mut c_void,
    next: *mut c_void,
    glyph_index: c_uint,
    generic: FtGeneric,
    metrics: [c_long; 8],
    linear_hori_advance: c_long,
    linear_vert_advance: c_long,
    advance: FtVector,
    format: c_int,
    pub(crate) bitmap: FtBitmap,
    pub(crate) bitmap_left: c_int,
    pub(crate) bitmap_top: c_int,
}

#[repr(C)]
#[allow(dead_code)]
struct FtSizeRec {
    face: *mut c_void,
    generic: FtGeneric,
    metrics: FtSizeMetrics,
}

#[repr(C)]
#[allow(dead_code)]
pub(crate) struct FtFaceRec {
    num_faces: c_long,
    face_index: c_long,
    face_flags: c_long,
    style_flags: c_long,
    num_glyphs: c_long,
    family_name: *mut c_char,
    style_name: *mut c_char,
    num_fixed_sizes: c_int,
    available_sizes: *mut c_void,
    num_charmaps: c_int,
    charmaps: *mut c_void,
    generic: FtGeneric,
    bbox: [c_long; 4],
    units_per_em: c_ushort,
    ascender: c_short,
    descender: c_short,
    height: c_short,
    max_advance_width: c_short,
    max_advance_height: c_short,
    underline_position: c_short,
    underline_thickness: c_short,
    pub(crate) glyph: *mut FtGlyphSlotRec,
    size: *mut FtSizeRec,
}

// ---------------------------------------------------------------------------
// Owning wrapper.
// ---------------------------------------------------------------------------

/// How many spaces wide a tab is.
pub const TAB_SPACES: usize = 4;

/// A rasterized glyph, owned so no reference into FreeType memory escapes.
/// `coverage` is tightly packed top-down, `width` bytes per row, `rows` rows.
pub struct Glyph {
    /// Horizontal offset from the pen to the bitmap's left edge.
    pub left: i32,
    /// Vertical offset from the baseline up to the bitmap's top edge.
    pub top: i32,
    pub width: usize,
    pub rows: usize,
    pub coverage: Vec<u8>,
}

impl Glyph {
    fn empty() -> Self {
        Self {
            left: 0,
            top: 0,
            width: 0,
            rows: 0,
            coverage: Vec::new(),
        }
    }
}

/// Render-ready line metrics for a face at its current pixel size, rounded to
/// whole pixels. Ascent and descent are both positive glyph metrics (pixels
/// above and below the baseline); `line_height` is the baseline-to-baseline
/// distance and may exceed ascent + descent, the surplus being leading that
/// falls below the line (so text is top-aligned in a taller line box).
#[derive(Clone, Copy, Default, Debug)]
pub struct Metrics {
    pub ascent: i32,
    pub descent: i32,
    pub line_height: i32,
}

/// Owns the FreeType library and the face. FreeType maps the font file itself and
/// holds the mapping for the face's life, so every face of one file, at every
/// size and in every thread, shares the same pages.
pub struct Face {
    library: NonNull<c_void>,
    face: NonNull<FtFaceRec>,
    /// Pen advances cached by character. Layout measures every character to wrap
    /// and size runs but the GPU atlas rasterizes only the ones on screen, and the
    /// advance is constant for a fixed-size face, so caching it turns a
    /// per-character `FT_Load_Char` (hinting plus metrics) into a map hit. Without
    /// this a full re-layout reloads every glyph's metrics through FreeType, which
    /// dominates the rebuild a selection drag triggers each frame. Interior
    /// mutability so measuring through a shared `&Face` can fill it.
    advances: RefCell<HashMap<char, f32>>,
    /// The pixel size this face was opened at, recorded by `set_pixel_size`.
    /// The emoji face scales its color glyphs to this so an emoji sits on the
    /// same em square as the surrounding text.
    pixel_size: Cell<u32>,
    /// The shared color emoji font, if one is installed; [`Fonts::open`] attaches
    /// it to every face it opens. `None` on the emoji face itself and in
    /// face-only tests, in which case emoji clusters take the per-character
    /// path (tofu, exactly the pre-emoji behavior).
    emoji: Option<Rc<EmojiFont>>,
    /// The faces consulted, in order, for a scalar this one has no glyph for;
    /// [`Fonts::open`] gives every face it opens at a size that size's chain. Empty
    /// on a fallback face itself (the chain is one deep, so resolving cannot
    /// recurse) and in face-only tests, where a missing scalar draws the .notdef
    /// box. A fallback face opens at the primary's pixel size but is not scaled to
    /// its em, so a wide icon glyph keeps its natural width.
    ///
    /// A face holds its own chain so that [`Self::glyph_face`] can answer which face
    /// draws a scalar from a `&Face` alone, which is what lets measuring and drawing
    /// route through one decision (see [`Self::advance`]).
    fallback: Vec<Rc<Face>>,
    /// The fonts fontconfig finds for a scalar neither this face nor its chain
    /// has, shared by every face its Fonts opens. None on a fallback face, as for
    /// the chain.
    system: Option<Rc<SystemFallback>>,
}

/// The face that draws a character: the face asked, one of its chain, or one
/// fontconfig found for it.
pub enum GlyphFace<'a> {
    Held(&'a Face),
    Found(Rc<Face>),
}

impl std::ops::Deref for GlyphFace<'_> {
    type Target = Face;

    fn deref(&self) -> &Face {
        match self {
            GlyphFace::Held(face) => face,
            GlyphFace::Found(face) => face,
        }
    }
}

/// Faces opened from a SystemFallback's fonts, by position and pixel size, or None
/// for one that would not open.
type SystemFaces = HashMap<(usize, u32), Option<Rc<Face>>>;

/// Most answers one of the font caches holds. A full cache forgets them all, since
/// each can be found again.
pub(super) const MAX_CACHED: usize = 1 << 16;

/// Keep value in a font cache, which starts over when it is full.
pub(super) fn remember<K: Eq + Hash, V>(cache: &mut HashMap<K, V>, key: K, value: V) {
    if cache.len() >= MAX_CACHED {
        cache.clear();
    }
    cache.insert(key, value);
}

/// The fonts fontconfig finds for characters no configured face has, in its
/// fallback order for one family. The choice for a character depends only on
/// that order, so measuring and drawing pick the same face, and so does every
/// thread's own Fonts.
pub(crate) struct SystemFallback {
    family: String,
    /// Sorted for the first character that needs it, so text the configured faces
    /// cover never pays for the sort. None inside when fontconfig cannot sort.
    fonts: OnceCell<Option<fontconfig::FallbackFonts>>,
    /// By character, the position in fonts of the one that draws it, or None.
    by_char: RefCell<HashMap<char, Option<usize>>>,
    faces: RefCell<SystemFaces>,
}

impl SystemFallback {
    fn new(family: String) -> Self {
        Self {
            family,
            fonts: OnceCell::new(),
            by_char: RefCell::new(HashMap::new()),
            faces: RefCell::new(HashMap::new()),
        }
    }

    fn fonts(&self) -> Option<&fontconfig::FallbackFonts> {
        self.fonts
            .get_or_init(|| fontconfig::FallbackFonts::for_family(&self.family))
            .as_ref()
    }

    /// The face that draws ch at size, or None when no installed font does.
    fn face_for(&self, ch: char, size: u32) -> Option<Rc<Face>> {
        let found = self.by_char.borrow().get(&ch).copied();
        let at = match found {
            Some(at) => at,
            None => {
                let at = self.fonts().and_then(|fonts| fonts.covering(ch));
                remember(&mut self.by_char.borrow_mut(), ch, at);
                at
            }
        }?;
        if let Some(face) = self.faces.borrow().get(&(at, size)) {
            return face.clone();
        }
        let face = (self.fonts().and_then(|fonts| fonts.file(at)))
            .and_then(|file| open_face(&file, size, None, &[], None).ok())
            .map(Rc::new);
        self.faces.borrow_mut().insert((at, size), face.clone());
        face
    }
}

impl Face {
    /// Open the regular face of the first available font family at `pixel_size`.
    /// A test-only convenience: production goes through [`Fonts`], which opens the
    /// family's variants per size itself.
    #[cfg(test)]
    pub fn open_default(pixel_size: u32) -> Result<Self> {
        let (selection, _) = FontSelection::resolve(&FontConfig::default(), 1.0)?;
        let face = Self::from_file(&selection.prose.regular)?;
        face.set_pixel_size(pixel_size)?;
        Ok(face)
    }

    /// Open the path and face index selected by fontconfig.
    pub fn from_file(file: &FontFile) -> Result<Self> {
        Self::from_path_index(&file.path, file.index)
    }

    /// Build face `index` of a font file on disk. The index is 0 for an ordinary font
    /// and selects a face in a collection, or a named instance of a variable font.
    pub fn from_path_index(path: &Path, index: i32) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::msg(format!("font path {} holds a NUL", path.display())))?;

        let mut library: FtLibrary = ptr::null_mut();
        // SAFETY: alibrary points at a live local; FT writes the handle through
        // it and returns nonzero on failure.
        let err = unsafe { FT_Init_FreeType(&mut library) };
        let library = NonNull::new(library)
            .filter(|_| err == 0)
            .ok_or_else(|| Error::msg("FT_Init_FreeType failed"))?;

        let mut face: FtFace = ptr::null_mut();
        // SAFETY: library is valid, c_path is a NUL-terminated string that outlives
        // the call, and aface is a live local.
        let err = unsafe {
            FT_New_Face(
                library.as_ptr(),
                c_path.as_ptr(),
                c_long::from(index),
                &mut face,
            )
        };
        let face = match NonNull::new(face).filter(|_| err == 0) {
            Some(face) => face,
            None => {
                // SAFETY: library came from FT_Init_FreeType and is freed once.
                unsafe { FT_Done_FreeType(library.as_ptr()) };
                return Err(Error::msg(format!(
                    "FT_New_Face failed for {} (face {index}, error {err})",
                    path.display()
                )));
            }
        };

        Ok(Self {
            library,
            face,
            advances: RefCell::new(HashMap::new()),
            pixel_size: Cell::new(0),
            emoji: None,
            fallback: Vec::new(),
            system: None,
        })
    }

    /// Select the pixel size FreeType renders and reports metrics at; width 0
    /// matches it to the height. Construction-only (private): the glyph and
    /// advance caches key on `char` alone, so changing a face's size after it has
    /// cached anything would serve stale-size glyphs. Every face is sized once,
    /// at open time, and never resized.
    fn set_pixel_size(&self, size: u32) -> Result<()> {
        self.pixel_size.set(size);
        // SAFETY: face is a valid FT_Face; the call only reads size arguments.
        let err = unsafe { FT_Set_Pixel_Sizes(self.face.as_ptr(), 0, size) };
        if err != 0 {
            return Err(Error::msg("FT_Set_Pixel_Sizes failed"));
        }
        Ok(())
    }

    /// Rasterize a character at the current pixel size, copying the coverage out,
    /// uncached. A load failure or a character with no glyph yields an empty glyph, and
    /// so does a tab, which a font without one would draw as its missing-glyph box.
    pub fn rasterize(&self, ch: char) -> Glyph {
        if ch == '\t' {
            return Glyph::empty();
        }
        // SAFETY: face is valid; FT_Load_Char renders into the face's shared
        // glyph slot. No reference into that slot is held across this call.
        let err = unsafe {
            FT_Load_Char(
                self.face.as_ptr(),
                ch as u32 as c_ulong,
                GLYPH_LOAD | FT_LOAD_RENDER,
            )
        };
        if err != 0 {
            return Glyph::empty();
        }
        // SAFETY: the load succeeded, so face->glyph points at the populated
        // slot; the borrow ends before any later FreeType call.
        let slot = unsafe { (*self.face.as_ptr()).glyph };
        let Some(slot) = NonNull::new(slot) else {
            return Glyph::empty();
        };
        let slot = unsafe { slot.as_ref() };
        // The blit treats coverage as one byte per pixel, true only for the gray
        // render mode, so other ink is skipped. Layout measures through
        // Self::advance, so a skipped glyph still holds its place.
        if slot.bitmap.pixel_mode != FT_PIXEL_MODE_GRAY {
            return Glyph::empty();
        }
        let (width, rows, coverage) = copy_coverage(&slot.bitmap);
        Glyph {
            left: slot.bitmap_left,
            top: slot.bitmap_top,
            width,
            rows,
            coverage,
        }
    }

    /// Pen advance of a character at the current pixel size, in pixels, cached on
    /// the face. The first measurement loads the glyph's metrics through FreeType;
    /// every later one is a map hit. Zero on a load failure.
    ///
    /// The advance is the drawing face's, so a scalar this face lacks measures as the
    /// fallback that inks it will draw it: this is the measuring twin of
    /// [`Self::glyph_face`], and the two must route the same way or the pen advances
    /// by one face while the ink comes from another, and the glyph collides with (or
    /// leaves a gap before) whatever follows.
    pub fn advance(&self, ch: char) -> f32 {
        // `measure_advance` reads only FreeType state, never this cache, so filling
        // a miss while the cache is borrowed cannot reenter this borrow. The
        // resolution it does is paid once per character; every later ask is a hit.
        let mut cache = self.advances.borrow_mut();
        if let Some(&hit) = cache.get(&ch) {
            return hit;
        }
        let advance = self.measure_advance(ch);
        remember(&mut cache, ch, advance);
        advance
    }

    /// The face that draws `ch`: this one when its character map covers the scalar,
    /// else the first face in the fallback chain that does, else the font fontconfig
    /// finds for it, else this one again (so a scalar absent everywhere draws its own
    /// `.notdef` box). The single routing decision the measure and draw paths share,
    /// the way [`Self::emoji_cluster`] is for color clusters.
    ///
    /// The keyed face's own map is consulted first and answers every ASCII and Latin
    /// glyph without touching the chain, so the common case pays one
    /// [`FT_Get_Char_Index`] and only a genuine miss walks further.
    pub fn glyph_face(&self, ch: char) -> GlyphFace<'_> {
        if ch == '\t' || self.has_scalar(ch) {
            return GlyphFace::Held(self);
        }
        if let Some(face) = self.fallback.iter().find(|f| f.has_scalar(ch)) {
            return GlyphFace::Held(face);
        }
        let found = (self.system.as_ref())
            .and_then(|system| system.face_for(ch, self.pixel_size.get()))
            .filter(|face| face.has_scalar(ch));
        match found {
            Some(face) => GlyphFace::Found(face),
            None => GlyphFace::Held(self),
        }
    }

    /// Load `ch`'s pen advance, from whichever face draws it. The uncached primitive
    /// behind [`Self::advance`]. Zero on a load failure.
    fn measure_advance(&self, ch: char) -> f32 {
        if ch == '\t' {
            return TAB_SPACES as f32 * self.measure_advance(' ');
        }
        self.glyph_face(ch).load_advance(ch)
    }

    /// Load a character's pen advance from this face through FreeType, metrics only
    /// (no rasterization), so measuring a run never pays for scan conversion. Zero on
    /// a load failure.
    fn load_advance(&self, ch: char) -> f32 {
        // SAFETY: face is valid; without FT_LOAD_RENDER the load fills the glyph
        // slot's metrics and renders nothing. The advance is read out immediately.
        let err = unsafe { FT_Load_Char(self.face.as_ptr(), ch as u32 as c_ulong, GLYPH_LOAD) };
        if err != 0 {
            return 0.0;
        }
        // SAFETY: the load succeeded, so face->glyph points at the slot.
        let slot = unsafe { (*self.face.as_ptr()).glyph };
        let Some(slot) = NonNull::new(slot) else {
            return 0.0;
        };
        // SAFETY: slot is valid after a successful load.
        unsafe { slot.as_ref().advance.x as f32 / 64.0 }
    }

    /// Pen advance of one grapheme cluster, in pixels: the emoji face's glyph
    /// advance when the cluster routes to color emoji, else the sum of the
    /// per-character advances (identical to measuring the characters one by
    /// one, so ASCII fast paths and this stay in exact agreement). This is the
    /// measuring twin of [`Self::rasterize_cluster`]; the two must route the
    /// same way or the caret drifts from the pixels.
    pub fn cluster_advance(&self, cluster: &str) -> f32 {
        if let Some((emoji, px)) = self.emoji_cluster(cluster)
            && let Some(advance) = emoji.advance(cluster, px)
        {
            return advance;
        }
        cluster.chars().map(|c| self.advance(c)).sum()
    }

    /// The color glyph for an emoji cluster, or None when the cluster renders
    /// through the ordinary per-character path (not an emoji, no emoji font
    /// installed, or the emoji font cannot form it). None tells the caller to draw
    /// the cluster's characters instead, which matches what
    /// [`Self::cluster_advance`] measured for that case.
    pub fn rasterize_cluster(&self, cluster: &str) -> Option<ColorGlyph> {
        let (emoji, px) = self.emoji_cluster(cluster)?;
        emoji.rasterize(cluster, px)
    }

    /// The emoji font and target pixel size for `cluster`, or `None` when the
    /// cluster should take the per-character path. The single routing decision
    /// both the measure and draw paths go through.
    fn emoji_cluster(&self, cluster: &str) -> Option<(&Rc<EmojiFont>, u32)> {
        let emoji = self.emoji.as_ref()?;
        if !wants_emoji(cluster, |c| self.has_scalar(c)) {
            return None;
        }
        Some((emoji, self.pixel_size.get()))
    }

    /// Whether this face's character map has a real glyph for `ch` (a missing
    /// character maps to glyph 0, `.notdef`, the tofu box).
    fn has_scalar(&self, ch: char) -> bool {
        // SAFETY: face is valid; the call is a read-only cmap lookup.
        unsafe { FT_Get_Char_Index(self.face.as_ptr(), ch as u32 as c_ulong) != 0 }
    }

    /// The raw FreeType face handle, for binding a HarfBuzz font to this face and
    /// for the emoji module to decode color strikes (it reads the glyph slot after
    /// a load). Confined to `pub(crate)`; the pointer is valid for the face's life.
    pub(crate) fn ft_face_ptr(&self) -> *mut FtFaceRec {
        self.face.as_ptr()
    }

    /// Select the first bitmap strike of a color font and return its nominal pixel
    /// size, or `None` for a font without color or without strikes. Only the emoji
    /// font uses strikes; outline faces size with [`Self::set_pixel_size`].
    pub(crate) fn select_color_strike(&self) -> Option<f32> {
        // SAFETY: face is valid; both are plain field reads.
        let (flags, strikes) = unsafe {
            let face = self.face.as_ptr();
            ((*face).face_flags, (*face).num_fixed_sizes)
        };
        if flags & FT_FACE_FLAG_COLOR == 0 || strikes <= 0 {
            return None;
        }
        // SAFETY: strike 0 exists (checked above); the call selects it.
        let err = unsafe { FT_Select_Size(self.face.as_ptr(), 0) };
        if err != 0 {
            return None;
        }
        // SAFETY: a successful select populates face->size.
        let size = NonNull::new(unsafe { (*self.face.as_ptr()).size })?;
        let ppem = unsafe { size.as_ref().metrics.y_ppem };
        (ppem > 0).then(|| f32::from(ppem))
    }

    /// Render-ready [`Metrics`] at the current pixel size: ascent and descent
    /// rounded up to whole pixels, and FreeType's baseline-to-baseline height
    /// (which includes any line gap the font asks for), held to at least the ink
    /// height so stacked lines never overlap. All zero before a size is set.
    ///
    /// FreeType rounds the ascender up and the descender down independently of
    /// the height it reports, so a font can hand back a baseline-to-baseline
    /// height a pixel below the rounded ascent + descent (Noto Sans does at some
    /// sizes). Taking the max keeps the line box honest for any font.
    pub fn metrics(&self) -> Metrics {
        // SAFETY: face is valid; face->size is non-null once a size is set.
        let size = unsafe { (*self.face.as_ptr()).size };
        let Some(size) = NonNull::new(size) else {
            return Metrics::default();
        };
        // SAFETY: size is the face's live size record; its metrics are copied out.
        let m = unsafe { &size.as_ref().metrics };
        // 26.6 fixed point, rounded up to whole pixels.
        let px = |v: c_long| (v as f32 / 64.0).ceil() as i32;
        let ascent = px(m.ascender);
        let descent = px(-m.descender);
        let line_height = px(m.height).max(ascent + descent);
        Metrics {
            ascent,
            descent,
            line_height,
        }
    }
}

impl Drop for Face {
    fn drop(&mut self) {
        // The face must be freed before the library it came from. SAFETY: each
        // handle came from its matching FreeType new call and is freed exactly once.
        unsafe {
            FT_Done_Face(self.face.as_ptr());
            FT_Done_FreeType(self.library.as_ptr());
        }
    }
}

/// One family's faces at one pixel size. The metrics come from the regular face alone,
/// so a style selects other glyphs and never another line height.
struct FamilyFaces {
    size: u32,
    regular: Face,
    bold: Option<Face>,
    italic: Option<Face>,
    bold_italic: Option<Face>,
    metrics: Metrics,
}

impl FamilyFaces {
    /// The face for style, or the regular one when the family lacks that cut.
    fn face(&self, style: FontStyle) -> &Face {
        match style {
            FontStyle::Regular => None,
            FontStyle::Bold => self.bold.as_ref(),
            FontStyle::Italic => self.italic.as_ref(),
            FontStyle::BoldItalic => self.bold_italic.as_ref(),
        }
        .unwrap_or(&self.regular)
    }
}

/// The faces a document's text draws in at one pixel size.
struct TextFaces {
    prose: FamilyFaces,
    /// The code family's regular face, or None when code shares the prose face.
    code: Option<Face>,
}

/// The pixel sizes to open faces at: those of a document's text, and those of the
/// interface around it.
#[derive(Clone, Debug, Default)]
pub struct FontSizes {
    pub text: Vec<u32>,
    pub ui: Vec<u32>,
}

/// A set of [`Face`]s at different pixel sizes and styles, so a document can mix body
/// text, larger headings and emphasis beside an interface in its own family. A size
/// that was not opened draws at the first one that was, and a missing style in the
/// regular face, so a lookup can never fail and never panics.
pub struct Fonts {
    text: Vec<TextFaces>,
    ui: Vec<FamilyFaces>,
    selection: FontSelection,
}

/// The font files a Fonts opens and the line spacing it lays out at, resolved
/// once through fontconfig. Plain data, so a new size opens without asking fontconfig
/// again, and a layout worker thread opens its own Fonts on exactly the editor's
/// selection.
#[derive(Clone, Debug)]
pub struct FontSelection {
    prose: FontFamily,
    ui: FontFamily,
    code: Option<FontFile>,
    fallback: Vec<FontFile>,
    emoji: Option<FontFile>,
    line_height_scale: f32,
}

impl FontSelection {
    /// Resolve every role of config through fontconfig, with the roles that had to
    /// settle for their generic alias. An error only on a machine with no fonts.
    pub fn resolve(config: &FontConfig, line_height_scale: f32) -> Result<(Self, Vec<Unmet>)> {
        let mut unmet = Vec::new();
        let text = |name: &str| text_match(name, FontStyle::Regular).map(|m| m.file);
        let family = FontFamily::resolve;
        let prose = first_installed(&config.families, "sans-serif", &mut unmet, family)
            .ok_or_else(|| Error::msg("fontconfig finds no font on this machine"))?;
        let ui = if config.ui == config.families {
            prose.clone()
        } else {
            first_installed(&config.ui, "sans-serif", &mut unmet, family)
                .unwrap_or_else(|| prose.clone())
        };
        let code = first_installed(&config.code, "monospace", &mut unmet, text)
            .filter(|file| *file != prose.regular);
        let emoji = first_installed(&config.emoji, "emoji", &mut unmet, |name| {
            fontconfig::font_for_family(name, FontStyle::Regular).filter(has_color_strikes)
        });
        let selection = Self {
            fallback: config.fallback.iter().filter_map(|n| text(n)).collect(),
            prose,
            ui,
            code,
            emoji,
            line_height_scale,
        };
        Ok((selection, unmet))
    }
}

/// What the faces of one Fonts share while they open.
struct Opener<'a> {
    selection: &'a FontSelection,
    emoji: Option<Rc<EmojiFont>>,
}

impl Opener<'_> {
    /// The pinned fallback faces at size. They get no emoji font, since they never
    /// route a color cluster.
    fn fallback(&self, size: u32) -> Vec<Rc<Face>> {
        self.selection
            .fallback
            .iter()
            .filter_map(|file| open_face(file, size, None, &[], None).ok().map(Rc::new))
            .collect()
    }

    fn face(
        &self,
        file: &FontFile,
        size: u32,
        fallback: &[Rc<Face>],
        system: &Rc<SystemFallback>,
    ) -> Result<Face> {
        open_face(file, size, self.emoji.as_ref(), fallback, Some(system))
    }

    /// Open family at size. The line box is the line-height scale times the size, and
    /// never less than the font's own line height, so lines cannot overlap. What it adds
    /// sits below the descent.
    fn family(
        &self,
        family: &FontFamily,
        size: u32,
        fallback: &[Rc<Face>],
        system: &Rc<SystemFallback>,
    ) -> Result<FamilyFaces> {
        let cut = |file: &Option<FontFile>| self.face(file.as_ref()?, size, fallback, system).ok();
        let regular = self.face(&family.regular, size, fallback, system)?;
        let mut metrics = regular.metrics();
        let target = (self.selection.line_height_scale * size as f32).round() as i32;
        metrics.line_height = metrics.line_height.max(target);
        Ok(FamilyFaces {
            size,
            regular,
            bold: cut(&family.bold),
            italic: cut(&family.italic),
            bold_italic: cut(&family.bold_italic),
            metrics,
        })
    }
}

/// The nonzero sizes, each once, in order.
fn distinct(sizes: &[u32]) -> impl Iterator<Item = u32> {
    sizes
        .iter()
        .enumerate()
        .filter(|&(i, size)| *size != 0 && !sizes[..i].contains(size))
        .map(|(_, &size)| size)
}

impl Fonts {
    /// Open the default fonts for text and interface alike at each of sizes, with the
    /// font's own line height.
    #[cfg(test)]
    pub fn new(sizes: &[u32]) -> Result<Self> {
        Self::with_config(&FontConfig::default(), sizes, 1.0)
    }

    /// Open the default fonts at sizes, as the app does.
    #[cfg(test)]
    pub fn at(sizes: &FontSizes) -> Result<Self> {
        let (selection, _) = FontSelection::resolve(&FontConfig::default(), 1.0)?;
        Self::open(selection, sizes)
    }

    /// Resolve config through fontconfig and open it for text and interface alike at
    /// each of sizes.
    #[cfg(any(test, feature = "dev"))]
    pub fn with_config(config: &FontConfig, sizes: &[u32], line_height_scale: f32) -> Result<Self> {
        let (selection, _) = FontSelection::resolve(config, line_height_scale)?;
        let sizes = FontSizes {
            text: sizes.to_vec(),
            ui: sizes.to_vec(),
        };
        Self::open(selection, &sizes)
    }

    /// Open selection at each of sizes, zeros and duplicates skipped. Text needs at
    /// least one size. The interface may have none, for a thread that only lays text
    /// out, and then draws in the text's faces.
    pub fn open(selection: FontSelection, sizes: &FontSizes) -> Result<Self> {
        let opener = Opener {
            selection: &selection,
            emoji: selection
                .emoji
                .as_ref()
                .and_then(EmojiFont::open)
                .map(Rc::new),
        };
        let (prose_name, ui_name) = (
            selection.prose.fallback_name(),
            selection.ui.fallback_name(),
        );
        let system = Rc::new(SystemFallback::new(prose_name.to_string()));
        let ui_system = if ui_name == prose_name {
            Rc::clone(&system)
        } else {
            Rc::new(SystemFallback::new(ui_name.to_string()))
        };
        let mut text = Vec::new();
        for size in distinct(&sizes.text) {
            let fallback = opener.fallback(size);
            text.push(TextFaces {
                prose: opener.family(&selection.prose, size, &fallback, &system)?,
                code: (selection.code.as_ref())
                    .and_then(|file| opener.face(file, size, &fallback, &system).ok()),
            });
        }
        if text.is_empty() {
            return Err(Error::msg("opening fonts needs at least one nonzero size"));
        }
        let ui = distinct(&sizes.ui)
            .map(|size| opener.family(&selection.ui, size, &opener.fallback(size), &ui_system))
            .collect::<Result<_>>()?;
        Ok(Self {
            text,
            ui,
            selection,
        })
    }

    /// The selection these fonts were opened from, to open the same fonts on
    /// another thread.
    pub fn selection(&self) -> &FontSelection {
        &self.selection
    }

    /// The text faces at size, or the first opened ones if size is unknown.
    fn text(&self, size: u32) -> &TextFaces {
        // Fonts::open refuses an empty set, so the first entry exists.
        self.text
            .iter()
            .find(|faces| faces.prose.size == size)
            .unwrap_or(&self.text[0])
    }

    /// The interface faces at size, or the first opened ones if size is unknown.
    fn interface(&self, size: u32) -> &FamilyFaces {
        self.ui
            .iter()
            .find(|faces| faces.size == size)
            .or(self.ui.first())
            .unwrap_or_else(|| &self.text(size).prose)
    }

    /// The face a document's text draws in at size in style.
    pub fn face(&self, size: u32, style: FontStyle) -> &Face {
        self.text(size).prose.face(style)
    }

    /// The face the interface draws in at size in style.
    pub fn ui_face(&self, size: u32, style: FontStyle) -> &Face {
        self.interface(size).face(style)
    }

    /// The code face for size: the code family's regular face, or the prose regular
    /// face when the two families are one. Code never renders bold or italic.
    pub fn code_face(&self, size: u32) -> &Face {
        let faces = self.text(size);
        faces.code.as_ref().unwrap_or(&faces.prose.regular)
    }

    /// Resolve a [`FaceKey`] to its face, the inverse of the key a run records.
    pub fn face_for(&self, key: FaceKey) -> &Face {
        match key {
            FaceKey::Prose { size, style } => self.face(size, style),
            FaceKey::Code { size, .. } => self.code_face(size),
            FaceKey::Ui { size, style } => self.ui_face(size, style),
        }
    }

    /// Whether key names a size that was opened, so it draws at that size.
    #[cfg(test)]
    pub(crate) fn has_size(&self, key: FaceKey) -> bool {
        match key {
            FaceKey::Prose { size, .. } | FaceKey::Code { size, .. } => {
                self.text.iter().any(|faces| faces.prose.size == size)
            }
            FaceKey::Ui { size, .. } => self.ui.iter().any(|faces| faces.size == size),
        }
    }

    /// The physical face to rasterize `ch` in for `key`: [`Face::glyph_face`] on the
    /// keyed face, which is also what [`Face::advance`] measures through, so the pen
    /// advances by the face the ink came from. This is how a Nerd Font / Powerline
    /// icon, or an arrow a note contains, reaches its glyph in a symbols font
    /// even though the prose or code family has no glyph for it.
    ///
    /// Emoji never arrive here: a color cluster is resolved through the emoji cluster
    /// path before any scalar is drawn. The GPU batcher caches the resolved raster by
    /// `(key, ch)`, so this runs once per new glyph, never per frame.
    pub fn glyph_face(&self, key: FaceKey, ch: char) -> GlyphFace<'_> {
        self.face_for(key).glyph_face(ch)
    }

    /// The metrics of a document's text at size.
    pub fn metrics(&self, size: u32) -> Metrics {
        self.text(size).prose.metrics
    }

    /// The metrics of the interface at size.
    pub fn ui_metrics(&self, size: u32) -> Metrics {
        self.interface(size).metrics
    }
}

/// Open file at size and attach what the faces of one Fonts share: the emoji font,
/// the size's fallback chain and the system fallback.
fn open_face(
    file: &FontFile,
    size: u32,
    emoji: Option<&Rc<EmojiFont>>,
    fallback: &[Rc<Face>],
    system: Option<&Rc<SystemFallback>>,
) -> Result<Face> {
    let mut face = Face::from_file(file)?;
    face.set_pixel_size(size)?;
    face.emoji = emoji.cloned();
    face.fallback = fallback.to_vec();
    face.system = system.cloned();
    Ok(face)
}

/// Copy a FreeType bitmap into a tightly packed top-down coverage buffer of
/// width * rows bytes, dropping inter-row pitch padding, returning the width and
/// rows it copied with it: all zero when FreeType gave no buffer, so the size
/// never claims bytes the copy lacks. Assumes one coverage byte per pixel, so the
/// caller must confirm FT_PIXEL_MODE_GRAY first.
fn copy_coverage(bitmap: &FtBitmap) -> (usize, usize, Vec<u8>) {
    let width = bitmap.width as usize;
    let Some(rows) = bitmap.rows_top_down(width) else {
        return (0, 0, Vec::new());
    };
    let mut out = Vec::with_capacity(width * bitmap.rows as usize);
    for row in rows {
        out.extend_from_slice(row);
    }
    (width, bitmap.rows as usize, out)
}

#[cfg(test)]
mod tests {
    use crate::platform::freetype::*;
    use crate::platform::test_dir::TestDir;

    /// Every FreeType struct the faces read, measured from the FreeType headers for
    /// x86-64 Linux. FreeType allocates them, so a mirror may stop after the last field
    /// it reads.
    #[test]
    fn freetype_struct_mirrors_match_the_c_layout() {
        pin_c_layout!(FtGeneric, size 16; data @ 0, finalizer @ 8);
        pin_c_layout!(FtVector, size 16; x @ 0, y @ 8);
        pin_c_layout!(FtBitmap, size 40; rows @ 0, width @ 4, pitch @ 8, buffer @ 16, num_grays @ 24, pixel_mode @ 26, palette_mode @ 27, palette @ 32);
        pin_c_layout!(FtSizeMetrics, size 56; x_ppem @ 0, y_ppem @ 2, x_scale @ 8, y_scale @ 16, ascender @ 24, descender @ 32, height @ 40, max_advance @ 48);
        pin_c_layout!(
            FtGlyphSlotRec,
            prefix; library @ 0, face @ 8, next @ 16, glyph_index @ 24, generic @ 32, metrics @ 48, linear_hori_advance @ 112, linear_vert_advance @ 120, advance @ 128, format @ 144, bitmap @ 152, bitmap_left @ 192, bitmap_top @ 196);
        pin_c_layout!(
            FtSizeRec,
            prefix; face @ 0, generic @ 8, metrics @ 24);
        pin_c_layout!(
            FtFaceRec,
            prefix; num_faces @ 0, face_index @ 8, face_flags @ 16, style_flags @ 24, num_glyphs @ 32, family_name @ 40, style_name @ 48, num_fixed_sizes @ 56, available_sizes @ 64, num_charmaps @ 72, charmaps @ 80, generic @ 88, bbox @ 104, units_per_em @ 136, ascender @ 138, descender @ 140, height @ 142, max_advance_width @ 144, max_advance_height @ 146, underline_position @ 148, underline_thickness @ 150, glyph @ 152, size @ 160);
    }

    /// A TrueType font with an outline 'A' 500 units wide on a 1000-unit em, so 8 px
    /// at 16 px, and a 1-bit bitmap strike at 16 px whose 'A' advances 11 px. No
    /// installed font pairs outlines with a strike, so the test builds one.
    fn font_with_a_bitmap_strike() -> Vec<u8> {
        let u16s = |v: &[u16]| v.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>();
        let i16s = |v: &[i16]| v.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>();
        let u32s = |v: &[u32]| v.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>();
        let head = [
            &u32s(&[0x0001_0000, 0x0001_0000, 0, 0x5F0F_3CF5])[..], // version, revision, checksum, magic
            &u16s(&[0, 1000]),                                      // flags, units per em
            &[0; 16],                                               // created, modified
            &i16s(&[0, 0, 500, 700]),                               // bounding box
            &u16s(&[0, 8]),    // mac style, smallest readable size
            &i16s(&[2, 0, 0]), // direction hint, short loca, glyph data format
        ]
        .concat();
        let hhea = [
            &u32s(&[0x0001_0000])[..],
            &i16s(&[800, -200, 0]), // ascender, descender, line gap
            &u16s(&[500]),          // widest advance
            &i16s(&[0, 0, 500, 1, 0, 0, 0, 0, 0, 0, 0]), // bearings, extent, caret, reserved, format
            &u16s(&[2]),                                 // horizontal metrics for both glyphs
        ]
        .concat();
        // Two glyphs, the outline one with 4 points in 1 contour, 2 zones.
        let maxp = [
            &u32s(&[0x0001_0000])[..],
            &u16s(&[2, 4, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0]),
        ]
        .concat();
        let hmtx = u16s(&[500, 0, 500, 0]);
        let cmap = [
            &u16s(&[0, 1, 3, 1])[..],       // one encoding, Windows Unicode BMP
            &u32s(&[12]),                   // its subtable
            &u16s(&[4, 32, 0, 4, 4, 1, 0]), // format 4, length, language, 2 segments
            &u16s(&[0x41, 0xFFFF, 0]),      // segment ends, pad
            &u16s(&[0x41, 0xFFFF]),         // segment starts
            &i16s(&[1 - 0x41, 1]),          // 'A' to glyph 1
            &u16s(&[0, 0]),
        ]
        .concat();
        // A rectangle, clockwise from the bottom left, coordinates as 16-bit deltas.
        let glyf = [
            &i16s(&[1, 50, 0, 450, 700])[..], // one contour, bounding box
            &u16s(&[3, 0]),                   // last point, no instructions
            &[1, 1, 1, 1],                    // all on the curve
            &i16s(&[50, 0, 400, 0]),
            &i16s(&[0, 700, 0, -700]),
            &[0, 0],
        ]
        .concat();
        let loca = u16s(&[0, 0, 18]); // glyph 0 is empty, glyph 1 is 36 bytes
        // Ascender 13, descender -3, widest 11, caret upright, max before 13, min after -3.
        let line_metrics = [13, 0xFD, 11, 1, 0, 0, 0, 0, 13, 0xFD, 0, 0];
        let eblc = [
            &u32s(&[0x0002_0000, 1])[..], // version, one strike
            &u32s(&[56, 24, 1, 0]),       // index array offset and size, one subtable, color
            &line_metrics,
            &line_metrics,
            &u16s(&[1, 1]),  // glyphs 1 to 1
            &[16, 16, 1, 1], // 16 px, 1 bit, horizontal
            &u16s(&[1, 1]),  // the index array: glyph 1, its subtable 8 bytes on
            &u32s(&[8]),
            &u16s(&[1, 1]),    // index format 1, image format 1
            &u32s(&[4, 0, 7]), // images from EBDT offset 4, glyph 1 spans 0..7
        ]
        .concat();
        // Small metrics (2 rows of 2 pixels, bearing 0 and 2, advance 11), a byte per row.
        let ebdt = [&u32s(&[0x0002_0000])[..], &[2, 2, 0, 2, 11, 0xC0, 0xC0]].concat();

        let tables = [
            (b"EBDT", ebdt),
            (b"EBLC", eblc),
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        let directory = 12 + 16 * tables.len();
        let mut font = [&u32s(&[0x0001_0000])[..], &u16s(&[9, 128, 3, 16])].concat();
        let mut data = Vec::new();
        for (tag, table) in &tables {
            let offset = u32::try_from(directory + data.len()).unwrap();
            let length = u32::try_from(table.len()).unwrap();
            font.extend_from_slice(*tag);
            font.extend(u32s(&[0, offset, length])); // FreeType does not check the checksum
            data.extend_from_slice(table);
            data.resize(data.len().next_multiple_of(4), 0);
        }
        font.extend(data);
        font
    }

    /// The draw takes a glyph's outline even where the face has a bitmap strike, so
    /// the measure must too. Measured from the strike, the pen moved by the strike's
    /// width while the ink drawn was the outline's.
    /// FreeType stores a bitmap with a negative pitch bottom up, buffer at its last
    /// row. Read top down from buffer, its rows came from the memory before it.
    #[test]
    fn coverage_copies_top_down_for_either_pitch_sign() {
        // Three rows of three bytes, four bytes apart, and a spare row of slack.
        let down = [1, 1, 1, 0, 2, 2, 2, 0, 3, 3, 3, 0, 0, 0, 0, 0];
        // The same rows bottom up, after two rows of something else.
        let up = [9, 9, 9, 9, 9, 9, 9, 9, 3, 3, 3, 0, 2, 2, 2, 0, 1, 1, 1, 0];
        let expected = vec![1, 1, 1, 2, 2, 2, 3, 3, 3];
        assert_eq!(
            copy_coverage(&FtBitmap::over(3, 3, 4, down.as_ptr())),
            (3, 3, expected.clone())
        );
        assert_eq!(
            copy_coverage(&FtBitmap::over(3, 3, -4, up[8..].as_ptr())),
            (3, 3, expected)
        );
        // No buffer is no bytes and no size, so a consumer indexing by the size
        // cannot run past the copy.
        assert_eq!(
            copy_coverage(&FtBitmap::over(3, 3, 4, ptr::null())),
            (0, 0, Vec::new())
        );
        assert_eq!(
            copy_coverage(&FtBitmap::over(3, 5, 4, down.as_ptr())),
            (0, 0, Vec::new()),
            "a row wider than the pitch is no bitmap FreeType makes"
        );
    }

    #[test]
    fn a_bitmap_strike_does_not_change_the_measured_advance() {
        let dir = TestDir::new("strike-font");
        let path = dir.join("strike.ttf");
        std::fs::write(&path, font_with_a_bitmap_strike()).unwrap();
        let face = Face::from_path_index(&path, 0).expect("the font opens");
        assert!(face.select_color_strike().is_none(), "the strike is 1-bit");
        face.set_pixel_size(16).unwrap();
        assert!(face.rasterize('A').rows > 0, "'A' draws from its outline");
        assert_eq!(
            face.advance('A'),
            8.0,
            "the outline's advance, not the strike's 11"
        );
    }

    fn open() -> Face {
        Face::open_default(16).expect("a default font should be available")
    }

    #[test]
    fn rasterizes_a_visible_glyph() {
        let face = open();
        let g = face.rasterize('A');
        assert!(g.rows > 0 && g.width > 0, "A should have ink");
        assert_eq!(g.coverage.len(), g.rows * g.width);
        assert!(
            g.coverage.iter().any(|&c| c > 0),
            "A should have inked pixels"
        );
        assert!(face.advance('A') > 0.0);
    }

    #[test]
    fn rasterize_is_deterministic() {
        let face = open();
        // A fixed-size face renders a glyph identically every time, which is what
        // lets the GPU atlas rasterize each glyph exactly once and reuse it.
        let a = face.rasterize('g');
        let b = face.rasterize('g');
        assert_eq!(a.left, b.left);
        assert_eq!(a.top, b.top);
        assert_eq!(a.width, b.width);
        assert_eq!(a.rows, b.rows);
        assert_eq!(a.coverage, b.coverage);
    }

    #[test]
    fn advance_is_cached_and_matches_the_uncached_measure() {
        let face = open();
        // A repeat lookup must return the same width and populate exactly one entry.
        let direct = face.measure_advance('M');
        let first = face.advance('M');
        let second = face.advance('M');
        assert_eq!(first, direct, "cached advance matches the raw measure");
        assert_eq!(first, second);
        assert!(first > 0.0);
        assert_eq!(face.advances.borrow().len(), 1, "one cached character");
    }

    #[test]
    fn a_tab_is_four_spaces_wide_and_draws_nothing() {
        let fonts = Fonts::new(&[16]).expect("a default font");
        for face in [fonts.face(16, FontStyle::Regular), fonts.code_face(16)] {
            assert_eq!(face.advance('\t'), 4.0 * face.advance(' '));
            assert!(face.rasterize('\t').coverage.is_empty());
        }
    }

    #[test]
    fn a_full_advance_cache_starts_over() {
        let face = open();
        let wide = face.advance('M');
        *face.advances.borrow_mut() = ('\u{10000}'..)
            .take(MAX_CACHED)
            .map(|ch| (ch, 0.0))
            .collect();
        assert_eq!(face.advance('M'), wide, "measured again");
        assert_eq!(face.advances.borrow().len(), 1, "the rest is forgotten");
    }

    #[test]
    fn space_is_blank_but_advances() {
        let face = open();
        let g = face.rasterize(' ');
        assert_eq!(g.rows, 0);
        assert!(g.coverage.is_empty());
        assert!(face.advance(' ') > 0.0, "space still advances the pen");
    }

    #[test]
    fn render_metrics_never_overlap_lines() {
        // FreeType can report a baseline-to-baseline height a pixel under the
        // rounded ink height (it rounds ascender up and descender down apart from
        // the height). The render metrics clamp so a line box always covers its
        // own ink, whatever the raw font reports.
        let m = open().metrics();
        assert!(m.line_height >= m.ascent + m.descent);
    }

    #[test]
    fn metrics_are_positive_and_consistent() {
        let m = open().metrics();
        assert!(m.ascent > 0 && m.descent > 0);
        assert!(m.line_height >= m.ascent + m.descent);
    }

    #[test]
    fn fonts_scale_metrics_with_size() {
        let fonts = Fonts::new(&[16, 32]).expect("a default font");
        let small = fonts.metrics(16);
        let large = fonts.metrics(32);
        assert!(large.line_height > small.line_height, "32px is taller");
    }

    #[test]
    fn line_height_scale_grows_the_box_and_keeps_glyph_metrics() {
        let base = Fonts::new(&[14]).expect("a default font").metrics(14);
        // A scale well above any 14px font's own line height forces the box to
        // the scaled target; 3.0 gives 42px, past ascent + descent.
        let big = Fonts::with_config(&FontConfig::default(), &[14], 3.0)
            .expect("a default font")
            .metrics(14);
        assert_eq!(big.ascent, base.ascent, "ascent stays the glyph metric");
        assert_eq!(big.descent, base.descent, "descent stays the glyph metric");
        assert_eq!(big.line_height, 42, "line box is round(3.0 * 14)");
        assert!(
            big.line_height > big.ascent + big.descent,
            "the surplus is leading below the line"
        );
    }

    #[test]
    fn line_height_scale_floors_at_the_font_line_height() {
        // A scale too small to matter leaves the font's own line height, so
        // lines never overlap.
        let base = Fonts::new(&[14]).expect("a default font").metrics(14);
        let tiny = Fonts::with_config(&FontConfig::default(), &[14], 0.1)
            .expect("a default font")
            .metrics(14);
        assert_eq!(tiny.line_height, base.line_height);
    }

    #[test]
    fn fonts_fall_back_for_an_unopened_size() {
        let fonts = Fonts::new(&[16]).expect("a default font");
        // An unrequested size resolves to the only opened face, not a panic.
        assert_eq!(fonts.metrics(99).line_height, fonts.metrics(16).line_height);
    }

    #[test]
    fn face_resolves_every_style_without_panicking() {
        let fonts = Fonts::new(&[16, 32]).expect("a default font");
        // Every (size, style) pair resolves to a usable face: a present variant,
        // or the regular face when the family lacks it, or the fallback size.
        for &size in &[16, 32, 99] {
            for style in [
                FontStyle::Regular,
                FontStyle::Bold,
                FontStyle::Italic,
                FontStyle::BoldItalic,
            ] {
                assert!(
                    fonts.face(size, style).advance('m') > 0.0,
                    "{style:?} at {size}px advances"
                );
            }
        }
    }

    #[test]
    fn fonts_reject_an_empty_size_set() {
        assert!(Fonts::new(&[]).is_err());
        assert!(Fonts::new(&[0]).is_err());
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| (*name).to_string()).collect()
    }

    /// The default config with its text families replaced.
    fn config_of(families: &[&str]) -> FontConfig {
        FontConfig {
            families: names(families),
            ..FontConfig::default()
        }
    }

    fn resolved(config: &FontConfig) -> (FontSelection, Vec<Unmet>) {
        FontSelection::resolve(config, 1.0).expect("a machine with fonts")
    }

    fn file_of(name: &str) -> FontFile {
        fontconfig::font_for_family(name, FontStyle::Regular).expect("the alias resolves")
    }

    #[test]
    fn a_candidate_nobody_has_installed_falls_through_to_the_next() {
        let (selection, unmet) = resolved(&config_of(&["NoSuchFamilyAtAll", "monospace"]));
        assert_eq!(selection.prose.regular, file_of("monospace"));
        assert_eq!(unmet, [], "one of the names was found");
        Fonts::with_config(&config_of(&["NoSuchFamilyAtAll", "monospace"]), &[16], 1.0)
            .expect("the face fontconfig named opens");
    }

    #[test]
    fn the_first_installed_candidate_wins() {
        let (sans, mono) = (file_of("sans-serif"), file_of("monospace"));
        assert_ne!(sans, mono, "the test needs two fonts");
        let first = |list: &[&str]| resolved(&config_of(list)).0.prose.regular;
        assert_eq!(first(&["sans-serif", "monospace"]), sans);
        assert_eq!(first(&["monospace", "sans-serif"]), mono);
    }

    #[test]
    fn a_role_with_nothing_installed_takes_its_generic_and_says_so() {
        // A color font of strikes alone is installed and opens at one size only.
        let missing = names(&["NoSuchFamilyAtAll", "Noto Color Emoji"]);
        let missing_ui = names(&["NoSuchInterfaceFont"]);
        let (selection, unmet) = resolved(&FontConfig {
            families: missing.clone(),
            ui: missing_ui.clone(),
            code: missing.clone(),
            fallback: missing.clone(),
            emoji: FontConfig::default().emoji,
        });
        assert_eq!(selection.prose.regular, file_of("sans-serif"));
        assert_eq!(selection.ui.regular, file_of("sans-serif"));
        assert_eq!(selection.code, Some(file_of("monospace")));
        assert_eq!(selection.fallback, [], "a pinned font may be missing");
        for size in [13, 16, 72] {
            let sizes = FontSizes {
                text: vec![size],
                ui: vec![size],
            };
            Fonts::open(selection.clone(), &sizes).expect("fonts open at any size");
        }
        let generics: Vec<_> = unmet.iter().filter_map(|role| role.stand_in).collect();
        assert_eq!(generics, ["sans-serif", "sans-serif", "monospace"]);
        let asked: Vec<_> = unmet.iter().map(|role| &role.names).collect();
        assert_eq!(asked, [&missing, &missing_ui, &missing]);
        assert!(unmet[0].to_string().contains("NoSuchFamilyAtAll"));
    }

    #[test]
    fn a_font_with_no_strikes_is_passed_over_for_emoji() {
        let (selection, unmet) = resolved(&FontConfig {
            emoji: names(&["sans-serif", "emoji", "Noto Color Emoji"]),
            ..FontConfig::default()
        });
        assert_eq!(unmet, []);
        assert_ne!(selection.emoji, Some(file_of("sans-serif")));
        let fonts = Fonts::open(
            selection,
            &FontSizes {
                text: vec![16],
                ui: vec![16],
            },
        )
        .expect("fonts open");
        for face in [
            fonts.face(16, FontStyle::Regular),
            fonts.ui_face(16, FontStyle::Bold),
        ] {
            assert!(face.rasterize_cluster("😀").is_some());
        }
    }

    #[test]
    fn code_shares_the_text_face_when_both_name_one_font() {
        let (selection, _) = resolved(&config_of(&["monospace"]));
        assert_eq!(selection.code, None);
        let fonts = Fonts::with_config(&config_of(&["monospace"]), &[16], 1.0).expect("fonts open");
        assert!(std::ptr::eq(
            fonts.code_face(16),
            fonts.face(16, FontStyle::Regular)
        ));
    }

    #[test]
    fn the_interface_draws_in_its_own_family_at_its_own_sizes() {
        let config = FontConfig {
            families: names(&["monospace"]),
            ui: names(&["sans-serif"]),
            ..FontConfig::default()
        };
        let (selection, _) = resolved(&config);
        let sizes = FontSizes {
            text: vec![20],
            ui: vec![12, 14],
        };
        let fonts = Fonts::open(selection.clone(), &sizes).expect("fonts open");
        let mono = fonts.face(20, FontStyle::Regular);
        assert_eq!(mono.advance('i'), mono.advance('W'));
        let ui = fonts.ui_face(12, FontStyle::Regular);
        assert_ne!(ui.advance('i'), ui.advance('W'));
        assert!(ui.advance('W') < fonts.ui_face(14, FontStyle::Regular).advance('W'));
        assert!(fonts.ui_metrics(12).line_height < fonts.ui_metrics(14).line_height);
        // A size only the text was opened at draws at the interface's first.
        assert!(std::ptr::eq(fonts.ui_face(20, FontStyle::Regular), ui));

        // A layout worker opens none, and still gets a face.
        let text_only = FontSizes {
            text: vec![20],
            ui: Vec::new(),
        };
        let fonts = Fonts::open(selection.clone(), &text_only).expect("fonts open");
        assert!(fonts.ui_face(12, FontStyle::Regular).advance('W') > 0.0);
        let none = FontSizes {
            text: vec![0],
            ui: vec![12],
        };
        assert!(Fonts::open(selection, &none).is_err(), "text needs a size");
    }

    #[test]
    fn a_style_substituted_from_another_family_is_refused() {
        let selected = vec!["Body Face".to_string(), "Localized Body Face".to_string()];
        let expected = FontFile {
            path: "/same-family.ttf".into(),
            index: 0,
        };
        let same_family = fontconfig::FamilyMatch {
            file: expected.clone(),
            families: vec!["localized body face".to_string()],
            outline: true,
        };
        assert_eq!(style_file_in_family(same_family, &selected), Some(expected));

        let foreign = fontconfig::FamilyMatch {
            file: FontFile {
                path: "/foreign-family.ttf".into(),
                index: 0,
            },
            families: vec!["Foreign Face".to_string()],
            outline: true,
        };
        assert_eq!(style_file_in_family(foreign, &selected), None);
    }

    #[test]
    fn each_style_draws_from_its_own_cut_or_the_regular_face() {
        // A style with its own file must draw from it, or bold text would quietly render
        // at the regular weight.
        let (selection, _) = resolved(&FontConfig::default());
        let family = selection.prose.clone();
        let fonts = Fonts::open(
            selection,
            &FontSizes {
                text: vec![16],
                ui: vec![16],
            },
        )
        .expect("fonts open");
        for (style, file) in [
            (FontStyle::Bold, &family.bold),
            (FontStyle::Italic, &family.italic),
            (FontStyle::BoldItalic, &family.bold_italic),
        ] {
            assert_ne!(file.as_ref(), Some(&family.regular));
            for (drawn, regular) in [
                (fonts.face(16, style), fonts.face(16, FontStyle::Regular)),
                (
                    fonts.ui_face(16, style),
                    fonts.ui_face(16, FontStyle::Regular),
                ),
            ] {
                assert_eq!(std::ptr::eq(drawn, regular), file.is_none(), "{style:?}");
            }
        }
    }

    #[test]
    fn code_face_resolves_for_every_size_without_panicking() {
        let fonts = Fonts::new(&[16, 32]).expect("a default font");
        // The code face is usable at opened and unopened sizes: a distinct code
        // family if installed, else the prose regular face. Never panics.
        for &size in &[16, 32, 99] {
            assert!(
                fonts.code_face(size).advance('m') > 0.0,
                "code face at {size}px advances"
            );
        }
    }

    #[test]
    fn faces_route_emoji_clusters_and_keep_ascii_on_the_char_path() {
        let fonts = Fonts::new(&[32]).expect("a default font");
        let face = fonts.face(32, FontStyle::Regular);
        let advance = face.cluster_advance("😀");
        assert!(advance > 0.0);
        assert_eq!(
            face.rasterize_cluster("😀").map(|g| g.advance),
            Some(advance),
            "draw and measure route identically"
        );
        assert!(
            face.rasterize_cluster("a").is_none(),
            "ASCII never routes to the emoji path"
        );
        assert_eq!(
            face.cluster_advance("a"),
            face.advance('a'),
            "a simple cluster measures exactly like its character"
        );
    }

    #[test]
    fn an_icon_draws_from_the_symbol_font_pinned_for_it() {
        // The Nerd Font git-branch icon, at a private-use code point other fonts fill
        // with something else.
        const BRANCH: char = '\u{F418}';
        let installed = ["Symbols Nerd Font", "Symbols Nerd Font Mono"]
            .iter()
            .any(|name| fontconfig::font_for_family(name, FontStyle::Regular).is_some());
        if !installed {
            eprintln!("bnknotes: no symbol font for the icons; skipping");
            return;
        }
        let fonts = Fonts::new(&[16]).expect("a default font");
        let (size, style) = (16, FontStyle::Regular);
        for key in [FaceKey::Prose { size, style }, FaceKey::Ui { size, style }] {
            let primary = fonts.face_for(key);
            // A glyph the primary owns never walks the fallback chain.
            assert!(std::ptr::eq(&*fonts.glyph_face(key, 'A'), primary));
            let drawn = fonts.glyph_face(key, BRANCH);
            let pinned = primary.fallback.iter().any(|f| std::ptr::eq(&**f, &*drawn));
            assert!(pinned, "{key:?}");
            assert!(drawn.rasterize(BRANCH).coverage.iter().any(|&c| c > 0));
        }
    }

    #[test]
    fn glyph_face_falls_back_for_a_rightwards_arrow() {
        // U+2192 (→) turns up in ordinary notes, and many text families lack it.
        const ARROW: char = '→';
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let primary = fonts.face_for(key);
        let resolved = fonts.glyph_face(key, ARROW);
        if !primary.has_scalar(ARROW) && resolved.has_scalar(ARROW) {
            let g = resolved.rasterize(ARROW);
            assert!(
                g.coverage.iter().any(|&c| c > 0),
                "the arrow should ink from a fallback face"
            );
        }
    }

    #[test]
    fn a_fallback_scalar_advances_by_the_face_that_draws_it() {
        // The invariant the whole fallback path rests on: the pen moves by the width
        // of the glyph that was inked. Measured on the primary instead, the ink comes
        // from a 1em arrow while the pen steps a narrow .notdef box, and the arrow
        // runs into whatever follows it.
        const ARROW: char = '→';
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let primary = fonts.face_for(key);
        let drawn = fonts.glyph_face(key, ARROW);
        if std::ptr::eq(primary, &*drawn) {
            return; // No symbols fallback on this machine: nothing to check.
        }
        assert_eq!(
            primary.advance(ARROW),
            drawn.load_advance(ARROW),
            "the pen should advance by the drawing face's own advance"
        );
    }

    #[test]
    fn a_scalar_the_primary_owns_is_measured_by_the_primary() {
        // The fallback chain must not touch the common path: an ASCII letter resolves
        // to the primary and measures there, chain or no chain.
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let primary = fonts.face_for(key);
        assert!(std::ptr::eq(&*fonts.glyph_face(key, 'a'), primary));
        assert_eq!(primary.advance('a'), primary.load_advance('a'));
    }

    /// The sort walks every installed font, and each layout worker opens its own Fonts.
    #[test]
    fn the_system_fallback_sorts_only_for_a_character_no_configured_face_has() {
        let fonts = Fonts::new(&[16]).expect("a default font");
        let face = fonts.face(16, FontStyle::Regular);
        let system = face.system.as_ref().expect("a system fallback");
        for ch in ' '..='~' {
            face.advance(ch);
        }
        assert!(system.fonts.get().is_none(), "ASCII needs no sort");
        // An unassigned code point, which no font has.
        face.advance('\u{0378}');
        assert!(system.fonts.get().is_some());
    }

    #[test]
    fn a_character_no_configured_face_has_draws_from_a_font_fontconfig_finds() {
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let primary = fonts.face_for(key);
        let Some(system) =
            fontconfig::FallbackFonts::for_family(fonts.selection().prose.fallback_name())
        else {
            eprintln!("bnknotes: fontconfig cannot sort; skipping the system fallback test");
            return;
        };
        let configured =
            |ch: char| primary.has_scalar(ch) || primary.fallback.iter().any(|f| f.has_scalar(ch));
        let Some(ch) = fontconfig::TEST_SCRIPTS
            .chars()
            .find(|&ch| !configured(ch) && system.covering(ch).is_some())
        else {
            eprintln!("bnknotes: no test script lacks a configured font; skipping");
            return;
        };

        let drawn = fonts.glyph_face(key, ch);
        assert!(
            drawn.has_scalar(ch),
            "U+{:04X} draws a real glyph, not the .notdef box",
            ch as u32
        );
        assert!(!std::ptr::eq(&*drawn, primary));
        assert_eq!(
            primary.advance(ch),
            drawn.load_advance(ch),
            "measured as drawn"
        );
        // A second Fonts, as a layout worker opens, routes it the same way.
        let other = Fonts::new(&[16]).expect("a default font");
        assert_eq!(other.face_for(key).advance(ch), primary.advance(ch));
    }

    #[test]
    fn a_scalar_no_face_has_still_measures_the_notdef_box_it_draws() {
        // A private-use scalar nothing covers: resolution comes back to the primary,
        // so the tofu box it draws is the width the pen steps. Skipped on a machine
        // whose symbols fallback happens to map it.
        const UNMAPPED: char = '\u{E000}';
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let primary = fonts.face_for(key);
        if fonts.glyph_face(key, UNMAPPED).has_scalar(UNMAPPED) {
            return;
        }
        assert!(std::ptr::eq(&*fonts.glyph_face(key, UNMAPPED), primary));
        assert_eq!(primary.advance(UNMAPPED), primary.load_advance(UNMAPPED));
    }

    #[test]
    fn a_run_measures_as_the_sum_of_the_glyphs_it_draws() {
        // What the collision looked like from the layout's side: `text_advance` over a
        // run holding a fallback scalar has to account for that glyph's real width, or
        // every glyph after it is placed too far left.
        const ARROW: char = '→';
        let fonts = Fonts::new(&[16]).expect("a default font");
        let key = FaceKey::Prose {
            size: 16,
            style: FontStyle::Regular,
        };
        let face = fonts.face_for(key);
        if std::ptr::eq(&*fonts.glyph_face(key, ARROW), face) {
            return; // No symbols fallback on this machine.
        }
        let with = crate::platform::shape::text_advance(face, "a→b");
        let without = crate::platform::shape::text_advance(face, "ab");
        assert_eq!(
            with - without,
            face.advance(ARROW),
            "the run should grow by exactly the arrow's own advance"
        );
        // And the arrow is genuinely wider than the box the primary would have
        // stepped, which is the drift this guards.
        assert!(face.advance(ARROW) > face.load_advance(ARROW));
    }
}
