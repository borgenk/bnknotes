//! The color emoji font: a bitmap-strike (CBDT) FreeType face plus a HarfBuzz
//! shaper over it. It turns a grapheme cluster (a ZWJ family, a flag, a skin
//! tone, a keycap) into a single ligature glyph, decodes that glyph's color
//! strike, and scales it to the surrounding text size, caching the result per
//! (cluster, size). Sits above the FFI layer in `freetype.rs` (whose faces and
//! glyph-slot mirror it reads) and the pure pixel math in `pixel.rs`.

use core::ffi::c_uint;
use core::ptr::NonNull;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::platform::fontconfig::FontFile;
use crate::platform::freetype::{
    FT_LOAD_COLOR, FT_LOAD_RENDER, FT_Load_Glyph, FT_PIXEL_MODE_BGRA, Face, FtBitmap, remember,
};
use crate::platform::grapheme;
use crate::platform::pixel::{premultiplied_over, resample_argb, straight_from_premultiplied};
use crate::platform::shape::Shaper;

/// Whether a grapheme cluster should render as color emoji. `mono_has` reports
/// whether the text face can draw a character itself, so symbols the text font
/// covers (dagger, copyright, box drawing) stay text.
///
/// The rules, in order:
/// - a text-presentation selector (U+FE0E) anywhere forces the text path;
/// - a single scalar goes color only when it is `Extended_Pictographic` *and*
///   the text face has no glyph for it (a smiley, not a copyright sign);
/// - a multi-scalar cluster goes color when it carries an emoji-presentation
///   selector (U+FE0F) or keycap (U+20E3), starts pictographic (ZWJ sequences,
///   skin tones), or starts with a regional indicator (flags). Anything else
///   (plain combining marks) is ordinary text.
pub(crate) fn wants_emoji(cluster: &str, mono_has: impl Fn(char) -> bool) -> bool {
    let mut chars = cluster.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if cluster.contains('\u{FE0E}') {
        return false;
    }
    if chars.next().is_none() {
        return grapheme::is_extended_pictographic(first) && !mono_has(first);
    }
    cluster.contains('\u{FE0F}')
        || cluster.contains('\u{20E3}')
        || grapheme::is_extended_pictographic(first)
        || matches!(first, '\u{1F1E6}'..='\u{1F1FF}')
}

/// A rasterized emoji cluster at display size: straight (unpremultiplied)
/// `0xAARRGGBB` pixels, row-major, plus the same pen metrics [`crate::platform::freetype::Glyph`] carries.
/// Owned and cached by [`EmojiFont`]; the blitter draws straight out of it.
pub struct ColorGlyph {
    /// Horizontal offset from the pen to the bitmap's left edge.
    pub left: i32,
    /// Vertical offset from the baseline up to the bitmap's top edge.
    pub top: i32,
    pub width: usize,
    pub rows: usize,
    /// Pen advance in pixels.
    pub advance: f32,
    pub argb: Vec<u32>,
}

/// The longest side of a strike and of the canvas a cluster's strikes are composited
/// on. Strikes are a hundred-odd pixels, so only a malformed font reaches it.
const MAX_CANVAS_SIDE: usize = 4096;

/// Whether file is a font this module can draw: one with color strikes. An emoji alias
/// resolves to a text font on a machine with no emoji font.
pub(super) fn has_color_strikes(file: &FontFile) -> bool {
    Face::from_file(file).is_ok_and(|face| face.select_color_strike().is_some())
}

/// A cache of cluster results, keyed by target pixel size then by cluster bytes.
/// Splitting on the size (a cheap `u32` key) lets the inner lookup borrow the
/// cluster `&str` directly (`Box<str>: Borrow<str>`), so a cache *hit* allocates
/// nothing; only a miss boxes the cluster to insert it. `None` records that the
/// font cannot form the cluster, so the miss is not re-shaped every frame.
type ClusterCache<T> = RefCell<HashMap<u32, HashMap<Box<str>, Option<T>>>>;

/// The color emoji font: a bitmap-strike (CBDT) face plus a HarfBuzz shaper
/// over it. The shaper is what turns a multi-scalar cluster (ZWJ family, flag,
/// skin tone, keycap) into the single ligature glyph the font's GSUB table
/// defines; FreeType then decodes that glyph's color strike, and the result is
/// scaled to the text size and cached per (cluster, size).
///
/// Everything degrades gracefully: no installed font, an outline-only emoji
/// font, or a cluster the font cannot form all yield `None`, and the caller
/// falls back to per-character rendering.
pub struct EmojiFont {
    /// Shared with shaper, which keeps it alive for as long as HarfBuzz uses it.
    face: Rc<Face>,
    shaper: Shaper,
    /// The strike's nominal pixel size; glyph bitmaps and shaped positions are
    /// scaled by `target / strike` to land on the text's em square.
    strike: f32,
    /// The measure-only cache, filled by shaping alone (no strike decode), so
    /// layout can measure off-screen emoji without rasterizing them. The GPU
    /// atlas holds the rasterized clusters, so there is no color-glyph cache here.
    advances: ClusterCache<f32>,
}

impl EmojiFont {
    /// Open file, or `None` when it has no color strikes or the shaper cannot bind
    /// to it.
    pub fn open(file: &FontFile) -> Option<Self> {
        let face = Rc::new(Face::from_file(file).ok()?);
        let strike = face.select_color_strike()?;
        let shaper = Shaper::new(Rc::clone(&face))?;
        Some(Self {
            face,
            shaper,
            strike,
            advances: RefCell::new(HashMap::new()),
        })
    }

    /// Pen advance of `cluster` scaled to `target` pixels, or `None` when the
    /// font cannot form the cluster. Cached; filled by shaping only, no bitmap
    /// is decoded.
    pub(crate) fn advance(&self, cluster: &str, target: u32) -> Option<f32> {
        let mut cache = self.advances.borrow_mut();
        let by_cluster = cache.entry(target).or_default();
        // Borrow the cluster to probe: a hit returns without boxing it.
        if let Some(&hit) = by_cluster.get(cluster) {
            return hit;
        }
        let advance = self
            .shaped(cluster)
            .map(|glyphs| glyphs.iter().map(|g| g.x_advance).sum::<f32>() * self.scale(target));
        remember(by_cluster, cluster.into(), advance);
        advance
    }

    /// Shape `cluster` and keep the result only when the font can really form
    /// it: at least one glyph and no `.notdef`. The single success predicate
    /// behind both [`Self::advance`] and [`Self::rasterize`], which is what
    /// keeps measuring and drawing in agreement.
    fn shaped(&self, cluster: &str) -> Option<Vec<crate::platform::shape::ShapedGlyph>> {
        let glyphs = self.shaper.shape(cluster);
        if glyphs.is_empty() || glyphs.iter().any(|g| g.id == 0) {
            return None;
        }
        Some(glyphs)
    }

    /// How much a strike-sized measurement shrinks to land on `target` pixels.
    fn scale(&self, target: u32) -> f32 {
        target as f32 / self.strike
    }

    /// Rasterize `cluster` at `target` pixels: decode each shaped glyph's color
    /// strike, composite them along the pen into one strike-sized image, then
    /// resample once to the target size. Emoji clusters almost always shape to
    /// a single glyph, so the composite loop usually runs once. None means the
    /// font cannot form the cluster, as [`Self::advance`] reported, since both
    /// come from the same shaping. The GPU batcher keeps the atlas placement, so
    /// this runs once per cluster.
    ///
    /// The pipeline stays *premultiplied* (as FreeType decodes it) through
    /// compositing and resampling, and un-premultiplies only the final
    /// display-size pixels. Filtering straight alpha would mix the black of
    /// transparent texels into edge colors and fringe the glyph outline dark.
    pub(crate) fn rasterize(&self, cluster: &str, target: u32) -> Option<ColorGlyph> {
        let shaped = self.shaped(cluster)?;
        let scale = self.scale(target);
        let (placed, pen) = self.place_strikes(&shaped);
        let advance = pen * scale;
        // Shaped with nothing to draw. It keeps the advance it was measured with.
        let inkless = ColorGlyph {
            left: 0,
            top: 0,
            width: 0,
            rows: 0,
            advance,
            argb: Vec::new(),
        };
        let Some(Composited {
            x0,
            top,
            w,
            h,
            argb,
        }) = Self::composite(&placed)
        else {
            return Some(inkless);
        };
        let dst_w = ((w as f32) * scale).round().max(1.0) as i32;
        let dst_h = ((h as f32) * scale).round().max(1.0) as i32;
        let argb: Vec<u32> = resample_argb(&argb, w as u32, h as u32, dst_w, dst_h)
            .into_iter()
            .map(straight_from_premultiplied)
            .collect();
        if argb.is_empty() {
            return Some(inkless);
        }
        Some(ColorGlyph {
            left: (x0 as f32 * scale).round() as i32,
            top: (top as f32 * scale).round() as i32,
            width: dst_w as usize,
            rows: dst_h as usize,
            advance,
            argb,
        })
    }

    /// Decode and place each shaped glyph's color strike in strike space,
    /// returning the placed strikes and the total pen advance (in strike units,
    /// before the display-size scale). A glyph the font cannot decode is skipped
    /// but still advances the pen, so an inkless cluster keeps its width.
    fn place_strikes(&self, shaped: &[crate::platform::shape::ShapedGlyph]) -> (Vec<Placed>, f32) {
        let mut placed = Vec::new();
        let mut pen = 0.0f32;
        for g in shaped {
            if let Some(bitmap) = self.load_strike(g.id) {
                // x/y are the bitmap's left and top edges relative to the pen
                // origin and baseline.
                let x = bitmap
                    .left
                    .saturating_add((pen + g.x_offset).round() as i32);
                let y = bitmap.top.saturating_add(g.y_offset.round() as i32);
                placed.push(Placed { x, y, bitmap });
            }
            pen += g.x_advance;
        }
        (placed, pen)
    }

    /// Composite the placed strikes into one premultiplied, strike-sized canvas.
    /// A single pass over the strikes finds the union box (top-left `x0`/`top`,
    /// size `w` x `h`); a second blends each strike onto the canvas with
    /// premultiplied source-over. None when that box is empty, or longer on a side than
    /// [`MAX_CANVAS_SIDE`], which the font's own offsets can ask for.
    fn composite(placed: &[Placed]) -> Option<Composited> {
        // In i64, where no offset plus a bitmap's side overflows.
        let (mut x0, mut x1, mut top, mut bottom) = (i64::MAX, i64::MIN, i64::MIN, i64::MAX);
        for p in placed {
            let (x, y) = (i64::from(p.x), i64::from(p.y));
            x0 = x0.min(x);
            x1 = x1.max(x + p.bitmap.width as i64);
            top = top.max(y);
            bottom = bottom.min(y - p.bitmap.rows as i64);
        }
        let side = |from: i64, to: i64| {
            let side = usize::try_from(to.checked_sub(from)?).ok()?;
            (1..=MAX_CANVAS_SIDE).contains(&side).then_some(side)
        };
        let (w, h) = (side(x0, x1)?, side(bottom, top)?);
        let mut argb = vec![0u32; w * h];
        for p in placed.iter().filter(|p| p.bitmap.width > 0) {
            let left = usize::try_from(i64::from(p.x) - x0).ok()?;
            let above = usize::try_from(top - i64::from(p.y)).ok()?;
            let rows = p.bitmap.argb.chunks_exact(p.bitmap.width);
            for (row, src) in rows.enumerate() {
                let start = (above + row) * w + left;
                let dst = argb.get_mut(start..start + src.len())?;
                for (dst, &src) in dst.iter_mut().zip(src) {
                    *dst = premultiplied_over(src, *dst);
                }
            }
        }
        Some(Composited {
            x0: i32::try_from(x0).ok()?,
            top: i32::try_from(top).ok()?,
            w,
            h,
            argb,
        })
    }

    /// Decode one glyph's color strike into premultiplied ARGB. `None` for a
    /// load failure or a non-BGRA result (an inkless or malformed glyph).
    fn load_strike(&self, glyph_id: u32) -> Option<StrikeBitmap> {
        // SAFETY: face is valid with a strike selected; FT_LOAD_COLOR decodes
        // the CBDT strike into the face's shared glyph slot, read out below
        // before any later FreeType call.
        let err = unsafe {
            FT_Load_Glyph(
                self.face.ft_face_ptr(),
                glyph_id as c_uint,
                FT_LOAD_RENDER | FT_LOAD_COLOR,
            )
        };
        if err != 0 {
            return None;
        }
        // SAFETY: the load succeeded, so face->glyph points at the populated slot.
        let slot = unsafe { (*self.face.ft_face_ptr()).glyph };
        let slot = NonNull::new(slot)?;
        let slot = unsafe { slot.as_ref() };
        if slot.bitmap.pixel_mode != FT_PIXEL_MODE_BGRA {
            return None;
        }
        let (width, rows, argb) = copy_bgra(&slot.bitmap);
        Some(StrikeBitmap {
            left: slot.bitmap_left,
            top: slot.bitmap_top,
            width,
            rows,
            argb,
        })
    }
}

/// One glyph's decoded color strike in strike space: premultiplied ARGB plus
/// its placement relative to the pen and baseline.
struct StrikeBitmap {
    left: i32,
    top: i32,
    width: usize,
    rows: usize,
    argb: Vec<u32>,
}

/// A decoded strike positioned in strike space: `x`/`y` are the bitmap's left
/// and top edges relative to the pen origin and baseline.
struct Placed {
    x: i32,
    y: i32,
    bitmap: StrikeBitmap,
}

/// A composited, premultiplied, strike-sized canvas: its top-left corner in
/// strike space (`x0`, `top`) and the `w` x `h` `argb` pixels.
struct Composited {
    x0: i32,
    top: i32,
    w: usize,
    h: usize,
    argb: Vec<u32>,
}

/// Copy a BGRA color strike into tightly packed `0xAARRGGBB` pixels, keeping
/// FreeType's premultiplied alpha as-is (a pure byte reorder). Compositing and
/// resampling stay premultiplied; [`straight_from_premultiplied`] converts the
/// final display-size pixels for the straight-alpha blitter. The caller must
/// confirm FT_PIXEL_MODE_BGRA first.
///
/// Returns the width and rows it copied along with the pixels, all zero when
/// FreeType gave no buffer or one past [`MAX_CANVAS_SIDE`], so the size never claims
/// pixels the copy lacks.
fn copy_bgra(bitmap: &FtBitmap) -> (usize, usize, Vec<u32>) {
    let (width, height) = (bitmap.width as usize, bitmap.rows as usize);
    let rows = (width.max(height) <= MAX_CANVAS_SIDE)
        .then(|| bitmap.rows_top_down(4 * width))
        .flatten();
    let Some(rows) = rows else {
        return (0, 0, Vec::new());
    };
    let mut argb = Vec::with_capacity(width * height);
    for row in rows {
        let pixels = row.as_chunks::<4>().0.iter();
        argb.extend(pixels.map(|&[b, g, r, a]| u32::from_be_bytes([a, r, g, b])));
    }
    (width, height, argb)
}

#[cfg(test)]
mod tests {
    use crate::platform::emoji::*;
    use crate::platform::fontconfig::font_for_family;
    use crate::platform::freetype::{FontConfig, FontStyle, MAX_CACHED};

    /// composite indexes a strike's pixels by the size the copy reports, so the two
    /// must agree: no buffer is no pixels and no size. A negative pitch stores the
    /// rows bottom up, buffer at the last, and the copy must not read the memory
    /// before it.
    #[test]
    fn a_strike_copy_reports_the_size_it_copied() {
        // Two rows of two BGRA pixels, twelve bytes apart.
        let top = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0];
        let bottom = [9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0];
        let down = [top, bottom].concat();
        // Bottom up, after a row of something else.
        let up = [[0xEE; 12], bottom, top].concat();
        let pixels = vec![0x0403_0201, 0x0807_0605, 0x0C0B_0A09, 0x100F_0E0D];
        assert_eq!(
            copy_bgra(&FtBitmap::over(2, 2, 12, std::ptr::null())),
            (0, 0, Vec::new())
        );
        assert_eq!(
            copy_bgra(&FtBitmap::over(2, 2, 12, down.as_ptr())),
            (2, 2, pixels.clone())
        );
        assert_eq!(
            copy_bgra(&FtBitmap::over(2, 2, -12, up[12..].as_ptr())),
            (2, 2, pixels)
        );
        let long = vec![0u8; 4 * (MAX_CANVAS_SIDE + 1)];
        let row = |width: usize| {
            let bitmap = FtBitmap::over(1, width as _, 4 * width as i32, long.as_ptr());
            copy_bgra(&bitmap).0
        };
        assert_eq!(row(MAX_CANVAS_SIDE), MAX_CANVAS_SIDE);
        assert_eq!(row(MAX_CANVAS_SIDE + 1), 0, "past the cap");
    }

    fn emoji() -> EmojiFont {
        FontConfig::default()
            .emoji
            .iter()
            .filter_map(|name| font_for_family(name, FontStyle::Regular))
            .find_map(|file| EmojiFont::open(&file))
            .expect("a color emoji font should be installed")
    }

    #[test]
    fn a_text_font_is_no_emoji_font() {
        let text = font_for_family("sans-serif", FontStyle::Regular).expect("a text font");
        assert!(!has_color_strikes(&text));
        assert!(EmojiFont::open(&text).is_none());
    }

    /// A font's offsets place its strikes, so a malformed font can ask for a canvas of
    /// any size at any place.
    #[test]
    fn a_canvas_past_the_cap_is_refused_and_one_at_the_edge_of_i32_is_not() {
        let dot = |x, y| Placed {
            x,
            y,
            bitmap: StrikeBitmap {
                left: 0,
                top: 0,
                width: 1,
                rows: 1,
                argb: vec![0xffff_0000],
            },
        };
        let size = |placed: &[Placed]| EmojiFont::composite(placed).map(|c| (c.w, c.h));
        assert_eq!(size(&[]), None);
        assert_eq!(size(&[dot(0, 0), dot(4095, 0)]), Some((4096, 1)));
        assert_eq!(size(&[dot(0, 0), dot(4096, 0)]), None);
        assert_eq!(size(&[dot(0, i32::MIN), dot(0, i32::MAX)]), None);
        assert_eq!(size(&[dot(i32::MAX, i32::MIN)]), Some((1, 1)));
    }

    /// The shaper keeps the face it shapes with, so the font's other owner can go
    /// first: dropping the face before the shaper used to free the FreeType library
    /// HarfBuzz was still reading.
    #[test]
    fn a_shaper_outlives_the_other_owners_of_its_face() {
        let EmojiFont { face, shaper, .. } = emoji();
        drop(face);
        assert!(!shaper.shape("😀").is_empty(), "the shaper still shapes");
    }

    #[test]
    fn wants_emoji_routes_clusters_correctly() {
        let mono_lacks = |_: char| false;
        let mono_has = |_: char| true;
        // Plain text and combining marks never route to emoji.
        assert!(!wants_emoji("a", mono_lacks));
        assert!(
            !wants_emoji("e\u{301}", mono_lacks),
            "combining mark is text"
        );
        // A lone pictographic scalar goes color only when the text face lacks it.
        assert!(wants_emoji("😀", mono_lacks));
        assert!(!wants_emoji("😀", mono_has), "the text face covers it");
        // Presentation selectors win in both directions.
        assert!(wants_emoji("☺\u{fe0f}", mono_has), "emoji presentation");
        assert!(!wants_emoji("☺\u{fe0e}", mono_lacks), "text presentation");
        // Flags, skin tones, ZWJ sequences, and keycaps are emoji outright.
        assert!(wants_emoji("🇳🇴", mono_has));
        assert!(wants_emoji("👍🏽", mono_has));
        assert!(wants_emoji("👨\u{200d}👩\u{200d}👧", mono_has));
        assert!(wants_emoji("1\u{fe0f}\u{20e3}", mono_has));
    }

    #[test]
    fn emoji_font_measures_and_rasters_a_smiley() {
        let font = emoji();
        let advance = font.advance("😀", 32).expect("the smiley should shape");
        assert!(advance > 0.0);
        let g = font.rasterize("😀", 32).expect("the smiley should raster");
        let (width, rows, glyph_advance) = (g.width, g.rows, g.advance);
        let has_ink = g.argb.iter().any(|&p| p >> 24 != 0);
        assert!(width > 0 && rows > 0, "the smiley has pixels");
        assert!(has_ink, "the smiley has visible ink");
        assert!(
            rows <= 40,
            "scaled to the 32px em square, not the strike ({rows} rows)"
        );
        assert_eq!(glyph_advance, advance, "measure and raster agree");
    }

    #[test]
    fn a_full_cluster_cache_starts_over() {
        let font = emoji();
        let wide = font.advance("😀", 32);
        let full = (0..MAX_CACHED).map(|i| (i.to_string().into(), None));
        font.advances.borrow_mut().insert(32, full.collect());
        assert_eq!(font.advance("😀", 32), wide, "measured again");
        assert_eq!(
            font.advances.borrow()[&32].len(),
            1,
            "the rest is forgotten"
        );
    }

    #[test]
    fn zwj_and_flag_clusters_ligate_to_one_glyph() {
        let font = emoji();
        let single = font.advance("👨", 32).expect("the man emoji shapes");
        let family = font
            .advance("👨\u{200d}👩\u{200d}👧", 32)
            .expect("the family should ligate");
        assert!(
            family < single * 2.0,
            "a family is one ligature, not three glyphs ({family} vs {single})"
        );
        let flag = font.advance("🇳🇴", 32).expect("the flag should ligate");
        assert!(
            flag < single * 2.0,
            "a flag is one glyph, not two letter symbols"
        );
    }

    #[test]
    fn an_unformable_cluster_answers_none() {
        let font = emoji();
        // A letter with a combining mark is no emoji ligature; the emoji font
        // has no glyphs for it and must say so rather than render garbage.
        // (Routing filters this out anyway; the font still answers safely.)
        assert!(font.advance("e\u{301}", 32).is_none());
        assert!(font.rasterize("e\u{301}", 32).is_none());
    }
}
