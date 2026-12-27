use std::borrow::Cow;

use crate::ai::{self, DiffKind, Preview};
use crate::config::{Vault, VaultKind};
use crate::confirm::Confirm;
use crate::find::{self, FindState};
use crate::icon::ChipPx;
use crate::layout::{
    CellLine, Gutter, Layout, TABLE_BORDER, TABLE_CELL_PAD_Y, TableRow, VisualLine, aligned_x,
    cell_line_top, face_key, image_button_rect, is_code_marker, row_max_lines,
};
use crate::markdown::{self, TextSizes};
use crate::menu::{Menu, MenuLayout};
use crate::palette::{self, Palette, PaletteLayout};
use crate::pane::{
    CaretTone, DiffColumns, DiffView, DiskConflict, Hold, Naming, TabView, TreePane,
};
use crate::platform::freetype::{CodeInk, Face, FaceKey, FontSizes, FontStyle, Fonts, Metrics};
use crate::platform::geom::Rect;
use crate::platform::grapheme;
use crate::platform::pixel;
use crate::platform::scroll;
use crate::platform::shape;
use crate::render::display::{self, ClipX, DisplayList, DrawCmd};
use crate::scale::Scale;
use crate::theme::{
    AI_DELETE_BG, AI_ERROR_TEXT, AI_HINT, AI_INSERT_BG, AI_LINE_VPAD, AI_MAX_LINES, AI_PANEL_BG,
    AI_PANEL_BORDER, AI_PANEL_BORDER_W, AI_PANEL_PAD, AI_PANEL_RADIUS, AI_PANEL_TOP,
    AI_PANEL_WIDTH, AI_TEXT, BACKGROUND, CARET_COLOR, CARET_WIDTH, CODE_BG, CODE_COLOR,
    CODE_COMMENT_COLOR, CODE_KEYWORD_COLOR, CODE_MARKER_COLOR, CODE_NUMBER_COLOR, CODE_PAD_X,
    CODE_PAD_Y, CODE_RADIUS, CODE_STRING_COLOR, CONFIRM_BUTTON_BG, CONFIRM_BUTTON_HOVER_BG,
    CONFIRM_GAP, CONFIRM_HINT, CONFIRM_LINE_VPAD, CONFIRM_MARGIN, CONFIRM_MIN_WIDTH, CONFIRM_PAD,
    CONFIRM_SHADE, CONFIRM_TEXT, CONFLICT_BANNER_BG, CONFLICT_BANNER_TEXT, CONFLICT_BUTTON_BG,
    CONFLICT_BUTTON_HOVER_BG, DECOR_TEXT_GAP, DIFF_DELETE_ACCENT, DIFF_DIVIDER, DIFF_DIVIDER_W,
    DIFF_GUTTER_BORDER, DIFF_GUTTER_PAD, DIFF_GUTTER_TEXT, DIFF_HATCH, DIFF_HATCH_PERIOD,
    DIFF_HATCH_STROKE, DIFF_INSERT_ACCENT, DIFF_LINE_DELETE_BG, DIFF_LINE_INSERT_BG, DIFF_LINE_PAD,
    FIND_BG, FIND_ERROR_COLOR, FIND_MATCH_COLOR, FIND_TICK_COLOR, FOREGROUND, HEADING_COLORS,
    IMAGE_BORDER_COLOR, IMAGE_BORDER_THICKNESS, IMAGE_BUTTON_BG, IMAGE_BUTTON_RADIUS,
    IMAGE_VIEW_BG, IMAGE_VIEW_PAD, LINK_COLOR, MARGIN, MARKER_COLOR, MENU_BG, MENU_BORDER,
    MENU_BORDER_W, MENU_ITEM_PAD_X, MENU_RADIUS, MENU_TEXT, PALETTE_BG, PALETTE_BORDER,
    PALETTE_BORDER_W, PALETTE_HINT, PALETTE_MATCH, PALETTE_RADIUS, PALETTE_ROW_PAD_X,
    PALETTE_ROW_RADIUS, PALETTE_SELECTED_BG, PALETTE_TEXT, PANE_STATUS_TEXT, PANEL_SELECTION_COLOR,
    QUOTE_BAR_COLOR, QUOTE_BAR_WIDTH, RAIL_BG, RAIL_GAP, RAIL_HOVER_INK, RAIL_HOVER_LIFT,
    RAIL_INK_DARK, RAIL_INK_LIGHT, RAIL_PAD, RAIL_RADIUS, RAIL_SWELL, RAIL_TEMP_RING, RULE_COLOR,
    RULE_THICKNESS, SCROLL_INK, SCROLL_INSET, SCROLL_MIN_THUMB, SCROLL_NEAR, SCROLL_THIN,
    SCROLL_THUMB_COVER, SCROLL_THUMB_HOVER_COVER, SCROLL_TROUGH_COVER, SCROLL_WIDE,
    SELECTION_COLOR, SELECTION_RADIUS, SPLITTER_COLOR, TAB_ACTIVE_BG, TAB_ACTIVE_TEXT,
    TAB_BUTTON_HOVER_COVER, TAB_BUTTON_HOVER_INK, TAB_BUTTON_RADIUS, TAB_CLOSE_EDGE, TAB_CLOSE_GAP,
    TAB_CLOSE_W, TAB_HOVER_BG, TAB_HOVER_INSET, TAB_HOVER_RADIUS, TAB_INACTIVE_TEXT,
    TAB_LABEL_FADE, TAB_MAX_W, TAB_MIN_W, TAB_NEW_W, TAB_PAD_X, TAB_PINNED_W, TAB_RADIUS,
    TAB_TOP_GAP, TAB_UNSAVED_COLOR, TAB_UNSAVED_DOT, TAB_VPAD, TABLE_BORDER_COLOR, TABLE_HEADER_BG,
    TICK_HEIGHT, TICK_WIDTH, TOP_BAR_BG, TREE_BG, TREE_DRAG_LABEL_OFFSET, TREE_FIELD_BORDER,
    TREE_FIELD_BORDER_W, TREE_FIELD_ERROR_BORDER, TREE_FIELD_NOTE_GAP, TREE_FIELD_NOTE_PAD_X,
    TREE_FIELD_NOTE_PAD_Y, TREE_FOOTER_VPAD, TREE_HOVER_BG, TREE_INDENT, TREE_MARKER_COLOR,
    TREE_MARKER_W, TREE_PAD, TREE_ROW_INSET_Y, TREE_ROW_PAD, TREE_ROW_RADIUS, TREE_TEXT_COLOR,
};

/// The per-frame inputs [`build_display_list`] needs beyond the layout itself:
/// the pane's column, the scroll offset, the live selection and cursor, and
/// whether the caret is on this blink. Bundled so the build signature stays
/// readable and so the perf harness can drive a build without a live surface.
pub(crate) struct PaintParams<'a> {
    /// The pane's column in window pixels. The layout is built at absolute positions
    /// inside it, so the painter culls against this band and hangs its chrome (the
    /// scrollbar, the find bar and its ticks) off these edges rather than off a size.
    pub view: Rect,
    pub scroll_y: i32,
    /// The document's full height, which the scrollbar's thumb and the find tick
    /// strip both scale against. The layout only covers the visible window, so this
    /// comes from the pane's line index.
    pub content_height: i32,
    /// The pane's overlay scrollbar, as lit and as wide as its last tick left it.
    pub scrollbar: &'a scroll::Scrollbar,
    /// The display scale, so the painter's pixel constants (margin, caret, rule,
    /// tick strip) land at the right device size. Identity at [`Scale::ONE`].
    pub scale: Scale,
    /// Device-pixel body font size of the note.
    pub body_size: u32,
    pub selection: Option<(usize, usize)>,
    /// The caret to draw this frame, already reduced to a content-space rectangle by
    /// the caller's caret animation; `None` when the caret is hidden (unfocused,
    /// blinked off, off-window, or an empty pane).
    pub caret: Option<CaretPaint>,
    /// The find bar's paint state while it is open; `None` draws no bar and no
    /// match highlights.
    pub find: Option<FindPaint<'a>>,
    /// The table add-row / add-column strip under the pointer, drawn as a hover
    /// affordance; `None` when the pointer is not over one.
    pub table_hover: Option<crate::layout::TableButton>,
    /// The logical-line start of the heading whose fold chevron the pointer is
    /// over. An open section shows its chevron only here; a folded one shows it
    /// regardless, so this only ever adds a chevron.
    pub fold_hover: Option<usize>,
    /// The inline diff preview's tinted byte ranges, when this pane is rendering a
    /// Ready AI diff over its synthetic document; `None` for a normal pane.
    pub diff: Option<DiffTint<'a>>,
}

/// The byte ranges of an inline diff preview to tint over the synthetic preview
/// document: a green wash behind insertions, a red wash plus a strikethrough behind
/// deletions. The ranges are into the document the layout was built from.
pub(crate) struct DiffTint<'a> {
    pub inserts: &'a [(usize, usize)],
    pub deletes: &'a [(usize, usize)],
}

/// The caret reduced to what the painter draws: its content-space (pre-scroll)
/// rectangle, a corner radius and a tone. A zero radius is the plain caret bar (drawn as a
/// [`DrawCmd::Fill`], the pre-animation appearance); a positive radius is a smear
/// mid-motion (a rounded rectangle). The animation lives on the pane, so the
/// painter holds no caret state.
pub(crate) struct CaretPaint {
    pub rect: Rect,
    pub radius: i32,
    pub tone: CaretTone,
}

/// What the painter needs from an open find bar: the [`FindState`] itself,
/// borrowed for the frame being built, plus the tick-strip tops that come from the
/// caller's line index rather than the find state.
pub(crate) struct FindPaint<'a> {
    /// The open find bar's state (query, matches, current index, mode flags).
    pub state: &'a FindState,
    /// Content-space top of each match's line, from the line index, so the tick
    /// strip places a match that sits outside the painted window correctly.
    pub tick_tops: &'a [i32],
    /// How the bar's caret looks, or None when it is not drawn: only the bar that
    /// holds the keyboard of a focused window has one.
    pub caret: Option<CaretTone>,
    /// The bar's font size, which is the interface's and not the note's.
    pub size: u32,
}

impl FindPaint<'_> {
    /// The replacement text to show, or `None` when the replace row is hidden.
    fn replace(&self) -> Option<&str> {
        self.state.show_replace().then(|| self.state.replacement())
    }

    /// Whether the replace field (rather than the query) holds the keyboard.
    fn focus_replace(&self) -> bool {
        self.state.focus() == find::Field::Replace
    }
}

/// A [`DrawCmd::Text`] for `text` from `x` along `baseline` in `face`/`color`,
/// where `end` is the pen x after the run (its drawn width). The damage bounds are
/// the run's box padded for glyph ink that overhangs the advance, so a diff or a
/// clip never shears a glyph's edge.
pub(crate) fn text_cmd(
    face: FaceKey,
    x: i32,
    baseline: i32,
    end: i32,
    color: u32,
    text: String,
    m: Metrics,
) -> DrawCmd {
    let size = face.size();
    let pad_x = (size as i32 / 2).max(2);
    let pad_y = (size as i32 / 4).max(1);
    let bounds = Rect {
        x: x - pad_x,
        y: baseline - m.ascent - pad_y,
        w: (end - x).max(0) + 2 * pad_x,
        h: m.ascent + m.descent + 2 * pad_y,
    };
    DrawCmd::Text {
        bounds,
        x,
        baseline,
        face,
        color,
        text,
        clip_x: None,
    }
}

/// Cut a text command hard at the edges of the window x-range `[left, right)`.
fn clip_text_x(cmd: DrawCmd, left: i32, right: i32) -> DrawCmd {
    clip_text(cmd, ClipX::hard(left, right))
}

/// Scissor a text command to `clip`: each glyph is clipped there at draw time, and the
/// damage bounds tighten to the same range so a repaint stays inside it. A non-text
/// command passes through.
fn clip_text(mut cmd: DrawCmd, clip: ClipX) -> DrawCmd {
    if let DrawCmd::Text { clip_x, bounds, .. } = &mut cmd {
        *clip_x = Some(clip);
        let x0 = bounds.x.max(clip.left);
        let x1 = (bounds.x + bounds.w).min(clip.right);
        bounds.x = x0;
        bounds.w = (x1 - x0).max(0);
    }
    cmd
}

/// The clip of a label spanning `[x, end)` that shows only between `left` and `right`.
/// It fades out over `fade` pixels at an edge it is cut at. The fade takes at most half
/// of what shows, so the start of a short label stays readable.
fn label_clip(x: i32, end: i32, left: i32, right: i32, fade: i32) -> ClipX {
    let shown = (end.min(right) - x.max(left)).max(0);
    let fade = u16::try_from(fade.min(shown / 2)).unwrap_or(0);
    ClipX {
        left,
        right,
        fade_left: if x < left { fade } else { 0 },
        fade_right: if end > right { fade } else { 0 },
    }
}

/// Which corners of a highlight row round: the ones on the outline of the shape
/// the stacked rows make. A neighbor above or below counts when it shares an edge
/// with the row, and against one a corner rounds only where the row reaches past
/// it by at least the radius, so rows that line up, or nearly do, join square.
fn highlight_corners(
    row: Rect,
    above: Option<Rect>,
    below: Option<Rect>,
    radius: i32,
) -> display::RoundedCorners {
    let overlaps = |n: &Rect| n.x < row.x + row.w && row.x < n.x + n.w;
    let above = above.filter(|a| a.y + a.h == row.y && overlaps(a));
    let below = below.filter(|b| row.y + row.h == b.y && overlaps(b));
    let left_out = |n: Option<Rect>| n.is_none_or(|n| n.x - row.x >= radius);
    let right_out = |n: Option<Rect>| n.is_none_or(|n| row.x + row.w - (n.x + n.w) >= radius);
    display::RoundedCorners {
        top_left: left_out(above),
        top_right: right_out(above),
        bottom_left: left_out(below),
        bottom_right: right_out(below),
    }
}

/// The inside corners where two stacked highlight rows join, as fillet squares and
/// the corner each fills. On each side where one row reaches past the other by at
/// least the radius, a square sits in the corner outside both rows, the same rule
/// that rounds the outer corner on that side. Rows that do not share an edge make
/// none.
fn highlight_fillets(
    upper: Rect,
    lower: Rect,
    radius: i32,
) -> [Option<(Rect, display::Corner)>; 2] {
    let joined =
        upper.y + upper.h == lower.y && upper.x < lower.x + lower.w && lower.x < upper.x + upper.w;
    if !joined || radius <= 0 {
        return [None, None];
    }
    let y = lower.y;
    let square = |x: i32, y: i32| Rect {
        x,
        y,
        w: radius,
        h: radius,
    };
    let left = if upper.x - lower.x >= radius {
        Some((
            square(upper.x - radius, y - radius),
            display::Corner::BottomRight,
        ))
    } else if lower.x - upper.x >= radius {
        Some((square(lower.x - radius, y), display::Corner::TopRight))
    } else {
        None
    };
    let (upper_right, lower_right) = (upper.x + upper.w, lower.x + lower.w);
    let right = if lower_right - upper_right >= radius {
        Some((square(upper_right, y - radius), display::Corner::BottomLeft))
    } else if upper_right - lower_right >= radius {
        Some((square(lower_right, y), display::Corner::TopLeft))
    } else {
        None
    };
    [left, right]
}

/// The color for a code-block token's class (see [`crate::syntax`]); plain code
/// keeps the body [`CODE_COLOR`].
fn code_token_color(token: markdown::CodeToken) -> u32 {
    match token {
        markdown::CodeToken::Plain => CODE_COLOR,
        markdown::CodeToken::Keyword => CODE_KEYWORD_COLOR,
        markdown::CodeToken::Str => CODE_STRING_COLOR,
        markdown::CodeToken::Comment => CODE_COMMENT_COLOR,
        markdown::CodeToken::Number => CODE_NUMBER_COLOR,
    }
}

/// The painter's view of an open find bar, or None when it is closed. tick_tops
/// comes from the caller's line index, so the tick strip does not depend on which
/// lines the windowed layout currently holds. caret is how the bar's caret looks
/// this frame.
pub(crate) fn build_find_paint<'a>(
    find: &'a FindState,
    tick_tops: &'a [i32],
    caret: Option<CaretTone>,
    size: u32,
) -> Option<FindPaint<'a>> {
    find.is_open().then_some(FindPaint {
        state: find,
        tick_tops,
        caret,
        size,
    })
}

/// The three rectangles an overlay scrollbar owns in a scrollable column `view`: the
/// lane its thumb travels down, the band a press grabs it in, and the zone whose
/// pointer wakes it into a full slider. Shared by the painter and the pointer
/// hit-testing so the bar is grabbable exactly where it is drawn.
///
/// ```text
///                      view's right edge ─┐
///     │        zone            │  grab  │ │
///     │                        │ track  │ │
///     ├────────────────────────┼────────┤ │
///     │  ....................  │  ███   │ │  ← thumb, right-aligned in the track
/// ```
pub(crate) struct ScrollLane {
    /// The thumb's lane: the full scrollable height of the column, inset from its
    /// right edge.
    pub track: Rect,
    /// Where a press takes the bar: the lane plus the inset out to the column's edge,
    /// so a click at the very edge of a maximized window still lands on it.
    pub grab: Rect,
    /// Where the pointer expands the bar: the lane plus a margin of slack to its left.
    pub zone: Rect,
}

/// Split the right edge of a scrollable column `view` into the scrollbar's lane, its
/// grab band, and its proximity zone.
pub(crate) fn scroll_lane(view: Rect, scale: Scale) -> ScrollLane {
    let wide = scale.px(SCROLL_WIDE);
    let inset = scale.px(SCROLL_INSET);
    let right = view.x + view.w;
    let track = Rect {
        x: right - inset - wide,
        y: view.y,
        w: wide,
        h: view.h,
    };
    let from = |x: i32| Rect {
        x,
        y: view.y,
        w: (right - x).max(0),
        h: view.h,
    };
    ScrollLane {
        track,
        grab: from(track.x),
        zone: from(track.x - scale.px(SCROLL_NEAR)),
    }
}

/// Draw the overlay scrollbar for a column: a faint trough (only once the pointer has
/// grown the bar into a slider) and the thumb, both tinted over `behind`, the surface
/// they float on, by how lit the bar is. A bar that is out of sight, or a column whose
/// content fits, draws nothing.
pub(crate) fn push_scrollbar(
    list: &mut DisplayList,
    view: Rect,
    bar: &scroll::Scrollbar,
    content_height: i32,
    scroll_y: i32,
    behind: u32,
    scale: Scale,
) {
    let lit = bar.lit();
    if lit <= 0.0 {
        return;
    }
    let track = scroll_lane(view, scale).track;
    let (thin, wide) = (scale.px(SCROLL_THIN), scale.px(SCROLL_WIDE));
    let Some(full) = scroll::thumb(
        track,
        view.h,
        content_height,
        scroll_y,
        scale.px(SCROLL_MIN_THUMB),
    ) else {
        return;
    };
    // The bar grows out of the window edge: the thumb keeps its right edge and widens
    // leftward, and the trough appears under it as it goes.
    let grown = bar.wide();
    if grown > 0.0 {
        list.push(DrawCmd::Fill {
            rect: track,
            color: pixel::tint(behind, SCROLL_INK, SCROLL_TROUGH_COVER * grown * lit),
        });
    }
    let w = thin + (((wide - thin) as f32 * grown).round() as i32);
    let rect = Rect {
        x: full.x + full.w - w,
        w,
        ..full
    };
    // The thumb lifts under the pointer, so a bar that is merely reporting a scroll
    // reads quieter than one that is asking to be grabbed.
    let cover = SCROLL_THUMB_COVER + (SCROLL_THUMB_HOVER_COVER - SCROLL_THUMB_COVER) * grown;
    list.push(DrawCmd::RoundRect {
        rect,
        color: pixel::tint(behind, SCROLL_INK, cover * lit),
        radius: w / 2,
        corners: display::RoundedCorners::ALL,
    });
}

/// Draw a splitter grab bar: a thin divider line down the center, with the gap on
/// each side cleared to the column it belongs to, `left` before the line and the
/// pane's background after it. Drawn last, over any content that overhangs.
pub(crate) fn push_splitter(list: &mut DisplayList, rect: Rect, left: u32, scale: Scale) {
    let line = crate::pane::divider_line(rect, scale);
    list.push(DrawCmd::Fill {
        rect,
        color: BACKGROUND,
    });
    list.push(DrawCmd::Fill {
        rect: Rect {
            w: line.x - rect.x,
            ..rect
        },
        color: left,
    });
    list.push(DrawCmd::Fill {
        rect: line,
        color: SPLITTER_COLOR,
    });
}

/// A chip slot's side in device pixels: the square left between the rail's edges and
/// its padding.
fn rail_chip_side(chips: Rect, scale: Scale) -> i32 {
    (chips.w - 2 * scale.px(RAIL_PAD)).max(0)
}

/// Where a chip is drawn in its slot, and the radius of its corners. `grown` runs from
/// 0 at rest to 1 for the active vault, eased at both ends. The chip keeps the slot's
/// middle at every size, so no chip moves another.
fn chip_in_slot(slot: Rect, grown: f32, scale: Scale) -> (Rect, i32) {
    let eased = grown * grown * (3.0 - 2.0 * grown);
    let reach = (scale.px(RAIL_SWELL) as f32 * (2.0 * eased - 1.0)).round() as i32;
    let chip = Rect {
        x: slot.x - reach,
        y: slot.y - reach,
        w: (slot.w + 2 * reach).max(0),
        h: (slot.h + 2 * reach).max(0),
    };
    let share = chip.w as f32 / slot.w.max(1) as f32;
    let radius = (scale.px(RAIL_RADIUS) as f32 * share).round() as i32;
    (chip, radius)
}

/// The size a chip's picture is baked at, the active vault's, so it is only ever
/// drawn smaller. Zero when the rail has no room for chips.
pub(crate) fn rail_icon_px(chips: Rect, scale: Scale) -> ChipPx {
    let side = rail_chip_side(chips, scale);
    if side == 0 {
        return ChipPx::default();
    }
    let slot = Rect {
        x: 0,
        y: 0,
        w: side,
        h: side,
    };
    let (chip, radius) = chip_in_slot(slot, 1.0, scale);
    ChipPx {
        side: chip.w.unsigned_abs(),
        radius: radius.unsigned_abs(),
    }
}

/// The slots of the vault chips that fit in the rail's `chips` region, top to bottom,
/// each paired with its index in the configured vaults. A slot is the square left
/// between the region's edges and its padding; one that would fall past its bottom is
/// dropped, so the painter and the pointer hit-testing offer exactly the same vaults.
pub(crate) fn rail_buttons(
    chips: Rect,
    count: usize,
    scale: Scale,
) -> impl Iterator<Item = (usize, Rect)> {
    let pad = scale.px(RAIL_PAD);
    let side = rail_chip_side(chips, scale);
    let step = side + scale.px(RAIL_GAP);
    let bottom = chips.y + chips.h;
    (0..count)
        .map(move |i| {
            (
                i,
                Rect {
                    x: chips.x + pad,
                    y: chips.y + pad + i as i32 * step,
                    w: side,
                    h: side,
                },
            )
        })
        .take_while(move |(_, chip)| chip.y + chip.h <= bottom)
}

/// A color's relative luminance, the light it puts out once the sRGB gamma is
/// undone. The channel weights are the eye's: green carries most of the
/// brightness, blue almost none.
fn relative_luminance(color: u32) -> f32 {
    let channel = |shift: u32| {
        let c = ((color >> shift) & 0xff) as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * channel(16) + 0.7152 * channel(8) + 0.0722 * channel(0)
}

/// The contrast between two colors, from 1.0 (the same color) to 21.0 (black on
/// white).
fn contrast(a: u32, b: u32) -> f32 {
    let (a, b) = (relative_luminance(a), relative_luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// The ink a chip's initials take over `fill`: whichever of the two reads better on
/// it, so a vault color of any tone keeps its letters legible. Measuring beats a
/// brightness cutoff here, which lands a mid-tone fill on the wrong side often
/// enough to matter: every color the palette deals is one.
fn chip_ink(fill: u32) -> u32 {
    if contrast(fill, RAIL_INK_DARK) >= contrast(fill, RAIL_INK_LIGHT) {
        RAIL_INK_DARK
    } else {
        RAIL_INK_LIGHT
    }
}

/// A chip lifted out of the rail by a drag, following the pointer. `top` is where
/// its top edge wants to be, before the clamp that keeps it in the rail.
#[derive(Clone, Copy)]
pub(crate) struct RailDragView {
    pub vault: usize,
    pub top: i32,
}

/// What the rail draws this frame: its vaults, which the pointer is over, and any
/// chip in flight.
pub(crate) struct RailView<'a> {
    pub vaults: &'a [Vault],
    pub hovered: Option<usize>,
    pub drag: Option<RailDragView>,
}

/// The place a chip dropped at pointer `py` lands, given the chips' resting slots:
/// the number of other chips whose midpoint the pointer has passed. `dragged` is the
/// chip in flight, skipped so its own slot never counts against itself, which is
/// what keeps a drag from oscillating between two indices. The rail's mirror of
/// [`tab_drop_index`], down the y axis.
pub(crate) fn rail_drop_index(
    chips: Rect,
    count: usize,
    scale: Scale,
    dragged: Option<usize>,
    py: f32,
) -> usize {
    let mut target = 0;
    for (k, chip) in rail_buttons(chips, count, scale) {
        if dragged == Some(k) {
            continue;
        }
        if py > chip.y as f32 + chip.h as f32 / 2.0 {
            target += 1;
        }
    }
    target
}

/// Draw the vault rail into its full-height column: a background a shade below the
/// sidebar's and one chip per vault in `chips`, the rail below the header, so the
/// first chip starts on the line the tree does. The darker background is what parts it
/// from the column beside it, with no line. The chip carries the vault's color and
/// initials, solid for a saved vault and an outline for a temporary one.
/// The pointer lifts a chip's fill; the active vault's chip is larger than the rest,
/// so a chip's color says which vault it is and nothing about its state.
///
/// A chip being dragged is left out of the stack and drawn last, under the pointer:
/// the gap it leaves is its own slot, which the reorder has already moved, so the
/// chips it passes settle into place as it goes rather than waiting for the drop.
pub(crate) fn push_rail(
    list: &mut DisplayList,
    ctx: &BarCtx,
    rail: Rect,
    chips: Rect,
    view: &RailView,
) {
    let (vaults, hovered) = (view.vaults, view.hovered);
    let scale = ctx.scale;
    list.push(DrawCmd::Fill {
        rect: rail,
        color: RAIL_BG,
    });
    let dragged = view.drag.map(|d| d.vault);
    let mut lifted = None;
    for (i, chip) in rail_buttons(chips, vaults.len(), scale) {
        // The chip in flight leaves its slot empty and is drawn after the rest, so it
        // passes over its neighbors rather than under them.
        if dragged == Some(i) {
            lifted = Some(chip);
            continue;
        }
        push_chip(list, ctx, chip, &vaults[i], hovered == Some(i));
    }
    if let (Some(drag), Some(resting)) = (view.drag, lifted) {
        // Clamped to the chips' own region: a chip dragged past the ends of the rail
        // stops there rather than following the pointer out of the column.
        let top = drag
            .top
            .clamp(chips.y, (chips.y + chips.h - resting.h).max(chips.y));
        let chip = Rect { y: top, ..resting };
        if let Some(vault) = vaults.get(drag.vault) {
            // Drawn as under the pointer, where it is.
            push_chip(list, ctx, chip, vault, true);
        }
    }
}

/// Draw one vault's chip in `slot`: its picture, or its color and initials, at the
/// size it has grown to. Shared by the chips at rest and the one in flight, so a
/// dragged chip is the same chip, moved.
fn push_chip(list: &mut DisplayList, ctx: &BarCtx, slot: Rect, vault: &Vault, hovered: bool) {
    let scale = ctx.scale;
    let m = ctx.metrics();
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Bold);
    let fill = if hovered {
        pixel::tint(vault.color, RAIL_HOVER_INK, RAIL_HOVER_LIFT)
    } else {
        vault.color
    };
    let (chip, radius) = chip_in_slot(slot, vault.grown, scale);
    let temporary = vault.kind == VaultKind::Temporary;
    // The ring the chip's color shows around its middle says one thing only: this
    // vault is not written down. A saved chip is filled (or pictured) edge to edge.
    let ring = if temporary {
        scale.px(RAIL_TEMP_RING).max(1)
    } else {
        0
    };
    let inner = Rect {
        x: chip.x + ring,
        y: chip.y + ring,
        w: (chip.w - 2 * ring).max(0),
        h: (chip.h - 2 * ring).max(0),
    };
    // A chip wearing a picture is the picture, corners already rounded into it, with no
    // fill under it and nothing drawn over it: where the picture is transparent, the
    // rail shows through. Under the pointer it swaps to the same picture taken closer
    // in, so the picture pushes forward while the chip stays where it is.
    //
    // A chip with no picture (or one whose bake has not landed, which lasts a frame) is
    // the flat fill with its initials. A temporary chip has the rail's background
    // punched out of its middle either way, leaving its color as the outline.
    let pictured = vault.icon_keys.is_some();
    if !pictured || temporary {
        list.push(DrawCmd::RoundRect {
            rect: chip,
            color: fill,
            radius,
            corners: display::RoundedCorners::ALL,
        });
    }
    if temporary {
        list.push(DrawCmd::RoundRect {
            rect: inner,
            color: RAIL_BG,
            radius: (radius - ring).max(0),
            corners: display::RoundedCorners::ALL,
        });
    }
    if let Some(keys) = &vault.icon_keys {
        list.push(DrawCmd::Image {
            rect: inner,
            path: if hovered {
                keys.hover.clone()
            } else {
                keys.rest.clone()
            },
        });
    } else {
        // The initials read against the vault's color behind them. A hollow temporary
        // chip is the exception, since what is behind them there is the rail.
        let ink = if temporary {
            fill
        } else {
            // The ink follows the vault's own color, not this frame's fill, so the
            // hover lift brightens the chip without flipping its letters.
            chip_ink(vault.color)
        };
        let w = shape::text_advance(face, &vault.initials) as i32;
        let x = chip.x + (chip.w - w) / 2;
        list.push(text_cmd(
            FaceKey::Ui {
                size: ctx.body_size,
                style: FontStyle::Bold,
            },
            x,
            chip.y + (chip.h - (m.ascent + m.descent)) / 2 + m.ascent,
            x + w,
            ink,
            vault.initials.clone(),
            m,
        ));
    }
}

/// Where a `w` by `h` picture sits when shown full-window: centered in `window`, with
/// [`IMAGE_VIEW_PAD`] of clear space around it, scaled down to fit but never scaled
/// up past its own pixels.
///
/// Never up: a picture blown past its size is a picture of its own pixels, and the
/// point of showing it big is to see what is in it. One that is already small enough
/// is simply shown, in the middle, at the size it is.
pub(crate) fn image_view_rect(window: (i32, i32), size: (u32, u32), scale: Scale) -> Rect {
    let pad = scale.px(IMAGE_VIEW_PAD);
    let (avail_w, avail_h) = ((window.0 - 2 * pad).max(1), (window.1 - 2 * pad).max(1));
    let (w, h) = (size.0.max(1) as i64, size.1.max(1) as i64);
    // The picture's size in window pixels, shrunk by whichever axis runs out first.
    // Compared as fractions cross-multiplied, so the fit is exact rather than a float
    // that rounds a pixel off one edge.
    let (fit_w, fit_h) = if w <= avail_w as i64 && h <= avail_h as i64 {
        (w, h)
    } else if w * avail_h as i64 > h * avail_w as i64 {
        (avail_w as i64, (h * avail_w as i64 / w).max(1))
    } else {
        ((w * avail_h as i64 / h).max(1), avail_h as i64)
    };
    let (fit_w, fit_h) = (fit_w as i32, fit_h as i32);
    Rect {
        x: (window.0 - fit_w) / 2,
        y: (window.1 - fit_h) / 2,
        w: fit_w,
        h: fit_h,
    }
}

/// Draw a picture over the whole window: a backdrop that covers what it is over,
/// then the picture itself, centered. Pushed after the rest of the frame, so nothing
/// the editor was showing shows through.
pub(crate) fn push_image_view(
    list: &mut DisplayList,
    window: (i32, i32),
    size: (u32, u32),
    raw: &str,
    scale: Scale,
) {
    list.push(DrawCmd::Fill {
        rect: Rect {
            x: 0,
            y: 0,
            w: window.0,
            h: window.1,
        },
        color: IMAGE_VIEW_BG,
    });
    list.push(DrawCmd::Image {
        rect: image_view_rect(window, size, scale),
        path: raw.to_string(),
    });
}

/// Draw the open palette: a bordered panel holding the query and the rows it matched,
/// with the row Enter would take filled. Pushed after the rest of the frame, so the
/// panel covers what it floats over. caret is whether the query's caret shows this
/// frame; without it the query draws in the same place with no caret after it.
///
/// The border is the panel drawn twice, the inner one inset by its thickness, the way
/// the context menu's is.
pub(crate) fn push_palette(
    list: &mut DisplayList,
    ctx: &BarCtx,
    palette: &Palette,
    layout: &PaletteLayout,
    caret: Option<CaretTone>,
) {
    let scale = ctx.scale;
    let radius = scale.px(PALETTE_RADIUS);
    let border = scale.px(PALETTE_BORDER_W).max(1);
    list.push(DrawCmd::RoundRect {
        rect: layout.panel,
        color: PALETTE_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: layout.panel.x + border,
            y: layout.panel.y + border,
            w: (layout.panel.w - 2 * border).max(0),
            h: (layout.panel.h - 2 * border).max(0),
        },
        color: PALETTE_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });

    let m = ctx.metrics();
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let pad_x = scale.px(PALETTE_ROW_PAD_X);
    let text_h = m.ascent + m.descent;

    // The query and, after it, the caret, drawn while the palette holds the
    // keyboard. An empty query puts the caret at the field's start and the prompt
    // beyond it, so the prompt reads as the space the text will fill.
    let caret_w = scale.px(CARET_WIDTH);
    let query_w = shape::text_advance(face, palette.query()).ceil() as i32;
    let pen = layout.field.x + pad_x;
    // The note (a search's match count) sits at the field's right, so the query and
    // its caret run up to that edge, or to the field's inner edge when there is none.
    let note_w = if palette.note().is_empty() {
        0
    } else {
        shape::text_advance(face, palette.note()).ceil() as i32 + pad_x
    };
    let right = layout.field.x + layout.field.w - pad_x - note_w;
    // The field takes text one character at a time, always at the end, so a query
    // longer than the field scrolls left to keep the caret in view rather than running
    // the text (and the caret) off past the panel's edge. The text is clipped to the
    // field so what scrolls off the left does not spill into the padding.
    let caret_x = pen + query_w + 1;
    let shift = (caret_x + caret_w - right).max(0);
    if !palette.query().is_empty() {
        list.push(clip_text_x(
            text_cmd(
                ctx.regular(),
                pen - shift,
                layout.field_baseline,
                pen - shift + query_w,
                PALETTE_TEXT,
                palette.query().to_string(),
                m,
            ),
            pen,
            right,
        ));
    }
    if let Some(tone) = caret {
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: caret_x - shift,
                y: layout.field_baseline - m.ascent,
                w: caret_w,
                h: text_h,
            },
            color: tone.color(),
        });
    }
    if palette.query().is_empty() {
        let x = pen + caret_w + 1 + pad_x / 2;
        let w = shape::text_advance(face, palette.prompt()).ceil() as i32;
        list.push(text_cmd(
            ctx.regular(),
            x,
            layout.field_baseline,
            x + w,
            PALETTE_HINT,
            palette.prompt().to_string(),
            m,
        ));
    }

    // What the rows cost, right-aligned in the field the way the find bar's counter
    // is: a capped search shows a fraction of what it found, and the panel is the only
    // place that can say so.
    if !palette.note().is_empty() {
        let w = shape::text_advance(face, palette.note()).ceil() as i32;
        let x = layout.field.x + layout.field.w - pad_x - w;
        list.push(text_cmd(
            ctx.regular(),
            x,
            layout.field_baseline,
            x + w,
            PALETTE_HINT,
            palette.note().to_string(),
            m,
        ));
    }

    if layout.rule.h > 0 {
        list.push(DrawCmd::Fill {
            rect: layout.rule,
            color: PALETTE_BORDER,
        });
    }

    // One row is lit, the selected one, whether the keyboard or the pointer put the
    // selection there: what Enter takes and what a click takes are the same row, so
    // they are the same fill.
    for (vis, (pos, row)) in palette.visible().enumerate() {
        let rect = layout.row_rect(vis);
        if palette.selected() == pos {
            list.push(DrawCmd::RoundRect {
                rect,
                color: PALETTE_SELECTED_BG,
                radius: scale.px(PALETTE_ROW_RADIUS),
                corners: display::RoundedCorners::ALL,
            });
        }
        // A row's label is whatever it names: a search hit carries a path and the line
        // it found, which readily outruns the panel. Clipped to the row rather than
        // shortened, so what is there reads as running on rather than as all there is.
        let x = rect.x + pad_x;
        let right = rect.x + rect.w - pad_x;
        // Behind the label, a gold fill under each place the query occurs, so a row
        // shows what it matched. Same mark the find bar puts on a match; the label
        // draws once on top, so clipping and measurement stay simple. An empty query
        // (a vault palette before anything is typed) yields no spans and no fills.
        let top = layout.baseline(vis) - m.ascent;
        let text_h = m.ascent + m.descent;
        for (start, end) in palette::match_spans(&row.label, palette.query()) {
            let mx = x + shape::text_advance(face, &row.label[..start]).round() as i32;
            let mw = shape::text_advance(face, &row.label[start..end]).round() as i32;
            let x0 = mx.max(x);
            let x1 = (mx + mw).min(right);
            if x1 > x0 {
                list.push(DrawCmd::Fill {
                    rect: Rect {
                        x: x0,
                        y: top,
                        w: x1 - x0,
                        h: text_h,
                    },
                    color: PALETTE_MATCH,
                });
            }
        }
        let w = shape::text_advance(face, &row.label) as i32;
        list.push(clip_text_x(
            text_cmd(
                ctx.regular(),
                x,
                layout.baseline(vis),
                x + w,
                PALETTE_TEXT,
                row.label.clone(),
                m,
            ),
            x,
            right,
        ));
    }
}

/// Draw an open context menu: a bordered panel with one row per item, the row under
/// the pointer filled. Pushed after the rest of the frame, so the panel covers the
/// chrome it floats over.
pub(crate) fn push_menu(list: &mut DisplayList, ctx: &BarCtx, menu: &Menu, layout: &MenuLayout) {
    let scale = ctx.scale;
    push_menu_panel(list, scale, layout.panel);
    let m = ctx.metrics();
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    for (i, item) in menu.items().iter().enumerate() {
        let row = layout.item_rect(i);
        if menu.hovered() == Some(i) {
            push_button_light(list, ctx, row, MENU_BG);
        }
        let x = row.x + scale.px(MENU_ITEM_PAD_X);
        let w = shape::text_advance(face, &item.label) as i32;
        list.push(text_cmd(
            FaceKey::Ui {
                size: ctx.body_size,
                style: FontStyle::Regular,
            },
            x,
            layout.baseline(i),
            x + w,
            MENU_TEXT,
            item.label.clone(),
            m,
        ));
    }
}

/// The bordered panel a menu and the settings stand on. The border is the panel drawn
/// twice, the inner one inset by its thickness.
pub(crate) fn push_menu_panel(list: &mut DisplayList, scale: Scale, panel: Rect) {
    let radius = scale.px(MENU_RADIUS);
    let border = scale.px(MENU_BORDER_W).max(1);
    list.push(DrawCmd::RoundRect {
        rect: panel,
        color: MENU_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: panel.x + border,
            y: panel.y + border,
            w: (panel.w - 2 * border).max(0),
            h: (panel.h - 2 * border).max(0),
        },
        color: MENU_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
}

/// One word placed on a wrapped diff line: its x within the panel's inner box, its
/// advance, the text, and how it is drawn.
struct DiffWord {
    x: i32,
    w: i32,
    text: String,
    color: u32,
    bg: Option<u32>,
}

/// Greedily wrap `words` (each a word or a whitespace run, tagged with its color)
/// into lines no wider than `max_w`, breaking at the whitespace and forcing a break
/// on a newline. A word wider than the box is left to overflow; the caller clips it
/// to the panel.
fn wrap_diff(
    words: &[(String, bool, u32, Option<u32>)],
    face: &Face,
    max_w: i32,
) -> Vec<Vec<DiffWord>> {
    let mut lines: Vec<Vec<DiffWord>> = Vec::new();
    let mut cur: Vec<DiffWord> = Vec::new();
    let mut pen = 0i32;
    let mut pending_space = 0i32;
    for (text, space, color, bg) in words {
        if *space {
            if text.contains('\n') {
                lines.push(std::mem::take(&mut cur));
                pen = 0;
                pending_space = 0;
            } else {
                pending_space += shape::text_advance(face, text).ceil() as i32;
            }
            continue;
        }
        let w = shape::text_advance(face, text).ceil() as i32;
        let lead = if cur.is_empty() { 0 } else { pending_space };
        if !cur.is_empty() && pen + lead + w > max_w {
            lines.push(std::mem::take(&mut cur));
            pen = 0;
            pending_space = 0;
        }
        let lead = if cur.is_empty() { 0 } else { pending_space };
        pen += lead;
        cur.push(DiffWord {
            x: pen,
            w,
            text: text.clone(),
            color: *color,
            bg: *bg,
        });
        pen += w;
        pending_space = 0;
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

/// Draw the AI text-action modal: a floating panel, like the palette, holding the
/// action's name, its body (a running note or a failure message), and the dismiss
/// hint. Pushed after the rest of the frame, so it covers what it floats over. A
/// successful answer is not shown here; it opens a diff tab. The body wraps to the
/// panel and, past [`AI_MAX_LINES`], notes how many lines are hidden rather than
/// growing without bound.
pub(crate) fn push_ai_preview(
    list: &mut DisplayList,
    ctx: &BarCtx,
    preview: &Preview,
    window: (i32, i32),
) {
    let scale = ctx.scale;
    let m = ctx.metrics();
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let pad = scale.px(AI_PANEL_PAD);
    let vpad = scale.px(AI_LINE_VPAD);
    let text_h = m.ascent + m.descent;
    let line_h = text_h + 2 * vpad;
    let rule_h = scale.px(AI_PANEL_BORDER_W).max(1);

    let w = scale.px(AI_PANEL_WIDTH).min(window.0 - 2 * pad).max(0);
    let inner_w = (w - 2 * pad).max(0);

    let (title, base_hint) = match preview {
        Preview::Thinking { label, .. } => (*label, "Esc to cancel"),
        Preview::Failed { label, .. } => (*label, "Esc to dismiss"),
    };

    // The body's words: a running note, or the failure in red. Owned, so nothing
    // borrows the preview across the wrap.
    let mut words: Vec<(String, bool, u32, Option<u32>)> = Vec::new();
    match preview {
        Preview::Thinking { .. } => {
            words.push(("Working…".to_string(), false, AI_HINT, None));
        }
        Preview::Failed { message, .. } => {
            let span = [ai::DiffSpan {
                kind: DiffKind::Equal,
                text: message.clone(),
            }];
            for p in ai::pieces(&span) {
                words.push((p.text.to_string(), p.space, AI_ERROR_TEXT, None));
            }
        }
    }

    let mut lines = wrap_diff(&words, face, inner_w);
    let hidden = lines.len().saturating_sub(AI_MAX_LINES);
    lines.truncate(AI_MAX_LINES);
    let hint = if hidden > 0 {
        format!("{base_hint}  ·  +{hidden} more changed lines")
    } else {
        base_hint.to_string()
    };

    // Title row, a rule, the body lines, then the hint row, inside the padding.
    let body_h = lines.len() as i32 * line_h;
    let h = 2 * pad + line_h + rule_h + body_h + line_h;
    let x = ((window.0 - w) / 2).max(0);
    let y = scale.px(AI_PANEL_TOP).min(window.1 - h).max(0);

    let radius = scale.px(AI_PANEL_RADIUS);
    let border = scale.px(AI_PANEL_BORDER_W).max(1);
    list.push(DrawCmd::RoundRect {
        rect: Rect { x, y, w, h },
        color: AI_PANEL_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: x + border,
            y: y + border,
            w: (w - 2 * border).max(0),
            h: (h - 2 * border).max(0),
        },
        color: AI_PANEL_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });

    let inner_x = x + pad;
    let inner_right = inner_x + inner_w;

    // Title.
    let title_base = y + pad + vpad + m.ascent;
    let title_w = shape::text_advance(face, title).ceil() as i32;
    list.push(clip_text_x(
        text_cmd(
            ctx.regular(),
            inner_x,
            title_base,
            inner_x + title_w,
            AI_TEXT,
            title.to_string(),
            m,
        ),
        inner_x,
        inner_right,
    ));

    // The rule under the title.
    list.push(DrawCmd::Fill {
        rect: Rect {
            x: inner_x,
            y: y + pad + line_h,
            w: inner_w,
            h: rule_h,
        },
        color: AI_PANEL_BORDER,
    });

    // Body lines.
    let body_top = y + pad + line_h + rule_h;
    for (li, line) in lines.iter().enumerate() {
        let top = body_top + li as i32 * line_h;
        let baseline = top + vpad + m.ascent;
        for word in line {
            let wx = inner_x + word.x;
            if let Some(bg) = word.bg {
                let x0 = wx.max(inner_x);
                let x1 = (wx + word.w).min(inner_right);
                if x1 > x0 {
                    list.push(DrawCmd::Fill {
                        rect: Rect {
                            x: x0,
                            y: baseline - m.ascent,
                            w: x1 - x0,
                            h: text_h,
                        },
                        color: bg,
                    });
                }
            }
            list.push(clip_text_x(
                text_cmd(
                    ctx.regular(),
                    wx,
                    baseline,
                    wx + word.w,
                    word.color,
                    word.text.clone(),
                    m,
                ),
                inner_x,
                inner_right,
            ));
        }
    }

    // Hint row, along the bottom padding.
    let hint_top = y + h - pad - line_h;
    let hint_base = hint_top + vpad + m.ascent;
    let hint_w = shape::text_advance(face, &hint).ceil() as i32;
    list.push(clip_text_x(
        text_cmd(
            ctx.regular(),
            inner_x,
            hint_base,
            inner_x + hint_w,
            AI_HINT,
            hint,
            m,
        ),
        inner_x,
        inner_right,
    ));
}

/// Draw the diff view's accept/reject hint: a small pill along the bottom of pane
/// `rect`, reminding the user that Enter keeps the change and Escape discards it,
/// kept out of the way at the pane's foot.
fn push_diff_hint(list: &mut DisplayList, ctx: &BarCtx, rect: Rect) {
    let scale = ctx.scale;
    let m = ctx.metrics();
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let text = "Enter to accept   ·   Esc to discard";
    let text_w = shape::text_advance(face, text).ceil() as i32;
    let text_h = m.ascent + m.descent;
    let pad_x = scale.px(AI_PANEL_PAD);
    let pad_y = scale.px(AI_LINE_VPAD) * 2;
    let w = text_w + 2 * pad_x;
    let h = text_h + 2 * pad_y;
    let gap = scale.px(AI_PANEL_PAD);
    let x = rect.x + (rect.w - w) / 2;
    let y = rect.y + rect.h - h - gap;

    let radius = scale.px(AI_PANEL_RADIUS);
    let border = scale.px(AI_PANEL_BORDER_W).max(1);
    list.push(DrawCmd::RoundRect {
        rect: Rect { x, y, w, h },
        color: AI_PANEL_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: x + border,
            y: y + border,
            w: (w - 2 * border).max(0),
            h: (h - 2 * border).max(0),
        },
        color: AI_PANEL_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
    let tx = x + pad_x;
    let base = y + pad_y + m.ascent;
    list.push(clip_text_x(
        text_cmd(
            ctx.regular(),
            tx,
            base,
            tx + text_w,
            AI_HINT,
            text.to_string(),
            m,
        ),
        tx,
        tx + text_w,
    ));
}

/// The full geometry of a diff view laid into pane `view`: the two full side columns
/// (gutter plus text), the two text areas the layout builds into (what [`DiffColumns`]
/// carries, so the layout lands where the render draws it), the gutter width, and the
/// divider between the columns.
struct DiffGeom {
    cols: DiffColumns,
    old_side: Rect,
    new_side: Rect,
    divider: Rect,
}

/// The width of a diff view's line-number gutter: room for three digits (a diff of an AI
/// edit numbers its own fragment's lines, rarely into the hundreds; a longer one clips
/// the number, not the diff) plus its padding each side.
fn diff_gutter_w(scale: Scale, body_size: u32, fonts: &Fonts) -> i32 {
    let digit = shape::text_advance(fonts.face(body_size, FontStyle::Regular), "0").ceil() as i32;
    digit * 3 + 2 * scale.px(DIFF_GUTTER_PAD)
}

/// Split pane `view` into the diff's two side-by-side columns: the old on the left, the
/// new on the right, with a divider in the seam. Each column reserves a fixed
/// line-number gutter on its left; the text area is what is left.
fn diff_geom(view: Rect, scale: Scale, body_size: u32, fonts: &Fonts) -> DiffGeom {
    let divider_w = scale.px(DIFF_DIVIDER_W).max(1);
    let gutter_w = diff_gutter_w(scale, body_size, fonts);
    let half_w = (view.w - divider_w) / 2;
    let old_side = Rect { w: half_w, ..view };
    let new_side = Rect {
        x: view.x + half_w + divider_w,
        w: (view.w - half_w - divider_w).max(0),
        ..view
    };
    let divider = Rect {
        x: view.x + half_w,
        w: divider_w,
        ..view
    };
    // The text area within a side, past its gutter.
    let text_of = |side: Rect| Rect {
        x: side.x + gutter_w,
        w: (side.w - gutter_w).max(0),
        ..side
    };
    DiffGeom {
        cols: DiffColumns {
            old_text: text_of(old_side),
            new_text: text_of(new_side),
        },
        old_side,
        new_side,
        divider,
    }
}

/// The two text columns a diff view lays out into, for [`DiffView::ensure_layouts`].
/// The render derives the same rectangles from the same inputs, so the tinted words land
/// exactly where the text is drawn.
pub(crate) fn diff_columns(view: Rect, scale: Scale, body_size: u32, fonts: &Fonts) -> DiffColumns {
    diff_geom(view, scale, body_size, fonts).cols
}

/// Draw a side-by-side diff view into pane `view`: the old text on the left with its
/// removed lines washed red, the new text on the right with its added lines washed
/// green, aligned line for line so a change reads across the divider. A changed line
/// carries a faint full-line wash and, over it, the stronger wash on just its edited
/// words; the empty half of a one-sided change is hatched; a line-number gutter runs
/// down each column, and one scrollbar serves the pane. The two sides share
/// `diff.scroll_y`, so they move together. The text is set at `body_size`, and the hint
/// at the foot at the interface's size in `ctx`.
pub(crate) fn push_diff_view(
    list: &mut DisplayList,
    ctx: &BarCtx,
    view: Rect,
    diff: &DiffView,
    body_size: u32,
    scrollbar: &scroll::Scrollbar,
) {
    let (fonts, scale) = (ctx.fonts, ctx.scale);
    let g = diff_geom(view, scale, body_size, fonts);
    // The pane background covers both columns and the divider seam; the row bands, the
    // text, and the chrome all draw over it.
    list.push(DrawCmd::Fill {
        rect: view,
        color: BACKGROUND,
    });
    // The aligned row bands, beneath the text: a faint full-line wash and accent bar on
    // a changed side, and diagonal hatching on the empty half of a one-sided change.
    push_diff_bands(list, diff, &g, view, scale);
    // Each side's text draws with the stronger word washes over it (the DiffTint pass),
    // but without its own background fill: the pane background and the row bands beneath
    // it must show through, so the opening background command is dropped.
    let mut draw_side = |layout: &Layout,
                         rope: &crate::rope::Rope,
                         ranges: &[(usize, usize)],
                         text_rect: Rect,
                         deletes: bool| {
        let tint = if deletes {
            DiffTint {
                inserts: &[],
                deletes: ranges,
            }
        } else {
            DiffTint {
                inserts: ranges,
                deletes: &[],
            }
        };
        let params = PaintParams {
            view: text_rect,
            scale,
            body_size,
            scroll_y: diff.scroll_y,
            content_height: 0,
            scrollbar: &scroll::Scrollbar::default(),
            selection: None,
            caret: None,
            find: None,
            table_hover: None,
            fold_hover: None,
            diff: Some(tint),
        };
        let mut side_list = build_display_list(fonts, layout, rope, &params);
        if matches!(side_list.first(), Some(DrawCmd::Fill { rect, color }) if *rect == text_rect && *color == BACKGROUND)
        {
            side_list.remove(0);
        }
        list.append(&mut side_list);
    };
    if let Some(old) = diff.old_side() {
        draw_side(old.layout, old.rope, old.ranges, g.cols.old_text, true);
    }
    if let Some(new) = diff.new_side() {
        draw_side(new.layout, new.rope, new.ranges, g.cols.new_text, false);
    }
    list.push(DrawCmd::Fill {
        rect: g.divider,
        color: DIFF_DIVIDER,
    });
    push_diff_gutters(list, fonts, diff, &g, scale, body_size);
    push_scrollbar(
        list,
        view,
        scrollbar,
        diff.content_height(),
        diff.scroll_y,
        BACKGROUND,
        scale,
    );
    // The keys are not obvious for a tab that is not a document, so a small pill at the
    // foot names them.
    push_diff_hint(list, ctx, view);
}

/// Draw the aligned row bands beneath the diff's text. A changed line takes a faint
/// full-row wash (its whole column, gutter and text, so the tint reads at the number
/// too), inset only on the right so it clears the divider. The empty half of a one-sided
/// change is split: its gutter is a flat solid and its text area is diagonal hatching, so
/// the number column reads as a clean edge and only the text carries the "nothing here"
/// texture. Scroll-shifted and culled to the pane.
fn push_diff_bands(
    list: &mut DisplayList,
    diff: &DiffView,
    g: &DiffGeom,
    view: Rect,
    scale: Scale,
) {
    let line_pad = scale.px(DIFF_LINE_PAD);
    let period = scale.px(DIFF_HATCH_PERIOD).max(2);
    let stroke = scale.px(DIFF_HATCH_STROKE).max(1);
    let (top, bottom) = (view.y, view.y + view.h);
    // `full` is the whole side column; `text` is its text area past the gutter.
    let side_band = |list: &mut DisplayList,
                     full: Rect,
                     text: Rect,
                     cell: &crate::pane::DiffCell,
                     band_y: i32,
                     band_h: i32,
                     line_bg: u32| {
        let y = band_y - diff.scroll_y;
        if !cell.present {
            // The empty half of a one-sided change: a solid gutter and a hatched text
            // area, so the number column stays clean and the text reads as absent.
            if y + band_h > top && y < bottom {
                list.push(DrawCmd::Fill {
                    rect: Rect {
                        y,
                        w: (text.x - full.x).max(0),
                        h: band_h,
                        ..full
                    },
                    color: DIFF_HATCH,
                });
                list.push(DrawCmd::Hatch {
                    rect: Rect {
                        y,
                        h: band_h,
                        ..text
                    },
                    color: DIFF_HATCH,
                    period,
                    stroke,
                });
            }
            return;
        }
        if !cell.changed {
            return;
        }
        // A changed line: the faint wash over the whole column (gutter included), inset on
        // the right so it clears the divider. The text keeps its own margin inside, so the
        // words and their washes stay well within the band.
        if y + cell.height > top && y < bottom {
            list.push(DrawCmd::Fill {
                rect: Rect {
                    y,
                    w: (full.w - line_pad).max(0),
                    h: cell.height,
                    ..full
                },
                color: line_bg,
            });
        }
    };
    for band in diff.bands() {
        side_band(
            list,
            g.old_side,
            g.cols.old_text,
            &band.old,
            band.y,
            band.height,
            DIFF_LINE_DELETE_BG,
        );
        side_band(
            list,
            g.new_side,
            g.cols.new_text,
            &band.new,
            band.y,
            band.height,
            DIFF_LINE_INSERT_BG,
        );
    }
}

/// Draw both columns' line-number gutters: a subtle hairline parting each gutter from its
/// text, then each present line's real (1-based) number, right-aligned in its gutter on
/// the first row of the line, scroll-shifted and culled to the pane. A changed line's
/// number takes the accent color (green added, red removed); an unchanged line's is dim.
/// An absent side (the empty half of a one-sided change) has no number there.
fn push_diff_gutters(
    list: &mut DisplayList,
    fonts: &Fonts,
    diff: &DiffView,
    g: &DiffGeom,
    scale: Scale,
    body_size: u32,
) {
    // The numbers read a step below the body, the way the sidebar's chrome text does
    // (and that size is already opened, so it renders crisp rather than falling back).
    let num_size = tree_font_size(body_size);
    let face_key = FaceKey::Prose {
        size: num_size,
        style: FontStyle::Regular,
    };
    let face = fonts.face(num_size, FontStyle::Regular);
    let num_m = fonts.metrics(num_size);
    let pad = scale.px(DIFF_GUTTER_PAD);
    let (top, bottom) = (g.old_side.y, g.old_side.y + g.old_side.h);
    // A hairline down each gutter's inner edge (just left of its text), full column
    // height, so the numbers read as their own column rather than floating loose.
    let border_w = scale.px(1).max(1);
    for text in [g.cols.old_text, g.cols.new_text] {
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: text.x - border_w,
                y: top,
                w: border_w,
                h: (bottom - top).max(0),
            },
            color: DIFF_GUTTER_BORDER,
        });
    }
    let number = |list: &mut DisplayList,
                  cell: &crate::pane::DiffCell,
                  gutter_right: i32,
                  left: i32,
                  accent: u32| {
        if !cell.present {
            return;
        }
        let baseline = cell.baseline - diff.scroll_y;
        if baseline + num_m.descent <= top || baseline - num_m.ascent >= bottom {
            return;
        }
        let num = cell.number.to_string();
        let w = shape::text_advance(face, &num).ceil() as i32;
        // Right-aligned, but never spilling past the column's left edge: a rare four-digit
        // number (summarizing a very long note) crowds the border rather than the rail.
        let x = (gutter_right - w).max(left);
        let color = if cell.changed {
            accent
        } else {
            DIFF_GUTTER_TEXT
        };
        list.push(text_cmd(face_key, x, baseline, x + w, color, num, num_m));
    };
    // The numbers sit a little left of the gutter's inner border, with more breathing
    // room on their right than the tight pad, so they do not crowd the text.
    let right_gap = border_w + 2 * pad;
    let old_right = g.cols.old_text.x - right_gap;
    let new_right = g.cols.new_text.x - right_gap;
    for band in diff.bands() {
        number(list, &band.old, old_right, g.old_side.x, DIFF_DELETE_ACCENT);
        number(list, &band.new, new_right, g.new_side.x, DIFF_INSERT_ACCENT);
    }
}

/// The sidebar's text size. The sidebar is chrome, not content, so its names read
/// a step below the body, the way their muted color does: nine tenths of the body
/// size, rounded to the nearest pixel, so it tracks the body through every font
/// size and display scale.
pub(crate) fn tree_font_size(body_size: u32) -> u32 {
    (body_size * 9 + 5) / 10
}

/// The header's text size, a step below the sidebar's: four fifths of the body size,
/// rounded to the nearest pixel.
pub(crate) fn header_font_size(body_size: u32) -> u32 {
    (body_size * 8 + 5) / 10
}

/// The metrics the sidebar lays out in. Its rows, its footer, and the hit-testing
/// all measure against these, so a click lands on the row it looks like.
pub(crate) fn tree_metrics(fonts: &Fonts, body_size: u32) -> Metrics {
    fonts.ui_metrics(tree_font_size(body_size))
}

/// Every pixel size the editor opens a face at: those of the interface around its
/// `body` size, and those of the markdown styles and the diff review's line numbers in
/// notes set at `notes`. One that is left out draws at the first of its kind.
pub(crate) fn font_sizes(body: u32, notes: impl Into<TextSizes>) -> FontSizes {
    let notes = notes.into();
    let mut text = markdown::all_sizes(notes);
    text.push(tree_font_size(notes.body));
    FontSizes {
        text,
        ui: vec![body, tree_font_size(body), header_font_size(body)],
    }
}

/// The pixel height of one tree row: the font's line height plus vertical
/// padding above and below, so items get breathing room and a taller hit area.
/// Shared by the painter and the pointer/scroll hit-testing so they agree.
pub(crate) fn tree_row_height(m: Metrics, scale: Scale) -> i32 {
    crate::theme::row_height(m.line_height, scale)
}

/// The sidebar column split into the rows that scroll and the footer pinned to its
/// bottom. Shared by the painter and the pointer hit-testing so a click lands where it
/// looks.
pub(crate) struct TreeColumn {
    /// The rows' viewport: the column above any footer. Scroll is clamped to it.
    pub rows: Rect,
    /// The strip saying the vault is still being read, or where a cap stopped it. None
    /// when there is nothing to say.
    pub footer: Option<Rect>,
}

/// Split the sidebar `column` into its rows viewport and, with a `status` to show, its
/// footer: one row tall plus its padding, and never taller than the column itself.
pub(crate) fn tree_column(column: Rect, m: Metrics, scale: Scale, status: bool) -> TreeColumn {
    let footer_h = if status {
        (tree_row_height(m, scale) + 2 * scale.px(TREE_FOOTER_VPAD)).min(column.h)
    } else {
        0
    };
    let rows = Rect {
        h: column.h - footer_h,
        ..column
    };
    let footer = status.then_some(Rect {
        y: rows.y + rows.h,
        h: footer_h,
        ..column
    });
    TreeColumn { rows, footer }
}

/// The sidebar's scrollable height: every row, plus the padding above the first and
/// below the last.
fn tree_content_height(rows: usize, m: Metrics, scale: Scale) -> i32 {
    rows as i32 * tree_row_height(m, scale) + 2 * scale.px(TREE_PAD)
}

/// Measure the sidebar into its column `rect`: how tall its rows stand, and its scroll
/// clamped to them. The clamp is against the rows' viewport (the column above any
/// footer), not the whole column, so the last row cannot come to rest under the
/// footer. The app runs this before it paints, so the tree's scroll, its scrollbar, and
/// what [`push_tree`] draws all agree on how tall the tree is.
pub(crate) fn measure_tree(tree: &mut TreePane, rect: Rect, m: Metrics, scale: Scale) {
    let rows = tree.rows().len();
    tree.content_height = tree_content_height(rows, m, scale);
    let view = tree_column(rect, m, scale, tree.status().is_some()).rows;
    tree.scroll_y = scroll::clamp(tree.scroll_y, tree.content_height, view.h);
}

/// Scroll the sidebar in its column so its active row is in view, reporting whether
/// the scroll moved. The rows are measured first, since a rebuild after the last
/// frame (a folder opened around a new note) changes how tall they stand, and a
/// reveal held to the old height stops short of the rows the rebuild added.
pub(crate) fn reveal_tree_row(tree: &mut TreePane, column: Rect, m: Metrics, scale: Scale) -> bool {
    let Some(sel) = tree.selected else {
        return false;
    };
    tree.content_height = tree_content_height(tree.rows().len(), m, scale);
    let row_h = tree_row_height(m, scale);
    let pad = scale.px(TREE_PAD);
    let view = tree_column(column, m, scale, tree.status().is_some()).rows;
    let sy = scroll::reveal(
        tree.scroll_y,
        pad + sel as i32 * row_h,
        row_h,
        view.h,
        tree.content_height,
        pad,
    );
    let moved = sy != tree.scroll_y;
    tree.scroll_y = sy;
    moved
}

/// The sidebar's row grid in its column, worked out once a frame and asked per
/// row. Shared by the painter and the name field's hit-testing, so a click in the
/// field lands where its text is drawn.
pub(crate) struct TreeGrid {
    /// The rows' viewport, above any footer.
    view: Rect,
    /// Where the pill and the names end on the right.
    pill_x: i32,
    pill_w: i32,
    name_right: i32,
    row_h: i32,
    text_offset: i32,
    tree_pad: i32,
    row_pad: i32,
    inset_y: i32,
    marker_w: i32,
    indent: i32,
    scroll_y: i32,
}

/// Where one tree row stands in the window.
pub(crate) struct TreeRowGeom {
    pub top: i32,
    /// What a highlight fills, inset from the column edges and within the row.
    pub pill: Rect,
    /// The chevron column's left edge.
    pub content_x: i32,
    /// Where the name starts and must stop.
    pub name_x: i32,
    pub name_right: i32,
    pub baseline: i32,
}

impl TreeGrid {
    pub(crate) fn new(column: Rect, m: Metrics, scale: Scale, tree: &TreePane) -> Self {
        let row_h = tree_row_height(m, scale);
        let tree_pad = scale.px(TREE_PAD);
        let row_pad = scale.px(TREE_ROW_PAD);
        let scroll_y = tree.scroll_y;
        Self {
            view: tree_column(column, m, scale, tree.status().is_some()).rows,
            pill_x: column.x + tree_pad,
            pill_w: (column.w - 2 * tree_pad).max(0),
            name_right: column.x + column.w - tree_pad - row_pad,
            row_h,
            // Baseline that centers the glyph ink (ascent + descent) in the row, so
            // the label sits in the middle of its pill.
            text_offset: (row_h - (m.ascent + m.descent)) / 2 + m.ascent,
            tree_pad,
            row_pad,
            inset_y: scale.px(TREE_ROW_INSET_Y),
            marker_w: scale.px(TREE_MARKER_W),
            indent: scale.px(TREE_INDENT),
            scroll_y,
        }
    }

    /// Row idx, nested depth levels deep. Names share one column, marker_w in from
    /// the row start, whether or not a chevron is drawn, so files and folders align.
    pub(crate) fn row(&self, idx: usize, depth: usize) -> TreeRowGeom {
        let top = self.view.y + self.tree_pad + idx as i32 * self.row_h - self.scroll_y;
        let content_x = self.pill_x + self.row_pad + depth as i32 * self.indent;
        TreeRowGeom {
            top,
            pill: Rect {
                x: self.pill_x,
                y: top + self.inset_y,
                w: self.pill_w,
                h: (self.row_h - 2 * self.inset_y).max(0),
            },
            content_x,
            name_x: content_x + self.marker_w,
            name_right: self.name_right,
            baseline: top + self.text_offset,
        }
    }

    /// Whether a row at top shows in the viewport at all.
    fn shows(&self, top: i32) -> bool {
        top + self.row_h > self.view.y && top < self.view.y + self.view.h
    }
}

/// What the frame lays over the tree's rows beyond the tree's own state: how the
/// name field's caret looks, and where a dragged entry would land.
#[derive(Clone, Copy, Default)]
pub(crate) struct TreeMarks {
    pub caret: Option<CaretTone>,
    pub drop: Option<TreeDrop>,
}

/// Where a dragged entry would land if let go now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TreeDrop {
    /// In the folder on this row.
    Row(usize),
    /// At the vault's top level, which has no row of its own.
    Root,
}

/// Draw the file-tree sidebar into its column `rect`: a darker background, then
/// each visible row (a folder chevron plus the name), indented by depth and
/// offset by the tree's own scroll, then its scrollbar, and finally any footer over
/// the column's bottom. Rows do not wrap; a long name is scissored at the column's
/// edge, so nothing the sidebar draws lands outside it. The row a name is being
/// typed into is drawn as a field, and the folder a dragged entry would land in is
/// lit (the whole rows area, ringed, for the top level). Returns whether the field
/// was drawn, since a field scrolled out of the rows has no caret on screen.
///
/// A sidebar with no vault open draws nothing here; push_no_vault draws it.
pub(crate) fn push_tree(
    list: &mut DisplayList,
    fonts: &Fonts,
    tree: &TreePane,
    rect: Rect,
    scale: Scale,
    body_size: u32,
    marks: TreeMarks,
) -> bool {
    let Some(model) = &tree.tree else {
        return false;
    };
    list.push(DrawCmd::Fill {
        rect,
        color: TREE_BG,
    });
    let size = tree_font_size(body_size);
    let m = fonts.ui_metrics(size);
    let status = tree.status();
    let col = tree_column(rect, m, scale, status.is_some());
    let view = col.rows;
    let grid = TreeGrid::new(rect, m, scale, tree);
    let rows = tree.rows();
    let face = FaceKey::Ui {
        size,
        style: FontStyle::Regular,
    };
    let naming = tree.naming.as_ref().zip(tree.naming_row());
    let mut field_drawn = false;
    for (i, row) in rows.iter().enumerate() {
        let g = grid.row(i, row.depth);
        if !grid.shows(g.top) {
            continue;
        }
        if row.loading {
            // A folder the vault lane has not read yet: one muted line in place of
            // its entries, or of the whole tree before the root is read.
            let text = if row.path == model.root() {
                "Reading vault"
            } else {
                "Reading"
            };
            list.push(clip_text_x(
                text_cmd(
                    face,
                    g.name_x,
                    g.baseline,
                    g.name_right,
                    TREE_MARKER_COLOR,
                    text.to_string(),
                    m,
                ),
                rect.x,
                g.name_right,
            ));
            continue;
        }
        let field = naming.filter(|&(_, at)| at == i).map(|(n, _)| n);
        // The active row (last clicked or opened) and the mouse-hovered row both
        // read as the same soft gray pill, inset from the column edges and within
        // the row so background frames it on every side. The row being named is
        // outlined instead.
        if let Some(naming) = field {
            push_tree_field_outline(list, &g, naming.error.is_some(), scale);
        } else if marks.drop == Some(TreeDrop::Row(i)) {
            list.push(DrawCmd::RoundRect {
                rect: g.pill,
                color: PANEL_SELECTION_COLOR,
                radius: scale.px(TREE_ROW_RADIUS),
                corners: display::RoundedCorners::ALL,
            });
        } else if tree.selected == Some(i) || tree.hovered == Some(i) {
            list.push(DrawCmd::RoundRect {
                rect: g.pill,
                color: TREE_HOVER_BG,
                radius: scale.px(TREE_ROW_RADIUS),
                corners: display::RoundedCorners::ALL,
            });
        }
        // A folder's chevron is a vector shape (an anti-aliased distance field, like
        // the task check mark), left-aligned in the marker column and centered
        // vertically on the label, and dimmer than the name it points at.
        if row.is_dir {
            let chev = crate::theme::chevron_side(grid.row_h, scale);
            list.push(DrawCmd::Chevron {
                rect: Rect {
                    x: g.content_x,
                    y: g.top + (grid.row_h - chev) / 2,
                    w: chev,
                    h: chev,
                },
                color: TREE_MARKER_COLOR,
                down: row.expanded,
            });
        }
        if let Some(naming) = field {
            push_tree_field_text(list, fonts, face, &g, naming, marks.caret, scale);
            field_drawn = true;
            continue;
        }
        // A name longer than the column is cut at its edge rather than run on into
        // whatever is beside it. The pane to the right does paint over an overhang,
        // but only when it has something to paint: an empty one has no background of
        // its own, and a name is not the sidebar's to put there either way. An entry
        // the file lane is moving reads dim until it lands.
        let moving = tree
            .moving
            .as_ref()
            .is_some_and(|(_, from)| row.path.starts_with(from));
        list.push(clip_text_x(
            text_cmd(
                face,
                g.name_x,
                g.baseline,
                g.name_right,
                if moving {
                    TREE_MARKER_COLOR
                } else {
                    TREE_TEXT_COLOR
                },
                row.name.clone(),
                m,
            ),
            rect.x,
            g.name_right,
        ));
    }
    if marks.drop == Some(TreeDrop::Root) {
        let inset = grid.tree_pad / 2;
        push_ring(
            list,
            Rect {
                x: view.x + inset,
                y: view.y + inset,
                w: (view.w - 2 * inset).max(0),
                h: (view.h - 2 * inset).max(0),
            },
            scale.px(TREE_FIELD_BORDER_W).max(1),
            TREE_FIELD_BORDER,
        );
    }
    // The sidebar's own scrollbar, over the rows it scrolls (never over a footer,
    // which is pinned below them).
    push_scrollbar(
        list,
        view,
        &tree.scrollbar,
        tree.content_height,
        tree.scroll_y,
        TREE_BG,
        scale,
    );
    if let Some((footer, status)) = col.footer.zip(status) {
        push_tree_footer(list, fonts, footer, status, scale, size);
    }
    field_drawn
}

/// What the sidebar says with no vault open.
const NO_VAULT_LABEL: &str = "No vault open";

/// Draw the sidebar of a window with no vault open into its column rect: the
/// background and, where the first row would sit, opening (while a launch path
/// resolves) or NO_VAULT_LABEL, cut short with an ellipsis.
pub(crate) fn push_no_vault(
    list: &mut DisplayList,
    fonts: &Fonts,
    rect: Rect,
    (scale, body_size): (Scale, u32),
    opening: Option<&str>,
) {
    list.push(DrawCmd::Fill {
        rect,
        color: TREE_BG,
    });
    let size = tree_font_size(body_size);
    let m = fonts.ui_metrics(size);
    let face = fonts.ui_face(size, FontStyle::Regular);
    let pad = scale.px(TREE_PAD) + scale.px(TREE_ROW_PAD);
    let (left, right) = (rect.x + pad, rect.x + rect.w - pad);
    list.push(text_cmd(
        FaceKey::Ui {
            size,
            style: FontStyle::Regular,
        },
        left,
        rect.y + pad + m.ascent,
        right,
        TREE_TEXT_COLOR,
        fit_label(
            face,
            opening.unwrap_or(NO_VAULT_LABEL),
            (right - left).max(0),
        )
        .into_owned(),
        m,
    ));
}

/// The outline of the row a name is typed into: a ring in the accent color (the
/// error color while the name is refused) around the sidebar's own background.
fn push_tree_field_outline(list: &mut DisplayList, g: &TreeRowGeom, refused: bool, scale: Scale) {
    let border = scale.px(TREE_FIELD_BORDER_W).max(1);
    let radius = scale.px(TREE_ROW_RADIUS);
    list.push(DrawCmd::RoundRect {
        rect: g.pill,
        color: if refused {
            TREE_FIELD_ERROR_BORDER
        } else {
            TREE_FIELD_BORDER
        },
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: g.pill.x + border,
            y: g.pill.y + border,
            w: (g.pill.w - 2 * border).max(0),
            h: (g.pill.h - 2 * border).max(0),
        },
        color: TREE_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
}

/// The name field's text where the row's name would be, scrolled by the field's
/// own offset and cut at the name column's edges, with its selection behind it and
/// its caret over it.
fn push_tree_field_text(
    list: &mut DisplayList,
    fonts: &Fonts,
    face: FaceKey,
    g: &TreeRowGeom,
    naming: &Naming,
    caret: Option<CaretTone>,
    scale: Scale,
) {
    let m = fonts.ui_metrics(face.size());
    let measure = fonts.ui_face(face.size(), FontStyle::Regular);
    let text = naming.field.text();
    let origin = g.name_x - naming.scroll_x;
    let x_at = |at: usize| origin + shape::text_advance(measure, &text[..at]).round() as i32;
    let ink_top = g.baseline - m.ascent;
    let ink_h = m.ascent + m.descent;
    // A name the file lane is making reads dim, with no selection and no caret,
    // until the lane answers.
    let waiting = naming.sent.is_some();
    if let Some((start, end)) = naming.field.selection().filter(|_| !waiting) {
        let x0 = x_at(start).max(g.name_x);
        let x1 = x_at(end).min(g.name_right);
        if x1 > x0 {
            list.push(DrawCmd::Fill {
                rect: Rect {
                    x: x0,
                    y: ink_top,
                    w: x1 - x0,
                    h: ink_h,
                },
                color: PANEL_SELECTION_COLOR,
            });
        }
    }
    if !text.is_empty() {
        list.push(clip_text_x(
            text_cmd(
                face,
                origin,
                g.baseline,
                x_at(text.len()),
                if waiting {
                    TREE_MARKER_COLOR
                } else {
                    FOREGROUND
                },
                text.to_string(),
                m,
            ),
            g.name_x,
            g.name_right,
        ));
    }
    if let Some(tone) = caret.filter(|_| !waiting) {
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: x_at(naming.field.caret()),
                y: ink_top,
                w: scale.px(CARET_WIDTH),
                h: ink_h,
            },
            color: tone.color(),
        });
    }
}

/// Scroll the name field so its caret stays inside the name column, and so no
/// more of the column is left empty past the text than the caret needs. Run before
/// painting, after whatever moved the caret.
pub(crate) fn measure_tree_field(
    tree: &mut TreePane,
    fonts: &Fonts,
    column: Rect,
    body_size: u32,
    scale: Scale,
) {
    let size = tree_font_size(body_size);
    let m = fonts.ui_metrics(size);
    let grid = TreeGrid::new(column, m, scale, tree);
    let Some(depth) = tree.naming_row().map(|i| tree.rows()[i].depth) else {
        return;
    };
    let Some(naming) = &mut tree.naming else {
        return;
    };
    let g = grid.row(0, depth);
    let face = fonts.ui_face(size, FontStyle::Regular);
    let text = naming.field.text();
    let advance = |s: &str| shape::text_advance(face, s).round() as i32;
    naming.scroll_x = field_scroll(
        naming.scroll_x,
        advance(&text[..naming.field.caret()]),
        advance(text),
        g.name_right - g.name_x - scale.px(CARET_WIDTH),
    );
}

/// The scroll that keeps a caret caret_x into a text text_w wide inside a field
/// width wide, moving from scroll only as far as it must.
fn field_scroll(scroll: i32, caret_x: i32, text_w: i32, width: i32) -> i32 {
    let width = width.max(0);
    let scroll = scroll.min((text_w - width).max(0));
    if caret_x < scroll {
        caret_x
    } else if caret_x > scroll + width {
        caret_x - width
    } else {
        scroll
    }
}

/// The text offset in the name field nearest window x px, for a press or a drag in
/// the field. None when no name is being typed or its row is not listed.
pub(crate) fn tree_field_offset_at(
    tree: &TreePane,
    fonts: &Fonts,
    column: Rect,
    body_size: u32,
    scale: Scale,
    px: f32,
) -> Option<usize> {
    let naming = tree.naming.as_ref()?;
    let depth = tree.rows()[tree.naming_row()?].depth;
    let size = tree_font_size(body_size);
    let grid = TreeGrid::new(column, fonts.ui_metrics(size), scale, tree);
    let x = px - (grid.row(0, depth).name_x - naming.scroll_x) as f32;
    let face = fonts.ui_face(size, FontStyle::Regular);
    let text = naming.field.text();
    let mut best = (0, f32::INFINITY);
    for at in grapheme::graphemes(text)
        .map(|(at, _)| at)
        .chain(std::iter::once(text.len()))
    {
        let d = (shape::text_advance(face, &text[..at]) - x).abs();
        if d < best.1 {
            best = (at, d);
        }
    }
    Some(best.0)
}

/// A thin outline of rect, t thick, inside its edges.
fn push_ring(list: &mut DisplayList, rect: Rect, t: i32, color: u32) {
    let edges = [
        Rect { h: t, ..rect },
        Rect {
            y: rect.y + rect.h - t,
            h: t,
            ..rect
        },
        Rect { w: t, ..rect },
        Rect {
            x: rect.x + rect.w - t,
            w: t,
            ..rect
        },
    ];
    for rect in edges {
        list.push(DrawCmd::Fill { rect, color });
    }
}

/// Why something done in the tree did not happen, in a note just under the row it
/// concerns: a refused name under its field, or a refused move under the entry
/// that stayed put. It floats over the rows below and may reach past the sidebar
/// into the pane beside it, so it is pushed after the panes.
pub(crate) fn push_tree_note(
    list: &mut DisplayList,
    fonts: &Fonts,
    tree: &TreePane,
    column: Rect,
    scale: Scale,
    body_size: u32,
) {
    let note = match (&tree.naming, &tree.notice) {
        (Some(naming), _) => naming.error.as_deref().zip(tree.naming_row()),
        (None, Some(notice)) => Some(notice.text.as_str()).zip(tree.index_of(&notice.path)),
        (None, None) => None,
    };
    let Some((error, at)) = note else {
        return;
    };
    let size = tree_font_size(body_size);
    let m = fonts.ui_metrics(size);
    let grid = TreeGrid::new(column, m, scale, tree);
    let g = grid.row(at, tree.rows()[at].depth);
    if !grid.shows(g.top) {
        return;
    }
    let face = FaceKey::Ui {
        size,
        style: FontStyle::Regular,
    };
    let text_w = shape::text_advance(fonts.ui_face(size, FontStyle::Regular), error).ceil() as i32;
    let (pad_x, pad_y) = (
        scale.px(TREE_FIELD_NOTE_PAD_X),
        scale.px(TREE_FIELD_NOTE_PAD_Y),
    );
    let border = scale.px(TREE_FIELD_BORDER_W).max(1);
    let radius = scale.px(TREE_ROW_RADIUS);
    let note = Rect {
        x: g.pill.x,
        y: g.pill.y + g.pill.h + scale.px(TREE_FIELD_NOTE_GAP),
        w: text_w + 2 * pad_x,
        h: m.ascent + m.descent + 2 * pad_y,
    };
    list.push(DrawCmd::RoundRect {
        rect: note,
        color: TREE_FIELD_ERROR_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: note.x + border,
            y: note.y + border,
            w: note.w - 2 * border,
            h: note.h - 2 * border,
        },
        color: MENU_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
    let x = note.x + pad_x;
    list.push(text_cmd(
        face,
        x,
        note.y + pad_y + m.ascent,
        x + text_w,
        PALETTE_TEXT,
        error.to_string(),
        m,
    ));
}

/// The name of a tree entry being dragged, in a small panel that follows the
/// pointer from just below and to its right, so it never hides the row the
/// pointer is over.
pub(crate) fn push_tree_drag_label(
    list: &mut DisplayList,
    fonts: &Fonts,
    name: &str,
    pointer: (f32, f32),
    scale: Scale,
    body_size: u32,
) {
    let size = tree_font_size(body_size);
    let m = fonts.ui_metrics(size);
    let face = FaceKey::Ui {
        size,
        style: FontStyle::Regular,
    };
    let text_w = shape::text_advance(fonts.ui_face(size, FontStyle::Regular), name).ceil() as i32;
    let (pad_x, pad_y) = (
        scale.px(TREE_FIELD_NOTE_PAD_X),
        scale.px(TREE_FIELD_NOTE_PAD_Y),
    );
    let border = scale.px(MENU_BORDER_W).max(1);
    let radius = scale.px(TREE_ROW_RADIUS);
    let offset = scale.px(TREE_DRAG_LABEL_OFFSET);
    let panel = Rect {
        x: pointer.0.round() as i32 + offset,
        y: pointer.1.round() as i32 + offset,
        w: text_w + 2 * pad_x,
        h: m.ascent + m.descent + 2 * pad_y,
    };
    list.push(DrawCmd::RoundRect {
        rect: panel,
        color: MENU_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: panel.x + border,
            y: panel.y + border,
            w: panel.w - 2 * border,
            h: panel.h - 2 * border,
        },
        color: MENU_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
    let x = panel.x + pad_x;
    list.push(text_cmd(
        face,
        x,
        panel.y + pad_y + m.ascent,
        x + text_w,
        MENU_TEXT,
        name.to_string(),
        m,
    ));
}

/// Draw the sidebar footer: a divider across its top and the muted `status` line. The
/// strip is filled first, so it hides a row scrolled beneath it.
fn push_tree_footer(
    list: &mut DisplayList,
    fonts: &Fonts,
    footer: Rect,
    status: &str,
    scale: Scale,
    size: u32,
) {
    let m = fonts.ui_metrics(size);
    list.push(DrawCmd::Fill {
        rect: footer,
        color: TREE_BG,
    });
    list.push(DrawCmd::Fill {
        rect: Rect {
            h: scale.px(1).max(1),
            ..footer
        },
        color: SPLITTER_COLOR,
    });
    let pad = scale.px(TREE_PAD) + scale.px(TREE_ROW_PAD);
    let x = footer.x + pad;
    let right = footer.x + footer.w - pad;
    let face = fonts.ui_face(size, FontStyle::Regular);
    list.push(text_cmd(
        FaceKey::Ui {
            size,
            style: FontStyle::Regular,
        },
        x,
        footer.y + (footer.h - (m.ascent + m.descent)) / 2 + m.ascent,
        right,
        TREE_MARKER_COLOR,
        fit_label(face, status, (right - x).max(0)).into_owned(),
        m,
    ));
}

/// The pixel height of the top bar: the body line height plus vertical padding
/// above and below, matching how a tree row is sized. Shared by the layout (which
/// reserves it) and the painter so they agree.
pub(crate) fn top_bar_height(m: Metrics, scale: Scale) -> i32 {
    (m.line_height + 2 * scale.px(TAB_VPAD)).max(1)
}

/// One tab's geometry within a strip, index-aligned with the strip's tabs and shared
/// by the painter and the pointer hit-testing. The slot is the strip's full height,
/// so a press at the strip's top edge, above the drawn tab, still lands on it.
#[derive(Clone, Copy)]
pub(crate) struct TabHit {
    pub rect: Rect,
    pub close: Rect,
}

/// The paint inputs for one pane's tab strip: where it sits, its tabs (label,
/// unsaved flag, pinned flag), the active index, and what the pointer is over: a tab
/// body (`hovered`), a tab's close glyph (`close_hover`), or the new-tab button
/// (`new_hover`).
pub(crate) struct TabStrip<'a> {
    pub rect: Rect,
    pub tabs: &'a [TabView<'a>],
    pub active: usize,
    pub hovered: Option<usize>,
    pub close_hover: Option<usize>,
    pub new_hover: bool,
    /// How far the tab run is scrolled left, in device pixels, when the tabs
    /// overflow the strip. Zero while they all fit.
    pub scroll_x: i32,
    /// The tab being dragged to reorder, if any: it lifts out of the run (leaving a
    /// gap) and follows the pointer.
    pub drag: Option<TabDragView>,
}

/// A tab lifted for a drag-reorder: which tab (its index in the current order) and
/// the left edge it floats at, in device pixels before clamping into the strip.
pub(crate) struct TabDragView {
    pub tab: usize,
    pub left: i32,
}

/// The part of the bar's height a tab is drawn in: `rect` below the gap that keeps
/// the tabs clear of the header. The labels and the buttons center in it.
fn tab_band(rect: Rect, scale: Scale) -> Rect {
    let gap = scale.px(TAB_TOP_GAP).min(rect.h);
    Rect {
        y: rect.y + gap,
        h: rect.h - gap,
        ..rect
    }
}

/// One strip's tab geometry, derived from the strip width and which tabs are
/// pinned. A pinned tab takes the fixed compact `pinned_w`; the unpinned tabs share
/// `unpinned_w`, which shrinks from `TAB_MAX_W` toward `TAB_MIN_W` over whatever
/// space the pins leave, so freeing a tab to a pin widens the rest. Below the floor
/// the run overflows and the strip scrolls, so `content` (the tabs' total width)
/// exceeds `avail` (the strip minus the reserved new-tab lane). The scroll clamp
/// turns that difference into the overflow (see [`crate::platform::scroll::clamp`]).
#[derive(Clone, Copy)]
pub(crate) struct TabLayout {
    /// The fixed compact width of a pinned tab.
    pub pinned_w: i32,
    /// The shared width of an unpinned tab.
    pub unpinned_w: i32,
    /// The tabs' total width, pinned and unpinned summed.
    pub content: i32,
    /// The visible tab lane: the strip minus the reserved new-tab (+) button.
    pub avail: i32,
}

impl TabLayout {
    /// The right edge of the visible tab lane, where the pinned new-tab button
    /// begins; tabs are culled and their labels scissored to `[strip.x, this)`.
    pub(crate) fn viewport_right(&self, strip: Rect) -> i32 {
        strip.x + self.avail
    }

    /// The width tab `i` takes: the compact pinned width for a pinned tab, else the
    /// shared unpinned width.
    fn width_of(&self, tabs: &[TabView], i: usize) -> i32 {
        if tabs.get(i).is_some_and(|t| t.hold == Hold::Pinned) {
            self.pinned_w
        } else {
            self.unpinned_w
        }
    }

    /// Tab `i`'s left offset from the strip's left (before scroll) and its width,
    /// summing the widths of the tabs before it. For the reveal that scrolls a tab
    /// into view, where the run is variable-width so a tab's slot is not `i * width`.
    pub(crate) fn tab_span(&self, tabs: &[TabView], i: usize) -> (i32, i32) {
        let start = (0..i).map(|k| self.width_of(tabs, k)).sum();
        (start, self.width_of(tabs, i))
    }
}

/// Lay the tabs of `strip` out, reserving a lane at the right for the
/// always-reachable new-tab button. Each pinned tab takes the fixed compact width;
/// the unpinned tabs share what the pins leave, shrinking between the ceiling and
/// the floor. Shared by the painter, the hit-testing, and the scroll clamp so all
/// three agree on the widths and the scroll range.
pub(crate) fn tab_layout(strip: Rect, tabs: &[TabView], scale: Scale) -> TabLayout {
    let new_lane = scale.px(TAB_CLOSE_GAP) + scale.px(TAB_NEW_W);
    let avail = (strip.w - new_lane).max(0);
    let pinned_w = scale.px(TAB_PINNED_W);
    let pinned_count = tabs.iter().filter(|t| t.hold == Hold::Pinned).count() as i32;
    let unpinned_count = tabs.len() as i32 - pinned_count;
    let pinned_total = pinned_w * pinned_count;
    // The unpinned tabs share the space the pins leave; a strip that is all pins
    // has none to share, and its width goes unused.
    let unpinned_w = if unpinned_count == 0 {
        0
    } else {
        ((avail - pinned_total).max(0) / unpinned_count)
            .clamp(scale.px(TAB_MIN_W), scale.px(TAB_MAX_W))
    };
    TabLayout {
        pinned_w,
        unpinned_w,
        content: pinned_total + unpinned_w * unpinned_count,
        avail,
    }
}

/// The new-tab (+) button's box: just past the last tab while the tabs fit, or
/// pinned at the right of the strip once they overflow and scroll under it, so it
/// stays reachable. Shared by the painter and the hit-testing.
pub(crate) fn new_tab_button_rect(strip: Rect, layout: TabLayout, scale: Scale) -> Rect {
    let gap = scale.px(TAB_CLOSE_GAP);
    let side = scale.px(TAB_NEW_W);
    let x = strip.x + layout.content.min(layout.avail) + gap;
    let band = tab_band(strip, scale);
    Rect {
        x,
        y: band.y + (band.h - side) / 2,
        w: side,
        h: side,
    }
}

/// Truncate `label` with a trailing ellipsis until it fits `max_w` pixels in
/// `face`; a label that already fits is borrowed through unchanged.
pub(crate) fn fit_label<'a>(face: &Face, label: &'a str, max_w: i32) -> Cow<'a, str> {
    if shape::text_advance(face, label) as i32 <= max_w {
        return Cow::Borrowed(label);
    }
    let ellipsis = '…';
    let budget = (max_w - shape::text_advance(face, "…") as i32).max(0);
    let mut out = String::new();
    for ch in label.chars() {
        out.push(ch);
        if shape::text_advance(face, &out) as i32 > budget {
            out.pop();
            break;
        }
    }
    out.push(ellipsis);
    Cow::Owned(out)
}

/// The tabs of one strip (see [`tab_layout`]), laid left to right from `strip.x`
/// and shifted left by `scroll_x`. A pinned tab takes the compact width and the
/// rest share theirs, so the run is variable-width and each tab starts where the
/// one before it ends. The result stays index-aligned with `tabs`: a tab scrolled
/// out of view keeps its slot with an off-strip rect, so the painter and the
/// hit-testing cull it by position against the viewport. Shared by both so a click
/// lands where the eye expects.
pub(crate) fn tab_rects(strip: Rect, tabs: &[TabView], scale: Scale, scroll_x: i32) -> Vec<TabHit> {
    let edge = scale.px(TAB_CLOSE_EDGE);
    let close = scale.px(TAB_CLOSE_W);
    let layout = tab_layout(strip, tabs, scale);
    let band = tab_band(strip, scale);
    let mut out = Vec::with_capacity(tabs.len());
    let mut x = strip.x - scroll_x;
    for i in 0..tabs.len() {
        let w = layout.width_of(tabs, i);
        let rect = Rect {
            x,
            y: strip.y,
            w,
            h: strip.h,
        };
        let close_rect = Rect {
            x: rect.x + w - edge - close,
            y: band.y + (band.h - close) / 2,
            w: close,
            h: close,
        };
        out.push(TabHit {
            rect,
            close: close_rect,
        });
        x += w;
    }
    out
}

/// Where a dragged tab should sit in this strip given pointer x `px`: the count of
/// tabs whose horizontal midpoint the pointer has passed. Comparing against the
/// neighbors' midpoints (not the dragged tab's own slot) keeps a reorder from
/// oscillating when tabs differ in width. `dragged` is the dragged tab's own index
/// when it lives in this strip (its slot is skipped, so the result indexes the run
/// with it removed, exactly where it reinserts); pass `None` when dropping a tab in
/// from the other pane, where every tab counts.
pub(crate) fn tab_drop_index(tabs: &[TabHit], dragged: Option<usize>, px: f32) -> usize {
    let mut target = 0;
    for (k, t) in tabs.iter().enumerate() {
        if dragged == Some(k) {
            continue;
        }
        let mid = t.rect.x as f32 + t.rect.w as f32 / 2.0;
        if px > mid {
            target += 1;
        }
    }
    target
}

/// The shared drawing context for the chrome's helpers, the header, the top bar and
/// the vault rail: the fonts, display scale, and body size everything in them is
/// measured and drawn at. Bundled so the helpers thread one context.
pub(crate) struct BarCtx<'a> {
    pub(crate) fonts: &'a Fonts,
    pub(crate) scale: Scale,
    pub(crate) body_size: u32,
}

impl<'a> BarCtx<'a> {
    pub(crate) fn new(fonts: &'a Fonts, scale: Scale, body_size: u32) -> Self {
        Self {
            fonts,
            scale,
            body_size,
        }
    }

    pub(crate) fn metrics(&self) -> Metrics {
        self.fonts.ui_metrics(self.body_size)
    }

    fn regular(&self) -> FaceKey {
        FaceKey::Ui {
            size: self.body_size,
            style: FontStyle::Regular,
        }
    }

    fn italic(&self) -> FaceKey {
        FaceKey::Ui {
            size: self.body_size,
            style: FontStyle::Italic,
        }
    }
}

/// Draw the top bar: a line along the panes' tops, and each pane's tab strip. The
/// active tab shares its pane's background and outline, and no line parts the bar
/// from the sidebar, so the panes stand out.
pub(crate) fn push_top_bar(
    list: &mut DisplayList,
    ctx: &BarCtx,
    bar: Rect,
    strips: [Option<TabStrip>; 2],
    splitters: [Option<Rect>; 2],
) {
    list.push(DrawCmd::Fill {
        rect: bar,
        color: TOP_BAR_BG,
    });
    let line = ctx.scale.px(1).max(1);
    if let Some(first) = strips.iter().flatten().map(|s| s.rect.x).min() {
        let x = (first - line).max(bar.x);
        list.push(DrawCmd::Fill {
            rect: Rect {
                x,
                y: bar.y + bar.h - line,
                w: bar.x + bar.w - x,
                h: line,
            },
            color: SPLITTER_COLOR,
        });
    }
    for splitter in splitters.into_iter().flatten() {
        push_pane_corners(list, ctx.scale, bar, &strips, splitter);
    }
    for strip in strips.into_iter().flatten() {
        push_tab_strip(list, ctx, &strip, bar.x);
    }
}

/// Round the pane corners that meet at the divider in `splitter`, unless the active
/// tab stands there. A strip scrolled under its left edge carries the divider up
/// through the bar instead, to mark where its tabs go under.
fn push_pane_corners(
    list: &mut DisplayList,
    scale: Scale,
    bar: Rect,
    strips: &[Option<TabStrip>; 2],
    splitter: Rect,
) {
    let divider = crate::pane::divider_line(splitter, scale);
    let strips = || strips.iter().flatten();
    let Some(strip) = strips().find(|s| s.rect.x == divider.x + divider.w) else {
        return;
    };
    if strip.scroll_x > 0 {
        list.push(DrawCmd::Fill {
            rect: Rect {
                y: bar.y,
                h: bar.h,
                ..divider
            },
            color: SPLITTER_COLOR,
        });
        return;
    }
    let radius = scale.px(TAB_RADIUS);
    // The tab's own curve reaches a radius left of it, and the corner a radius right
    // of the divider.
    if joined_tab_x(strip, scale).is_some_and(|x| x - strip.rect.x < 2 * radius) {
        return;
    }
    let y = bar.y + bar.h - divider.w;
    let mut curve = |x: i32, inner_x: i32, corner: display::Corner| {
        list.push(DrawCmd::Fillet {
            rect: Rect {
                x: inner_x,
                y: y + divider.w,
                w: radius - divider.w,
                h: radius - divider.w,
            },
            color: SPLITTER_COLOR,
            corner,
        });
        list.push(DrawCmd::Fillet {
            rect: Rect {
                x,
                y,
                w: radius,
                h: radius,
            },
            color: TOP_BAR_BG,
            corner,
        });
    };
    curve(divider.x, divider.x + divider.w, display::Corner::TopLeft);
    if strips().any(|s| s.rect.x + s.rect.w == splitter.x) {
        let x = divider.x + divider.w - radius;
        curve(x, x, display::Corner::TopRight);
    }
}

/// The light behind a button of the bar under the pointer, over the surface `behind`.
pub(crate) fn push_button_light(list: &mut DisplayList, ctx: &BarCtx, rect: Rect, behind: u32) {
    list.push(DrawCmd::RoundRect {
        rect,
        color: pixel::tint(behind, TAB_BUTTON_HOVER_INK, TAB_BUTTON_HOVER_COVER),
        radius: ctx.scale.px(TAB_BUTTON_RADIUS),
        corners: display::RoundedCorners::ALL,
    });
}

/// A small rounded button with `glyph` centered in it (the tab close × and the
/// new-tab +), lit while the pointer is on it: `lit` is then the surface behind it.
fn push_glyph_button(
    list: &mut DisplayList,
    ctx: &BarCtx,
    box_: Rect,
    glyph: &str,
    lit: Option<u32>,
) {
    if let Some(behind) = lit {
        push_button_light(list, ctx, box_, behind);
    }
    let m = ctx.metrics();
    let gw =
        shape::text_advance(ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular), glyph) as i32;
    list.push(text_cmd(
        ctx.regular(),
        box_.x + (box_.w - gw) / 2,
        box_.y + (box_.h - (m.ascent + m.descent)) / 2 + m.ascent,
        box_.x + box_.w,
        if lit.is_some() {
            TAB_ACTIVE_TEXT
        } else {
            TAB_INACTIVE_TEXT
        },
        glyph.to_string(),
        m,
    ));
}

/// The pin badge a pinned tab wears where the close cross would be, so the click that
/// lands there unpins it. `bright` inks it in the active tab's text color, and `lit`
/// is the surface behind it while the pointer is on it.
fn push_pin_badge(
    list: &mut DisplayList,
    ctx: &BarCtx,
    box_: Rect,
    bright: bool,
    lit: Option<u32>,
) {
    if let Some(behind) = lit {
        push_button_light(list, ctx, box_, behind);
    }
    let inset = ctx.scale.px(2);
    let side = (box_.w.min(box_.h) - 2 * inset).max(1);
    list.push(DrawCmd::Pin {
        rect: Rect {
            x: box_.x + (box_.w - side) / 2,
            y: box_.y + (box_.h - side) / 2,
            w: side,
            h: side,
        },
        color: if bright {
            TAB_ACTIVE_TEXT
        } else {
            TAB_INACTIVE_TEXT
        },
    });
}

/// The left edge the lifted tab is drawn at while it follows the pointer: kept inside
/// the visible lane.
fn lifted_tab_x(strip: &TabStrip, layout: TabLayout, drag: &TabDragView) -> i32 {
    let width = layout.width_of(strip.tabs, drag.tab);
    let max = (layout.viewport_right(strip.rect) - width).max(strip.rect.x);
    drag.left.clamp(strip.rect.x, max)
}

/// The left edge of the tab drawn joined to the pane: the lifted one while a tab is
/// dragged, else the active one. None for a pane with no tabs.
fn joined_tab_x(strip: &TabStrip, scale: Scale) -> Option<i32> {
    let layout = tab_layout(strip.rect, strip.tabs, scale);
    if let Some(drag) = &strip.drag {
        return Some(lifted_tab_x(strip, layout, drag));
    }
    strip.tabs.get(strip.active)?;
    let (start, _) = layout.tab_span(strip.tabs, strip.active);
    Some(strip.rect.x - strip.scroll_x + start)
}

/// Draw one pane's tabs and its new-tab button (see [`push_top_bar`]). The tabs
/// are scissored to the viewport `[strip.x, viewport_right)`, so a scrolled run
/// slides under the strip's edges and the pinned + button; a tab fully outside it
/// is skipped. `bar_x` is the bar's left edge.
fn push_tab_strip(list: &mut DisplayList, ctx: &BarCtx, strip: &TabStrip, bar_x: i32) {
    let scale = ctx.scale;
    let layout = tab_layout(strip.rect, strip.tabs, scale);
    let tabs = tab_rects(strip.rect, strip.tabs, scale, strip.scroll_x);
    let band = tab_band(strip.rect, scale);
    let vpad = scale.px(TAB_VPAD);
    let divider = scale.px(1).max(1);
    let clip = [strip.rect.x, layout.viewport_right(strip.rect)];
    let visible = |t: &TabHit| t.rect.x < clip[1] && t.rect.x + t.rect.w > clip[0];
    let dragged = strip.drag.as_ref().map(|d| d.tab);
    let is_active = |i: usize| i == strip.active;
    for (i, tab) in tabs.iter().enumerate() {
        // The dragged tab lifts out of the run and is drawn floating below, leaving
        // a gap here; a tab scrolled out of the viewport draws nothing.
        if dragged == Some(i) || !visible(tab) {
            continue;
        }
        let active = is_active(i);
        let hovered = strip.hovered == Some(i);
        // A hairline between two resting tabs, but never touching the active or
        // hovered tab, nor the gap a lifted tab left behind, and clipped to the
        // viewport so it does not draw under the + button.
        if !active
            && !hovered
            && i + 1 < tabs.len()
            && dragged != Some(i + 1)
            && !is_active(i + 1)
            && strip.hovered != Some(i + 1)
        {
            let x = tab.rect.x + tab.rect.w - divider;
            if x >= clip[0] && x + divider <= clip[1] {
                list.push(DrawCmd::Fill {
                    rect: Rect {
                        x,
                        y: band.y + vpad,
                        w: divider,
                        h: (band.h - 2 * vpad).max(1),
                    },
                    color: SPLITTER_COLOR,
                });
            }
        }
        let Some(view) = strip.tabs.get(i) else {
            continue;
        };
        push_tab_body(
            list,
            ctx,
            tab,
            view,
            active,
            hovered,
            strip.close_hover == Some(i),
            clip,
            bar_x,
        );
    }
    // Tabs that go under the lane's right edge are cut there, so a line marks it.
    if layout.content - strip.scroll_x > layout.avail {
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: clip[1],
                w: divider,
                ..strip.rect
            },
            color: SPLITTER_COLOR,
        });
    }
    // The new-tab (+) button: after the last tab, or pinned at the strip's right
    // once the tabs overflow.
    let plus = new_tab_button_rect(strip.rect, layout, scale);
    if plus.x + plus.w <= strip.rect.x + strip.rect.w {
        let lit = strip.new_hover.then_some(TOP_BAR_BG);
        push_glyph_button(list, ctx, plus, "+", lit);
    }
    // The floating dragged tab, drawn last so it rides over its neighbors and the
    // + button. It follows the pointer, clamped to stay within the visible lane.
    if let Some(d) = &strip.drag
        && let (Some(tab), Some(view)) = (tabs.get(d.tab), strip.tabs.get(d.tab))
    {
        let dx = lifted_tab_x(strip, layout, d) - tab.rect.x;
        let floated = TabHit {
            rect: Rect {
                x: tab.rect.x + dx,
                ..tab.rect
            },
            close: Rect {
                x: tab.close.x + dx,
                ..tab.close
            },
        };
        // The float rides above the run, clipped to the whole strip so it is not
        // cut at the + lane it may overlap.
        push_tab_body(
            list,
            ctx,
            &floated,
            view,
            true,
            false,
            false,
            [strip.rect.x, strip.rect.x + strip.rect.w],
            bar_x,
        );
    }
}

/// Draw the active tab over its slot `rect`, open at the bottom and curving out into
/// the pane's top line where there is room. Its left line sits just outside the slot,
/// on the pane's divider for the first tab. A side under `clip`'s edge is cut straight,
/// and so is the left one where the pane has no divider and starts at the bar's own
/// edge, `bar_x`.
fn push_joined_tab(list: &mut DisplayList, scale: Scale, rect: Rect, clip: [i32; 2], bar_x: i32) {
    let line = scale.px(1).max(1);
    let radius = scale.px(TAB_RADIUS);
    let band = tab_band(rect, scale);
    let (left, right) = (rect.x - line, rect.x + rect.w);
    let cut_left = rect.x < clip[0] || left < bar_x;
    let cut_right = right > clip[1];
    let x0 = if cut_left { clip[0] } else { left };
    let x1 = right.min(clip[1]);
    let corners = display::RoundedCorners {
        top_left: !cut_left,
        top_right: !cut_right,
        bottom_left: false,
        bottom_right: false,
    };
    let inner_x0 = if cut_left { x0 } else { x0 + line };
    let inner_x1 = if cut_right { x1 } else { x1 - line };
    if inner_x1 <= inner_x0 {
        return;
    }
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: x0,
            w: x1 - x0,
            ..band
        },
        color: SPLITTER_COLOR,
        radius,
        corners,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: inner_x0,
            y: band.y + line,
            w: inner_x1 - inner_x0,
            h: band.h - line,
        },
        color: TAB_ACTIVE_BG,
        radius: radius - line,
        corners,
    });
    let y = band.y + band.h - line - radius;
    let mut foot = |x: i32, inner_x: i32, corner: display::Corner| {
        for (x, side, color) in [
            (x, radius, SPLITTER_COLOR),
            (inner_x, radius + line, TAB_ACTIVE_BG),
        ] {
            list.push(DrawCmd::Fillet {
                rect: Rect {
                    x,
                    y,
                    w: side,
                    h: side,
                },
                color,
                corner,
            });
        }
    };
    if left - radius >= clip[0] {
        foot(left - radius, left - radius, display::Corner::BottomRight);
    }
    if !cut_right {
        foot(right, right - line, display::Corner::BottomLeft);
    }
}

/// Draw the pill behind a hovered tab that is not the active one, inside its slot
/// `rect` and cut straight where the slot goes under an edge of `clip`.
fn push_hovered_tab(list: &mut DisplayList, scale: Scale, rect: Rect, clip: [i32; 2]) {
    let line = scale.px(1).max(1);
    let inset = scale.px(TAB_HOVER_INSET);
    let band = tab_band(rect, scale);
    let (left, right) = (rect.x + inset, rect.x + rect.w - line - inset);
    let (x0, x1) = (left.max(clip[0]), right.min(clip[1]));
    if x1 <= x0 {
        return;
    }
    let (on_left, on_right) = (left >= clip[0], right <= clip[1]);
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: x0,
            y: band.y + inset,
            w: x1 - x0,
            h: (band.h - line - 2 * inset).max(1),
        },
        color: TAB_HOVER_BG,
        radius: scale.px(TAB_HOVER_RADIUS),
        corners: display::RoundedCorners {
            top_left: on_left,
            top_right: on_right,
            bottom_left: on_left,
            bottom_right: on_right,
        },
    });
}

/// Draw one tab's contents: its active or hover background, the unsaved dot in the
/// padding before the label, the label, and the close slot's glyph: a pin badge when
/// the tab is pinned, else the close cross on the active or hovered tab. A pin owns
/// the slot outright, since a pinned tab shows a pin badge in place of its close
/// cross and cannot be closed by the click there. The inter-tab hairline is
/// the strip's business, not a tab's, so it stays out of here. Everything is
/// scissored to `clip` (a window x-range): the background is cut at it, the label
/// glyphs slide under its edges, and the close box, pin, or dot draws only while it
/// sits wholly inside, so a scrolled tab never spills past the viewport.
#[allow(clippy::too_many_arguments)]
fn push_tab_body(
    list: &mut DisplayList,
    ctx: &BarCtx,
    tab: &TabHit,
    view: &TabView,
    active: bool,
    hovered: bool,
    close_hover: bool,
    clip: [i32; 2],
    bar_x: i32,
) {
    let scale = ctx.scale;
    let m = ctx.metrics();
    let pad = scale.px(TAB_PAD_X);
    if active {
        push_joined_tab(list, scale, tab.rect, clip, bar_x);
    } else if hovered {
        push_hovered_tab(list, scale, tab.rect, clip);
    }
    let color = if active || hovered {
        TAB_ACTIVE_TEXT
    } else {
        TAB_INACTIVE_TEXT
    };
    let band = tab_band(tab.rect, scale);
    let baseline = band.y + (band.h - (m.ascent + m.descent)) / 2 + m.ascent;
    // The label is cut at the gap before the close box, and never drawn past the
    // viewport, so a long name fills the space and slides under both edges.
    let label_right = (tab.close.x - scale.px(TAB_CLOSE_GAP)).min(clip[1]);
    let face = if view.hold == Hold::Preview {
        ctx.italic()
    } else {
        ctx.regular()
    };
    let label_x = tab.rect.x + pad;
    let label_w = shape::text_advance(ctx.fonts.face_for(face), view.label).ceil() as i32;
    let label_clip = label_clip(
        label_x,
        label_x + label_w,
        clip[0],
        label_right,
        scale.px(TAB_LABEL_FADE),
    );
    let label = view.label.to_string();
    list.push(clip_text(
        text_cmd(face, label_x, baseline, label_right, color, label, m),
        label_clip,
    ));
    if view.gone {
        // The line stops halfway into a fade, where the letters it strikes are faint.
        let x0 = label_x.max(clip[0]) + i32::from(label_clip.fade_left) / 2;
        let x1 = (label_x + label_w).min(label_right) - i32::from(label_clip.fade_right) / 2;
        if x1 > x0 {
            list.push(DrawCmd::Fill {
                rect: Rect {
                    x: x0,
                    y: baseline - m.ascent / 3,
                    w: x1 - x0,
                    h: (ctx.body_size as i32 / 14).max(1),
                },
                color,
            });
        }
    }
    // The dot, the close box and the pin are small, so they show only while wholly
    // inside the viewport.
    if view.unsaved {
        let dot = scale.px(TAB_UNSAVED_DOT);
        let rect = Rect {
            x: tab.rect.x + (pad - dot) / 2,
            y: band.y + (band.h - dot) / 2,
            w: dot,
            h: dot,
        };
        if rect.x >= clip[0] && rect.x + rect.w <= clip[1] {
            list.push(DrawCmd::RoundRect {
                rect,
                color: TAB_UNSAVED_COLOR,
                radius: dot / 2,
                corners: display::RoundedCorners::ALL,
            });
        }
    }
    // A pin badge stands where the close cross would, so the click there unpins the
    // tab.
    let close_in = tab.close.x >= clip[0] && tab.close.x + tab.close.w <= clip[1];
    let lit = close_hover.then_some(if active { TAB_ACTIVE_BG } else { TAB_HOVER_BG });
    if view.hold == Hold::Pinned {
        if close_in {
            push_pin_badge(list, ctx, tab.close, active || close_hover, lit);
        }
    } else if (active || hovered) && close_in {
        push_glyph_button(list, ctx, tab.close, "×", lit);
    }
}

/// Build the frame as a display list in screen (post-scroll) pixels: background,
/// code-block panels, inline-code panels, the selection highlight, the text (run
/// by run, in each run's face and color, with markers collapsed or revealed as
/// the layout decided), and the caret, in that stacking order. Pure CPU work over
/// the layout and rope, with no Wayland or `State` dependency. Off-screen lines
/// and spans are skipped, so the list (and the cost) track the viewport, not the
/// document.
pub(crate) fn build_display_list(
    fonts: &Fonts,
    layout: &Layout,
    rope: &crate::rope::Rope,
    p: &PaintParams,
) -> DisplayList {
    let mut list = DisplayList::new();
    build_display_list_into(&mut list, fonts, layout, rope, p);
    list
}

/// [`build_display_list`] appending into `list`, so the window's frame is composed
/// in one buffer instead of a Vec per pane that is then copied in.
pub(crate) fn build_display_list_into(
    list: &mut DisplayList,
    fonts: &Fonts,
    layout: &Layout,
    rope: &crate::rope::Rope,
    p: &PaintParams,
) {
    let mut painter = Painter::new(list, fonts, layout, rope, p);
    // Bottom-to-top stacking order. This sequence is also the damage-diff order,
    // so the passes must run in exactly this order; each is one method below.
    painter.background();
    painter.code_block_panels();
    painter.inline_code_panels();
    if let Some((start, end)) = p.selection {
        painter.selection(start, end);
    }
    if let Some(diff) = &p.diff {
        painter.diff(diff);
    }
    if let Some(find) = &p.find {
        painter.find_matches(find);
    }
    painter.text();
    if let Some(button) = p.table_hover {
        painter.table_button(button);
    }
    if let Some(caret) = &p.caret {
        painter.caret(caret);
    }
    // The chrome floats over the content, so it goes last: the scrollbar, then the
    // find bar and the match ticks that share the bar's lane.
    painter.scrollbar(p.scrollbar, p.content_height);
    if let Some(find) = &p.find {
        painter.find_ticks(find, p.content_height);
        painter.find_bar(find);
    }
}

/// Accumulates one frame's display list from the layout and rope. The read-only
/// context (`fonts`/`layout`/`rope`) plus the viewport (`scroll_y` and the column
/// `view`) and the content's left edge are held once so each pass reads them
/// without re-plumbing; [`Self::screen`] and [`Self::push_text`] fold the
/// shift-and-cull and measure-then-emit patterns the passes repeat.
///
/// Everything here is in window pixels: the layout bakes the column's origin into
/// its positions (see `EditorPane::ensure_window`), so a pass culls against `view`'s
/// band and pins its chrome to `view`'s edges, and a pane that is not the top-left
/// one lands where it looks.
struct Painter<'a> {
    list: &'a mut DisplayList,
    fonts: &'a Fonts,
    layout: &'a Layout,
    rope: &'a crate::rope::Rope,
    scroll_y: i32,
    /// The pane's column in window pixels.
    view: Rect,
    /// The content's left edge (the column's inner margin). Text, panels, and
    /// images hang off this so a pane's content sits in its own column.
    left: i32,
    /// The display scale, so each pixel constant scales to device pixels.
    scale: Scale,
    /// Device-pixel body font size, for chrome sized off the body.
    body_size: u32,
    /// The heading whose fold chevron the pointer is over, by logical-line start.
    fold_hover: Option<usize>,
}

impl<'a> Painter<'a> {
    fn new(
        list: &'a mut DisplayList,
        fonts: &'a Fonts,
        layout: &'a Layout,
        rope: &'a crate::rope::Rope,
        p: &PaintParams,
    ) -> Self {
        // Roughly a few commands per visual line (panel, runs, decorations) plus the
        // background and caret; reserving up front beats growing the list mid-build.
        list.reserve(layout.lines().len() * 3 + 8);
        Self {
            list,
            fonts,
            layout,
            rope,
            scroll_y: p.scroll_y,
            view: p.view,
            left: layout.left(),
            scale: p.scale,
            body_size: p.body_size,
            fold_hover: p.fold_hover,
        }
    }

    /// The window y of the column's bottom edge, the cull line every pass measures
    /// against.
    fn bottom(&self) -> i32 {
        self.view.y + self.view.h
    }

    /// The width text wraps within: the column less the padding on its two sides. What a
    /// full-width decoration (a code panel, a thematic break) spans.
    fn content_w(&self) -> i32 {
        (self.view.w - 2 * (self.left - self.view.x)).max(0)
    }

    /// Shift a content-space rect into screen space (up by the scroll) and cull
    /// it when it falls entirely above or below the column. `None` means the
    /// caller emits nothing for it.
    fn screen(&self, rect: Rect) -> Option<Rect> {
        let y = rect.y - self.scroll_y;
        if y + rect.h <= self.view.y || y >= self.bottom() {
            return None;
        }
        Some(Rect { y, ..rect })
    }

    /// Measure `text` in `face` and emit its run from `x` along `baseline` in
    /// `color`, returning the pen x after the run (its drawn right edge).
    fn push_text(
        &mut self,
        face: FaceKey,
        x: i32,
        baseline: i32,
        color: u32,
        text: String,
        m: Metrics,
    ) -> i32 {
        let end = (x as f32 + shape::text_advance(self.fonts.face_for(face), &text)).round() as i32;
        self.list
            .push(text_cmd(face, x, baseline, end, color, text, m));
        end
    }

    /// The background, the pane's whole column, first so a clipped repaint clears its
    /// region before the rest of the list draws over it.
    fn background(&mut self) {
        self.list.push(DrawCmd::Fill {
            rect: self.view,
            color: BACKGROUND,
        });
    }

    /// Block backgrounds paint first, beneath both the selection highlight and the
    /// text: a fenced code block sits on a tinted panel that runs to the column's
    /// right edge, one line box tall so consecutive lines tile, and that panel must
    /// sit behind the selection rather than cover it (otherwise a selection inside
    /// the block would vanish). A collapsed fence row still paints, so an unfocused
    /// block keeps blank top and bottom rows that read as vertical padding. The
    /// block's first row rounds its top corners and its last row its bottom ones, so
    /// the whole panel reads as one softly rounded block.
    fn code_block_panels(&mut self) {
        let lines = self.layout.lines();
        let panel_w = self.content_w();
        for (i, line) in lines.iter().enumerate() {
            if !line.code_block {
                continue;
            }
            let m = self.fonts.metrics(line.size);
            let Some(rect) = self.screen(Rect {
                x: self.left + line.panel_inset,
                y: line.baseline - m.ascent,
                w: (panel_w - line.panel_inset).max(0),
                h: m.line_height,
            }) else {
                continue;
            };
            // A row of the same panel. Blocks that touch at different insets are
            // two panels.
            let joins = |other: Option<&VisualLine>| {
                other.is_some_and(|l| l.code_block && l.panel_inset == line.panel_inset)
            };
            let first = !joins(i.checked_sub(1).and_then(|above| lines.get(above)));
            let last = !joins(lines.get(i + 1));
            self.list.push(DrawCmd::RoundRect {
                rect,
                color: CODE_BG,
                radius: self.scale.px(CODE_RADIUS),
                corners: display::RoundedCorners::sides(first, last),
            });
        }
    }

    /// Inline code spans get their own tinted panel, also beneath the selection so a
    /// selection over inline code shows through (the glyphs still draw on top in the
    /// text loop). Block code is excluded here; its full-width panel above covers it.
    fn inline_code_panels(&mut self) {
        let pad_x = self.scale.px(CODE_PAD_X);
        let pad_y = self.scale.px(CODE_PAD_Y);
        for rect in self.layout.code_rects(self.fonts, self.rope) {
            let panel = Rect {
                x: rect.x - pad_x,
                y: rect.y - pad_y,
                w: rect.w + 2 * pad_x,
                h: rect.h + 2 * pad_y,
            };
            if let Some(rect) = self.screen(panel) {
                self.list.push(DrawCmd::RoundRect {
                    rect,
                    color: CODE_BG,
                    radius: self.scale.px(CODE_RADIUS),
                    corners: display::RoundedCorners::ALL,
                });
            }
        }
    }

    /// The selection highlight.
    fn selection(&mut self, start: usize, end: usize) {
        let rows = self
            .layout
            .selection_rects(self.fonts, self.rope, start, end);
        self.highlight(&rows, SELECTION_COLOR);
    }

    /// Fill a highlight's rows, laid out in content space, as one rounded shape.
    /// The scroll shifts them up, and off-screen rows are dropped.
    fn highlight(&mut self, rows: &[Rect], color: u32) {
        let radius = self.scale.px(SELECTION_RADIUS);
        for (i, &row) in rows.iter().enumerate() {
            let above = i.checked_sub(1).and_then(|j| rows.get(j)).copied();
            let below = rows.get(i + 1).copied();
            if let Some(rect) = self.screen(row) {
                self.list.push(DrawCmd::RoundRect {
                    rect,
                    color,
                    radius,
                    corners: highlight_corners(row, above, below, radius),
                });
            }
            let Some(below) = below else {
                continue;
            };
            for (square, corner) in highlight_fillets(row, below, radius).into_iter().flatten() {
                if let Some(rect) = self.screen(square) {
                    self.list.push(DrawCmd::Fillet {
                        rect,
                        color,
                        corner,
                    });
                }
            }
        }
    }

    /// The diff view's word washes, beneath the text like the selection: a stronger
    /// green fill behind each added word and a stronger red behind each removed one, over
    /// the faint full-line wash already drawn, so the edited words stand out within the
    /// changed line. The ranges are into the side's own text.
    fn diff(&mut self, diff: &DiffTint) {
        let mut wash = |ranges: &[(usize, usize)], color: u32| {
            for &(start, end) in ranges {
                for rect in self
                    .layout
                    .selection_rects(self.fonts, self.rope, start, end)
                {
                    if let Some(rect) = self.screen(rect) {
                        self.list.push(DrawCmd::Fill { rect, color });
                    }
                }
            }
        };
        wash(diff.inserts, AI_INSERT_BG);
        wash(diff.deletes, AI_DELETE_BG);
    }

    /// Find matches, filled like a dimmer selection beneath the text. The current
    /// match is skipped: the app mirrors it into the buffer selection, which was
    /// just painted. Only matches inside the visible byte range are measured, so a
    /// short query with thousands of hits does not price every frame by them.
    fn find_matches(&mut self, find: &FindPaint) {
        let visible = visible_byte_range(self.fonts, self.layout, self.scroll_y, self.view);
        let matches = find.state.matches();
        let lo = matches.partition_point(|&(_, end)| end <= visible.0);
        let hi = matches.partition_point(|&(start, _)| start < visible.1);
        for (i, &(start, end)) in matches.iter().enumerate().take(hi).skip(lo) {
            if i == find.state.current() {
                continue;
            }
            let rows = self
                .layout
                .selection_rects(self.fonts, self.rope, start, end);
            self.highlight(&rows, FIND_MATCH_COLOR);
        }
    }

    /// The text, one visual line at a time, each at its own font size, materialized
    /// from the rope. A line is a sequence of inline runs: regular text, code spans
    /// (drawn in the code face on a tinted panel), and the delimiter markers, which
    /// are dimmed on the cursor's line and collapse to nothing (skipped) once it
    /// leaves, the live-preview reveal that `layout` bakes into each run's `visible`.
    fn text(&mut self) {
        let (fonts, layout, rope) = (self.fonts, self.layout, self.rope);
        let (scroll_y, left) = (self.scroll_y, self.left);
        let (top, bottom) = (self.view.y, self.bottom());
        for line in layout.lines() {
            let m = fonts.metrics(line.size);
            let baseline = line.baseline - scroll_y;
            // An image line blits its decoded picture into its (taller-than-text)
            // box, centered with the layout's vertical padding, and nothing else
            // draws on the line. Cull on the full box height so a tall image
            // straddling a viewport edge still paints. A picture still to come
            // from the image lane draws a placeholder with its name.
            if let Some(img) = line.image {
                let box_top = baseline - m.ascent;
                if box_top < bottom && box_top + img.box_height() > top {
                    let pic = Rect {
                        x: left + line.indent,
                        y: box_top + (img.box_height() - img.height) / 2,
                        w: img.width,
                        h: img.height,
                    };
                    let path = rope.byte_slice(img.path_start..img.path_end);
                    if img.pending {
                        push_picture_placeholder(
                            self.list,
                            fonts,
                            &pic,
                            &path,
                            self.scale,
                            self.body_size,
                        );
                    } else {
                        // Blit the cached display-size bitmap (resampled once, not
                        // per frame).
                        self.list.push(DrawCmd::Image { rect: pic, path });
                    }
                    // A selected image gets an accent border (four thin edge fills)
                    // and a corner toggle button: a rounded panel with a centered
                    // source glyph, the affordance to reveal its markdown. A picture
                    // whose source is pinned open keeps the button to close it.
                    if img.selected || img.pinned {
                        push_image_chrome(
                            self.list,
                            fonts,
                            &pic,
                            img.selected,
                            self.scale,
                            self.body_size,
                        );
                    }
                }
                continue;
            }
            // A table row draws its grid box (header tint, borders, separators) and
            // its cells' wrapped, aligned text, and nothing else. Cull on the full
            // (taller) row box.
            if let Some(table) = &line.table {
                let box_top = baseline - m.ascent;
                if box_top < bottom && box_top + table.box_height() > top {
                    self.table_row(left + line.indent, box_top, line.size, table, m);
                }
                continue;
            }
            // Skip lines fully above or below the viewport, so a frame only
            // rasterizes what is on screen.
            if baseline + m.descent <= top || baseline - m.ascent >= bottom {
                continue;
            }
            // A heading that owns a section draws a fold chevron in the margin, the
            // same shape and color the file tree marks a folder with: down while
            // the section is open, right once it is folded. An open one appears only
            // under the pointer, so a document at rest is not lined with chevrons; a
            // folded one always shows, since it is the only sign that content is
            // hidden there. The chevron sits left of the text column, so it never
            // shifts a glyph.
            if let Some(folded) = line.fold
                && (folded || self.fold_hover == Some(line.start))
                && let Some(rect) =
                    self.layout
                        .fold_rect(fonts, line, self.body_size, self.left - self.view.x)
            {
                self.list.push(DrawCmd::Chevron {
                    rect: Rect {
                        y: rect.y - scroll_y,
                        ..rect
                    },
                    color: MARKER_COLOR,
                    down: !folded,
                });
            }
            // A blockquote draws a bar down its gutter, on every wrapped line.
            if matches!(line.gutter, Gutter::QuoteBar { .. }) {
                self.list.push(DrawCmd::Fill {
                    rect: Rect {
                        x: left,
                        y: baseline - m.ascent,
                        w: self.scale.px(QUOTE_BAR_WIDTH),
                        h: m.line_height,
                    },
                    color: QUOTE_BAR_COLOR,
                });
            }
            // A thematic break draws a horizontal line centered in its row; the raw
            // `---` is collapsed (its runs are hidden), so nothing else paints on
            // the line.
            if line.rule {
                let mid = baseline - m.ascent + m.line_height / 2;
                let thickness = self.scale.px(RULE_THICKNESS);
                self.list.push(DrawCmd::Fill {
                    rect: Rect {
                        x: left,
                        y: mid - thickness / 2,
                        w: self.content_w(),
                        h: thickness,
                    },
                    color: RULE_COLOR,
                });
            }
            // Content is inset by the line's hanging indent (0 unless this is a
            // wrapped list/quote continuation).
            let heading = line.heading.is_some();
            // A completed task's text reads dim, over the whole item (wrapped
            // continuations included), so done items scan as done while the
            // checkbox carries the crossed-off signal.
            let done = line.task == Some(true);
            let mut pen = left + line.indent;
            let runs = layout.run_slice(line);
            for (i, run) in runs.iter().enumerate() {
                if !run.visible {
                    continue;
                }
                // Each run draws in its own face, so bold/italic emphasis is carried
                // by the glyphs, not color: only code and markers recolor, the
                // rest (regular and emphasized prose) is FG.
                let fk = face_key(line.size, run.kind, heading);
                let face = fonts.face_for(fk);
                // Borrowed while the run sits inside one rope leaf, which is the
                // normal case, so a marker that is only measured and then replaced by
                // its gutter decoration costs nothing.
                let slice = rope.slice(run.start..run.end).as_cow();
                // The block marker (the first run on a list/quote line) gives way to
                // its gutter decoration: a filled disc for a list, nothing for a
                // quote (the bar above replaces it). Either keeps the source width,
                // pads included, so text never shifts.
                if i == 0 && matches!(run.kind, markdown::SpanKind::Marker) {
                    let (lead, trail) = run.pads_px(self.scale);
                    let advance = lead + shape::text_advance(face, &slice).round() as i32 + trail;
                    match line.gutter {
                        Gutter::Bullet => {
                            // A filled disc stands in for the source marker
                            // ("- ", "* ", "+ "), in the muted marker color
                            // (MARKER_COLOR), not the body FG. Right-anchor it a
                            // gap short of where the text begins, the inset the
                            // checkbox also uses, so the disc hangs in the item's
                            // gutter with breathing room before the words and
                            // sits centered on the ascent band. The pen still
                            // advances by the full source marker, so revealing it
                            // never shifts the text.
                            let text_x = pen + advance;
                            let d = (m.ascent * 2 / 5).max(4);
                            let gap = (m.ascent as f32 * DECOR_TEXT_GAP).max(4.0);
                            let x = ((text_x as f32 - gap).round() as i32 - d).max(left);
                            let cy = baseline - m.ascent / 2;
                            self.list.push(DrawCmd::RoundRect {
                                rect: Rect {
                                    x,
                                    y: cy - d / 2,
                                    w: d,
                                    h: d,
                                },
                                color: MARKER_COLOR,
                                radius: d / 2,
                                corners: display::RoundedCorners::ALL,
                            });
                            pen += advance;
                            continue;
                        }
                        // A task item's raw `- [ ]` gives way to a checkbox drawn
                        // with fills (the prose face carries no ☐/☑ glyphs), placed
                        // by the same geometry clicks hit-test against. The pen
                        // still advances by the full marker, so the text never
                        // shifts between the box and the revealed source.
                        Gutter::Checkbox { checked } => {
                            if let Some(rect) = layout.checkbox_rect(fonts, rope, line) {
                                let rect = Rect {
                                    y: rect.y - scroll_y,
                                    ..rect
                                };
                                push_checkbox(self.list, rect, checked);
                            }
                            pen += advance;
                            continue;
                        }
                        Gutter::QuoteBar { marker: true } => {
                            pen += advance;
                            continue;
                        }
                        _ => {}
                    }
                }
                let color = match run.kind {
                    markdown::SpanKind::Marker if is_code_marker(rope, run) => CODE_MARKER_COLOR,
                    markdown::SpanKind::Marker => MARKER_COLOR,
                    // A syntax-highlighted code-block token takes its class color.
                    markdown::SpanKind::Code(tok) => code_token_color(tok),
                    // Every text run of a done task dims to the marker color, so
                    // the whole item (its code and links included) reads muted.
                    markdown::SpanKind::Text(_) if done => MARKER_COLOR,
                    markdown::SpanKind::Text(e) if e.is_link() => LINK_COLOR,
                    markdown::SpanKind::Text(markdown::Emphasis::Code { .. }) => CODE_COLOR,
                    // Heading prose takes the level's color (the marker and any
                    // inline code on the line keep their own); body prose is FG.
                    markdown::SpanKind::Text(_) => match line.heading {
                        Some(level) => HEADING_COLORS
                            .get(level.saturating_sub(1) as usize)
                            .copied()
                            .unwrap_or(FOREGROUND),
                        None => FOREGROUND,
                    },
                };
                // Code backgrounds (inline panels and the full-width block panel)
                // are emitted in the pre-pass above, beneath the selection; here we
                // only draw the glyphs over them. A run's glyphs sit its leading pill
                // pad in from the pen, and the pen clears the trailing one after them,
                // so the panel (drawn from the same geometry) frames the code without
                // painting over the spaces around it.
                let (lead, trail) = run.pads_px(self.scale);
                let run_x = pen + lead;
                let run_end = self.push_text(fk, run_x, baseline, color, slice.into_owned(), m);
                pen = run_end + trail;
                // Inline decorations over the glyphs, each spanning the run's drawn
                // width: a link is underlined and struck text gets a line through its
                // middle, both in the run's own color. Thickness scales with the
                // line's size so it stays proportionate on larger headings. A done
                // task only dims its text (the color above), so its label stays
                // legible rather than crossed out.
                let deco = match run.kind {
                    markdown::SpanKind::Text(e) if e.is_link() => Some(baseline + m.descent / 3),
                    markdown::SpanKind::Text(markdown::Emphasis::Strikethrough) => {
                        Some(baseline - m.ascent / 3)
                    }
                    _ => None,
                };
                if let Some(y) = deco {
                    let thickness = (line.size as i32 / 14).max(1);
                    self.list.push(DrawCmd::Fill {
                        rect: Rect {
                            x: run_x,
                            y,
                            w: run_end - run_x,
                            h: thickness,
                        },
                        color,
                    });
                }
            }
        }
    }

    /// Draw one table row: the header tint (header rows only), the grid borders
    /// (a vertical at every column edge full row height, a top border on the
    /// table's first row and a bottom border under every row so the rows read as a
    /// continuous grid), then each cell's wrapped text, aligned within its column.
    /// `box_top` is already in screen space.
    fn table_row(&mut self, row_x: i32, box_top: i32, size: u32, t: &TableRow, m: Metrics) {
        if t.header {
            self.list.push(DrawCmd::Fill {
                rect: Rect {
                    x: row_x,
                    y: box_top,
                    w: t.width,
                    h: t.height,
                },
                color: TABLE_HEADER_BG,
            });
        }
        let border = self.scale.px(TABLE_BORDER);
        for &bx in &t.borders {
            self.list.push(DrawCmd::Fill {
                rect: Rect {
                    x: row_x + bx,
                    y: box_top,
                    w: border,
                    h: t.height,
                },
                color: TABLE_BORDER_COLOR,
            });
        }
        // The first row draws the table's top edge; every row draws its own bottom
        // edge, which doubles as the separator to the row below.
        if t.first {
            self.list.push(DrawCmd::Fill {
                rect: Rect {
                    x: row_x,
                    y: box_top,
                    w: t.width,
                    h: border,
                },
                color: TABLE_BORDER_COLOR,
            });
        }
        self.list.push(DrawCmd::Fill {
            rect: Rect {
                x: row_x,
                y: box_top + t.height - border,
                w: t.width,
                h: border,
            },
            color: TABLE_BORDER_COLOR,
        });
        let max_lines = row_max_lines(t.height, m.line_height, self.scale);
        let cell_pad_y = self.scale.px(TABLE_CELL_PAD_Y);
        for (col, cell) in t.columns.iter().zip(&t.cells) {
            let n_lines = cell.lines.len().max(1);
            for (k, cl) in cell.lines.iter().enumerate() {
                let baseline =
                    box_top + cell_pad_y + cell_line_top(k, n_lines, max_lines, m) + m.ascent;
                // Align the wrapped line within the column's content width.
                let tx = aligned_x(*col, cl.width);
                self.push_cell_line(row_x + tx, baseline, size, t.header, cl, m);
            }
        }
    }

    /// Draw one wrapped line of a table cell: its visible runs in their own faces
    /// and colors, header cells emboldened, with the same link/strike decorations
    /// the body text loop draws. Markers are already hidden in a cell's runs.
    fn push_cell_line(
        &mut self,
        x: i32,
        baseline: i32,
        size: u32,
        header: bool,
        cl: &CellLine,
        m: Metrics,
    ) {
        let mut pen = x;
        for run in &cl.runs {
            if !run.visible {
                continue;
            }
            let fk = face_key(size, run.kind, header);
            let color = match run.kind {
                markdown::SpanKind::Marker if is_code_marker(self.rope, run) => CODE_MARKER_COLOR,
                markdown::SpanKind::Marker => MARKER_COLOR,
                markdown::SpanKind::Code(tok) => code_token_color(tok),
                markdown::SpanKind::Text(e) if e.is_link() => LINK_COLOR,
                markdown::SpanKind::Text(markdown::Emphasis::Code { .. }) => CODE_COLOR,
                markdown::SpanKind::Text(_) => FOREGROUND,
            };
            // A run's glyphs sit its leading pill pad in from the pen, and the pen
            // clears the trailing one after them, so the tint panel frames the code
            // without covering the text around it, the same as the body loop.
            let (lead, trail) = run.pads_px(self.scale);
            let run_x = pen + lead;
            let run_end = self.push_text(
                fk,
                run_x,
                baseline,
                color,
                self.rope.byte_slice(run.start..run.end),
                m,
            );
            pen = run_end + trail;
            let deco = match run.kind {
                markdown::SpanKind::Text(e) if e.is_link() => Some(baseline + m.descent / 3),
                markdown::SpanKind::Text(markdown::Emphasis::Strikethrough) => {
                    Some(baseline - m.ascent / 3)
                }
                _ => None,
            };
            if let Some(y) = deco {
                let thickness = (size as i32 / 14).max(1);
                self.list.push(DrawCmd::Fill {
                    rect: Rect {
                        x: run_x,
                        y,
                        w: run_end - run_x,
                        h: thickness,
                    },
                    color,
                });
            }
        }
    }

    /// Draw a table add-row / add-column hover strip: a subtle rounded fill with a
    /// centered "+", inviting a click to grow the table by a row or a column.
    fn table_button(&mut self, button: crate::layout::TableButton) {
        let Some(rect) = self.screen(button.rect) else {
            return;
        };
        self.list.push(DrawCmd::RoundRect {
            rect,
            color: TABLE_HEADER_BG,
            radius: self.scale.px(CODE_RADIUS),
            corners: display::RoundedCorners::ALL,
        });
        let face = FaceKey::Prose {
            size: self.body_size,
            style: FontStyle::Regular,
        };
        let m = self.fonts.metrics(self.body_size);
        let plus_w = shape::text_advance(self.fonts.face_for(face), "+").round() as i32;
        let x = rect.x + (rect.w - plus_w) / 2;
        let baseline = rect.y + (rect.h + m.ascent - m.descent) / 2;
        self.push_text(face, x, baseline, MARKER_COLOR, "+".to_string(), m);
    }

    /// The caret, from the pre-scroll rectangle its animation produced. A zero
    /// radius is the plain bar (a `Fill`, the pre-animation appearance); a positive
    /// radius is a smear mid-motion (a rounded rectangle). Culled when it scrolls
    /// out of the viewport.
    fn caret(&mut self, caret: &CaretPaint) {
        let Some(rect) = self.screen(caret.rect) else {
            return;
        };
        if caret.radius > 0 {
            self.list.push(DrawCmd::RoundRect {
                rect,
                color: caret.tone.color(),
                radius: caret.radius,
                corners: display::RoundedCorners::ALL,
            });
        } else {
            self.list.push(DrawCmd::Fill {
                rect,
                color: caret.tone.color(),
            });
        }
    }

    /// The scrollbar for this pane, floating in the right margin.
    fn scrollbar(&mut self, bar: &scroll::Scrollbar, content_height: i32) {
        push_scrollbar(
            self.list,
            self.view,
            bar,
            content_height,
            self.scroll_y,
            BACKGROUND,
            self.scale,
        );
    }

    /// The match tick strip, riding the scrollbar's lane.
    fn find_ticks(&mut self, find: &FindPaint, content_height: i32) {
        push_find_ticks(self.list, find, self.view, content_height, self.scale);
    }

    /// The find bar panel, floating top-right over everything else.
    fn find_bar(&mut self, find: &FindPaint) {
        push_find_bar(self.list, self.fonts, find, self.view, self.scale);
    }
}

/// Append the match tick strip while find is open: one mark per match at its
/// document-proportional height, so the distribution of hits is visible at a glance
/// and survives scrolling. Ticks are deduplicated per two-pixel row, which bounds the
/// strip to O(viewport) commands however many matches exist; the current match's tick
/// is wider and bright.
///
/// The strip shares the scrollbar's lane and is drawn after it, so the ticks read as
/// marks on the bar (and stay visible where the thumb passes over them): the two say
/// the same thing, where you are in the document and where the hits are.
fn push_find_ticks(
    list: &mut DisplayList,
    find: &FindPaint,
    view: Rect,
    content_height: i32,
    scale: Scale,
) {
    if find.state.matches().is_empty() || view.h <= 0 {
        return;
    }
    let tick_h = scale.px(TICK_HEIGHT);
    let tick_w = scale.px(TICK_WIDTH);
    let content_h = content_height.max(view.h) as i64;
    let lane = scroll_lane(view, scale).track;
    let right = lane.x + lane.w;
    let mut occupied = vec![false; (view.h / 2 + 1) as usize];
    for i in 0..find.state.matches().len() {
        // Each match's content-space top comes from the line index, so an offscreen
        // match still maps to its true position rather than the window's edge.
        let top = find.tick_tops.get(i).copied().unwrap_or(0) as i64;
        let offset = (top * (view.h - tick_h) as i64 / content_h) as i32;
        let bucket = (offset / 2).clamp(0, view.h / 2) as usize;
        let current = i == find.state.current();
        if occupied[bucket] && !current {
            continue;
        }
        occupied[bucket] = true;
        let (w, color) = if current {
            (tick_w + scale.px(3), CARET_COLOR)
        } else {
            (tick_w, FIND_TICK_COLOR)
        };
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: right - w,
                y: view.y + offset,
                w,
                h: tick_h,
            },
            color,
        });
    }
}

/// The byte range spanned by the visual lines that touch the viewport, for
/// culling by byte offset before any geometry is measured. Conservative: a
/// line's visibility is judged by its text box, and the empty viewport yields
/// an empty range.
fn visible_byte_range(fonts: &Fonts, layout: &Layout, scroll_y: i32, view: Rect) -> (usize, usize) {
    let mut range = (usize::MAX, 0);
    for line in layout.lines() {
        let m = fonts.metrics(line.size);
        let baseline = line.baseline - scroll_y;
        if baseline - m.ascent >= view.y + view.h || baseline + m.descent <= view.y {
            continue;
        }
        range.0 = range.0.min(line.start);
        range.1 = range.1.max(line.end);
    }
    if range.0 > range.1 { (0, 0) } else { range }
}

/// Append the find bar: a rounded panel floating at the top-right of the pane with
/// the query (its tail, when it overflows, since the end is where editing happens), a
/// caret after it, and a match counter. Drawn from plain display-list
/// commands, so damage tracking and clipped repaints treat it like any other
/// content.
fn push_find_bar(
    list: &mut DisplayList,
    fonts: &Fonts,
    find: &FindPaint,
    view: Rect,
    scale: Scale,
) {
    let size = find.size;
    let caret_w = scale.px(CARET_WIDTH);
    let margin = scale.px(MARGIN);
    let key = FaceKey::Ui {
        size,
        style: FontStyle::Regular,
    };
    let face = fonts.ui_face(size, FontStyle::Regular);
    let m = fonts.ui_metrics(size);
    let pad = size as i32 / 2;
    let row_h = m.ascent + m.descent;

    // The right-hand cluster on the query row: the mode flags (bright when
    // on) and the match counter (the alert color for a broken regex).
    let counter = if find.state.query().is_empty() {
        String::new()
    } else if find.state.error() {
        "!".to_string()
    } else if find.state.matches().is_empty() {
        "0/0".to_string()
    } else {
        format!(
            "{}/{}",
            find.state.current() + 1,
            find.state.matches().len()
        )
    };
    let counter_w = shape::text_advance(face, &counter).ceil() as i32;
    let flag_word_w = shape::text_advance(face, "W").ceil() as i32;
    let flag_regex_w = shape::text_advance(face, ".*").ceil() as i32;
    let gap = pad / 2;
    let tail_w = flag_word_w + gap + flag_regex_w + gap + counter_w;

    // Keep a field's display within a third of the window by dropping leading
    // clusters: the end is where editing happens. Queries are short, so the
    // remeasure loop is cheap.
    fn tail_that_fits<'t>(
        face: &crate::platform::freetype::Face,
        text: &'t str,
        max: f32,
    ) -> &'t str {
        let mut shown = text;
        while shape::text_advance(face, shown) > max && !shown.is_empty() {
            shown = &shown[grapheme::next_boundary(shown, 0)..];
        }
        shown
    }
    let field_max = (view.w / 3).max(3 * size as i32) as f32;
    let query = tail_that_fits(face, find.state.query(), field_max);
    let query_w = shape::text_advance(face, query).ceil() as i32;
    let replace = find.replace().map(|r| tail_that_fits(face, r, field_max));
    let replace_w = replace
        .map(|r| shape::text_advance(face, r).ceil() as i32)
        .unwrap_or(0);
    let arrow = "→ ";
    let arrow_w = shape::text_advance(face, arrow).ceil() as i32;

    let rows = 1 + replace.is_some() as i32;
    let replace_row_w = if replace.is_some() {
        arrow_w + replace_w
    } else {
        0
    };
    let field_w = query_w.max(replace_row_w) + caret_w + 2;
    let w = (field_w + pad + tail_w + 2 * pad).max(6 * size as i32);
    let h = rows * row_h + (rows + 1) * (pad / 2);
    // Tucked into the pane's top-right corner, clear of the scrollbar's lane.
    let x = view.x + view.w - w - margin;
    let y = view.y + margin / 2;
    list.push(DrawCmd::RoundRect {
        rect: Rect { x, y, w, h },
        color: FIND_BG,
        radius: (pad / 2).max(2),
        corners: display::RoundedCorners::ALL,
    });

    // The caret after the focused field's text, drawn while the bar holds the
    // keyboard.
    let caret_after = |list: &mut DisplayList, pen: i32, baseline: i32| {
        let Some(tone) = find.caret else {
            return;
        };
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: pen + 1,
                y: baseline - m.ascent,
                w: caret_w,
                h: row_h,
            },
            color: tone.color(),
        });
    };

    // Row one: the query, a selected query on a selection-colored fill,
    // invalid regexes in the alert color.
    let baseline = y + pad / 2 + m.ascent;
    let pen = x + pad;
    if !query.is_empty() {
        if find.state.selected() && !find.focus_replace() {
            list.push(DrawCmd::Fill {
                rect: Rect {
                    x: pen,
                    y: baseline - m.ascent,
                    w: query_w,
                    h: row_h,
                },
                color: PANEL_SELECTION_COLOR,
            });
        }
        let color = if find.state.error() {
            FIND_ERROR_COLOR
        } else {
            FOREGROUND
        };
        list.push(text_cmd(
            key,
            pen,
            baseline,
            pen + query_w,
            color,
            query.to_string(),
            m,
        ));
    }
    if !find.focus_replace() {
        caret_after(list, pen + query_w, baseline);
    }

    // The flags and counter, right-aligned on the query row. Each flag glyph is
    // lit when its mode is on, dim otherwise.
    let mut tx = x + w - pad - tail_w;
    for (glyph, on, glyph_w) in [
        ("W", find.state.word(), flag_word_w),
        (".*", find.state.regex(), flag_regex_w),
    ] {
        let color = if on { FOREGROUND } else { MARKER_COLOR };
        list.push(text_cmd(
            key,
            tx,
            baseline,
            tx + glyph_w,
            color,
            glyph.to_string(),
            m,
        ));
        tx += glyph_w + gap;
    }
    if !counter.is_empty() {
        let color = if find.state.error() {
            FIND_ERROR_COLOR
        } else {
            MARKER_COLOR
        };
        list.push(text_cmd(
            key,
            tx,
            baseline,
            tx + counter_w,
            color,
            counter,
            m,
        ));
    }

    // Row two: the replacement, prefixed with a dim arrow; selected content
    // sits on the same selection fill as a selected query.
    if let Some(replacement) = replace {
        let baseline = baseline + row_h + pad / 2;
        list.push(text_cmd(
            key,
            pen,
            baseline,
            pen + arrow_w,
            MARKER_COLOR,
            arrow.to_string(),
            m,
        ));
        if !replacement.is_empty() {
            if find.state.selected() && find.focus_replace() {
                list.push(DrawCmd::Fill {
                    rect: Rect {
                        x: pen + arrow_w,
                        y: baseline - m.ascent,
                        w: replace_w,
                        h: row_h,
                    },
                    color: PANEL_SELECTION_COLOR,
                });
            }
            list.push(text_cmd(
                key,
                pen + arrow_w,
                baseline,
                pen + arrow_w + replace_w,
                FOREGROUND,
                replacement.to_string(),
                m,
            ));
        }
        if find.focus_replace() {
            caret_after(list, pen + arrow_w + replace_w, baseline);
        }
    }
}

/// Append a checkbox at `rect` (screen space): unchecked is an outlined rounded
/// square, checked fills with the accent and carries a check mark drawn from a
/// distance field. The prose face has no checkbox glyphs to lean on, so the box is
/// built from fills, and the editor's background inks the check mark and hollows the
/// unchecked box's border. Drawn for a task item, from [`Layout::checkbox_rect`].
fn push_checkbox(list: &mut DisplayList, rect: Rect, checked: bool) {
    let radius = (rect.w / 4).max(2);
    list.push(DrawCmd::RoundRect {
        rect,
        color: if checked { LINK_COLOR } else { MARKER_COLOR },
        radius,
        corners: display::RoundedCorners::ALL,
    });
    if checked {
        list.push(DrawCmd::CheckMark {
            rect,
            color: BACKGROUND,
        });
    } else {
        let t = (rect.w / 8).max(1);
        list.push(DrawCmd::RoundRect {
            rect: Rect {
                x: rect.x + t,
                y: rect.y + t,
                w: rect.w - 2 * t,
                h: rect.h - 2 * t,
            },
            color: BACKGROUND,
            radius: (radius - t).max(1),
            corners: display::RoundedCorners::ALL,
        });
    }
}

/// A picture still to come: a rounded box over its rectangle, with the file's
/// name in the muted tone along its top, clipped to the box. A box too short for
/// a line of text shows no name.
fn push_picture_placeholder(
    list: &mut DisplayList,
    fonts: &Fonts,
    pic: &Rect,
    path: &str,
    scale: Scale,
    body_size: u32,
) {
    list.push(DrawCmd::RoundRect {
        rect: *pic,
        color: CODE_BG,
        radius: scale.px(CODE_RADIUS),
        corners: display::RoundedCorners::ALL,
    });
    let name = path.rsplit('/').next().unwrap_or(path);
    let m = fonts.metrics(body_size);
    let pad = scale.px(CODE_PAD_X);
    if 2 * pad + m.line_height > pic.h {
        return;
    }
    let face = fonts.face(body_size, FontStyle::Regular);
    let x = pic.x + pad;
    let end = x + shape::text_advance(face, name).ceil() as i32;
    let baseline = pic.y + pad + m.ascent;
    let key = FaceKey::Prose {
        size: body_size,
        style: FontStyle::Regular,
    };
    let right = (pic.x + pic.w - pad).max(x);
    list.push(clip_text_x(
        text_cmd(key, x, baseline, end, PANE_STATUS_TEXT, name.to_string(), m),
        x,
        right,
    ));
}

/// Append the chrome for a picture at rect pic (screen space): the corner source
/// toggle button, and with border (the picture is selected) a four-edge accent
/// border.
fn push_image_chrome(
    list: &mut DisplayList,
    fonts: &Fonts,
    pic: &Rect,
    border: bool,
    scale: Scale,
    body_size: u32,
) {
    let t = scale.px(IMAGE_BORDER_THICKNESS);
    let edges = [
        Rect {
            x: pic.x,
            y: pic.y,
            w: pic.w,
            h: t,
        },
        Rect {
            x: pic.x,
            y: pic.y + pic.h - t,
            w: pic.w,
            h: t,
        },
        Rect {
            x: pic.x,
            y: pic.y,
            w: t,
            h: pic.h,
        },
        Rect {
            x: pic.x + pic.w - t,
            y: pic.y,
            w: t,
            h: pic.h,
        },
    ];
    if border {
        for rect in edges {
            list.push(DrawCmd::Fill {
                rect,
                color: IMAGE_BORDER_COLOR,
            });
        }
    }

    let btn = image_button_rect(pic, scale);
    list.push(DrawCmd::RoundRect {
        rect: btn,
        color: IMAGE_BUTTON_BG,
        radius: scale.px(IMAGE_BUTTON_RADIUS),
        corners: display::RoundedCorners::ALL,
    });
    // Center the glyph in both axes from the code-face metrics.
    let fk = FaceKey::Code {
        size: body_size,
        ink: CodeInk::Inline,
    };
    let face = fonts.face_for(fk);
    let glyph = "</>";
    let advance = shape::text_advance(face, glyph).round() as i32;
    let m = fonts.metrics(body_size);
    let gx = btn.x + (btn.w - advance) / 2;
    let gbaseline = btn.y + (btn.h - (m.ascent + m.descent)) / 2 + m.ascent;
    let gend = (gx as f32 + shape::text_advance(face, glyph)).round() as i32;
    list.push(text_cmd(
        fk,
        gx,
        gbaseline,
        gend,
        FOREGROUND,
        glyph.to_string(),
        m,
    ));
}

/// Which button of a conflict banner a click lands on. The primary action takes
/// the disk's side (reload, or recreate a deleted file); the secondary keeps the
/// buffer's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BannerButton {
    Primary,
    Secondary,
}

/// The rectangles a conflict banner occupies: the full strip and its two buttons.
/// Shared by the painter and the pointer hit-testing so a click lands on the
/// button it looks like.
#[derive(Clone, Copy)]
pub(crate) struct BannerLayout {
    pub bar: Rect,
    pub primary: Rect,
    pub secondary: Rect,
}

impl BannerLayout {
    /// The button at window point `(x, y)`, if the point is on one.
    pub(crate) fn button_at(&self, x: f32, y: f32) -> Option<BannerButton> {
        if rect_contains(self.primary, x, y) {
            Some(BannerButton::Primary)
        } else if rect_contains(self.secondary, x, y) {
            Some(BannerButton::Secondary)
        } else {
            None
        }
    }

    /// Whether the point falls anywhere on the banner strip (so a click there is
    /// the banner's, not the text beneath it).
    pub(crate) fn contains(&self, x: f32, y: f32) -> bool {
        rect_contains(self.bar, x, y)
    }
}

fn rect_contains(r: Rect, x: f32, y: f32) -> bool {
    x >= r.x as f32 && x < (r.x + r.w) as f32 && y >= r.y as f32 && y < (r.y + r.h) as f32
}

/// The message and the two button labels a conflict of `kind` presents.
fn banner_labels(kind: DiskConflict) -> (&'static str, &'static str, &'static str) {
    match kind {
        DiskConflict::Changed => ("This file changed on disk.", "Reload", "Keep mine"),
        DiskConflict::Deleted => ("This file was deleted on disk.", "Save", "Dismiss"),
    }
}

/// Lay out the conflict banner across the top of pane `view`: a full-width strip
/// with the primary and secondary buttons right-aligned. Pure geometry, so the
/// painter and the click hit-test agree on where the buttons are.
pub(crate) fn conflict_banner_layout(
    view: Rect,
    kind: DiskConflict,
    body_size: u32,
    fonts: &Fonts,
) -> BannerLayout {
    let face = fonts.ui_face(body_size, FontStyle::Regular);
    let m = fonts.ui_metrics(body_size);
    let pad = (body_size as i32 / 2).max(4);
    let row_h = m.ascent + m.descent;
    let h = row_h + 2 * pad;
    let bar = Rect {
        x: view.x,
        y: view.y,
        w: view.w,
        h,
    };

    let (_, primary_label, secondary_label) = banner_labels(kind);
    let btn_h = row_h + pad;
    let mut rects = [NO_RECT; 2];
    button_row(
        face,
        &[primary_label, secondary_label],
        (bar.x + bar.w - pad, bar.y + (h - btn_h) / 2),
        (btn_h, pad),
        &mut rects,
    );
    let [primary, secondary] = rects;
    BannerLayout {
        bar,
        primary,
        secondary,
    }
}

/// Draw the conflict banner into `list` for a document in conflict of `kind`,
/// using the already-computed `layout`; `hover` names the button under the
/// pointer so it can light up. The message sits on the left, the two buttons on
/// the right.
pub(crate) fn push_conflict_banner(
    list: &mut DisplayList,
    fonts: &Fonts,
    layout: &BannerLayout,
    kind: DiskConflict,
    hover: Option<BannerButton>,
    body_size: u32,
) {
    let face = fonts.ui_face(body_size, FontStyle::Regular);
    let m = fonts.ui_metrics(body_size);
    let key = FaceKey::Ui {
        size: body_size,
        style: FontStyle::Regular,
    };
    let pad = (body_size as i32 / 2).max(4);
    let (message, primary_label, secondary_label) = banner_labels(kind);

    list.push(DrawCmd::Fill {
        rect: layout.bar,
        color: CONFLICT_BANNER_BG,
    });

    // The message, left-aligned and vertically centered in the strip.
    let baseline = layout.bar.y + (layout.bar.h - (m.ascent + m.descent)) / 2 + m.ascent;
    let msg_x = layout.bar.x + pad;
    let msg_w = shape::text_advance(face, message).ceil() as i32;
    list.push(text_cmd(
        key,
        msg_x,
        baseline,
        msg_x + msg_w,
        CONFLICT_BANNER_TEXT,
        message.to_string(),
        m,
    ));

    for (rect, label, which) in [
        (layout.primary, primary_label, BannerButton::Primary),
        (layout.secondary, secondary_label, BannerButton::Secondary),
    ] {
        let fill = if hover == Some(which) {
            CONFLICT_BUTTON_HOVER_BG
        } else {
            CONFLICT_BUTTON_BG
        };
        push_button(list, (face, key, m), rect, label, fill);
    }
}

const NO_RECT: Rect = Rect {
    x: 0,
    y: 0,
    w: 0,
    h: 0,
};

/// Lay out a row of buttons, one per label in out, each as wide as its label with
/// pad on either side and h tall. The row is right-aligned: its last button ends at
/// x of end, at y of end, and pad separates neighbors.
fn button_row(
    face: &Face,
    labels: &[&str],
    end: (i32, i32),
    (h, pad): (i32, i32),
    out: &mut [Rect],
) {
    let (mut right, y) = end;
    for (rect, label) in out.iter_mut().zip(labels).rev() {
        let w = shape::text_advance(face, label).ceil() as i32 + 2 * pad;
        *rect = Rect {
            x: right - w,
            y,
            w,
            h,
        };
        right = rect.x - pad;
    }
}

/// Draw one button: its fill, and its label centered on it.
fn push_button(
    list: &mut DisplayList,
    (face, key, m): (&Face, FaceKey, Metrics),
    rect: Rect,
    label: &str,
    fill: u32,
) {
    list.push(DrawCmd::Fill { rect, color: fill });
    let label_w = shape::text_advance(face, label).ceil() as i32;
    let lx = rect.x + (rect.w - label_w) / 2;
    let lb = rect.y + (rect.h - (m.ascent + m.descent)) / 2 + m.ascent;
    list.push(text_cmd(
        key,
        lx,
        lb,
        lx + label_w,
        FOREGROUND,
        label.to_string(),
        m,
    ));
}

/// Where the confirm panel sits and what it holds this frame: the panel, its
/// lines' top, how many of the listed documents fit, and one button per choice.
pub(crate) struct ConfirmLayout {
    pub panel: Rect,
    /// The top of the heading's line.
    top: i32,
    pad: i32,
    line_h: i32,
    /// How many of the listed documents the panel shows. The rest join the count
    /// on the last line, when there is room for one.
    lines: usize,
    count: bool,
    buttons: [Rect; MAX_CHOICES],
    choices: usize,
}

/// The most choices a confirm offers.
const MAX_CHOICES: usize = 3;

impl ConfirmLayout {
    /// The index of the choice whose button holds window point (x, y).
    pub(crate) fn button_at(&self, x: f32, y: f32) -> Option<usize> {
        self.buttons
            .iter()
            .take(self.choices)
            .position(|&b| rect_contains(b, x, y))
    }
}

/// Lay out the confirm panel, centered over a window of size window. It is as wide
/// as its widest line or its buttons need, within the window, and lists as many of
/// the documents as the window's height allows.
pub(crate) fn confirm_layout(ctx: &BarCtx, confirm: &Confirm, window: (i32, i32)) -> ConfirmLayout {
    let scale = ctx.scale;
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let bold = ctx.fonts.ui_face(ctx.body_size, FontStyle::Bold);
    let m = ctx.metrics();
    let pad = scale.px(CONFIRM_PAD);
    let gap = scale.px(CONFIRM_GAP);
    let line_h = m.ascent + m.descent + scale.px(CONFIRM_LINE_VPAD);
    let btn_pad = (ctx.body_size as i32 / 2).max(4);
    let btn_h = m.ascent + m.descent + btn_pad;
    let margin = scale.px(CONFIRM_MARGIN);

    let choices = confirm.choices();
    let buttons_w: i32 = choices
        .iter()
        .map(|&c| shape::text_advance(face, confirm.label(c)).ceil() as i32 + 3 * btn_pad)
        .sum();
    let heading_w = shape::text_advance(bold, &confirm.heading()).ceil() as i32;
    let lines_w = confirm
        .items()
        .iter()
        .map(|item| shape::text_advance(face, &confirm.line(item)).ceil() as i32)
        .max()
        .unwrap_or(0);
    let w = (heading_w.max(lines_w).max(buttons_w) + 2 * pad)
        .max(scale.px(CONFIRM_MIN_WIDTH))
        .min((window.0 - 2 * margin).max(0));

    // The heading, the gap below it, the buttons and the padding are fixed; the
    // list takes what height is left, one line held back for the count.
    let fixed = 2 * pad + line_h + 2 * gap + btn_h;
    let room = ((window.1 - 2 * margin - fixed) / line_h.max(1)).max(0) as usize;
    let listed = confirm.items().len();
    let counted = listed + confirm.more();
    let lines = if counted <= room {
        listed
    } else {
        room.saturating_sub(1).min(listed)
    };
    let count = counted > lines && room > 0;
    let h = fixed + (lines + usize::from(count)) as i32 * line_h;
    let panel = Rect {
        x: (window.0 - w) / 2,
        y: ((window.1 - h) / 2).max(0),
        w,
        h,
    };
    let mut buttons = [NO_RECT; MAX_CHOICES];
    let labels: [&str; MAX_CHOICES] =
        [0, 1, 2].map(|i| choices.get(i).map_or("", |&c| confirm.label(c)));
    let n = choices.len().min(MAX_CHOICES);
    button_row(
        face,
        labels.get(..n).unwrap_or(&[]),
        (panel.x + panel.w - pad, panel.y + panel.h - pad - btn_h),
        (btn_h, btn_pad),
        &mut buttons,
    );
    ConfirmLayout {
        panel,
        top: panel.y + pad,
        pad,
        line_h,
        lines,
        count,
        buttons,
        choices: n,
    }
}

/// A shade over the whole window and the palette's panel at panel, for what the
/// window asks or says over everything else.
fn push_shaded_panel(list: &mut DisplayList, scale: Scale, panel: Rect, window: (i32, i32)) {
    list.push(DrawCmd::Fill {
        rect: Rect {
            x: 0,
            y: 0,
            w: window.0,
            h: window.1,
        },
        color: CONFIRM_SHADE,
    });
    let radius = scale.px(PALETTE_RADIUS);
    let border = scale.px(PALETTE_BORDER_W).max(1);
    list.push(DrawCmd::RoundRect {
        rect: panel,
        color: PALETTE_BORDER,
        radius,
        corners: display::RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: panel.x + border,
            y: panel.y + border,
            w: panel.w - 2 * border,
            h: panel.h - 2 * border,
        },
        color: PALETTE_BG,
        radius: (radius - border).max(0),
        corners: display::RoundedCorners::ALL,
    });
}

/// Draw what the window says while it waits to quit: the confirm's shaded panel,
/// centered, with heading in bold and detail below it when there is one. A line too
/// wide for the window is cut at the panel's padding.
pub(crate) fn push_quit_notice(
    list: &mut DisplayList,
    ctx: &BarCtx,
    heading: &str,
    detail: Option<&str>,
    window: (i32, i32),
) {
    let scale = ctx.scale;
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let bold_face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Bold);
    let m = ctx.metrics();
    let pad = scale.px(CONFIRM_PAD);
    let line_h = m.ascent + m.descent + scale.px(CONFIRM_LINE_VPAD);
    let margin = scale.px(CONFIRM_MARGIN);
    let heading_w = shape::text_advance(bold_face, heading).ceil() as i32;
    let detail_w = detail.map_or(0, |d| shape::text_advance(face, d).ceil() as i32);
    let w = (heading_w.max(detail_w) + 2 * pad)
        .max(scale.px(CONFIRM_MIN_WIDTH))
        .min((window.0 - 2 * margin).max(0));
    let lines = 1 + i32::from(detail.is_some());
    let h = 2 * pad + lines * line_h;
    let panel = Rect {
        x: (window.0 - w) / 2,
        y: ((window.1 - h) / 2).max(0),
        w,
        h,
    };
    push_shaded_panel(list, scale, panel, window);
    let (left, right) = (panel.x + pad, panel.x + panel.w - pad);
    let rows = [
        (heading, bold_face, FontStyle::Bold),
        (detail.unwrap_or(""), face, FontStyle::Regular),
    ];
    for (row, (text, face, style)) in rows.into_iter().take(lines as usize).enumerate() {
        let top = panel.y + pad + row as i32 * line_h;
        let baseline = top + (line_h - (m.ascent + m.descent)) / 2 + m.ascent;
        let end = left + shape::text_advance(face, text).ceil() as i32;
        let key = FaceKey::Ui {
            size: ctx.body_size,
            style,
        };
        list.push(clip_text_x(
            text_cmd(key, left, baseline, end, CONFIRM_TEXT, text.to_string(), m),
            left,
            right,
        ));
    }
}

/// Draw what a tab whose text has not arrived shows in its body: Loading, or why the
/// read failed, on the first line of the column whose left edge is left.
pub(crate) fn push_pane_status(
    list: &mut DisplayList,
    fonts: &Fonts,
    rect: Rect,
    (left, top): (i32, i32),
    body_size: u32,
    (text, color): (&str, u32),
) {
    let m = fonts.ui_metrics(body_size);
    let face = fonts.ui_face(body_size, FontStyle::Regular);
    let right = rect.x + rect.w - (left - rect.x);
    let end = left + shape::text_advance(face, text).ceil() as i32;
    let key = FaceKey::Ui {
        size: body_size,
        style: FontStyle::Regular,
    };
    let baseline = top + m.ascent;
    list.push(clip_text_x(
        text_cmd(key, left, baseline, end, color, text.to_string(), m),
        left,
        right.max(left),
    ));
}

/// Where the body of a tab whose note does not exist puts its two lines and the
/// button that makes the note. Shared by the painter and the pointer hit-testing.
#[derive(Clone, Copy)]
pub(crate) struct MissingNoteLayout {
    left: i32,
    right: i32,
    /// The baseline of each line: what is wrong, and the note's path.
    baselines: [i32; 2],
    button: Rect,
}

impl MissingNoteLayout {
    /// Whether window point (x, y) is on the button.
    pub(crate) fn on_button(&self, x: f32, y: f32) -> bool {
        rect_contains(self.button, x, y)
    }
}

const MISSING_NOTE: &str = "This note does not exist";
const CREATE_NOTE: &str = "Create note";

/// Lay out the body of a tab whose note does not exist, in the pane rect from the corner
/// its text would start from.
pub(crate) fn missing_note_layout(
    fonts: &Fonts,
    rect: Rect,
    (left, top): (i32, i32),
    scale: Scale,
    body_size: u32,
) -> MissingNoteLayout {
    let m = fonts.ui_metrics(body_size);
    let face = fonts.ui_face(body_size, FontStyle::Regular);
    let row_h = m.ascent + m.descent;
    let line_h = row_h + scale.px(CONFIRM_LINE_VPAD);
    let pad = (body_size as i32 / 2).max(4);
    let right = (rect.x + rect.w - (left - rect.x)).max(left);
    let label_w = shape::text_advance(face, CREATE_NOTE).ceil() as i32;
    MissingNoteLayout {
        left,
        right,
        baselines: [top + m.ascent, top + line_h + m.ascent],
        button: Rect {
            x: left,
            y: top + 2 * line_h + scale.px(CONFIRM_GAP),
            w: label_w + 2 * pad,
            h: row_h + pad,
        },
    }
}

/// Draw the body of a tab whose note does not exist: that it does not, the path the
/// link led to, and the button that makes the note, lit under the pointer.
pub(crate) fn push_missing_note(
    list: &mut DisplayList,
    fonts: &Fonts,
    layout: &MissingNoteLayout,
    body_size: u32,
    path: String,
    lit: bool,
) {
    let m = fonts.ui_metrics(body_size);
    let face = fonts.ui_face(body_size, FontStyle::Regular);
    let key = FaceKey::Ui {
        size: body_size,
        style: FontStyle::Regular,
    };
    let lines = [
        (MISSING_NOTE.to_string(), FOREGROUND),
        (path, PANE_STATUS_TEXT),
    ];
    for ((text, color), baseline) in lines.into_iter().zip(layout.baselines) {
        let end = layout.left + shape::text_advance(face, &text).ceil() as i32;
        list.push(clip_text_x(
            text_cmd(key, layout.left, baseline, end, color, text, m),
            layout.left,
            layout.right,
        ));
    }
    let fill = if lit {
        CONFIRM_BUTTON_HOVER_BG
    } else {
        CONFIRM_BUTTON_BG
    };
    push_button(list, (face, key, m), layout.button, CREATE_NOTE, fill);
}

/// Draw the confirm: a shade over the whole window, then the panel with its heading,
/// the documents at risk, and its buttons, the focused one filled the way a
/// selected row is.
pub(crate) fn push_confirm(
    list: &mut DisplayList,
    ctx: &BarCtx,
    confirm: &Confirm,
    layout: &ConfirmLayout,
    window: (i32, i32),
) {
    let scale = ctx.scale;
    let panel = layout.panel;
    push_shaded_panel(list, scale, panel, window);

    let m = ctx.metrics();
    let regular = FaceKey::Ui {
        size: ctx.body_size,
        style: FontStyle::Regular,
    };
    let bold = FaceKey::Ui {
        size: ctx.body_size,
        style: FontStyle::Bold,
    };
    let face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Regular);
    let bold_face = ctx.fonts.ui_face(ctx.body_size, FontStyle::Bold);
    let (left, right) = (panel.x + layout.pad, panel.x + panel.w - layout.pad);
    // One line of text whose row starts at top, clipped to the panel's padding.
    let mut line = |top: i32, (face, key): (&Face, FaceKey), color: u32, text: String| {
        let baseline = top + (layout.line_h - (m.ascent + m.descent)) / 2 + m.ascent;
        let end = left + shape::text_advance(face, &text).ceil() as i32;
        list.push(clip_text_x(
            text_cmd(key, left, baseline, end, color, text, m),
            left,
            right,
        ));
    };
    line(
        layout.top,
        (bold_face, bold),
        CONFIRM_TEXT,
        confirm.heading(),
    );
    let mut top = layout.top + layout.line_h + scale.px(CONFIRM_GAP);
    for item in confirm.items().iter().take(layout.lines) {
        line(top, (face, regular), CONFIRM_TEXT, confirm.line(item));
        top += layout.line_h;
    }
    if layout.count {
        let left_out = confirm.items().len().saturating_sub(layout.lines) + confirm.more();
        let text = format!("and {left_out} more");
        line(top, (face, regular), CONFIRM_HINT, text);
    }

    for (i, (&choice, &rect)) in confirm.choices().iter().zip(&layout.buttons).enumerate() {
        let fill = if i == confirm.focused() {
            PANEL_SELECTION_COLOR
        } else if confirm.hover() == Some(i) {
            CONFIRM_BUTTON_HOVER_BG
        } else {
            CONFIRM_BUTTON_BG
        };
        push_button(list, (face, regular, m), rect, confirm.label(choice), fill);
    }
}

#[cfg(test)]
mod tests {
    use crate::platform::test_dir::TestDir;
    use std::time::{Duration, Instant};

    use crate::paint::*;
    use crate::theme::{FONT_SIZE, RAIL_W, VAULT_COLORS};

    /// The app's real font stack at the body size, so a panel is measured against the
    /// same text the painter draws.
    fn test_fonts() -> Fonts {
        Fonts::with_config(
            &crate::platform::freetype::FontConfig::default(),
            &[FONT_SIZE],
            1.5,
        )
        .expect("open the default fonts")
    }

    #[test]
    fn the_diff_view_tints_each_side_and_numbers_its_lines() {
        use crate::pane::{DiffView, DocId};
        use crate::theme::{
            AI_DELETE_BG, AI_INSERT_BG, DIFF_DELETE_ACCENT, DIFF_DIVIDER, DIFF_INSERT_ACCENT,
        };

        let fonts = test_fonts();
        let view = Rect {
            x: 0,
            y: 0,
            w: 900,
            h: 400,
        };
        let mut diff = DiffView::new(
            DocId::from_raw(0),
            (0, 7),
            0,
            "teh cat".into(),
            "the cat".into(),
            "Fix spelling & grammar",
        );
        let cols = diff_columns(view, Scale::ONE, FONT_SIZE, &fonts);
        diff.ensure_layouts(&fonts, &cols, Scale::ONE, FONT_SIZE);
        let mut list: DisplayList = Vec::new();
        push_diff_view(
            &mut list,
            &BarCtx::new(&fonts, Scale::ONE, FONT_SIZE),
            view,
            &diff,
            FONT_SIZE,
            &scroll::Scrollbar::default(),
        );

        // The removed word is washed red on the left; the added word is washed green on
        // the right. Neither is struck through.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == AI_DELETE_BG))
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == AI_INSERT_BG))
        );
        // Both sides draw their text.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text.contains("teh")))
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text.contains("the cat")))
        );
        // A line-number gutter numbers the first line on each side; this line changed, so
        // its number takes the accent color (red on the left, green on the right).
        assert!(list.iter().any(|c| matches!(
            c,
            DrawCmd::Text { text, color, .. } if text == "1" && *color == DIFF_DELETE_ACCENT
        )));
        assert!(list.iter().any(|c| matches!(
            c,
            DrawCmd::Text { text, color, .. } if text == "1" && *color == DIFF_INSERT_ACCENT
        )));
        // The two columns are parted by a divider.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == DIFF_DIVIDER))
        );
    }

    #[test]
    fn a_one_sided_change_hatches_the_empty_half_and_bands_the_added_line() {
        use crate::pane::{DiffView, DocId};
        use crate::theme::{
            DIFF_GUTTER_BORDER, DIFF_GUTTER_TEXT, DIFF_HATCH, DIFF_INSERT_ACCENT,
            DIFF_LINE_INSERT_BG,
        };

        let fonts = test_fonts();
        // A non-zero top (as a real pane sits below the top bar), so the test also guards
        // that the aligned content is placed in the pane rather than above it.
        let view = Rect {
            x: 0,
            y: 40,
            w: 900,
            h: 400,
        };
        // A line inserted between two kept lines: "a\nc" -> "a\nb\nc". The new middle
        // line has no counterpart on the left, so that half is hatched and the added
        // line is banded and accented on the right.
        let mut diff = DiffView::new(
            DocId::from_raw(0),
            (0, 3),
            0,
            "a\nc".into(),
            "a\nb\nc".into(),
            "Fix spelling & grammar",
        );
        let cols = diff_columns(view, Scale::ONE, FONT_SIZE, &fonts);
        diff.ensure_layouts(&fonts, &cols, Scale::ONE, FONT_SIZE);
        let mut list: DisplayList = Vec::new();
        push_diff_view(
            &mut list,
            &BarCtx::new(&fonts, Scale::ONE, FONT_SIZE),
            view,
            &diff,
            FONT_SIZE,
            &scroll::Scrollbar::default(),
        );

        // The empty left half of the added line has a hatched text area and a solid
        // gutter of the same tone.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Hatch { color, .. } if *color == DIFF_HATCH))
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == DIFF_HATCH))
        );
        // The added line carries a faint full-line wash (extending into its gutter) and
        // its line number is drawn in the green accent.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == DIFF_LINE_INSERT_BG))
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { color, .. } if *color == DIFF_INSERT_ACCENT))
        );
        // The right side numbers three lines, the left only two: the gutter numbers are
        // the real line numbers, aligned across the change.
        let numbers: Vec<&str> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, .. } if text.chars().all(|ch| ch.is_ascii_digit()) => {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(numbers.iter().filter(|n| **n == "3").count(), 1);
        assert_eq!(numbers.iter().filter(|n| **n == "2").count(), 2);
        // The unchanged first line's number is drawn in the dim gutter tone (only changed
        // lines take an accent color).
        assert!(list.iter().any(|c| matches!(
            c,
            DrawCmd::Text { text, color, .. } if text == "1" && *color == DIFF_GUTTER_TEXT
        )));
        // A subtle hairline parts each gutter from its text.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == DIFF_GUTTER_BORDER))
        );
        // Nothing is drawn above the pane top: the aligned bands are placed in the pane's
        // window space, not at the window origin.
        let min_text_y = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { baseline, .. } => Some(*baseline),
                _ => None,
            })
            .min()
            .expect("some text");
        assert!(min_text_y >= view.y, "text is drawn above the pane top");
    }

    #[test]
    fn a_wholly_added_list_item_washes_its_bullet_too() {
        use crate::pane::{DiffView, DocId};
        use crate::theme::{AI_INSERT_BG, MARKER_COLOR};

        let fonts = test_fonts();
        let view = Rect {
            x: 0,
            y: 0,
            w: 900,
            h: 400,
        };
        // A bullet item added at the end: its whole line changed, so the wash must reach
        // its bullet decoration rather than starting at the text past the collapsed marker.
        let mut diff = DiffView::new(
            DocId::from_raw(0),
            (0, 0),
            0,
            "- a\n- b".into(),
            "- a\n- b\n- c".into(),
            "x",
        );
        let cols = diff_columns(view, Scale::ONE, FONT_SIZE, &fonts);
        diff.ensure_layouts(&fonts, &cols, Scale::ONE, FONT_SIZE);
        let mut list: DisplayList = Vec::new();
        push_diff_view(
            &mut list,
            &BarCtx::new(&fonts, Scale::ONE, FONT_SIZE),
            view,
            &diff,
            FONT_SIZE,
            &scroll::Scrollbar::default(),
        );

        // The bullet disc of the added line, and the strong wash on that same row.
        let disc = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == MARKER_COLOR => Some(*rect),
                _ => None,
            })
            .max_by_key(|r| r.y)
            .expect("a bullet disc for the added item");
        let wash = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Fill { rect, color } if *color == AI_INSERT_BG => Some(*rect),
                _ => None,
            })
            .find(|r| r.y <= disc.y && r.y + r.h >= disc.y + disc.h)
            .expect("a strong wash on the added item's row");
        // The wash's left edge reaches the disc, so the bullet sits inside the highlight.
        assert!(
            wash.x <= disc.x,
            "the wash (x={}) does not reach the bullet (x={})",
            wash.x,
            disc.x
        );
    }

    #[test]
    fn a_long_palette_query_keeps_the_caret_inside_the_field() {
        use crate::palette::Palette;

        let fonts = test_fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        // A query far longer than the field, typed into the custom-prompt input.
        let mut p = Palette::query_input("Describe the change");
        for _ in 0..200 {
            p.push('x');
        }
        let layout = p.layout(&fonts, FONT_SIZE, Scale::ONE, (600, 800));
        let mut list: DisplayList = Vec::new();
        push_palette(&mut list, &ctx, &p, &layout, Some(CaretTone::Bright));

        // The caret is the one CARET_COLOR fill; it must stay within the field
        // rather than running off past the panel's edge with the text.
        let caret = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::Fill { rect, color } if *color == CARET_COLOR => Some(*rect),
                _ => None,
            })
            .expect("a caret fill");
        assert!(caret.x >= layout.field.x, "the caret is left of the field");
        assert!(
            caret.x + caret.w <= layout.field.x + layout.field.w,
            "the caret runs past the field's right edge"
        );
        // The query text is drawn clipped to the field, so what scrolls off does not
        // spill into the panel's padding.
        assert!(list.iter().any(
            |c| matches!(c, DrawCmd::Text { clip_x: Some(_), color, .. } if *color == PALETTE_TEXT)
        ));
    }

    #[test]
    fn an_unfocused_window_draws_the_palette_without_its_caret() {
        use crate::palette::Palette;

        let fonts = test_fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let mut p = Palette::query_input("Describe the change");
        p.push('x');
        let layout = p.layout(&fonts, FONT_SIZE, Scale::ONE, (600, 800));
        let mut focused: DisplayList = Vec::new();
        push_palette(&mut focused, &ctx, &p, &layout, Some(CaretTone::Bright));
        let mut unfocused: DisplayList = Vec::new();
        push_palette(&mut unfocused, &ctx, &p, &layout, None);

        let is_caret =
            |c: &DrawCmd| matches!(c, DrawCmd::Fill { color, .. } if *color == CARET_COLOR);
        assert_eq!(focused.iter().filter(|c| is_caret(c)).count(), 1);
        // The caret fill is the only difference: the query keeps its place, so the
        // text does not shift when focus comes and goes.
        let without_caret: DisplayList = focused.into_iter().filter(|c| !is_caret(c)).collect();
        assert_eq!(without_caret, unfocused);
    }

    /// A rail column the width the theme asks for, at scale 1.0.
    fn rail(h: i32) -> Rect {
        Rect {
            x: 0,
            y: 0,
            w: RAIL_W,
            h,
        }
    }

    #[test]
    fn rail_chips_are_squares_stacked_from_the_top() {
        let chips: Vec<Rect> = rail_buttons(rail(700), 3, Scale::ONE)
            .map(|(_, c)| c)
            .collect();
        assert_eq!(chips.len(), 3);
        let side = RAIL_W - 2 * RAIL_PAD;
        for (i, chip) in chips.iter().enumerate() {
            // Square, inset from both edges, so the chip is centered in the column.
            assert_eq!((chip.w, chip.h), (side, side));
            assert_eq!(chip.x, RAIL_PAD);
            assert_eq!(RAIL_W - (chip.x + chip.w), RAIL_PAD);
            assert_eq!(chip.y, RAIL_PAD + i as i32 * (side + RAIL_GAP));
        }
        // Stacked with a gap between, never overlapping.
        assert_eq!(chips[1].y - (chips[0].y + chips[0].h), RAIL_GAP);
    }

    #[test]
    fn rail_chips_stack_from_their_regions_top_not_the_windows() {
        // The chip region starts below the top bar, and the chips follow it down: the
        // padding is measured from the region, and one that would hang off the rail's
        // bottom is still dropped.
        let region = Rect { y: 30, ..rail(670) };
        let chips: Vec<Rect> = rail_buttons(region, 2, Scale::ONE)
            .map(|(_, c)| c)
            .collect();
        assert_eq!(chips[0].y, 30 + RAIL_PAD);
        assert_eq!(chips[1].y, chips[0].y + chips[0].h + RAIL_GAP);
        assert!(chips.iter().all(|c| c.y + c.h <= region.y + region.h));
    }

    #[test]
    fn rail_chips_are_indexed_by_their_vault() {
        let indices: Vec<usize> = rail_buttons(rail(700), 4, Scale::ONE)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(indices, vec![0, 1, 2, 3]);
    }

    #[test]
    fn rail_drops_the_chips_that_do_not_fit() {
        // A column two chips tall offers two vaults, not the four configured: a chip
        // hanging off the bottom is neither drawn nor clickable.
        let side = RAIL_W - 2 * RAIL_PAD;
        let two = RAIL_PAD + 2 * side + RAIL_GAP;
        let chips: Vec<Rect> = rail_buttons(rail(two), 4, Scale::ONE)
            .map(|(_, c)| c)
            .collect();
        assert_eq!(chips.len(), 2);
        assert!(chips.iter().all(|c| c.y + c.h <= two));
        // One pixel short of the second chip's bottom edge drops it.
        assert_eq!(rail_buttons(rail(two - 1), 4, Scale::ONE).count(), 1);
    }

    #[test]
    fn rail_chips_scale_with_the_display() {
        let scale = Scale::from_120(240);
        let column = Rect {
            w: scale.px(RAIL_W),
            ..rail(1400)
        };
        let (_, chip) = rail_buttons(column, 1, scale).next().expect("one chip");
        assert_eq!(chip.w, scale.px(RAIL_W) - 2 * scale.px(RAIL_PAD));
        assert_eq!(chip.x, scale.px(RAIL_PAD));
    }

    #[test]
    fn rail_offers_no_chips_without_vaults() {
        assert_eq!(rail_buttons(rail(700), 0, Scale::ONE).count(), 0);
    }

    #[test]
    fn chip_ink_takes_the_side_that_reads_on_the_fill() {
        // The extremes are unambiguous either way.
        assert_eq!(chip_ink(0x00ff_ffff), RAIL_INK_DARK);
        assert_eq!(chip_ink(0x0000_0000), RAIL_INK_LIGHT);
        // Green carries most of the luminance and blue almost none, so a pure blue
        // takes light ink while a pure green, no brighter in raw bytes, takes dark.
        assert_eq!(chip_ink(0x0000_00ff), RAIL_INK_LIGHT);
        assert_eq!(chip_ink(0x0000_ff00), RAIL_INK_DARK);
    }

    #[test]
    fn every_palette_color_carries_legible_initials() {
        // WCAG's AA floor for text. The palette is tuned to clear it; a color added
        // to it that cannot is a color the rail should not deal.
        for color in VAULT_COLORS {
            let ratio = contrast(color, chip_ink(color));
            assert!(ratio >= 4.5, "{color:#08x} inks at only {ratio:.2}:1",);
        }
    }

    #[test]
    fn contrast_runs_from_one_to_twenty_one() {
        assert!((contrast(0x0012_3456, 0x0012_3456) - 1.0).abs() < 0.001);
        assert!((contrast(0x0000_0000, 0x00ff_ffff) - 21.0).abs() < 0.001);
        // Symmetric: it is a ratio between two colors, not of one against another.
        assert_eq!(
            contrast(0x0000_0000, 0x00ff_ffff),
            contrast(0x00ff_ffff, 0x0000_0000)
        );
    }

    /// The tick strip's per-match tops, matching what the app derives from its line
    /// index: each match's line baseline.
    fn tick_tops(layout: &Layout, matches: &[(usize, usize)]) -> Vec<i32> {
        matches
            .iter()
            .map(|&(start, _)| {
                let idx = layout
                    .lines()
                    .partition_point(|l| l.start <= start)
                    .saturating_sub(1);
                layout.lines().get(idx).map_or(0, |l| l.baseline)
            })
            .collect()
    }
    use crate::rope::Rope;
    use crate::theme::CARET_RESTING_COLOR;

    /// A pane at the window origin, the shape the layout helpers below build into,
    /// with a document no taller than the column (so no scrollbar) and a bar at rest.
    const RESTING_BAR: scroll::Scrollbar = scroll::Scrollbar::hidden();

    fn view(w: i32, h: i32) -> Rect {
        Rect { x: 0, y: 0, w, h }
    }

    fn paint_params(w: i32, h: i32) -> PaintParams<'static> {
        PaintParams {
            view: view(w, h),
            scroll_y: 0,
            content_height: h,
            scrollbar: &RESTING_BAR,
            scale: Scale::ONE,
            body_size: FONT_SIZE,
            selection: None,
            caret: None,
            find: None,
            table_hover: None,
            fold_hover: None,
            diff: None,
        }
    }

    /// A tab occupying `[x, x + w)` on the strip, with the close box irrelevant to
    /// the drop math.
    fn tab_at(x: i32, w: i32) -> TabHit {
        TabHit {
            rect: Rect { x, y: 0, w, h: 30 },
            close: Rect {
                x: x + w,
                y: 0,
                w: 0,
                h: 0,
            },
        }
    }

    /// Tab views from labels plus their unsaved flags and holds, padded with false
    /// and Open, for the strip painting and geometry tests.
    fn views<'a>(labels: &[&'a str], unsaved: &[bool], holds: &[Hold]) -> Vec<TabView<'a>> {
        labels
            .iter()
            .enumerate()
            .map(|(i, label)| TabView {
                label,
                unsaved: unsaved.get(i).copied().unwrap_or(false),
                hold: holds.get(i).copied().unwrap_or(Hold::Open),
                gone: false,
            })
            .collect()
    }

    /// `n` unlabeled, unpinned tabs, for the tests that only measure widths.
    fn plain_views(n: usize) -> Vec<TabView<'static>> {
        views(&vec![""; n], &[], &[])
    }

    #[test]
    fn tab_drop_index_tracks_the_neighbors_the_pointer_has_passed() {
        // Three tabs of unequal width: [0,100), [100,150), [150,300); midpoints at
        // 50, 125, 225.
        let tabs = vec![tab_at(0, 100), tab_at(100, 50), tab_at(150, 150)];

        // Dragging the first tab. It stays at 0 while left of tab 1's midpoint,
        // slides past tab 1 beyond 125, then past tab 2 beyond 225.
        assert_eq!(tab_drop_index(&tabs, Some(0), 40.0), 0);
        assert_eq!(tab_drop_index(&tabs, Some(0), 130.0), 1);
        assert_eq!(tab_drop_index(&tabs, Some(0), 260.0), 2);

        // Dragging the last tab back toward the front: the dragged tab's own slot is
        // skipped, so only tabs 0 and 1 count.
        assert_eq!(tab_drop_index(&tabs, Some(2), 260.0), 2);
        assert_eq!(tab_drop_index(&tabs, Some(2), 110.0), 1);
        assert_eq!(tab_drop_index(&tabs, Some(2), 30.0), 0);

        // Dropping a tab in from the other pane: none of these tabs is the dragged
        // one, so every midpoint the pointer passed counts toward the insert slot.
        assert_eq!(tab_drop_index(&tabs, None, 30.0), 0);
        assert_eq!(tab_drop_index(&tabs, None, 130.0), 2);
        assert_eq!(tab_drop_index(&tabs, None, 260.0), 3);
    }

    /// Whether `r` sits inside a `window`-sized window, padding included.
    fn within(r: Rect, window: (i32, i32)) -> bool {
        let pad = IMAGE_VIEW_PAD;
        r.x >= pad && r.y >= pad && r.x + r.w <= window.0 - pad && r.y + r.h <= window.1 - pad
    }

    /// How far `r`'s aspect is from `w`/`h`'s, as a fraction.
    fn aspect_error(r: Rect, w: u32, h: u32) -> f32 {
        let want = w as f32 / h as f32;
        let got = r.w as f32 / r.h as f32;
        (got - want).abs() / want
    }

    #[test]
    fn a_picture_too_big_for_the_window_is_shrunk_to_fit() {
        let window = (1000, 800);
        let r = image_view_rect(window, (4000, 2000), Scale::ONE);
        assert!(within(r, window), "{r:?}");
        assert!(aspect_error(r, 4000, 2000) < 0.01, "{r:?}");
        // Wider than it is tall, so the width is what runs out: it uses all of it.
        assert_eq!(r.w, window.0 - 2 * IMAGE_VIEW_PAD);
    }

    #[test]
    fn a_tall_picture_is_fitted_by_its_height() {
        let window = (1000, 800);
        let r = image_view_rect(window, (500, 4000), Scale::ONE);
        assert!(within(r, window), "{r:?}");
        assert!(aspect_error(r, 500, 4000) < 0.01, "{r:?}");
        assert_eq!(r.h, window.1 - 2 * IMAGE_VIEW_PAD);
    }

    #[test]
    fn a_small_picture_is_shown_at_its_own_size() {
        // Never blown up: a picture past its own pixels is a picture of its pixels,
        // and the point of opening it is to see what is in it.
        let window = (1000, 800);
        let r = image_view_rect(window, (64, 48), Scale::ONE);
        assert_eq!((r.w, r.h), (64, 48));
        // And centered in the window, not in the padded box.
        assert_eq!(r.x, (1000 - 64) / 2);
        assert_eq!(r.y, (800 - 48) / 2);
    }

    #[test]
    fn a_picture_is_centered_whichever_way_it_fits() {
        let window = (1000, 800);
        for size in [(4000u32, 2000u32), (500, 4000), (64, 48), (900, 700)] {
            let r = image_view_rect(window, size, Scale::ONE);
            assert_eq!(r.x, (window.0 - r.w) / 2, "{size:?} across");
            assert_eq!(r.y, (window.1 - r.h) / 2, "{size:?} down");
        }
    }

    #[test]
    fn a_picture_exactly_the_padded_size_is_left_alone() {
        let window = (1000, 800);
        let (w, h) = (
            (window.0 - 2 * IMAGE_VIEW_PAD) as u32,
            (window.1 - 2 * IMAGE_VIEW_PAD) as u32,
        );
        let r = image_view_rect(window, (w, h), Scale::ONE);
        assert_eq!((r.w as u32, r.h as u32), (w, h), "no shrink, no growth");
    }

    #[test]
    fn a_picture_in_a_window_smaller_than_its_padding_still_has_a_size() {
        // A window shrunk to nothing must not give a rectangle of nothing (or of a
        // negative something the renderer would refuse).
        let r = image_view_rect((10, 10), (4000, 2000), Scale::ONE);
        assert!(r.w >= 1 && r.h >= 1, "{r:?}");
    }

    #[test]
    fn a_picture_with_no_size_still_has_a_rectangle() {
        let r = image_view_rect((1000, 800), (0, 0), Scale::ONE);
        assert!(r.w >= 1 && r.h >= 1, "{r:?}");
    }

    #[test]
    fn the_view_covers_the_window_and_then_draws_the_picture() {
        // The backdrop is what makes it a view rather than a picture floating over the
        // text: it covers everything, and the picture goes on top of it.
        let mut list = Vec::new();
        push_image_view(&mut list, (1000, 800), (4000, 2000), "shot.png", Scale::ONE);
        assert_eq!(list.len(), 2);
        match &list[0] {
            DrawCmd::Fill { rect, .. } => {
                assert_eq!((rect.x, rect.y, rect.w, rect.h), (0, 0, 1000, 800));
            }
            other => panic!("the backdrop is a fill, not {other:?}"),
        }
        match &list[1] {
            DrawCmd::Image { rect, path } => {
                assert_eq!(path, "shot.png");
                assert_eq!(
                    *rect,
                    image_view_rect((1000, 800), (4000, 2000), Scale::ONE)
                );
            }
            other => panic!("the picture is an image, not {other:?}"),
        }
    }

    #[test]
    fn rail_drop_index_tracks_the_chips_the_pointer_has_passed() {
        let chips = rail(700);
        let stack: Vec<Rect> = rail_buttons(chips, 3, Scale::ONE).map(|(_, r)| r).collect();
        let mid = |i: usize| stack[i].y as f32 + stack[i].h as f32 / 2.0;

        // Dragging the first chip down: it holds its slot until it passes the chip
        // below's midpoint, then takes that slot, and so on.
        assert_eq!(rail_drop_index(chips, 3, Scale::ONE, Some(0), mid(0)), 0);
        assert_eq!(
            rail_drop_index(chips, 3, Scale::ONE, Some(0), mid(1) + 1.0),
            1
        );
        assert_eq!(
            rail_drop_index(chips, 3, Scale::ONE, Some(0), mid(2) + 1.0),
            2
        );

        // Dragging the last chip up: its own slot is skipped, so only the chips above
        // it count and it can reach the top.
        assert_eq!(
            rail_drop_index(chips, 3, Scale::ONE, Some(2), mid(2) + 1.0),
            2
        );
        assert_eq!(rail_drop_index(chips, 3, Scale::ONE, Some(2), mid(0)), 0);
    }

    #[test]
    fn rail_drop_index_never_leaves_the_rail() {
        // A pointer dragged off the top or the bottom of the window still names a slot
        // the rail has, so a chip cannot be dropped out of it.
        let chips = rail(700);
        assert_eq!(rail_drop_index(chips, 3, Scale::ONE, Some(1), -500.0), 0);
        assert_eq!(rail_drop_index(chips, 3, Scale::ONE, Some(1), 5000.0), 2);
    }

    /// Three vaults and the fonts to draw their chips, for the rail-drag tests.
    fn rail_test_vaults() -> Vec<Vault> {
        crate::config::vaults(
            ["/home/user/notes", "/home/user/work", "/home/user/journal"]
                .iter()
                .map(std::path::PathBuf::from),
        )
    }

    /// The chips drawn, in the order pushed, for saved vaults with no picture.
    fn chip_bodies(list: &DisplayList) -> Vec<Rect> {
        list.iter()
            .filter_map(|cmd| match cmd {
                DrawCmd::RoundRect { rect, .. } => Some(*rect),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_dragged_chip_leaves_a_gap_and_is_drawn_over_the_rest() {
        // The chip in flight is not in the stack (its slot is the gap the drop will
        // fill) and is drawn last, so it passes over its neighbors.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let mut vaults = rail_test_vaults();
        vaults[0].grown = 1.0;
        let chips = rail(700);
        let resting: Vec<Rect> = rail_buttons(chips, 3, Scale::ONE).map(|(_, r)| r).collect();

        let mut list = Vec::new();
        push_rail(
            &mut list,
            &ctx,
            chips,
            chips,
            &RailView {
                vaults: &vaults,
                hovered: None,
                drag: Some(RailDragView { vault: 0, top: 400 }),
            },
        );
        // Two chips at rest (1 and 2), then the dragged one last, at the pointer and
        // still the size of the active vault's.
        let in_flight = Rect {
            y: 400,
            ..resting[0]
        };
        let expected = [(resting[1], 0.0), (resting[2], 0.0), (in_flight, 1.0)]
            .map(|(slot, grown)| chip_in_slot(slot, grown, Scale::ONE).0);
        assert_eq!(chip_bodies(&list), expected);
    }

    #[test]
    fn the_active_chip_is_larger_and_moves_no_other() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        for scale in [Scale::ONE, Scale::from_120(180), Scale::from_120(240)] {
            let ctx = BarCtx::new(&fonts, scale, FONT_SIZE);
            let column = Rect {
                x: 0,
                y: 0,
                w: scale.px(RAIL_W),
                h: scale.px(700),
            };
            let slots: Vec<Rect> = rail_buttons(column, 3, scale).map(|(_, r)| r).collect();
            let drawn = |grown: [f32; 3]| {
                let mut vaults = rail_test_vaults();
                for (vault, grown) in vaults.iter_mut().zip(grown) {
                    vault.grown = grown;
                }
                let mut list = Vec::new();
                push_rail(
                    &mut list,
                    &ctx,
                    column,
                    column,
                    &RailView {
                        vaults: &vaults,
                        hovered: None,
                        drag: None,
                    },
                );
                chip_bodies(&list)
            };
            let first = drawn([1.0, 0.0, 0.0]);
            let between = drawn([0.5, 0.5, 0.0]);
            let second = drawn([0.0, 1.0, 0.0]);
            assert_eq!(first[2], second[2], "the third chip has no part in it");
            assert!(first[0].w > between[0].w && between[0].w > second[0].w);
            assert!(first[1].w < between[1].w && between[1].w < second[1].w);
            for chips in [&first, &between, &second] {
                for (chip, slot) in chips.iter().zip(&slots) {
                    // Every chip is a square about the middle of its slot.
                    assert_eq!(chip.w, chip.h);
                    assert_eq!(chip.x - slot.x, slot.x + slot.w - (chip.x + chip.w));
                    assert_eq!(chip.y - slot.y, slot.y + slot.h - (chip.y + chip.h));
                    assert!(chip.x > column.x && chip.x + chip.w < column.x + column.w);
                }
            }
            // The active chip is as far from its neighbors as the slots are apart.
            assert_eq!(first[1].y - (first[0].y + first[0].h), scale.px(RAIL_GAP));
            assert_eq!(
                second[2].y - (second[1].y + second[1].h),
                scale.px(RAIL_GAP)
            );
            // A picture is baked at the largest size it is drawn at.
            assert_eq!(rail_icon_px(column, scale).side as i32, first[0].w);
        }
    }

    #[test]
    fn a_dragged_chip_stops_at_the_ends_of_the_rail() {
        // Dragged past the rail's ends, the chip stops there rather than following the
        // pointer out of the column.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let vaults = rail_test_vaults();
        let chips = rail(700);
        for (top, expect_within) in [(-9999, true), (9999, true)] {
            let mut list = Vec::new();
            push_rail(
                &mut list,
                &ctx,
                chips,
                chips,
                &RailView {
                    vaults: &vaults,
                    hovered: None,
                    drag: Some(RailDragView { vault: 0, top }),
                },
            );
            let drawn = list
                .iter()
                .find_map(|cmd| match cmd {
                    DrawCmd::RoundRect { rect, .. } => Some(*rect),
                    _ => None,
                })
                .expect("the chip is drawn");
            assert_eq!(
                drawn.y >= chips.y && drawn.y + drawn.h <= chips.y + chips.h,
                expect_within,
                "a chip dragged to {top} stays in the rail"
            );
        }
    }

    #[test]
    fn a_pictured_chip_shows_the_rail_through_its_picture() {
        // A picture with transparent corners or padding shows the rail there, not the
        // vault's color: a saved chip draws the picture alone, and a temporary one
        // keeps its colored ring with the rail punched out from under the picture.
        #[derive(Debug, PartialEq)]
        enum Drawn {
            Fill(u32),
            Image(String),
        }
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let chips = rail(700);
        let mut vaults = rail_test_vaults();
        vaults[1].kind = VaultKind::Temporary;
        for vault in &mut vaults[..2] {
            vault.icon_keys = Some(crate::config::IconKeys {
                rest: "rest".to_string(),
                hover: "hover".to_string(),
            });
        }
        let slots: Vec<Rect> = rail_buttons(chips, 3, Scale::ONE).map(|(_, r)| r).collect();
        for hovered in [None, Some(0), Some(1)] {
            let mut list = Vec::new();
            push_rail(
                &mut list,
                &ctx,
                chips,
                chips,
                &RailView {
                    vaults: &vaults,
                    hovered,
                    drag: None,
                },
            );
            let within = |r: Rect, slot: Rect| {
                r.x >= slot.x
                    && r.y >= slot.y
                    && r.x + r.w <= slot.x + slot.w
                    && r.y + r.h <= slot.y + slot.h
            };
            let drawn = |slot: Rect| -> Vec<Drawn> {
                list.iter()
                    .filter_map(|cmd| match cmd {
                        DrawCmd::RoundRect { rect, color, .. } if within(*rect, slot) => {
                            Some(Drawn::Fill(*color))
                        }
                        DrawCmd::Image { rect, path } if within(*rect, slot) => {
                            Some(Drawn::Image(path.clone()))
                        }
                        _ => None,
                    })
                    .collect()
            };
            let image = |i: usize| {
                Drawn::Image(if hovered == Some(i) { "hover" } else { "rest" }.to_string())
            };
            assert_eq!(drawn(slots[0]), [image(0)], "hovered {hovered:?}");
            let ring = if hovered == Some(1) {
                pixel::tint(vaults[1].color, RAIL_HOVER_INK, RAIL_HOVER_LIFT)
            } else {
                vaults[1].color
            };
            assert_eq!(
                drawn(slots[1]),
                [Drawn::Fill(ring), Drawn::Fill(RAIL_BG), image(1)],
                "hovered {hovered:?}"
            );
            assert_eq!(drawn(slots[2]), [Drawn::Fill(vaults[2].color)]);
        }
    }

    #[test]
    fn top_bar_draws_tabs_with_the_active_one_highlighted() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let top = top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE);
        let bar = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: top,
        };
        let strip_rect = Rect {
            x: 206,
            y: 0,
            w: 594,
            h: top,
        };
        // Two tabs, the second active.
        let tabs = views(&["intro", "todo"], &[], &[]);
        let strips = [
            Some(TabStrip {
                rect: strip_rect,
                tabs: &tabs,
                active: 1,
                hovered: None,
                close_hover: None,
                new_hover: false,
                scroll_x: 0,
                drag: None,
            }),
            None,
        ];
        // The splitter left of pane A.
        let splitter = Rect {
            x: 200,
            y: top,
            w: 6,
            h: 100,
        };
        let mut list: DisplayList = Vec::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(&mut list, &ctx, bar, strips, [Some(splitter), None]);

        let has_text = |s: &str| {
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text == s))
        };
        // The strip fill and both tab labels reach the list.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == TOP_BAR_BG)),
            "top bar background"
        );
        assert!(has_text("intro"), "resting tab label");
        assert!(has_text("todo"), "active tab label");
        // The active tab (index 1) opens into the pane: its background covers the line
        // along the pane's top, and it shows a close glyph.
        let hits = tab_rects(strip_rect, &tabs, Scale::ONE, 0);
        let active = hits[1].rect;
        let fill = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == TAB_ACTIVE_BG => Some(*rect),
                _ => None,
            })
            .expect("active tab highlight");
        assert_eq!(
            (fill.x, fill.x + fill.w),
            (active.x, active.x + active.w - 1)
        );
        assert_eq!(fill.y + fill.h, top);
        assert!(has_text("×"), "close glyph on the active tab");
        // The new-tab button sits at the end of the strip.
        assert!(has_text("+"), "new-tab button");
    }

    /// A strip of `count` tabs right of a sidebar's splitter: the strip, its tabs, and
    /// what the bar drew.
    fn painted_strip(
        scale: Scale,
        count: usize,
        active: usize,
        scroll_x: i32,
        drag: Option<TabDragView>,
    ) -> (Rect, Vec<TabHit>, DisplayList) {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let top = top_bar_height(fonts.ui_metrics(FONT_SIZE), scale);
        let bar = Rect {
            x: 50,
            y: 0,
            w: 650,
            h: top,
        };
        let splitter = Rect {
            x: 200,
            y: top,
            w: 6,
            h: 100,
        };
        let divider = crate::pane::divider_line(splitter, scale);
        let x = divider.x + divider.w;
        let strip = Rect {
            x,
            w: bar.x + bar.w - x,
            ..bar
        };
        let tabs = plain_views(count);
        let strips = [
            Some(TabStrip {
                rect: strip,
                tabs: &tabs,
                active,
                hovered: None,
                close_hover: None,
                new_hover: false,
                scroll_x,
                drag,
            }),
            None,
        ];
        let mut list = DisplayList::new();
        let ctx = BarCtx::new(&fonts, scale, FONT_SIZE);
        push_top_bar(&mut list, &ctx, bar, strips, [Some(splitter), None]);
        (strip, tab_rects(strip, &tabs, scale, scroll_x), list)
    }

    /// The curves drawn in `color`, as the corner each fills and its box.
    fn curves(list: &[DrawCmd], color: u32) -> Vec<(display::Corner, Rect)> {
        list.iter()
            .filter_map(|c| match c {
                DrawCmd::Fillet {
                    rect,
                    color: of,
                    corner,
                } if *of == color => Some((*corner, *rect)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_active_tab_curves_into_its_pane_on_the_sides_with_room() {
        use display::Corner::{BottomLeft, BottomRight};
        for scale in [Scale::ONE, Scale::from_120(150), Scale::from_120(240)] {
            // A tab between two others curves out on both sides, each curve starting on
            // the tab's side line and ending on the pane's top line.
            let (strip, tabs, list) = painted_strip(scale, 3, 1, 0, None);
            let tab = tabs[1].rect;
            let feet = curves(&list, TAB_ACTIVE_BG);
            let [(BottomRight, left), (BottomLeft, right)] = feet[..] else {
                panic!("one curve on each side: {feet:?}");
            };
            assert_eq!(left.x + left.w, tab.x);
            assert_eq!(right.x, tab.x + tab.w - scale.px(1));
            for foot in [left, right] {
                assert_eq!(foot.w, foot.h, "a quarter circle");
                assert_eq!(foot.y + foot.h, strip.h);
            }
            // The first tab's left side is the pane's own divider, so it runs straight on.
            let (_, _, list) = painted_strip(scale, 3, 0, 0, None);
            let feet = curves(&list, TAB_ACTIVE_BG);
            assert!(matches!(feet[..], [(BottomLeft, _)]), "{feet:?}");
        }
    }

    #[test]
    fn a_first_tab_with_no_divider_beside_it_is_cut_straight_there() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 50,
            y: 0,
            w: 650,
            h: top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE),
        };
        let tabs = plain_views(3);
        let strip = TabStrip {
            rect,
            tabs: &tabs,
            active: 0,
            hovered: None,
            close_hover: None,
            new_hover: false,
            scroll_x: 0,
            drag: None,
        };
        let mut list = DisplayList::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(&mut list, &ctx, rect, [Some(strip), None], [None; 2]);
        // The outline and the fill inside it both start at the bar's edge, so no line
        // is drawn there or on the column beside it.
        let layers: Vec<_> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect { rect, corners, .. } => Some((rect.x, corners.top_left)),
                _ => None,
            })
            .collect();
        assert_eq!(layers, [(rect.x, false), (rect.x, false)]);
    }

    #[test]
    fn a_tab_scrolled_under_an_edge_is_cut_straight_there() {
        let (strip, tabs, _) = painted_strip(Scale::ONE, 20, 0, 0, None);
        let lane = tab_layout(strip, &plain_views(20), Scale::ONE).avail;
        let width = tabs[0].rect.w;
        // The active tab's outline and its fill, how many sides curve out, and whether
        // a line marks where the tabs go under the lane's right edge.
        let shape = |active: i32, scroll_x: i32| {
            let (_, _, list) = painted_strip(Scale::ONE, 20, active as usize, scroll_x, None);
            let layers: Vec<_> = list
                .iter()
                .filter_map(|c| match c {
                    DrawCmd::RoundRect { rect, corners, .. } => Some((*rect, *corners)),
                    _ => None,
                })
                .collect();
            assert_eq!(layers.len(), 2);
            let marked = list.iter().any(|c| {
                matches!(c, DrawCmd::Fill { rect, .. }
                    if rect.x == strip.x + lane && rect.w == 1 && rect.h == strip.h)
            });
            (layers, curves(&list, TAB_ACTIVE_BG).len(), marked)
        };
        let (layers, feet, marked) = shape(2, 2 * width + width / 2);
        assert_eq!((feet, marked), (1, true));
        for (rect, corners) in layers {
            assert_eq!(rect.x, strip.x);
            assert!(!corners.top_left && corners.top_right);
        }
        let last = lane / width;
        let (layers, feet, marked) = shape(last, last * width + width / 2 - lane);
        assert_eq!((feet, marked), (1, true));
        for (rect, corners) in layers {
            assert_eq!(rect.x + rect.w, strip.x + lane);
            assert!(corners.top_left && !corners.top_right);
        }
        // Scrolled to its end, the run stops at the edge and the last tab is whole.
        let (_, feet, marked) = shape(19, 20 * width - lane);
        assert_eq!((feet, marked), (2, false));
    }

    #[test]
    fn a_pane_corner_is_rounded_unless_a_tab_or_a_scrolled_strip_is_there() {
        let corner = |active: usize, scroll_x: i32, drag: Option<i32>| {
            let drag = drag.map(|left| TabDragView { tab: active, left });
            let (strip, _, list) = painted_strip(Scale::ONE, 20, active, scroll_x, drag);
            let rounded = !curves(&list, TOP_BAR_BG).is_empty();
            // The divider carried up through the bar, left of the strip.
            let marked = list.iter().any(|c| {
                matches!(c, DrawCmd::Fill { rect, .. }
                    if rect.x == strip.x - 1 && rect.w == 1 && rect.h == strip.h)
            });
            (rounded, marked)
        };
        assert_eq!(corner(3, 0, None), (true, false));
        assert_eq!(
            corner(0, 0, None),
            (false, false),
            "the first tab joins there"
        );
        assert_eq!(corner(3, 10, None), (false, true), "tabs go under the edge");
        assert_eq!(
            corner(3, 0, Some(-50)),
            (false, false),
            "a tab dragged there"
        );
        assert_eq!(
            corner(0, 0, Some(400)),
            (true, false),
            "the first dragged away"
        );
        // A pane with no tabs keeps its corner.
        let (_, _, list) = painted_strip(Scale::ONE, 0, 0, 0, None);
        assert_eq!(curves(&list, TOP_BAR_BG).len(), 1);
    }

    #[test]
    fn a_lit_button_is_lighter_than_the_surface_it_sits_on() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 500,
            h: top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE),
        };
        let tabs = plain_views(2);
        let hits = tab_rects(rect, &tabs, Scale::ONE, 0);
        let plus = new_tab_button_rect(rect, tab_layout(rect, &tabs, Scale::ONE), Scale::ONE);
        // The light drawn in `button`, with the pointer on that tab's close glyph, or on
        // the new-tab button for None.
        let light = |close: Option<usize>, button: Rect| {
            let strip = TabStrip {
                rect,
                tabs: &tabs,
                active: 0,
                hovered: close,
                close_hover: close,
                new_hover: close.is_none(),
                scroll_x: 0,
                drag: None,
            };
            let mut list = DisplayList::new();
            let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
            push_top_bar(&mut list, &ctx, rect, [Some(strip), None], [None; 2]);
            list.iter()
                .find_map(|c| match c {
                    DrawCmd::RoundRect { rect, color, .. } if *rect == button => Some(*color),
                    _ => None,
                })
                .expect("the button under the pointer is lit")
        };
        for (lit, surface) in [
            (light(Some(0), hits[0].close), TAB_ACTIVE_BG),
            (light(Some(1), hits[1].close), TAB_HOVER_BG),
            (light(None, plus), TOP_BAR_BG),
        ] {
            for shift in [16, 8, 0] {
                assert!((lit >> shift) & 0xff > (surface >> shift) & 0xff);
            }
        }
        // The hovered tab is lighter than the active one, and so is its button's light.
        assert!(light(Some(1), hits[1].close) > light(Some(0), hits[0].close));
    }

    #[test]
    fn a_pinned_tab_wears_a_pin_badge_in_its_close_slot() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let top = top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE);
        let strip_rect = Rect {
            x: 0,
            y: 0,
            w: 400,
            h: top,
        };
        // Two tabs: the first pinned, the second active. The pin owns the slot, so the
        // badge sits in the pinned tab's close box, with no close cross.
        let tabs = views(&["ref", "todo"], &[], &[Hold::Pinned]);
        let strips = [
            Some(TabStrip {
                rect: strip_rect,
                tabs: &tabs,
                active: 1,
                hovered: None,
                close_hover: None,
                new_hover: false,
                scroll_x: 0,
                drag: None,
            }),
            None,
        ];
        let mut list: DisplayList = Vec::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(&mut list, &ctx, strip_rect, strips, [None; 2]);

        let hits = tab_rects(strip_rect, &tabs, Scale::ONE, 0);
        let inside = |rect: &Rect, host: Rect| {
            rect.x >= host.x
                && rect.y >= host.y
                && rect.x + rect.w <= host.x + host.w
                && rect.y + rect.h <= host.y + host.h
        };
        // The pin badge lands inside the pinned tab's close box.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Pin { rect, .. } if inside(rect, hits[0].close))),
            "pin badge on the pinned tab"
        );
        // The active tab (index 1) is not pinned, so it still shows its close cross.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text == "×")),
            "close cross on the unpinned active tab"
        );
    }

    #[test]
    fn an_unsaved_tab_has_a_dot_before_its_label_in_every_state() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let strip = Rect {
            x: 0,
            y: 0,
            w: 500,
            h: top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE),
        };
        // Where the dots and the labels are drawn: pinned, active, hovered, resting.
        let drawn = |unsaved: bool, scroll_x: i32| -> (Vec<Rect>, Vec<i32>) {
            let labels = ["ref", "todo", "ideas", "log"];
            let tabs = views(&labels, &[unsaved; 4], &[Hold::Pinned]);
            let strips = [
                Some(TabStrip {
                    rect: strip,
                    tabs: &tabs,
                    active: 1,
                    hovered: Some(2),
                    close_hover: None,
                    new_hover: false,
                    scroll_x,
                    drag: None,
                }),
                None,
            ];
            let mut list: DisplayList = Vec::new();
            let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
            push_top_bar(&mut list, &ctx, strip, strips, [None; 2]);
            let dots = list.iter().filter_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == TAB_UNSAVED_COLOR => {
                    Some(*rect)
                }
                _ => None,
            });
            let xs = list.iter().filter_map(|c| match c {
                DrawCmd::Text { text, x, .. } if labels.contains(&text.as_str()) => Some(*x),
                _ => None,
            });
            (dots.collect(), xs.collect())
        };
        let (none, bare) = drawn(false, 0);
        assert!(none.is_empty());
        let (dots, labels) = drawn(true, 0);
        assert_eq!((dots.len(), labels.len()), (4, 4));
        assert_eq!(labels, bare, "the labels stay put");
        for (dot, label) in dots.iter().zip(&labels) {
            assert!(dot.x >= label - TAB_PAD_X && dot.x + dot.w < *label);
        }
        // Cut by the strip's left edge, the first is left out.
        assert_eq!(drawn(true, dots[0].x + 1).0.len(), 3);
    }

    #[test]
    fn a_preview_tab_draws_its_label_in_italics() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let top = top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE);
        let strip_rect = Rect {
            x: 0,
            y: 0,
            w: 400,
            h: top,
        };
        let tabs = views(&["glance", "work"], &[], &[Hold::Preview, Hold::Open]);
        let strips = [
            Some(TabStrip {
                rect: strip_rect,
                tabs: &tabs,
                active: 1,
                hovered: None,
                close_hover: None,
                new_hover: false,
                scroll_x: 0,
                drag: None,
            }),
            None,
        ];
        let mut list: DisplayList = Vec::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(&mut list, &ctx, strip_rect, strips, [None; 2]);

        let style_of = |label: &str| {
            list.iter().find_map(|c| match c {
                DrawCmd::Text {
                    text,
                    face: FaceKey::Ui { style, .. },
                    ..
                } if text == label => Some(*style),
                _ => None,
            })
        };
        assert_eq!(style_of("glance"), Some(FontStyle::Italic));
        assert_eq!(style_of("work"), Some(FontStyle::Regular));
    }

    #[test]
    fn a_tab_whose_file_is_gone_has_its_label_struck_through() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let strip = Rect {
            x: 0,
            y: 0,
            w: 400,
            h: top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE),
        };
        // The fills over a label's middle, which its tab's own background is not.
        let strikes = |tabs: &[TabView], scroll_x: i32| -> Vec<Rect> {
            let strips = [
                Some(TabStrip {
                    rect: strip,
                    tabs,
                    active: 1,
                    hovered: None,
                    close_hover: None,
                    new_hover: false,
                    scroll_x,
                    drag: None,
                }),
                None,
            ];
            let mut list: DisplayList = Vec::new();
            let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
            push_top_bar(&mut list, &ctx, strip, strips, [None; 2]);
            let thin = (FONT_SIZE as i32 / 14).max(1);
            list.iter()
                .filter_map(|c| match c {
                    DrawCmd::Fill { rect, color }
                        if rect.h == thin
                            && rect.y > 0
                            && rect.y + rect.h < strip.h - 1
                            && [TAB_ACTIVE_TEXT, TAB_INACTIVE_TEXT].contains(color) =>
                    {
                        Some(*rect)
                    }
                    _ => None,
                })
                .collect()
        };
        let long = "a name far too long for the width one tab has in the strip";
        let mut tabs = views(&["gone", "here", long], &[], &[]);
        assert!(strikes(&tabs, 0).is_empty());

        tabs[0].gone = true;
        tabs[2].gone = true;
        let hits = tab_rects(strip, &tabs, Scale::ONE, 0);
        let [short, cut] = strikes(&tabs, 0)[..] else {
            panic!("one line for each file that is gone");
        };
        assert_eq!(short.x, hits[0].rect.x + TAB_PAD_X);
        assert!(short.w > 0 && short.x + short.w < hits[0].close.x);
        assert_eq!(cut.x, hits[2].rect.x + TAB_PAD_X);
        assert_eq!(
            cut.x + cut.w,
            hits[2].close.x - TAB_CLOSE_GAP - TAB_LABEL_FADE / 2,
            "the line stops halfway into the fade"
        );

        // Scrolled under the strip's left edge, the line slides under it too, and starts
        // halfway into the fade there.
        let slid = strikes(&tabs, TAB_PAD_X + 5)[0];
        let shown = short.w - 5;
        assert_eq!(slid.x, strip.x + TAB_LABEL_FADE.min(shown / 2) / 2);
        assert_eq!(slid.x + slid.w, strip.x + shown);
    }

    #[test]
    fn tabs_share_one_width_that_shrinks_with_the_count() {
        let strip = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 30,
        };
        let avail = 800 - (TAB_CLOSE_GAP + TAB_NEW_W);
        // Few tabs: capped at the max width, leaving the rest of the lane empty.
        let two = tab_layout(strip, &plain_views(2), Scale::ONE);
        assert_eq!(two.unpinned_w, TAB_MAX_W);
        assert_eq!(two.avail, avail);
        assert!(
            two.content < two.avail,
            "two wide tabs do not fill the strip"
        );
        // Many tabs: an equal share strictly between the floor and the ceiling.
        let six = tab_layout(strip, &plain_views(6), Scale::ONE);
        assert_eq!(six.unpinned_w, avail / 6);
        assert!(six.unpinned_w > TAB_MIN_W && six.unpinned_w < TAB_MAX_W);
        // Too many: pinned at the floor and overflowing, so the strip must scroll.
        let many = tab_layout(strip, &plain_views(20), Scale::ONE);
        assert_eq!(many.unpinned_w, TAB_MIN_W);
        assert!(
            many.content > many.avail,
            "the run overflows the visible lane"
        );
    }

    #[test]
    fn a_pinned_tab_takes_the_compact_width_and_widens_the_rest() {
        // A strip whose two tabs, unpinned, would each land mid-range (not capped at
        // the ceiling), so pinning one visibly frees width to the other.
        let strip = Rect {
            x: 10,
            y: 0,
            w: 330, // avail = 330 - (TAB_CLOSE_GAP + TAB_NEW_W) = 300
            h: 30,
        };
        let both_free = tab_layout(strip, &plain_views(2), Scale::ONE);
        assert_eq!(
            both_free.unpinned_w, 150,
            "two unpinned split the lane evenly"
        );
        // Pin the first: it takes the fixed compact width, and the one unpinned tab
        // takes all the lane the pin left.
        let one_pinned = tab_layout(strip, &views(&["", ""], &[], &[Hold::Pinned]), Scale::ONE);
        assert_eq!(one_pinned.pinned_w, TAB_PINNED_W);
        assert_eq!(one_pinned.unpinned_w, 300 - TAB_PINNED_W);
        assert!(
            one_pinned.unpinned_w > both_free.unpinned_w,
            "the freed space widens the remaining tab"
        );
        // The rects follow the widths: the compact pin sits first, the wide tab
        // begins where it ends.
        let tabs = tab_rects(
            strip,
            &views(&["ref", "work"], &[], &[Hold::Pinned]),
            Scale::ONE,
            0,
        );
        assert_eq!(tabs[0].rect.w, TAB_PINNED_W);
        assert_eq!(tabs[1].rect.w, 300 - TAB_PINNED_W);
        assert_eq!(tabs[0].rect.x, strip.x);
        assert_eq!(tabs[1].rect.x, strip.x + TAB_PINNED_W);
    }

    #[test]
    fn tab_rects_are_uniform_index_aligned_and_shift_with_the_scroll() {
        let strip = Rect {
            x: 100,
            y: 0,
            w: 800,
            h: 30,
        };
        let tabs = plain_views(20);
        let w = tab_layout(strip, &tabs, Scale::ONE).unpinned_w;
        let unscrolled = tab_rects(strip, &tabs, Scale::ONE, 0);
        // One rect per label (a slot is kept even for a tab scrolled out of view),
        // all the same width, laid end to end from the strip's left edge.
        assert_eq!(unscrolled.len(), tabs.len());
        assert!(unscrolled.iter().all(|t| t.rect.w == w));
        assert_eq!(unscrolled[0].rect.x, strip.x);
        assert_eq!(unscrolled[3].rect.x, strip.x + 3 * w);
        // Scrolling shifts every tab left by the offset, keeping the slots aligned.
        let scrolled = tab_rects(strip, &tabs, Scale::ONE, 50);
        assert!(
            unscrolled
                .iter()
                .zip(&scrolled)
                .all(|(a, b)| b.rect.x == a.rect.x - 50)
        );
    }

    #[test]
    fn the_new_tab_button_follows_the_tabs_then_pins_right_on_overflow() {
        let strip = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 30,
        };
        // Fitting: the + sits just past the last tab.
        let few = tab_layout(strip, &plain_views(2), Scale::ONE);
        let plus = new_tab_button_rect(strip, few, Scale::ONE);
        assert_eq!(plus.x, strip.x + few.content + TAB_CLOSE_GAP);
        // Overflowing: the + pins to the right of the visible lane and stays inside
        // the strip, so it is always reachable.
        let many = tab_layout(strip, &plain_views(20), Scale::ONE);
        let plus = new_tab_button_rect(strip, many, Scale::ONE);
        assert_eq!(plus.x, strip.x + many.avail + TAB_CLOSE_GAP);
        assert!(plus.x + plus.w <= strip.x + strip.w);
    }

    #[test]
    fn a_tab_label_fades_out_only_where_it_is_cut() {
        let fades = |x: i32, end: i32| {
            let clip = label_clip(x, end, 100, 200, 16);
            (clip.fade_left, clip.fade_right)
        };
        // A label that ends right at the edge is whole.
        assert_eq!(fades(100, 200), (0, 0));
        assert_eq!(fades(100, 201), (0, 16));
        assert_eq!(fades(99, 180), (16, 0));
        assert_eq!(fades(60, 260), (16, 16));
        // One with little left to show keeps half of that whole.
        assert_eq!(fades(180, 260), (0, 10));
        assert_eq!(fades(220, 260), (0, 0), "nothing shows");

        // On a strip: a long name fades before the close box, a short one does not.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 700,
            h: top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE),
        };
        let long = "a name much longer than any tab is wide";
        let tabs = views(&["a", long], &[], &[]);
        let strip = TabStrip {
            rect,
            tabs: &tabs,
            active: 0,
            hovered: None,
            close_hover: None,
            new_hover: false,
            scroll_x: 0,
            drag: None,
        };
        let mut list = DisplayList::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(&mut list, &ctx, rect, [Some(strip), None], [None; 2]);
        let faded = |label: &str| {
            list.iter().find_map(|c| match c {
                DrawCmd::Text {
                    text,
                    clip_x: Some(c),
                    ..
                } if text == label => Some((c.fade_left, c.fade_right)),
                _ => None,
            })
        };
        assert_eq!(faded("a"), Some((0, 0)));
        assert_eq!(faded(long), Some((0, 16)));
    }

    #[test]
    fn a_scrolled_strip_scissors_its_tabs_to_the_visible_lane() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let top = top_bar_height(fonts.ui_metrics(FONT_SIZE), Scale::ONE);
        let strip_rect = Rect {
            x: 0,
            y: 0,
            w: 700,
            h: top,
        };
        let names: Vec<String> = (0..20).map(|i| format!("note-{i}")).collect();
        let labels: Vec<&str> = names.iter().map(String::as_str).collect();
        let tabs = views(&labels, &[], &[]);
        let layout = tab_layout(strip_rect, &tabs, Scale::ONE);
        let strips = [
            Some(TabStrip {
                rect: strip_rect,
                tabs: &tabs,
                active: 0,
                hovered: None,
                close_hover: None,
                new_hover: false,
                scroll_x: 40,
                drag: None,
            }),
            None,
        ];
        let mut list: DisplayList = Vec::new();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        push_top_bar(
            &mut list,
            &ctx,
            Rect {
                x: 0,
                y: 0,
                w: 700,
                h: top,
            },
            strips,
            [None; 2],
        );
        let vr = layout.viewport_right(strip_rect);
        // Every tab label is scissored between the strip's left edge and, at most,
        // the visible lane's right; its damage bounds are tightened to that range, so
        // a scrolled label never spills left of the strip nor past the + button.
        let mut clipped_labels = 0;
        for c in &list {
            if let DrawCmd::Text {
                bounds,
                clip_x: Some(cx),
                ..
            } = c
            {
                clipped_labels += 1;
                assert_eq!(cx.left, strip_rect.x, "scissored at the strip's left edge");
                assert!(cx.right <= vr, "scissor stops at or before the + lane");
                assert!(
                    bounds.x >= strip_rect.x,
                    "bounds do not reach left of the strip"
                );
                assert!(
                    bounds.x + bounds.w <= vr,
                    "bounds do not reach into the + lane"
                );
            }
        }
        assert!(clipped_labels > 0, "tab labels are scissored");
        // The new-tab button is still drawn (pinned), unclipped.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, clip_x: None, .. } if text == "+")),
            "pinned new-tab button"
        );
    }

    #[test]
    fn the_diff_pass_washes_insertions_green_and_deletions_red() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "teh the cat";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        // "teh" is the deletion, the following "the" the insertion.
        let deletes = [(0usize, 3usize)];
        let inserts = [(4usize, 7usize)];
        let mut params = paint_params(w, h);
        params.diff = Some(DiffTint {
            inserts: &inserts,
            deletes: &deletes,
        });
        let list = build_display_list(&fonts, &layout, &rope, &params);
        let fills: Vec<u32> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Fill { color, .. } => Some(*color),
                _ => None,
            })
            .collect();
        assert!(
            fills.contains(&AI_INSERT_BG),
            "an insertion gets a green wash"
        );
        assert!(fills.contains(&AI_DELETE_BG), "a deletion gets a red wash");
    }

    #[test]
    fn a_picture_still_to_come_draws_its_name_and_then_the_picture() {
        use crate::fold::FoldMap;
        use crate::layout::{ImageUi, LayoutCtx};
        use crate::render::image::{Image, ImageStore, Waiting};
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str("# Note\n\n![](/home/user/shot.png)\n");
        let (w, h) = (600i32, 400i32);
        let painted = |store: &ImageStore| {
            let ctx = LayoutCtx::new(
                &fonts,
                &rope,
                w - 2 * MARGIN,
                FONT_SIZE,
                (0, 0),
                store,
                ImageUi::default(),
                FoldMap::NONE,
                Scale::ONE,
            );
            let layout = Layout::build_with_images(&ctx, MARGIN, MARGIN);
            build_display_list(&fonts, &layout, &rope, &paint_params(w, h))
        };
        let named = |list: &DisplayList| {
            list.iter().any(|c| {
                matches!(c, DrawCmd::Text { text, color, .. }
                    if text == "shot.png" && *color == PANE_STATUS_TEXT)
            })
        };
        let drawn = |list: &DisplayList| {
            list.iter()
                .any(|c| matches!(c, DrawCmd::Image { path, .. } if path == "/home/user/shot.png"))
        };
        let mut store = ImageStore::new(None);
        store.ensure("/home/user/shot.png", Waiting::Placeholder);
        let list = painted(&store);
        assert!(named(&list) && !drawn(&list), "the placeholder, named");
        let mut wants = Vec::new();
        store.take_wants(&mut wants, 1);
        let image = Image {
            pixels: vec![0; 4],
            width: 2,
            height: 2,
        };
        let file = std::path::PathBuf::from("/home/user/shot.png");
        store.fulfill("/home/user/shot.png", wants[0].epoch, Some((image, file)));
        let list = painted(&store);
        assert!(drawn(&list) && !named(&list), "the picture, in its place");
    }

    #[test]
    fn a_placeholder_too_short_for_a_line_shows_no_name() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let named = |h: i32| {
            let mut list = DisplayList::new();
            let pic = Rect {
                x: 10,
                y: 10,
                w: 300,
                h,
            };
            push_picture_placeholder(&mut list, &fonts, &pic, "a/shot.png", Scale::ONE, FONT_SIZE);
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text == "shot.png"))
        };
        assert!(named(200));
        assert!(!named(16), "a 16 pixel box has no room for the name");
    }

    #[test]
    fn task_checkboxes_and_done_styling_reach_the_display_list() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "- [ ] open\n- [x] done\nx";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        // Cursor on the trailing "x": both task lines render their boxes.
        let off = src.len() - 1;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (off, off));
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));

        // One outlined box (marker-color shell hollowed by a background inset)
        // and one accent-filled box.
        let round = |color: u32| {
            list.iter()
                .filter(|c| matches!(c, DrawCmd::RoundRect { color: c2, .. } if *c2 == color))
                .count()
        };
        assert_eq!(round(MARKER_COLOR), 1, "the unchecked shell");
        assert_eq!(round(LINK_COLOR), 1, "the checked fill");
        let accent = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == LINK_COLOR => Some(*rect),
                _ => None,
            })
            .expect("the checked box");
        let inside = |rect: &Rect| {
            rect.x >= accent.x
                && rect.x + rect.w <= accent.x + accent.w
                && rect.y >= accent.y
                && rect.y + rect.h <= accent.y + accent.h
        };
        // The check mark: one distance-field command in the background color,
        // inked inside the checked box.
        let checks = list
            .iter()
            .filter(|c| {
                matches!(c, DrawCmd::CheckMark { rect, color } if *color == BACKGROUND && inside(rect))
            })
            .count();
        assert_eq!(checks, 1, "one check mark inside the checked box");
        // The unchecked box is hollowed by a background inset (outside the checked box).
        assert!(
            list.iter().any(|c| {
                matches!(c, DrawCmd::RoundRect { rect, color, .. } if *color == BACKGROUND && !inside(rect))
            }),
            "the unchecked shell is hollowed by a background inset"
        );
        // The raw markers are substituted, not drawn: no bracket glyphs.
        let texts: Vec<&str> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !texts.iter().any(|t| t.contains('[')),
            "no raw checkbox glyphs on rendered lines: {texts:?}"
        );
        // The done item's text dims to the marker color; the open item's text
        // stays foreground.
        let text_color = |needle: &str| {
            list.iter().find_map(|c| match c {
                DrawCmd::Text { text, color, .. } if text == needle => Some(*color),
                _ => None,
            })
        };
        assert_eq!(text_color("open"), Some(FOREGROUND));
        assert_eq!(text_color("done"), Some(MARKER_COLOR), "done text is dim");
        // A done task is only dimmed, never crossed out: no strike fill runs
        // through its label.
        let done_run = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::Text {
                    text, x, baseline, ..
                } if text == "done" => Some((*x, *baseline)),
                _ => None,
            })
            .expect("the done run");
        let m = fonts.metrics(FONT_SIZE);
        assert!(
            !list.iter().any(|c| {
                matches!(c, DrawCmd::Fill { rect, color }
                    if *color == MARKER_COLOR
                        && rect.x == done_run.0
                        && rect.y > done_run.1 - m.ascent
                        && rect.y < done_run.1)
            }),
            "a done task is not struck through, only dimmed"
        );
    }

    #[test]
    fn checked_and_unchecked_task_labels_start_in_one_column() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "- [ ] open\n- [x] done\n- [X] Done\nz";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let label_xs = |active: (usize, usize)| {
            let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, active);
            let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));
            ["open", "done", "Done"].map(|label| {
                let x = list
                    .iter()
                    .find_map(|c| match c {
                        DrawCmd::Text { text, x, .. } if text == label => Some(*x),
                        _ => None,
                    })
                    .expect("the label run");
                let at = src.find(label).expect("the label");
                let (caret_x, _, _) = layout.caret(&fonts, &rope, at);
                assert_eq!(caret_x, x, "the caret before {label} sits on its glyphs");
                x
            })
        };
        // The caret on the last line: every box is drawn.
        let collapsed = label_xs((src.len(), src.len()));
        assert!(
            collapsed.iter().all(|&x| x == collapsed[0]),
            "the labels line up whatever the box holds: {collapsed:?}"
        );
        // A caret inside a marker shows its raw source, and the label stays put.
        for (i, marker) in ["- [ ]", "- [x]", "- [X]"].into_iter().enumerate() {
            let at = src.find(marker).expect("the marker") + 1;
            assert_eq!(
                label_xs((at, at))[i],
                collapsed[i],
                "revealing {marker} leaves its label in place"
            );
        }
    }

    #[test]
    fn a_list_bullet_renders_as_a_disc_in_the_marker_color() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "- item\nx";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let off = src.len() - 1;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (off, off));
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));

        // The dash gives way to a filled disc: a square rounded rect whose radius
        // is half its side, in the muted marker color, sitting left of the text.
        let disc = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::RoundRect {
                    rect,
                    color,
                    radius,
                    ..
                } if *color == MARKER_COLOR => Some((*rect, *radius)),
                _ => None,
            })
            .expect("a bullet line draws a disc");
        let (rect, radius) = disc;
        assert_eq!(rect.w, rect.h, "a square");
        assert_eq!(radius, rect.w / 2, "radius is half the side, so a disc");
        assert!(rect.w >= 4, "a visible dot");
        // The disc hangs a clear gap short of the item's text, not crowding it.
        let text_x = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::Text { text, x, .. } if text == "item" => Some(*x),
                _ => None,
            })
            .expect("the item text");
        assert!(
            rect.x + rect.w <= text_x - 3,
            "the disc sits a gap short of the text (disc ends at {}, text at {text_x})",
            rect.x + rect.w
        );
        // The raw dash is substituted, not drawn.
        assert!(
            !list
                .iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text.contains('-'))),
            "no raw dash glyph on the bullet line"
        );
    }

    #[test]
    fn a_press_on_a_bullets_disc_lands_inside_its_marker() {
        // A drag only takes a list item's marker when its press lands inside the
        // marker, so the disc has to sit over the marker's bytes and not over the
        // label's first letter, for a top-level item and a nested one alike.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "- item\n  - sub\nx";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 200i32);
        let off = src.len() - 1;
        let layout = Layout::build(
            &fonts,
            &rope,
            MARGIN,
            MARGIN,
            w - 2 * MARGIN,
            FONT_SIZE,
            (off, off),
        );
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));
        let discs: Vec<Rect> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == MARKER_COLOR => Some(*rect),
                _ => None,
            })
            .collect();
        assert_eq!(discs.len(), 2, "both items draw a disc");
        // (line start, marker end) of "- item" and "  - sub".
        for (disc, (ls, marker_end)) in discs.iter().zip([(0, 2), (7, 11)]) {
            let cx = (disc.x + disc.w / 2) as f32;
            let cy = (disc.y + disc.h / 2) as f32;
            let at = layout.offset_at(&fonts, &rope, cx, cy);
            assert!(
                (ls..marker_end).contains(&at),
                "a press on the disc lands at byte {at}, outside the marker {ls}..{marker_end}"
            );
        }
    }

    #[test]
    fn a_selection_over_stacked_rows_rounds_its_outline_inside_and_out() {
        // Long, short, long: the outline turns at the short row's right edge, and
        // the left side runs straight down. The outer corners round on the rows,
        // and the two inside corners beside the short row get fillets.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "a long first row\nshort\na long third row";
        let rope = Rope::from_str(text);
        let (w, h) = (600i32, 200i32);
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, w, FONT_SIZE, (0, 0));
        let params = PaintParams {
            selection: Some((0, text.len())),
            ..paint_params(w, h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);
        let corners: Vec<[bool; 4]> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect { color, corners, .. } if *color == SELECTION_COLOR => Some([
                    corners.top_left,
                    corners.top_right,
                    corners.bottom_left,
                    corners.bottom_right,
                ]),
                _ => None,
            })
            .collect();
        assert_eq!(
            corners,
            [
                [true, true, false, true],
                [false, false, false, false],
                [false, true, true, true],
            ],
            "top-left, top-right, bottom-left, bottom-right per row"
        );
        let rows: Vec<Rect> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == SELECTION_COLOR => Some(*rect),
                _ => None,
            })
            .collect();
        let fillets: Vec<(Rect, display::Corner)> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Fillet {
                    rect,
                    color,
                    corner,
                } if *color == SELECTION_COLOR => Some((*rect, *corner)),
                _ => None,
            })
            .collect();
        let r = SELECTION_RADIUS;
        let short_right = rows[1].x + rows[1].w;
        let square = |y: i32| Rect {
            x: short_right,
            y,
            w: r,
            h: r,
        };
        assert_eq!(
            fillets,
            [
                (square(rows[1].y), display::Corner::TopLeft),
                (square(rows[2].y - r), display::Corner::BottomLeft),
            ],
            "under the first row and over the third, right of the short one"
        );
    }

    #[test]
    fn highlight_rows_that_nearly_line_up_join_square() {
        // Rounding the wider row's corner over a step narrower than the radius
        // would cut a notch where the rows meet.
        let upper = Rect {
            x: 10,
            y: 0,
            w: 100,
            h: 20,
        };
        let lower = Rect {
            y: 20,
            w: 98,
            ..upper
        };
        assert!(!highlight_corners(upper, None, Some(lower), 3).bottom_right);
        assert!(!highlight_corners(lower, Some(upper), None, 3).top_right);
        assert_eq!(highlight_fillets(upper, lower, 3), [None, None]);
        // A row that does not touch this one is no neighbor.
        let apart = Rect { y: 25, ..lower };
        assert!(highlight_corners(upper, None, Some(apart), 3).bottom_left);
        assert_eq!(highlight_fillets(upper, apart, 3), [None, None]);
        // A selection that starts mid-row steps out to the left below it: the
        // fillet sits over the lower row, left of the upper one.
        let started = Rect {
            x: 60,
            w: 50,
            ..upper
        };
        let fillet = Rect {
            x: 57,
            y: 17,
            w: 3,
            h: 3,
        };
        assert_eq!(
            highlight_fillets(started, lower, 3),
            [Some((fillet, display::Corner::BottomRight)), None]
        );
    }

    #[test]
    fn find_bar_and_match_highlights_reach_the_display_list() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str("one two one two one\n");
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        // Drive a real find state to the same shape: query "one", three matches,
        // the current one at index 1 (byte 8) — the anchor aims `current` at the
        // first match at or after it.
        let buf = crate::text::TextBuffer::from_text("one two one two one\n".to_string());
        let mut bar = FindState::new();
        bar.open_at(8, &buf);
        bar.push_str("one", &buf);
        let tops = tick_tops(&layout, bar.matches());
        let params = PaintParams {
            // The app mirrors the current match into the selection.
            selection: Some((8, 11)),
            find: build_find_paint(&bar, &tops, Some(CaretTone::Bright), FONT_SIZE),
            ..paint_params(w, h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);
        let match_fills = list
            .iter()
            .filter(|c| matches!(c, DrawCmd::RoundRect { color, .. } if *color == FIND_MATCH_COLOR))
            .count();
        assert_eq!(match_fills, 2, "the two non-current matches highlight");
        assert!(
            list.iter().any(
                |c| matches!(c, DrawCmd::RoundRect { color, .. } if *color == SELECTION_COLOR)
            ),
            "the current match is painted as the selection"
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::RoundRect { color, .. } if *color == FIND_BG)),
            "the bar panel is drawn"
        );
        let texts: Vec<&str> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts.contains(&"one"), "the query is drawn in the bar");
        assert!(texts.contains(&"2/3"), "the counter shows current/total");
    }

    #[test]
    fn an_unfocused_window_draws_the_find_bar_without_its_caret() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "one two one\n";
        let rope = Rope::from_str(text);
        let (w, h) = (600i32, 200i32);
        let layout = Layout::build(
            &fonts,
            &rope,
            MARGIN,
            MARGIN,
            w - 2 * MARGIN,
            FONT_SIZE,
            (0, 0),
        );
        let buf = crate::text::TextBuffer::from_text(text.to_string());
        let mut bar = FindState::new();
        bar.open_at(0, &buf);
        bar.push_str("one", &buf);
        let tops = tick_tops(&layout, bar.matches());
        let list = |caret: Option<CaretTone>| {
            let params = PaintParams {
                find: build_find_paint(&bar, &tops, caret, FONT_SIZE),
                ..paint_params(w, h)
            };
            build_display_list(&fonts, &layout, &rope, &params)
        };
        let mut focused = list(Some(CaretTone::Bright));
        let unfocused = list(None);

        // One command apart, and that command is the bar's caret: the current match
        // tick shares the caret color and must stay.
        assert_eq!(focused.len(), unfocused.len() + 1);
        let at = focused
            .iter()
            .zip(&unfocused)
            .position(|(a, b)| a != b)
            .unwrap_or(unfocused.len());
        let extra = focused.remove(at);
        assert!(
            matches!(extra, DrawCmd::Fill { color, .. } if color == CARET_COLOR),
            "the extra command is the caret, got {extra:?}"
        );
        assert_eq!(focused, unfocused);
    }

    #[test]
    fn a_resting_caret_dims_in_the_note_and_in_every_field() {
        use crate::palette::Palette;

        /// Draw with a bright and a resting caret: one command apart, by color.
        fn assert_dims(place: &str, draw: impl Fn(Option<CaretTone>) -> DisplayList) {
            let bright = draw(Some(CaretTone::Bright));
            let resting = draw(Some(CaretTone::Resting));
            assert_eq!(bright.len(), resting.len(), "{place}");
            let changed: Vec<_> = bright
                .iter()
                .zip(&resting)
                .filter(|(a, b)| a != b)
                .collect();
            assert!(
                matches!(
                    changed[..],
                    [(
                        DrawCmd::Fill { rect: a, color: CARET_COLOR },
                        DrawCmd::Fill { rect: b, color: CARET_RESTING_COLOR },
                    )] if a == b
                ),
                "{place}: {changed:?}"
            );
        }

        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let text = "one two one\n";
        let rope = Rope::from_str(text);
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        assert_dims("the note", |caret| {
            let params = PaintParams {
                caret: caret.map(|tone| CaretPaint {
                    rect: Rect {
                        x: MARGIN,
                        y: MARGIN,
                        w: CARET_WIDTH,
                        h: FONT_SIZE as i32,
                    },
                    radius: 0,
                    tone,
                }),
                ..paint_params(w, h)
            };
            build_display_list(&fonts, &layout, &rope, &params)
        });

        let buf = crate::text::TextBuffer::from_text(text.to_string());
        let mut bar = FindState::new();
        bar.open_at(0, &buf);
        bar.push_str("one", &buf);
        let tops = tick_tops(&layout, bar.matches());
        assert_dims("the find bar", |caret| {
            let params = PaintParams {
                find: build_find_paint(&bar, &tops, caret, FONT_SIZE),
                ..paint_params(w, h)
            };
            build_display_list(&fonts, &layout, &rope, &params)
        });

        let palette = Palette::query_input("Describe the change");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let field = palette.layout(&fonts, FONT_SIZE, Scale::ONE, (600, 800));
        assert_dims("the palette", |caret| {
            let mut list = DisplayList::new();
            push_palette(&mut list, &ctx, &palette, &field, caret);
            list
        });

        let fx = TreeDir::new("resting-caret");
        let mut tree = tree_pane(&fx.0, None);
        let edit = crate::tree::EntryEdit::Rename {
            path: fx.0.join("note.md"),
            is_dir: false,
        };
        tree.naming = Some(Naming::new(edit, None));
        assert_dims("the tree's name field", |caret| {
            let mut list = DisplayList::new();
            let marks = TreeMarks { caret, drop: None };
            push_tree(
                &mut list,
                &fonts,
                &tree,
                view(320, 400),
                Scale::ONE,
                FONT_SIZE,
                marks,
            );
            list
        });
    }

    /// Everything drawn around the notes is measured and drawn in the interface's font,
    /// at a size of its own that was opened. The notes are set far smaller, so a text
    /// measured in their font gets a box it does not fit in.
    #[test]
    fn the_interface_draws_in_its_own_font() {
        use crate::confirm::{Confirm, Item, Subject};
        use crate::menu::{MenuAction, MenuItem};
        use crate::palette::Palette;
        use crate::pane::{AtRisk, DocId, Naming};
        use crate::platform::freetype::{FontConfig, FontSelection};

        let config = FontConfig {
            families: vec!["monospace".to_string()],
            ui: vec!["sans-serif".to_string()],
            ..FontConfig::default()
        };
        let (selection, _) = FontSelection::resolve(&config, 1.5).expect("a machine with fonts");
        let notes = 6;
        let fonts = Fonts::open(selection, &font_sizes(FONT_SIZE, notes)).expect("fonts open");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let window = (900, 800);
        let view = view(600, 400);
        let check = |what: &str, draw: &dyn Fn(&mut DisplayList)| {
            let mut list = DisplayList::new();
            draw(&mut list);
            let mut drawn = 0;
            for cmd in &list {
                let DrawCmd::Text {
                    bounds,
                    x,
                    baseline,
                    face,
                    text,
                    clip_x,
                    ..
                } = cmd
                else {
                    continue;
                };
                drawn += 1;
                let ui = matches!(face, FaceKey::Ui { .. });
                assert!(ui && fonts.has_size(*face), "{what}: {face:?}");
                let end = x + shape::text_advance(fonts.face_for(*face), text).ceil() as i32;
                let color = PALETTE_TEXT;
                let m = fonts.ui_metrics(face.size());
                let cmd = text_cmd(*face, *x, *baseline, end, color, text.clone(), m);
                let DrawCmd::Text { bounds: full, .. } = cmd else {
                    continue;
                };
                assert_eq!((bounds.y, bounds.h), (full.y, full.h), "{what}: {text:?}");
                let fits = clip_x.is_some() || bounds.w + 1 >= full.w;
                assert!(fits, "{what}: {text:?}");
            }
            assert!(drawn > 0, "{what} draws text");
        };

        let vaults = [Vault::new(
            "/home/user/notes".into(),
            VAULT_COLORS[0],
            crate::config::VaultKind::Saved,
        )];
        check("the rail", &|list| {
            let view = RailView {
                vaults: &vaults,
                hovered: None,
                drag: None,
            };
            push_rail(list, &ctx, rail(400), rail(400), &view);
        });

        let fx = TreeDir::new("ui-font");
        let marks = TreeMarks::default();
        let push = |list: &mut DisplayList, tree: &TreePane| {
            push_tree(list, &fonts, tree, view, Scale::ONE, FONT_SIZE, marks);
        };
        check("the sidebar and its footer", &|list| {
            push(list, &tree_pane_reading(&fx.0));
        });
        let mut tree = tree_pane(&fx.0, None);
        let edit = crate::tree::EntryEdit::Rename {
            path: fx.0.join("note.md"),
            is_dir: false,
        };
        let mut naming = Naming::new(edit, None);
        naming.error = Some("That name is taken".to_string());
        tree.naming = Some(naming);
        check("a name field", &|list| push(list, &tree));
        check("a refused name", &|list| {
            push_tree_note(list, &fonts, &tree, view, Scale::ONE, FONT_SIZE);
        });
        check("a dragged entry", &|list| {
            push_tree_drag_label(list, &fonts, "note.md", (9.0, 9.0), Scale::ONE, FONT_SIZE);
        });
        check("the sidebar with no vault", &|list| {
            push_no_vault(list, &fonts, view, (Scale::ONE, FONT_SIZE), None);
        });

        let bar = Rect {
            h: top_bar_height(ctx.metrics(), Scale::ONE),
            ..view
        };
        let tabs = views(&["intro", "todo"], &[], &[]);
        check("the tabs", &|list| {
            let strip = TabStrip {
                rect: bar,
                tabs: &tabs,
                active: 1,
                hovered: Some(0),
                close_hover: None,
                new_hover: true,
                scroll_x: 0,
                drag: None,
            };
            push_top_bar(list, &ctx, bar, [Some(strip), None], [None, None]);
        });

        check("the header", &|list| {
            let panes = crate::pane::PaneLayout {
                tree_width: 240,
                split_ratio: 0.5,
                tree_visible: true,
                second_open: false,
            };
            let cols = panes.columns(900, 700, 31, bar.h, Scale::ONE, None);
            let header = crate::header::HeaderView {
                layout: crate::header::HeaderLayout::new(&cols, Scale::ONE),
                vault: Some("notes"),
                selectable: true,
                hovered: None,
                note: None,
            };
            crate::header::push_header(list, &ctx, &header);
        });
        check("the settings", &|list| {
            let layout = crate::settings::SettingsLayout::new(&ctx, (900, 30));
            let (style, knobs) = Default::default();
            crate::settings::push_settings(list, &ctx, &layout, style, &knobs);
        });

        check("the find bar", &|list| {
            let empty = Rope::from_str("");
            let layout = Layout::build(&fonts, &empty, MARGIN, MARGIN, 500, notes, (0, 0));
            let buf = crate::text::TextBuffer::from_text(String::new());
            let mut bar = FindState::new();
            bar.open_replace_at(0, &buf);
            bar.push_str("two", &buf);
            let params = PaintParams {
                body_size: notes,
                find: build_find_paint(&bar, &[], None, FONT_SIZE),
                ..paint_params(600, 400)
            };
            build_display_list_into(list, &fonts, &layout, &empty, &params);
        });
        check("a disk conflict", &|list| {
            let kind = DiskConflict::Deleted;
            let banner = conflict_banner_layout(view, kind, FONT_SIZE, &fonts);
            push_conflict_banner(list, &fonts, &banner, kind, None, FONT_SIZE);
        });
        check("a loading tab", &|list| {
            let status = ("Loading", PANE_STATUS_TEXT);
            push_pane_status(list, &fonts, view, (20, 20), FONT_SIZE, status);
        });
        check("a missing note", &|list| {
            let layout = missing_note_layout(&fonts, view, (20, 20), Scale::ONE, FONT_SIZE);
            push_missing_note(list, &fonts, &layout, FONT_SIZE, "a.md".to_string(), false);
        });
        check("the diff's hint", &|list| push_diff_hint(list, &ctx, view));

        check("a menu", &|list| {
            let item = MenuItem {
                label: "Save as vault".to_string(),
                action: MenuAction::SaveVault(0),
            };
            let menu = Menu::new(vec![item], (10, 10));
            let layout = menu.layout(&fonts, FONT_SIZE, Scale::ONE, window);
            push_menu(list, &ctx, &menu, &layout);
        });
        check("the palette", &|list| {
            let palette = Palette::query_input("Describe the change");
            let layout = palette.layout(&fonts, FONT_SIZE, Scale::ONE, window);
            push_palette(list, &ctx, &palette, &layout, None);
        });
        check("an AI answer that failed", &|list| {
            let preview = Preview::Failed {
                label: "Fix",
                message: "It did not answer".to_string(),
            };
            push_ai_preview(list, &ctx, &preview, window);
        });
        check("a confirm", &|list| {
            let item = Item {
                doc: DocId::from_raw(0),
                name: "note".to_string(),
                risk: AtRisk::Scratch,
            };
            let confirm = Confirm::new(Subject::Quit, [item]).expect("something at risk");
            let layout = confirm_layout(&ctx, &confirm, window);
            push_confirm(list, &ctx, &confirm, &layout, window);
        });
        check("a quit that waits", &|list| {
            push_quit_notice(list, &ctx, "Saving", Some("note"), window);
        });
    }

    #[test]
    fn the_replace_row_flags_and_ticks_reach_the_display_list() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str("one two one\nfiller\none more\n");
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        // Drive a real find state: whole-word query "one" (three matches, current
        // 0) with the replace row open, focused, and holding "two".
        let buf = crate::text::TextBuffer::from_text("one two one\nfiller\none more\n".to_string());
        let mut bar = FindState::new();
        bar.open_at(0, &buf);
        bar.push_str("one", &buf);
        bar.toggle_word(&buf);
        bar.open_replace_at(0, &buf);
        bar.push_str("two", &buf);
        let tops = tick_tops(&layout, bar.matches());
        let params = PaintParams {
            selection: Some((0, 3)),
            find: build_find_paint(&bar, &tops, Some(CaretTone::Bright), FONT_SIZE),
            ..paint_params(w, h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);
        let texts: Vec<&str> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts.contains(&"→ "), "the replace row is prefixed");
        assert!(texts.contains(&"two"), "the replacement text is drawn");
        assert!(
            texts.contains(&"W") && texts.contains(&".*"),
            "both mode flags are drawn"
        );
        // The right-edge tick strip: one accent tick for the current match and
        // gold ticks for the rest (the bar caret sits well left of the edge).
        let edge = w - 10;
        let ticks = list
            .iter()
            .filter(|c| {
                matches!(c, DrawCmd::Fill { color, rect }
                    if (*color == FIND_TICK_COLOR || *color == CARET_COLOR) && rect.x >= edge)
            })
            .count();
        assert!(
            ticks >= 2,
            "expected match ticks at the right edge, got {ticks}"
        );
    }

    #[test]
    fn the_find_bar_keeps_the_interfaces_size_over_larger_text() {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, 28)).expect("a default font");
        let rope = Rope::from_str("one two\n");
        let (w, h) = (600i32, 200i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, 28, (8, 8));
        let buf = crate::text::TextBuffer::from_text("one two\n".to_string());
        let mut bar = FindState::new();
        bar.open_at(0, &buf);
        bar.push_str("tw", &buf);
        let params = PaintParams {
            body_size: 28,
            find: build_find_paint(&bar, &[], None, FONT_SIZE),
            ..paint_params(w, h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);
        let size_of = |wanted: &str| {
            list.iter().find_map(|cmd| match cmd {
                DrawCmd::Text { text, face, .. } if text == wanted => Some(face.size()),
                _ => None,
            })
        };
        assert_eq!(size_of("one two"), Some(28));
        assert_eq!(size_of("tw"), Some(FONT_SIZE));
    }

    #[test]
    fn a_code_panel_and_a_rule_span_the_text_between_any_padding() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str("```\ncode\n```\n\n---\n\n");
        for padding in [10, MARGIN, 170] {
            let view = Rect {
                x: 250,
                ..paint_params(700, 400).view
            };
            let (left, wrap) = (view.x + padding, view.w - 2 * padding);
            let off = rope.len();
            let layout = Layout::build(&fonts, &rope, left, MARGIN, wrap, FONT_SIZE, (off, off));
            let params = PaintParams {
                view,
                ..paint_params(700, 400)
            };
            let list = build_display_list(&fonts, &layout, &rope, &params);
            for wanted in [CODE_BG, RULE_COLOR] {
                let spans = list.iter().find_map(|cmd| match cmd {
                    DrawCmd::RoundRect { rect, color, .. } | DrawCmd::Fill { rect, color }
                        if *color == wanted =>
                    {
                        Some((rect.x, rect.w))
                    }
                    _ => None,
                });
                assert_eq!(spans, Some((left, wrap)), "{padding}");
            }
        }
    }

    #[test]
    fn a_table_reaches_the_display_list_as_grid_and_cells() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "| Name | Score |\n| --- | ---: |\n| Ada | 92 |\n";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 300i32);
        let wrap = w - 2 * MARGIN;
        // Tables render as a grid regardless of the cursor, so `active` is moot.
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));

        let fills = |color: u32| {
            list.iter()
                .filter(|c| matches!(c, DrawCmd::Fill { color: c2, .. } if *c2 == color))
                .count()
        };
        assert_eq!(fills(TABLE_HEADER_BG), 1, "the header row's tint");
        // Two columns: three verticals plus a top and bottom edge on the header,
        // and three verticals plus a bottom edge on the body row.
        assert!(
            fills(TABLE_BORDER_COLOR) >= 8,
            "grid border lines, got {}",
            fills(TABLE_BORDER_COLOR)
        );
        // Cell text is drawn from the source; the pipes are not.
        let texts: String = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for cell in ["Name", "Score", "Ada", "92"] {
            assert!(texts.contains(cell), "cell {cell:?} drawn, got {texts:?}");
        }
        assert!(!texts.contains('|'), "the pipes are not drawn");
    }

    #[test]
    fn a_list_items_code_panel_runs_from_the_items_text_to_the_columns_edge() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        // The block in the item is left open, so the fence at the margin ends it and
        // the two panels touch.
        let src = "- a\n  b\n  ```\n  x\n```\ny\n```";
        let rope = Rope::from_str(src);
        let (w, h) = (600, 300);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));
        let rows: Vec<(i32, i32, bool, bool)> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::RoundRect {
                    rect,
                    color,
                    corners,
                    ..
                } if *color == CODE_BG => Some((
                    rect.x,
                    rect.x + rect.w,
                    corners.top_left,
                    corners.bottom_left,
                )),
                _ => None,
            })
            .collect();
        let (text, _, _) = layout.caret(&fonts, &rope, src.find('b').unwrap());
        let right = MARGIN + wrap;
        assert_eq!(
            rows,
            [
                (text, right, true, false),
                (text, right, false, true),
                (MARGIN, right, true, false),
                (MARGIN, right, false, false),
                (MARGIN, right, false, true),
            ]
        );
    }

    #[test]
    fn code_in_a_link_keeps_its_panel_and_takes_the_links_color_and_underline() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "top\n\n`one` [`two`](a.md)\n\n| h |\n| - |\n| `three` [`four`](b.md) |\n";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 300i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        let list = build_display_list(&fonts, &layout, &rope, &paint_params(w, h));

        // Each run's color, and whether a line of that color starts under its first glyph.
        let drawn = |word: &str| {
            let (x, baseline, color) = list
                .iter()
                .find_map(|c| match c {
                    DrawCmd::Text {
                        x,
                        baseline,
                        color,
                        text,
                        ..
                    } if text == word => Some((*x, *baseline, *color)),
                    _ => None,
                })
                .expect("the word is drawn");
            let underlined = list.iter().any(|c| {
                matches!(c, DrawCmd::Fill { rect, color: fill }
                    if *fill == color && rect.x == x && rect.w > 0
                        && (baseline..baseline + FONT_SIZE as i32).contains(&rect.y))
            });
            (color, underlined)
        };
        assert_eq!(drawn("one"), (CODE_COLOR, false));
        assert_eq!(drawn("two"), (LINK_COLOR, true));
        assert_eq!(drawn("three"), (CODE_COLOR, false), "in a table cell");
        assert_eq!(drawn("four"), (LINK_COLOR, true), "in a table cell");
        let panels = list
            .iter()
            .filter(|c| matches!(c, DrawCmd::RoundRect { color, .. } if *color == CODE_BG))
            .count();
        assert_eq!(panels, 4, "linked code keeps its panel");
    }

    #[test]
    fn a_table_cell_reveals_its_backticks_when_the_cursor_is_on_the_row() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "| File |\n| --- |\n| `main.rs`, `error.rs` |\n";
        let rope = Rope::from_str(src);
        let (w, h) = (600i32, 300i32);
        let wrap = w - 2 * MARGIN;
        let body = rope.line_to_byte(2);

        // Cursor outside the table: the cell is cooked, so no backtick is drawn but
        // the two code spans still get their tint pills.
        let cooked = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        let cooked_list = build_display_list(&fonts, &cooked, &rope, &paint_params(w, h));
        let backticks = |list: &[DrawCmd]| {
            list.iter()
                .filter(|c| {
                    matches!(c, DrawCmd::Text { text, color, .. }
                    if text.contains('`') && *color == CODE_MARKER_COLOR)
                })
                .count()
        };
        let pills = |list: &[DrawCmd]| {
            list.iter()
                .filter(|c| matches!(c, DrawCmd::RoundRect { color, .. } if *color == CODE_BG))
                .count()
        };
        assert_eq!(
            backticks(&cooked_list),
            0,
            "cooked cell hides its backticks"
        );
        assert_eq!(
            pills(&cooked_list),
            2,
            "two inline-code pills, one per span"
        );

        // Cursor in the body cell: the backticks reveal as CODE_MARKER_COLOR text.
        let revealed = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (body, body));
        let revealed_list = build_display_list(&fonts, &revealed, &rope, &paint_params(w, h));
        assert!(
            backticks(&revealed_list) > 0,
            "the active row draws its backticks so they can be edited"
        );
        assert_eq!(
            pills(&revealed_list),
            2,
            "still two pills, now over the backticks"
        );
    }

    #[test]
    fn a_hovered_table_button_reaches_the_display_list() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str("| a | b |\n| - | - |\n| c | d |\n");
        let (w, h) = (600i32, 300i32);
        let wrap = w - 2 * MARGIN;
        let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        // Point just below the last row: the add-row strip.
        let bot = layout
            .lines()
            .iter()
            .rev()
            .find(|v| v.table.is_some())
            .unwrap();
        let box_bottom = bot.baseline - fonts.metrics(bot.size).ascent
            + bot.table.as_ref().unwrap().box_height();
        let button = layout
            .table_button_at(&fonts, &rope, (MARGIN + 5) as f32, (box_bottom + 4) as f32)
            .expect("an add-row button");
        let mut params = paint_params(w, h);
        params.table_hover = Some(button);
        let list = build_display_list(&fonts, &layout, &rope, &params);
        // The strip's "+" is drawn for the affordance.
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if text == "+")),
            "the add button's + reaches the list"
        );
    }

    /// A throwaway directory removed on drop, for driving the real [`push_tree`].
    struct TreeDir(TestDir);

    impl TreeDir {
        fn new(tag: &str) -> Self {
            let dir = TestDir::new(tag);
            std::fs::create_dir_all(dir.join("folder")).expect("mkdir folder");
            std::fs::write(dir.join("note.md"), b"n").expect("write note");
            Self(dir)
        }
    }

    /// A sidebar over `root` with nothing hovered and `selected` active, listing
    /// every folder.
    fn tree_pane(root: &std::path::Path, selected: Option<usize>) -> TreePane {
        TreePane {
            tree: Some(crate::tree::Tree::new(
                crate::index::read(root),
                Default::default(),
                true,
            )),
            scroll_y: 0,
            content_height: 0,
            scrollbar: scroll::Scrollbar::hidden(),
            hovered: None,
            selected,
            naming: None,
            clicks: crate::pane::ClickChain::new(),
            notice: None,
            moving: None,
        }
    }

    /// The sidebar over a [`TreeDir`] whose walk has not ended, so its footer shows.
    fn tree_pane_reading(root: &std::path::Path) -> TreePane {
        let mut index = crate::index::Index::new(root.to_path_buf(), crate::index::Caps::VAULT);
        let items = vec![("folder".to_string(), true), ("note.md".to_string(), false)];
        index.merge(
            std::sync::Arc::from(root),
            std::sync::Arc::new(crate::index::Listing::new(items)),
            1,
        );
        TreePane {
            tree: Some(crate::tree::Tree::new(index, Default::default(), true)),
            ..tree_pane(root, None)
        }
    }

    #[test]
    fn the_sidebar_reads_a_step_below_the_body_in_a_face_that_is_opened() {
        // A step down, and one that survives rounding at every size the body takes
        // across the DPI scales (14 -> 13, 28 at 2x -> 25).
        assert_eq!(tree_font_size(14), 13);
        assert_eq!(tree_font_size(28), 25);
        for body in 8..=64 {
            assert!(tree_font_size(body) < body, "body {body}");
            assert!(
                font_sizes(body, body).ui.contains(&tree_font_size(body)),
                "the sidebar's face is opened, so it never falls back to the body's"
            );
            // The header's text is a step below that, and opened too.
            assert!(header_font_size(body) < tree_font_size(body), "body {body}");
            assert!(font_sizes(body, body).ui.contains(&header_font_size(body)));
        }

        // So are the diff's line numbers, a step below the notes' text, at a pair of
        // sizes where no heading and no code is that large.
        let notes = TextSizes {
            body: 21,
            heading: 22,
        };
        let opened = font_sizes(14, notes).text;
        assert!(opened.contains(&tree_font_size(21)), "{opened:?}");

        // Every string the sidebar draws (its rows and its footer's line) is in that
        // size, not the body's.
        let fx = TreeDir::new("size");
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let mut list = DisplayList::new();
        let rect = Rect {
            x: 0,
            y: 0,
            w: 320,
            h: 400,
        };
        push_tree(
            &mut list,
            &fonts,
            &tree_pane_reading(&fx.0),
            rect,
            Scale::ONE,
            FONT_SIZE,
            TreeMarks::default(),
        );
        let sizes: Vec<u32> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { face, .. } => Some(face.size()),
                _ => None,
            })
            .collect();
        assert_eq!(sizes.len(), 3, "two rows and the footer's line");
        assert!(
            sizes.iter().all(|&s| s == tree_font_size(FONT_SIZE)),
            "the sidebar draws in its own size, got {sizes:?}"
        );
    }

    #[test]
    fn tree_rows_paint_chevron_column_names_and_inset_highlight() {
        let fx = TreeDir::new("rows");
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        // Row 0 (the folder) is active, so it draws its highlight.
        let tree = tree_pane(&fx.0, Some(0));
        let rect = Rect {
            x: 0,
            y: 0,
            w: 200,
            h: 400,
        };
        let mut list = DisplayList::new();
        push_tree(
            &mut list,
            &fonts,
            &tree,
            rect,
            Scale::ONE,
            FONT_SIZE,
            TreeMarks::default(),
        );

        // The active pill is a rounded rect in the hover gray, inset from both
        // column edges so background frames it left and right.
        let pill = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == TREE_HOVER_BG => Some(*rect),
                _ => None,
            })
            .expect("the active row's highlight");
        assert_eq!(pill.x, TREE_PAD, "highlight inset from the left edge");
        assert_eq!(
            pill.w,
            rect.w - 2 * TREE_PAD,
            "highlight inset from both edges"
        );

        // The folder draws one chevron (a vector shape, marker-colored, pointing
        // right while collapsed); the file draws none, so there is exactly one.
        let chevrons: Vec<(bool, i32)> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Chevron { rect, color, down } if *color == TREE_MARKER_COLOR => {
                    Some((*down, rect.x))
                }
                _ => None,
            })
            .collect();
        assert_eq!(chevrons.len(), 1, "one chevron, for the folder only");
        assert!(!chevrons[0].0, "a collapsed folder points right, not down");
        // Left-aligned at the row's content start, ahead of the name column.
        assert_eq!(
            chevrons[0].1,
            TREE_PAD + TREE_ROW_PAD,
            "the chevron sits at the row's content start"
        );

        // Both names read in the muted sidebar tone, dimmer than the body text and
        // brighter than the chevron beside them, aligned in the column past it.
        let names: Vec<(&str, i32)> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { text, color, x, .. } if *color == TREE_TEXT_COLOR => {
                    Some((text.as_str(), *x))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            names,
            [
                ("folder", TREE_PAD + TREE_ROW_PAD + TREE_MARKER_W),
                ("note", TREE_PAD + TREE_ROW_PAD + TREE_MARKER_W),
            ],
            "folder and file names share the muted color and one column"
        );
        assert_ne!(
            TREE_TEXT_COLOR, FOREGROUND,
            "the sidebar sits below the body text"
        );
        assert_ne!(
            TREE_MARKER_COLOR, TREE_TEXT_COLOR,
            "the chevron sits below the name it points at"
        );
    }

    #[test]
    fn tree_active_and_hover_share_the_gray_highlight() {
        let fx = TreeDir::new("hover");
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 200,
            h: 400,
        };
        let gray_pill_tops = |selected, hovered| {
            let mut tree = tree_pane(&fx.0, selected);
            tree.hovered = hovered;
            let mut list = DisplayList::new();
            push_tree(
                &mut list,
                &fonts,
                &tree,
                rect,
                Scale::ONE,
                FONT_SIZE,
                TreeMarks::default(),
            );
            list.iter()
                .filter_map(|c| match c {
                    DrawCmd::RoundRect { rect, color, .. } if *color == TREE_HOVER_BG => {
                        Some(rect.y)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        // Nothing active or hovered draws no highlight.
        assert!(gray_pill_tops(None, None).is_empty());
        // The active row alone draws one gray pill (regardless of focus).
        assert_eq!(gray_pill_tops(Some(0), None).len(), 1, "active only");
        // Hover alone draws one gray pill, on the hovered row.
        assert_eq!(gray_pill_tops(None, Some(1)).len(), 1, "hover only");
        // Active and hover on different rows draw two, both in the same gray.
        let two = gray_pill_tops(Some(0), Some(1));
        assert_eq!(two.len(), 2, "active and hover, distinct rows");
        assert_ne!(two[0], two[1], "the two pills sit on different rows");
    }

    #[test]
    fn the_footer_takes_its_row_off_the_bottom_of_the_column() {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let m = tree_metrics(&fonts, FONT_SIZE);
        let column = Rect {
            x: 10,
            y: 30,
            w: 200,
            h: 400,
        };
        // With nothing to say there is no footer, and the rows have the whole column.
        let col = tree_column(column, m, Scale::ONE, false);
        assert_eq!((col.rows, col.footer), (column, None));
        // The two parts tile the column, the footer pinned to its bottom.
        let col = tree_column(column, m, Scale::ONE, true);
        let footer = col.footer.expect("a footer");
        assert_eq!(col.rows.y, column.y);
        assert_eq!(footer.y, col.rows.y + col.rows.h);
        assert_eq!(footer.y + footer.h, column.y + column.h);
        assert!(footer.h > tree_row_height(m, Scale::ONE));
        // A column too short for a footer gives it what there is and no rows.
        let squat = tree_column(Rect { h: 10, ..column }, m, Scale::ONE, true);
        assert_eq!(squat.footer.expect("a footer").h, 10);
        assert_eq!(squat.rows.h, 0);
    }

    #[test]
    fn a_sidebar_with_no_vault_says_so_and_draws_no_tree() {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 320,
            h: 400,
        };
        let said = |opening| {
            let mut list = DisplayList::new();
            push_no_vault(&mut list, &fonts, rect, (Scale::ONE, FONT_SIZE), opening);
            list.iter()
                .filter_map(|c| match c {
                    DrawCmd::Text { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .collect::<Vec<String>>()
        };
        assert_eq!(said(None), ["No vault open"]);
        // While a launch path resolves, the sidebar says what it is opening.
        assert_eq!(said(Some("Opening Home.md")), ["Opening Home.md"]);

        // The tree's own painter draws no rows and no footer with no vault open.
        let fx = TreeDir::new("no_vault");
        let mut tree = tree_pane(&fx.0, None);
        tree.tree = None;
        let mut list = DisplayList::new();
        let field = push_tree(
            &mut list,
            &fonts,
            &tree,
            rect,
            Scale::ONE,
            FONT_SIZE,
            TreeMarks::default(),
        );
        assert!(!field);
        assert!(list.is_empty(), "{:?}", list.iter().collect::<Vec<_>>());
    }

    #[test]
    fn the_sidebar_has_a_footer_only_while_it_has_something_to_say() {
        let fx = TreeDir::new("footer");
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 320,
            h: 400,
        };
        // The dividers drawn, and the text below the rows.
        let footer = |tree: &TreePane| {
            let mut list = DisplayList::new();
            push_tree(
                &mut list,
                &fonts,
                tree,
                rect,
                Scale::ONE,
                FONT_SIZE,
                TreeMarks::default(),
            );
            let dividers = list
                .iter()
                .filter(|c| matches!(c, DrawCmd::Fill { color, .. } if *color == SPLITTER_COLOR))
                .count();
            let said: Vec<String> = list
                .iter()
                .filter_map(|c| match c {
                    DrawCmd::Text { text, baseline, .. } if *baseline > rect.h / 2 => {
                        Some(text.clone())
                    }
                    _ => None,
                })
                .collect();
            (dividers, said)
        };
        assert_eq!(footer(&tree_pane(&fx.0, None)), (0, Vec::new()));
        assert_eq!(
            footer(&tree_pane_reading(&fx.0)),
            (1, vec!["Reading the vault".to_string()])
        );
    }

    #[test]
    fn a_row_added_since_the_last_frame_is_revealed_whole() {
        let fx = TreeDir::new("reveal_new");
        for i in 0..20 {
            std::fs::write(fx.0.join(format!("n{i:02}.md")), b"n").expect("write a note");
        }
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let m = tree_metrics(&fonts, FONT_SIZE);
        let column = Rect {
            x: 0,
            y: 0,
            w: 200,
            h: 240,
        };
        let mut tree = tree_pane(&fx.0, None);
        measure_tree(&mut tree, column, m, Scale::ONE);
        // A note that sorts last, made after the frame measured the rows.
        let path = crate::lane::file::entry(&crate::tree::EntryOp::NewNote(fx.0.join("zzz.md")))
            .expect("make zzz");
        tree.made(&path, false);
        tree.reveal(&path, false);
        tree.selected = tree.index_of(&path);
        assert!(reveal_tree_row(&mut tree, column, m, Scale::ONE));

        let row_h = tree_row_height(m, Scale::ONE);
        let view = tree_column(column, m, Scale::ONE, false).rows;
        let top = Scale::ONE.px(TREE_PAD) + tree.selected.expect("zzz has a row") as i32 * row_h
            - tree.scroll_y;
        assert!(
            top >= 0 && top + row_h <= view.h,
            "row at {top} in a {} viewport",
            view.h
        );
    }

    #[test]
    fn tree_rows_scroll_within_the_viewport_above_the_footer() {
        let fx = TreeDir::new("scroll");
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let mut tree = tree_pane_reading(&fx.0);
        // A column too short for both rows, so the scroll has somewhere to go.
        let m = tree_metrics(&fonts, FONT_SIZE);
        let rect = Rect {
            x: 0,
            y: 0,
            w: 200,
            h: tree_row_height(m, Scale::ONE) * 2
                + tree_column(
                    Rect {
                        x: 0,
                        y: 0,
                        w: 200,
                        h: 400,
                    },
                    m,
                    Scale::ONE,
                    true,
                )
                .footer
                .expect("a footer")
                .h,
        };
        tree.scroll_y = 10_000;
        measure_tree(&mut tree, rect, m, Scale::ONE);
        // The scroll clamps against the rows' viewport, not the whole column, so the
        // last row cannot come to rest under the footer.
        let view = tree_column(rect, m, Scale::ONE, true).rows;
        assert_eq!(
            tree.scroll_y,
            (tree.content_height - view.h).max(0),
            "clamped to the rows viewport"
        );
    }

    /// The columns a pane paints into once the sidebar and the top bar are in front of
    /// it: not the window origin, which is the case every edge-anchored piece of chrome
    /// has to get right.
    const OFFSET_PANE: Rect = Rect {
        x: 246,
        y: 28,
        w: 800,
        h: 600,
    };

    /// A pane laid out into `view` the way the app lays one out: absolute positions,
    /// with the column's origin and margin baked into the layout.
    fn pane_layout(fonts: &Fonts, rope: &Rope, view: Rect) -> Layout {
        Layout::build(
            fonts,
            rope,
            view.x + MARGIN,
            view.y + MARGIN,
            view.w - 2 * MARGIN,
            FONT_SIZE,
            (0, 0),
        )
    }

    /// A bar as the pointer leaves it: fully lit and grown into the slider.
    fn slider() -> scroll::Scrollbar {
        let mut bar = scroll::Scrollbar::hidden();
        bar.set_near(true);
        let start = Instant::now();
        for f in 1..=20 {
            bar.tick(start + Duration::from_millis(f * 16));
        }
        assert_eq!((bar.lit(), bar.wide()), (1.0, 1.0), "the bar is fully open");
        bar
    }

    #[test]
    fn a_pane_away_from_the_origin_paints_into_its_own_column() {
        // The regression this guards: the painter used to be handed the pane's size but
        // read the layout's absolute positions, so it cleared the wrong band and culled
        // the bottom of the column (the strip the top bar's height pushed it down by).
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str(&"a line of prose\n".repeat(400));
        let view = OFFSET_PANE;
        let layout = pane_layout(&fonts, &rope, view);
        let params = PaintParams {
            view,
            scroll_y: 300,
            content_height: layout.text_height() + 2 * MARGIN,
            ..paint_params(view.w, view.h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);

        let bg = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::Fill { rect, color } if *color == BACKGROUND => Some(*rect),
                _ => None,
            })
            .expect("the pane's background");
        assert_eq!(bg, view, "the background clears exactly the column");
        // Text reaches the column's bottom edge: with a scrolled document there is a
        // line in every band of the column, including the last one.
        let lowest = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Text { bounds, .. } => Some(bounds.y + bounds.h),
                _ => None,
            })
            .max()
            .expect("text");
        let bottom = view.y + view.h;
        assert!(
            lowest > bottom - fonts.metrics(FONT_SIZE).line_height,
            "text is drawn into the column's last line ({lowest} vs bottom {bottom})"
        );
        assert!(
            list.iter().all(|c| {
                let b = match c {
                    DrawCmd::Text { bounds, .. } => *bounds,
                    DrawCmd::Fill { rect, .. } => *rect,
                    _ => return true,
                };
                b.x >= view.x && b.x + b.w <= view.x + view.w + MARGIN
            }),
            "nothing is painted outside the column"
        );
    }

    #[test]
    fn the_find_bar_and_its_ticks_ride_the_panes_right_edge() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let src = "one two one\n".repeat(50);
        let rope = Rope::from_str(&src);
        let view = OFFSET_PANE;
        let layout = pane_layout(&fonts, &rope, view);
        let buf = crate::text::TextBuffer::from_text(src);
        let mut find = FindState::new();
        find.open_at(0, &buf);
        find.push_str("one", &buf);
        let tops = tick_tops(&layout, find.matches());
        let params = PaintParams {
            view,
            content_height: layout.text_height() + 2 * MARGIN,
            find: build_find_paint(&find, &tops, Some(CaretTone::Bright), FONT_SIZE),
            ..paint_params(view.w, view.h)
        };
        let list = build_display_list(&fonts, &layout, &rope, &params);

        let panel = list
            .iter()
            .find_map(|c| match c {
                DrawCmd::RoundRect { rect, color, .. } if *color == FIND_BG => Some(*rect),
                _ => None,
            })
            .expect("the find panel");
        assert!(
            panel.y >= view.y,
            "the panel hangs below the pane's top, not under the top bar"
        );
        assert_eq!(
            view.x + view.w - (panel.x + panel.w),
            MARGIN,
            "and one margin in from the pane's right edge"
        );
        // Every tick sits in the scrollbar's lane, right-aligned with it.
        let lane = scroll_lane(view, Scale::ONE).track;
        let ticks: Vec<Rect> = list
            .iter()
            .filter_map(|c| match c {
                DrawCmd::Fill { rect, color } if *color == FIND_TICK_COLOR => Some(*rect),
                _ => None,
            })
            .collect();
        assert!(!ticks.is_empty(), "the matches tick the strip");
        assert!(
            ticks.iter().all(|t| t.x + t.w == lane.x + lane.w),
            "ticks share the scrollbar's right edge: {ticks:?} vs lane {lane:?}"
        );
        assert!(
            ticks.iter().all(|t| t.y >= view.y && t.y < view.y + view.h),
            "and stay inside the pane's band"
        );
    }

    #[test]
    fn the_scrollbar_thumb_tracks_the_scroll_down_the_lane() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rope = Rope::from_str(&"a line of prose\n".repeat(400));
        let view = OFFSET_PANE;
        let layout = pane_layout(&fonts, &rope, view);
        let content_height = layout.text_height() + 2 * MARGIN;
        let bar = slider();
        let thumb_at = |scroll_y: i32| {
            let params = PaintParams {
                view,
                scroll_y,
                content_height,
                scrollbar: &bar,
                ..paint_params(view.w, view.h)
            };
            build_display_list(&fonts, &layout, &rope, &params)
                .into_iter()
                .find_map(|c| match c {
                    DrawCmd::RoundRect { rect, radius, .. } if radius * 2 >= rect.w => Some(rect),
                    _ => None,
                })
                .expect("the thumb")
        };
        let lane = scroll_lane(view, Scale::ONE).track;
        let top = thumb_at(0);
        assert_eq!(top.w, SCROLL_WIDE, "grown to the slider's full width");
        assert_eq!(
            top.x + top.w,
            lane.x + lane.w,
            "right-aligned in the lane, so it grows leftward from the window edge"
        );
        assert_eq!(
            top.y, view.y,
            "at the top of the document, at the top of the lane"
        );
        assert!(top.h >= SCROLL_MIN_THUMB, "at least a grabbable length");

        let end = thumb_at(scroll::max_scroll(content_height, view.h));
        assert_eq!(
            end.y + end.h,
            view.y + view.h,
            "at the end of the document its bottom meets the lane's"
        );
        let middle = thumb_at(scroll::max_scroll(content_height, view.h) / 2);
        assert!(
            middle.y > top.y && middle.y < end.y,
            "and it travels in between"
        );
    }

    #[test]
    fn a_resting_bar_and_a_document_that_fits_paint_no_scrollbar() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let view = OFFSET_PANE;
        // A long document, but a bar at rest: the fade is the only thing that decides.
        let long = Rope::from_str(&"a line of prose\n".repeat(400));
        let layout = pane_layout(&fonts, &long, view);
        let resting = PaintParams {
            view,
            content_height: layout.text_height() + 2 * MARGIN,
            ..paint_params(view.w, view.h)
        };
        assert!(
            !has_scrollbar(&build_display_list(&fonts, &layout, &long, &resting)),
            "a hidden bar draws nothing, however long the document"
        );
        // And an open bar over a document that fits has nothing to point at.
        let short = Rope::from_str("one line\n");
        let layout = pane_layout(&fonts, &short, view);
        let bar = slider();
        let fits = PaintParams {
            view,
            content_height: layout.text_height() + 2 * MARGIN,
            scrollbar: &bar,
            ..paint_params(view.w, view.h)
        };
        assert!(
            !has_scrollbar(&build_display_list(&fonts, &layout, &short, &fits)),
            "no bar when the whole document is on screen"
        );
    }

    /// Whether the list holds a thumb: a pill (its radius is half its width) in the
    /// scrollbar's lane.
    fn has_scrollbar(list: &DisplayList) -> bool {
        let lane = scroll_lane(OFFSET_PANE, Scale::ONE).track;
        list.iter().any(|c| match c {
            DrawCmd::RoundRect { rect, radius, .. } => radius * 2 >= rect.w && rect.x >= lane.x,
            DrawCmd::Fill { rect, .. } => *rect == lane,
            _ => false,
        })
    }

    #[test]
    fn conflict_banner_buttons_are_ordered_and_hit_where_drawn() {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let view = Rect {
            x: 40,
            y: 12,
            w: 600,
            h: 400,
        };
        let banner = conflict_banner_layout(view, DiskConflict::Changed, FONT_SIZE, &fonts);

        // The strip spans the pane width along its top edge.
        assert_eq!(
            (banner.bar.x, banner.bar.y, banner.bar.w),
            (view.x, view.y, view.w)
        );

        // Primary sits left of secondary; both lie inside the strip and do not overlap.
        assert!(banner.primary.x + banner.primary.w <= banner.secondary.x);
        for b in [banner.primary, banner.secondary] {
            assert!(b.x >= banner.bar.x && b.x + b.w <= banner.bar.x + banner.bar.w);
            assert!(b.y >= banner.bar.y && b.y + b.h <= banner.bar.y + banner.bar.h);
        }

        // A click on each button resolves to it; the message area and points off the
        // strip resolve to nothing.
        let mid = |r: Rect| ((r.x + r.w / 2) as f32, (r.y + r.h / 2) as f32);
        let (px, py) = mid(banner.primary);
        assert_eq!(banner.button_at(px, py), Some(BannerButton::Primary));
        let (sx, sy) = mid(banner.secondary);
        assert_eq!(banner.button_at(sx, sy), Some(BannerButton::Secondary));
        assert_eq!(
            banner.button_at((view.x + 4) as f32, (view.y + 2) as f32),
            None,
            "the message side is not a button"
        );
        assert!(banner.contains(px, py));
        assert!(
            !banner.contains(px, (banner.bar.y + banner.bar.h + 5) as f32),
            "a point below the strip is not on the banner"
        );
    }

    #[test]
    fn a_missing_notes_button_is_hit_where_it_is_drawn() {
        let fonts = test_fonts();
        let view = Rect {
            x: 40,
            y: 12,
            w: 300,
            h: 400,
        };
        let layout = missing_note_layout(&fonts, view, (60, 40), Scale::ONE, FONT_SIZE);
        let draw = |lit| {
            let mut list: DisplayList = Vec::new();
            let path = "a/folder/with/a/long/name/".repeat(4) + "note.md";
            push_missing_note(&mut list, &fonts, &layout, FONT_SIZE, path, lit);
            list
        };
        let fill = |list: &DisplayList| {
            let fills = list.iter().filter_map(|cmd| match cmd {
                DrawCmd::Fill { rect, color } => Some((*rect, *color)),
                _ => None,
            });
            let fills: Vec<_> = fills.collect();
            assert_eq!(fills.len(), 1, "one button");
            fills[0]
        };
        let (button, plain) = fill(&draw(false));
        assert_ne!(plain, fill(&draw(true)).1, "it lights up");
        let (cx, cy) = (button.x + button.w / 2, button.y + button.h / 2);
        assert!(layout.on_button(cx as f32, cy as f32));
        assert!(!layout.on_button(cx as f32, (button.y - 1) as f32));
        assert!(!layout.on_button((button.x + button.w) as f32, cy as f32));

        // A long path stops at the pane's margin, above the button.
        for cmd in draw(false) {
            if let DrawCmd::Text { bounds, .. } = cmd {
                assert!(bounds.x >= 60 && bounds.x + bounds.w <= view.x + view.w);
                assert!(bounds.y + bounds.h <= button.y || bounds.y >= button.y);
            }
        }
    }

    #[test]
    fn the_confirm_panel_fits_a_short_window_and_counts_the_rest() {
        use crate::confirm::{Confirm, Item, Subject};
        use crate::pane::{AtRisk, DocId};
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let items = (0..40).map(|n| Item {
            doc: DocId::from_raw(n),
            name: format!("note {n}"),
            risk: AtRisk::Scratch,
        });
        let confirm = Confirm::new(Subject::Quit, items).unwrap();
        let window = (800, 300);
        let layout = confirm_layout(&ctx, &confirm, window);
        assert!(layout.panel.y >= 0 && layout.panel.y + layout.panel.h <= window.1);
        assert!(
            layout.lines < confirm.items().len(),
            "a short window lists fewer"
        );
        let mut list = DisplayList::new();
        push_confirm(&mut list, &ctx, &confirm, &layout, window);
        let count = format!("and {} more", 40 - layout.lines);
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Text { text, .. } if *text == count)),
            "the last line counts every document not shown"
        );
        // Each button is hit where it is drawn, in the order of the choices, and the
        // focused one, Cancel, takes the selection fill.
        let mid = |r: Rect| ((r.x + r.w / 2) as f32, (r.y + r.h / 2) as f32);
        for (i, &rect) in layout
            .buttons
            .iter()
            .take(confirm.choices().len())
            .enumerate()
        {
            let (x, y) = mid(rect);
            assert_eq!(layout.button_at(x, y), Some(i));
        }
        let cancel = layout.buttons[confirm.focused()];
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { rect, color }
            if *rect == cancel && *color == PANEL_SELECTION_COLOR))
        );
        let (x, y) = (layout.panel.x as f32 + 2.0, layout.panel.y as f32 + 2.0);
        assert_eq!(layout.button_at(x, y), None);
        // A window with no room for a line keeps the heading and the buttons inside.
        let window = (800, 120);
        let layout = confirm_layout(&ctx, &confirm, window);
        assert_eq!((layout.lines, layout.count), (0, false));
        assert!(layout.panel.y >= 0 && layout.panel.y + layout.panel.h <= window.1);
    }

    #[test]
    fn conflict_banner_paints_a_strip_with_a_lit_button() {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let view = Rect {
            x: 0,
            y: 0,
            w: 500,
            h: 300,
        };
        let banner = conflict_banner_layout(view, DiskConflict::Deleted, FONT_SIZE, &fonts);
        let mut list = DisplayList::new();
        push_conflict_banner(
            &mut list,
            &fonts,
            &banner,
            DiskConflict::Deleted,
            Some(BannerButton::Primary),
            FONT_SIZE,
        );

        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { rect, color }
                if *rect == banner.bar && *color == CONFLICT_BANNER_BG)),
            "the strip background is drawn"
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { rect, color }
                if *rect == banner.primary && *color == CONFLICT_BUTTON_HOVER_BG)),
            "the hovered primary button lights up"
        );
        assert!(
            list.iter()
                .any(|c| matches!(c, DrawCmd::Fill { rect, color }
                if *rect == banner.secondary && *color == CONFLICT_BUTTON_BG)),
            "the un-hovered secondary button uses the idle color"
        );
        assert!(
            list.iter().any(|c| matches!(c, DrawCmd::Text { .. })),
            "the message and labels are drawn"
        );
    }
}
