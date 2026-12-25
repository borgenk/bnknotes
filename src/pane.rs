use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::config::CaretConfig;
use crate::confirm::{Choice, Item};
use crate::field::TextField;
use crate::file::{DiskSnapshot, FileFormat};
use crate::find::FindState;
use crate::fold::{self, FoldMap, Folds};
use crate::frontmatter;
use crate::header::HeaderPart;
use crate::index::{Caps, Cut, Progress};
use crate::lane::file::{Answer, Loaded, Request, SaveJob, SaveOutcome, Seen, Settled};
use crate::lane::vault::Moved;
use crate::layout::{
    Adjust, ImageUi, Layout, LayoutCtx, LineIndex, NO_REVEAL, RevealAdjust, VisualLine,
};
use crate::markdown::{self, TextSizes};
#[cfg(test)]
use crate::platform::error::{Error, Result};
use crate::platform::freetype::Fonts;
use crate::platform::geom::Rect;
use crate::platform::protocol::wp_cursor_shape_device_v1;
use crate::platform::scroll::{self, Scrollbar};
use crate::render::image::{Fulfilled, Image, ImageStore, Waiting};
use crate::rope::Rope;
use crate::scale::Scale;
use crate::settings::Slider;
use crate::store;
use crate::target::{self, Target, names_heading};
use crate::text::{DragGrain, SOFT_TAB, TextBuffer};
use crate::theme::{CARET_COLOR, CARET_RESTING_COLOR, DIFF_MARGIN, FONT_SIZE, MARGIN, RAIL_W};
use crate::tree;

/// While drag-selecting, a pointer this close to the top or bottom edge (in
/// pixels) auto-scrolls the view so the selection can extend past what is shown.
const AUTOSCROLL_MARGIN: i32 = 24;
/// Pixels scrolled per auto-scroll tick while the pointer is held in the edge zone.
const AUTOSCROLL_STEP: i32 = 24;
/// How often an auto-scroll tick fires while the pointer is held in the edge zone.
const AUTOSCROLL_INTERVAL: Duration = Duration::from_millis(16);

/// Two clicks within this window, and within [`MULTI_CLICK_RADIUS`] pixels,
/// count as a double-click (then triple, ...).
const MULTI_CLICK_INTERVAL: Duration = Duration::from_millis(400);
/// How far apart successive clicks may land yet still chain into a multi-click.
const MULTI_CLICK_RADIUS: f32 = 5.0;

/// Multi-click chaining. Successive clicks landing close in time (within
/// [`MULTI_CLICK_INTERVAL`]) and space (within [`MULTI_CLICK_RADIUS`]) escalate a
/// single click to a double, then a triple, and so on; a click outside either
/// window starts a fresh chain at one.
pub(crate) struct ClickChain {
    /// When the last click landed, or `None` before the first click.
    last: Option<Instant>,
    /// Where the last click landed, for the radius test.
    last_pos: (f32, f32),
    /// The current run length: 1 = single, 2 = double, 3 = triple, ...
    count: u32,
    /// The run's first click brought other text under the pointer, so the presses
    /// that chain onto it act on nothing.
    spent: bool,
}

impl ClickChain {
    pub(crate) fn new() -> Self {
        Self {
            last: None,
            last_pos: (0.0, 0.0),
            count: 0,
            spent: false,
        }
    }

    /// The chain a click at (px, py) leaves on the text it brought there.
    fn spent(px: f32, py: f32, now: Instant) -> Self {
        Self {
            last: Some(now),
            last_pos: (px, py),
            count: 1,
            spent: true,
        }
    }

    /// Whether a press at (px, py) is the rest of a spent click, for the caller to
    /// drop. A press that is not ends the spent run.
    pub(crate) fn absorbs(&mut self, px: f32, py: f32, now: Instant) -> bool {
        self.spent &= self.chains(px, py, now);
        if self.spent {
            self.last = Some(now);
        }
        self.spent
    }

    /// Whether a click at (px, py) is close enough to the last one to chain.
    fn chains(&self, px: f32, py: f32, now: Instant) -> bool {
        let (lx, ly) = self.last_pos;
        let near = (px - lx).abs() <= MULTI_CLICK_RADIUS && (py - ly).abs() <= MULTI_CLICK_RADIUS;
        near && self
            .last
            .is_some_and(|t| now.saturating_duration_since(t) <= MULTI_CLICK_INTERVAL)
    }

    /// Record a click at window position `(px, py)` occurring at `now`. Returns
    /// the resulting click count (1 = single, 2 = double, ...) and whether it
    /// chained onto the previous click.
    pub(crate) fn register(&mut self, px: f32, py: f32, now: Instant) -> (u32, bool) {
        let chained = self.chains(px, py, now);
        self.count = if chained { self.count + 1 } else { 1 };
        self.last = Some(now);
        self.last_pos = (px, py);
        (self.count, chained)
    }
}

/// The decay step treats a stall longer than this as one bounded update, so a long
/// idle never lets the caret leap most of the way in a single frame. The
/// exponential step never overshoots regardless.
const CARET_DT_CAP: Duration = Duration::from_millis(50);
/// While the caret eases, the loop retries at least this often so a frame whose
/// integer rectangle did not change (and so presented nothing and armed no
/// compositor callback) still gets a follow-up tick.
const CARET_RETRY: Duration = Duration::from_millis(16);
/// Within half a device pixel of the target the caret snaps and settles, cutting
/// the asymptotic tail so the loop can go idle.
const CARET_SETTLE_PX: f32 = 0.5;
/// The first easing step after a settle uses this nominal frame time rather than the
/// real elapsed gap, so a move after a long idle grows its smear from the caret
/// instead of leaping most of the way in one capped step. Steps in flight use the
/// real elapsed time.
const CARET_FIRST_STEP: Duration = Duration::from_millis(16);
/// The vertical axis eases faster than the horizontal by this factor. An up/down line
/// change covers about three times the pixel distance of a left/right character step,
/// so at a shared rate it would drag a tall smear and read as sluggish. Boosting the
/// vertical rate drops the caret into the new line quickly while it still slides
/// horizontally.
const CARET_VERTICAL_BOOST: f32 = 1.6;

/// Content-space geometry the caret target was computed under: column left and
/// wrap width, the text's sizes, and the display scale (its 120ths factor). A change means
/// the document reflowed (resize, DPI change, column move, show/hide a pane), so the
/// caret snaps to its new target rather than smearing across the jump.
type CaretGeomKey = (i32, i32, TextSizes, u32);

/// Euclidean distance between two content-space points.
fn caret_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// Linear interpolation from `a` to `b` by `f` in 0..=1.
fn lerp(a: f32, b: f32, f: f32) -> f32 {
    a + (b - a) * f
}

/// The leading- and trailing-edge fractions to ease one axis this step. The edge
/// leading the direction of travel moves by `lead`; the trailing edge lags at
/// `trail`, and that gap is the stretch. The two axes carry their own factors so the
/// vertical axis can ease faster than the horizontal.
#[derive(Clone, Copy)]
struct AxisEase {
    lead: f32,
    trail: f32,
}

/// The rendered caret as its four content-space edges. At rest right - left is the
/// caret width and bottom - top the line height; in flight the edge leading the
/// direction of travel pulls ahead of the trailing one, so the box stretches the way
/// the caret is going and collapses back to a bar as it arrives.
#[derive(Clone, Copy, PartialEq, Debug)]
struct CaretBox {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl CaretBox {
    /// The caret bar at content-space `(x, y)` with the given device width and line
    /// height. This is the caret at rest and the target every step eases toward.
    fn bar(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            left: x,
            top: y,
            right: x + width,
            bottom: y + height,
        }
    }

    /// Ease each edge one step toward `target`, the horizontal edges by `x` and the
    /// vertical edges by `y`. On each axis the edge leading the direction of travel
    /// moves at `lead` and the trailing edge lags at `trail`: moving right, the right
    /// edge races ahead while the left edge trails, so the box elongates rightward,
    /// then the left edge catches up.
    fn ease_toward(self, target: Self, x: AxisEase, y: AxisEase) -> Self {
        let (fl, fr) = if target.left >= self.left {
            (x.trail, x.lead)
        } else {
            (x.lead, x.trail)
        };
        let (ft, fb) = if target.top >= self.top {
            (y.trail, y.lead)
        } else {
            (y.lead, y.trail)
        };
        Self {
            left: lerp(self.left, target.left, fl),
            top: lerp(self.top, target.top, ft),
            right: lerp(self.right, target.right, fr),
            bottom: lerp(self.bottom, target.bottom, fb),
        }
    }

    /// The largest distance any edge sits from `target`, for the settle test.
    fn max_edge_gap(self, target: Self) -> f32 {
        (self.left - target.left)
            .abs()
            .max((self.top - target.top).abs())
            .max((self.right - target.right).abs())
            .max((self.bottom - target.bottom).abs())
    }

    /// The integer rectangle to draw: floor the left/top and ceil the right/bottom, so
    /// the outward rounding never drops the target pixel and yields exactly the caret
    /// bar at rest. Pre-scroll; the painter shifts it by scroll at draw.
    fn to_rect(self) -> Rect {
        let left = self.left.floor() as i32;
        let top = self.top.floor() as i32;
        let right = self.right.ceil() as i32;
        let bottom = self.bottom.ceil() as i32;
        Rect {
            x: left,
            y: top,
            w: (right - left).max(0),
            h: (bottom - top).max(0),
        }
    }
}

/// What the caret builder observes this frame, for the animation to classify the
/// move. The smear plays for any keyboard-driven move (typing, Enter, navigation);
/// a pointer-driven move, a live-preview reveal or reflow (the target shifts while
/// the logical offset stays put), a scroll, and an over-cap jump all snap.
pub(crate) struct CaretFrame {
    /// The target caret bar's content-space top-left.
    pub(crate) target: (f32, f32),
    /// The target line height and device caret width, sizing the target box.
    pub(crate) height: f32,
    pub(crate) width: i32,
    /// The logical cursor offset. A changed offset is a real caret move (a keystroke,
    /// Enter, or a navigation); an unchanged offset with a moved target is a reflow or
    /// scroll, so the caret snaps rather than smears.
    pub(crate) cursor: usize,
    /// Whether the last input that moved the caret was a pointer event (click, drag),
    /// which snaps.
    pub(crate) from_pointer: bool,
    /// The layout geometry key; a change is a reflow (resize, DPI, column move).
    pub(crate) key: CaretGeomKey,
}

/// How long the caret stays shown, then hidden, while idle. Activity resets it to
/// shown, so it never blinks out mid-keystroke.
const CARET_BLINK: Duration = Duration::from_millis(500);
/// How long an untouched caret blinks before it rests.
const CARET_RUN: Duration = Duration::from_secs(5 * 60);
/// The toggles in a run. The count is even, so the last one brings the caret back
/// from its hidden half, resting. A rested caret arms no timer, so an untouched
/// window stops waking the loop.
const CARET_RUN_TOGGLES: u32 = (CARET_RUN.as_millis() / CARET_BLINK.as_millis()) as u32;

/// How a drawn caret looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaretTone {
    /// The shown half of the blink.
    Bright,
    /// The blink has run out: still, and dimmed.
    Resting,
}

impl CaretTone {
    pub(crate) fn color(self) -> u32 {
        match self {
            Self::Bright => CARET_COLOR,
            Self::Resting => CARET_RESTING_COLOR,
        }
    }
}

/// What holds the keyboard and so draws the window's one caret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaretOwner {
    /// The document of editor pane i.
    Editor(usize),
    /// The find bar of editor pane i.
    Find(usize),
    Palette,
    /// The name field in a file tree row.
    TreeField,
}

/// The window's blink clock: whether the window holds keyboard focus, which caret
/// it drives, how that caret looks this frame, when it next toggles, and how many
/// toggles the run has left. A run is spent by the toggles alone, so an untouched
/// window ends up with a dimmed caret and no timer; any caret activity starts a
/// fresh one. A caret with nothing to draw it parks, armed for nothing, and starts
/// a run the moment it can be seen again, so a caret coming back always blinks.
///
/// ```text
///   focus_in, new owner ──▶ blinking ──run spent──▶ rested (dimmed, no deadline)
///                             ▲  ▲                       │
///                             │  └──── caret activity ◀──┘
///                             │
///   no owner, out of view ──▶ parked (nothing armed) ──back in view
///
///   focus_out ──▶ unfocused (nothing drawn, nothing armed) ──focus_in──▶ blinking
/// ```
pub(crate) struct CaretBlink {
    /// Whether the window holds keyboard focus, from wl_keyboard enter to leave.
    window_focused: bool,
    /// The caret the clock drives, or None while the keyboard goes to something
    /// without one.
    owner: Option<CaretOwner>,
    /// Whether the caret is drawn nowhere right now. A parked clock arms no timer
    /// and starts a fresh run when the caret is back in view.
    parked: bool,
    /// How the caret looks, or None on the blink's hidden half.
    tone: Option<CaretTone>,
    /// When the next toggle is due, or None while nothing is armed.
    at: Option<Instant>,
    /// Toggles left in this run; zero means rested or parked, and nothing is armed.
    left: u32,
}

impl CaretBlink {
    /// A window starts without keyboard focus until the compositor sends enter.
    pub(crate) fn new() -> Self {
        Self {
            window_focused: false,
            owner: None,
            parked: true,
            tone: Some(CaretTone::Bright),
            at: None,
            left: 0,
        }
    }

    /// How owner's caret looks this frame, or None when it is not drawn. Only the
    /// clock's own owner ever is, so two carets never show at once.
    pub(crate) fn tone(&self, owner: CaretOwner) -> Option<CaretTone> {
        self.tone
            .filter(|_| self.window_focused && self.owner == Some(owner))
    }

    /// Whether the window holds keyboard focus.
    pub(crate) fn window_focused(&self) -> bool {
        self.window_focused
    }

    /// When the loop must come back to toggle, or None when nothing is armed (the
    /// run is spent, the window is unfocused, or there is no caret to blink).
    pub(crate) fn wake_at(&self) -> Option<Instant> {
        self.at
    }

    /// The window took keyboard focus: show the caret at once and start a run.
    pub(crate) fn focus_in(&mut self, now: Instant) {
        self.window_focused = true;
        self.bump(now);
    }

    /// The window lost keyboard focus: no caret and no timer until it returns.
    pub(crate) fn focus_out(&mut self) {
        self.window_focused = false;
        self.park();
    }

    /// Activity moved the caret: show it and start a fresh run, so it is visible the
    /// moment it moves. An unfocused window, or one whose keyboard goes to something
    /// without a caret, arms nothing, so a pointer event or a reload there leaves no
    /// deadline to wake the loop.
    pub(crate) fn bump(&mut self, now: Instant) {
        if !self.window_focused || self.owner.is_none() {
            return;
        }
        self.parked = false;
        self.tone = Some(CaretTone::Bright);
        self.at = Some(now + CARET_BLINK);
        self.left = CARET_RUN_TOGGLES;
    }

    /// Drive owner's caret. A new owner shows its caret at once with a fresh run,
    /// and no owner parks the clock.
    pub(crate) fn follow(&mut self, owner: Option<CaretOwner>, now: Instant) {
        if self.owner == owner {
            return;
        }
        self.owner = owner;
        if owner.is_some() {
            self.bump(now);
        } else {
            self.park();
        }
    }

    /// Whether the owner's caret can be seen this frame. One that cannot (its
    /// cursor scrolled out of the painted band, a picture selected in its place)
    /// parks, and one that can again starts a fresh run.
    pub(crate) fn set_in_view(&mut self, in_view: bool, now: Instant) {
        if !in_view {
            self.park();
        } else if self.parked {
            self.bump(now);
        }
    }

    /// Nothing draws the caret: arm nothing, so no frame is rebuilt for a caret that
    /// is not there. It is held shown, so a frame drawn in the moment it comes back
    /// matches the fresh run that starts then.
    fn park(&mut self) {
        self.parked = true;
        self.tone = Some(CaretTone::Bright);
        self.at = None;
        self.left = 0;
    }

    /// Advance the clock, returning whether the caret's look changed (the only
    /// reason a blink repaints). in_flight is the smooth caret still easing, which
    /// holds the caret shown and re-runs the cycle, so it never blinks out mid-motion
    /// and gets a full run once it settles.
    pub(crate) fn tick(&mut self, now: Instant, in_flight: bool) -> bool {
        if !self.window_focused || self.parked {
            return false;
        }
        if in_flight {
            let was = self.tone;
            self.bump(now);
            return self.tone != was;
        }
        if self.left == 0 {
            return false;
        }
        match self.at {
            Some(at) if at <= now => {
                self.left -= 1;
                let was = self.tone;
                if self.left == 0 {
                    self.tone = Some(CaretTone::Resting);
                    self.at = None;
                } else {
                    self.tone = match was {
                        Some(_) => None,
                        None => Some(CaretTone::Bright),
                    };
                    self.at = Some(now + CARET_BLINK);
                }
                self.tone != was
            }
            _ => false,
        }
    }
}

/// The smooth-caret animation for one document: the rendered caret box whose edges
/// ease toward its live target, plus the bookkeeping the app loop reads to keep
/// feeding it frames until it settles. The edge leading the direction of travel
/// outruns the trailing edge, so the box stretches the way the caret is going and
/// collapses back to a bar as it arrives. Boxes are content space (pre-scroll); the
/// painter shifts by scroll at draw. The smear plays for keyboard-driven moves (and
/// only when [`CaretConfig::animate`] is on); pointer moves and reflows snap.
///
/// ```text
///   settled ──keyboard move──▶ in flight ──ease each frame──▶ within 0.5px ──▶ settled
///     ▲                           │                                             │
///     └──── snap (off / pointer / reflow / scroll / requested / jump>cap) ◀──────┘
/// ```
pub(crate) struct CaretAnim {
    /// The rendered caret box, or `None` until the first update seeds it from the live
    /// target.
    pos: Option<CaretBox>,
    /// The geometry the last target was laid out under, to detect a reflow.
    key: Option<CaretGeomKey>,
    /// The logical cursor offset the last update saw, to tell a real caret move (offset
    /// moved) from a reflow or scroll (offset unchanged).
    last_cursor: Option<usize>,
    /// When the last decay step ran, or `None` while settled.
    last_tick: Option<Instant>,
    /// Whether the caret is still easing toward its target. Drives frame requests.
    in_flight: bool,
    /// Force the next update to snap (a focus, tab, or file-open transition).
    snap_next: bool,
}

impl CaretAnim {
    fn new() -> Self {
        Self {
            pos: None,
            key: None,
            last_cursor: None,
            last_tick: None,
            in_flight: false,
            snap_next: false,
        }
    }

    /// Advance the rendered caret one frame from the observed `frame`, at `now`. Any
    /// keyboard-driven move (the logical offset changed and it was not pointer-driven)
    /// eases each edge with frame-rate-independent exponential decay (the leading edge
    /// at `rate`, the trailing edge at `rate * spring`, so the box stretches along its
    /// path) and settles within half a pixel. Everything else snaps: animation off, a
    /// requested snap, the first frame, a geometry reflow, a pointer move, a reveal or
    /// scroll that shifts the target without moving the offset, or a jump beyond the
    /// configured cap.
    pub(crate) fn update(&mut self, frame: CaretFrame, config: &CaretConfig, now: Instant) {
        let CaretFrame {
            target,
            height,
            width,
            cursor,
            from_pointer,
            key,
        } = frame;
        let target_box = CaretBox::bar(target.0, target.1, width as f32, height);
        let reflowed = self.key != Some(key);
        let moved = self.last_cursor.is_some_and(|c| c != cursor);
        self.key = Some(key);
        self.last_cursor = Some(cursor);

        // Hard snap: no smear ever. Animation off, a requested snap (focus/tab/open),
        // or a geometry reflow (resize, DPI, column move).
        if !config.animate || self.snap_next || reflowed {
            self.snap_to(target_box);
            return;
        }
        // The first frame has no rendered box to ease from, so it seeds at the target.
        let Some(cur) = self.pos else {
            self.snap_to(target_box);
            return;
        };

        if self.in_flight {
            // Mid-smear. A pointer move cuts it short and snaps to where it pointed; a
            // fresh keyboard move just re-aims the destination; otherwise keep easing
            // toward the target (which a reveal reflow may have nudged).
            if moved && from_pointer {
                self.snap_to(target_box);
            } else {
                self.ease(cur, target_box, config, now);
            }
            return;
        }

        // Settled. A keyboard-driven move within the jump cap starts a smear; a
        // pointer move, a reveal or scroll (offset unchanged), and an over-cap jump
        // snap.
        let keyboard_move = moved && !from_pointer;
        let within_cap =
            caret_distance((cur.left, cur.top), target) <= config.max_jump_lines * height;
        if keyboard_move && within_cap {
            self.ease(cur, target_box, config, now);
        } else {
            self.snap_to(target_box);
        }
    }

    /// Jump to `target` and settle: no smear, flight and timing cleared.
    fn snap_to(&mut self, target: CaretBox) {
        self.pos = Some(target);
        self.in_flight = false;
        self.last_tick = None;
        self.snap_next = false;
    }

    /// Ease one step from `cur` toward `target`. The first step after a settle uses a
    /// nominal frame time; steps already in flight use the real elapsed gap (capped).
    /// This starts the smear from the caret even after a long idle, rather than
    /// spending a full capped step. Settles exactly within half a pixel.
    fn ease(&mut self, cur: CaretBox, target: CaretBox, config: &CaretConfig, now: Instant) {
        if cur == target {
            self.snap_to(target);
            return;
        }
        let dt = if self.in_flight {
            self.last_tick
                .map_or(CARET_DT_CAP, |t| now.saturating_duration_since(t))
                .min(CARET_DT_CAP)
        } else {
            CARET_FIRST_STEP
        };
        self.in_flight = true;
        self.last_tick = Some(now);
        let secs = dt.as_secs_f32();
        // The leading edge decays at `rate`, the trailing edge at `rate * spring` (the
        // stretch). The vertical axis runs faster so a line change drops in quickly.
        let axis = |rate: f32| AxisEase {
            lead: 1.0 - (-rate * secs).exp(),
            trail: 1.0 - (-rate * config.spring * secs).exp(),
        };
        let next = cur.ease_toward(
            target,
            axis(config.rate),
            axis(config.rate * CARET_VERTICAL_BOOST),
        );
        if next.max_edge_gap(target) < CARET_SETTLE_PX {
            self.snap_to(target);
        } else {
            self.pos = Some(next);
        }
    }

    /// Mark the next update to snap to its live target, and clear flight and timing
    /// now so a hidden, off-window, or unfocused caret cannot keep scheduling
    /// retries. Cheaper than computing layout geometry at the transition call site.
    pub(crate) fn request_snap(&mut self) {
        self.snap_next = true;
        self.in_flight = false;
        self.last_tick = None;
    }

    /// Whether the caret is still easing toward its target.
    pub(crate) fn in_flight(&self) -> bool {
        self.in_flight
    }

    /// When the loop should next tick this caret while it eases, so a quantized frame
    /// that presented nothing still gets a follow-up. `None` once settled.
    pub(crate) fn retry_at(&self) -> Option<Instant> {
        self.in_flight
            .then_some(self.last_tick)
            .flatten()
            .map(|t| t + CARET_RETRY)
    }

    /// The content-space rectangle to draw this frame: the current caret box, outward-
    /// rounded to integer pixels. At rest it is exactly the caret bar; in flight it is
    /// the stretched smear. Pre-scroll; the painter shifts it by scroll at draw.
    pub(crate) fn draw_rect(&self) -> Rect {
        self.pos.map_or(
            Rect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            },
            CaretBox::to_rect,
        )
    }
}

/// The inputs the laid-out geometry depends on, used to memoize it: content
/// version, surface width, body font size, the display scale (as its 120ths
/// factor, so a DPI change reflows even at an unchanged column width and body
/// size), the active range's logical line span (a heading or fence reveal depends
/// only on which lines the range touches, not the exact byte offsets), whether
/// each active end reaches a bullet/task marker (the one reveal that turns on the
/// column, not just the line, so it rides the key on its own), the selected /
/// raw-pinned image (by line-start offset), whether a drag is in progress (which
/// holds image sources and list markers collapsed), and the fold revision (folding
/// removes lines from the build). A scroll, idle redraw, or cursor move within one
/// line that does not cross a marker boundary reuses the cached layout.
type LayoutKey = (
    u64,
    i32,
    i32,
    TextSizes,
    u32,
    usize,
    usize,
    ((bool, bool), (bool, bool)),
    Option<usize>,
    Option<usize>,
    bool,
    u64,
);

/// The inputs the line-metrics index depends on: content version, the text's left edge
/// and wrap width, the text's sizes, and the display scale (its 120ths factor). Reveal and
/// scroll leave these unchanged, so a cursor move or a scroll reuses the index and
/// only the visible window rebuilds.
type IndexKey = (u64, i32, i32, TextSizes, u32);

/// Cap on worker threads for a parallel index build. Bounds the transient memory
/// of the per-worker font sets (each worker opens its own FreeType faces).
const INDEX_MAX_THREADS: usize = 16;
/// Lines of work to justify one extra worker's font open. Below one worker's
/// worth the build stays sequential; a huge document scales up to the cap.
const LINES_PER_WORKER: usize = 50_000;

/// Which region holds keyboard focus. Editing keys go to the focused editor;
/// the file tree takes navigation keys when it is focused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Focus {
    Tree,
    /// Content pane 0 (left/A) or 1 (right/B).
    Editor(usize),
}

/// Width of the grab bar between two columns: a few pixels of hit zone, with a
/// thin divider line drawn down its middle.
pub(crate) const SPLITTER: i32 = 6;

/// The visible divider inside a splitter's grab bar: one device pixel down its
/// middle, spanning the bar's height. The rest of the bar is hit zone.
pub(crate) fn divider_line(splitter: Rect, scale: Scale) -> Rect {
    let w = scale.px(1).max(1);
    Rect {
        x: splitter.x + (splitter.w - w) / 2,
        w,
        ..splitter
    }
}

/// The adjustable column layout. The sidebar has a logical pixel width; the two
/// content panes split the remaining width by a ratio. Splitters drag these
/// values. `tree_width` is logical (the persisted, scale-free unit); [`Self::columns`]
/// scales it to device pixels.
pub(crate) struct PaneLayout {
    pub(crate) tree_width: i32,
    /// Pane A's share of the content area (right of the tree), clamped 0.1..0.9.
    pub(crate) split_ratio: f32,
    pub(crate) tree_visible: bool,
    pub(crate) second_open: bool,
}

/// The pixel rectangles the columns and their splitter bars occupy, derived
/// from the window size and the [`PaneLayout`]. A hidden column is `None`. The
/// sidebar starts below the header and the panes below the top bar, whose
/// `tab_strips` span the same x as the panes beneath them, so a pane's tabs sit
/// above it.
pub(crate) struct Columns {
    /// The vault rail, the outermost column and the only full-height one: the header
    /// runs beside it, not over it, so it is never `None` and never covered.
    pub(crate) rail: Rect,
    /// The rail's chip region: the rail below the header's height, so the chips line
    /// up with the tree rows.
    pub(crate) rail_chips: Rect,
    /// The line along the window's top, from the rail's right edge to the window's.
    pub(crate) header: Rect,
    /// The top bar, which holds the tab strips: below the header, from the sidebar's
    /// right edge to the window's. Empty (`h == 0`) when no bar is reserved.
    pub(crate) bar: Rect,
    pub(crate) tree: Option<Rect>,
    /// Editor A is always present; editor B only when `second_open`.
    pub(crate) editors: [Option<Rect>; 2],
    /// Grab bars: `[0]` between tree and A, `[1]` between A and B.
    pub(crate) splitters: [Option<Rect>; 2],
    /// Each pane's tab-strip region of the top bar, spanning that editor column.
    pub(crate) tab_strips: [Option<Rect>; 2],
}

impl PaneLayout {
    /// How many content panes are on screen: A, and B while it is open.
    pub(crate) fn shown(&self) -> usize {
        if self.second_open { 2 } else { 1 }
    }

    /// Lay the columns out across the device `width`×`height` at display `scale`,
    /// below a header `header_h` high and a top bar `bar_h` high. The logical sidebar
    /// width and splitter thickness are scaled to device pixels here, so the persisted
    /// layout stays scale-free. Editor A always takes what is left after an optional sidebar
    /// and an optional second pane; each column runs to the window's bottom, so content
    /// stays in its column by construction (no clip). The bar's tab-strip regions
    /// mirror the panes' x-spans, so a pane's tabs sit directly above it.
    ///
    /// The vault rail is fixed width, always shown, and full height, so the header
    /// starts at its right edge and everything else follows from there. Its chips sit
    /// in `rail_chips`, the rail below the header, so they start where the tree does.
    ///
    /// ```text
    ///   0    rail                                        width
    ///   ├─────┼────────────────────────────────────────────┤
    ///   │     │                  header                    │  h = header_h
    ///   │rail ├─────────────┬───┬───────────┬───┬──────────┤
    ///   │chips│             │   │  strip A  │   │ strip B  │  ← bar (h = bar_h)
    ///   │     │    tree     │   ├───────────┤   ├──────────┤
    ///   │     │             │ s │ editor A  │ s │ editor B │
    ///   └─────┴─────────────┴───┴───────────┴───┴──────────┘
    /// ```
    /// When `solo` is `Some(i)`, editor `i` takes over the whole content area: the
    /// sidebar and the other pane are hidden and no splitters are drawn, so a diff
    /// review gets the full width to read across. Everything else (the rail, that pane's
    /// tab strip) stays. `None` is the ordinary layout below.
    pub(crate) fn columns(
        &self,
        width: i32,
        height: i32,
        header_h: i32,
        bar_h: i32,
        scale: Scale,
        solo: Option<usize>,
    ) -> Columns {
        let splitter = scale.px(SPLITTER);
        let tree_width = scale.px(self.tree_width);
        // The panes start below both lines, the sidebar and the chips below the header.
        let pane_top = header_h + bar_h;
        let body = (height - pane_top).max(0);
        let below_header = (height - header_h).max(0);
        // Never wider than the window, so a window squeezed narrower than the rail
        // leaves the columns beside it empty rather than negative.
        let rail = Rect {
            x: 0,
            y: 0,
            w: scale.px(RAIL_W).min(width.max(0)),
            h: height,
        };
        let rail_chips = Rect {
            y: header_h,
            h: below_header,
            ..rail
        };
        let header = Rect {
            x: rail.w,
            y: 0,
            w: (width - rail.w).max(0),
            h: header_h,
        };
        let bar_x = if self.tree_visible {
            rail.w + tree_width
        } else {
            rail.w
        };
        let bar = Rect {
            x: bar_x,
            y: header_h,
            w: (width - bar_x).max(0),
            h: bar_h,
        };
        if let Some(i) = solo.filter(|&i| i < 2) {
            // A soloed pane takes the whole content area beside the sidebar: the other
            // pane and the pane splitter fall away, but the file tree stays (it is kept
            // visible during a diff review), so the pane spans from the tree's right edge
            // to the window's.
            let mut x = rail.w;
            let mut tree = None;
            let mut splitters = [None, None];
            if self.tree_visible {
                tree = Some(Rect {
                    x,
                    y: header_h,
                    w: tree_width,
                    h: below_header,
                });
                x += tree_width;
                splitters[0] = Some(Rect {
                    x,
                    y: pane_top,
                    w: splitter,
                    h: body,
                });
                x += splitter;
            }
            let editor = Rect {
                x,
                y: pane_top,
                w: (width - x).max(0),
                h: body,
            };
            // The tab strip reaches left across the tree splitter's grab margin so its
            // first tab sits flush against the divider, matching the ordinary layout.
            let strip_x = splitters[0].map_or(x, |s| {
                let line = divider_line(s, scale);
                line.x + line.w
            });
            let strip = Rect {
                x: strip_x,
                y: bar.y,
                w: (width - strip_x).max(0),
                h: bar_h,
            };
            let mut editors = [None, None];
            let mut tab_strips = [None, None];
            editors[i] = Some(editor);
            tab_strips[i] = Some(strip);
            return Columns {
                rail,
                rail_chips,
                header,
                bar,
                tree,
                editors,
                splitters,
                tab_strips,
            };
        }
        let mut x = rail.w;
        let mut tree = None;
        let mut splitters = [None, None];
        if self.tree_visible {
            tree = Some(Rect {
                x,
                y: header_h,
                w: tree_width,
                h: below_header,
            });
            x += tree_width;
            splitters[0] = Some(Rect {
                x,
                y: pane_top,
                w: splitter,
                h: body,
            });
            x += splitter;
        }
        let mut editors = [None, None];
        if self.second_open {
            let content = (width - x - splitter).max(0);
            let a_w = ((content as f32 * self.split_ratio) as i32).clamp(0, content);
            editors[0] = Some(Rect {
                x,
                y: pane_top,
                w: a_w,
                h: body,
            });
            x += a_w;
            splitters[1] = Some(Rect {
                x,
                y: pane_top,
                w: splitter,
                h: body,
            });
            x += splitter;
            editors[1] = Some(Rect {
                x,
                y: pane_top,
                w: (width - x).max(0),
                h: body,
            });
        } else {
            editors[0] = Some(Rect {
                x,
                y: pane_top,
                w: (width - x).max(0),
                h: body,
            });
        }
        // Each pane's tab strip takes its column's x-span at the top strip's height,
        // reaching left across the splitter's grab margin so the first tab sits flush
        // against the divider line that continues up through the bar.
        let strip = |col: Option<Rect>, left: Option<Rect>| {
            col.map(|c| {
                let x = left.map_or(c.x, |s| {
                    let line = divider_line(s, scale);
                    line.x + line.w
                });
                Rect {
                    x,
                    y: bar.y,
                    w: c.w + (c.x - x),
                    h: bar_h,
                }
            })
        };
        let tab_strips = [
            strip(editors[0], splitters[0]),
            strip(editors[1], splitters[1]),
        ];
        Columns {
            rail,
            rail_chips,
            header,
            bar,
            tree,
            editors,
            splitters,
            tab_strips,
        }
    }
}

/// What a window position lands on, for routing pointer events to the right
/// region. The vault rail is checked first, being full height, then the header and
/// the top bar, then splitters (they sit in the gaps between columns).
#[derive(PartialEq)]
pub(crate) enum Hit {
    /// A row of the open palette, by its position in the palette's matches: go there.
    PaletteRow(usize),
    /// The open palette's panel, off its rows: the press belongs to the field, so it
    /// consumes the click and leaves the palette up.
    Palette,
    /// Anywhere outside the open palette: the press puts it away and goes no further,
    /// the way a press off the context menu dismisses that.
    PaletteOutside,
    /// An item of the open context menu: run it.
    MenuItem(usize),
    /// Anywhere else while a context menu is open: the press dismisses the menu and
    /// goes no further, the way a pop-up's grab swallows the click that closes it.
    Menu,
    /// Anywhere while a picture is open over the whole window: the press puts it away
    /// and goes no further.
    ImageView,
    /// The rail's chip for vault `i`: switch the window to it.
    Vault(usize),
    /// The rest of the vault rail; consumes the click, so a miss between chips does
    /// not fall through to the column beside it.
    Rail,
    /// A button of the header.
    Header(HeaderPart),
    /// A slider of the open settings panel: take hold of it.
    Slider(Slider),
    /// The rest of the settings panel, which consumes the press.
    Settings,
    /// Anywhere outside the open settings panel: the press puts it away and goes no
    /// further.
    SettingsOutside,
    Splitter(usize),
    /// A row of the sidebar's file tree, carrying the rows' viewport (the column
    /// above any footer), which is what a row index and the scroll clamp measure
    /// against.
    Tree(Rect),
    /// The sidebar footer; consumes the click so it cannot fall through to a tree row
    /// scrolled beneath the strip.
    TreeFooter,
    Editor(usize, Rect),
    /// A tab in pane `group`'s strip: switch to it.
    Tab(usize, usize),
    /// The close box of a tab in pane `group`'s strip: close it.
    TabClose(usize, usize),
    /// The new-tab (+) button at the end of pane `group`'s strip: open a blank tab.
    NewTab(usize),
    /// Empty area of pane `group`'s tab strip; consumes the click by focusing the
    /// pane without acting on a tab.
    TabStrip(usize),
    None,
}

/// A live pointer drag-selection: what the press took hold of, and how a sweep
/// from there grows the selection.
#[derive(Clone, Copy)]
struct DragSelect {
    /// The byte range the press took as a unit: the caret for a plain click, the
    /// word or line for a double/triple-click, the whole line for a press on a
    /// rendered horizontal rule or picture. A sweep grows out of this range and
    /// never cuts into it, so a jitter during the click cannot break the press's
    /// own selection apart.
    anchor: (usize, usize),
    /// The unit the sweep extends by, from the press that started it.
    grain: DragGrain,
    /// The caret's place on the picture the press selected, if it landed on one
    /// (its line's start or end). The picture stays selected while the pointer
    /// stays within the anchor and gives way to a text selection once the sweep
    /// leaves the image's line.
    image: Option<usize>,
}

/// The side of a selected picture the caret holds, which decides where typing
/// goes: Above is the picture line's start, Below its end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PictureSide {
    Above,
    Below,
}

/// The four delete keys: Backspace and Delete, by grapheme or by word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DeleteKey {
    Back,
    Forward,
    WordBack,
    WordForward,
}

impl DragSelect {
    /// A drag over text: no picture is selected under it.
    fn text(anchor: (usize, usize), grain: DragGrain) -> Self {
        Self {
            anchor,
            grain,
            image: None,
        }
    }

    /// A drag off the picture on the logical line start..end, with the caret at
    /// image on it.
    fn image(image: usize, (start, end): (usize, usize)) -> Self {
        Self {
            anchor: (start, end),
            grain: DragGrain::Char,
            image: Some(image),
        }
    }

    /// Whether `offset` is still within what the press took hold of.
    fn holds(&self, offset: usize) -> bool {
        (self.anchor.0..=self.anchor.1).contains(&offset)
    }
}

/// One content pane: an independent editor over its own buffer, carrying its own
/// file, inline images, memoized layout, scroll, find bar, and the drag/selection
/// transients a click-drag needs. Two of these live on the app's State.
/// How a document's file on disk has diverged from the buffer, once the editor
/// notices a change made outside it that it cannot silently absorb. `None` while
/// the buffer and the file agree (or the buffer was cleanly reloaded).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DiskConflict {
    /// The file changed on disk while the buffer held unsaved edits. Reloading
    /// would lose those edits and saving would clobber the other writer, so the
    /// choice is the user's.
    Changed,
    /// The file the buffer tracks was deleted or moved away on disk.
    Deleted,
}

/// Why a document's text cannot be let go on a save alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AtRisk {
    /// A tab with no file holds text.
    Scratch,
    /// The file changed on disk while the buffer held edits.
    Changed,
    /// The file is gone, and only a save the user asks for makes it again.
    Deleted,
    /// The last save of the edits failed, for this reason.
    SaveFailed(String),
    /// A save is wanted or in flight while the window waits to quit.
    Saving,
}

/// What a press landed on in a picture's neighborhood, for a caller that has to
/// treat the picture and its raw-source button differently.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ImagePress {
    /// Neither: the press is the text's to deal with. In the space around a
    /// picture that puts the caret on the picture, selecting it.
    Missed,
    /// The corner button that pins the picture's raw source open. Toggled.
    Button,
    /// The picture itself. Selected, with a drag anchored on its line.
    Picture,
}

/// What a save run inline came to, for the tests that save a document and look at
/// the answer.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Saved {
    /// The buffer is on disk now.
    Written,
    /// Nothing to write: the buffer has not changed since it was last saved.
    Unchanged,
    /// The buffer has no file to write to (a blank tab), so it stays put.
    NoPath,
    /// The file changed on disk since the buffer last agreed with it, so it was
    /// left alone and a conflict was raised for the user.
    Conflict,
}

/// Where a document's text stands. A document that is not Ready has an empty buffer
/// that takes no edits, and is never saved.
#[derive(Debug)]
pub(crate) enum LoadState {
    Ready,
    /// The text is to be read.
    Wanted {
        view: SavedView,
    },
    Loading {
        ticket: u32,
        view: SavedView,
    },
    /// The read failed, and the tab says why. It closes normally, and the note loads
    /// if its file can be read later.
    Failed {
        message: String,
        view: SavedView,
    },
    /// A link, or a step back or forward, led to a note that does not exist. The tab
    /// says so and offers to make it, and the note loads if its file turns up.
    Missing {
        view: SavedView,
    },
}

/// A place in a document: its caret, scroll and folds. One that has not loaded yet
/// goes there when its text arrives, and the session keeps it meanwhile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SavedView {
    /// A byte offset, clamped into the text when it arrives. None parks the caret
    /// past the frontmatter at the top.
    pub cursor: Option<usize>,
    pub scroll_y: i32,
    pub folds: Vec<u32>,
}

/// A document's save: the one in flight, and whether another is wanted. A want
/// while one is in flight captures nothing; the next save is cut from the buffer
/// as it is when the answer arrives.
#[derive(Debug, Default)]
struct SaveState {
    in_flight: Option<SaveTicket>,
    wanted: Option<SaveWant>,
}

/// Who wants a save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveWant {
    /// The editor, on its own. It leaves a file that is gone alone.
    Auto,
    /// The user. A file that is gone is made again.
    Asked,
}

/// A save in flight: its ticket, the buffer version its text was cut at, and who
/// wanted it.
#[derive(Clone, Copy, Debug)]
struct SaveTicket {
    ticket: u32,
    version: u64,
    want: SaveWant,
}

/// A document's check against its file: the one in flight, and whether another is
/// wanted. No check is sent while a save of the document is in flight.
#[derive(Debug, Default)]
struct CheckState {
    in_flight: Option<CheckTicket>,
    wanted: bool,
}

/// A check in flight: the identity it was asked against and the buffer version it
/// was asked at. Its answer is judged against the document as it is on arrival.
#[derive(Clone, Copy, Debug)]
struct CheckTicket {
    ticket: u32,
    known: Option<DiskSnapshot>,
    version: u64,
}

/// A move made outside the editor that would carry the document from from to to,
/// waiting for the lane's identity check (ticket set once sent). The document's
/// saves and checks wait for its answer, so none of them goes to the old path.
#[derive(Debug)]
struct Follow {
    from: PathBuf,
    to: PathBuf,
    ticket: Option<u32>,
}

/// A reload the user asked for: wanted, or in flight. The buffer version it was asked
/// at decides on arrival whether the text replaces the buffer.
#[derive(Clone, Copy, Debug)]
struct Reload {
    ticket: Option<u32>,
    version: u64,
}

/// What a document has asked of the file lane, and what is in flight.
#[derive(Debug)]
struct FileWork {
    load: LoadState,
    /// The tab was opened by a link or by going back to its note, so a read that
    /// finds no file leaves it Missing. Any other tab with no file is a new note,
    /// empty until it is saved.
    expects_file: bool,
    save: SaveState,
    check: CheckState,
    follow: Option<Follow>,
    reload: Option<Reload>,
    /// The file desk's vault generation the document's tab left, if it ever did.
    /// Its requests carry it from then on.
    left_under: Option<u64>,
    next_ticket: u32,
}

impl FileWork {
    /// A ticket no request of this document has carried.
    fn next(&mut self) -> u32 {
        self.next_ticket = self.next_ticket.wrapping_add(1);
        self.next_ticket
    }
}

impl Default for FileWork {
    fn default() -> Self {
        Self {
            load: LoadState::Ready,
            expects_file: false,
            save: SaveState::default(),
            check: CheckState::default(),
            follow: None,
            reload: None,
            left_under: None,
            next_ticket: 0,
        }
    }
}

/// What closing a tab came to.
pub(crate) enum Closing {
    /// The tab is gone, with nothing left to write.
    Closed,
    /// The tab is gone and its document leaves with a save wanted or in flight, to
    /// be held until the save answers.
    Departs(Box<EditorPane>),
    /// The tab stays: its text is at risk, and the user is asked first.
    Ask(Item),
    /// The tab stays, as the answer to a question asked.
    Kept,
}

/// A process-unique handle to one open document, stamped by its [`PaneGroup`] when the
/// tab is created and kept as the tab moves, reorders, or crosses the split. A view
/// that is not itself the document (a diff tab) names its source this way, so an
/// accept finds the right buffer wherever its tab now sits, or learns it was closed.
/// The two panes mint from distinct residues (see [`PaneGroup::mint_id`]) so their
/// ids never collide.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct DocId(u64);

impl DocId {
    /// A document not yet owned by a pane: a freshly built [`EditorPane`] before it
    /// is stamped, and the never-drawn placeholder. A diff view never targets one, so
    /// it reads as a safe non-match.
    const UNSTAMPED: DocId = DocId(u64::MAX);

    /// A fixed id for a test that builds a view in isolation, without a pane to mint one.
    #[cfg(test)]
    pub(crate) fn from_raw(n: u64) -> DocId {
        DocId(n)
    }
}

pub(crate) struct EditorPane {
    /// This document's stable identity, stamped by the [`PaneGroup`] that opens it so
    /// a diff view can name the buffer it applies back to. [`DocId::UNSTAMPED`] until a
    /// pane takes ownership.
    pub(crate) id: DocId,
    pub(crate) text: TextBuffer,
    pub(crate) path: Option<PathBuf>,
    pub(crate) format: FileFormat,
    /// The file's on-disk identity the last time the buffer and the file agreed
    /// (at open, after a save, or after a reload), against which an external
    /// change is measured. `None` for a buffer whose file does not exist yet.
    pub(crate) disk: Option<DiskSnapshot>,
    /// Whether the path has held a file: one was read or written there, or a saved
    /// session had it open. Tells a file that is gone from one not made yet.
    had_file: bool,
    /// An unresolved external change awaiting the user's decision; drawn as a
    /// banner over the pane. `None` when the buffer and the file are in sync.
    pub(crate) conflict: Option<DiskConflict>,
    /// The identity the file had when a Changed conflict was raised. Keeping the
    /// buffer's version adopts it, so the next save writes over what the user saw.
    conflict_disk: Option<DiskSnapshot>,
    /// Why the last save failed. A save that does not fail clears it.
    save_error: Option<String>,
    work: FileWork,
    pub(crate) images: ImageStore,
    pub(crate) raw_image: Option<usize>,
    pub(crate) find: FindState,
    pub(crate) scroll_y: i32,
    pub(crate) content_height: i32,
    pub(crate) line_index: Option<LineIndex>,
    pub(crate) index_key: Option<IndexKey>,
    /// The text version the picture keys were last looked up at. A picture's
    /// arrival measures the note again without a new look, so an arrival that
    /// evicts another picture cannot set off a decode of that one.
    scanned: Option<u64>,
    /// The first and last line of the viewport when the store was last told
    /// which pictures it shows, None once the note is measured again. A picture
    /// that arrives without moving the note leaves it.
    shown_lines: Option<(usize, usize)>,
    /// The rope the current index was built from, so an edit can be re-measured
    /// incrementally by diffing against it. An `Rc` clone, so keeping it is free.
    pub(crate) prev_rope: Option<Rope>,
    pub(crate) layout_cache: Option<Layout>,
    pub(crate) layout_key: Option<LayoutKey>,
    /// The logical-line range `[start, end)` the cached window covers, so a caller
    /// can tell whether an offset (the cursor, a click) falls inside it.
    pub(crate) layout_band: (usize, usize),
    /// The headings this document has folded, persisted with the tab.
    pub(crate) folds: Folds,
    /// What those folds hide, resolved against the current index. Rebuilt by
    /// [`Self::ensure_index`] whenever `fold_map_key` goes stale.
    fold_map: FoldMap,
    /// The content version and fold revision `fold_map` was resolved at.
    fold_map_key: Option<(u64, u64)>,
    pub(crate) goal_x: Option<f32>,
    /// The live pointer drag-selection, or `None` when no drag is in flight.
    drag: Option<DragSelect>,
    pub(crate) clicks: ClickChain,
    /// Drag auto-scroll step: pixels per tick (negative up, positive down), 0 when
    /// disarmed. Armed while a selection drag holds the pointer in a column's edge
    /// zone; see [`Self::update_autoscroll`] and [`Self::autoscroll_due`].
    pub(crate) autoscroll: i32,
    /// When the next auto-scroll tick is due; `None` while disarmed.
    pub(crate) autoscroll_at: Option<Instant>,
    /// The smooth-caret animation for this document: the rendered caret easing
    /// toward the cursor's live position. Inert unless the config enables it.
    caret_anim: CaretAnim,
    /// Pooled inline-markup scratch for [`Self::link_under_pointer`], so hit-testing
    /// a hovered line's links reuses its buffers instead of reallocating per event.
    link_scratch: markdown::InlineScratch,
    /// The display scale and the device-pixel body font size this pane lays out at,
    /// set by the app's State and refreshed on a DPI change. At [`Scale::ONE`] the body is
    /// [`FONT_SIZE`] and every geometry constant is its authored value.
    scale: Scale,
    sizes: TextSizes,
    /// The padding on each side of the text, in logical pixels.
    padding: i32,
    /// The logical line the view started in, and how far down it as a part of its
    /// height, when the text's size or padding last changed. The next index puts the
    /// view back there.
    held_place: Option<(usize, f32)>,
    /// The buffer version the autosave last looked at, for [`Self::poll_edited`].
    autosave_seen: u64,
    /// A caret placed before the text arrived is brought into view, the folds over
    /// it opened, at the first layout once the text is here.
    reveal_caret: bool,
    /// The folds over the caret are opened at the next layout with the text here. A
    /// step puts the caret where it was left and a read replaces the text around it,
    /// so either can leave it in a folded section.
    uncover_caret: bool,
    /// The heading a followed link names, gone to at the first layout with the text
    /// here, since the layout's index is what knows the headings.
    wanted_heading: Option<String>,
}

impl EditorPane {
    /// An empty, file-less pane (blank buffer, no images).
    pub(crate) fn empty() -> Self {
        Self {
            id: DocId::UNSTAMPED,
            text: TextBuffer::new(),
            path: None,
            format: FileFormat::default(),
            disk: None,
            had_file: false,
            conflict: None,
            conflict_disk: None,
            save_error: None,
            work: FileWork::default(),
            images: ImageStore::new(None),
            raw_image: None,
            find: FindState::new(),
            scroll_y: 0,
            content_height: 0,
            line_index: None,
            index_key: None,
            scanned: None,
            shown_lines: None,
            prev_rope: None,
            layout_cache: None,
            layout_key: None,
            layout_band: (0, 0),
            folds: Folds::default(),
            fold_map: FoldMap::default(),
            fold_map_key: None,
            goal_x: None,
            drag: None,
            clicks: ClickChain::new(),
            autoscroll: 0,
            autoscroll_at: None,
            caret_anim: CaretAnim::new(),
            link_scratch: markdown::InlineScratch::default(),
            scale: Scale::ONE,
            sizes: FONT_SIZE.into(),
            padding: MARGIN,
            held_place: None,
            autosave_seen: 0,
            reveal_caret: false,
            uncover_caret: false,
            wanted_heading: None,
        }
    }

    /// Adopt a new display scale and device-pixel text sizes, so the next layout
    /// re-measures at them. The memoization keys carry both, so simply setting them
    /// invalidates the cached index and window.
    pub(crate) fn set_scale(&mut self, scale: Scale, sizes: impl Into<TextSizes>) {
        let sizes = sizes.into();
        if scale == self.scale && sizes != self.sizes {
            self.hold_place();
        }
        if (scale, sizes) != (self.scale, self.sizes) {
            self.goal_x = None;
        }
        self.scale = scale;
        self.sizes = sizes;
    }

    /// Set the padding on each side of the text, in logical pixels.
    pub(crate) fn set_padding(&mut self, padding: i32) {
        if padding != self.padding {
            self.hold_place();
            self.goal_x = None;
        }
        self.padding = padding;
    }

    /// Remember where in the text the view starts, before its lines change height. A
    /// view that shows the space above the first line stays where it is.
    fn hold_place(&mut self) {
        let y = self.scroll_y - self.top_margin();
        let Some(index) = self.line_index.as_ref().filter(|_| y > 0) else {
            return;
        };
        if self.held_place.is_none() {
            let adjust = self.adjust();
            let line = index.line_at_y(y, adjust);
            let top = index.logical_top(line, adjust);
            let height = index.logical_top(line + 1, adjust) - top;
            self.held_place = Some((line, (y - top) as f32 / height.max(1) as f32));
        }
    }

    /// Where the text stands in the column `rect`: its left edge and the width it wraps
    /// in. The padding takes no more than a quarter of the column on either side, so a
    /// narrow pane keeps half its width for text.
    pub(crate) fn text_column(&self, rect: Rect) -> (i32, i32) {
        let most = (rect.w / 4).max(self.scale.px(MARGIN));
        let pad = self.scale.px(self.padding).min(most);
        (rect.x + pad, rect.w - 2 * pad)
    }

    /// The space above the first line and below the last: as much as beside the text, up
    /// to the built-in padding. It changes only with the text's left edge, so the layout
    /// keys that hold the edge cover it.
    fn top_margin(&self) -> i32 {
        self.scale.px(self.padding.min(MARGIN))
    }

    /// Point this pane's image store at the vault root, so a wikilink embed resolves
    /// against the vault and its attachment folders as well as the note's own
    /// directory. Under a new root the next layout looks each picture up again.
    pub(crate) fn set_vault_root(&mut self, root: Option<&Path>) {
        if self.images.set_vault(root.map(Path::to_path_buf)) {
            self.index_key = None;
            self.layout_key = None;
        }
        self.scanned = None;
    }

    /// A document for the note at path whose text is still to be read, resolving
    /// inline images against its folder. Nothing touches the disk here: the tab
    /// shows at once, and view applies when the text arrives.
    pub(crate) fn pending(path: &Path, view: SavedView) -> Self {
        let image_dir = path.parent().map(Path::to_path_buf);
        Self {
            text: TextBuffer::locked(),
            path: Some(path.to_path_buf()),
            images: ImageStore::new(image_dir),
            work: FileWork {
                load: LoadState::Wanted { view },
                ..FileWork::default()
            },
            ..Self::empty()
        }
    }

    /// Move a caret sitting in the frontmatter block down to the note's first
    /// content line, so opening a note shows the note. The block hides while the
    /// caret is outside it, and a caret at the document start (a fresh open, or a
    /// session that saved one there) would be inside and hold it open.
    ///
    /// Every caret inside the block parks, not just one at the start: a saved caret
    /// is not a deliberate gesture the way a fold is, and a note that always reopens
    /// on its content beats one that sometimes reopens on its metadata.
    ///
    /// A document that is nothing but frontmatter has no content line to park on, so
    /// the caret stays inside and the block shows: there is nothing else to see.
    fn park_past_frontmatter(&mut self) {
        let rope = self.text.rope();
        let Some(end) = frontmatter::extent(rope) else {
            return;
        };
        if rope.byte_to_line(self.text.cursor()) >= end {
            return;
        }
        let target = rope.line_to_byte(end);
        self.text.set_cursor(target, false);
    }

    /// Whether the buffer changed since this was last asked, latching the version it
    /// reports on. The autosave's idle window re-arms on this rather than on each
    /// edit's own call site: it watches the buffer itself, so a typed character, a
    /// paste, a replace-all, and a table edit all count without every one of them
    /// having to remember to say so.
    pub(crate) fn poll_edited(&mut self) -> bool {
        let version = self.text.version();
        let edited = version != self.autosave_seen;
        self.autosave_seen = version;
        edited
    }

    /// Have the next pass time the idle window again, as an edit does, for edits held
    /// while the file was gone.
    fn resume_autosave(&mut self) {
        self.autosave_seen = u64::MAX;
    }

    /// Whether the document's text is here and takes edits.
    pub(crate) fn is_ready(&self) -> bool {
        matches!(self.work.load, LoadState::Ready)
    }

    /// Why the text could not be read, for a tab whose load failed.
    pub(crate) fn load_error(&self) -> Option<&str> {
        match &self.work.load {
            LoadState::Failed { message, .. } => Some(message),
            _ => None,
        }
    }

    /// The path a link led to and no file is at, for a tab that says so.
    pub(crate) fn missing_path(&self) -> Option<&Path> {
        match self.work.load {
            LoadState::Missing { .. } => self.path.as_deref(),
            _ => None,
        }
    }

    /// Make the missing note, for a press at point at on the button offering it: the
    /// buffer takes edits, and a save writes the file and the folders over it. The
    /// rest of the click that followed the link makes nothing. Returns whether the
    /// note is being made.
    pub(crate) fn press_create(&mut self, at: (f32, f32), now: Instant) -> bool {
        if self.missing_path().is_none() || self.clicks.absorbs(at.0, at.1, now) {
            return false;
        }
        self.work.load = LoadState::Ready;
        self.wanted_heading = None;
        self.text.reload(String::new());
        self.text.mark_unsaved();
        self.save_on_request();
        true
    }

    /// The corner of rect the text starts from.
    pub(crate) fn body_corner(&self, rect: Rect) -> (i32, i32) {
        (self.text_column(rect).0, rect.y + self.top_margin())
    }

    /// The place a document that has not loaded keeps for its text.
    fn pending_view(&self) -> Option<&SavedView> {
        match &self.work.load {
            LoadState::Ready => None,
            LoadState::Wanted { view }
            | LoadState::Loading { view, .. }
            | LoadState::Failed { view, .. }
            | LoadState::Missing { view } => Some(view),
        }
    }

    /// Put the caret at offset, now or when the text arrives. One placed ahead of
    /// its text is brought into view when the text is laid out, wherever the tab
    /// was scrolled and folded when it was last open.
    pub(crate) fn place_cursor(&mut self, offset: usize) {
        self.wanted_heading = None;
        match &mut self.work.load {
            LoadState::Ready => self.text.set_cursor(offset, false),
            LoadState::Wanted { view }
            | LoadState::Loading { view, .. }
            | LoadState::Failed { view, .. }
            | LoadState::Missing { view } => {
                view.cursor = Some(offset);
                self.reveal_caret = true;
            }
        }
    }

    /// Copy where the document is into view, reusing its buffer. One whose text has
    /// not arrived is where it goes when it does.
    pub(crate) fn copy_view(&self, view: &mut SavedView) {
        view.folds.clear();
        match self.pending_view() {
            Some(pending) => {
                view.cursor = pending.cursor;
                view.scroll_y = pending.scroll_y;
                view.folds.extend_from_slice(&pending.folds);
            }
            None => {
                view.cursor = Some(self.text.cursor());
                view.scroll_y = self.scroll_y;
                view.folds
                    .extend(self.folds.lines().map(|line| line as u32));
            }
        }
    }

    /// Go back to view, now or when the text arrives. The next layout holds the
    /// scroll to the text there is.
    fn go_to_view(&mut self, view: &SavedView) {
        self.wanted_heading = None;
        self.reveal_caret = false;
        self.uncover_caret = true;
        self.request_caret_snap();
        match &mut self.work.load {
            LoadState::Ready => {
                // Setting the caret drops the selection, so one still where it was
                // is left alone.
                if let Some(cursor) = view.cursor.filter(|&at| at != self.text.cursor()) {
                    self.text.set_cursor(cursor, false);
                }
                self.scroll_y = view.scroll_y;
                self.folds
                    .restore(view.folds.iter().map(|&line| line as usize));
            }
            LoadState::Wanted { view: pending }
            | LoadState::Loading { view: pending, .. }
            | LoadState::Failed { view: pending, .. }
            | LoadState::Missing { view: pending } => pending.clone_from(view),
        }
    }

    /// A link or a step led to this tab, so a note that is not on disk says so. One
    /// the session brought back empty, with no file, is read again to find out.
    fn led_to(&mut self) {
        self.work.expects_file = true;
        let holds_nothing =
            self.conflict.is_none() && self.text.rope().len() == 0 && !self.text.is_modified();
        if holds_nothing && self.file_gone() {
            self.text.lock();
            self.work.load = LoadState::Wanted {
                view: SavedView::default(),
            };
        }
    }

    /// Whether a followed link's heading is still to be gone to.
    pub(crate) fn seeks_heading(&self) -> bool {
        self.wanted_heading.is_some()
    }

    /// Go to the heading a link calls name, now or when the text arrives. A note
    /// with no such heading stays where it is.
    pub(crate) fn go_to_heading(&mut self, name: String) {
        self.wanted_heading = Some(name);
    }

    /// Put the caret on the first heading called name, at the top of the view.
    fn land_on_heading(&mut self, fonts: &Fonts, rect: Rect, name: &str) {
        self.ensure_index(fonts, rect);
        let rope = self.text.rope();
        let Some(at) = self.line_index.as_ref().and_then(|index| {
            (0..index.len())
                .filter(|&line| index.heading_at(line).is_some())
                .map(|line| rope.line_content_range(line))
                .find(|&(start, end)| names_heading(name, &rope.slice(start..end).as_cow()))
                .map(|(start, _)| start)
        }) else {
            return;
        };
        self.text.set_cursor(at, false);
        self.request_caret_snap();
        self.open_folds_at_cursor(fonts, rect);
        // The folds just opened, and the frontmatter the caret left, change the height
        // the scroll is measured in.
        self.ensure_index(fonts, rect);
        let Some(window) = self.cursor_window(fonts, rect) else {
            return;
        };
        let (_, top, _) = window.caret(fonts, self.text.rope(), at);
        let above = self.scale.px(MARGIN);
        self.scroll_y = scroll::clamp(top - rect.y - above, self.content_height, rect.h);
    }

    /// Mark the document as gone from the tabs of the vault at generation vault.
    /// The first vault it left is the one its file belongs to, and is kept.
    pub(crate) fn leave_vault(&mut self, vault: u64) {
        self.work.left_under.get_or_insert(vault);
    }

    /// The vault generation the document's requests are made under: the one it
    /// left, or current while it has never left one.
    pub(crate) fn vault_tag(&self, current: u64) -> u64 {
        self.work.left_under.unwrap_or(current)
    }

    /// Whether a save of this document is on the lane.
    pub(crate) fn save_in_flight(&self) -> bool {
        self.work.save.in_flight.is_some()
    }

    /// Whether a save of the document is in flight, or wanted with something to
    /// write.
    pub(crate) fn saving(&self) -> bool {
        let save = &self.work.save;
        save.in_flight.is_some() || save.wanted.is_some_and(|want| self.would_write(want))
    }

    /// Whether a save wanted by want would write anything: the text is here, the
    /// document has a file, no Changed conflict waits on the user, and the buffer
    /// differs from what the disk holds once a save in flight lands.
    fn would_write(&self, want: SaveWant) -> bool {
        let unwritten = match self.work.save.in_flight {
            Some(sent) => self.text.version() != sent.version,
            None => self.text.is_modified(),
        };
        self.is_ready()
            && self.path.is_some()
            && self.conflict != Some(DiskConflict::Changed)
            && match want {
                SaveWant::Auto => unwritten && !self.held_back(),
                // One in flight may yet find the file gone, and write nothing.
                SaveWant::Asked => {
                    unwritten || self.file_gone() || self.work.save.in_flight.is_some()
                }
            }
    }

    /// Whether the document's edits wait for the user to ask for a save: its file is
    /// gone, and no such save is on its way.
    fn held_back(&self) -> bool {
        let save = &self.work.save;
        let asked = save.wanted == Some(SaveWant::Asked)
            || save.in_flight.is_some_and(|s| s.want == SaveWant::Asked);
        self.file_gone() && !asked
    }

    /// Ask for the buffer's edits to be written to its file, as every save the editor
    /// makes on its own does. Returns whether a save is now wanted. A want while a
    /// save is in flight is kept, and the next save is cut when that one answers.
    pub(crate) fn want_save(&mut self) -> bool {
        let wanted = self.would_write(SaveWant::Auto);
        if wanted {
            self.work.save.wanted.get_or_insert(SaveWant::Auto);
        }
        wanted
    }

    /// Ask for the save the user named, by Ctrl+S, the Deleted banner's Save or the
    /// answer to a close. A file that is gone is made again, edits or none.
    pub(crate) fn save_on_request(&mut self) {
        if self.file_gone() {
            // Text the user wants kept and no file holds is at risk until written.
            self.text.mark_unsaved();
        }
        if self.would_write(SaveWant::Asked) {
            self.work.save.wanted = Some(SaveWant::Asked);
        }
    }

    /// Whether the document's file is no longer at its path: deleted, or moved where
    /// no watch saw it land.
    pub(crate) fn file_gone(&self) -> bool {
        self.is_ready()
            && match self.conflict {
                Some(DiskConflict::Deleted) => true,
                Some(DiskConflict::Changed) => false,
                None => self.had_file && self.disk.is_none(),
            }
    }

    /// Ask for the file to be compared with the buffer, after a change was seen in
    /// its folder. A Changed conflict is the user's to settle first, unless a
    /// reload is out, whose text may be older than the change.
    pub(crate) fn want_check(&mut self) {
        let settled = self.conflict != Some(DiskConflict::Changed);
        if self.path.is_some() && (settled || self.work.reload.is_some()) {
            self.work.check.wanted = true;
        }
    }

    /// Ask for the buffer to be replaced with the file's text, the user dropping
    /// their edits. The banner stays until the text arrives.
    pub(crate) fn want_reload(&mut self) {
        if self.is_ready() && self.path.is_some() {
            self.work.reload = Some(Reload {
                ticket: None,
                version: self.text.version(),
            });
        }
    }

    /// Fold the renames and moves made outside the editor into where they would
    /// carry this document, and ask the lane whether its file is there. A move
    /// that changes the extension, as a save's backup does, is not followed.
    pub(crate) fn want_follow(&mut self, moves: &[Moved]) -> bool {
        if !self.follows() {
            return false;
        }
        let Some(path) = self.path.as_deref() else {
            return false;
        };
        let start = self.work.follow.as_ref().map_or(path, |f| f.to.as_path());
        let end = moves.iter().fold(start.to_path_buf(), |p, m| {
            tree::renamed_path(&p, &m.from, &m.to).unwrap_or(p)
        });
        if end == start || end.extension() != path.extension() {
            return false;
        }
        self.work.follow = Some(Follow {
            from: path.to_path_buf(),
            to: end,
            ticket: None,
        });
        true
    }

    /// Whether a move of the document's file is one to follow: it tracks the file
    /// the buffer was read from, or it holds no text and no file yet, a note still
    /// to be read or one read where no file was.
    fn follows(&self) -> bool {
        self.disk.is_some()
            || (!matches!(self.work.load, LoadState::Failed { .. })
                && !self.text.is_modified()
                && self.text.rope().len() == 0)
    }

    /// Keep the buffer's version over the file's, the banner's Keep mine. The next
    /// save writes over the version the user was shown, and over nothing newer.
    pub(crate) fn keep_mine(&mut self) {
        if self.conflict == Some(DiskConflict::Changed) {
            self.disk = self.conflict_disk.take().or(self.disk);
        }
        self.conflict = None;
        // A Reload pressed before this choice gives way to it.
        self.work.reload = None;
        // No check ran under the banner, and the file may have gone since.
        self.want_check();
    }

    /// Drop a save that is wanted and not yet sent: the text waits on a panel's
    /// answer, or the user chose to let it go.
    pub(crate) fn drop_save(&mut self) {
        self.work.save.wanted = None;
    }

    /// Leave the document's edits for another idle window, while a panel asks about
    /// it.
    pub(crate) fn put_off_save(&mut self) {
        self.drop_save();
        self.resume_autosave();
    }

    /// Treat the file as gone, the Deleted banner's Dismiss: the banner goes, and the
    /// buffer still waits for a save the user asks for.
    pub(crate) fn forget_disk(&mut self) {
        self.had_file = true;
        self.disk = None;
        self.conflict = None;
        self.conflict_disk = None;
    }

    /// The save this document wants, cut from the buffer as it is now, once no save
    /// is in flight and no move of its file is being checked.
    pub(crate) fn take_save(&mut self) -> Option<Request> {
        let work = &mut self.work;
        if work.save.in_flight.is_some() || work.follow.is_some() {
            return None;
        }
        let want = work.save.wanted.take()?;
        if !self.would_write(want) {
            return None;
        }
        let work = &mut self.work;
        let path = self.path.as_ref()?;
        let ticket = work.next();
        let version = self.text.version();
        // The text written is this version, so the next edit starts its own undo
        // step and undoing back to what is on disk is possible.
        self.text.end_group();
        work.save.in_flight = Some(SaveTicket {
            ticket,
            version,
            want,
        });
        Some(Request::Save(SaveJob {
            doc: self.id,
            ticket,
            path: path.clone(),
            text: self.text.rope().clone(),
            format: self.format,
            expect: self.disk,
            remake: want == SaveWant::Asked,
        }))
    }

    /// The identity check for a move this document wants followed, once no save of
    /// it is in flight.
    pub(crate) fn take_follow(&mut self) -> Option<Request> {
        let follows = self.follows();
        let work = &mut self.work;
        let follow = work.follow.as_ref()?;
        if follow.ticket.is_some() || work.save.in_flight.is_some() {
            return None;
        }
        if !follows {
            work.follow = None;
            return None;
        }
        let known = self.disk;
        let ticket = work.next();
        let follow = work.follow.as_mut()?;
        follow.ticket = Some(ticket);
        Some(Request::Follow {
            doc: self.id,
            ticket,
            from: follow.from.clone(),
            to: follow.to.clone(),
            known,
        })
    }

    /// The check this document wants, once its first read has answered and nothing else
    /// of it is in flight that would change what the check compares.
    pub(crate) fn take_check(&mut self) -> Option<Request> {
        let work = &mut self.work;
        if !work.check.wanted
            || work.check.in_flight.is_some()
            || work.save.in_flight.is_some()
            || work.follow.is_some()
            || work.reload.is_some()
            || matches!(
                work.load,
                LoadState::Wanted { .. } | LoadState::Loading { .. }
            )
        {
            return None;
        }
        work.check.wanted = false;
        let path = self.path.as_ref()?;
        if self.conflict == Some(DiskConflict::Changed) {
            return None;
        }
        let ticket = work.next();
        let known = self.disk;
        work.check.in_flight = Some(CheckTicket {
            ticket,
            known,
            version: self.text.version(),
        });
        Some(Request::Check {
            doc: self.id,
            ticket,
            path: path.clone(),
            known,
            clean: !self.text.is_modified(),
        })
    }

    /// The read this document wants: its text, or a reload the user asked for,
    /// once no move of its file is being checked.
    pub(crate) fn take_load(&mut self) -> Option<Request> {
        let work = &mut self.work;
        if work.follow.is_some() {
            return None;
        }
        let reload = work.reload.is_some_and(|r| r.ticket.is_none());
        if !reload && !matches!(work.load, LoadState::Wanted { .. }) {
            return None;
        }
        let path = self.path.as_ref()?;
        let ticket = work.next();
        if let Some(r) = work.reload.as_mut().filter(|_| reload) {
            r.ticket = Some(ticket);
        } else if let LoadState::Wanted { view } = &mut work.load {
            let view = std::mem::take(view);
            work.load = LoadState::Loading { ticket, view };
        }
        Some(Request::Load {
            doc: self.id,
            ticket,
            path: path.clone(),
        })
    }

    /// Ask again for the reads in flight, which went to a lane thread retired
    /// since. A save in flight stays with the old thread, since sending it again
    /// could write twice.
    pub(crate) fn resend_reads(&mut self) {
        let work = &mut self.work;
        if let LoadState::Loading { view, .. } = &mut work.load {
            let view = std::mem::take(view);
            work.load = LoadState::Wanted { view };
        }
        if let Some(reload) = work.reload.as_mut() {
            reload.ticket = None;
        }
        if work.check.in_flight.take().is_some() {
            work.check.wanted = true;
        }
        if let Some(follow) = work.follow.as_mut() {
            follow.ticket = None;
        }
    }

    /// Take back request, which the lane's queue had no room for: it is wanted
    /// again, and goes out on a later pump.
    pub(crate) fn refused(&mut self, request: Request) {
        let work = &mut self.work;
        match request {
            Request::Save(job) => {
                let sent = work.save.in_flight.take_if(|s| s.ticket == job.ticket);
                if let Some(sent) = sent {
                    work.save.wanted = Some(sent.want);
                }
            }
            Request::Check { ticket, .. } => {
                if work.check.in_flight.is_some_and(|c| c.ticket == ticket) {
                    work.check.in_flight = None;
                    work.check.wanted = true;
                }
            }
            Request::Follow { ticket, .. } => {
                if let Some(f) = work.follow.as_mut().filter(|f| f.ticket == Some(ticket)) {
                    f.ticket = None;
                }
            }
            Request::Load { ticket, .. } => {
                if let Some(r) = work.reload.as_mut().filter(|r| r.ticket == Some(ticket)) {
                    r.ticket = None;
                } else if let LoadState::Loading { ticket: t, view } = &mut work.load
                    && *t == ticket
                {
                    let view = std::mem::take(view);
                    work.load = LoadState::Wanted { view };
                }
            }
            Request::WritePicture(_) | Request::Entry { .. } | Request::OpenLink { .. } => {}
        }
    }

    /// Apply the lane's answer to one of this document's requests. An answer whose
    /// ticket is not the one in flight is stale and changes nothing.
    pub(crate) fn finish(&mut self, answer: Answer) -> Settled {
        match answer {
            Answer::Loaded { ticket, result, .. } => self.finish_load(ticket, result),
            Answer::Saved {
                ticket, outcome, ..
            } => self.finish_save(ticket, outcome),
            Answer::Checked { ticket, seen, .. } => self.finish_check(ticket, seen),
            Answer::Followed {
                ticket, same_file, ..
            } => self.finish_follow(ticket, same_file),
            Answer::PictureWritten { .. }
            | Answer::EntryDone { .. }
            | Answer::LinkOpened { .. } => Settled::default(),
        }
    }

    fn finish_load(&mut self, ticket: u32, result: std::result::Result<Loaded, String>) -> Settled {
        let changed = Settled {
            changed: true,
            ..Settled::default()
        };
        if let LoadState::Loading { ticket: t, view } = &mut self.work.load
            && *t == ticket
        {
            let view = std::mem::take(view);
            self.take_read(result, view);
            return Settled {
                relisted: self.missing_path().is_some(),
                ..changed
            };
        }
        let Some(reload) = self.work.reload.filter(|r| r.ticket == Some(ticket)) else {
            return Settled::default();
        };
        self.work.reload = None;
        match result {
            // The file went after the banner came up, so the buffer may hold the last
            // copy of the note.
            Ok(loaded) if loaded.disk.is_none() => {
                self.conflict = Some(DiskConflict::Deleted);
                self.conflict_disk = None;
            }
            // Words typed since Reload was pressed are kept, and the banner stays.
            Ok(loaded) if self.text.version() != reload.version => {
                self.conflict_disk = loaded.disk.or(self.conflict_disk);
            }
            Ok(loaded) => {
                self.take_text(loaded);
                self.scan_images();
            }
            Err(e) => eprintln!("bnknotes: reload failed: {e}"),
        }
        changed
    }

    /// Take the first read of the file: its text, at the place view keeps for it, or
    /// what the tab shows with no text.
    fn take_read(&mut self, result: std::result::Result<Loaded, String>, view: SavedView) {
        match result {
            Ok(loaded) if loaded.disk.is_none() && self.work.expects_file => {
                self.work.load = LoadState::Missing { view };
            }
            Ok(loaded) => {
                self.work.load = LoadState::Ready;
                self.take_text(loaded);
                self.apply_view(view);
            }
            Err(message) => self.work.load = LoadState::Failed { message, view },
        }
    }

    /// Take text freshly read from the file as the buffer, clean and in sync.
    fn take_text(&mut self, loaded: Loaded) {
        // A fresh version invalidates the layout and index caches (their keys carry
        // it), so the next frame re-measures against the new contents.
        self.text.reload(loaded.text);
        self.scanned = None;
        self.format = loaded.format;
        self.disk = loaded.disk;
        self.had_file |= loaded.disk.is_some();
        self.conflict = None;
        self.conflict_disk = None;
        self.save_error = None;
        self.uncover_caret = true;
        self.request_caret_snap();
    }

    /// Put the caret, scroll and folds where a saved tab or a search hit left them.
    fn apply_view(&mut self, view: SavedView) {
        if let Some(cursor) = view.cursor {
            self.text.set_cursor(cursor, false);
        }
        // A search hit inside the frontmatter stays there, and the block shows.
        if !self.reveal_caret {
            self.park_past_frontmatter();
        }
        self.scroll_y = view.scroll_y.max(0);
        self.folds = Folds::from_lines(view.folds.iter().map(|&l| l as usize));
    }

    fn finish_save(&mut self, ticket: u32, outcome: SaveOutcome) -> Settled {
        let save = &mut self.work.save;
        let Some(sent) = save.in_flight.filter(|s| s.ticket == ticket) else {
            return Settled::default();
        };
        save.in_flight = None;
        let at_risk = !matches!(outcome, SaveOutcome::Written(_));
        match outcome {
            SaveOutcome::Written(disk) => {
                // The dot clears only if nothing was typed since the job was cut.
                self.text.mark_saved_at(sent.version);
                self.disk = Some(disk);
                self.had_file = true;
                self.conflict = None;
                self.conflict_disk = None;
                self.save_error = None;
            }
            SaveOutcome::Conflict(seen) => {
                save.wanted = None;
                self.conflict = Some(DiskConflict::Changed);
                self.conflict_disk = Some(seen);
                self.save_error = None;
            }
            SaveOutcome::Deleted => {
                // A save the user asked for meanwhile still goes out.
                save.wanted = save.wanted.filter(|&want| want == SaveWant::Asked);
                self.conflict = Some(DiskConflict::Deleted);
                self.save_error = None;
            }
            SaveOutcome::Failed(why) => {
                save.wanted = None;
                eprintln!("bnknotes: could not save: {why}");
                self.save_error = Some(why);
            }
        }
        Settled {
            changed: true,
            at_risk,
            ..Settled::default()
        }
    }

    fn finish_check(&mut self, ticket: u32, seen: Seen) -> Settled {
        let check = &mut self.work.check;
        let Some(sent) = check.in_flight.filter(|c| c.ticket == ticket) else {
            return Settled::default();
        };
        check.in_flight = None;
        // A save answered while the check was out, or one sent after it is still
        // out, so the lane may have compared against an identity the buffer no
        // longer agrees with: ask again once the save answers.
        if self.disk != sent.known || self.work.save.in_flight.is_some() {
            check.wanted = true;
            return Settled::default();
        }
        let missing = self.missing_path().is_some();
        if let LoadState::Missing { view } | LoadState::Failed { view, .. } = &mut self.work.load {
            let Seen::Changed {
                text: Some(read), ..
            } = seen
            else {
                return Settled::default();
            };
            let view = std::mem::take(view);
            self.take_read(read, view);
            return Settled {
                changed: true,
                relisted: missing != self.missing_path().is_some(),
                ..Settled::default()
            };
        }
        if self.conflict == Some(DiskConflict::Changed) || !self.is_ready() {
            return Settled::default();
        }
        match seen {
            // The file the buffer agrees with is there, back if it was flagged gone.
            // With no such file, the same is still none.
            Seen::Same => {
                if self.disk.is_none() || self.conflict.take().is_none() {
                    return Settled::default();
                }
                self.resume_autosave();
            }
            Seen::Unknown => return Settled::default(),
            Seen::Deleted => {
                if self.conflict.replace(DiskConflict::Deleted).is_some() {
                    return Settled::default();
                }
                return Settled {
                    changed: true,
                    at_risk: self.text.is_modified(),
                    ..Settled::default()
                };
            }
            Seen::Changed { disk, text } => match text {
                // Clean when asked and still clean at the same version now: take the
                // file's text. Anything typed during the round trip keeps the buffer.
                Some(Ok(loaded))
                    if !self.text.is_modified() && self.text.version() == sent.version =>
                {
                    self.take_text(loaded);
                    self.scan_images();
                }
                _ => {
                    self.conflict = Some(DiskConflict::Changed);
                    self.conflict_disk = Some(disk);
                    // Edits under the conflict wait for the user, so a save wanted
                    // for them goes nowhere.
                    return Settled {
                        changed: true,
                        at_risk: self.text.is_modified(),
                        ..Settled::default()
                    };
                }
            },
        }
        Settled {
            changed: true,
            ..Settled::default()
        }
    }

    fn finish_follow(&mut self, ticket: u32, same_file: bool) -> Settled {
        let Some(follow) = self.work.follow.take_if(|f| f.ticket == Some(ticket)) else {
            return Settled::default();
        };
        if !same_file || self.path.as_deref() != Some(follow.from.as_path()) || !self.follows() {
            return Settled::default();
        }
        self.relocate(&follow.from, &follow.to);
        // The file the buffer tracks turned up at the new name.
        if self.conflict == Some(DiskConflict::Deleted) {
            self.conflict = None;
            self.resume_autosave();
        }
        if self.disk.is_none() {
            self.read_again();
        }
        Settled {
            changed: true,
            moved: true,
            ..Settled::default()
        }
    }

    /// Ask for the text again at the path the document has now, its file having
    /// turned up there before any of it was read.
    fn read_again(&mut self) {
        match &mut self.work.load {
            LoadState::Loading { view, .. } => {
                let view = std::mem::take(view);
                self.work.load = LoadState::Wanted { view };
            }
            LoadState::Ready => self.want_reload(),
            LoadState::Missing { .. } => self.want_check(),
            LoadState::Wanted { .. } | LoadState::Failed { .. } => {}
        }
    }

    /// Insert an embed of the picture filed as name at the caret, on a line of its
    /// own: a picture only renders when nothing shares its line, so a line is opened
    /// for it when the caret is mid-text, and the caret is left on the next one.
    pub(crate) fn insert_embed(&mut self, name: &str, replaces: Option<(u64, (usize, usize))>) {
        // The embed takes the selection the paste was made over. One made since is
        // the user's, and the embed goes in at the caret beside it.
        let current = (self.text.version(), self.text.selection());
        if replaces.is_none_or(|(version, range)| current != (version, Some(range))) {
            self.text.set_cursor(self.text.cursor(), false);
        }
        let at = self
            .text
            .selection()
            .map_or(self.text.cursor(), |(start, _)| start);
        let rope = self.text.rope();
        let start = rope.line_to_byte(rope.byte_to_line(at));
        // A single-leaf range hands back a borrowed str.
        let blank_before = rope
            .slice(start..at)
            .as_cow()
            .chars()
            .all(char::is_whitespace);
        let lead = if blank_before { "" } else { "\n" };
        self.text.insert_str(&format!("{lead}![[{name}]]\n"));
    }

    /// Follow a rename or move on disk from from to to, when this document is from
    /// or inside it. The buffer, its edits and its disk snapshot stay as they are: a
    /// rename moves the file without touching it, so the next check against disk
    /// finds it unchanged.
    pub(crate) fn relocate(&mut self, from: &Path, to: &Path) {
        let Some(path) = self
            .path
            .as_deref()
            .and_then(|p| tree::renamed_path(p, from, to))
        else {
            return;
        };
        let dir = path.parent().map(Path::to_path_buf);
        if from.parent() != to.parent() {
            // The entry moved to another folder, so a relative picture path may now
            // name a different file, or none. The next layout looks each one up
            // again and re-measures.
            self.images.follow_move(dir);
            self.index_key = None;
            self.layout_key = None;
            self.scanned = None;
        } else {
            self.images.follow_rename(dir, from, to);
        }
        self.path = Some(path);
    }

    /// Take the folder at to in place of from, another name for it: a document
    /// inside it reads and writes its file under to from now on. The buffer, its
    /// edits and what it knows of the disk stand.
    pub(crate) fn rename_root(&mut self, from: &Path, to: &Path) {
        self.relocate(from, to);
        if let Some(follow) = &mut self.work.follow {
            for path in [&mut follow.from, &mut follow.to] {
                if let Some(new) = tree::renamed_path(path, from, to) {
                    *path = new;
                }
            }
        }
    }

    /// What letting this document go would lose, when its save cannot keep it: the
    /// text of a scratch tab, or edits held back by a change on disk, by the file
    /// being gone, or by a failed save.
    pub(crate) fn at_risk(&self) -> Option<AtRisk> {
        if !self.is_at_risk() {
            return None;
        }
        Some(if self.path.is_none() {
            AtRisk::Scratch
        } else if let Some(why) = &self.save_error {
            AtRisk::SaveFailed(why.clone())
        } else if self.conflict == Some(DiskConflict::Changed) {
            AtRisk::Changed
        } else {
            AtRisk::Deleted
        })
    }

    /// Whether at_risk names a risk, without building the reason.
    fn is_at_risk(&self) -> bool {
        if !self.is_ready() {
            return false;
        }
        if self.path.is_none() {
            return self.text.rope().len() > 0;
        }
        self.text.is_modified()
            && (self.save_error.is_some()
                || self.conflict == Some(DiskConflict::Changed)
                || self.held_back())
    }

    /// The tab's label: the file's name without its .md suffix (matching the
    /// tree), or "untitled" for a file-less scratch buffer.
    pub(crate) fn tab_name(&self) -> &str {
        self.path
            .as_deref()
            .and_then(Path::file_stem)
            .and_then(|s| s.to_str())
            .unwrap_or("untitled")
    }

    /// Whether this is a fresh, untouched scratch tab (no file, empty buffer), so
    /// opening a note into a pane showing one replaces it rather than stacking a
    /// blank tab beside it.
    fn is_blank(&self) -> bool {
        self.path.is_none() && self.text.rope().len() == 0
    }

    /// The active range for live-preview marker reveal: the live selection, or the
    /// bare cursor when there is none. Markers reveal even mid-drag, so a selection
    /// shows the raw source it grabs (the ``` of a fenced block, a heading's `#`)
    /// as it sweeps over it, rather than dragging across blank collapsed glyphs.
    /// Revealing a text marker never reflows the line, so this is safe under the
    /// pointer; image sources, which would reflow, are held collapsed instead (see
    /// [`Self::image_ui`] and [`Self::reveal_adjust`]).
    pub(crate) fn reveal_range(&self) -> (usize, usize) {
        let cursor = self.text.cursor();
        self.text.selection().unwrap_or((cursor, cursor))
    }

    /// Whether each end of the active range reveals a bullet or task line's raw
    /// marker: the finer live-preview test lists use, where a heading reveals its
    /// `#` across the whole line but a list gives way to its `- `/`- [ ] ` only
    /// where the range reaches the marker. Folded into the layout cache key, since
    /// moving the caret across a list's marker boundary flips the reveal without
    /// changing which lines the range touches, which the coarse line span misses.
    /// Held false throughout a drag, when every marker stays collapsed until
    /// release (matching the layout's `dragging` gate).
    fn marker_reveal(&self, active: (usize, usize)) -> (bool, bool) {
        if self.dragging() {
            return (false, false);
        }
        let rope = self.text.rope();
        let reaches = |off: usize| {
            let (ls, le) = rope.line_content_range(rope.byte_to_line(off));
            let (style, marker_len) = markdown::classify(&rope.slice(ls..le).as_cow());
            matches!(
                style,
                markdown::LineStyle::Bullet | markdown::LineStyle::Task { .. }
            ) && crate::layout::active_reveals_marker(active, ls, marker_len, false)
        };
        (reaches(active.0), reaches(active.1))
    }

    /// Whether each end of the active range sits inside the source of a picture,
    /// which reveals that source; the edges of a picture's line are where a caret
    /// on the picture sits, and reveal nothing. Folded into the layout cache key, since
    /// stepping between a picture's edge and its inside flips the reveal without
    /// changing which lines the range touches. Reads the index for which lines are
    /// pictures, so a caret leaving a text line's start rebuilds nothing.
    fn image_reveal(&self, active: (usize, usize)) -> (bool, bool) {
        let Some(index) = self.line_index.as_ref() else {
            return (false, false);
        };
        let rope = self.text.rope();
        let inside = |off: usize| {
            let line = rope.byte_to_line(off);
            let (ls, le) = rope.line_content_range(line);
            index.image_extra(line) > 0
                && crate::layout::active_reveals_image_source((off, off), ls, le)
        };
        (inside(active.0), inside(active.1))
    }

    /// The per-image UI state (selected border, pinned raw source, drag-freeze) for
    /// the layout.
    pub(crate) fn image_ui(&self) -> ImageUi {
        ImageUi {
            selected: self.selected_picture(),
            raw: self.raw_image,
            dragging: self.dragging(),
        }
    }

    /// Look up the picture of every standalone image line, so the store wants the
    /// ones it does not hold. On a first look a picture still to come holds its
    /// place; a name that came in by an edit stays source text until it is found.
    pub(crate) fn scan_images(&mut self) {
        let waiting = if self.scanned.is_some() {
            Waiting::Source
        } else {
            Waiting::Placeholder
        };
        let rope = self.text.rope();
        for (ls, le, _) in rope.lines() {
            let line = rope.slice(ls..le).as_cow();
            if let Some(link) = markdown::standalone_image(&line) {
                self.images.ensure(&line[link.path.0..link.path.1], waiting);
            }
        }
        self.scanned = Some(self.text.version());
    }

    /// Tell the store which pictures the viewport in rect shows, when the viewport
    /// or the note's measure changed. Those are the last it evicts, and one
    /// evicted since is asked for again.
    fn show_pictures(&mut self, rect: Rect) {
        let Some(index) = self.line_index.as_ref() else {
            return;
        };
        let adjust = self.adjust();
        let first = index.line_at_y(self.scroll_y, adjust);
        let last = index.line_at_y(self.scroll_y + rect.h.max(0), adjust);
        if self.shown_lines == Some((first, last)) {
            return;
        }
        self.shown_lines = Some((first, last));
        let rope = self.text.rope();
        let last = last.min(rope.len_lines().saturating_sub(1));
        for line in (first..=last).filter(|line| !self.fold_map.hides(*line)) {
            let (ls, le) = (rope.line_to_byte(line), rope.line_to_byte(line + 1));
            let text = rope.slice(ls..le).as_cow();
            let text = text.strip_suffix('\n').unwrap_or(&text);
            if let Some(link) = markdown::standalone_image(text) {
                self.images.shown(&text[link.path.0..link.path.1]);
            }
        }
    }

    /// Whether the lines the store was last told the viewport shows hold the
    /// picture key.
    fn shows_picture(&self, key: &str) -> bool {
        let Some((first, last)) = self.shown_lines else {
            return false;
        };
        let rope = self.text.rope();
        let last = last.min(rope.len_lines().saturating_sub(1));
        (first..=last)
            .filter(|line| !self.fold_map.hides(*line))
            .any(|line| {
                let (ls, le) = (rope.line_to_byte(line), rope.line_to_byte(line + 1));
                let text = rope.slice(ls..le).as_cow();
                let text = text.strip_suffix('\n').unwrap_or(&text);
                markdown::standalone_image(text)
                    .is_some_and(|link| &text[link.path.0..link.path.1] == key)
            })
    }

    /// The image lane's answer for picture key under the store's epoch: the picture
    /// and its file, or None. The note is laid out again, and measured again when
    /// its geometry changed. Returns whether anything changed.
    pub(crate) fn picture_arrived(
        &mut self,
        key: &str,
        epoch: u32,
        found: Option<(Image, PathBuf)>,
    ) -> bool {
        match self.images.fulfill(key, epoch, found) {
            Fulfilled::Unchanged => return false,
            // A picture that came back off screen may have pushed out one the
            // viewport shows, which the next layout asks for. One on screen asks
            // for nothing, so two that do not fit together do not take turns.
            Fulfilled::Drawn if !self.shows_picture(key) => self.shown_lines = None,
            Fulfilled::Drawn => {}
            Fulfilled::Reshaped => self.index_key = None,
        }
        self.layout_key = None;
        true
    }

    /// The overlay the index's geometry queries run under: the image sources
    /// revealed right now, over the sections currently folded away. Both are cheap
    /// and empty in the common case.
    fn adjust(&self) -> Adjust<'_> {
        Adjust::new(self.reveal_adjust(), &self.fold_map)
    }

    /// What the index's geometry queries must add for the current reveal: the lines
    /// the cursor or selection touches (whose markup draws raw, so their rows wrap
    /// wider), and the image sources shown (one an end of the range sits inside, and
    /// the pinned one). A source inside a folded section is skipped: it is not on
    /// screen to reveal.
    fn reveal_adjust(&self) -> RevealAdjust {
        let mut adjust = RevealAdjust::default();
        let Some(index) = self.line_index.as_ref() else {
            return adjust;
        };
        let rope = self.text.rope();
        let (lo, hi) = self.reveal_range();
        // Every line the range touches shows its markup, drag or not, so every one
        // of them re-wraps.
        adjust.reveal_lines(rope.byte_to_line(lo), rope.byte_to_line(hi));
        // A drag holds every image source collapsed so the geometry under the
        // pointer stays put (matching the window build's image_ui.dragging); only a
        // corner-pinned source still expands. Off a drag an end of the range inside
        // an image source expands it, as the window build's reveal test does.
        let mut expand = |line: usize| {
            if !self.fold_map.hides(line) {
                adjust.push(line, index.image_extra(line));
            }
        };
        if !self.dragging() {
            let (lo_inside, hi_inside) = self.image_reveal((lo, hi));
            if lo_inside {
                expand(rope.byte_to_line(lo));
            }
            if hi_inside {
                expand(rope.byte_to_line(hi));
            }
        }
        if let Some(raw) = self.raw_image {
            expand(rope.byte_to_line(raw));
        }
        adjust
    }

    /// Rebuild the line-metrics index when the content, column, or font changes
    /// (not on a scroll or cursor move), then refresh `content_height` from it plus
    /// any revealed image sources. The index is where the O(document) measuring
    /// lives now, paid once per edit or resize rather than per keystroke.
    pub(crate) fn ensure_index(&mut self, fonts: &Fonts, rect: Rect) {
        let margin = self.top_margin();
        let (left, wrap_width) = self.text_column(rect);
        let key = (
            self.text.version(),
            left,
            wrap_width,
            self.sizes,
            self.scale.factor_120(),
        );
        if self.index_key != Some(key) {
            if self.scanned != Some(self.text.version()) {
                self.scan_images();
            }
            self.shown_lines = None;
            // Shift the fold anchors by whatever edit happened since the last index,
            // so a fold rides its heading as text above it grows or shrinks. This
            // runs before either rebuild path below: a resize batched with an edit
            // takes the full rebuild yet still moves headings, so remapping only on
            // the incremental path would drop those folds.
            if let Some(prev) = self.prev_rope.as_ref() {
                self.folds.remap(prev, self.text.rope());
            }
            // When only the content changed (same column, font, and scale), re-measure
            // just the edited region against the previous rope; otherwise (first build,
            // or a resize) rebuild in full.
            let geometry_same = matches!(
                self.index_key,
                Some((_, x, w, sizes, f120))
                    if x == left && w == wrap_width && sizes == self.sizes
                        && f120 == self.scale.factor_120()
            );
            let incremental = geometry_same
                .then(|| self.line_index.take().zip(self.prev_rope.take()))
                .flatten();
            if let Some((mut index, prev)) = incremental {
                let ctx = LayoutCtx::for_index(
                    fonts,
                    self.text.rope(),
                    wrap_width,
                    self.sizes,
                    &self.images,
                    self.scale,
                );
                index.update(&ctx, &prev);
                self.line_index = Some(index);
            } else {
                // A first build or a resize: no prior index to re-measure against,
                // so build in full, in parallel for a large document (a huge file
                // open or a resize on a long one). Worker count scales with the
                // work and caps out, so a modest document does not pay to open a
                // dozen font sets.
                let cores = std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1);
                let threads = (self.text.rope().len_lines() / LINES_PER_WORKER)
                    .clamp(1, INDEX_MAX_THREADS.min(cores));
                self.line_index = Some(LineIndex::build_parallel(
                    fonts,
                    self.text.rope(),
                    wrap_width,
                    self.sizes,
                    &self.images,
                    self.scale,
                    threads,
                ));
            }
            self.prev_rope = Some(self.text.rope().clone());
            self.index_key = Some(key);
        }
        self.ensure_fold_map();
        let adjust = self.adjust();
        if let Some(index) = self.line_index.as_ref() {
            let content_height = index.content_height(adjust) + 2 * margin;
            let held = self.held_place.map(|(line, part)| {
                let top = index.logical_top(line, adjust);
                let height = index.logical_top(line + 1, adjust) - top;
                margin + top + (part * height as f32).round() as i32
            });
            self.content_height = content_height;
            self.scroll_y = held.unwrap_or(self.scroll_y);
        }
        self.held_place = None;
    }

    /// Re-resolve what the document hides when the content, the fold set, or the
    /// caret has moved under them, dropping any anchor whose heading is gone. Cheap
    /// to check and, with nothing hidden, cheap to do.
    ///
    /// The frontmatter block's state is settled here first, because it is the caret
    /// that decides it: the block shows while the caret is inside it and hides again
    /// when it leaves. Writing it into [`Folds`] moves the revision, so the fold map
    /// and the windowed layout both rebuild on the same key they already watch.
    fn ensure_fold_map(&mut self) {
        let Some(index) = self.line_index.as_ref() else {
            return;
        };
        let cursor_line = self.text.rope().byte_to_line(self.text.cursor());
        let in_frontmatter = index.frontmatter().is_some_and(|end| cursor_line < end);
        self.folds.set_frontmatter_open(in_frontmatter);
        let key = (self.text.version(), self.folds.revision());
        if self.fold_map_key == Some(key) {
            return;
        }
        self.folds.retain_headings(index);
        self.fold_map = FoldMap::build(&self.folds, index);
        // `retain_headings` can bump the revision, so key off where it landed.
        self.fold_map_key = Some((self.text.version(), self.folds.revision()));
    }

    /// The shared layout context for a windowed build: this pane's rope and image
    /// store at `wrap_width`, with the reveal `active` range and current image UI.
    /// Both windowed builders go through this so their inputs cannot drift apart.
    fn layout_ctx<'a>(
        &'a self,
        fonts: &'a Fonts,
        active: (usize, usize),
        wrap_width: i32,
    ) -> LayoutCtx<'a> {
        LayoutCtx::new(
            fonts,
            self.text.rope(),
            wrap_width,
            self.sizes,
            active,
            &self.images,
            self.image_ui(),
            &self.fold_map,
            self.scale,
        )
    }

    /// Rebuild the windowed layout when the viewport leaves the built band or the
    /// reveal changes. The window covers the viewport plus a page of overscan each
    /// side (so all incremental motion and the caret sit inside it) with absolute
    /// positions seeded from the index, so lines above the window are never laid
    /// out. A scroll or cursor move that stays within the band reuses the cache.
    pub(crate) fn ensure_window(&mut self, fonts: &Fonts, rect: Rect) {
        let active = self.reveal_range();
        // A heading or fence reveal depends only on which lines the active range
        // touches, so the key coarsens those to lines. A bullet or task reveal is
        // finer (it turns on where the range reaches the marker, not just the line),
        // so its two-ended state rides the key on its own, and so does a picture's,
        // which turns on whether an end sits inside its source or at its edges. The
        // live drag rides the key because it holds image sources and list markers
        // collapsed, so releasing a drag must rebuild to let those reveal.
        let active_lines = {
            let rope = self.text.rope();
            (rope.byte_to_line(active.0), rope.byte_to_line(active.1))
        };
        let (left, wrap_width) = self.text_column(rect);
        let key = (
            self.text.version(),
            left,
            wrap_width,
            self.sizes,
            self.scale.factor_120(),
            active_lines.0,
            active_lines.1,
            (self.marker_reveal(active), self.image_reveal(active)),
            self.selected_picture(),
            self.raw_image,
            self.dragging(),
            self.folds.revision(),
        );
        let adjust = self.adjust();
        let (vis_top, vis_bot, over, n) = {
            let Some(index) = self.line_index.as_ref() else {
                return;
            };
            (
                index.line_at_y(self.scroll_y, adjust),
                index.line_at_y(self.scroll_y + rect.h.max(0), adjust),
                self.page_lines(fonts, rect),
                index.len(),
            )
        };
        let covered = self.layout_key == Some(key)
            && self.layout_cache.is_some()
            && self.layout_band.0 <= vis_top
            && self.layout_band.1 > vis_bot;
        if covered {
            return;
        }
        let start = vis_top.saturating_sub(over);
        let end = (vis_bot + over + 1).min(n).max(start);
        let margin = self.top_margin();
        let layout = {
            let ctx = self.layout_ctx(fonts, active, wrap_width);
            let Some(index) = self.line_index.as_ref() else {
                return;
            };
            let seed = rect.y + margin + index.logical_top(start, adjust);
            Layout::build_window(&ctx, left, seed, index, start, end)
        };
        self.layout_cache = Some(layout);
        self.layout_band = (start, end);
        self.layout_key = Some(key);
    }

    /// Ensure both the index and the visible window are current for `rect`. Callers
    /// that paint or hit-test the viewport use this; cursor-only operations use
    /// [`Self::ensure_index`] with [`Self::cursor_window`] instead.
    pub(crate) fn ensure_layout(&mut self, fonts: &Fonts, rect: Rect) {
        if self.is_ready() {
            let reveal = std::mem::take(&mut self.reveal_caret);
            if std::mem::take(&mut self.uncover_caret) || reveal {
                self.open_folds_at_cursor(fonts, rect);
            }
            if reveal {
                self.scroll_caret_into_view(fonts, rect);
            }
            if let Some(name) = self.wanted_heading.take() {
                self.land_on_heading(fonts, rect, &name);
            }
        }
        self.ensure_index(fonts, rect);
        self.ensure_window(fonts, rect);
        self.show_pictures(rect);
    }

    /// Lay out a window centered on the cursor (a page each side plus slack for
    /// page-motion targets landing at the edges), with absolute document positions
    /// from the index. Cursor operations run the ordinary [`Layout`] methods on
    /// this, so their logic is shared with the full build; it is built on demand and
    /// is O(viewport), never O(document). Requires the index (call `ensure_index`).
    ///
    /// `None` when the index is unavailable, and when a fold hides the cursor's
    /// line: it has no caret box to answer with, and a section deeper than the
    /// window would leave nothing laid out to ask. Callers that move or reveal the
    /// caret restore it to a visible line first (see
    /// [`Self::open_folds_at_cursor`]), so this is the floor under them, not a path
    /// the editor works from.
    fn cursor_window(&self, fonts: &Fonts, rect: Rect) -> Option<Layout> {
        let index = self.line_index.as_ref()?;
        let adjust = self.adjust();
        let active = self.reveal_range();
        let cursor_line = self.text.rope().byte_to_line(self.text.cursor());
        if self.fold_map.hides(cursor_line) {
            return None;
        }
        let span = self.page_lines(fonts, rect) + 4;
        let n = index.len();
        let start = cursor_line.saturating_sub(span);
        let end = (cursor_line + span + 1).min(n).max(start);
        let margin = self.top_margin();
        let seed = rect.y + margin + index.logical_top(start, adjust);
        let (left, wrap_width) = self.text_column(rect);
        let ctx = self.layout_ctx(fonts, active, wrap_width);
        Some(Layout::build_window(&ctx, left, seed, index, start, end))
    }

    /// The cursor byte offset paired with a window laid out around it, after
    /// refreshing the index. `None` only when the index is unavailable. The shared
    /// preamble of the keyboard cursor-motions.
    fn motion_window(&mut self, fonts: &Fonts, rect: Rect) -> Option<(Layout, usize)> {
        self.ensure_index(fonts, rect);
        let cursor = self.text.cursor();
        self.cursor_window(fonts, rect).map(|win| (win, cursor))
    }

    /// Scroll by `delta` px within the column `rect`, clamped to the content.
    /// Returns whether the offset changed (so the caller can mark a repaint).
    pub(crate) fn scroll_by(&mut self, fonts: &Fonts, rect: Rect, delta: i32) -> bool {
        // Only the content height (from the index) is needed to clamp; the visible
        // window rebuilds on the next frame at the new offset.
        self.ensure_index(fonts, rect);
        let sy = scroll::clamp(self.scroll_y + delta, self.content_height, rect.h);
        let moved = sy != self.scroll_y;
        self.scroll_y = sy;
        moved
    }

    /// Scroll the minimum to keep the caret visible after a cursor move; returns
    /// whether the offset changed. The caret's band comes from a window built
    /// around the cursor, so this works even when the cursor sits far outside the
    /// currently painted window.
    pub(crate) fn scroll_caret_into_view(&mut self, fonts: &Fonts, rect: Rect) -> bool {
        self.ensure_index(fonts, rect);
        let cursor = self.text.cursor();
        let Some(win) = self.cursor_window(fonts, rect) else {
            return false;
        };
        // The caret comes from a window built at absolute positions (the column top
        // baked in), but scroll::reveal works in content space against the pane's
        // scroll and content height, so drop the column top first.
        let (_, caret_top, caret_h) = win.caret(fonts, self.text.rope(), cursor);
        let sy = scroll::reveal(
            self.scroll_y,
            caret_top - rect.y,
            caret_h,
            rect.h,
            self.content_height,
            self.scale.px(MARGIN),
        );
        let moved = sy != self.scroll_y;
        self.scroll_y = sy;
        moved
    }

    /// Move the cursor `dir` lines (-1 up, +1 down), keeping a sticky goal x.
    pub(crate) fn move_vertical(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        dir: i32,
        extend: bool,
    ) -> bool {
        let Some((win, cursor)) = self.motion_window(fonts, rect) else {
            return false;
        };
        let (caret_x, _, _) = win.caret(fonts, self.text.rope(), cursor);
        let goal = self.goal_x.unwrap_or(caret_x as f32);
        let target = win.offset_vertical(fonts, self.text.rope(), cursor, dir, goal);
        self.goal_x = Some(goal);
        self.text.set_cursor_changed(target, extend)
    }

    /// Move the cursor to the start (`to_end = false`) or end of its visual line.
    pub(crate) fn move_line_edge(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        to_end: bool,
        extend: bool,
    ) -> bool {
        let Some((win, cursor)) = self.motion_window(fonts, rect) else {
            return false;
        };
        let (start, end) = win.line_bounds(cursor);
        let target = if to_end {
            end
        } else {
            // Smart Home. Visual bounds, so it works on wrapped rows too.
            let line = self.text.rope().slice(start..end).as_cow();
            smart_home_target(&line, start, end, cursor)
        };
        self.text.set_cursor_changed(target, extend)
    }

    /// Move the cursor one column-height up/down, keeping the sticky goal column.
    pub(crate) fn move_page(&mut self, fonts: &Fonts, rect: Rect, dir: i32, extend: bool) -> bool {
        let page_lines = self.page_lines(fonts, rect);
        let Some((win, cursor)) = self.motion_window(fonts, rect) else {
            return false;
        };
        let (caret_x, _, _) = win.caret(fonts, self.text.rope(), cursor);
        let goal = self.goal_x.unwrap_or(caret_x as f32);
        // Step a line at a time so each hop honors the goal column and the
        // varying per-line heights; stop early at the first or last line. The
        // cursor window spans a page plus slack, so a full page of steps stays
        // inside it.
        let mut target = cursor;
        for _ in 0..page_lines {
            let next = win.offset_vertical(fonts, self.text.rope(), target, dir, goal);
            if next == target {
                break;
            }
            target = next;
        }
        self.goal_x = Some(goal);
        self.text.set_cursor_changed(target, extend)
    }

    /// Fold or unfold the section the cursor sits in: the heading on the cursor's
    /// own line, else the nearest heading above it. Returns whether anything
    /// changed. A heading with no lines under it has no section, so nothing folds.
    pub(crate) fn toggle_fold_at_cursor(&mut self, fonts: &Fonts, rect: Rect) -> bool {
        self.ensure_index(fonts, rect);
        let Some(index) = self.line_index.as_ref() else {
            return false;
        };
        let line = self.text.rope().byte_to_line(self.text.cursor());
        let Some(heading) = fold::enclosing_heading(index, line) else {
            return false;
        };
        self.set_fold(heading)
    }

    /// Fold or unfold the heading whose logical line starts at buffer offset `ls`,
    /// the chevron's click target. Returns whether anything changed.
    pub(crate) fn toggle_fold_at(&mut self, fonts: &Fonts, rect: Rect, ls: usize) -> bool {
        self.ensure_index(fonts, rect);
        self.set_fold(self.text.rope().byte_to_line(ls))
    }

    /// Toggle the fold on heading `line` and settle the caret afterwards. The map is
    /// rebuilt immediately so the caret check sees the fold that just closed.
    fn set_fold(&mut self, line: usize) -> bool {
        if !self.folds.toggle(line) {
            return false;
        }
        self.fold_map_key = None;
        self.ensure_fold_map();
        self.lift_cursor_out_of_folds();
        true
    }

    /// Unfold every section in this document. Returns whether anything was folded.
    pub(crate) fn unfold_all(&mut self) -> bool {
        if !self.folds.clear() {
            return false;
        }
        self.fold_map_key = None;
        self.ensure_fold_map();
        true
    }

    /// Move the cursor onto the folded heading above it when the section it was in
    /// has just closed, so the caret never parks on text nobody can see. Reports
    /// whether the cursor moved.
    fn lift_cursor_out_of_folds(&mut self) -> bool {
        let rope = self.text.rope();
        let line = rope.byte_to_line(self.text.cursor());
        if !self.fold_map.hides(line) {
            return false;
        }
        let heading = self.fold_map.first_visible_at_or_before(line);
        let target = rope.line_content_range(heading).1;
        self.text.set_cursor_changed(target, false)
    }

    /// Open every fold hiding the cursor, so an edit that landed the caret inside a
    /// collapsed section puts what it wrote on screen. Pressing Enter on a folded
    /// heading is the case that matters: the line it opens is the section's own
    /// first line, so there is nowhere to put it that the fold does not hide.
    ///
    /// Each pass drops the outermost heading still hiding the cursor and re-resolves,
    /// which in turn opens a nested fold underneath it; the chain is at most one fold
    /// per heading level, and stops as soon as the cursor is visible, so a nested
    /// section the edit did not reach stays folded.
    pub(crate) fn open_folds_at_cursor(&mut self, fonts: &Fonts, rect: Rect) {
        // Only sections reach here. A frontmatter block hiding the caret cannot
        // happen: resolving what the document hides shows the block wherever the
        // caret is inside it, which is settled before this asks.
        if self.folds.is_empty() {
            return;
        }
        // The map has to answer for the text as the edit left it, anchors and all.
        self.ensure_index(fonts, rect);
        loop {
            let line = self.text.rope().byte_to_line(self.text.cursor());
            if !self.fold_map.hides(line) {
                return;
            }
            let heading = self.fold_map.first_visible_at_or_before(line);
            if !self.folds.open(heading) {
                return;
            }
            self.fold_map_key = None;
            self.ensure_fold_map();
        }
    }

    /// Step the cursor clear of a folded section it just walked into, continuing the
    /// direction it was traveling: forward lands on the first line past the fold,
    /// backward on the end of the heading that hides it. Arrowing over a folded
    /// heading therefore steps across the whole section rather than through its
    /// hidden text. Reports whether the cursor moved.
    ///
    /// A hidden frontmatter block is not stepped over: it is hidden only until the
    /// caret arrives, so arrowing back into it from the first line of the note is
    /// how you open it.
    pub(crate) fn step_over_folds(&mut self, forward: bool, extend: bool) -> bool {
        if self.fold_map.is_empty() {
            return false;
        }
        let rope = self.text.rope();
        let line = rope.byte_to_line(self.text.cursor());
        if !self.fold_map.steps_over(line) {
            return false;
        }
        let target = if forward {
            let out = self.fold_map.first_visible_at_or_after(line);
            if out >= rope.len_lines() {
                rope.len()
            } else {
                rope.line_to_byte(out)
            }
        } else {
            let heading = self.fold_map.first_visible_at_or_before(line);
            rope.line_content_range(heading).1
        };
        self.text.set_cursor_changed(target, extend)
    }

    /// The logical-line start of the heading whose fold chevron is under a window
    /// position, if any.
    pub(crate) fn fold_under_pointer(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> Option<usize> {
        let body_size = self.sizes.body;
        let (layout, _, y) = self.layout_at(fonts, rect, py)?;
        layout.fold_at(fonts, (px, y), body_size, layout.left() - rect.x)
    }

    /// How many visual lines make up a Page Up/Down jump in this column: its
    /// height in body line-heights, less one row of overlap, at least one.
    pub(crate) fn page_lines(&self, fonts: &Fonts, rect: Rect) -> usize {
        let line_height = fonts.metrics(self.sizes.body).line_height.max(1);
        (rect.h / line_height - 1).max(1) as usize
    }

    /// Content-space top for each current find match, from the index, so the tick
    /// strip places a match outside the painted window at its true position. Empty
    /// when find is closed or the index is not built. Call after `ensure_index`.
    pub(crate) fn find_tick_tops(&self) -> Vec<i32> {
        let Some(index) = self.line_index.as_ref() else {
            return Vec::new();
        };
        if !self.find.is_open() {
            return Vec::new();
        }
        let rope = self.text.rope();
        let adjust = self.adjust();
        let margin = self.top_margin();
        self.find
            .matches()
            .iter()
            .map(|&(start, _)| margin + index.logical_top(rope.byte_to_line(start), adjust))
            .collect()
    }

    /// Whether the cursor's logical line falls inside the painted window and is on
    /// screen at all, so a caret drawn from that window sits at the true position
    /// rather than a clamped fallback. Off-window (scrolled far away) or behind a
    /// fold means the caret is simply not drawn.
    pub(crate) fn cursor_in_window(&self) -> bool {
        let line = self.text.rope().byte_to_line(self.text.cursor());
        self.layout_band.0 <= line && line < self.layout_band.1 && !self.fold_map.hides(line)
    }

    /// This document's caret animation, for the app loop to read its flight state
    /// and retry deadline.
    pub(crate) fn caret_anim(&self) -> &CaretAnim {
        &self.caret_anim
    }

    /// This document's caret animation, for the frame builder to tick it.
    pub(crate) fn caret_anim_mut(&mut self) -> &mut CaretAnim {
        &mut self.caret_anim
    }

    /// Snap the caret to its live target on the next frame, so a focus, tab, or
    /// file-open change never resumes a stale mid-flight smear.
    pub(crate) fn request_caret_snap(&mut self) {
        self.caret_anim.request_snap();
    }

    /// The layout-space y for a window y inside this pane's column. The windowed
    /// layout is built at absolute positions (the column top and margin baked into
    /// its baselines by the seed), with the pane's scroll applied only at paint, so
    /// a hit-test recovers the layout frame by adding the scroll back. This mirrors
    /// the x side, where the raw window x is passed straight through (the column
    /// left is baked into the layout too); only y is scrolled.
    pub(crate) fn content_y(&self, py: f32) -> f32 {
        py + self.scroll_y as f32
    }

    /// Ensure the windowed layout covers `rect`, then return it (with the buffer
    /// rope, since the hit-tests need both) and the content-space y for the window
    /// position `py`. `None` when no layout could be built. The shared preamble of
    /// the pointer-query methods below; it hands back the rope so a caller need
    /// not re-borrow `self` (which the returned layout reference locks) to reach
    /// it.
    fn layout_at(&mut self, fonts: &Fonts, rect: Rect, py: f32) -> Option<(&Layout, &Rope, f32)> {
        self.ensure_layout(fonts, rect);
        let y = self.content_y(py);
        let layout = self.layout_cache.as_ref()?;
        Some((layout, self.text.rope(), y))
    }

    /// The byte offset under a window position within this pane's column.
    pub(crate) fn pointer_offset(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) -> usize {
        match self.layout_at(fonts, rect, py) {
            Some((layout, rope, y)) => layout.offset_at(fonts, rope, px, y),
            None => 0,
        }
    }

    /// Place the cursor (or, with `extend`, the selection's free end) at a window
    /// position within this pane's column, anchoring a drag-selection at the
    /// selection's fixed end so holding the button and moving extends from there.
    /// Returns whether the cursor moved.
    pub(crate) fn press_at(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
        extend: bool,
    ) -> bool {
        let Some((layout, rope, y)) = self.layout_at(fonts, rect, py) else {
            return false;
        };
        let offset = layout.offset_at(fonts, rope, px, y);
        let moved = self.text.set_cursor_changed(offset, extend);
        let anchor = self.text.selection_anchor();
        self.drag = Some(DragSelect::text((anchor, anchor), DragGrain::Char));
        moved
    }

    /// Put the caret at a window position within this pane's column, selecting
    /// nothing.
    pub(crate) fn caret_at(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) {
        let offset = self.pointer_offset(fonts, rect, px, py);
        self.text.set_cursor(offset, false);
    }

    /// A double-click press: select the word under the pointer and drag on by whole
    /// words, so a sweep keeps snapping to word bounds. Around a collapsed picture
    /// it selects the picture as a single click does, since a word of its hidden
    /// source would reveal it.
    pub(crate) fn press_word(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) {
        let offset = self.pointer_offset(fonts, rect, px, py);
        self.ensure_index(fonts, rect);
        let word = match self.collapsed_picture(self.text.rope().byte_to_line(offset)) {
            Some(_) => {
                self.text.set_cursor(offset, false);
                (offset, offset)
            }
            None => self.text.select_word_at(offset),
        };
        self.drag = Some(DragSelect::text(word, DragGrain::Word));
    }

    /// A triple-click press: select the line under the pointer and drag on by whole
    /// lines.
    pub(crate) fn press_line(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) {
        let offset = self.pointer_offset(fonts, rect, px, py);
        let line = self.text.select_line_at(offset);
        self.drag = Some(DragSelect::text(line, DragGrain::Line));
    }

    /// A press on a rendered horizontal rule: select the whole rule line (its
    /// `---` is collapsed, so there is no caret position between the markers to
    /// land on) and anchor the drag on it, so a sweep off the rule grows the
    /// selection out of it. Returns whether the press was the rule's.
    pub(crate) fn press_rule(&mut self, fonts: &Fonts, rect: Rect, py: f32) -> bool {
        let rule = {
            let Some((layout, _, y)) = self.layout_at(fonts, rect, py) else {
                return false;
            };
            layout.rule_at(fonts, y)
        };
        let Some((start, end)) = rule else {
            return false;
        };
        self.text.select_range(start, end);
        self.drag = Some(DragSelect::text((start, end), DragGrain::Char));
        true
    }

    /// Extend the live drag-selection to a window position within this pane's
    /// column. Returns whether anything changed; `false` with no drag in flight.
    pub(crate) fn drag_to(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) -> bool {
        let Some(drag) = self.drag else {
            return false;
        };
        let offset = {
            let Some((layout, rope, y)) = self.layout_at(fonts, rect, py) else {
                return false;
            };
            layout.offset_at(fonts, rope, px, y)
        };
        // A picture the press selected stays selected while the pointer stays on
        // its line: a drag has to leave the line before the text selection takes
        // over, so a jitter during the click does not turn the selected picture into
        // a selected line of collapsed source.
        if let Some(at) = drag.image
            && drag.holds(offset)
        {
            return self.text.set_cursor_changed(at, false);
        }
        self.text.drag_to(drag.anchor, offset, drag.grain)
    }

    /// Whether a pointer drag-selection is in flight in this pane.
    pub(crate) fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Let go of the drag-selection: the button came up, or another gesture (a
    /// followed link) took the press.
    pub(crate) fn end_drag(&mut self) {
        self.drag = None;
    }

    /// Let go of a drag-selection because the button came up, reporting whether one
    /// was in flight.
    ///
    /// A sweep by character that starts in a block marker takes the whole marker
    /// with it (see TextBuffer::include_block_marker). A double or triple click has
    /// asked for a word or a line, so it keeps the marker out.
    fn release_drag(&mut self) -> bool {
        let Some(drag) = self.drag.take() else {
            return false;
        };
        if drag.grain == DragGrain::Char {
            self.text.include_block_marker();
        }
        true
    }

    /// What the link under a window position opens, if its line is rendered (markup
    /// collapsed) and its destination is one the editor follows. An inline link and a
    /// bare URL both resolve here, since a bare URL is just the link whose text is its
    /// own destination.
    ///
    /// The pointer has to sit on the link's own glyphs. The empty space around them
    /// (the margins, the padding above the first line, the run-out past the end of a
    /// wrapped URL) is space the painter drew no link on, so a click there drops the
    /// caret rather than following it: a note that is mostly link stays a note
    /// you can edit.
    pub(crate) fn link_under_pointer(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> Option<Target> {
        self.ensure_layout(fonts, rect);
        let y = self.content_y(py);
        let (a0, a1) = self.reveal_range();
        let layout = self.layout_cache.as_ref()?;
        let row = layout.row_at(fonts, y)?;
        // A fenced code block is not parsed as inline markdown, so nothing in it is a
        // link however much it looks like one: a `curl https://…` renders as code and
        // must stay code when clicked.
        if row.code_block {
            return None;
        }
        let rope = self.text.rope();
        let (ls, le) = rope.line_content_range(rope.byte_to_line(row.start));
        // The revealed line shows its raw source, which the caret is editing.
        if a0 <= le && a1 >= ls {
            return None;
        }
        let content = rope.slice(ls..le).as_cow();
        let link = markdown::links(&content, &mut self.link_scratch)
            .into_iter()
            .find(|l| layout.span_hit(fonts, rope, row, (ls + l.text.0, ls + l.text.1), px, y))?;
        let dest = &content[link.dest.0..link.dest.1];
        let text = &content[link.text.0..link.text.1];
        target::resolve(dest, self.path.as_deref()).filter(|target| target.agrees_with(text))
    }

    /// The logical-line start of the rendered task checkbox under a window
    /// position, if any.
    pub(crate) fn checkbox_under_pointer(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> Option<usize> {
        let (layout, rope, y) = self.layout_at(fonts, rect, py)?;
        layout.checkbox_at(fonts, rope, px, y)
    }

    /// The logical-line start of the picture drawn under a window position, if
    /// any. Its corner button counts as the picture, since it sits on top of it.
    pub(crate) fn picture_under_pointer(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> Option<usize> {
        let (layout, _, y) = self.layout_at(fonts, rect, py)?;
        layout.image_at(fonts, px, y)
    }

    /// Handle a press on a picture's corner button or on the picture, and report
    /// which it was. The button toggles the raw source open, and closing it from
    /// inside puts the caret back on the picture. The picture is selected: the caret
    /// goes onto it, on its side above from the upper half and below from the lower,
    /// which also takes the caret out of any source it was editing; and a drag is
    /// anchored on its line so a sweep off the picture selects it along with the
    /// text it reaches. A caller counting clicks needs to know which it was, since
    /// only a second click on the picture opens it.
    pub(crate) fn image_press(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> ImagePress {
        let (button, picture, on) = {
            let Some((layout, rope, y)) = self.layout_at(fonts, rect, py) else {
                return ImagePress::Missed;
            };
            (
                layout.image_button_at(fonts, px, y),
                layout.image_at(fonts, px, y),
                layout.offset_at(fonts, rope, px, y),
            )
        };
        if let Some(ls) = button {
            self.toggle_raw_pin(ls);
            return ImagePress::Button;
        }
        let Some(ls) = picture else {
            return ImagePress::Missed;
        };
        let rope = self.text.rope();
        let line = rope.line_content_range(rope.byte_to_line(ls));
        self.raw_image = None;
        self.text.set_cursor(on, false);
        self.drag = Some(DragSelect::image(on, line));
        ImagePress::Picture
    }

    /// Open or close the source of the picture on the line starting at ls. Closing
    /// it with the caret in it puts the caret back on the picture, keeping the side
    /// above when the caret was at the source's start, so the picture shows
    /// selected again rather than the source staying open around the caret.
    fn toggle_raw_pin(&mut self, ls: usize) {
        if self.raw_image != Some(ls) {
            self.raw_image = Some(ls);
            return;
        }
        self.raw_image = None;
        let rope = self.text.rope();
        let cursor = self.text.cursor();
        let (start, end) = rope.line_content_range(rope.byte_to_line(ls));
        if (start..=end).contains(&cursor) {
            let on = if cursor == start { start } else { end };
            self.text.set_cursor(on, false);
        }
    }

    /// The logical-line start of the picture the caret is on, which selects it: a
    /// bare caret at the start or end of a collapsed picture's line. The caret there
    /// is not drawn; the picture shows a border and its corner button instead. Reads
    /// the index, which the caller has brought current.
    pub(crate) fn selected_picture(&self) -> Option<usize> {
        if self.text.selection().is_some() {
            return None;
        }
        let cursor = self.text.cursor();
        let (ls, le) = self.collapsed_picture(self.text.rope().byte_to_line(cursor))?;
        (cursor == ls || cursor == le).then_some(ls)
    }

    /// The content range ls..le of a logical line when it draws as a picture
    /// with its source collapsed, so the caret's only places on it are the line's
    /// start and end, the picture selected at either. Reads the index, which the
    /// caller has brought current.
    fn collapsed_picture(&self, line: usize) -> Option<(usize, usize)> {
        let index = self.line_index.as_ref()?;
        if index.image_extra(line) == 0 {
            return None;
        }
        let (ls, le) = self.text.rope().line_content_range(line);
        (self.raw_image != Some(ls)).then_some((ls, le))
    }

    /// The side the caret holds on the selected picture, if one is selected.
    fn picture_side(&mut self, fonts: &Fonts, rect: Rect) -> Option<PictureSide> {
        self.ensure_index(fonts, rect);
        let ls = self.selected_picture()?;
        Some(if self.text.cursor() == ls {
            PictureSide::Above
        } else {
            PictureSide::Below
        })
    }

    /// Insert typed or pasted text at the caret. On a selected picture the text
    /// goes on a line of its own, above or below the picture by the side the caret
    /// holds, so the picture's line stays a picture.
    pub(crate) fn insert_text(&mut self, fonts: &Fonts, rect: Rect, s: &str) {
        match self.picture_side(fonts, rect) {
            Some(side) => self.text.insert_line(s, side == PictureSide::Above),
            None => self.text.insert_str(s),
        }
    }

    /// Insert pasted text at the caret, placed as typed text is on a selected
    /// picture. On a quote line the paste stays in the quote.
    pub(crate) fn paste_text(&mut self, fonts: &Fonts, rect: Rect, s: &str) {
        match self.picture_side(fonts, rect) {
            Some(side) => self.text.insert_line(s, side == PictureSide::Above),
            None => self.text.paste_str(s),
        }
    }

    /// The Enter key. On a selected picture holding its side above, it opens an
    /// empty line above the picture and moves onto it, ready to type there.
    pub(crate) fn enter(&mut self, fonts: &Fonts, rect: Rect) -> bool {
        if self.picture_side(fonts, rect) == Some(PictureSide::Above) {
            self.text.insert_line("", true);
            return true;
        }
        self.text.enter()
    }

    /// Tab on a list item: nest it one level deeper, or outdent it. It goes no deeper
    /// than the layout would still draw it as an item.
    pub(crate) fn nest_list_item(&mut self, fonts: &Fonts, rect: Rect, outdent: bool) -> bool {
        self.ensure_index(fonts, rect);
        let Some(index) = self.line_index.as_ref() else {
            return false;
        };
        let rope = self.text.rope().clone();
        let line = rope.byte_to_line(self.text.cursor());
        index
            .nest_by(&rope, line, outdent)
            .is_some_and(|by| (self.text).move_list_item(by, |line| index.code_column(&rope, line)))
    }

    /// Tab over a selection spanning lines, and Shift+Tab over one or on a line that
    /// is no list item. A block holding items nests as the first of them does alone,
    /// and stays where that one has nothing to nest under.
    pub(crate) fn indent_block(&mut self, fonts: &Fonts, rect: Rect, outdent: bool) -> bool {
        self.ensure_index(fonts, rect);
        let Some(index) = self.line_index.as_ref() else {
            return false;
        };
        let rope = self.text.rope().clone();
        let (first, last) = self.text.block_lines();
        let mut items = (first..=last)
            .filter(|&line| self.text.line_is_list_item(line))
            .map(|line| index.nest_by(&rope, line, outdent))
            .peekable();
        let soft_tab = SOFT_TAB.len() as isize;
        let by = match (items.peek().is_some(), outdent) {
            (false, false) => Some(soft_tab),
            (false, true) => Some(-soft_tab),
            (true, false) => items.next().flatten(),
            // Items at the margin stay, and the first one that can move leads.
            (true, true) => (items.flatten().find(|&by| by < 0))
                .or(Some(-(markdown::LIST_INDENT_SPACES as isize))),
        };
        by.is_some_and(|by| (self.text).indent_block(by, |line| index.code_column(&rope, line)))
    }

    /// One of the delete keys. On a selected picture any of them removes the
    /// picture with its line. From a neighboring line, a delete that would reach a
    /// collapsed picture's line stops at the line break, and with nothing left to
    /// delete the caret goes onto the picture, selecting it; a second press then
    /// removes it. A partial delete would break the picture unseen and a join would
    /// turn it back into markdown. An empty line between still goes, since removing
    /// it leaves the picture's line as it was. Otherwise the plain delete runs.
    pub(crate) fn delete(&mut self, fonts: &Fonts, rect: Rect, key: DeleteKey) -> bool {
        let forward = matches!(key, DeleteKey::Forward | DeleteKey::WordForward);
        if self.picture_side(fonts, rect).is_some() {
            return self.delete_selected_picture(forward);
        }
        if let Some(changed) = self.delete_short_of_picture(fonts, rect, key) {
            return changed;
        }
        match key {
            DeleteKey::Back => self.text.backspace(),
            DeleteKey::Forward => self.text.delete_forward(),
            DeleteKey::WordBack => self.text.delete_word_back(),
            DeleteKey::WordForward => self.text.delete_word_forward(),
        }
    }

    /// Remove the selected picture and its line as one undo step. Backspace leaves
    /// the caret at the end of the line above, Delete at the start of the line
    /// below, each falling back to the other side at the document's edge.
    fn delete_selected_picture(&mut self, forward: bool) -> bool {
        let Some(ls) = self.selected_picture() else {
            return false;
        };
        let rope = self.text.rope();
        let le = rope.line_content_range(rope.byte_to_line(ls)).1;
        // The line goes with its own line break, or the one before it when it is
        // the last line.
        let (lo, hi) = if le < rope.len() {
            (ls, le + 1)
        } else {
            (ls.saturating_sub(1), le)
        };
        self.text.delete_range(lo, hi);
        let caret = if forward { lo } else { ls.saturating_sub(1) };
        self.text.set_cursor(caret, false);
        true
    }

    /// A delete from a bare caret on another line whose reach crosses into a
    /// collapsed picture's line: cut short at that line's break, or the caret onto
    /// the picture when nothing is left. None when the delete reaches no picture,
    /// or only removes the empty line the caret is on.
    fn delete_short_of_picture(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        key: DeleteKey,
    ) -> Option<bool> {
        if self.text.selection().is_some() {
            return None;
        }
        self.ensure_index(fonts, rect);
        let forward = matches!(key, DeleteKey::Forward | DeleteKey::WordForward);
        let word = matches!(key, DeleteKey::WordBack | DeleteKey::WordForward);
        let cursor = self.text.cursor();
        let reach = self.text.delete_target(forward, word);
        let rope = self.text.rope();
        let line = rope.byte_to_line(cursor);
        let (cs, ce) = rope.line_content_range(line);
        // The nearest collapsed picture between the caret's line and the reach.
        let picture = if forward {
            (line + 1..=rope.byte_to_line(reach)).find_map(|l| self.collapsed_picture(l))
        } else {
            (rope.byte_to_line(reach)..line)
                .rev()
                .find_map(|l| self.collapsed_picture(l))
        }?;
        if !word && cs == ce {
            return None;
        }
        let (ls, le) = picture;
        let (lo, hi) = if forward {
            (cursor, reach.min(ls - 1))
        } else {
            (reach.max(le + 1), cursor)
        };
        if lo >= hi {
            return Some(
                self.text
                    .set_cursor_changed(if forward { ls } else { le }, false),
            );
        }
        Some(self.text.delete_range(lo, hi))
    }

    /// A Left or Right step, by grapheme or by word, that treats a collapsed
    /// picture as one stop. A step onto the picture, or into its hidden source,
    /// selects it on the side it came from: Right arrives on its side below and
    /// Left on its side above, which is where typing then goes. The next step
    /// leaves it. Returns whether the cursor or selection changed.
    pub(crate) fn move_horizontal(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        forward: bool,
        word: bool,
        extend: bool,
    ) -> bool {
        self.ensure_index(fonts, rect);
        let from = self.text.cursor();
        let rope = self.text.rope();
        if let Some((ls, le)) = self
            .collapsed_picture(rope.byte_to_line(from))
            .filter(|&(ls, le)| from == ls || from == le)
        {
            let past = if forward {
                (le < rope.len()).then_some(le + 1)
            } else {
                ls.checked_sub(1)
            };
            return self.text.set_cursor_changed(past.unwrap_or(from), extend);
        }
        let moved = match (forward, word) {
            (false, false) => self.text.move_left(extend),
            (true, false) => self.text.move_right(extend),
            (false, true) => self.text.move_word_left(extend),
            (true, true) => self.text.move_word_right(extend),
        };
        moved | self.step_over_folds(forward, extend) | self.land_on_picture(forward, extend)
    }

    /// Settle a caret that came to rest on a collapsed picture's line onto the
    /// picture: on its side below when moving forward, above when moving back.
    /// Reads the index, which the caller has brought current. Returns whether the
    /// cursor or selection changed.
    pub(crate) fn land_on_picture(&mut self, forward: bool, extend: bool) -> bool {
        let cursor = self.text.cursor();
        let Some((ls, le)) = self.collapsed_picture(self.text.rope().byte_to_line(cursor)) else {
            return false;
        };
        self.text
            .set_cursor_changed(if forward { le } else { ls }, extend)
    }

    /// Close the source the corner button pinned open unless the caret is on its
    /// line: the pin holds while that source is being edited and closes once the
    /// caret leaves it. Returns whether it closed.
    pub(crate) fn settle_raw_pin(&mut self) -> bool {
        let Some(raw) = self.raw_image else {
            return false;
        };
        let rope = self.text.rope();
        if rope.line_to_byte(rope.byte_to_line(self.text.cursor())) == raw {
            return false;
        }
        self.raw_image = None;
        true
    }

    /// Whether a window position lands on the line whose source is pinned open, so
    /// a click there edits that source and keeps it open.
    pub(crate) fn pointer_on_pinned_source(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> bool {
        let Some(raw) = self.raw_image else {
            return false;
        };
        let offset = self.pointer_offset(fonts, rect, px, py);
        let rope = self.text.rope();
        rope.line_to_byte(rope.byte_to_line(offset)) == raw
    }

    /// Handle a press on a table's add-row / add-column hover strip: grow the table
    /// by a row or a column. Returns whether it was consumed.
    pub(crate) fn press_table_button(
        &mut self,
        fonts: &Fonts,
        rect: Rect,
        px: f32,
        py: f32,
    ) -> bool {
        let button = {
            let Some((layout, rope, y)) = self.layout_at(fonts, rect, py) else {
                return false;
            };
            layout.table_button_at(fonts, rope, px, y)
        };
        let Some(button) = button else {
            return false;
        };
        match button.kind {
            crate::layout::TableButtonKind::AddRow => self.text.add_table_row(button.block),
            crate::layout::TableButtonKind::AddColumn => self.text.add_table_column(button.block),
        }
    }

    /// The pointer shape for a window position within this pane: a hand over a
    /// link, checkbox, image button, or table add-row/add-column strip, the arrow
    /// over a picture, the I-beam elsewhere.
    pub(crate) fn cursor_shape_at(&mut self, fonts: &Fonts, rect: Rect, px: f32, py: f32) -> u32 {
        use wp_cursor_shape_device_v1::{SHAPE_DEFAULT, SHAPE_POINTER, SHAPE_TEXT};
        let over_link = self.link_under_pointer(fonts, rect, px, py).is_some();
        let over_checkbox = self.checkbox_under_pointer(fonts, rect, px, py).is_some();
        // A fold chevron is a control, not text, so the I-beam gives way over it the
        // way it does over a link or a checkbox.
        let over_fold = self.fold_under_pointer(fonts, rect, px, py).is_some();
        if over_link || over_checkbox || over_fold {
            return SHAPE_POINTER;
        }
        match self.layout_at(fonts, rect, py) {
            Some((layout, rope, y)) if layout.table_button_at(fonts, rope, px, y).is_some() => {
                SHAPE_POINTER
            }
            Some((layout, _, y)) if layout.image_button_at(fonts, px, y).is_some() => SHAPE_POINTER,
            Some((layout, _, y)) if layout.image_at(fonts, px, y).is_some() => SHAPE_DEFAULT,
            _ => SHAPE_TEXT,
        }
    }

    /// Arm or disarm drag auto-scroll from the pointer's distance to this
    /// column's top/bottom edge. The first arm seeds the tick deadline at now, so
    /// the first tick fires on the next [`Self::autoscroll_due`] check.
    pub(crate) fn update_autoscroll(&mut self, rect: Rect, py: f32) {
        let y = py as i32 - rect.y;
        let step = if y < AUTOSCROLL_MARGIN {
            -AUTOSCROLL_STEP
        } else if y > rect.h - AUTOSCROLL_MARGIN {
            AUTOSCROLL_STEP
        } else {
            0
        };
        if step == 0 {
            self.disarm_autoscroll();
        } else {
            self.autoscroll = step;
            self.autoscroll_at.get_or_insert_with(Instant::now);
        }
    }

    /// Stop drag auto-scroll: no step, no pending tick.
    pub(crate) fn disarm_autoscroll(&mut self) {
        self.autoscroll = 0;
        self.autoscroll_at = None;
    }

    /// The scroll step if an auto-scroll tick is due at `now`, advancing the
    /// deadline by one [`AUTOSCROLL_INTERVAL`]; `None` while disarmed or before
    /// the next tick is due.
    pub(crate) fn autoscroll_due(&mut self, now: Instant) -> Option<i32> {
        if self.autoscroll == 0 {
            return None;
        }
        let at = self.autoscroll_at?;
        if at > now {
            return None;
        }
        self.autoscroll_at = Some(now + AUTOSCROLL_INTERVAL);
        Some(self.autoscroll)
    }
}

/// The two columns' aligned layout is memoized on the geometry it was built for: the
/// old and new text-area widths (a resize or a split-ratio drag changes them), the text
/// sizes, and the display scale. A scroll leaves all of these unchanged and reuses the
/// layout; only the visible window shifts.
type DiffLayoutKey = (i32, i32, TextSizes, u32);

/// The two text rectangles a [`DiffView`] lays its columns into: the old (left) and the
/// new (right). Each is the text area only, its line-number gutter already carved off.
/// The renderer computes these; the view lays out to them so the tinted words land where
/// they are drawn.
#[derive(Clone, Copy)]
pub(crate) struct DiffColumns {
    pub(crate) old_text: Rect,
    pub(crate) new_text: Rect,
}

/// One side of one aligned row: whether this side has a line here, whether that line is
/// a change (tinted and accented) rather than carried through, its content height within
/// the band, its 1-based line number, and the first visual row's baseline (for the
/// gutter number). An absent cell (`!present`) is the empty half of a one-sided change,
/// which the renderer hatches.
#[derive(Clone, Copy)]
pub(crate) struct DiffCell {
    pub(crate) present: bool,
    pub(crate) changed: bool,
    pub(crate) height: i32,
    pub(crate) number: usize,
    pub(crate) baseline: i32,
}

impl DiffCell {
    const ABSENT: DiffCell = DiffCell {
        present: false,
        changed: false,
        height: 0,
        number: 0,
        baseline: 0,
    };
}

/// One aligned row of the diff: the content-space band both columns share, and each
/// side's cell within it. The old and new lines of a row sit at the same `y` so a change
/// reads straight across the divider; the taller side sets the band height and the
/// shorter side leaves the surplus blank (a changed pair) or hatched (a one-sided
/// change).
#[derive(Clone, Copy)]
pub(crate) struct DiffBand {
    pub(crate) y: i32,
    pub(crate) height: i32,
    pub(crate) old: DiffCell,
    pub(crate) new: DiffCell,
}

/// A side-by-side diff shown in its own tab: the old text on the left, the new on the
/// right, aligned line for line so a change reads across the divider. It is a pure
/// function of the two texts (the line and word diffs decide the tint; nothing massages
/// the tool's answer), and it remembers only what an accept needs: the source document,
/// the span it replaces, the version that span was captured at, and the revised text to
/// write. Accept applies that edit to the source wherever its tab now sits; reject just
/// closes this one.
pub(crate) struct DiffView {
    /// The document this diff applies back to, named by id so it is found after a tab
    /// move or reorder, or known to be gone.
    source: DocId,
    /// The byte range in the source the revised text replaces.
    span: (usize, usize),
    /// The source's content version when the action ran. A later version means the note
    /// changed underneath, so the span is stale and accept is refused.
    version: u64,
    /// What accept writes over `span`: the tool's answer verbatim.
    revised: String,
    /// The action's name, shown as the tab's title.
    label: &'static str,
    /// The two sides as ropes: `old` is the original fragment, `new` the revision.
    old: Rope,
    new: Rope,
    /// The removed word ranges in `old` and the added word ranges in `new`, tinted red
    /// on the left and green on the right. A one-sided line contributes its whole range
    /// (it is wholly added or removed); a changed pair contributes only its edited words.
    deletes: Vec<(usize, usize)>,
    inserts: Vec<(usize, usize)>,
    /// The line alignment: one row per aligned old/new line pair.
    rows: Vec<crate::ai::DiffRow>,
    /// The shared vertical scroll, applied to both sides so they move together.
    pub(crate) scroll_y: i32,
    /// The scrollable extent (aligned content plus top and bottom margin), for the
    /// shared scroll clamp and the column scrollbar. Refreshed with the layout.
    content_height: i32,
    /// The two columns' laid-out text, each line nudged to the row band both columns
    /// share. `None` until first built; rebuilt on a resize, reused on a scroll.
    old_layout: Option<Layout>,
    new_layout: Option<Layout>,
    /// The aligned row bands, in reading order, alongside the layouts they were placed
    /// under, so the renderer draws the tints, hatching, and gutter numbers.
    bands: Vec<DiffBand>,
    layout_key: Option<DiffLayoutKey>,
    /// An empty image store: a prose fragment carries no pictures to decode, so an
    /// image line (rare in a selection) lays out as its raw source text.
    images: ImageStore,
}

impl DiffView {
    /// Build a diff of `old` into `revised`, targeting document `source` at `span`
    /// (captured at content `version`). The line and word diffs run once here; the
    /// layout builds lazily on the first frame that knows the column geometry.
    pub(crate) fn new(
        source: DocId,
        span: (usize, usize),
        version: u64,
        old: String,
        revised: String,
        label: &'static str,
    ) -> Self {
        let rows = crate::ai::line_diff(&old, &revised);
        let (deletes, inserts) = diff_word_ranges(&old, &revised, &rows);
        Self {
            source,
            span,
            version,
            old: Rope::from_str(&old),
            new: Rope::from_str(&revised),
            revised,
            label,
            deletes,
            inserts,
            rows,
            scroll_y: 0,
            content_height: 0,
            old_layout: None,
            new_layout: None,
            bands: Vec::new(),
            layout_key: None,
            images: ImageStore::new(None),
        }
    }

    /// The document this diff applies to, the range it replaces, the version that range
    /// was captured at, and the text to write. The app resolves the source by id, checks
    /// the version still matches, and splices `revised` over `span` as one undo step.
    pub(crate) fn apply(&self) -> (DocId, (usize, usize), u64, &str) {
        (self.source, self.span, self.version, &self.revised)
    }

    /// Build or refresh the aligned layout for the geometry in `cols`, and refresh the
    /// content height and row bands. Each side is laid out on its own, then every line is
    /// nudged so the two columns share one row band per aligned line pair. Keyed on the
    /// geometry, so a scroll reuses the cached layout and a resize rebuilds it. Called
    /// each frame before the view is drawn.
    pub(crate) fn ensure_layouts(
        &mut self,
        fonts: &Fonts,
        cols: &DiffColumns,
        scale: Scale,
        sizes: impl Into<TextSizes>,
    ) {
        let sizes = sizes.into();
        let key = (cols.old_text.w, cols.new_text.w, sizes, scale.factor_120());
        if self.layout_key == Some(key) {
            return;
        }
        let margin = scale.px(DIFF_MARGIN);
        let build = |rope: &Rope, rect: Rect| {
            let ctx = LayoutCtx::new(
                fonts,
                rope,
                (rect.w - 2 * margin).max(0),
                sizes,
                NO_REVEAL,
                &self.images,
                ImageUi::default(),
                FoldMap::NONE,
                scale,
            );
            Layout::build_with_images(&ctx, rect.x + margin, rect.y + margin)
        };
        let mut old_layout = build(&self.old, cols.old_text);
        let mut new_layout = build(&self.new, cols.new_text);

        // Group each side into its logical lines, then walk the aligned rows: each row's
        // band is as tall as its taller side, and every line is shifted so its box top
        // lands at the band both columns share.
        let old_groups = logical_groups(old_layout.lines(), fonts);
        let new_groups = logical_groups(new_layout.lines(), fonts);
        let mut old_shift = vec![0i32; old_layout.lines().len()];
        let mut new_shift = vec![0i32; new_layout.lines().len()];
        let mut bands = Vec::with_capacity(self.rows.len());
        // The bands are placed in the same window space the raw layouts were built in
        // (both columns start at the pane's top plus a margin), so a scroll of 0 shows
        // the first line a margin below the pane top, as the document view does.
        let top = cols.old_text.y + margin;
        let mut y = top;
        for row in &self.rows {
            let old_g = row.old.and_then(|i| old_groups.get(i)).copied();
            let new_g = row.new.and_then(|j| new_groups.get(j)).copied();
            let band_h = old_g
                .map_or(0, |g| g.height)
                .max(new_g.map_or(0, |g| g.height));
            let cell =
                |group: Option<LineGroup>, number: Option<usize>, shift: &mut [i32]| -> DiffCell {
                    match (group, number) {
                        (Some(g), Some(idx)) => {
                            let dy = y - g.top;
                            for s in shift.iter_mut().take(g.last + 1).skip(g.first) {
                                *s = dy;
                            }
                            DiffCell {
                                present: true,
                                changed: row.changed,
                                height: g.height,
                                number: idx + 1,
                                baseline: g.baseline + dy,
                            }
                        }
                        _ => DiffCell::ABSENT,
                    }
                };
            let old = cell(old_g, row.old, &mut old_shift);
            let new = cell(new_g, row.new, &mut new_shift);
            bands.push(DiffBand {
                y,
                height: band_h,
                old,
                new,
            });
            y += band_h;
        }
        // The scrollable extent runs from the pane top to the last band's bottom, plus a
        // margin each end (the top margin is the gap from the pane top to the first band).
        let content_height = (y - cols.old_text.y) + margin;
        old_layout.shift_baselines(&old_shift, content_height);
        new_layout.shift_baselines(&new_shift, content_height);

        self.content_height = content_height;
        self.bands = bands;
        self.old_layout = Some(old_layout);
        self.new_layout = Some(new_layout);
        self.layout_key = Some(key);
    }

    /// The scrollable extent, for the scroll clamp and the scrollbar.
    pub(crate) fn content_height(&self) -> i32 {
        self.content_height
    }

    /// The aligned row bands, for the tints, hatching, and gutter numbers.
    pub(crate) fn bands(&self) -> &[DiffBand] {
        &self.bands
    }

    /// The old side (removed words tinted), or `None` before the first
    /// [`Self::ensure_layouts`].
    pub(crate) fn old_side(&self) -> Option<DiffSide<'_>> {
        self.old_layout.as_ref().map(|layout| DiffSide {
            layout,
            rope: &self.old,
            ranges: &self.deletes,
        })
    }

    /// The new side (added words tinted).
    pub(crate) fn new_side(&self) -> Option<DiffSide<'_>> {
        self.new_layout.as_ref().map(|layout| DiffSide {
            layout,
            rope: &self.new,
            ranges: &self.inserts,
        })
    }
}

/// One logical line's placement within a laid-out side: the visual-row range it spans
/// (`[first, last]`, inclusive), its box top, its first row's baseline, and its total
/// height. The diff alignment shifts each group as a unit onto its row band.
#[derive(Clone, Copy)]
struct LineGroup {
    first: usize,
    last: usize,
    top: i32,
    baseline: i32,
    height: i32,
}

/// Group a side's visual lines into logical lines, one [`LineGroup`] per `'\n'`-
/// delimited line (matching [`crate::ai::line_diff`]'s split). A logical line ends at
/// the first row whose hard break follows it, or at the last row of the layout.
fn logical_groups(lines: &[VisualLine], fonts: &Fonts) -> Vec<LineGroup> {
    let mut groups = Vec::new();
    let mut first = 0;
    for (i, line) in lines.iter().enumerate() {
        if !(line.hard || i + 1 == lines.len()) {
            continue;
        }
        let seed = &lines[first];
        let top = seed.baseline - fonts.metrics(seed.size).ascent;
        let height = lines[first..=i]
            .iter()
            .map(|l| row_box_height(l, fonts))
            .sum();
        groups.push(LineGroup {
            first,
            last: i,
            top,
            baseline: seed.baseline,
            height,
        });
        first = i + 1;
    }
    groups
}

/// A visual line's box height, the baseline-to-next advance the layout stacked it by: an
/// image or table row's taller box, else the line-height of its font size.
fn row_box_height(line: &VisualLine, fonts: &Fonts) -> i32 {
    if let Some(img) = &line.image {
        img.box_height()
    } else if let Some(table) = &line.table {
        table.box_height()
    } else {
        fonts.metrics(line.size).line_height
    }
}

/// The word ranges to tint over each side, from the aligned rows: a changed pair (both
/// lines present) contributes only the words that differ, while a one-sided line (wholly
/// added or removed) contributes its whole extent. Ranges are byte offsets into `old`
/// and `new`, the space the layout and its tinting read.
fn diff_word_ranges(
    old: &str,
    new: &str,
    rows: &[crate::ai::DiffRow],
) -> (crate::ai::WordRanges, crate::ai::WordRanges) {
    let old_spans = line_spans(old);
    let new_spans = line_spans(new);
    let (mut deletes, mut inserts) = (Vec::new(), Vec::new());
    for row in rows {
        if !row.changed {
            continue;
        }
        let old_line = row.old.map(|i| old_spans[i]);
        let new_line = row.new.map(|j| new_spans[j]);
        match (old_line, new_line) {
            (Some((os, oe)), Some((ns, ne))) => {
                // A changed pair: tint only the words that differ, shifted into each
                // side's byte space.
                let (dels, inss) = crate::ai::side_ranges(&old[os..oe], &new[ns..ne]);
                deletes.extend(dels.into_iter().map(|(a, b)| (os + a, os + b)));
                inserts.extend(inss.into_iter().map(|(a, b)| (ns + a, ns + b)));
            }
            (Some(span), None) => deletes.push(span),
            (None, Some(span)) => inserts.push(span),
            (None, None) => {}
        }
    }
    (deletes, inserts)
}

/// The byte range of each `'\n'`-delimited line in `s` (the newline excluded), matching
/// the logical lines [`crate::ai::line_diff`] indexes.
fn line_spans(s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    for (i, b) in s.bytes().enumerate() {
        if b == b'\n' {
            spans.push((start, i));
            start = i + 1;
        }
    }
    spans.push((start, s.len()));
    spans
}

/// One side of a diff for the renderer: its laid-out text, the rope it was built from,
/// and the changed word ranges to tint (removed on the old side, added on the new).
pub(crate) struct DiffSide<'a> {
    pub(crate) layout: &'a Layout,
    pub(crate) rope: &'a Rope,
    pub(crate) ranges: &'a [(usize, usize)],
}

/// What a tab shows. Tabs are managed uniformly by [`PaneGroup`] (order, active tab,
/// open/close/move); only the content varies: a document, or a side-by-side diff
/// awaiting accept or reject. Both are heavy, so each is boxed to keep a `Tab` (and the
/// `Vec<Tab>` a pane holds) a small tagged pointer.
pub(crate) enum TabContent {
    Doc(Box<EditorPane>),
    Diff(Box<DiffView>),
}

/// One tab as the strip reads it: what to draw, without the content behind it. The
/// label borrows from the tab (a document's path, a review's own label), so a frame
/// composes the strip without building a string per tab.
#[derive(Clone, Copy)]
pub(crate) struct TabView<'a> {
    pub label: &'a str,
    /// Whether the tab holds text that no autosave will write, which puts the unsaved
    /// dot before its label.
    pub unsaved: bool,
    /// How the tab holds its place: a pinned tab takes the compact width and wears
    /// a pin badge in its close slot, and a preview draws its label in italics.
    pub hold: Hold,
    /// Whether the tab's file is no longer on disk, which strikes its label through.
    pub gone: bool,
}

/// How a tab holds its place in its pane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Opened from the tree and not yet worked in. The next open from the tree takes
    /// its place, and a pane has at most one.
    Preview,
    /// Stays until closed.
    #[default]
    Open,
    /// Kept where it is and guarded against the click and the Ctrl+W that would
    /// otherwise close it.
    Pinned,
}

/// How an open asks for its note: as the pane's preview, which the next preview
/// open replaces, or as a tab that stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Opening {
    Preview,
    Keep,
}

/// One tab: its content, kept apart from the strip identity (the title and unsaved
/// dot the strip draws) so a pane can hold a view that is not a document. The content
/// answers what the strip needs through [`Self::title`] and [`Self::is_dirty`].
pub(crate) struct Tab {
    content: TabContent,
    /// Only a document tab is ever pinned or a preview; a diff review is transient
    /// and always Open. Persisted with the tab.
    hold: Hold,
}

impl Tab {
    /// A document tab.
    fn doc(doc: EditorPane, hold: Hold) -> Self {
        Self {
            content: TabContent::Doc(Box::new(doc)),
            hold,
        }
    }

    /// A diff tab: a side-by-side review awaiting accept or reject.
    fn diff(view: DiffView) -> Self {
        Self {
            content: TabContent::Diff(Box::new(view)),
            hold: Hold::Open,
        }
    }

    /// The document this tab holds, when it holds one (not a diff).
    fn as_doc(&self) -> Option<&EditorPane> {
        match &self.content {
            TabContent::Doc(doc) => Some(doc),
            TabContent::Diff(_) => None,
        }
    }

    fn as_doc_mut(&mut self) -> Option<&mut EditorPane> {
        match &mut self.content {
            TabContent::Doc(doc) => Some(doc),
            TabContent::Diff(_) => None,
        }
    }

    /// The diff this tab shows, when it is a diff tab.
    fn as_diff(&self) -> Option<&DiffView> {
        match &self.content {
            TabContent::Diff(view) => Some(view),
            TabContent::Doc(_) => None,
        }
    }

    fn as_diff_mut(&mut self) -> Option<&mut DiffView> {
        match &mut self.content {
            TabContent::Diff(view) => Some(view),
            TabContent::Doc(_) => None,
        }
    }

    /// The document, consuming the tab, for a tab dragged out of the pane. A diff tab
    /// yields nothing: it is transient and never re-homed.
    fn into_doc(self) -> Option<EditorPane> {
        match self.content {
            TabContent::Doc(doc) => Some(*doc),
            TabContent::Diff(_) => None,
        }
    }

    /// The label the tab strip draws, borrowed from the document's path (or the
    /// review's own label), so a frame does not build a string per tab.
    fn title(&self) -> &str {
        match &self.content {
            TabContent::Doc(doc) => doc.tab_name(),
            TabContent::Diff(view) => view.label,
        }
    }

    /// Whether the tab holds text that stays unsaved until the user acts. Edits the
    /// autosave has in hand do not count. A diff carries no file.
    fn is_unsaved(&self) -> bool {
        self.as_doc().is_some_and(EditorPane::is_at_risk)
    }

    /// Whether the tab's file is no longer on disk. A diff carries no file.
    fn is_gone(&self) -> bool {
        self.as_doc().is_some_and(EditorPane::file_gone)
    }

    /// Whether the tab is a preview whose document has been worked in: edited, or
    /// with a save out. Such a tab is kept rather than replaced.
    fn is_worked_preview(&self) -> bool {
        self.hold == Hold::Preview
            && self
                .as_doc()
                .is_some_and(|doc| doc.text.is_modified() || doc.saving())
    }
}

/// One content pane as a stack of open tabs with one active. A pane may hold no tabs
/// at all (nothing open), in which case it shows an empty column and a bare tab strip
/// with just the new-tab button. The group forwards to its active tab's *document*
/// (via [`Deref`]), so a document tab is simply "the pane" to every caller that edits,
/// scrolls, or hit-tests it; tab management and the DPI fan-out are group-level. The
/// deref stays total, an empty pane, or a non-document active tab, forwards to a
/// scratch `placeholder` document that is never drawn, so editing it is a harmless
/// no-op.
pub(crate) struct PaneGroup {
    tabs: Vec<Tab>,
    active: usize,
    /// The document an empty pane's deref targets, so the `pane.field` sites stay
    /// panic-free with no tabs open. Never painted.
    placeholder: EditorPane,
    /// The display scale, text sizes and side padding the group lays out at, which every
    /// tab that opens in it takes.
    scale: Scale,
    sizes: TextSizes,
    padding: i32,
    /// The vault root every tab resolves wikilink embeds against, stamped onto each
    /// document as it opens so a `![[name]]` finds its picture. `None` outside a
    /// vault (a bare file argument with no session root).
    vault: Option<PathBuf>,
    /// The column's overlay scrollbar. It belongs to the column rather than to a
    /// document, so switching tabs slides the same bar onto the new document's scroll
    /// instead of resurrecting the one the old tab left half-faded.
    pub(crate) scrollbar: Scrollbar,
    /// The next document id this pane mints, stepped by two from a per-pane residue so
    /// the two panes' ids never collide and a tab dragged across the split keeps its
    /// own. See [`Self::mint_id`].
    next_id: u64,
}

impl PaneGroup {
    /// A pane with nothing open (no tabs), minting ids from `seed`. The two panes seed
    /// from distinct residues (0 and 1) and every id steps by two, so their documents
    /// are globally distinguishable.
    pub(crate) fn with_seed(seed: u64) -> Self {
        Self {
            tabs: Vec::new(),
            active: 0,
            placeholder: EditorPane::empty(),
            scale: Scale::ONE,
            sizes: FONT_SIZE.into(),
            padding: MARGIN,
            vault: None,
            scrollbar: Scrollbar::default(),
            next_id: seed,
        }
    }

    /// A pane with nothing open, seeded to mint even ids. A test convenience for a
    /// single-pane context; the app builds both panes through [`Self::with_seed`] so
    /// the second seeds odd.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self::with_seed(0)
    }

    /// Mint the next id for a document this pane opens, stepping the counter by two so
    /// the sibling pane (seeded to the other residue) can never mint the same value.
    fn mint_id(&mut self) -> DocId {
        let id = DocId(self.next_id);
        self.next_id += 2;
        id
    }

    /// Stamp `doc` with a fresh id and append it as a tab, returning its index. The one
    /// place a brand-new document joins the pane, so id assignment lives here rather
    /// than at each call site. A tab arriving from the sibling pane (see
    /// [`Self::insert_tab`]) keeps the id it was already stamped with.
    fn push_doc(&mut self, mut doc: EditorPane, hold: Hold) -> usize {
        doc.id = self.mint_id();
        self.tabs.push(Tab::doc(doc, hold));
        self.tabs.len() - 1
    }

    /// The active tab index (0 and meaningless when the pane has no tabs).
    pub(crate) fn active_index(&self) -> usize {
        self.active
    }

    /// The number of open tabs, for laying out and scrolling the tab strip.
    pub(crate) fn tab_count(&self) -> usize {
        self.tabs.len()
    }

    /// Whether the pane has any open tab. An empty pane paints no content and no
    /// caret, and its title falls back to the app name.
    pub(crate) fn has_tabs(&self) -> bool {
        !self.tabs.is_empty()
    }

    /// The active document, or the placeholder when the pane is empty or its active
    /// tab is not a document. Most callers reach it implicitly through [`Deref`]; this
    /// explicit borrow is for the few sites that mutate one field while reading
    /// another, which a deref cannot split into disjoint borrows.
    pub(crate) fn active_doc_mut(&mut self) -> &mut EditorPane {
        self.tabs
            .get_mut(self.active)
            .and_then(Tab::as_doc_mut)
            .unwrap_or(&mut self.placeholder)
    }

    /// Open `view` as a diff tab and focus it. It lands directly after the document it
    /// reviews when that document is in this pane, else at the end, so the review sits
    /// beside its source.
    pub(crate) fn open_diff(&mut self, view: DiffView) {
        let source = view.apply().0;
        let at = self
            .tabs
            .iter()
            .position(|t| t.as_doc().is_some_and(|d| d.id == source))
            .map_or(self.tabs.len(), |i| i + 1);
        self.tabs.insert(at, Tab::diff(view));
        self.active = at;
    }

    /// Whether the active tab is a diff review rather than a document, so the frame
    /// draws the two columns and the keyboard resolves accept or reject.
    pub(crate) fn active_is_diff(&self) -> bool {
        self.tabs
            .get(self.active)
            .is_some_and(|t| t.as_diff().is_some())
    }

    /// Whether tab `i` is a diff review. A diff tab is transient and re-homes to no
    /// document, so a cross-split drag leaves it where it is (see the tab-drag path).
    pub(crate) fn tab_is_diff(&self, i: usize) -> bool {
        self.tabs.get(i).is_some_and(|t| t.as_diff().is_some())
    }

    /// The file tab i holds, or None for a diff review and a note without a file.
    pub(crate) fn tab_path(&self, i: usize) -> Option<&Path> {
        self.tabs.get(i)?.as_doc()?.path.as_deref()
    }

    /// The active diff review, when the active tab is one.
    pub(crate) fn active_diff(&self) -> Option<&DiffView> {
        self.tabs.get(self.active).and_then(Tab::as_diff)
    }

    /// The active diff review mutably, for refreshing its layouts and scroll.
    pub(crate) fn active_diff_mut(&mut self) -> Option<&mut DiffView> {
        self.tabs.get_mut(self.active).and_then(Tab::as_diff_mut)
    }

    /// The document with id `id`, if a tab in this pane holds it, for a diff applying
    /// its edit back to its source.
    pub(crate) fn doc_by_id_mut(&mut self, id: DocId) -> Option<&mut EditorPane> {
        self.docs_mut().find(|d| d.id == id)
    }

    /// Focus the tab holding document `id`, snapping its caret, and report whether it
    /// was found here.
    pub(crate) fn focus_doc(&mut self, id: DocId) -> bool {
        let Some(i) = self
            .tabs
            .iter()
            .position(|t| t.as_doc().is_some_and(|d| d.id == id))
        else {
            return false;
        };
        self.active = i;
        self.active_doc_mut().request_caret_snap();
        true
    }

    /// Close tab i. A document whose text is at risk keeps its tab and is asked
    /// about; one with edits to write leaves with its save; any other closes.
    pub(crate) fn close_tab(&mut self, i: usize) -> Closing {
        if let Some(doc) = self.tabs.get_mut(i).and_then(Tab::as_doc_mut) {
            if let Some(item) = Item::of(doc) {
                return Closing::Ask(item);
            }
            doc.want_save();
            if doc.saving() {
                return self
                    .detach(i)
                    .map_or(Closing::Closed, |doc| Closing::Departs(Box::new(doc)));
            }
        }
        self.close(i);
        Closing::Closed
    }

    /// Carry out the answer to a close that asked about asked: Save writes the text
    /// anyway and the document leaves with that save, Discard closes the tab,
    /// Cancel leaves it. A risk that arrived meanwhile is asked about next, unless
    /// it is the file being gone, which this save makes again.
    pub(crate) fn answer_close(&mut self, asked: &Item, choice: Choice) -> Closing {
        let Some(i) = self
            .tabs
            .iter()
            .position(|t| t.as_doc().is_some_and(|d| d.id == asked.doc))
        else {
            return Closing::Kept;
        };
        match choice {
            Choice::Cancel => Closing::Kept,
            Choice::Discard => {
                self.close(i);
                Closing::Closed
            }
            Choice::Save => {
                let Some(doc) = self.tabs.get_mut(i).and_then(Tab::as_doc_mut) else {
                    return Closing::Kept;
                };
                match asked.risk {
                    AtRisk::Changed => {
                        if doc.conflict == Some(DiskConflict::Changed) {
                            doc.keep_mine();
                        }
                    }
                    AtRisk::SaveFailed(_) => doc.save_error = None,
                    AtRisk::Scratch | AtRisk::Deleted | AtRisk::Saving => {}
                }
                let settled = [&asked.risk, &AtRisk::Deleted];
                if let Some(item) = Item::of(doc).filter(|item| !settled.contains(&&item.risk)) {
                    return Closing::Ask(item);
                }
                doc.save_on_request();
                if doc.saving() {
                    return self
                        .detach(i)
                        .map_or(Closing::Closed, |doc| Closing::Departs(Box::new(doc)));
                }
                self.close(i);
                Closing::Closed
            }
        }
    }

    /// Ask for every document with unsaved edits to be written, and report whether
    /// any save is now wanted.
    pub(crate) fn want_saves(&mut self) -> bool {
        let mut wanted = false;
        for doc in self.docs_mut() {
            wanted |= doc.want_save();
        }
        wanted
    }

    /// Whether any tab's text changed since this was last asked, and whether any
    /// holds text a save would write. A tab undone to its saved text while a save
    /// is out holds some: the disk has the other text once that save lands.
    pub(crate) fn poll_unsaved(&mut self) -> (bool, bool) {
        let mut edited = false;
        let mut unsaved = false;
        for doc in self.docs_mut() {
            edited |= doc.poll_edited();
            unsaved |= doc.would_write(SaveWant::Auto);
        }
        (edited, unsaved)
    }

    /// Close the active tab, if there is one. Used to dismiss a resolved diff review.
    pub(crate) fn close_active(&mut self) {
        if self.active < self.tabs.len() {
            self.close(self.active);
        }
    }

    /// Each tab as the strip sees it, in order. Borrowed, so composing a frame costs
    /// no string per tab.
    pub(crate) fn tab_views(&self) -> impl Iterator<Item = TabView<'_>> {
        self.tabs.iter().map(|t| TabView {
            label: t.title(),
            unsaved: t.is_unsaved(),
            hold: t.hold,
            gone: t.is_gone(),
        })
    }

    /// Whether tab `i` is pinned. An out-of-range index reads as unpinned, so a
    /// close or a Ctrl+W on a pane with no tabs falls through to its normal no-op.
    pub(crate) fn is_pinned(&self, i: usize) -> bool {
        self.tabs.get(i).is_some_and(|t| t.hold == Hold::Pinned)
    }

    /// Pin tab `i`, or unpin it when it is pinned. Pinning a preview keeps it, and
    /// an unpinned tab is Open. A diff review is transient and never re-homed, so it
    /// is never pinned; the toggle ignores one (and any out-of-range index).
    pub(crate) fn toggle_pin(&mut self, i: usize) {
        if let Some(tab) = self.tabs.get_mut(i)
            && tab.as_doc().is_some()
        {
            tab.hold = match tab.hold {
                Hold::Pinned => Hold::Open,
                Hold::Preview | Hold::Open => Hold::Pinned,
            };
        }
    }

    /// Set tab `i`'s pin, for carrying a pin across the split when a tab is dragged
    /// into this pane (where it arrives Open).
    pub(crate) fn set_pinned(&mut self, i: usize, pinned: bool) {
        if let Some(tab) = self.tabs.get_mut(i)
            && tab.as_doc().is_some()
        {
            if pinned {
                tab.hold = Hold::Pinned;
            } else if tab.hold == Hold::Pinned {
                tab.hold = Hold::Open;
            }
        }
    }

    /// Keep tab `i` when it is the preview, so the next preview open leaves it.
    /// Reports whether it was one.
    pub(crate) fn keep(&mut self, i: usize) -> bool {
        match self.tabs.get_mut(i) {
            Some(tab) if tab.hold == Hold::Preview => {
                tab.hold = Hold::Open;
                true
            }
            _ => false,
        }
    }

    /// Keep the preview once its document has been worked in, and report whether it
    /// was. Run each pass, so every kind of edit counts without reporting itself. A
    /// reload from disk leaves the buffer unmodified, so it does not count.
    pub(crate) fn keep_edited(&mut self) -> bool {
        let mut kept = false;
        for tab in &mut self.tabs {
            if tab.is_worked_preview() {
                tab.hold = Hold::Open;
                kept = true;
            }
        }
        kept
    }

    /// The pane's preview tab, if it has one.
    fn preview_index(&self) -> Option<usize> {
        self.tabs.iter().position(|t| t.hold == Hold::Preview)
    }

    /// Keep the first preview that holds a file and read any other as Open, for a
    /// pane built from tabs that did not come through an open: a restored session,
    /// or tabs carried across a vault rename.
    fn settle_previews(&mut self) {
        let mut seen = false;
        for tab in &mut self.tabs {
            if tab.hold == Hold::Preview {
                let file = tab.as_doc().is_some_and(|d| d.path.is_some());
                if seen || !file {
                    tab.hold = Hold::Open;
                }
                seen |= file;
            }
        }
    }

    /// Every open document tab, for what the whole group has to answer for rather than
    /// just the tab on top: saving each with unsaved edits, and watching each for one.
    pub(crate) fn docs_mut(&mut self) -> impl Iterator<Item = &mut EditorPane> {
        self.tabs.iter_mut().filter_map(Tab::as_doc_mut)
    }

    /// The group's documents, given up by a group being replaced.
    pub(crate) fn into_docs(self) -> impl Iterator<Item = EditorPane> {
        self.tabs.into_iter().filter_map(Tab::into_doc)
    }

    /// The group's open documents, for a reader that needs more of one than its path
    /// (a search wanting the buffer's text, which is what is on screen).
    pub(crate) fn docs(&self) -> impl Iterator<Item = &EditorPane> {
        self.tabs.iter().filter_map(Tab::as_doc)
    }

    /// Let go of a drag-selection in any open note, shown or not, because the button
    /// came up. Returns the note that had one. A press in an empty pane drags in the
    /// placeholder.
    pub(crate) fn release_drags(&mut self) -> Option<&EditorPane> {
        let mut dragged = None;
        let docs = self.tabs.iter_mut().filter_map(Tab::as_doc_mut);
        for doc in docs.chain([&mut self.placeholder]) {
            doc.disarm_autoscroll();
            if doc.release_drag() {
                dragged = Some(&*doc);
            }
        }
        dragged
    }

    /// Ask for every document the renames and moves made outside the editor would
    /// carry somewhere to follow its file there. Returns whether any is asked.
    pub(crate) fn want_follows(&mut self, moves: &[Moved]) -> bool {
        let mut wanted = false;
        for doc in self.docs_mut() {
            wanted |= doc.want_follow(moves);
        }
        wanted
    }

    /// Ask for every open document to be compared with its file.
    pub(crate) fn want_checks(&mut self) {
        for doc in self.docs_mut() {
            doc.want_check();
        }
    }

    /// Ask for the documents whose file sits directly in one of dirs to be compared
    /// with it.
    pub(crate) fn want_checks_in(&mut self, dirs: &[PathBuf]) {
        for doc in self.docs_mut() {
            let touched = doc
                .path
                .as_deref()
                .map(crate::lane::vault::file_dir)
                .is_some_and(|dir| dirs.iter().any(|d| d == dir));
            if touched {
                doc.want_check();
            }
        }
    }

    /// The document the active tab shows, if it is one.
    pub(crate) fn shown_doc_mut(&mut self) -> Option<&mut EditorPane> {
        self.tabs.get_mut(self.active).and_then(Tab::as_doc_mut)
    }

    /// The id the group mints next. A group that replaces this one starts from it,
    /// so no id names two documents while one of them is held for its save.
    pub(crate) fn next_seed(&self) -> u64 {
        self.next_id
    }

    /// Switch the active tab. Out-of-range indices are ignored.
    pub(crate) fn activate(&mut self, i: usize) {
        if i < self.tabs.len() {
            self.active = i;
            self.active_doc_mut().request_caret_snap();
        }
    }

    /// Give doc the size and padding the group lays out at.
    fn style(&self, doc: &mut EditorPane) {
        doc.set_scale(self.scale, self.sizes);
        doc.set_padding(self.padding);
    }

    /// Open a fresh blank tab and focus it. Backs the new-tab button and the first
    /// keystroke into an empty pane.
    pub(crate) fn new_tab(&mut self) {
        let mut doc = EditorPane::empty();
        self.style(&mut doc);
        doc.set_vault_root(self.vault.as_deref());
        self.active = self.push_doc(doc, Hold::Open);
    }

    /// Open path into the first of: the tab already holding it (kept, for a kept
    /// open), the active blank scratch tab, the pane's preview (for a preview open),
    /// or a new tab. Focus it and return its index; the file lane reads the text.
    pub(crate) fn open_or_focus(&mut self, path: &Path, opening: Opening) -> usize {
        // An edit can reach the preview in the same pass as this open, before the
        // pass checks for one, and a preview holding edits must not be replaced.
        self.keep_edited();
        if let Some(i) = self
            .tabs
            .iter()
            .position(|t| t.as_doc().is_some_and(|d| d.path.as_deref() == Some(path)))
        {
            if opening == Opening::Keep {
                self.keep(i);
            }
            self.active = i;
            let doc = self.active_doc_mut();
            doc.request_caret_snap();
            if doc.missing_path().is_some() || doc.load_error().is_some() {
                // Its folder may be one no watch reports on.
                doc.want_check();
            }
            return i;
        }
        let mut doc = EditorPane::pending(path, SavedView::default());
        self.style(&mut doc);
        doc.set_vault_root(self.vault.as_deref());
        doc.id = self.mint_id();
        let (hold, preview) = match opening {
            Opening::Preview => (Hold::Preview, self.preview_index()),
            Opening::Keep => (Hold::Open, None),
        };
        let tab = Tab::doc(doc, hold);
        // A blank scratch tab (a just-opened new tab) is there to be filled, unless
        // it is pinned, which asks to keep it. A preview open that fills it closes
        // the old preview, so the pane keeps one.
        let blank = self
            .tabs
            .get_mut(self.active)
            .filter(|t| t.hold != Hold::Pinned && t.as_doc().is_some_and(EditorPane::is_blank));
        if let Some(slot) = blank {
            *slot = tab;
            if let Some(old) = preview {
                self.close(old);
            }
        } else if let Some((at, slot)) =
            preview.and_then(|at| self.tabs.get_mut(at).map(|slot| (at, slot)))
        {
            *slot = tab;
            self.active = at;
        } else {
            self.tabs.push(tab);
            self.active = self.tabs.len() - 1;
        }
        self.active
    }

    /// Go where a link clicked at point at leads: to a heading of the note it is in, or
    /// to another note, opened as a tab that stays so the note holding the link keeps
    /// its own. The click is spent, so a double-click does nothing to what it opened.
    pub(crate) fn follow_note(
        &mut self,
        path: &Path,
        heading: Option<String>,
        at: (f32, f32),
        now: Instant,
    ) {
        if self.path.as_deref() != Some(path) {
            self.open_or_focus(path, Opening::Keep);
        }
        let doc = self.active_doc_mut();
        doc.led_to();
        doc.clicks = ClickChain::spent(at.0, at.1, now);
        if let Some(heading) = heading {
            doc.go_to_heading(heading);
        }
    }

    /// The note the pane shows, and whether its tab is the preview. A note moved
    /// outside the editor is where it went, while the lane still checks that. None
    /// for an empty pane, a diff review and a scratch tab.
    pub(crate) fn shown_note(&self) -> Option<(&EditorPane, &Path, bool)> {
        let tab = self.tabs.get(self.active)?;
        let doc = tab.as_doc()?;
        let path = match &doc.work.follow {
            Some(follow) => &follow.to,
            None => doc.path.as_ref()?,
        };
        Some((doc, path, tab.hold == Hold::Preview))
    }

    /// Whether a tab holds the note at path.
    pub(crate) fn holds(&self, path: &Path) -> bool {
        self.docs().any(|doc| doc.path.as_deref() == Some(path))
    }

    /// Show the note at path as it was at view, in its tab or in a new one. One no
    /// longer on disk says so and is not made again.
    pub(crate) fn return_to(&mut self, path: &Path, view: &SavedView, opening: Opening) {
        self.open_or_focus(path, opening);
        let doc = self.active_doc_mut();
        doc.led_to();
        doc.go_to_view(view);
    }

    /// Close tab `i`. Closing the last tab empties the pane (no tabs). The active
    /// tab stays put where it can; closing it falls to the neighbor that slides
    /// into its place.
    pub(crate) fn close(&mut self, i: usize) {
        self.detach(i);
    }

    /// Remove tab `i` and hand back its document, so it can be re-homed in another
    /// pane (a tab dragged across the split). A non-document tab yields `None` but is
    /// still removed. The active tab shifts the same way [`Self::close`] moves it. An
    /// out-of-range index yields `None` and removes nothing.
    pub(crate) fn detach(&mut self, i: usize) -> Option<EditorPane> {
        if i >= self.tabs.len() {
            return None;
        }
        let tab = self.tabs.remove(i);
        if i < self.active || self.active >= self.tabs.len() {
            self.active = self.active.saturating_sub(1);
        }
        // The tab that slid into focus is a different document; snap its caret so it
        // does not resume a smear from wherever it last left off.
        self.active_doc_mut().request_caret_snap();
        tab.into_doc()
    }

    /// Take the tabs of old, a group open under from, another name for the vault
    /// folder at to. Each document keeps its text, edits and place. One whose note
    /// a restored tab holds takes that tab's place.
    pub(crate) fn carry(&mut self, old: PaneGroup, from: &Path, to: &Path) {
        let shown = old.active;
        // Only a restored tab gives way, and only once: two tabs of old on one
        // note, each with its own text, both stay.
        let remembered = self.tabs.len();
        let mut taken = Vec::new();
        for (i, mut tab) in old.tabs.into_iter().enumerate() {
            let held = match tab.as_doc_mut() {
                Some(doc) if doc.is_blank() => continue,
                Some(doc) => {
                    doc.rename_root(from, to);
                    doc.set_vault_root(Some(to));
                    doc.path.clone()
                }
                None => None,
            };
            let restored = held.and_then(|path| {
                (0..remembered).find(|at| {
                    !taken.contains(at)
                        && self
                            .tabs
                            .get(*at)
                            .and_then(Tab::as_doc)
                            .is_some_and(|d| d.path.as_deref() == Some(path.as_path()))
                })
            });
            let slot = restored.and_then(|at| self.tabs.get_mut(at).map(|slot| (at, slot)));
            let at = match slot {
                Some((at, slot)) => {
                    if slot.hold == Hold::Pinned {
                        tab.hold = Hold::Pinned;
                    }
                    *slot = tab;
                    taken.push(at);
                    at
                }
                None => {
                    self.tabs.push(tab);
                    self.tabs.len() - 1
                }
            };
            if i == shown {
                self.active = at;
            }
        }
        self.settle_previews();
    }

    /// Add doc as the last tab, leaving the active one where it is, so keys typed
    /// in it keep going there. An empty pane shows it.
    pub(crate) fn push_behind(&mut self, mut doc: EditorPane) {
        self.style(&mut doc);
        self.tabs.push(Tab::doc(doc, Hold::Open));
        if self.tabs.len() == 1 {
            self.active = 0;
        }
    }

    /// Insert `doc` as a tab at index `i` (clamped to the end), style it as the
    /// group's own, make it active, and return the index it landed at. Receives a
    /// tab dragged in from the other pane.
    pub(crate) fn insert_tab(&mut self, i: usize, mut doc: EditorPane) -> usize {
        self.style(&mut doc);
        let i = i.min(self.tabs.len());
        self.tabs.insert(i, Tab::doc(doc, Hold::Open));
        self.active = i;
        i
    }

    /// Move the tab at `from` to index `to`, sliding the tabs in between over to
    /// fill the gap. The same tab stays active across the move, whichever slot it
    /// lands in. Out-of-range or no-op moves are ignored.
    pub(crate) fn move_tab(&mut self, from: usize, to: usize) {
        if from >= self.tabs.len() || to >= self.tabs.len() || from == to {
            return;
        }
        let tab = self.tabs.remove(from);
        self.tabs.insert(to, tab);
        self.active = if self.active == from {
            to
        } else {
            let mut a = self.active;
            if a > from {
                a -= 1;
            }
            if a >= to {
                a += 1;
            }
            a
        };
    }

    /// Adopt a new display scale and text sizes, fanning them out to every document tab
    /// (and the placeholder) so an inactive tab re-measures correctly when next shown.
    pub(crate) fn set_scale(&mut self, scale: Scale, sizes: TextSizes) {
        self.scale = scale;
        self.sizes = sizes;
        for doc in self.docs_mut() {
            doc.set_scale(scale, sizes);
        }
        self.placeholder.set_scale(scale, sizes);
    }

    /// Set the padding beside the text of every tab, in logical pixels.
    pub(crate) fn set_padding(&mut self, padding: i32) {
        self.padding = padding;
        for doc in self.docs_mut() {
            doc.set_padding(padding);
        }
        self.placeholder.set_padding(padding);
    }

    /// The persisted form of this pane: each document tab's file, caret, scroll, and
    /// folded headings, plus the active index. A diff view and a tab whose note does
    /// not exist are transient and not persisted.
    pub(crate) fn to_session(&self) -> store::PaneGroupSession {
        let lasting = |t: &Tab| t.as_doc().is_some_and(|d| d.missing_path().is_none());
        // The active index is measured in the list of tabs that persist: how many are
        // ahead of the active tab, clamped into that list. When the active tab is not
        // one of them, this lands on the nearest saved document.
        let count = self.tabs.iter().filter(|t| lasting(t)).count();
        let active = self.tabs[..self.active.min(self.tabs.len())]
            .iter()
            .filter(|t| lasting(t))
            .count()
            .min(count.saturating_sub(1));
        store::PaneGroupSession {
            tabs: self
                .tabs
                .iter()
                .filter(|t| lasting(t))
                .filter_map(|t| {
                    let doc = t.as_doc()?;
                    let mut view = SavedView::default();
                    doc.copy_view(&mut view);
                    Some(store::PaneSession {
                        path: doc.path.clone(),
                        cursor: view.cursor.unwrap_or(0) as u64,
                        scroll_y: view.scroll_y,
                        folds: view.folds,
                        hold: t.hold,
                    })
                })
                .collect(),
            active: active as u32,
        }
    }
}

/// Synchronous helpers for tests that open, save or check a document and look at
/// the result: each request runs through the lane's own work, inline.
#[cfg(test)]
impl EditorPane {
    /// The document for the note at path, its text read by the lane's load.
    pub(crate) fn opened(path: &Path) -> Self {
        let mut doc = Self::pending(path, SavedView::default());
        doc.serve_inline();
        doc
    }

    /// Run what the document wants through the lane's work until it wants nothing.
    pub(crate) fn serve_inline(&mut self) -> Settled {
        let mut settled = Settled::default();
        while let Some(request) = self
            .take_save()
            .or_else(|| self.take_follow())
            .or_else(|| self.take_check())
            .or_else(|| self.take_load())
        {
            settled.merge(self.finish(crate::lane::file::serve(request)));
        }
        settled
    }

    /// Save now and say what came of it.
    pub(crate) fn save_now(&mut self) -> Result<Saved> {
        if self.path.is_none() {
            return Ok(Saved::NoPath);
        }
        if !self.text.is_modified() {
            return Ok(Saved::Unchanged);
        }
        if !self.want_save() {
            return Ok(Saved::Conflict);
        }
        let Some(request) = self.take_save() else {
            return Ok(Saved::Unchanged);
        };
        let answer = crate::lane::file::serve(request);
        let failed = match &answer {
            Answer::Saved {
                outcome: SaveOutcome::Failed(why),
                ..
            } => Some(why.clone()),
            _ => None,
        };
        let conflict = matches!(
            answer,
            Answer::Saved {
                outcome: SaveOutcome::Conflict(_),
                ..
            }
        );
        self.finish(answer);
        match (failed, conflict) {
            (Some(why), _) => Err(Error::msg(why)),
            (None, true) => Ok(Saved::Conflict),
            (None, false) => Ok(Saved::Written),
        }
    }

    /// Compare the buffer with its file now, and report whether the document
    /// changed.
    pub(crate) fn recheck_now(&mut self) -> bool {
        self.want_check();
        self.serve_inline().changed
    }

    /// Follow moves now, and report whether the document moved.
    pub(crate) fn follow_now(&mut self, moves: &[Moved]) -> bool {
        self.want_follow(moves) && self.serve_inline().moved
    }
}

#[cfg(test)]
impl PaneGroup {
    /// Open path and read its text inline.
    pub(crate) fn open_loaded(&mut self, path: &Path) {
        self.open_or_focus(path, Opening::Keep);
        self.active_doc_mut().serve_inline();
    }

    /// Run what every document wants through the lane's work, inline.
    pub(crate) fn serve_inline(&mut self) -> Settled {
        let mut settled = Settled::default();
        for doc in self.docs_mut() {
            settled.merge(doc.serve_inline());
        }
        settled
    }

    /// Compare every document with its file now, and report whether any changed.
    pub(crate) fn recheck_now(&mut self) -> bool {
        self.want_checks();
        self.serve_inline().changed
    }

    /// Follow moves now, and report whether any document moved.
    pub(crate) fn follow_now(&mut self, moves: &[Moved]) -> bool {
        self.want_follows(moves) && self.serve_inline().moved
    }
}

impl Deref for PaneGroup {
    type Target = EditorPane;

    fn deref(&self) -> &EditorPane {
        self.tabs
            .get(self.active)
            .and_then(Tab::as_doc)
            .unwrap_or(&self.placeholder)
    }
}

impl DerefMut for PaneGroup {
    fn deref_mut(&mut self) -> &mut EditorPane {
        self.tabs
            .get_mut(self.active)
            .and_then(Tab::as_doc_mut)
            .unwrap_or(&mut self.placeholder)
    }
}

/// The footer's line for a vault past one of the index's caps.
const FOLDERS_CUT: &str = "Showing the first 20,000 folders";
const NOTES_CUT: &str = "Showing the first 500,000 notes";
const _: () = assert!(
    Caps::VAULT.folders == 20_000 && Caps::VAULT.notes == 500_000,
    "the footer's lines name the index's caps"
);

/// The file-tree sidebar: the directory model plus its own scroll and the row
/// the pointer last hovered (for highlight). Rows come from [`tree::Tree`].
pub(crate) struct TreePane {
    /// The active vault's tree, rooted at the vault. None when no vault is open, and
    /// then the sidebar has no rows and says how to open one.
    pub(crate) tree: Option<tree::Tree>,
    pub(crate) scroll_y: i32,
    pub(crate) content_height: i32,
    /// The sidebar's overlay scrollbar, lit while the rows scroll and grabbable when
    /// the pointer comes near it.
    pub(crate) scrollbar: Scrollbar,
    /// The row the pointer last hovered (mouse highlight), or `None` when the
    /// pointer is off the tree.
    pub(crate) hovered: Option<usize>,
    /// The active row: the last one clicked or opened, and the target of Up/Down
    /// and Enter. `None` until the user picks one, so nothing is marked at launch.
    pub(crate) selected: Option<usize>,
    /// The name being typed into a row, while a new entry or a rename waits on it.
    pub(crate) naming: Option<Naming>,
    /// Click chaining for the name field, where a double-click selects a word.
    pub(crate) clicks: ClickChain,
    /// Why the last move or rename of an entry was refused, under the entry's row
    /// until the next press or key.
    pub(crate) notice: Option<TreeNotice>,
    /// A dropped entry the file lane is moving: the tree edit's number and the
    /// entry's path, whose row is dimmed until the lane answers.
    pub(crate) moving: Option<(u32, PathBuf)>,
}

impl TreePane {
    /// The active vault's root, None when no vault is open.
    pub(crate) fn root(&self) -> Option<&Path> {
        self.tree.as_ref().map(tree::Tree::root)
    }

    /// What the footer says about the index: that the vault is still being read, or
    /// which cap stopped it. With nothing to say there is no footer.
    pub(crate) fn status(&self) -> Option<&'static str> {
        let index = self.tree.as_ref()?.index();
        match index.cut() {
            Some(Cut::Folders) => Some(FOLDERS_CUT),
            Some(Cut::Notes) => Some(NOTES_CUT),
            Some(Cut::Watches) | None => {
                (index.progress() == Progress::Walking).then_some("Reading the vault")
            }
        }
    }

    /// The visible rows, none when no vault is open.
    pub(crate) fn rows(&self) -> &[tree::Row] {
        self.tree.as_ref().map_or(&[], tree::Tree::rows)
    }

    /// The row showing path, if one is visible.
    pub(crate) fn index_of(&self, path: &Path) -> Option<usize> {
        self.tree.as_ref()?.index_of(path)
    }

    /// The row a name is being typed into, None when no name is or its row is not
    /// listed.
    pub(crate) fn naming_row(&self) -> Option<usize> {
        self.naming.as_ref()?.row(self.tree.as_ref()?)
    }

    // The changes below act on rows, and with no vault open there are none, so each
    // does nothing then.

    /// Open or close the folder at path.
    pub(crate) fn toggle(&mut self, path: &Path) {
        if let Some(tree) = &mut self.tree {
            tree.toggle(path);
        }
    }

    /// Give path a row, as tree::Tree::reveal does.
    pub(crate) fn reveal(&mut self, path: &Path, made: bool) {
        if let Some(tree) = &mut self.tree {
            tree.reveal(path, made);
        }
    }

    /// Follow a rename made through the editor, as tree::Tree::renamed does.
    pub(crate) fn renamed(&mut self, from: &Path, to: &Path, is_dir: bool) {
        if let Some(tree) = &mut self.tree {
            tree.renamed(from, to, is_dir);
        }
    }

    /// List an entry the editor just made, as tree::Tree::made does.
    pub(crate) fn made(&mut self, path: &Path, is_dir: bool) {
        if let Some(tree) = &mut self.tree {
            tree.made(path, is_dir);
        }
    }

    /// Whether the index lists path as a folder.
    pub(crate) fn is_folder(&self, path: &Path) -> bool {
        let (Some(tree), Some(dir), Some(name)) = (
            &self.tree,
            path.parent(),
            path.file_name().and_then(|n| n.to_str()),
        ) else {
            return false;
        };
        tree.index().listing(dir).is_some_and(|l| l.has(name, true))
    }

    /// Whether the index already lists what edit would make under name, as
    /// tree::Tree::taken says.
    pub(crate) fn taken(&self, edit: &tree::EntryEdit, name: &str) -> bool {
        self.tree
            .as_ref()
            .is_some_and(|tree| tree.taken(edit, name))
    }

    /// Catch up with what the vault lane sent since the last pass: carry the open
    /// folders, the active row and a name being typed across each outside move,
    /// then re-flatten the rows. Returns whether the rows changed.
    pub(crate) fn apply(&mut self, moves: &[Moved]) -> bool {
        let Some(tree) = &mut self.tree else {
            return false;
        };
        // While a name is typed its row is the active one, and it is found again
        // through the edit; otherwise the active row is followed by its path.
        let mut selected = self
            .selected
            .filter(|_| self.naming.is_none())
            .and_then(|i| tree.rows().get(i))
            .map(|row| row.path.clone());
        for Moved { from, to } in moves {
            tree.follow(from, to);
            if let Some(path) = &mut selected
                && let Some(moved) = tree::renamed_path(path, from, to)
            {
                *path = moved;
            }
            if let Some(naming) = &mut self.naming {
                naming.edit.follow(from, to);
                if let Some(path) = &mut naming.return_to
                    && let Some(moved) = tree::renamed_path(path, from, to)
                {
                    *path = moved;
                }
            }
        }
        if !tree.rebuild() {
            return false;
        }
        if self.naming.as_ref().is_some_and(|n| n.row(tree).is_none()) {
            if self
                .naming
                .as_ref()
                .is_some_and(|n| n.edit.pending().is_some())
            {
                tree.set_pending(None);
            }
            self.naming = None;
        }
        self.selected = match &self.naming {
            Some(naming) => naming.row(tree),
            None => selected.and_then(|path| tree.index_of(&path)),
        };
        self.hovered = None;
        true
    }

    /// Open the folders over the row the name is typed in and make it the active
    /// row. False when the row is not listed even then: no name is being typed, or
    /// its entry is gone.
    pub(crate) fn show_naming(&mut self) -> bool {
        let (Some(naming), Some(tree)) = (&self.naming, &mut self.tree) else {
            return false;
        };
        match &naming.edit {
            tree::EntryEdit::Rename { path, .. } => tree.reveal(path, false),
            edit => tree.set_pending(edit.pending()),
        }
        self.selected = naming.row(tree);
        self.hovered = None;
        self.selected.is_some()
    }

    /// Show or take away the row a new entry is named in.
    pub(crate) fn set_pending(&mut self, pending: Option<tree::Pending>) {
        if let Some(tree) = &mut self.tree {
            tree.set_pending(pending);
        }
    }
}

/// A short note under a tree row, saying why something done to it did not happen.
pub(crate) struct TreeNotice {
    /// The row it sits under.
    pub(crate) path: PathBuf,
    pub(crate) text: String,
}

/// A name being typed into a tree row: the change it finishes, the text so far, why
/// the last try was refused, and how far the text is scrolled to keep the caret in
/// the row.
pub(crate) struct Naming {
    pub(crate) edit: tree::EntryEdit,
    pub(crate) field: TextField,
    /// Why the name was refused, shown under the row until the next edit.
    pub(crate) error: Option<String>,
    /// How far the text is scrolled left, in device pixels.
    pub(crate) scroll_x: i32,
    /// A press on the field is held, so moving the pointer selects.
    pub(crate) dragging: bool,
    /// The row that was active before naming started, active again if it is
    /// cancelled.
    pub(crate) return_to: Option<PathBuf>,
    /// The number of the tree edit the name went out with. The field takes no
    /// edits while the file lane makes it.
    pub(crate) sent: Option<u32>,
    /// Escape was pressed while the edit was out, so the field closes whatever the
    /// lane answers.
    pub(crate) dropped: bool,
}

impl Naming {
    /// Start naming for edit: a rename opens on the entry's current name, wholly
    /// selected, and a new entry on an empty field.
    pub(crate) fn new(edit: tree::EntryEdit, return_to: Option<PathBuf>) -> Self {
        let field = TextField::selected(edit.current_name().unwrap_or(""));
        Self {
            edit,
            field,
            error: None,
            scroll_x: 0,
            dragging: false,
            return_to,
            sent: None,
            dropped: false,
        }
    }

    /// Whether the field takes the keys. A name being typed holds the keyboard;
    /// one the file lane is making holds it only while the tree has the focus,
    /// since a press elsewhere acts there.
    pub(crate) fn holds_keyboard(&self, tree_focused: bool) -> bool {
        self.sent.is_none() || tree_focused
    }

    /// The file lane answered the name sent, refusing it or not, and the field
    /// takes edits again. Returns whether it closes: a refusal leaves it up with
    /// the reason under the row, unless Escape was pressed while it waited.
    pub(crate) fn answered(&mut self, refusal: Option<&tree::EntryError>) -> bool {
        self.sent = None;
        match refusal {
            Some(why) if !self.dropped => {
                self.error = Some(why.to_string());
                false
            }
            _ => true,
        }
    }

    /// The row the name is typed in: the renamed entry's own row, or the pending row
    /// of a new one.
    pub(crate) fn row(&self, tree: &tree::Tree) -> Option<usize> {
        match &self.edit {
            tree::EntryEdit::Rename { path, .. } => tree.index_of(path),
            tree::EntryEdit::NewNote { .. } | tree::EntryEdit::NewFolder { .. } => {
                tree.pending_index()
            }
        }
    }
}

/// Build a pane from its saved tabs, restoring each file's caret and scroll and
/// the active tab. An empty tab list (a never-opened pane) yields an empty pane
/// with no tabs. The active index is clamped into the restored tabs.
pub(crate) fn restore_group(
    tabs: &[store::PaneSession],
    active: usize,
    vault: Option<&Path>,
    seed: u64,
) -> PaneGroup {
    let mut group = PaneGroup::with_seed(seed);
    group.vault = vault.map(Path::to_path_buf);
    if tabs.is_empty() {
        return group;
    }
    for saved in tabs {
        let mut doc = restore_doc(saved);
        doc.set_vault_root(vault);
        group.push_doc(doc, saved.hold);
    }
    group.settle_previews();
    group.active = active.min(group.tabs.len() - 1);
    group
}

/// Build a pane on path alone, a file named at launch, which may not exist yet.
pub(crate) fn group_on(path: &Path, vault: Option<&Path>, seed: u64) -> PaneGroup {
    let mut group = restore_group(&[], 0, vault, seed);
    group.open_or_focus(path, Opening::Keep);
    group
}

/// Build one document from a saved tab. Its text is read by the file lane, and
/// the saved caret, scroll and folds apply when it arrives.
fn restore_doc(saved: &store::PaneSession) -> EditorPane {
    match saved.path.as_deref() {
        Some(p) => EditorPane {
            had_file: true,
            ..EditorPane::pending(
                p,
                SavedView {
                    cursor: Some(saved.cursor as usize),
                    scroll_y: saved.scroll_y.max(0),
                    folds: saved.folds.clone(),
                },
            )
        },
        None => EditorPane::empty(),
    }
}

/// The Smart Home target within a visual line spanning bytes `[start, end)`
/// whose text is `line`: the first non-whitespace character, or the line start
/// when the cursor is already there (a second press) or the line has no leading
/// content to skip. Pure so the toggle is unit-tested without a layout.
fn smart_home_target(line: &str, start: usize, end: usize, cursor: usize) -> usize {
    let ws = line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let first_non_ws = start + ws;
    if cursor != first_non_ws && first_non_ws < end {
        first_non_ws
    } else {
        start
    }
}

#[cfg(test)]
mod tests {
    use crate::confirm::{Confirm, Subject, save_and_ask};
    use crate::file;
    use crate::lane::file::FileDesk;
    use crate::lane::image::ImageDesk;
    use crate::layout::ImageBox;
    use crate::pane::*;
    use crate::platform::test_dir::TestDir;
    use std::sync::Arc;

    #[test]
    fn reveal_follows_the_selection_through_a_drag() {
        let mut ed = EditorPane::empty();
        ed.text.insert_str("# Title\nbody");
        // A settled selection over the heading is its own reveal range, so the
        // heading shows its markers.
        ed.text.set_cursor(0, false);
        ed.text.set_cursor(7, true);
        assert_eq!(ed.reveal_range(), (0, 7));
        // A live drag still reveals the selection, so the source you are grabbing
        // stays visible under the pointer rather than blanking out.
        ed.drag = Some(DragSelect::text((0, 0), DragGrain::Char));
        assert_eq!(ed.reveal_range(), (0, 7));
        ed.end_drag();
        assert_eq!(ed.reveal_range(), (0, 7));
    }

    #[test]
    fn reveal_follows_the_bare_cursor_when_not_selecting() {
        let mut ed = EditorPane::empty();
        ed.text.insert_str("# Title");
        ed.text.set_cursor(3, false);
        assert_eq!(ed.reveal_range(), (3, 3));
    }

    /// A note seeded with contents, and the folder that holds it.
    fn tmp_note(name: &str, contents: &str) -> (TestDir, PathBuf) {
        let dir = TestDir::new(name);
        let path = dir.join("note.md");
        std::fs::write(&path, contents).unwrap();
        (dir, path)
    }

    #[test]
    fn recheck_reloads_a_clean_buffer_changed_on_disk() {
        let (_dir, path) = tmp_note("clean-reload", "original\n");
        let mut ed = EditorPane::opened(&path);
        assert_eq!(ed.text.text(), "original\n");

        // Another writer changes the file; the buffer has no edits.
        std::fs::write(&path, "rewritten from elsewhere\n").unwrap();
        assert!(ed.recheck_now(), "an external change is detected");
        assert_eq!(
            ed.text.text(),
            "rewritten from elsewhere\n",
            "a clean buffer reloads"
        );
        assert!(ed.conflict.is_none(), "a silent reload raises no conflict");
    }

    #[test]
    fn a_note_changed_on_disk_keeps_its_caret_and_scroll() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let body = "line\n".repeat(200) + "here\n" + &"line\n".repeat(200);
        let (_dir, path) = tmp_note("reload-place", &body);
        let mut ed = EditorPane::opened(&path);
        let at = body.find("here").unwrap();
        ed.text.set_cursor(at, false);
        ed.ensure_layout(&fonts, rect);
        ed.scroll_caret_into_view(&fonts, rect);
        let scroll = ed.scroll_y;
        assert!(scroll > 0);

        std::fs::write(&path, format!("added\n{body}")).unwrap();
        assert!(ed.recheck_now());
        ed.ensure_layout(&fonts, rect);
        assert_eq!(ed.text.cursor(), at + "added\n".len());
        assert_eq!(ed.scroll_y, scroll);

        // The banner's Reload drops the edits and keeps the place.
        ed.text.insert_str("mine ");
        std::fs::write(&path, &body).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));
        ed.want_reload();
        ed.serve_inline();
        assert_eq!(ed.text.text(), body);
        assert_eq!(ed.text.cursor(), at);
    }

    #[test]
    fn a_fold_a_change_on_disk_puts_over_the_caret_opens() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let (_dir, path) = tmp_note("reload-fold", "# One\nhid\n# Two\nshown\n");
        let mut ed = EditorPane::opened(&path);
        ed.ensure_layout(&fonts, rect);
        assert!(ed.toggle_fold_at(&fonts, rect, 0));
        ed.text.set_cursor("# One\nhid\n# Two\nsh".len(), false);

        // The heading that ended the folded section goes, so the caret's line joins it.
        std::fs::write(&path, "# One\nhid\nshown\n").unwrap();
        assert!(ed.recheck_now());
        ed.ensure_layout(&fonts, rect);
        assert_eq!(ed.text.cursor(), "# One\nhid\nsh".len());
        assert!(ed.cursor_in_window());
    }

    #[test]
    fn recheck_flags_a_conflict_on_a_dirty_buffer() {
        let (_dir, path) = tmp_note("dirty-conflict", "original\n");
        let mut ed = EditorPane::opened(&path);
        // The buffer has unsaved edits.
        ed.text.insert_str("my local edit ");
        assert!(ed.text.is_modified());

        std::fs::write(&path, "someone else's version\n").unwrap();
        assert!(ed.recheck_now());
        assert_eq!(
            ed.conflict,
            Some(DiskConflict::Changed),
            "a dirty buffer conflicts"
        );
        assert!(
            ed.text.text().starts_with("my local edit "),
            "the edits are kept, not clobbered by a reload"
        );
    }

    #[test]
    fn recheck_flags_a_delete() {
        let (_dir, path) = tmp_note("deleted", "here for now\n");
        let mut ed = EditorPane::opened(&path);

        std::fs::remove_file(&path).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
    }

    /// A note opened and then moved aside, so the tab shows it gone, with where the
    /// file went.
    fn moved_aside(name: &str, contents: &str) -> (TestDir, PathBuf, PathBuf, EditorPane) {
        let (dir, path) = tmp_note(name, contents);
        let aside = path.with_extension("aside");
        let mut ed = EditorPane::opened(&path);
        assert!(!ed.file_gone());
        std::fs::rename(&path, &aside).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
        assert!(ed.file_gone());
        (dir, path, aside, ed)
    }

    #[test]
    fn a_deleted_file_that_comes_back_clears_the_banner() {
        // The same file, moved back: the buffer and its edits stand.
        let (_dir, path, aside, mut ed) = moved_aside("back-same", "v1\n");
        assert!(!ed.recheck_now(), "still gone, and already flagged");
        ed.text.insert_str("mine ");
        assert!(ed.poll_edited());
        std::fs::rename(&aside, &path).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, None);
        assert!(!ed.file_gone());
        assert_eq!(ed.text.text(), "mine v1\n");
        // The edits held while it was gone are saved after the next idle window,
        // with nothing more typed.
        assert!(ed.poll_edited());
        assert!(ed.want_save());
        ed.serve_inline();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");

        // Another file at the path: a clean buffer takes its text.
        let (_dir, path, _, mut ed) = moved_aside("back-other", "v1\n");
        std::fs::write(&path, "v2, longer\n").unwrap();
        assert!(ed.recheck_now());
        assert_eq!((ed.conflict, ed.file_gone()), (None, false));
        assert_eq!(ed.text.text(), "v2, longer\n");

        // Another file at the path, under edits: the user chooses.
        let (_dir, path, _, mut ed) = moved_aside("back-edited", "v1\n");
        ed.text.insert_str("mine ");
        std::fs::write(&path, "v2, longer\n").unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));
        assert!(!ed.file_gone());
        assert_eq!(ed.text.text(), "mine v1\n");
    }

    #[test]
    fn only_a_save_the_user_asks_for_makes_a_deleted_file_again() {
        for (dismissed, typed) in [(false, ""), (true, ""), (false, "mine "), (true, "mine ")] {
            let (_dir, path, _, ed) = moved_aside("made-again", "v1\n");
            let mut groups = [PaneGroup::with_seed(0)];
            groups[0].push_doc(ed, Hold::Open);
            if dismissed {
                groups[0].active_doc_mut().forget_disk();
            }
            groups[0].active_doc_mut().text.insert_str(typed);
            // The idle timer has nothing to wait for, and the focus leaving the window,
            // which saves every note, writes nothing here.
            assert!(!groups[0].poll_unsaved().1);
            crate::confirm::save_all(None, &mut groups);
            groups[0].serve_inline();
            assert!(!path.exists());
            assert!(groups[0].file_gone());

            let doc = groups[0].active_doc_mut();
            doc.save_on_request();
            doc.serve_inline();
            let written = std::fs::read_to_string(&path).unwrap();
            assert_eq!(written, format!("{typed}v1\n"));
            assert_eq!((doc.conflict, doc.file_gone()), (None, false));
            assert!(!doc.text.is_modified());
            // The note is saved on its own again from here.
            doc.text.insert_str("more ");
            assert!(groups[0].poll_unsaved().1);
        }
    }

    #[test]
    fn a_requested_save_that_fails_leaves_the_text_at_risk() {
        use std::os::unix::fs::PermissionsExt;
        let (dir, path, aside, mut ed) = moved_aside("made-again-fails", "v1\n");
        assert_eq!(ed.at_risk(), None);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        ed.save_on_request();
        ed.serve_inline();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(ed.file_gone(), "the tab still says so");
        assert!(matches!(ed.at_risk(), Some(AtRisk::SaveFailed(_))));

        // A later automatic save does not finish what the user's could not.
        assert!(!ed.want_save());
        ed.serve_inline();
        assert!(!path.exists());
        // With the file back, the next one does, and nothing is left to ask about.
        std::fs::rename(&aside, &path).unwrap();
        assert!(ed.recheck_now());
        assert!(ed.want_save());
        ed.serve_inline();
        assert_eq!((ed.conflict, ed.text.is_modified()), (None, false));
        assert_eq!(ed.at_risk(), None);
    }

    #[test]
    fn a_file_that_comes_back_under_the_close_panel_waits_for_the_answer() {
        for choice in [Choice::Discard, Choice::Cancel] {
            let (_dir, path, aside, ed) = moved_aside("back-under-panel", "v1\n");
            let mut groups = [PaneGroup::with_seed(0)];
            groups[0].push_doc(ed, Hold::Open);
            groups[0].active_doc_mut().text.insert_str("oops ");
            let asked = close_now(&mut groups[0], 0).expect("the close asks");
            let panel = Confirm::new(Subject::Tab, [asked.clone()]).unwrap();
            std::fs::rename(&aside, &path).unwrap();
            assert!(groups[0].recheck_now());
            assert_eq!(groups[0].poll_unsaved(), (true, true));
            // The idle window runs out, or the focus leaves, with the panel up.
            crate::confirm::save_all(Some(&panel), &mut groups);
            groups[0].serve_inline();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "v1\n");

            assert!(answer_now(&mut groups[0], &asked, choice).is_none());
            // Don't save leaves the file as it came back. Cancel keeps the tab, and
            // its edits are timed again with nothing more typed.
            let kept = choice == Choice::Cancel;
            assert_eq!(groups[0].tab_count(), usize::from(kept));
            assert_eq!(groups[0].poll_unsaved(), (kept, kept));
            crate::confirm::save_all(None, &mut groups);
            groups[0].serve_inline();
            let text = if kept { "oops v1\n" } else { "v1\n" };
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
    }

    #[test]
    fn closing_an_unedited_note_whose_file_is_gone_leaves_it_gone() {
        let (_dir, path, _, ed) = moved_aside("close-gone", "v1\n");
        let mut group = PaneGroup::with_seed(0);
        group.push_doc(ed, Hold::Open);
        assert!(close_now(&mut group, 0).is_none());
        assert_eq!(group.tab_count(), 0);
        assert!(!path.exists());
    }

    #[test]
    fn reload_of_a_file_deleted_meanwhile_keeps_the_text() {
        let (_dir, path) = tmp_note("reload-gone", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("mine ");
        std::fs::write(&path, "theirs, longer\n").unwrap();
        assert!(ed.recheck_now());
        std::fs::remove_file(&path).unwrap();
        ed.want_reload();
        ed.serve_inline();
        assert_eq!(ed.text.text(), "mine v1\n");
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
    }

    #[test]
    fn a_note_another_program_made_and_deleted_shows_gone() {
        // A note with edits and no file yet, whose file another program makes.
        let made_by_another = |name: &str| {
            let dir = TestDir::new(name);
            let path = dir.join("new.md");
            let mut ed = EditorPane::opened(&path);
            ed.text.insert_str("mine");
            std::fs::write(&path, "theirs\n").unwrap();
            assert!(ed.recheck_now());
            assert_eq!(ed.conflict, Some(DiskConflict::Changed));
            std::fs::remove_file(&path).unwrap();
            (dir, path, ed)
        };

        // Reload finds it deleted, and later changes in the folder leave that be.
        let (_dir, _, mut ed) = made_by_another("theirs-reload");
        ed.want_reload();
        ed.serve_inline();
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
        assert!(!ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));

        // Keep mine looks again, and Dismiss leaves the tab's mark.
        let (_dir, _, mut ed) = made_by_another("theirs-keep");
        ed.keep_mine();
        ed.serve_inline();
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
        ed.forget_disk();
        assert!(ed.file_gone());
        assert_eq!(ed.text.text(), "mine");
    }

    #[test]
    fn a_tab_shows_the_dot_only_for_text_no_autosave_writes() {
        let dots = |g: &PaneGroup| g.tab_views().map(|t| t.unsaved).collect::<Vec<_>>();
        let (_dir, path) = tmp_note("tab-dot", "v1\n");
        let mut group = PaneGroup::with_seed(0);
        group.open_loaded(&path);
        group.push_doc(EditorPane::empty(), Hold::Open);
        group.activate(0);
        group.active_doc_mut().text.insert_str("mine ");
        // The autosave has the edits in hand, also behind another tab.
        assert_eq!(dots(&group), [false, false]);
        group.activate(1);
        assert_eq!(dots(&group), [false, false]);
        group.want_saves();
        group.serve_inline();
        assert_eq!(dots(&group), [false, false]);

        // A blank tab's text has no file to go to, and an emptied one has no text.
        group.active_doc_mut().text.insert_str("x");
        assert_eq!(dots(&group), [false, true]);
        group.active_doc_mut().text.backspace();
        group.activate(0);
        assert_eq!(dots(&group), [false, false]);

        // The file goes: nothing is unsaved until something is typed, and Ctrl+S
        // clears the mark.
        std::fs::remove_file(&path).unwrap();
        assert!(group.recheck_now());
        assert_eq!(dots(&group), [false, false]);
        group.active_doc_mut().text.insert_str("more ");
        assert_eq!(dots(&group), [true, false]);
        group.activate(1);
        assert_eq!(dots(&group), [true, false], "behind another tab");
        group.activate(0);
        group.active_doc_mut().save_on_request();
        group.serve_inline();
        assert_eq!(dots(&group), [false, false]);

        // Another program's change holds the edits back until the user chooses.
        group.active_doc_mut().text.insert_str("and ");
        std::fs::write(&path, "theirs, longer\n").unwrap();
        assert!(group.recheck_now());
        assert_eq!(dots(&group), [true, false]);
    }

    #[test]
    fn a_tab_is_marked_gone_until_its_file_is_there() {
        let gone = |g: &PaneGroup| g.tab_views().map(|t| t.gone).collect::<Vec<_>>();
        let (_dir, path) = tmp_note("tab-gone", "v1\n");
        let new = path.with_file_name("new.md");
        let mut group = group_on(&new, path.parent(), 0);
        group.serve_inline();
        assert_eq!(gone(&group), [false], "a note not made yet is not gone");
        group.open_loaded(&path);
        group.move_tab(1, 0);
        group.activate(1);

        // The tab behind the active one is marked too, and Dismiss leaves the mark.
        std::fs::remove_file(&path).unwrap();
        assert!(group.recheck_now());
        assert_eq!(gone(&group), [true, false]);
        group.activate(0);
        group.active_doc_mut().forget_disk();
        assert!(!group.recheck_now());
        assert_eq!((group.conflict, gone(&group)), (None, vec![true, false]));

        // So does a restart, whose session still lists the note.
        let session = group.to_session();
        let mut group = restore_group(&session.tabs[..1], 0, None, 0);
        assert_eq!(gone(&group), [false], "not known before the read answers");
        group.serve_inline();
        assert_eq!(gone(&group), [true]);
        std::fs::write(&path, "v1\n").unwrap();
        assert!(group.recheck_now());
        assert_eq!(gone(&group), [false]);
    }

    #[test]
    fn recheck_is_a_no_op_when_the_file_is_unchanged() {
        let (_dir, path) = tmp_note("unchanged", "steady\n");
        let mut ed = EditorPane::opened(&path);
        assert!(!ed.recheck_now(), "no external change means no work");
        assert!(ed.conflict.is_none());
    }

    #[test]
    fn recheck_holds_a_raised_conflict_until_resolved() {
        // Once a conflict is parked for the user, further events must not thrash it
        // (or silently reload over the pending decision).
        let (_dir, path) = tmp_note("held", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("edit ");
        std::fs::write(&path, "v2\n").unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));

        // A second external change while the conflict stands changes nothing.
        std::fs::write(&path, "v3\n").unwrap();
        assert!(!ed.recheck_now(), "a standing conflict is not re-raised");
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));
    }

    #[test]
    fn save_writes_the_buffer_and_marks_it_clean() {
        let (_dir, path) = tmp_note("save-writes", "before\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("after ");
        assert!(ed.text.is_modified());

        assert_eq!(ed.save_now().unwrap(), Saved::Written);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "after before\n");
        assert!(!ed.text.is_modified(), "a written buffer is clean");
        // The file it just wrote is the synced state, so its own change does not
        // come back as an external one.
        assert!(!ed.recheck_now());
        assert!(ed.conflict.is_none());
    }

    #[test]
    fn save_is_nothing_to_do_for_an_unchanged_buffer() {
        // What makes an autosave on a timer affordable: an idle document costs a
        // version compare, not a write.
        let (_dir, path) = tmp_note("save-clean", "steady\n");
        let mut ed = EditorPane::opened(&path);
        assert_eq!(ed.save_now().unwrap(), Saved::Unchanged);

        // Nothing was rewritten: the file's identity is untouched.
        let identity = || file::DiskSnapshot::from_metadata(&std::fs::metadata(&path).unwrap());
        let before = identity();
        assert_eq!(ed.save_now().unwrap(), Saved::Unchanged);
        assert_eq!(identity(), before);
    }

    #[test]
    fn save_refuses_a_file_that_changed_underneath_it() {
        // The guard the autosave leans on hardest: firing on a timer must never be
        // how another writer's edit gets clobbered.
        let (_dir, path) = tmp_note("save-conflict", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("mine ");
        std::fs::write(&path, "theirs\n").unwrap();

        assert_eq!(ed.save_now().unwrap(), Saved::Conflict);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "theirs\n",
            "the other writer's file stands"
        );
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));
        assert!(ed.text.is_modified(), "the buffer keeps its edits");
    }

    #[test]
    fn a_save_that_finds_the_file_deleted_writes_only_when_the_user_asked() {
        // The deletion has not been noticed when the save goes out.
        let (_dir, path) = tmp_note("save-deleted", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("kept ");
        std::fs::remove_file(&path).unwrap();
        assert!(ed.want_save());
        assert!(ed.serve_inline().at_risk);
        assert!(!path.exists(), "the autosave leaves it deleted");
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
        assert_eq!(ed.text.text(), "kept v1\n");
        ed.save_on_request();
        ed.serve_inline();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept v1\n");

        // Ctrl+S that gets there before the deletion is noticed.
        ed.text.insert_str("too ");
        std::fs::remove_file(&path).unwrap();
        ed.save_on_request();
        ed.serve_inline();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept too v1\n");
        assert_eq!((ed.conflict, ed.text.is_modified()), (None, false));
    }

    #[test]
    fn typing_after_a_save_was_asked_for_is_saved_with_it() {
        // Ctrl+S on a deleted note, then more words and a close before the write
        // answers: nothing is asked, and both reach the file.
        let (_dir, path, _, ed) = moved_aside("asked-in-flight", "v1\n");
        let mut group = PaneGroup::with_seed(0);
        group.push_doc(ed, Hold::Open);
        let doc = group.active_doc_mut();
        doc.text.insert_str("a ");
        doc.save_on_request();
        let Some(job) = doc.take_save() else {
            panic!("the save goes out");
        };
        doc.text.insert_str("b ");
        assert_eq!(doc.at_risk(), None);
        let Closing::Departs(mut doc) = group.close_tab(0) else {
            panic!("the tab goes with its save");
        };
        doc.finish(crate::lane::file::serve(job));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a v1\n");
        doc.serve_inline();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a b v1\n");
    }

    #[test]
    fn save_has_nowhere_to_put_a_blank_tab() {
        let mut ed = EditorPane::empty();
        ed.text.insert_str("scratch");
        assert_eq!(ed.save_now().unwrap(), Saved::NoPath);
        assert!(ed.text.is_modified(), "it stays put, and stays dirty");
    }

    #[test]
    fn save_keeps_the_files_own_line_endings() {
        // The autosave writes as often as the typing pauses, so it must not be what
        // silently rewrites a CRLF file to LF.
        let (_dir, path) = tmp_note("save-crlf", "one\r\ntwo\r\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("zero\n");
        assert_eq!(ed.save_now().unwrap(), Saved::Written);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "zero\r\none\r\ntwo\r\n"
        );
    }

    #[test]
    fn poll_edited_reports_an_edit_once() {
        // The autosave's idle window re-arms on this: an edit pushes it back, and a
        // pass with no edit lets it run out.
        let mut ed = EditorPane::empty();
        assert!(!ed.poll_edited(), "a fresh buffer has not been edited");
        ed.text.insert_str("hello");
        assert!(ed.poll_edited(), "the edit is reported");
        assert!(!ed.poll_edited(), "and only once");
    }

    #[test]
    fn poll_edited_sees_every_kind_of_change() {
        // Watching the buffer rather than the edit call sites is the point: an undo
        // and a reload move the text too, and each re-arms the window.
        let mut ed = EditorPane::empty();
        ed.text.insert_str("hello");
        assert!(ed.poll_edited());
        ed.text.undo();
        assert!(ed.poll_edited(), "an undo is a change like any other");
        ed.text.reload("from disk".to_string());
        assert!(ed.poll_edited(), "so is a reload");
    }

    #[test]
    fn poll_edited_ignores_a_save() {
        // A save does not move the text, so it must not re-arm the window it just
        // satisfied (which would autosave on a loop forever).
        let (_dir, path) = tmp_note("poll-save", "note\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("edit ");
        assert!(ed.poll_edited());
        assert_eq!(ed.save_now().unwrap(), Saved::Written);
        assert!(!ed.poll_edited(), "the save is not itself an edit");
    }

    /// Whether the heading logical line starting at `heading_start` has its `#`
    /// marker collapsed in the pane's freshly built layout.
    fn heading_marker_hidden(pane: &EditorPane, heading_start: usize) -> bool {
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        let line = layout
            .lines()
            .iter()
            .find(|l| l.start == heading_start)
            .expect("the heading's visual line");
        let run = layout.run_slice(line).first().expect("a marker run");
        assert!(
            matches!(run.kind, markdown::SpanKind::Marker),
            "the first run is the heading marker"
        );
        !run.visible
    }

    #[test]
    fn a_drag_over_a_marker_keeps_it_revealed() {
        // Dragging a selection across a heading keeps its `#` shown, so the source
        // being grabbed stays visible under the pointer rather than blanking out.
        // The heading is on the final line, where a last-line cursor and its
        // selection both fold to the same line index, so the rebuild still lands.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "body line\n# Heading";
        let heading_start = text.find("# Heading").expect("heading present");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 600,
            h: 400,
        };
        let mut pane = EditorPane::empty();
        pane.text = TextBuffer::from_text(text.to_string());
        pane.set_scale(Scale::ONE, FONT_SIZE);

        pane.text.set_cursor(heading_start + 2, false);
        pane.ensure_layout(&fonts, rect);
        assert!(
            !heading_marker_hidden(&pane, heading_start),
            "cursor on the heading reveals its '#'"
        );

        // A drag now extends a selection across that line; the marker stays shown.
        let press = heading_start + 2;
        pane.drag = Some(DragSelect::text((press, press), DragGrain::Char));
        pane.text.set_cursor(text.len(), true);
        pane.ensure_layout(&fonts, rect);
        assert!(
            !heading_marker_hidden(&pane, heading_start),
            "a live drag keeps the heading marker revealed"
        );
    }

    #[test]
    fn double_clicking_a_headings_first_word_leaves_the_marker_out() {
        // The reported bug: a double-click selected the word, then on release the
        // selection jumped to swallow the `##` too. The marker rule exists for a
        // character sweep, which has no other way to reach past a collapsed marker;
        // a double-click asked for a word and gets one.
        let mut pane = pane_of("## Some heading\nbody\n");
        let word = pane.text.select_word_at(3);
        pane.drag = Some(DragSelect::text(word, DragGrain::Word));
        assert!(pane.release_drag());
        assert_eq!(
            pane.text.selection(),
            Some((3, 7)),
            "the word alone, `Some`, with the `## ` left out"
        );
    }

    #[test]
    fn sweeping_from_a_headings_text_start_still_takes_the_marker() {
        // The behavior the rule is for, unchanged: a press at the line's left edge
        // lands past the zero-width collapsed marker, so pulling the selection back
        // over it on release is the only way to select a heading with its level.
        let mut pane = pane_of("## Some heading\nbody\n");
        pane.text.set_cursor(3, false);
        pane.drag = Some(DragSelect::text((3, 3), DragGrain::Char));
        pane.text.set_cursor(7, true);
        assert!(pane.release_drag());
        assert_eq!(
            pane.text.selection(),
            Some((0, 7)),
            "the sweep reaches back over `## `"
        );
    }

    #[test]
    fn sweeping_a_list_items_label_selects_only_the_label() {
        // A link at the start of a bullet, swept from its first letter to past the
        // line's end, copies the link and not the "- " the disc stands in for.
        let (mut pane, fonts, rect) = laid_out("- example.com/a\nafter\n", 21);
        let (px, py) = over(&pane, &fonts, 2);
        pane.press_at(&fonts, rect, px, py, false);
        assert!(pane.drag_to(&fonts, rect, 700.0, py));
        assert!(pane.release_drag());
        assert_eq!(pane.text.selected_text().as_deref(), Some("example.com/a"));
    }

    #[test]
    fn sweeping_from_before_a_list_items_label_takes_whole_items() {
        // A press in the marker, short of the label, pulls the selection back over
        // the first "- " on release, so a multi-item sweep copies whole items.
        let (mut pane, fonts, rect) = laid_out("- one\n- two\n- three\nafter\n", 24);
        let (px, py) = over(&pane, &fonts, 1);
        pane.press_at(&fonts, rect, px, py, false);
        let (_, ty) = over(&pane, &fonts, 15);
        assert!(pane.drag_to(&fonts, rect, 700.0, ty));
        assert!(pane.release_drag());
        assert_eq!(
            pane.text.selected_text().as_deref(),
            Some("- one\n- two\n- three")
        );
    }

    #[test]
    fn marker_reveal_flips_across_a_list_lines_marker_boundary() {
        // Moving the caret between the marker and the label flips the reveal without
        // changing which line is touched, so the layout cache key carries this pair
        // to force a rebuild the coarse line span would miss.
        let mut pane = pane_of("- item\n");
        // Caret within the marker ("- " is bytes 0..2): revealed.
        pane.text.set_cursor(1, false);
        assert_eq!(pane.marker_reveal(pane.reveal_range()), (true, true));
        // Caret in the label: collapsed, though the touched line is unchanged.
        pane.text.set_cursor(4, false);
        assert_eq!(pane.marker_reveal(pane.reveal_range()), (false, false));
        // A drag holds it collapsed wherever the ends sit.
        pane.text.set_cursor(1, false);
        pane.drag = Some(DragSelect::text((1, 1), DragGrain::Char));
        assert_eq!(pane.marker_reveal(pane.reveal_range()), (false, false));
    }

    #[test]
    fn triple_clicking_a_heading_takes_the_whole_line_either_way() {
        // A line-grain press already starts at the line's first byte, so the marker
        // rule has nothing to add and the grain check changes nothing here.
        let mut pane = pane_of("## Some heading\nbody\n");
        let line = pane.text.select_line_at(3);
        pane.drag = Some(DragSelect::text(line, DragGrain::Line));
        assert!(pane.release_drag());
        assert_eq!(pane.text.selection(), Some((0, 15)));
    }

    #[test]
    fn releasing_without_a_drag_reports_nothing_happened() {
        let mut pane = pane_of("## Some heading\nbody\n");
        assert!(!pane.release_drag(), "no drag was in flight");
    }

    #[test]
    fn a_release_ends_a_drag_in_a_note_behind_another_tab() {
        let mut group = PaneGroup::empty();
        group.new_tab();
        group.text = TextBuffer::from_text("one two".to_string());
        let word = group.text.select_word_at(0);
        group.drag = Some(DragSelect::text(word, DragGrain::Word));
        group.autoscroll = AUTOSCROLL_STEP;
        group.new_tab();
        let note = group.release_drags().expect("the first tab had a drag");
        assert_eq!(note.text.selection(), Some((0, 3)));
        assert_eq!((note.dragging(), note.autoscroll), (false, 0));
        assert!(group.release_drags().is_none(), "let go already");
    }

    #[test]
    fn a_release_ends_a_drag_that_began_in_an_empty_pane() {
        let mut group = PaneGroup::empty();
        group.drag = Some(DragSelect::text((0, 0), DragGrain::Char));
        assert!(group.dragging());
        // A key typed meanwhile opens a note over it.
        group.new_tab();
        assert!(group.release_drags().is_some());
        assert!(!group.placeholder.dragging());
    }

    /// The document the fold tests drive, with a section deep enough to nest.
    const FOLDABLE: &str = "\
# Guide
intro
## Setup
install
### Notes
detail
## Usage
run
";

    const WITH_FRONT: &str = "\
---
title: Work log
tags: [Notebooks/Work]
---

# Monday
ran the numbers
";

    fn fold_rect() -> Rect {
        Rect {
            x: 0,
            y: 0,
            w: 600,
            h: 400,
        }
    }

    /// The logical lines the pane's laid-out window actually drew.
    fn drawn_lines(pane: &EditorPane) -> Vec<usize> {
        let rope = pane.text.rope();
        let mut seen: Vec<usize> = pane
            .layout_cache
            .as_ref()
            .expect("a built window")
            .lines()
            .iter()
            .map(|v| rope.byte_to_line(v.start))
            .collect();
        seen.dedup();
        seen
    }

    #[test]
    fn folding_a_section_removes_its_lines_and_its_height() {
        // The whole feature, driven through the pane the app drives: fold, and the
        // section's lines stop being laid out while the document gets shorter by
        // exactly their height.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        pane.ensure_layout(&fonts, rect);
        let open_height = pane.content_height;
        assert_eq!(drawn_lines(&pane), (0..9).collect::<Vec<_>>());

        // Fold `## Setup` (line 2) via the chevron's entry point.
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            drawn_lines(&pane),
            vec![0, 1, 2, 6, 7, 8],
            "the section's body and its nested heading are gone"
        );
        assert!(pane.content_height < open_height);

        // Unfolding restores the document exactly.
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), (0..9).collect::<Vec<_>>());
        assert_eq!(pane.content_height, open_height);
    }

    #[test]
    fn folding_lifts_a_caret_that_was_inside_the_section() {
        // The caret must never park on text nobody can see, so closing the section
        // under it moves it up to the heading that now hides it.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        // Park the caret on `detail`, inside `## Setup`'s section.
        let detail = pane.text.rope().line_to_byte(5);
        pane.text.set_cursor(detail + 3, false);
        pane.ensure_layout(&fonts, rect);

        // Ctrl+period folds the section the caret sits in, which is `### Notes`.
        assert!(pane.toggle_fold_at_cursor(&fonts, rect));
        let line = pane.text.rope().byte_to_line(pane.text.cursor());
        assert_eq!(line, 4, "the caret lands on the heading that hid it");

        // Folding again from there closes `### Notes`' parent, and the caret walks
        // up again rather than being left inside.
        assert!(pane.toggle_fold_at(&fonts, rect, pane.text.rope().line_to_byte(2)));
        let line = pane.text.rope().byte_to_line(pane.text.cursor());
        assert_eq!(line, 2);
    }

    #[test]
    fn a_note_opens_on_its_content_with_its_metadata_hidden() {
        // Opening a note shows the note: the caret is parked past the block, which
        // is what keeps the block shut, and no line of it is drawn.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(WITH_FRONT);
        pane.park_past_frontmatter();
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            pane.text.rope().byte_to_line(pane.text.cursor()),
            4,
            "the caret sits on the first line below the block"
        );
        assert_eq!(
            drawn_lines(&pane).first().copied(),
            Some(4),
            "the document starts at its content"
        );
    }

    #[test]
    fn the_caret_entering_the_block_shows_it_and_leaving_shuts_it_again() {
        // The live-preview rule at block scale. Arrowing back off the note's first
        // line is the way in: the block is not stepped over the way a folded section
        // is, so the caret lands on its closing delimiter and the metadata appears.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(WITH_FRONT);
        pane.park_past_frontmatter();
        pane.ensure_layout(&fonts, rect);

        pane.text.move_left(false);
        assert!(
            !pane.step_over_folds(false, false),
            "the block opens rather than being stepped over"
        );
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            pane.text.rope().byte_to_line(pane.text.cursor()),
            3,
            "the caret is on the closing delimiter"
        );
        assert_eq!(
            drawn_lines(&pane).first().copied(),
            Some(0),
            "the whole block is on screen to edit"
        );
        assert!(
            pane.cursor_window(&fonts, rect).is_some(),
            "and the caret has a line to measure against"
        );

        // Back onto the note and the block shuts behind it.
        let content = pane.text.rope().line_to_byte(5);
        pane.text.set_cursor(content, false);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane).first().copied(), Some(4));
    }

    #[test]
    fn an_arrival_inside_the_block_finds_a_caret_to_scroll_to() {
        // The twin of the collapsed-section search bug: a caret that arrives at an
        // offset the view did not pick (a find match, a search hit, an applied
        // revision) must not land on a line nothing draws. Settling the block is part
        // of resolving what the document hides, so it happens before anything asks
        // where the caret is.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(WITH_FRONT);
        pane.park_past_frontmatter();
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            drawn_lines(&pane).first().copied(),
            Some(4),
            "shut to begin"
        );

        let hit = pane.text.rope().line_to_byte(2) + 3;
        pane.text.set_cursor(hit, false);
        pane.scroll_caret_into_view(&fonts, rect);
        assert!(
            pane.cursor_window(&fonts, rect).is_some(),
            "the hit's line is laid out"
        );
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane).first().copied(), Some(0));
    }

    #[test]
    fn any_restored_caret_inside_the_block_is_parked_on_the_content() {
        // A session's caret is not a gesture the way a fold is: the common saved
        // value is the document start, from a note opened and never moved in, and
        // restoring that with the metadata showing is worse than losing the rarer
        // caret someone really left in a tag. Both park, so a note always reopens
        // the same way.
        let mut pane = pane_of(WITH_FRONT);
        for saved in [0, pane.text.rope().line_to_byte(1)] {
            pane.text.set_cursor(saved, false);
            pane.park_past_frontmatter();
            assert_eq!(
                pane.text.rope().byte_to_line(pane.text.cursor()),
                4,
                "a caret saved at {saved}"
            );
        }
    }

    #[test]
    fn a_document_that_is_only_metadata_still_shows_it() {
        // There is no content line to park on, so the caret stays inside and the
        // block draws: hiding it would leave an empty pane with nowhere to type.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of("---\ntitle: Work log\n---");
        pane.park_past_frontmatter();
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2]);
    }

    #[test]
    fn pressing_enter_on_a_folded_heading_opens_the_section() {
        // The reported bug: Enter at the end of a collapsed heading put the new line
        // inside the section, where the fold hid it, so the caret and everything
        // typed next vanished behind the heading. The section it belongs to opens.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 6, 7, 8]);

        pane.text
            .set_cursor(pane.text.rope().line_content_range(2).1, false);
        pane.text.enter();
        pane.open_folds_at_cursor(&fonts, rect);
        pane.ensure_layout(&fonts, rect);
        assert!(
            pane.folds.is_empty(),
            "`## Setup` opened around the new line"
        );
        assert_eq!(
            pane.text.rope().byte_to_line(pane.text.cursor()),
            3,
            "the caret is on the line Enter made"
        );
        assert_eq!(
            drawn_lines(&pane),
            (0..10).collect::<Vec<_>>(),
            "and that line is on screen"
        );
    }

    #[test]
    fn opening_a_section_around_an_edit_leaves_the_folds_it_did_not_reach() {
        // Only what hides the caret opens: the new line sits in `# Guide`'s section,
        // so `# Guide` opens, while `## Setup` nested below it stays collapsed.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        for line in [0, 2] {
            let ls = pane.text.rope().line_to_byte(line);
            assert!(pane.toggle_fold_at(&fonts, rect, ls));
        }
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0]);

        pane.text
            .set_cursor(pane.text.rope().line_content_range(0).1, false);
        pane.text.enter();
        pane.open_folds_at_cursor(&fonts, rect);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            pane.folds.lines().collect::<Vec<_>>(),
            vec![3],
            "`## Setup`, ridden down a line by the edit, is still folded"
        );
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 3, 7, 8, 9]);
    }

    #[test]
    fn backspacing_into_a_folded_section_opens_every_fold_over_it() {
        // Joining the first visible line back into the section above drags the caret
        // into text two folds deep, so both open: one pass per level, until the
        // caret is somewhere the user can see it.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        for line in [2, 4] {
            let ls = pane.text.rope().line_to_byte(line);
            assert!(pane.toggle_fold_at(&fonts, rect, ls));
        }
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 6, 7, 8]);

        // At the start of `## Usage`, the first line past both folds.
        pane.text
            .set_cursor(pane.text.rope().line_to_byte(6), false);
        pane.text.backspace();
        pane.open_folds_at_cursor(&fonts, rect);
        pane.ensure_layout(&fonts, rect);
        assert!(
            pane.folds.is_empty(),
            "both `## Setup` and `### Notes` open"
        );
        assert_eq!(drawn_lines(&pane), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn arrowing_over_a_folded_heading_steps_across_the_whole_section() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));

        // At the end of the folded `## Setup` line, one step right lands on the
        // first visible line past the section, not on its hidden first line.
        let end = pane.text.rope().line_content_range(2).1;
        pane.text.set_cursor(end, false);
        pane.text.move_right(false);
        pane.step_over_folds(true, false);
        assert_eq!(pane.text.rope().byte_to_line(pane.text.cursor()), 6);

        // And stepping back left returns to the folded heading's end, not into it.
        pane.text.move_left(false);
        pane.step_over_folds(false, false);
        assert_eq!(pane.text.cursor(), end);
    }

    /// A note whose one section is longer than any cursor window, so a caret parked
    /// in the middle of it has no laid-out line anywhere near it while it is folded.
    fn long_section() -> String {
        let mut text = String::from("# Guide\n");
        for i in 0..200 {
            text.push_str(&format!("body line {i}\n"));
        }
        text
    }

    /// What the app does to bring a caret on screen after landing it at an offset
    /// the view did not pick: `State::reveal_active_caret`.
    fn reveal_caret(pane: &mut EditorPane, fonts: &Fonts, rect: Rect) {
        pane.open_folds_at_cursor(fonts, rect);
        pane.scroll_caret_into_view(fonts, rect);
    }

    #[test]
    fn a_search_hit_inside_a_folded_section_opens_it() {
        // The reported crash: a Ctrl+Shift+F hit landed the caret deep inside a
        // collapsed section, where the window built around it laid out nothing (every
        // line in the band was hidden) and asking that empty window for the caret's
        // box took the process down. The section the hit is in opens, so the caret has
        // a line on screen to sit on.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(&long_section());
        assert!(pane.toggle_fold_at(&fonts, rect, 0));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0], "the whole body is folded away");

        // The palette's OpenMatch: the caret goes straight to the hit's offset.
        let hit = pane.text.rope().line_to_byte(150);
        pane.text.set_cursor(hit, false);
        reveal_caret(&mut pane, &fonts, rect);
        pane.ensure_layout(&fonts, rect);

        assert!(pane.folds.is_empty(), "the section holding the hit opened");
        assert!(
            drawn_lines(&pane).contains(&150),
            "the hit's line is laid out"
        );
        assert!(pane.cursor_in_window(), "and the caret is drawn on it");
    }

    #[test]
    fn a_search_hit_in_a_note_still_loading_is_shown_when_its_text_arrives() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let text = long_section();
        let (_dir, path) = tmp_note("hit-shown", &text);
        // A tab from the last session, its one section folded, not read yet.
        let saved = store::PaneSession {
            path: Some(path.clone()),
            cursor: 0,
            scroll_y: 0,
            folds: vec![0],
            hold: Hold::Open,
        };
        let mut group = restore_group(&[saved], 0, None, 0);
        let hit: usize = text.lines().take(150).map(|line| line.len() + 1).sum();
        group.active_doc_mut().place_cursor(hit);
        group.ensure_layout(&fonts, rect);
        assert_eq!(group.scroll_y, 0, "nothing to show before the text is here");

        group.serve_inline();
        group.ensure_layout(&fonts, rect);
        assert_eq!(group.text.cursor(), hit);
        assert!(group.folds.is_empty(), "the section holding the hit opened");
        assert!(group.scroll_y > 0, "the view went to the hit");
        assert!(drawn_lines(&group).contains(&150));
        assert!(group.cursor_in_window(), "and the caret is drawn on it");

        // The place is shown once: a scroll away afterwards stays.
        group.scroll_y = 0;
        group.ensure_layout(&fonts, rect);
        assert_eq!(group.scroll_y, 0);

        // A hit inside the frontmatter keeps the caret there, where a saved caret
        // is parked on the first line past the block.
        let (_dir, path) = tmp_note("hit-frontmatter", "---\ntitle: lantern\n---\nbody\n");
        let mut hit = EditorPane::pending(&path, SavedView::default());
        hit.place_cursor(11);
        hit.serve_inline();
        assert_eq!(hit.text.cursor(), 11);
        let saved = SavedView {
            cursor: Some(11),
            ..SavedView::default()
        };
        let mut restored = EditorPane::pending(&path, saved);
        restored.serve_inline();
        assert_eq!(restored.text.cursor(), 23);
    }

    #[test]
    fn a_find_match_inside_a_folded_section_opens_it() {
        // The same for Ctrl+F: the bar's match is an offset the view did not pick, so
        // a match inside a collapsed section has to open it rather than select text
        // nobody can see.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 6, 7, 8]);

        // Ctrl+F, then a query that only matches inside the folded section.
        let target = {
            let cursor = pane.text.cursor();
            pane.find.open_at(cursor, &pane.text);
            let mut target = None;
            for c in "detail".chars() {
                target = pane.find.push(c, &pane.text);
            }
            target.expect("the query matches inside the fold")
        };
        pane.text.select_range(target.0, target.1);
        reveal_caret(&mut pane, &fonts, rect);
        pane.ensure_layout(&fonts, rect);

        assert!(pane.folds.is_empty(), "the match's section opened");
        assert!(drawn_lines(&pane).contains(&5), "the match's line is drawn");
        assert!(pane.cursor_in_window());
    }

    #[test]
    fn a_caret_left_behind_a_fold_has_no_caret_box_rather_than_no_editor() {
        // The floor under the openers above, for any offset that reaches the caret
        // without passing them (a session restored against a note edited elsewhere).
        // A hidden line is not on screen, so it has no caret box and nothing scrolls;
        // what it must never do is ask a window that laid out nothing.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(&long_section());
        assert!(pane.toggle_fold_at(&fonts, rect, 0));
        pane.ensure_layout(&fonts, rect);

        pane.text
            .set_cursor(pane.text.rope().line_to_byte(150), false);
        assert!(!pane.scroll_caret_into_view(&fonts, rect));
        assert!(!pane.move_vertical(&fonts, rect, 1, false));
        assert!(!pane.move_line_edge(&fonts, rect, true, false));
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.cursor_in_window(), "no caret is drawn for it");
    }

    #[test]
    fn a_fold_rides_its_heading_through_an_edit_above_it() {
        // The anchor is a line number, so text inserted above has to move it. This
        // drives the remap through `ensure_index`, where the app triggers it.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 6, 7, 8]);

        // Type two fresh lines at the very top.
        pane.text.set_cursor(0, false);
        pane.text.insert_str("added\nlines\n");
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            pane.folds.lines().collect::<Vec<_>>(),
            vec![4],
            "the anchor moved with its heading"
        );
        assert_eq!(
            drawn_lines(&pane),
            vec![0, 1, 2, 3, 4, 8, 9, 10],
            "the same section is still the hidden one"
        );
    }

    #[test]
    fn a_fold_survives_a_line_typed_directly_above_it() {
        // The reported bug, end to end: fold a section, then open a blank line right
        // above its heading. The heading moves down one line and the fold must ride
        // with it, not spring open.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0, 1, 2, 6, 7, 8]);

        // Insert a blank line immediately above `## Setup`, the adjacent case the
        // old boundary math misplaced.
        pane.text
            .set_cursor(pane.text.rope().line_to_byte(2), false);
        pane.text.insert_str("\n");
        pane.ensure_layout(&fonts, rect);
        assert_eq!(
            pane.folds.lines().collect::<Vec<_>>(),
            vec![3],
            "the fold rode its heading down instead of popping open"
        );
        assert_eq!(
            drawn_lines(&pane),
            vec![0, 1, 2, 3, 7, 8, 9],
            "the same section is still the hidden one"
        );
    }

    #[test]
    fn deleting_a_folded_heading_drops_its_fold() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        let ls = pane.text.rope().line_to_byte(2);
        assert!(pane.toggle_fold_at(&fonts, rect, ls));
        pane.ensure_layout(&fonts, rect);

        // Remove the `## ` so line 2 is ordinary prose; the section unfolds.
        pane.text.set_cursor(ls, false);
        for _ in 0..3 {
            pane.text.delete_forward();
        }
        pane.ensure_layout(&fonts, rect);
        assert!(pane.folds.is_empty(), "an anchor off a heading is dropped");
        assert_eq!(drawn_lines(&pane), (0..9).collect::<Vec<_>>());
    }

    #[test]
    fn unfold_all_opens_every_section() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let mut pane = pane_of(FOLDABLE);
        for line in [0, 2, 4] {
            let ls = pane.text.rope().line_to_byte(line);
            pane.toggle_fold_at(&fonts, rect, ls);
        }
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), vec![0], "everything is under `# Guide`");
        assert!(pane.unfold_all());
        pane.ensure_layout(&fonts, rect);
        assert_eq!(drawn_lines(&pane), (0..9).collect::<Vec<_>>());
        assert!(!pane.unfold_all(), "nothing left to unfold");
    }

    #[test]
    fn folds_survive_a_session_round_trip() {
        // What the state file carries, driven through the same conversion the app
        // saves and restores with.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let (_dir, path) = tmp_note("folds-session", FOLDABLE);
        let mut group = restore_group(
            &[store::PaneSession {
                path: Some(path.clone()),
                cursor: 0,
                scroll_y: 0,
                folds: Vec::new(),
                hold: Hold::Open,
            }],
            0,
            None,
            0,
        );
        group.serve_inline();
        let ls = group.active_doc_mut().text.rope().line_to_byte(2);
        assert!(group.active_doc_mut().toggle_fold_at(&fonts, rect, ls));

        let saved = group.to_session();
        assert_eq!(saved.tabs[0].folds, vec![2], "the fold is persisted");

        // Reopening the same file restores it, and it hides the same lines.
        let mut reopened = restore_group(&saved.tabs, saved.active as usize, None, 0);
        reopened.serve_inline();
        assert_eq!(
            reopened.active_doc_mut().folds.lines().collect::<Vec<_>>(),
            vec![2]
        );
        reopened.active_doc_mut().set_scale(Scale::ONE, FONT_SIZE);
        reopened.active_doc_mut().ensure_layout(&fonts, rect);
        assert_eq!(
            drawn_lines(reopened.active_doc_mut()),
            vec![0, 1, 2, 6, 7, 8]
        );
    }

    /// A pane holding `text`, with the cursor parked at the very start so no line
    /// under test is the revealed (active) one.
    fn pane_of(text: &str) -> EditorPane {
        let mut pane = EditorPane::empty();
        pane.text = TextBuffer::from_text(text.to_string());
        pane.set_scale(Scale::ONE, FONT_SIZE);
        pane.text.set_cursor(0, false);
        pane
    }

    /// A pane holding `text`, laid out in an 800x600 column with the cursor at
    /// `cursor`, ready for pointer probes against the real layout.
    fn laid_out(text: &str, cursor: usize) -> (EditorPane, Fonts, Rect) {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut pane = pane_of(text);
        pane.text.set_cursor(cursor, false);
        pane.ensure_layout(&fonts, rect);
        (pane, fonts, rect)
    }

    /// The pointer position over the glyph at byte `at`: a nudge right of its caret,
    /// so the hit lands on the glyph and not on the boundary with the one before, and
    /// halfway down the line.
    fn over(pane: &EditorPane, fonts: &Fonts, at: usize) -> (f32, f32) {
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        let (x, y, h) = layout.caret(fonts, pane.text.rope(), at);
        (x as f32 + 1.0, (y + h / 2) as f32)
    }

    /// The link the pointer finds over the first character of `needle` in `text`,
    /// driving the real layout so the hit-test, the reveal rule, and the code-block
    /// rule all run. `text` is laid under a spacer line that the cursor parks on, so
    /// no line under test is the revealed one (that rule has its own case below).
    fn link_over(text: &str, needle: &str) -> Option<String> {
        let doc = format!("spacer\n{text}");
        let (mut pane, fonts, rect) = laid_out(&doc, 0);
        let at = doc.find(needle).expect("needle not in text");
        let (px, py) = over(&pane, &fonts, at);
        match pane.link_under_pointer(&fonts, rect, px, py)? {
            Target::Url(url) => Some(url),
            Target::Note { path, .. } => panic!("{needle:?} opens the note {path:?}"),
        }
    }

    #[test]
    fn a_bare_url_follows_on_a_click() {
        // Typed straight into the prose, with no markup at all.
        assert_eq!(
            link_over("see https://example.com/a now", "https"),
            Some("https://example.com/a".into())
        );
        // The whole URL is clickable, not just its first character.
        assert_eq!(
            link_over("see https://example.com/a now", "example"),
            Some("https://example.com/a".into())
        );
        // An inline link still resolves to its destination, not its text.
        assert_eq!(
            link_over("see [docs](https://example.com/d) now", "docs"),
            Some("https://example.com/d".into())
        );
        // Ordinary prose is not a link, so a click there just places the caret.
        assert_eq!(link_over("see https://example.com/a now", "now"), None);
    }

    #[test]
    fn a_link_whose_text_shows_another_host_does_not_follow() {
        // The reader sees paypal.com; the click would go to evil.example.
        let doc = "pay at [https://paypal.com/login](https://evil.example/) now";
        assert_eq!(link_over(doc, "paypal"), None);
        // Text that names the target's own host still follows, and so does a bare
        // URL whose path quotes another URL.
        let doc = "see [https://example.com/a](https://example.com/b) now";
        assert_eq!(
            link_over(doc, "example"),
            Some("https://example.com/b".into())
        );
        let url = "https://web.archive.org/web/2020/https://example.com/";
        let doc = format!("see {url} now");
        assert_eq!(link_over(&doc, "archive"), Some(url.into()));
    }

    #[test]
    fn only_a_links_own_glyphs_follow_it() {
        // A URL alone on a line leaves most of the line, and the margins around it,
        // empty. A click on that empty space is a click into the text, so it drops
        // the caret; only the drawn URL follows. Otherwise a note whose first line
        // is a link is nearly impossible to click into.
        let url = "https://example.com/a";
        let doc = format!("{url}\ntail");
        let (mut pane, fonts, rect) = laid_out(&doc, doc.len());
        let (px, py) = over(&pane, &fonts, 0);
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, px, py),
            Some(Target::Url(url.into())),
            "the URL's own glyphs follow"
        );
        let (end_x, _) = over(&pane, &fonts, url.len());
        for (name, x, y) in [
            ("past the last character", end_x + 8.0, py),
            ("the far right of the line", 780.0, py),
            ("the left margin", 1.0, py),
            ("the padding above the first line", px, 1.0),
        ] {
            assert_eq!(
                pane.link_under_pointer(&fonts, rect, x, y),
                None,
                "{name} is not the link"
            );
        }
    }

    #[test]
    fn the_run_out_past_a_wrapped_url_is_not_the_link() {
        // A URL long enough to wrap ends its last row early, leaving the rest of that
        // row blank. The blank part belongs to no glyph, so it is not the link.
        let url = "https://example.com/en/articles/9267400-move-your-personal-account-to-a-team-or-an-enterprise-organization-with-the-existing-notes";
        let doc = format!("spacer\n{url}");
        let (mut pane, fonts, rect) = laid_out(&doc, 0);
        let rows = pane
            .layout_cache
            .as_ref()
            .expect("a built layout")
            .lines()
            .len();
        // The spacer, then the URL over at least two rows.
        assert!(
            rows > 2,
            "the URL has to wrap for this case to mean anything"
        );
        // The tail row: its last glyph is the link, the blank rest of the row is not.
        let (tail_x, tail_y) = over(&pane, &fonts, doc.len() - 1);
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, tail_x, tail_y),
            Some(Target::Url(url.into())),
            "the wrapped tail still follows"
        );
        let (end_x, _) = over(&pane, &fonts, doc.len());
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, end_x + 8.0, tail_y),
            None,
            "the blank run-out after the tail is not the link"
        );
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, 700.0, tail_y),
            None,
            "nor is the far end of that row"
        );
    }

    #[test]
    fn a_link_in_a_table_cell_follows_from_its_own_cell() {
        // A cell's link hit-tests against the glyphs drawn in that cell, so the link
        // follows from its own text and from nowhere else in the row.
        let doc = "| a | b |\n| --- | --- |\n| [docs](https://example.com/t) | plain |\ntail";
        let (mut pane, fonts, rect) = laid_out(doc, doc.len());
        let (px, py) = over(&pane, &fonts, doc.find("docs").expect("link text"));
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, px, py),
            Some(Target::Url("https://example.com/t".into())),
            "the cell's link text follows"
        );
        let (qx, qy) = over(&pane, &fonts, doc.find("plain").expect("plain cell"));
        assert_eq!(
            pane.link_under_pointer(&fonts, rect, qx, qy),
            None,
            "the next cell over is not the link"
        );
    }

    #[test]
    fn a_link_to_a_file_follows_from_its_text_to_the_note() {
        let to = |text: &str, needle: &str| {
            let doc = format!("spacer\n{text}");
            let (mut pane, fonts, rect) = laid_out(&doc, 0);
            pane.path = Some(PathBuf::from("/home/user/notes/specs/links.md"));
            let at = doc.find(needle).expect("needle not in text");
            let (px, py) = over(&pane, &fonts, at);
            pane.link_under_pointer(&fonts, rect, px, py)
        };
        let tabs = Some(Target::Note {
            path: PathBuf::from("/home/user/notes/specs/tabs.md"),
            heading: None,
        });
        assert_eq!(to("see [the tabs](tabs.md) now", "the tabs"), tabs);
        assert_eq!(to("see [`tabs`](tabs.md) now", "abs`"), tabs);
        assert_eq!(to("| a |\n| - |\n| [strip](tabs.md) |", "strip"), tabs);
        assert_eq!(to("see [the tabs](tabs.md) now", "now"), None);
        // The reader sees a web address; the click would open a file, whatever
        // address its path or its fragment quotes.
        for dest in [
            "tabs.md",
            "tabs.md#://example.com",
            "report.pdf#://example.com/login",
            "./https://example.com/x.md",
        ] {
            let link = format!("[https://example.com]({dest})");
            assert_eq!(to(&link, "example"), None, "{dest:?}");
        }
        assert_eq!(to("[run](javascript:alert)", "run"), None);
    }

    #[test]
    fn a_followed_link_opens_a_tab_that_stays_and_a_jump_in_the_note_opens_none() {
        let dir = TestDir::new("follow-link");
        let (from, to) = (dir.join("from.md"), dir.join("to.md"));
        std::fs::write(&from, "# From\n## Below\n").unwrap();
        std::fs::write(&to, "- [ ] milk\n").unwrap();
        let mut group = PaneGroup::empty();
        group.open_or_focus(&from, Opening::Preview);
        group.serve_inline();
        let holds = |group: &PaneGroup| group.tabs.iter().map(|t| t.hold).collect::<Vec<_>>();
        let (at, start) = ((400.0, 140.0), Instant::now());

        group.follow_note(&from, Some("below".to_string()), at, start);
        assert_eq!(
            holds(&group),
            [Hold::Preview],
            "a jump leaves the tab as it is"
        );
        assert_eq!(group.wanted_heading.as_deref(), Some("below"));

        group.follow_note(&to, None, at, start);
        group.serve_inline();
        assert_eq!(holds(&group), [Hold::Preview, Hold::Open]);
        assert_eq!(group.path.as_deref(), Some(to.as_path()));
        group.follow_note(&from, None, at, start);
        group.follow_note(&to, None, at, start);
        assert_eq!(group.tabs.len(), 2, "an open note takes focus");

        // The rest of a double or triple click is dropped; a new click is not.
        let later = |ms| start + Duration::from_millis(ms);
        assert!(group.clicks.absorbs(401.0, 140.0, later(150)));
        assert!(group.clicks.absorbs(400.0, 141.0, later(300)));
        assert!(!group.clicks.absorbs(400.0, 140.0, later(5_000)));
        assert_eq!(
            group.clicks.register(400.0, 140.0, later(5_000)),
            (1, false)
        );
        group.follow_note(&to, None, at, start);
        assert!(!group.clicks.absorbs(400.0, 300.0, later(150)), "elsewhere");
    }

    /// A pane showing a note, after a link in it to path was followed at point at.
    fn followed(dir: &TestDir, path: &Path, at: (f32, f32), now: Instant) -> PaneGroup {
        let from = dir.join("from.md");
        std::fs::write(&from, "# From\n").unwrap();
        let mut group = PaneGroup::empty();
        group.open_loaded(&from);
        group.follow_note(path, Some("later".to_string()), at, now);
        assert!(
            group.serve_inline().relisted,
            "the session saved at the click lists a tab that is not to come back"
        );
        group
    }

    #[test]
    fn a_link_to_a_note_that_does_not_exist_says_so_and_writes_nothing() {
        let dir = TestDir::new("missing-link");
        let to = dir.join("nowhere/new.md");
        let mut group = followed(&dir, &to, (0.0, 0.0), Instant::now());
        assert_eq!(group.missing_path(), Some(to.as_path()));
        assert_eq!(group.tab_count(), 2, "the note holding the link stays open");

        // Typing, autosave and Ctrl+S have no note to act on.
        group.text.insert_str("typed");
        assert_eq!(group.text.text(), "");
        assert!(!group.want_saves());
        group.active_doc_mut().save_on_request();
        group.serve_inline();
        assert_eq!(group.missing_path(), Some(to.as_path()));

        // A restart does not bring the tab back as an empty note.
        let session = group.to_session();
        let paths: Vec<_> = session.tabs.iter().map(|t| t.path.clone()).collect();
        assert_eq!(paths, [Some(dir.join("from.md"))]);
        assert_eq!(session.active, 0);
        group.open_loaded(&dir.join("from.md"));
        group.move_tab(1, 0);
        group.open_or_focus(&dir.join("last.md"), Opening::Keep);
        group.activate(1);
        assert_eq!(
            group.to_session().active,
            0,
            "the one after the missing note"
        );
        assert!(matches!(group.close_tab(2), Closing::Closed));
        assert!(matches!(group.close_tab(0), Closing::Closed));
        assert!(!dir.join("nowhere").exists());

        // A path named any other way is a new note, there to be written.
        group.open_loaded(&to);
        assert!(group.is_ready());
        assert_eq!(group.missing_path(), None);
    }

    #[test]
    fn a_restored_tab_whose_note_is_gone_says_so_once_a_link_or_a_step_leads_to_it() {
        let dir = TestDir::new("missing-restored");
        let (from, gone) = (dir.join("from.md"), dir.join("gone.md"));
        std::fs::write(&from, "[x](gone.md)").unwrap();
        std::fs::write(&gone, "text").unwrap();
        let mut group = PaneGroup::with_seed(0);
        group.open_loaded(&gone);
        group.open_loaded(&from);
        let session = group.to_session();
        std::fs::remove_file(&gone).unwrap();

        for by_link in [true, false] {
            let mut group = restore_group(&session.tabs, session.active as usize, Some(&dir), 8);
            group.serve_inline();
            if by_link {
                group.follow_note(&gone, None, (0.0, 0.0), Instant::now());
            } else {
                group.return_to(&gone, &SavedView::default(), Opening::Keep);
            }
            // Nothing typed is taken and then hidden, before the read answers or after.
            group.text.insert_str("typed");
            group.serve_inline();
            assert_eq!(group.missing_path(), Some(gone.as_path()));
            assert_eq!(group.tab_count(), 2);
            group.text.insert_str("typed");
            assert_eq!(group.text.text(), "");
            assert!(!group.text.is_modified());

            // The button still makes a note that takes text.
            assert!(group.press_create((60.0, 60.0), Instant::now() + Duration::from_secs(5)));
            group.text.insert_str("words");
            group.serve_inline();
            assert_eq!(std::fs::read_to_string(&gone).unwrap(), "words");
            std::fs::remove_file(&gone).unwrap();
        }
    }

    #[test]
    fn a_missing_note_is_made_by_its_button_with_the_folders_over_it() {
        let dir = TestDir::new("create-link");
        let to = dir.join("nowhere/deep/new.md");
        let (at, start) = ((60.0, 120.0), Instant::now());
        let later = |ms| start + Duration::from_millis(ms);
        let mut group = followed(&dir, &to, at, start);

        // The button came up under the pointer, so a double-click on the link ends
        // on it.
        assert!(!group.press_create(at, later(150)));
        group.serve_inline();
        assert!(!dir.join("nowhere").exists());

        assert!(group.press_create(at, later(5_000)));
        assert!(
            group.text.is_modified(),
            "unsaved until the write is confirmed"
        );
        group.serve_inline();
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "");
        assert!(!group.text.is_modified());
        assert_eq!(group.missing_path(), None);
        assert_eq!(group.to_session().tabs.len(), 2);

        // From here it is a note like any other.
        group.text.insert_str("words");
        assert!(group.want_saves());
        group.serve_inline();
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "words");
        assert!(!group.press_create(at, later(9_000)), "made once");
        assert_eq!(group.text.text(), "words");
    }

    #[test]
    fn a_missing_note_loads_when_its_file_turns_up() {
        let dir = TestDir::new("found-link");
        let now = Instant::now();
        let to = dir.join("later.md");

        // A change in its folder that is not the note leaves the tab as it was.
        let mut group = followed(&dir, &to, (0.0, 0.0), now);
        group.want_checks_in(&[dir.to_path_buf()]);
        assert_eq!(group.serve_inline(), Settled::default());
        assert!(group.missing_path().is_some());
        // Caught in the middle of a write, it cannot be read yet.
        std::fs::write(&to, b"# First\n# Later \xc3").unwrap();
        group.want_checks_in(&[dir.to_path_buf()]);
        assert!(group.serve_inline().relisted, "the session lists it now");
        assert!(group.load_error().is_some());
        let text = "# First\n# Later\n";
        std::fs::write(&to, text).unwrap();
        group.want_checks_in(&[dir.to_path_buf()]);
        assert!(group.serve_inline().changed);
        assert_eq!(group.text.text(), text);
        assert!(!group.text.is_modified());
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        group.ensure_layout(&fonts, fold_rect());
        assert_eq!(group.text.cursor(), 8, "at the heading the link named");

        // The link followed again looks again, where no watch told of the file.
        let to = dir.join("unwatched/note.md");
        let mut group = followed(&dir, &to, (0.0, 0.0), now);
        std::fs::create_dir(dir.join("unwatched")).unwrap();
        std::fs::write(&to, "here\n").unwrap();
        group.activate(0);
        group.follow_note(&to, None, (0.0, 0.0), now);
        group.serve_inline();
        assert_eq!(group.text.text(), "here\n");

        // A folder renamed outside may bring a note to where the link leads.
        let (old, new) = (dir.join("old"), dir.join("new"));
        let mut group = followed(&dir, &old.join("note.md"), (0.0, 0.0), now);
        std::fs::create_dir(&new).unwrap();
        std::fs::write(new.join("note.md"), "moved\n").unwrap();
        assert!(group.follow_now(&[moved(&old, &new)]));
        assert_eq!(group.text.text(), "moved\n");

        // The file written as the button is pressed is left for the user to choose.
        let to = dir.join("raced.md");
        let mut group = followed(&dir, &to, (0.0, 0.0), now);
        std::fs::write(&to, "theirs\n").unwrap();
        assert!(group.press_create((0.0, 0.0), now + Duration::from_secs(5)));
        group.serve_inline();
        assert_eq!(group.conflict, Some(DiskConflict::Changed));
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "theirs\n");
    }

    #[test]
    fn a_link_to_a_heading_opens_the_note_at_it() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = fold_rect();
        let filler = "line\n".repeat(80);
        let text = format!(
            "---\ntitle: x\n---\n# Guide\n```\n## Set up\n```\n{filler}## Set up\n{filler}"
        );
        let (_dir, path) = tmp_note("heading-link", &text);
        let at = text.rfind("## Set up").expect("the heading");

        let mut group = PaneGroup::empty();
        group.open_or_focus(&path, Opening::Keep);
        group.active_doc_mut().go_to_heading("set-up".to_string());
        group.ensure_layout(&fonts, rect);
        group.serve_inline();
        group.ensure_layout(&fonts, rect);
        assert_eq!(
            group.text.cursor(),
            at,
            "the heading, not the code above it"
        );
        let caret_top = |group: &PaneGroup| {
            let layout = group.layout_cache.as_ref().expect("a built layout");
            layout
                .caret(&fonts, group.text.rope(), group.text.cursor())
                .1
                - group.scroll_y
        };
        assert_eq!(caret_top(&group), group.scale.px(MARGIN), "at the top");

        // The place is gone to once, and an open note goes to it as well.
        group.scroll_y = 0;
        group.ensure_layout(&fonts, rect);
        assert_eq!(group.scroll_y, 0);
        group.active_doc_mut().go_to_heading("guide".to_string());
        group.ensure_layout(&fonts, rect);
        assert_eq!(group.text.cursor(), text.find("# Guide").expect("a title"));

        // A heading inside a folded section, once its fold is open.
        let (_dir, path) = tmp_note(
            "folded-heading-link",
            &format!("# Outer\n{filler}## Inner\n{filler}"),
        );
        group.open_or_focus(&path, Opening::Keep);
        group.serve_inline();
        assert!(group.toggle_fold_at(&fonts, rect, 0));
        group.ensure_layout(&fonts, rect);
        group.active_doc_mut().go_to_heading("inner".to_string());
        group.ensure_layout(&fonts, rect);
        assert_eq!(caret_top(&group), group.scale.px(MARGIN), "out of the fold");

        // From a caret in the frontmatter, which hides once the caret has left it.
        let (_dir, path) = tmp_note(
            "front-heading-link",
            &format!(
                "---\n{}---\n{filler}## Inner\n{filler}",
                "key: x\n".repeat(20)
            ),
        );
        group.open_or_focus(&path, Opening::Keep);
        group.serve_inline();
        group.text.set_cursor(6, false);
        group.ensure_layout(&fonts, rect);
        group.active_doc_mut().go_to_heading("inner".to_string());
        group.ensure_layout(&fonts, rect);
        assert_eq!(caret_top(&group), group.scale.px(MARGIN), "from the top");

        // A heading the note does not have leaves the caret and the view alone.
        let before = (group.text.cursor(), group.scroll_y);
        group.active_doc_mut().go_to_heading("nowhere".to_string());
        group.ensure_layout(&fonts, rect);
        assert_eq!((group.text.cursor(), group.scroll_y), before);
    }

    #[test]
    fn a_url_in_a_fenced_code_block_is_code_not_a_link() {
        // The block is not parsed as inline markdown, so the URL renders as plain
        // code; following it would mean the pointer offering a link the painter never
        // drew. The same URL outside the fence is still a link.
        let text = "```sh\ncurl https://example.com/a\n```\nsee https://example.com/b\n";
        assert_eq!(link_over(text, "https://example.com/a"), None);
        assert_eq!(
            link_over(text, "https://example.com/b"),
            Some("https://example.com/b".into())
        );
    }

    #[test]
    fn a_url_on_the_cursors_own_line_stays_editable() {
        // The active line shows its raw source and belongs to the keyboard: clicking
        // a URL there places the caret rather than launching a browser, which is what
        // lets a URL be edited at all.
        let text = "see https://example.com/a now";
        let at = text.find("https").expect("url present");
        let (mut pane, fonts, rect) = laid_out(text, at);
        let (px, py) = over(&pane, &fonts, at);
        assert_eq!(pane.link_under_pointer(&fonts, rect, px, py), None);
    }

    /// Whether the fenced-block delimiter line starting at `fence_start` shows its
    /// ``` backticks (any visible marker run) in the pane's built layout.
    fn fence_backticks_shown(pane: &EditorPane, fence_start: usize) -> bool {
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        let line = layout
            .lines()
            .iter()
            .find(|l| l.start == fence_start)
            .expect("the fence's visual line");
        layout
            .run_slice(line)
            .iter()
            .any(|r| matches!(r.kind, markdown::SpanKind::Marker) && r.visible)
    }

    #[test]
    fn dragging_a_selection_over_a_fence_keeps_the_backticks_visible() {
        // The reported bug: selecting the ``` of a fenced block used to blank the
        // whole delimiter line for the length of the drag, so you dragged over
        // nothing and the backticks only reappeared on release.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "```\ncode\n```\n";
        let rect = Rect {
            x: 0,
            y: 0,
            w: 600,
            h: 400,
        };
        let mut pane = EditorPane::empty();
        pane.text = TextBuffer::from_text(text.to_string());
        pane.set_scale(Scale::ONE, FONT_SIZE);

        // Anchor at the top and drag down across the opening fence.
        pane.text.set_cursor(0, false);
        pane.drag = Some(DragSelect::text((0, 0), DragGrain::Char));
        pane.text.set_cursor(text.len(), true);
        pane.ensure_layout(&fonts, rect);
        assert!(
            fence_backticks_shown(&pane, 0),
            "the ``` stays visible while the drag sweeps over it"
        );
    }

    #[test]
    fn a_drag_that_starts_on_a_rendered_rule_selects_out_of_it() {
        // The reported bug: pressing a rendered `---` selected the rule but armed no
        // drag, so sweeping off it selected nothing at all.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "above\n---\nbelow\n";
        let rect = Rect {
            x: 0,
            y: 0,
            w: 600,
            h: 400,
        };
        let mut pane = EditorPane::empty();
        pane.text = TextBuffer::from_text(text.to_string());
        pane.set_scale(Scale::ONE, FONT_SIZE);
        pane.ensure_layout(&fonts, rect);
        let (above_y, rule_y, below_y) = {
            let layout = pane.layout_cache.as_ref().expect("a layout");
            let y = |i: usize| layout.lines()[i].baseline as f32;
            (y(0), y(1), y(2))
        };

        assert!(
            pane.press_rule(&fonts, rect, rule_y),
            "the press lands on the rendered rule"
        );
        assert_eq!(
            pane.text.selection(),
            Some((6, 9)),
            "the press selects the whole rule"
        );
        assert!(pane.dragging(), "and arms a drag anchored on it");

        // Sweeping down past the end of the line below takes the rule with it.
        assert!(pane.drag_to(&fonts, rect, 10_000.0, below_y));
        assert_eq!(pane.text.selection(), Some((6, 15)));
        // Sweeping the other way keeps the rule whole and grows upward instead.
        assert!(pane.drag_to(&fonts, rect, 0.0, above_y));
        assert_eq!(pane.text.selection(), Some((0, 9)));

        pane.end_drag();
        assert!(!pane.dragging());
        assert!(
            !pane.drag_to(&fonts, rect, 0.0, below_y),
            "a released drag no longer follows the pointer"
        );
    }

    #[test]
    fn double_clicking_a_rendered_rule_keeps_the_selection_on_the_rule() {
        // The reported bug: the first click selects the rule, and that selection
        // reveals its raw `---`, so the second click finds text where the rule was
        // and falls through to the word gesture. The dashes are separators like the
        // blank lines flanking them, so the selection ran out through both
        // paragraphs.
        let (mut pane, fonts, rect) = laid_out("above\n\n---\n\nbelow\n", 0);
        let rule_y = {
            let layout = pane.layout_cache.as_ref().expect("a layout");
            layout.lines()[2].baseline as f32
        };

        assert!(
            pane.press_rule(&fonts, rect, rule_y),
            "the first click lands on the rendered rule"
        );
        assert_eq!(pane.text.selection(), Some((7, 10)));

        // Same pointer, second click: the source now shows, so no rule is hit.
        pane.ensure_layout(&fonts, rect);
        assert!(
            !pane.press_rule(&fonts, rect, rule_y),
            "the revealed line is editable text, not a rule"
        );
        pane.press_word(&fonts, rect, 10_000.0, rule_y);
        assert_eq!(pane.text.selected_text().as_deref(), Some("---"));
    }

    #[test]
    fn a_drag_after_a_double_click_extends_by_whole_words() {
        let (mut pane, fonts, rect) = laid_out("alpha beta gamma delta\n", 0);
        // The double-click takes "beta" (bytes 6..10).
        let (px, py) = over(&pane, &fonts, 7);
        pane.press_word(&fonts, rect, px, py);
        assert_eq!(pane.text.selected_text().as_deref(), Some("beta"));
        assert!(pane.dragging(), "the double-click arms a word-grained drag");
        // Sweeping part-way into "gamma" takes the whole word, not the letters swept.
        let (gx, gy) = over(&pane, &fonts, 13);
        assert!(pane.drag_to(&fonts, rect, gx, gy));
        assert_eq!(pane.text.selected_text().as_deref(), Some("beta gamma"));
        // Sweeping back past the press pulls in "alpha" whole and keeps "beta".
        let (ax, ay) = over(&pane, &fonts, 2);
        assert!(pane.drag_to(&fonts, rect, ax, ay));
        assert_eq!(pane.text.selected_text().as_deref(), Some("alpha beta"));
    }

    #[test]
    fn a_drag_after_a_triple_click_extends_by_whole_lines() {
        let (mut pane, fonts, rect) = laid_out("first line\nsecond line\nthird line\n", 0);
        // The triple-click takes the second line (bytes 11..22).
        let (px, py) = over(&pane, &fonts, 13);
        pane.press_line(&fonts, rect, px, py);
        assert_eq!(pane.text.selected_text().as_deref(), Some("second line"));
        // Sweeping part-way into the third line takes all of it.
        let (tx, ty) = over(&pane, &fonts, 25);
        assert!(pane.drag_to(&fonts, rect, tx, ty));
        assert_eq!(
            pane.text.selected_text().as_deref(),
            Some("second line\nthird line")
        );
    }

    /// An image store holding one decoded 80x80 picture under cat.png.
    fn cat_store() -> ImageStore {
        ImageStore::from_decoded(vec![(
            "cat.png".to_string(),
            crate::render::image::Image {
                pixels: vec![0; 80 * 80 * 4],
                width: 80,
                height: 80,
            },
        )])
    }

    #[test]
    fn a_drag_off_a_pressed_picture_hands_the_selection_to_the_text() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut pane = pane_of("![x](cat.png)\nafter\n");
        pane.images = cat_store();
        pane.ensure_layout(&fonts, rect);
        // A point on the picture itself, found the way the pointer finds it.
        let (ix, iy) = {
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            let y = (0..rect.h)
                .map(|y| y as f32)
                .find(|&y| layout.image_at(&fonts, 60.0, y).is_some())
                .expect("the picture's rows");
            (60.0, y + 4.0)
        };

        assert_eq!(
            pane.image_press(&fonts, rect, ix, iy),
            ImagePress::Picture,
            "the press lands on the picture"
        );
        assert_eq!(pane.selected_picture(), Some(0), "which the press selects");
        assert!(pane.text.selection().is_none(), "with no text selected yet");
        assert!(pane.dragging(), "and a drag anchored on the image's line");

        // A jitter that stays on the picture leaves it selected, rather than
        // text-selecting the collapsed source line under it.
        assert!(!pane.drag_to(&fonts, rect, ix + 1.0, iy + 1.0));
        assert_eq!(pane.selected_picture(), Some(0));
        assert!(pane.text.selection().is_none());

        // Sweeping into the text below hands over to a text selection, which carries
        // the image line with it.
        let (tx, ty) = over(&pane, &fonts, 19);
        assert!(pane.drag_to(&fonts, rect, tx, ty));
        assert_eq!(
            pane.selected_picture(),
            None,
            "the picture's border gives way"
        );
        assert_eq!(pane.text.selection(), Some((0, 19)));

        // Sweeping back onto the picture takes it as a picture again.
        assert!(pane.drag_to(&fonts, rect, ix, iy));
        assert_eq!(pane.selected_picture(), Some(0));
        assert!(pane.text.selection().is_none());
    }

    /// A note that opens with an 80px picture over a line of text, laid out in an
    /// 800x600 column with the caret parked in that text at byte 16, so the picture
    /// shows alone with its source collapsed. Also returns the picture's rectangle.
    fn picture_note() -> (EditorPane, Fonts, Rect, Rect) {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut pane = pane_of("![x](cat.png)\nafter\n");
        pane.images = cat_store();
        pane.text.set_cursor(16, false);
        pane.ensure_layout(&fonts, rect);
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        let picture = layout
            .image_rect(&fonts, &layout.lines()[0])
            .expect("the note opens with a picture alone");
        (pane, fonts, rect, picture)
    }

    #[test]
    fn only_a_point_on_the_picture_is_under_the_pointer() {
        let (mut pane, fonts, rect, pic) = picture_note();
        let mid_y = (pic.y + pic.h / 2) as f32;
        let mid = ((pic.x + pic.w / 2) as f32, mid_y);
        assert_eq!(
            pane.picture_under_pointer(&fonts, rect, mid.0, mid.1),
            Some(0)
        );
        // Beside the picture on its own line, and on the text below it, the right
        // click is on the note, not on the picture.
        let beside = ((pic.x + pic.w + 40) as f32, mid_y);
        assert_eq!(
            pane.picture_under_pointer(&fonts, rect, beside.0, beside.1),
            None
        );
        let (tx, ty) = over(&pane, &fonts, 16);
        assert_eq!(pane.picture_under_pointer(&fonts, rect, tx, ty), None);
    }

    #[test]
    fn a_press_around_a_picture_selects_it() {
        // Above the picture or level with its upper half selects it on its side
        // above (0); below it or level with its lower half on its side below (13).
        // Neither reveals the source.
        let (_, _, _, pic) = picture_note();
        let (upper, lower) = ((pic.y + 5) as f32, (pic.y + pic.h - 5) as f32);
        let probes = [
            ("the margin above the note", ((pic.x + 10) as f32, 1.0), 0),
            (
                "the padding above it",
                ((pic.x + pic.w - 5) as f32, (pic.y - 2) as f32),
                0,
            ),
            (
                "the margin left of its upper half",
                ((pic.x - 10) as f32, upper),
                0,
            ),
            (
                "the space right of its lower half",
                ((pic.x + pic.w + 40) as f32, lower),
                13,
            ),
            (
                "the padding below it",
                ((pic.x + 5) as f32, (pic.y + pic.h + 2) as f32),
                13,
            ),
        ];
        for (place, (px, py), on) in probes {
            let (mut pane, fonts, rect, _) = picture_note();
            assert_eq!(
                pane.image_press(&fonts, rect, px, py),
                ImagePress::Missed,
                "{place}: off the picture, so the press is the text's"
            );
            assert_eq!(
                pane.cursor_shape_at(&fonts, rect, px, py),
                wp_cursor_shape_device_v1::SHAPE_TEXT,
                "{place}: the I-beam, since a click there places the caret"
            );
            pane.press_at(&fonts, rect, px, py, false);
            pane.release_drag();
            assert_eq!(pane.text.cursor(), on, "{place}");
            assert_eq!(pane.selected_picture(), Some(0), "{place}: selected");
            pane.ensure_layout(&fonts, rect);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            assert!(
                layout.lines()[0].image.is_some_and(|img| img.selected),
                "{place}: the picture shows alone and selected, its source collapsed"
            );
        }
    }

    #[test]
    fn a_double_click_around_a_picture_selects_it_as_a_click_does() {
        // A word of the hidden source would reveal it.
        let (mut pane, fonts, rect, pic) = picture_note();
        let (px, py) = ((pic.x + pic.w + 40) as f32, (pic.y + pic.h - 5) as f32);
        pane.press_word(&fonts, rect, px, py);
        pane.release_drag();
        assert_eq!(pane.text.selection(), None);
        assert_eq!((pane.text.cursor(), pane.selected_picture()), (13, Some(0)));
    }

    #[test]
    fn clicking_a_picture_closes_the_source_the_caret_was_editing() {
        // Two pictures, a on 0..13 and b on 14..27. The caret inside b's source shows
        // it. A click on a moves the caret onto a, so b's source closes and stays
        // closed through the clicks that follow.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut pane = pane_of("![a](cat.png)\n![b](cat.png)\n");
        pane.images = cat_store();
        pane.text.set_cursor(18, false);
        let b_open = |pane: &mut EditorPane| {
            pane.ensure_layout(&fonts, rect);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            layout
                .lines()
                .iter()
                .any(|l| l.start == 14 && l.image.is_none())
        };
        assert!(
            b_open(&mut pane),
            "b's source shows while the caret is in it"
        );
        for (click, height, on) in [(0, 0.25, 0), (1, 0.25, 0), (2, 0.75, 13)] {
            let a = {
                let layout = pane.layout_cache.as_ref().expect("a built layout");
                layout
                    .image_rect(&fonts, &layout.lines()[0])
                    .expect("a is the first row")
            };
            // Clear of the corner button, which a selected picture draws.
            let (px, py) = ((a.x + 10) as f32, a.y as f32 + a.h as f32 * height);
            assert_eq!(pane.image_press(&fonts, rect, px, py), ImagePress::Picture);
            pane.release_drag();
            assert_eq!(pane.selected_picture(), Some(0), "click {click} selects a");
            assert_eq!(
                pane.text.cursor(),
                on,
                "click {click}: the side by the half"
            );
            assert!(!b_open(&mut pane), "click {click}: b's source stays closed");
        }
    }

    #[test]
    fn the_button_opens_a_selected_pictures_source_and_closes_it_again() {
        let (mut pane, fonts, rect, pic) = picture_note();
        let button = |pane: &mut EditorPane| {
            pane.ensure_layout(&fonts, rect);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            let row = layout
                .lines()
                .iter()
                .find(|l| l.image.is_some())
                .expect("the picture's row");
            let pic = layout.image_rect(&fonts, row).expect("the picture");
            let b = crate::layout::image_button_rect(&pic, Scale::ONE);
            ((b.x + 2) as f32, (b.y + 2) as f32)
        };
        // A click on the upper half selects the picture, which draws the button.
        let (px, py) = ((pic.x + 10) as f32, (pic.y + 10) as f32);
        assert_eq!(pane.image_press(&fonts, rect, px, py), ImagePress::Picture);
        pane.release_drag();
        assert_eq!(pane.selected_picture(), Some(0));

        // The button opens the source: the caret is now at its start, as text.
        let (bx, by) = button(&mut pane);
        assert_eq!(pane.image_press(&fonts, rect, bx, by), ImagePress::Button);
        assert_eq!(pane.raw_image, Some(0));
        assert_eq!(pane.selected_picture(), None, "the caret is in the source");

        // The button stays drawn while the source is open, and closes it from
        // inside, putting the caret back on the picture.
        pane.text.set_cursor(5, false);
        let (bx, by) = button(&mut pane);
        assert_eq!(pane.image_press(&fonts, rect, bx, by), ImagePress::Button);
        assert_eq!(pane.raw_image, None);
        assert_eq!((pane.text.cursor(), pane.selected_picture()), (13, Some(0)));
        pane.ensure_layout(&fonts, rect);
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        assert!(
            layout.lines()[0].image.is_some(),
            "the source is collapsed again"
        );
    }

    #[test]
    fn a_press_below_a_note_ending_on_a_picture_goes_to_the_end() {
        // The page under the note belongs to the text: a press there lands at the
        // document's end, after the picture, which reveals nothing.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let mut pane = pane_of("top\n![x](cat.png)");
        pane.images = cat_store();
        pane.ensure_layout(&fonts, rect);
        let (px, py) = (60.0, 560.0);
        assert_eq!(pane.image_press(&fonts, rect, px, py), ImagePress::Missed);
        pane.press_at(&fonts, rect, px, py, false);
        pane.release_drag();
        assert_eq!(pane.text.cursor(), 17, "after the picture");
        pane.ensure_layout(&fonts, rect);
        let layout = pane.layout_cache.as_ref().expect("a built layout");
        assert!(layout.lines()[1].image.is_some() && layout.lines().len() == 2);
    }

    /// A group of `n` tabs, each stamped with a distinct `scroll_y` so a test can
    /// track where a given document lands after a reorder.
    fn marked_group(n: i32) -> PaneGroup {
        let mut g = PaneGroup::empty();
        for i in 0..n {
            g.new_tab();
            g.active_doc_mut().scroll_y = i;
        }
        g
    }

    fn order(g: &PaneGroup) -> Vec<i32> {
        g.docs().map(|d| d.scroll_y).collect()
    }

    /// The strip's labels, in order.
    fn tab_labels(g: &PaneGroup) -> Vec<&str> {
        g.tab_views().map(|t| t.label).collect()
    }

    /// Which tabs are pinned, in order.
    fn pinned_flags(g: &PaneGroup) -> Vec<bool> {
        g.tab_views().map(|t| t.hold == Hold::Pinned).collect()
    }

    /// Each tab's hold, in order.
    fn holds(g: &PaneGroup) -> Vec<Hold> {
        g.tab_views().map(|t| t.hold).collect()
    }

    #[test]
    fn move_tab_reorders_and_carries_the_active_document() {
        // Documents 0..4; make document 1 (the second) active, then drag the first
        // tab to the third slot. The middle tabs slide left, and the active follows
        // its document to the slot it now occupies.
        let mut g = marked_group(4);
        g.activate(1);
        g.move_tab(0, 2);
        assert_eq!(order(&g), vec![1, 2, 0, 3]);
        assert_eq!(g.active_index(), 0);
    }

    #[test]
    fn move_tab_follows_the_dragged_tab_when_it_is_active() {
        // Dragging the active tab itself: it stays active in its new slot.
        let mut g = marked_group(4);
        g.activate(0);
        g.move_tab(0, 3);
        assert_eq!(order(&g), vec![1, 2, 3, 0]);
        assert_eq!(g.active_index(), 3);
    }

    #[test]
    fn detach_and_insert_carry_a_tab_across_panes() {
        // Pane A holds tabs 0,1,2 with the middle one active; pane B holds two tabs
        // marked apart (10, 11) with the second active.
        let mut a = marked_group(3);
        a.activate(1);
        let mut b = marked_group(2);
        {
            let mut docs = b.docs_mut();
            docs.next().unwrap().scroll_y = 10;
            docs.next().unwrap().scroll_y = 11;
        }

        // Drag A's active tab out: it leaves A, whose active falls to the neighbor
        // that slid into its place.
        let doc = a.detach(1).expect("a tab to detach");
        assert_eq!(doc.scroll_y, 1);
        assert_eq!(order(&a), vec![0, 2]);
        assert_eq!(a.active_index(), 1);

        // Drop it at the front of B: B now owns it and makes it active.
        let landed = b.insert_tab(0, doc);
        assert_eq!(landed, 0);
        assert_eq!(order(&b), vec![1, 10, 11]);
        assert_eq!(b.active_index(), 0);

        // An out-of-range detach is a no-op that hands back nothing.
        assert!(a.detach(9).is_none());
        assert_eq!(order(&a), vec![0, 2]);
    }

    #[test]
    fn toggle_pin_flips_only_the_named_tab() {
        let mut g = marked_group(3);
        assert!(!g.is_pinned(1));
        g.toggle_pin(1);
        assert_eq!(pinned_flags(&g), vec![false, true, false]);
        g.toggle_pin(1);
        assert!(!g.is_pinned(1));
        // An out-of-range toggle changes nothing and reads as unpinned.
        g.toggle_pin(9);
        assert_eq!(pinned_flags(&g), vec![false, false, false]);
        assert!(!g.is_pinned(9));
    }

    #[test]
    fn a_pin_rides_its_tab_through_a_reorder() {
        // Pin the first tab, then drag it to the last slot: the pin follows the tab,
        // not the slot it left.
        let mut g = marked_group(4);
        g.toggle_pin(0);
        g.move_tab(0, 3);
        assert_eq!(order(&g), vec![1, 2, 3, 0]);
        assert_eq!(pinned_flags(&g), vec![false, false, false, true]);
    }

    #[test]
    fn a_pin_crosses_the_split_with_its_tab() {
        // A tab dragged to the other pane arrives as a fresh, unpinned tab; the drag
        // path re-applies the pin, so carrying its state is set_pinned's job.
        let mut a = marked_group(2);
        a.toggle_pin(0);
        let pinned = a.is_pinned(0);
        let doc = a.detach(0).expect("a tab to detach");
        let mut b = marked_group(1);
        let landed = b.insert_tab(0, doc);
        assert!(!b.is_pinned(landed), "arrives unpinned");
        b.set_pinned(landed, pinned);
        assert!(b.is_pinned(landed), "the pin is carried over");
    }

    #[test]
    fn insert_tab_clamps_past_the_end() {
        let mut b = marked_group(2);
        let doc = EditorPane::empty();
        let landed = b.insert_tab(99, doc);
        assert_eq!(landed, 2);
        assert_eq!(b.active_index(), 2);
    }

    #[test]
    fn move_tab_ignores_out_of_range_and_no_op_moves() {
        let mut g = marked_group(3);
        g.activate(2);
        g.move_tab(1, 1); // no-op
        g.move_tab(0, 9); // out of range
        g.move_tab(9, 0); // out of range
        assert_eq!(order(&g), vec![0, 1, 2]);
        assert_eq!(g.active_index(), 2);
    }

    #[test]
    fn columns_lay_out_tree_and_two_editors_with_splitters() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: true,
        };
        let cols = panes.columns(1000, 700, 0, 0, Scale::ONE, None);
        // Every column is measured from the rail's right edge, not the window's.
        let tree = cols.tree.expect("tree shown");
        assert_eq!((tree.x, tree.w, tree.h), (RAIL_W, 200, 700));
        assert_eq!(cols.splitters[0].expect("tree splitter").x, RAIL_W + 200);
        let a = cols.editors[0].expect("editor A");
        let b = cols.editors[1].expect("editor B");
        assert_eq!(a.x, RAIL_W + 200 + SPLITTER);
        assert_eq!(cols.splitters[1].expect("content splitter").x, a.x + a.w);
        // The content area splits evenly, and every column is full height.
        assert!((a.w - b.w).abs() <= 1);
        assert_eq!(a.h, 700);
        assert_eq!(a.x + a.w + SPLITTER + b.w, 1000);
    }

    #[test]
    fn soloing_a_pane_keeps_the_tree_and_drops_the_other_pane() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: true,
        };
        // A diff review solos pane 1: the tree stays (the file explorer is not hidden),
        // the other editor and the pane splitter fall away, and the diff pane spans from
        // the tree's right edge to the window.
        let cols = panes.columns(1000, 700, 20, 30, Scale::ONE, Some(1));
        let tree = cols
            .tree
            .expect("the tree stays visible during a diff review");
        assert_eq!((tree.x, tree.w), (RAIL_W, 200));
        assert!(cols.editors[0].is_none(), "the other pane is hidden");
        assert!(cols.splitters[1].is_none(), "no pane splitter");
        let diff = cols.editors[1].expect("the soloed pane");
        assert_eq!(diff.x, RAIL_W + 200 + SPLITTER);
        assert_eq!(diff.x + diff.w, 1000);
        assert!(cols.tab_strips[1].is_some() && cols.tab_strips[0].is_none());
    }

    #[test]
    fn the_rail_is_the_outermost_column_and_the_only_full_height_one() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: false,
        };
        let cols = panes.columns(1000, 700, 20, 30, Scale::ONE, None);
        // The rail runs the whole window height, beside the header, which starts where
        // the rail ends.
        assert_eq!(
            (cols.rail.x, cols.rail.y, cols.rail.w, cols.rail.h),
            (0, 0, RAIL_W, 700)
        );
        assert_eq!(
            (cols.header.x, cols.header.y, cols.header.w, cols.header.h),
            (RAIL_W, 0, 1000 - RAIL_W, 20)
        );
        // Nothing else reaches into it: the sidebar starts at its edge, every
        // column still ends at the window's, and the bar's strip stays clear of it.
        let tree = cols.tree.expect("tree shown");
        let a = cols.editors[0].expect("editor A");
        let strip = cols.tab_strips[0].expect("strip A");
        assert_eq!(tree.x, cols.rail.x + cols.rail.w);
        assert!(strip.x >= cols.rail.x + cols.rail.w);
        assert_eq!(strip.x + strip.w, a.x + a.w);
        assert_eq!(a.x + a.w, 1000);
    }

    #[test]
    fn the_rail_keeps_its_chips_on_the_trees_first_line() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: false,
        };
        let cols = panes.columns(1000, 700, 20, 30, Scale::ONE, None);
        // The rail is drawn full height, but its chips take the column beneath the
        // header, so they start where the tree does.
        let chips = cols.rail_chips;
        assert_eq!((chips.x, chips.w), (cols.rail.x, cols.rail.w));
        assert_eq!((chips.y, chips.h), (20, 680));
        assert_eq!(chips.y, cols.tree.expect("tree shown").y);
        assert_eq!(chips.y + chips.h, cols.rail.y + cols.rail.h);
    }

    #[test]
    fn the_rail_never_outgrows_a_narrow_window() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: false,
        };
        // A window squeezed narrower than the rail gives it what there is, and the
        // columns beside it collapse to nothing rather than to a negative width.
        let cols = panes.columns(20, 700, 20, 30, Scale::ONE, None);
        assert_eq!(cols.rail.w, 20);
        assert_eq!((cols.header.x, cols.header.w), (20, 0));
        assert_eq!(cols.bar.w, 0);
        let a = cols.editors[0].expect("editor A");
        assert_eq!(a.w, 0);
    }

    #[test]
    fn the_rail_scales_with_the_display() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: false,
        };
        let scale = Scale::from_120(240);
        let cols = panes.columns(2000, 1400, 40, 60, scale, None);
        assert_eq!(cols.rail.w, scale.px(RAIL_W));
        assert_eq!(cols.header.x, scale.px(RAIL_W));
        assert_eq!(cols.tree.expect("tree shown").x, scale.px(RAIL_W));
    }

    #[test]
    fn columns_reserve_the_header_and_the_bar_and_align_strips() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: true,
        };
        let cols = panes.columns(1000, 700, 20, 30, Scale::ONE, None);
        // The sidebar starts below the header, and the panes below their tabs too.
        let tree = cols.tree.expect("tree shown");
        assert_eq!((tree.y, tree.h), (20, 680));
        assert_eq!((cols.bar.y, cols.bar.h), (20, 30));
        assert_eq!(cols.bar.x, tree.x + tree.w, "the bar is beside the tree");
        let a = cols.editors[0].expect("editor A");
        let b = cols.editors[1].expect("editor B");
        assert_eq!((a.y, a.h), (50, 650));
        assert_eq!((b.y, b.h), (50, 650));
        // Each pane's tab strip sits above its column at the bar height, starting at
        // the divider line so the first tab abuts it with no gap.
        let strip_a = cols.tab_strips[0].expect("strip A");
        let strip_b = cols.tab_strips[1].expect("strip B");
        let line_a = divider_line(cols.splitters[0].expect("splitter 0"), Scale::ONE);
        let line_b = divider_line(cols.splitters[1].expect("splitter 1"), Scale::ONE);
        let (left_a, left_b) = (line_a.x + line_a.w, line_b.x + line_b.w);
        assert_eq!(
            (strip_a.x, strip_a.y, strip_a.w, strip_a.h),
            (left_a, 20, a.w + (a.x - left_a), 30)
        );
        assert_eq!(
            (strip_b.x, strip_b.w, strip_b.h),
            (left_b, b.w + (b.x - left_b), 30)
        );
        // Each strip still ends at its column's right edge, so they never overlap.
        assert_eq!(strip_a.x + strip_a.w, a.x + a.w);
        assert_eq!(strip_b.x + strip_b.w, b.x + b.w);
        assert!(strip_a.x + strip_a.w <= strip_b.x);
    }

    #[test]
    fn hidden_sidebar_fills_the_strip_beside_the_rail() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: false,
            second_open: false,
        };
        let cols = panes.columns(1000, 700, 20, 30, Scale::ONE, None);
        let strip_a = cols.tab_strips[0].expect("strip A");
        assert_eq!((strip_a.x, strip_a.w), (RAIL_W, 1000 - RAIL_W));
        assert!(cols.tab_strips[1].is_none());
    }

    #[test]
    fn open_replaces_a_blank_new_tab_then_stacks_and_dedups() {
        let dir = TestDir::new("group");
        let a = dir.join("a.md");
        let b = dir.join("b.md");
        std::fs::write(&a, b"alpha").expect("write a");
        std::fs::write(&b, b"beta").expect("write b");

        let mut group = PaneGroup::empty();
        // An empty pane has no tabs; opening a file gives it its first tab.
        assert!(!group.has_tabs());
        group.open_loaded(&a);
        assert_eq!(tab_labels(&group), vec!["a"]);
        assert_eq!(group.active_index(), 0);
        // A second, different file stacks a new tab and focuses it.
        group.open_loaded(&b);
        assert_eq!(tab_labels(&group), vec!["a", "b"]);
        assert_eq!(group.active_index(), 1);
        // Reopening the first file focuses its existing tab, no duplicate.
        group.open_loaded(&a);
        assert_eq!(tab_labels(&group).len(), 2);
        assert_eq!(group.active_index(), 0);
        // A fresh blank tab (the new-tab button) is replaced in place by an open.
        group.new_tab();
        assert_eq!(tab_labels(&group), vec!["a", "b", "untitled"]);
        let c = dir.join("c.md");
        std::fs::write(&c, b"gamma").expect("write c");
        group.open_loaded(&c);
        assert_eq!(tab_labels(&group), vec!["a", "b", "c"]);
    }

    /// Carry out a tree edit through the file lane's own work and apply its answer,
    /// as the tree does, returning where the entry went.
    fn through_lane(group: &mut PaneGroup, edit: tree::EntryOp) -> PathBuf {
        let mut desk = FileDesk::default();
        let mut sent = Vec::new();
        desk.start_entry(edit).expect("started");
        desk.pump(&mut [], 0, std::time::Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        let Some(crate::lane::file::Answer::EntryDone { op, result }) =
            sent.pop().map(crate::lane::file::serve)
        else {
            panic!("a tree edit's answer");
        };
        desk.entry_done(op, &result, std::slice::from_mut(group))
            .expect("the edit in flight");
        result.expect("the edit is made")
    }

    #[test]
    fn a_renamed_folder_carries_its_open_notes_along() {
        let root = TestDir::new("relocate");
        std::fs::create_dir_all(root.join("notes/sub")).expect("mkdir notes/sub");
        std::fs::create_dir_all(root.join("notes2")).expect("mkdir notes2");
        let (a, b, c) = (
            root.join("notes/a.md"),
            root.join("notes/sub/b.md"),
            root.join("notes2/c.md"),
        );
        for p in [&a, &b, &c] {
            std::fs::write(p, b"text\n").expect("write a note");
        }
        for pic in ["pic.png", "later.png"] {
            std::fs::write(
                root.join("notes").join(pic),
                include_bytes!("../testdata/images/tiny.png"),
            )
            .expect("write a picture");
        }

        let mut group = PaneGroup::empty();
        for p in [&a, &b, &c] {
            group.open_loaded(p);
        }
        // The note carries an unsaved edit and a decoded picture across the rename.
        group.open_loaded(&a);
        group.active_doc_mut().text.insert_str("edit ");
        group
            .active_doc_mut()
            .images
            .ensure("pic.png", Waiting::Placeholder);
        ImageDesk::default().serve_inline(std::slice::from_mut(&mut group));

        let from = root.join("notes");
        let rename = tree::EntryEdit::Rename {
            path: from.clone(),
            is_dir: true,
        };
        let to = through_lane(&mut group, rename.op("journal").unwrap().unwrap());

        // Every tab inside the folder follows it; notes2 only shares a prefix.
        let paths: Vec<PathBuf> = group.docs().filter_map(|d| d.path.clone()).collect();
        assert_eq!(paths, [to.join("a.md"), to.join("sub/b.md"), c.clone()]);
        // Each file is where its tab says, untouched, so a check against disk finds
        // nothing to reload or flag.
        assert!(!group.recheck_now());
        assert!(group.docs().all(|d| d.conflict.is_none()));
        // The edit saves into the new folder and does not bring the old one back.
        assert!(matches!(
            group.active_doc_mut().save_now(),
            Ok(Saved::Written)
        ));
        assert_eq!(
            std::fs::read_to_string(to.join("a.md")).expect("read a"),
            "edit text\n"
        );
        assert!(!from.exists());
        // The picture on screen still draws with no rescan, a copy of it reads the
        // file in the folder's new place, and one first asked for after the rename
        // resolves there.
        let doc = group.active_doc_mut();
        assert!(doc.images.get("pic.png").is_some());
        assert_eq!(
            doc.images.source("pic.png"),
            Some(to.join("pic.png").as_path())
        );
        doc.images.ensure("later.png", Waiting::Placeholder);
        ImageDesk::default().serve_inline(std::slice::from_mut(&mut group));
        assert!(group.active_doc_mut().images.get("later.png").is_some());
    }

    #[test]
    fn a_renamed_note_keeps_its_tab_under_the_new_name() {
        let dir = TestDir::new("rename-tab");
        let a = dir.join("draft.md");
        std::fs::write(&a, b"alpha").expect("write draft");

        let mut group = PaneGroup::empty();
        group.open_loaded(&a);
        let rename = tree::EntryEdit::Rename {
            path: a.clone(),
            is_dir: false,
        };
        let to = through_lane(&mut group, rename.op("final").unwrap().unwrap());

        assert_eq!(tab_labels(&group), vec!["final"]);
        assert_eq!(group.active_doc_mut().path.as_deref(), Some(to.as_path()));
        assert!(!group.recheck_now());
    }

    #[test]
    fn a_note_moved_alone_measures_the_pictures_of_its_new_folder() {
        let root = TestDir::new("move-pics");
        for dir in ["notes", "journal", "empty"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        let a = root.join("notes/a.md");
        std::fs::write(&a, b"![](pic.png)\n").expect("write a");
        // The same relative name is a different picture in each folder.
        std::fs::write(
            root.join("notes/pic.png"),
            include_bytes!("../testdata/images/tiny.png"),
        )
        .expect("write the 2x2 picture");
        std::fs::write(
            root.join("journal/pic.png"),
            include_bytes!("../testdata/images/tiny.jpg"),
        )
        .expect("write the 16x16 picture");
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        let fresh_height = |path: &Path| {
            let mut group = PaneGroup::empty();
            group.open_loaded(path);
            measured(&mut group, &fonts, rect);
            group.active_doc_mut().content_height
        };

        let mut group = PaneGroup::empty();
        group.open_loaded(&a);
        measured(&mut group, &fonts, rect);
        let before = group.active_doc_mut().content_height;

        // Moved alone, the note draws the picture its new folder holds, measured as
        // a fresh open there would measure it.
        let moved = through_lane(
            &mut group,
            tree::EntryOp::moving(&a, &root.join("journal"), false).unwrap(),
        );
        measured(&mut group, &fonts, rect);
        let doc = group.active_doc_mut();
        assert_eq!(doc.images.dimensions("pic.png"), Some((16, 16)));
        assert_ne!(doc.content_height, before);
        assert_eq!(doc.content_height, fresh_height(&moved));

        // Into a folder without one, the picture is missing.
        let again = through_lane(
            &mut group,
            tree::EntryOp::moving(&moved, &root.join("empty"), false).unwrap(),
        );
        measured(&mut group, &fonts, rect);
        let doc = group.active_doc_mut();
        assert!(doc.images.get("pic.png").is_none());
        assert_eq!(doc.images.source("pic.png"), None);
        assert_eq!(doc.content_height, fresh_height(&again));
    }

    #[test]
    fn a_note_in_a_moved_folder_looks_its_pictures_up_again() {
        let root = TestDir::new("move-dir");
        for dir in ["notes/a", "journal"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
        }
        let n = root.join("notes/a/n.md");
        std::fs::write(&n, b"![](../pic.png)\n\n![](in.png)\n").expect("write n");
        // One picture moves with the folder. The other sits in the folder above,
        // which holds a different picture under that name in each place.
        let tiny = include_bytes!("../testdata/images/tiny.png");
        std::fs::write(root.join("notes/a/in.png"), tiny).expect("write the inner picture");
        std::fs::write(root.join("notes/pic.png"), tiny).expect("write the 2x2 picture");
        std::fs::write(
            root.join("journal/pic.png"),
            include_bytes!("../testdata/images/tiny.jpg"),
        )
        .expect("write the 16x16 picture");
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };

        let mut group = PaneGroup::empty();
        group.open_loaded(&n);
        measured(&mut group, &fonts, rect);
        let doc = group.active_doc_mut();
        assert_eq!(doc.images.dimensions("../pic.png"), Some((2, 2)));

        let from = root.join("notes/a");
        let to = through_lane(
            &mut group,
            tree::EntryOp::moving(&from, &root.join("journal"), true).unwrap(),
        );
        measured(&mut group, &fonts, rect);
        let doc = group.active_doc_mut();
        assert_eq!(doc.images.dimensions("../pic.png"), Some((16, 16)));
        assert_eq!(doc.images.dimensions("in.png"), Some((2, 2)));
        let moved_height = doc.content_height;
        let mut fresh = PaneGroup::empty();
        fresh.open_loaded(&to.join("n.md"));
        measured(&mut fresh, &fonts, rect);
        assert_eq!(moved_height, fresh.active_doc_mut().content_height);
    }

    /// Lay out the active note, decode the pictures it asks for inline as the image
    /// lane would, and measure it again as the frame after they arrive does.
    fn measured(group: &mut PaneGroup, fonts: &Fonts, rect: Rect) {
        group.active_doc_mut().ensure_index(fonts, rect);
        ImageDesk::default().serve_inline(std::slice::from_mut(group));
        group.active_doc_mut().ensure_index(fonts, rect);
    }

    /// The box of the first picture line laid out in pane.
    fn picture_box(pane: &EditorPane) -> Option<ImageBox> {
        pane.layout_cache
            .as_ref()?
            .lines()
            .iter()
            .find_map(|line| line.image)
    }

    /// A w by h picture read from a file in /home/user.
    fn picture(w: u32, h: u32) -> Option<(Image, PathBuf)> {
        let image = Image {
            pixels: vec![0; (w * h) as usize],
            width: w,
            height: h,
        };
        Some((image, PathBuf::from("/home/user/pic.png")))
    }

    fn take_wants(pane: &mut EditorPane) -> Vec<crate::render::image::Want> {
        let mut wants = Vec::new();
        pane.images.take_wants(&mut wants, usize::MAX);
        wants
    }

    #[test]
    fn a_miss_records_one_want_and_lays_out_a_placeholder() {
        let (mut pane, fonts, rect) = laid_out("intro\n\n![](cat.png)\n", 0);
        assert_eq!(take_wants(&mut pane).len(), 1);
        let placeholder = picture_box(&pane).expect("a placeholder");
        assert!(placeholder.pending);
        let line_height = fonts.metrics(pane.sizes.body).line_height;
        assert_eq!(placeholder.height, 3 * line_height);
        // Laid out again, and again after an edit, the picture is not asked for twice.
        pane.ensure_layout(&fonts, rect);
        pane.text.set_cursor(0, false);
        pane.text.insert_str("more ");
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.images.has_wants());
        assert!(picture_box(&pane).is_some_and(|b| b.pending));
    }

    #[test]
    fn fulfill_makes_the_picture_draw_and_the_note_reflow() {
        let (mut pane, fonts, rect) = laid_out("intro\n\n![](cat.png)\n\nend\n", 0);
        let want = take_wants(&mut pane).remove(0);
        let before = pane.content_height;
        assert!(pane.picture_arrived("cat.png", want.epoch, picture(40, 200)));
        pane.ensure_layout(&fonts, rect);
        let drawn = picture_box(&pane).expect("the picture");
        assert!(!drawn.pending);
        assert_eq!((drawn.width, drawn.height), (40, 200));
        assert_ne!(pane.content_height, before);
        assert!(!pane.images.has_wants());
    }

    #[test]
    fn an_answer_from_before_the_note_moved_folders_is_dropped() {
        let mut pane = pane_of("![](pic.png)\n");
        pane.path = Some(PathBuf::from("/home/user/notes/a.md"));
        pane.images = ImageStore::new(Some(PathBuf::from("/home/user/notes")));
        pane.scan_images();
        let old = take_wants(&mut pane).remove(0);
        pane.relocate(
            Path::new("/home/user/notes/a.md"),
            Path::new("/home/user/journal/a.md"),
        );
        // The note is laid out in its new folder, asking for the picture there, and
        // then the picture beside its old place answers.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.picture_arrived("pic.png", old.epoch, picture(16, 16)));
        assert!(pane.images.get("pic.png").is_none());
        pane.ensure_layout(&fonts, rect);
        let new = take_wants(&mut pane);
        assert_eq!(new.len(), 1);
        assert_eq!(
            new[0].candidates,
            [PathBuf::from("/home/user/journal/pic.png")]
        );
        assert!(picture_box(&pane).is_some_and(|b| b.pending));
    }

    #[test]
    fn a_picture_name_typed_in_stays_source_until_it_is_found() {
        let (mut pane, fonts, rect) = laid_out("intro\n", 6);
        pane.text.insert_str("![](ca)");
        pane.ensure_layout(&fonts, rect);
        assert!(
            picture_box(&pane).is_none(),
            "no placeholder for a name being typed"
        );
        let want = take_wants(&mut pane).remove(0);
        assert_eq!(want.key, "ca");
        // The half-typed name names no file: nothing moves, and the note is not
        // measured again.
        let (index, height) = (pane.index_key, pane.content_height);
        assert!(!pane.picture_arrived("ca", want.epoch, None));
        pane.ensure_layout(&fonts, rect);
        assert_eq!((pane.index_key, pane.content_height), (index, height));
        // The finished name is a picture, and it draws.
        pane.text.set_cursor(12, false);
        pane.text.insert_str("t.png");
        pane.ensure_layout(&fonts, rect);
        assert!(picture_box(&pane).is_none());
        let want = take_wants(&mut pane).remove(0);
        assert_eq!(want.key, "cat.png");
        assert!(pane.picture_arrived("cat.png", want.epoch, picture(40, 20)));
        pane.ensure_layout(&fonts, rect);
        assert!(picture_box(&pane).is_some_and(|b| !b.pending && b.height == 20));
    }

    #[test]
    fn a_note_laid_out_while_it_loads_holds_its_pictures_places_once_its_text_arrives() {
        let (_dir, path) = tmp_note("loading-pictures", "intro\n\n![](cat.png)\n");
        let mut pane = EditorPane::pending(&path, SavedView::default());
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        pane.ensure_layout(&fonts, rect);
        pane.serve_inline();
        pane.ensure_layout(&fonts, rect);
        assert!(picture_box(&pane).is_some_and(|b| b.pending));
        assert_eq!(take_wants(&mut pane).len(), 1);
    }

    #[test]
    fn an_evicted_picture_is_asked_for_when_the_viewport_shows_it() {
        // Two pictures a screen and more apart, and room for one 4x4 picture.
        let gap = "\n".repeat(200);
        let text = format!("![](a.png)\n{gap}![](b.png)\n");
        let (mut pane, fonts, rect) = laid_out(&text, 0);
        pane.images.set_budget(16);
        for want in take_wants(&mut pane) {
            assert!(pane.picture_arrived(&want.key, want.epoch, picture(4, 4)));
        }
        // b's arrival pushed a out with a on screen: measuring the note again for
        // the arrivals asks for a, once.
        assert!(pane.images.get("a.png").is_none());
        pane.ensure_layout(&fonts, rect);
        let again = take_wants(&mut pane);
        let keys: Vec<&str> = again.iter().map(|w| w.key.as_str()).collect();
        assert_eq!(keys, ["a.png"]);
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.images.has_wants(), "not again while it is decoding");
        // Its arrival pushes b out, which is off screen and is not asked for. Nor
        // does an edit ask for it.
        assert!(pane.picture_arrived("a.png", again[0].epoch, picture(4, 4)));
        pane.ensure_layout(&fonts, rect);
        assert!(pane.images.get("a.png").is_some());
        pane.text.insert_str("typed");
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.images.has_wants());
        // Scrolled to, b is asked for, and its arrival pushes a out in turn.
        pane.scroll_y = pane.content_height - rect.h;
        pane.ensure_layout(&fonts, rect);
        let scrolled = take_wants(&mut pane);
        let keys: Vec<&str> = scrolled.iter().map(|w| w.key.as_str()).collect();
        assert_eq!(keys, ["b.png"]);
        assert!(pane.picture_arrived("b.png", scrolled[0].epoch, picture(4, 4)));
        pane.ensure_layout(&fonts, rect);
        assert!(pane.images.get("b.png").is_some());
        assert!(!pane.images.has_wants());
    }

    #[test]
    fn a_picture_back_off_screen_does_not_leave_the_one_on_screen_pushed_out() {
        let gap = "\n".repeat(200);
        let text = format!("![](a.png)\n{gap}![](b.png)\n");
        let (mut pane, fonts, rect) = laid_out(&text, 0);
        pane.images.set_budget(16);
        for want in take_wants(&mut pane) {
            assert!(pane.picture_arrived(&want.key, want.epoch, picture(4, 4)));
        }
        // a is on screen, pushed out by b, and asked for again. Before it is
        // decoded the view goes to b.
        pane.ensure_layout(&fonts, rect);
        let late = take_wants(&mut pane);
        assert_eq!(late.len(), 1);
        pane.scroll_y = pane.content_height - rect.h;
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.images.has_wants());
        // a's late arrival pushes out b, which is on screen now: b is asked for
        // once more, and its arrival asks for nothing.
        assert!(pane.picture_arrived("a.png", late[0].epoch, picture(4, 4)));
        assert!(pane.images.get("b.png").is_none());
        pane.ensure_layout(&fonts, rect);
        let back = take_wants(&mut pane);
        let keys: Vec<&str> = back.iter().map(|w| w.key.as_str()).collect();
        assert_eq!(keys, ["b.png"]);
        assert!(pane.picture_arrived("b.png", back[0].epoch, picture(4, 4)));
        pane.ensure_layout(&fonts, rect);
        assert!(pane.images.get("b.png").is_some());
        assert!(!pane.images.has_wants());
    }

    #[test]
    fn two_pictures_too_large_to_hold_together_do_not_push_each_other_out_in_turn() {
        let text = "![](a.png)\n\n![](b.png)\n";
        let (mut pane, fonts, rect) = laid_out(text, 0);
        pane.images.set_budget(16);
        for want in take_wants(&mut pane) {
            assert!(pane.picture_arrived(&want.key, want.epoch, picture(4, 4)));
        }
        // Both are on screen, and the store holds one: a is asked for once more,
        // and its arrival, which pushes b out, asks for nothing.
        pane.ensure_layout(&fonts, rect);
        let again = take_wants(&mut pane);
        assert_eq!(again.len(), 1);
        assert!(pane.picture_arrived("a.png", again[0].epoch, picture(4, 4)));
        pane.ensure_layout(&fonts, rect);
        pane.ensure_layout(&fonts, rect);
        assert!(!pane.images.has_wants());
    }

    #[test]
    fn a_pinned_blank_tab_is_not_replaced_by_an_open() {
        let dir = TestDir::new("pinblank");
        let a = dir.join("a.md");
        std::fs::write(&a, b"alpha").expect("write a");

        let mut group = PaneGroup::empty();
        group.new_tab();
        group.toggle_pin(0);
        // Pinning the blank tab asks to keep it: the open stacks a new tab rather
        // than filling the blank in place.
        group.open_loaded(&a);
        assert_eq!(tab_labels(&group), vec!["untitled", "a"]);
        assert_eq!(pinned_flags(&group), vec![true, false]);
    }

    /// A fresh folder holding one note per name, each its name as text.
    fn tmp_notes(tag: &str, names: &[&str]) -> (TestDir, Vec<PathBuf>) {
        let dir = TestDir::new(tag);
        let paths = names
            .iter()
            .map(|name| {
                let path = dir.join(format!("{name}.md"));
                std::fs::write(&path, format!("{name}\n")).unwrap();
                path
            })
            .collect();
        (dir, paths)
    }

    /// Open path as opening asks and read its text inline.
    fn open_as(group: &mut PaneGroup, path: &Path, opening: Opening) {
        group.open_or_focus(path, opening);
        group.serve_inline();
    }

    #[test]
    fn a_preview_open_takes_the_previews_slot_whether_or_not_it_is_active() {
        let (_dir, notes) = tmp_notes("slot", &["a", "b", "c", "d", "e"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Keep);
        open_as(&mut group, &notes[1], Opening::Preview);
        open_as(&mut group, &notes[2], Opening::Keep);
        assert_eq!(tab_labels(&group), vec!["a", "b", "c"]);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Preview, Hold::Open]);
        // The preview sits behind the active tab: the next preview takes its slot
        // and comes to the front.
        open_as(&mut group, &notes[3], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a", "d", "c"]);
        assert_eq!(group.active_index(), 1);
        // The preview is the active tab: the same.
        open_as(&mut group, &notes[4], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a", "e", "c"]);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Preview, Hold::Open]);
        assert_eq!(group.active_index(), 1);
        assert_eq!(group.text.text(), "e\n");
    }

    #[test]
    fn a_kept_open_stacks_beside_the_preview_and_keeps_the_previews_own_note() {
        let (_dir, notes) = tmp_notes("kept", &["a", "b", "c"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Preview);
        open_as(&mut group, &notes[1], Opening::Keep);
        assert_eq!(tab_labels(&group), vec!["a", "b"]);
        assert_eq!(holds(&group), vec![Hold::Preview, Hold::Open]);
        // A preview open of a note already open focuses its tab and changes nothing.
        open_as(&mut group, &notes[1], Opening::Preview);
        assert_eq!(holds(&group), vec![Hold::Preview, Hold::Open]);
        // A kept open of the preview's note (a double-click on its row) keeps it,
        // so the next preview stacks a tab of its own.
        open_as(&mut group, &notes[0], Opening::Keep);
        assert_eq!(group.active_index(), 0);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Open]);
        open_as(&mut group, &notes[2], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a", "b", "c"]);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Open, Hold::Preview]);
    }

    #[test]
    fn a_preview_open_into_a_blank_tab_closes_the_old_preview() {
        let (_dir, notes) = tmp_notes("blank", &["a", "b", "c"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Preview);
        group.new_tab();
        // A kept open fills the blank and leaves the preview.
        open_as(&mut group, &notes[1], Opening::Keep);
        assert_eq!(tab_labels(&group), vec!["a", "b"]);
        assert_eq!(holds(&group), vec![Hold::Preview, Hold::Open]);
        // A preview open fills the blank and the old preview goes, so the pane
        // keeps one, and the filled tab stays the active one.
        group.new_tab();
        open_as(&mut group, &notes[2], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["b", "c"]);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Preview]);
        assert_eq!(group.active_index(), 1);
        assert_eq!(group.text.text(), "c\n");
    }

    #[test]
    fn an_edited_preview_is_kept_rather_than_replaced() {
        let (_dir, notes) = tmp_notes("edited", &["a", "b"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Preview);
        // An edit and a tree click in one pass: the open sees the edit before the
        // pass's check has kept the tab, and must not drop the typed text.
        group.text.insert_str("typed ");
        open_as(&mut group, &notes[1], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a", "b"]);
        assert_eq!(holds(&group), vec![Hold::Open, Hold::Preview]);
        let a = group.docs().next().expect("a's tab");
        assert!(a.text.is_modified());
        assert_eq!(a.text.text(), "typed a\n");
    }

    #[test]
    fn the_pass_check_keeps_an_edited_preview_and_not_a_reloaded_one() {
        let (_dir, notes) = tmp_notes("pass", &["a"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Preview);
        assert!(!group.keep_edited(), "a fresh preview has no edits");
        // Another writer changes the note: the clean preview reloads, which is no
        // edit of the user's.
        std::fs::write(&notes[0], "rewritten from elsewhere\n").unwrap();
        assert!(group.recheck_now(), "the change is read");
        assert_eq!(group.text.text(), "rewritten from elsewhere\n");
        assert!(!group.keep_edited(), "a reload does not keep the preview");
        assert_eq!(holds(&group), vec![Hold::Preview]);
        // An edit does, and the tab stays kept once the edit is undone.
        group.text.insert_str("x");
        assert!(group.keep_edited());
        group.text.undo();
        assert!(!group.keep_edited());
        assert_eq!(holds(&group), vec![Hold::Open]);
    }

    #[test]
    fn pinning_keeps_a_preview_and_unpinning_leaves_it_open() {
        let (_dir, notes) = tmp_notes("pin", &["a", "b"]);
        let mut group = PaneGroup::empty();
        open_as(&mut group, &notes[0], Opening::Preview);
        group.toggle_pin(0);
        assert_eq!(holds(&group), vec![Hold::Pinned]);
        group.toggle_pin(0);
        assert_eq!(holds(&group), vec![Hold::Open]);
        open_as(&mut group, &notes[1], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a", "b"]);
    }

    #[test]
    fn a_restored_pane_keeps_its_first_preview_and_saves_it() {
        let saved = |name: &str, hold| store::PaneSession {
            path: Some(PathBuf::from(format!("/home/user/notes/{name}.md"))),
            hold,
            ..Default::default()
        };
        // Only an open makes a preview, and only of a file, so a blank one or two in
        // one pane come from a state file written by hand; the first with a file
        // stays a preview.
        let blank = store::PaneSession {
            hold: Hold::Preview,
            ..Default::default()
        };
        let tabs = [
            blank,
            saved("a", Hold::Open),
            saved("b", Hold::Preview),
            saved("c", Hold::Preview),
            saved("d", Hold::Pinned),
        ];
        let group = restore_group(&tabs, 0, None, 0);
        let want = vec![
            Hold::Open,
            Hold::Open,
            Hold::Preview,
            Hold::Open,
            Hold::Pinned,
        ];
        assert_eq!(holds(&group), want);
        let session = group.to_session();
        assert_eq!(
            session.tabs.iter().map(|t| t.hold).collect::<Vec<_>>(),
            want
        );
    }

    #[test]
    fn a_blank_tab_saved_as_a_preview_is_filled_by_the_next_open() {
        let (_dir, notes) = tmp_notes("blank-preview", &["a"]);
        let blank = store::PaneSession {
            hold: Hold::Preview,
            ..Default::default()
        };
        let mut group = restore_group(&[blank], 0, None, 0);
        open_as(&mut group, &notes[0], Opening::Preview);
        assert_eq!(tab_labels(&group), vec!["a"]);
        assert_eq!(holds(&group), vec![Hold::Preview]);
    }

    #[test]
    fn to_session_carries_each_tabs_pin() {
        let mut group = PaneGroup::empty();
        group.new_tab();
        group.new_tab();
        group.toggle_pin(0);
        let session = group.to_session();
        assert_eq!(
            session.tabs.iter().map(|t| t.hold).collect::<Vec<_>>(),
            vec![Hold::Pinned, Hold::Open]
        );
    }

    #[test]
    fn closing_the_last_tab_empties_the_pane() {
        let mut group = PaneGroup::empty();
        group.new_tab();
        assert!(group.has_tabs());
        group.close(0);
        assert!(!group.has_tabs());
        assert!(tab_labels(&group).is_empty());
    }

    #[test]
    fn closing_a_tab_before_the_active_one_shifts_the_active_index() {
        let dir = TestDir::new("close");
        let paths: Vec<PathBuf> = ["a", "b", "c"]
            .iter()
            .map(|n| {
                let p = dir.join(format!("{n}.md"));
                std::fs::write(&p, n.as_bytes()).expect("write");
                p
            })
            .collect();
        let mut group = PaneGroup::empty();
        for p in &paths {
            group.open_loaded(p);
        }
        // Active is the third tab (index 2); closing the first slides it to 1.
        assert_eq!(group.active_index(), 2);
        group.close(0);
        assert_eq!(tab_labels(&group), vec!["b", "c"]);
        assert_eq!(group.active_index(), 1);
    }

    /// A diff review over the given group's active document.
    fn open_review(group: &mut PaneGroup) {
        let source = group.id;
        let version = group.text.version();
        let view = DiffView::new(
            source,
            (0, 7),
            version,
            "teh cat".into(),
            "the cat".into(),
            "Fix spelling & grammar",
        );
        group.open_diff(view);
    }

    #[test]
    fn a_diff_review_sits_by_its_source_and_never_persists() {
        let (_dir, a) = tmp_note("diff-src", "teh cat\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&a);
        open_review(&mut group);
        // It is active, is a diff, sits right after its source, and shows the label.
        assert!(group.active_is_diff());
        assert_eq!(group.active_index(), 1);
        assert_eq!(tab_labels(&group), vec!["note", "Fix spelling & grammar"]);
        // The document list skips it, so a search or the watcher never sees it.
        assert_eq!(group.docs().count(), 1);
        // Only the document persists; the active index maps into the doc-only list, so
        // an active diff points at its source rather than off the end.
        let session = group.to_session();
        assert_eq!(session.tabs.len(), 1);
        assert_eq!(session.active, 0);
    }

    #[test]
    fn detaching_a_diff_review_removes_it_and_yields_no_document() {
        let (_dir, a) = tmp_note("diff-detach", "teh cat\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&a);
        open_review(&mut group);
        assert!(group.tab_is_diff(1));
        // A diff re-homes to no document: detach removes it but hands back nothing.
        assert!(group.detach(1).is_none());
        assert_eq!(group.tab_count(), 1);
        assert!(!group.active_is_diff());
    }

    #[test]
    fn the_two_panes_mint_distinct_ids_that_survive_a_move() {
        let mut a = PaneGroup::with_seed(0);
        let mut b = PaneGroup::with_seed(1);
        a.new_tab();
        b.new_tab();
        // Even in A, odd in B: the two panes can never mint the same id.
        assert_ne!(a.id, b.id);
        // A document keeps its id when it is dragged across the split.
        let before = a.id;
        let doc = a.detach(0).expect("a document tab");
        assert_eq!(doc.id, before);
        b.insert_tab(0, doc);
        assert_eq!(b.id, before, "the id survives the move");
    }

    #[test]
    fn the_size_and_padding_reach_every_tab_however_it_opens() {
        let dir = TestDir::new("scale");
        let a = dir.join("a.md");
        std::fs::write(&a, b"alpha").expect("write");
        let mut group = PaneGroup::empty();
        group.new_tab();
        let scale = Scale::from_120(180);
        let sizes = TextSizes {
            body: 21,
            heading: 16,
        };
        group.set_scale(scale, sizes);
        group.set_padding(90);
        group.open_loaded(&a);
        group.new_tab();
        let mut other = PaneGroup::with_seed(1);
        other.new_tab();
        let moved = other.detach(0).expect("a document tab");
        group.insert_tab(0, moved);
        group.push_behind(EditorPane::empty());
        assert!(group.tab_count() >= 4);
        for doc in group.docs() {
            assert_eq!((doc.sizes, doc.padding), (sizes, 90));
            assert!(doc.scale == scale);
        }
    }

    /// A pane holding text in the column rect, set at body_size with padding.
    fn styled(text: &str, fonts: &Fonts, rect: Rect, body_size: u32, padding: i32) -> EditorPane {
        let mut pane = pane_of(text);
        pane.set_scale(Scale::ONE, body_size);
        pane.set_padding(padding);
        pane.ensure_layout(fonts, rect);
        pane
    }

    #[test]
    fn the_padding_is_the_same_on_both_sides_and_leaves_a_narrow_pane_half_its_width() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = format!("# Title\n\n{}\n", "several words to wrap ".repeat(60));
        for (w, padding, stands) in [
            (900, 10, 10),
            (900, MARGIN, MARGIN),
            (900, 200, 200),
            (400, 200, 100),
            // A pane too narrow for the quarter keeps the built-in padding.
            (120, 200, MARGIN),
        ] {
            let rect = Rect {
                x: 300,
                y: 60,
                w,
                h: 600,
            };
            let pane = styled(&text, &fonts, rect, FONT_SIZE, padding);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            assert_eq!(layout.left(), rect.x + stands, "{w} wide");
            let rope = pane.text.rope();
            let mut farthest = 0;
            for line in layout.lines() {
                // The end of a wrapped line is the start of the next one.
                let last = line.end.saturating_sub(1).max(line.start);
                let (x, ..) = layout.caret(&fonts, rope, last);
                farthest = farthest.max(x);
            }
            let edge = rect.x + w - stands;
            assert!(farthest <= edge, "{w} wide: {farthest} past {edge}");
            if w >= 400 {
                assert!(farthest > edge - 60, "{w} wide: {farthest} short of {edge}");
            }
            // The chevron that folds the heading hangs in the padding, inside the pane.
            let chevron = layout
                .lines()
                .iter()
                .find_map(|line| layout.fold_rect(&fonts, line, FONT_SIZE, stands))
                .expect("the heading folds");
            assert!(chevron.x >= rect.x, "{w} wide: the chevron is cut");
        }
    }

    #[test]
    fn a_fold_chevron_stays_in_the_least_padding_at_the_largest_text() {
        let size = 2 * FONT_SIZE;
        let fonts = Fonts::new(&markdown::all_sizes(size)).expect("a default font");
        let rect = Rect {
            x: 300,
            y: 0,
            w: 900,
            h: 600,
        };
        for padding in [10, 15, 20, 30] {
            let mut pane = styled("# Title\n\ntext\n", &fonts, rect, size, padding);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            let heading = &layout.lines()[0];
            let chevron = layout
                .fold_rect(&fonts, heading, size, padding)
                .expect("the heading folds");
            let text = rect.x + padding;
            assert!(chevron.x >= rect.x && chevron.x + chevron.w < text);
            assert!(chevron.w >= crate::theme::CHEVRON_MIN, "{chevron:?}");
            // A press on it folds, and one on the heading's first letter does not.
            let y = (chevron.y + chevron.h / 2) as f32;
            let mut at = |x: i32| pane.fold_under_pointer(&fonts, rect, x as f32, y);
            assert_eq!(at(chevron.x + chevron.w / 2), Some(0), "{padding}");
            assert_eq!(at(text), None, "{padding}");
        }
    }

    #[test]
    fn moving_down_after_a_new_padding_keeps_the_carets_column() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 900,
            h: 600,
        };
        let line = "the same words on every line\n";
        let mut pane = styled(&line.repeat(4), &fonts, rect, FONT_SIZE, MARGIN);
        pane.text.set_cursor(20, false);
        assert!(pane.move_vertical(&fonts, rect, 1, false));
        pane.set_padding(140);
        pane.ensure_layout(&fonts, rect);
        assert!(pane.move_vertical(&fonts, rect, 1, false));
        assert_eq!(pane.text.cursor(), 2 * line.len() + 20);
    }

    #[test]
    fn the_space_above_the_text_goes_with_a_small_padding_and_no_further_than_the_built_in_one() {
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 300,
            y: 60,
            w: 1200,
            h: 400,
        };
        for (padding, above) in [(10, 10), (25, 25), (MARGIN, MARGIN), (200, MARGIN)] {
            let pane = styled("one\ntwo", &fonts, rect, FONT_SIZE, padding);
            let layout = pane.layout_cache.as_ref().expect("a built layout");
            let (x, y, _) = layout.caret(&fonts, pane.text.rope(), 0);
            assert_eq!((x, y), (rect.x + padding, rect.y + above), "{padding}");
            // A note that has not loaded says so where its text will start.
            assert_eq!(pane.body_corner(rect), (x, y));
            // The same space is below the last line.
            assert_eq!(pane.content_height, layout.text_height() + 2 * above);
        }
    }

    #[test]
    fn a_new_text_size_or_padding_keeps_the_text_at_the_top_of_the_view() {
        let fonts =
            Fonts::new(&[14, 21, 28].map(markdown::all_sizes).concat()).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 700,
            h: 400,
        };
        let mut text = String::new();
        for i in 0..80 {
            text.push_str(&format!(
                "## Part {i}\n\n{}\n\n",
                "some words ".repeat(i % 7 * 20)
            ));
        }
        let top_line = |pane: &EditorPane| {
            let index = pane.line_index.as_ref().expect("an index");
            index.line_at_y(pane.scroll_y - MARGIN, pane.adjust())
        };
        let mut pane = styled(&text, &fonts, rect, 14, MARGIN);
        pane.scroll_y = pane.content_height / 2;
        pane.ensure_layout(&fonts, rect);
        let (line, before) = (top_line(&pane), pane.scroll_y);

        pane.set_scale(Scale::ONE, 28);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(top_line(&pane), line);
        assert!(pane.scroll_y > before, "the text above grew");
        // Several steps between two frames, as a fast drag takes them.
        pane.set_scale(Scale::ONE, 21);
        pane.set_padding(120);
        pane.set_padding(170);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(top_line(&pane), line);
        pane.set_scale(Scale::ONE, 14);
        pane.set_padding(MARGIN);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(top_line(&pane), line);
        assert!((pane.scroll_y - before).abs() <= 2, "back where it was");

        // The top of the note stays the top, and a scroll after the change stands.
        pane.scroll_y = 0;
        pane.set_scale(Scale::ONE, 28);
        pane.ensure_layout(&fonts, rect);
        assert_eq!(pane.scroll_y, 0);
        pane.scroll_y = 500;
        pane.ensure_layout(&fonts, rect);
        assert_eq!(pane.scroll_y, 500);
    }

    #[test]
    fn columns_hide_tree_and_second_pane_when_off() {
        let panes = PaneLayout {
            tree_width: 200,
            split_ratio: 0.5,
            tree_visible: false,
            second_open: false,
        };
        let cols = panes.columns(1000, 700, 0, 0, Scale::ONE, None);
        assert!(cols.tree.is_none());
        assert!(cols.splitters[0].is_none() && cols.splitters[1].is_none());
        let a = cols.editors[0].expect("editor A");
        // Editor A takes everything beside the rail, which is never hidden.
        assert_eq!((a.x, a.w), (RAIL_W, 1000 - RAIL_W));
        assert!(cols.editors[1].is_none());
    }

    #[test]
    fn hit_test_is_invariant_to_the_column_top_offset() {
        // A click over a given content position must land on the same byte offset
        // whether or not the column starts below a top bar. The layout bakes the
        // column top into its baselines, so the hit-test must not double-count it.
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let text = "a normal paragraph line of prose\n# A tall heading here\nfinal line after it\n";
        let pane_at = |top: i32| {
            let mut pane = EditorPane::empty();
            pane.text = TextBuffer::from_text(text.to_string());
            pane.set_scale(Scale::ONE, FONT_SIZE);
            (
                pane,
                Rect {
                    x: 0,
                    y: top,
                    w: 600,
                    h: 400,
                },
            )
        };
        let (mut flush, r_flush) = pane_at(0);
        let (mut barred, r_barred) = pane_at(40);
        for dy in [4.0, 24.0, 48.0, 80.0, 120.0] {
            let a = flush.pointer_offset(&fonts, r_flush, 120.0, dy);
            // The barred column and the pointer both shift down by the bar height.
            let b = barred.pointer_offset(&fonts, r_barred, 120.0, dy + 40.0);
            assert_eq!(a, b, "hit at content y {dy} must ignore the column top");
        }
    }

    #[test]
    fn smart_home_toggles_between_first_glyph_and_line_start() {
        // "    foo" occupying bytes [10, 17); its indent ends at byte 14.
        let (line, start, end) = ("    foo", 10, 17);
        // From the line end, jump to the first non-whitespace character.
        assert_eq!(smart_home_target(line, start, end, end), 14);
        // Already there (a second press): fall back to column 0.
        assert_eq!(smart_home_target(line, start, end, 14), start);
        // No indent: the first press already lands on the start.
        assert_eq!(smart_home_target("foo", 0, 3, 3), 0);
        // Blank and all-whitespace lines: only the start to go to.
        assert_eq!(smart_home_target("", 5, 5, 5), 5);
        assert_eq!(smart_home_target("   ", 0, 3, 3), 0);
    }

    #[test]
    fn clicks_chain_within_the_time_and_radius_window() {
        let mut chain = ClickChain::new();
        let t0 = Instant::now();
        // The first click is a bare single that chains onto nothing.
        assert_eq!(chain.register(10.0, 10.0, t0), (1, false));
        // A second click just inside the interval and radius chains to a double.
        let near = t0 + MULTI_CLICK_INTERVAL - Duration::from_millis(1);
        assert_eq!(chain.register(12.0, 12.0, near), (2, true));
        // A third, still in-window, escalates to a triple.
        assert_eq!(
            chain.register(12.0, 12.0, near + Duration::from_millis(1)),
            (3, true)
        );
    }

    #[test]
    fn clicks_reset_outside_the_window() {
        let mut chain = ClickChain::new();
        let t0 = Instant::now();
        assert_eq!(chain.register(10.0, 10.0, t0), (1, false));
        // Too slow: past the interval starts a fresh single.
        let slow = t0 + MULTI_CLICK_INTERVAL + Duration::from_millis(1);
        assert_eq!(chain.register(10.0, 10.0, slow), (1, false));
        // In time but too far: past the radius also starts a fresh single.
        let far = MULTI_CLICK_RADIUS + 1.0;
        assert_eq!(
            chain.register(10.0 + far, 10.0, slow + Duration::from_millis(1)),
            (1, false)
        );
    }

    #[test]
    fn autoscroll_arms_in_the_edge_zone_and_disarms_outside() {
        let mut pane = EditorPane::empty();
        let rect = Rect {
            x: 0,
            y: 0,
            w: 200,
            h: 400,
        };
        // Near the top edge: scroll up.
        pane.update_autoscroll(rect, (AUTOSCROLL_MARGIN - 1) as f32);
        assert_eq!(pane.autoscroll, -AUTOSCROLL_STEP);
        assert!(pane.autoscroll_at.is_some());
        // The interior: disarmed.
        pane.update_autoscroll(rect, (rect.h / 2) as f32);
        assert_eq!(pane.autoscroll, 0);
        assert!(pane.autoscroll_at.is_none());
        // Near the bottom edge: scroll down.
        pane.update_autoscroll(rect, (rect.h - AUTOSCROLL_MARGIN + 1) as f32);
        assert_eq!(pane.autoscroll, AUTOSCROLL_STEP);
    }

    #[test]
    fn autoscroll_fires_once_per_interval_and_re_arms() {
        let mut pane = EditorPane::empty();
        // Disarmed: never due.
        assert_eq!(pane.autoscroll_due(Instant::now()), None);
        // Arm with a known step and a deadline one interval out.
        pane.autoscroll = AUTOSCROLL_STEP;
        let now = Instant::now();
        pane.autoscroll_at = Some(now + AUTOSCROLL_INTERVAL);
        // Before the deadline: not yet due.
        assert_eq!(pane.autoscroll_due(now), None);
        // At the deadline: due, and the deadline advances by one interval.
        let due_at = now + AUTOSCROLL_INTERVAL;
        assert_eq!(pane.autoscroll_due(due_at), Some(AUTOSCROLL_STEP));
        assert_eq!(pane.autoscroll_at, Some(due_at + AUTOSCROLL_INTERVAL));
        // Disarming stops it.
        pane.disarm_autoscroll();
        assert_eq!(pane.autoscroll, 0);
        assert_eq!(pane.autoscroll_due(due_at + AUTOSCROLL_INTERVAL), None);
    }

    // --- Caret animation --------------------------------------------------

    /// A geometry key standing in for one column, body size, and scale; the tests
    /// only care that it stays constant (a change would force a snap).
    const CARET_KEY: CaretGeomKey = (
        0,
        600,
        TextSizes {
            body: FONT_SIZE,
            heading: FONT_SIZE,
        },
        120,
    );
    /// The caret height the tests animate with.
    const CARET_H: f32 = 20.0;
    /// The caret width the tests animate with.
    const CARET_W: i32 = 2;

    /// The target bar the tests ease toward, at the given content-space top-left.
    fn bar(x: f32, y: f32) -> CaretBox {
        CaretBox::bar(x, y, CARET_W as f32, CARET_H)
    }

    /// A frame under the constant geometry key: a caret at `target` with logical
    /// offset `cursor`, and whether a pointer drove the move.
    fn frame(target: (f32, f32), cursor: usize, from_pointer: bool) -> CaretFrame {
        CaretFrame {
            target,
            height: CARET_H,
            width: CARET_W,
            cursor,
            from_pointer,
            key: CARET_KEY,
        }
    }

    /// A keyboard move frame: the offset moved and no pointer drove it.
    fn nav(target: (f32, f32), cursor: usize) -> CaretFrame {
        frame(target, cursor, false)
    }

    /// An animating config with the given jump cap (in caret heights). A large cap
    /// takes the distance guard out of the way for the easing tests.
    fn anim_cfg(max_jump_lines: f32) -> CaretConfig {
        CaretConfig {
            animate: true,
            rate: 40.0,
            spring: 0.65,
            max_jump_lines,
        }
    }

    /// Drive the blink past one interval, the way the loop's timer wake does.
    fn blink_step(b: &mut CaretBlink, t: &mut Instant) -> bool {
        *t += CARET_BLINK;
        b.tick(*t, false)
    }

    const DOC: CaretOwner = CaretOwner::Editor(0);

    /// A focused window whose keyboard goes to pane 0's document.
    fn doc_blink(t: Instant) -> CaretBlink {
        let mut b = CaretBlink::new();
        b.focus_in(t);
        b.follow(Some(DOC), t);
        b
    }

    #[test]
    fn blink_toggles_on_the_interval() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        assert!(b.tone(DOC).is_some(), "activity shows the caret");
        // Short of the deadline nothing moves; past it the caret toggles and asks
        // for the repaint.
        t += CARET_BLINK / 2;
        assert!(!b.tick(t, false));
        assert!(b.tone(DOC).is_some());
        assert!(blink_step(&mut b, &mut t), "a toggle repaints");
        assert!(b.tone(DOC).is_none(), "the caret blinks off");
        assert!(blink_step(&mut b, &mut t));
        assert!(b.tone(DOC).is_some(), "and back on");
    }

    #[test]
    fn blink_holds_the_caret_shown_while_it_eases() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        // Long enough to be several toggles overdue: an easing caret must not blink
        // out mid-motion, and it comes out of the ease with a full run.
        t += CARET_BLINK * 3;
        assert!(!b.tick(t, true), "already shown, so nothing repaints");
        assert!(b.tone(DOC).is_some());
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
        for _ in 0..(CARET_RUN_TOGGLES - 1) {
            blink_step(&mut b, &mut t);
        }
        assert!(b.wake_at().is_some(), "the ease re-ran the whole run");
    }

    #[test]
    fn blink_rests_dimmed_and_timerless_after_five_minutes() {
        let start = Instant::now();
        let mut t = start;
        let mut b = doc_blink(t);
        while b.wake_at().is_some() && t < start + Duration::from_secs(3600) {
            assert_ne!(b.tone(DOC), Some(CaretTone::Resting));
            blink_step(&mut b, &mut t);
        }
        assert_eq!(t - start, Duration::from_secs(300));
        assert_eq!(b.tone(DOC), Some(CaretTone::Resting));
        // Later ticks stay quiet, and so does a frame that still has the caret in
        // view: this is the state that takes an idle focused window to zero
        // wake-ups.
        b.set_in_view(true, t);
        assert!(!blink_step(&mut b, &mut t));
        assert!(!blink_step(&mut b, &mut t));
        assert_eq!(b.tone(DOC), Some(CaretTone::Resting));
        assert_eq!(b.wake_at(), None);
        // An unfocused window draws no caret, rested or not.
        b.focus_out();
        assert_eq!(b.tone(DOC), None);
        b.focus_in(t);
        assert_eq!(b.tone(DOC), Some(CaretTone::Bright));
    }

    #[test]
    fn blink_resumes_on_activity_after_resting() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        for _ in 0..CARET_RUN_TOGGLES {
            blink_step(&mut b, &mut t);
        }
        assert_eq!(b.wake_at(), None);
        b.bump(t);
        assert_eq!(
            b.tone(DOC),
            Some(CaretTone::Bright),
            "typing lights the caret at once"
        );
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
        assert!(blink_step(&mut b, &mut t), "and starts a fresh run");
        assert!(b.tone(DOC).is_none());
    }

    #[test]
    fn blink_unfocused_window_shows_nothing_and_arms_nothing() {
        let mut t = Instant::now();
        let mut b = CaretBlink::new();
        b.follow(Some(DOC), t);
        assert!(
            b.tone(DOC).is_none(),
            "no caret before the compositor sends enter"
        );
        assert_eq!(b.wake_at(), None);
        b.focus_in(t);
        blink_step(&mut b, &mut t);
        b.focus_out();
        assert!(b.tone(DOC).is_none());
        assert_eq!(b.wake_at(), None);
        // Every frame reports the caret in view, and pointer events or reloads bump
        // the clock: neither brings the caret back or arms a deadline until focus
        // returns.
        b.set_in_view(true, t);
        b.bump(t);
        assert!(b.tone(DOC).is_none(), "a bumped clock stays dark unfocused");
        assert_eq!(b.wake_at(), None);
        assert!(
            !b.tick(t, true),
            "an easing caret does not repaint unfocused"
        );
        assert!(
            !blink_step(&mut b, &mut t),
            "an unfocused window never toggles"
        );
        assert!(b.tone(DOC).is_none());
        b.focus_in(t);
        assert!(b.tone(DOC).is_some(), "focus back shows the caret at once");
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
    }

    #[test]
    fn blink_parks_out_of_view_and_comes_back_with_a_fresh_run() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        blink_step(&mut b, &mut t);
        assert!(b.tone(DOC).is_none(), "caught on the blinked-off half");
        // The cursor scrolls out of the painted band: nothing to toggle.
        b.set_in_view(false, t);
        assert_eq!(b.wake_at(), None);
        assert!(!blink_step(&mut b, &mut t));
        // Scrolled back, it shows at once and blinks a fresh run with no key
        // pressed.
        b.set_in_view(true, t);
        assert!(b.tone(DOC).is_some());
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
        assert!(blink_step(&mut b, &mut t));
    }

    #[test]
    fn a_name_with_the_lane_holds_the_keyboard_only_while_the_tree_has_focus() {
        let edit = tree::EntryEdit::NewNote {
            dir: PathBuf::from("/home/user/vault"),
        };
        let mut naming = Naming::new(edit, None);
        assert!(naming.holds_keyboard(false), "a name being typed holds it");
        naming.sent = Some(1);
        assert!(naming.holds_keyboard(true));
        // A press in a note while the name waits takes the keys there.
        assert!(!naming.holds_keyboard(false));
    }

    #[test]
    fn only_the_keyboard_owner_draws_a_caret() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        blink_step(&mut b, &mut t);
        // The palette takes the keyboard on the document's hidden half: its caret
        // shows at once with a fresh run, and the document's stays off.
        b.follow(Some(CaretOwner::Palette), t);
        assert!(b.tone(CaretOwner::Palette).is_some());
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
        // Through a whole run and after it, the document draws nothing.
        for _ in 0..CARET_RUN_TOGGLES {
            blink_step(&mut b, &mut t);
            assert!(b.tone(DOC).is_none());
            assert!(b.tone(CaretOwner::Editor(1)).is_none());
            assert!(b.tone(CaretOwner::Find(0)).is_none());
        }
        assert_eq!(
            b.tone(CaretOwner::Palette),
            Some(CaretTone::Resting),
            "the field's caret rests the same way"
        );
        // Handing the keyboard back starts the document's caret afresh.
        b.follow(Some(DOC), t);
        assert!(b.tone(DOC).is_some());
        assert!(b.tone(CaretOwner::Palette).is_none());
        assert_eq!(b.wake_at(), Some(t + CARET_BLINK));
    }

    #[test]
    fn no_owner_parks_the_clock() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        // The keyboard goes to the tree's rows, which have no caret.
        b.follow(None, t);
        assert_eq!(b.wake_at(), None);
        b.bump(t);
        assert_eq!(b.wake_at(), None, "activity there arms nothing");
        assert!(!blink_step(&mut b, &mut t));
        assert!(b.tone(DOC).is_none());
    }

    #[test]
    fn blink_reports_a_repaint_only_when_the_caret_changed() {
        let mut t = Instant::now();
        let mut b = doc_blink(t);
        // The tick that only arms, and every tick short of the deadline, changes
        // nothing: a blink must not rebuild a frame that comes out identical.
        assert!(!b.tick(t, false));
        t += CARET_BLINK / 4;
        assert!(!b.tick(t, false));
        assert!(blink_step(&mut b, &mut t));
        let mut u = Instant::now();
        let mut spent = doc_blink(u);
        let changes = (0..CARET_RUN_TOGGLES)
            .filter(|_| blink_step(&mut spent, &mut u))
            .count();
        assert_eq!(
            changes as u32, CARET_RUN_TOGGLES,
            "every toggle of a run changes the caret, the last one to resting"
        );
    }

    #[test]
    fn caret_initializes_at_target() {
        let mut a = CaretAnim::new();
        a.update(nav((100.0, 50.0), 0), &anim_cfg(1000.0), Instant::now());
        // First update seeds the rendered box at the live target: settled, no smear
        // from the default origin.
        assert_eq!(a.pos, Some(bar(100.0, 50.0)));
        assert!(!a.in_flight());
        let r = a.draw_rect();
        assert_eq!(r.w, 2);
        assert_eq!(r.h, 20);
    }

    #[test]
    fn caret_converges_to_target() {
        let cfg = anim_cfg(1000.0);
        let mut a = CaretAnim::new();
        let mut t = Instant::now();
        a.update(nav((0.0, 0.0), 0), &cfg, t);
        a.update(nav((200.0, 0.0), 1), &cfg, t); // keyboard nav: flight begins
        for _ in 0..200 {
            t += Duration::from_millis(16);
            a.update(nav((200.0, 0.0), 1), &cfg, t); // same offset: keep easing
            if !a.in_flight() {
                break;
            }
        }
        assert_eq!(a.pos, Some(bar(200.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_easing_is_frame_rate_independent() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        // One 32ms step (after the shared nominal first step).
        let mut one = CaretAnim::new();
        one.update(nav((0.0, 0.0), 0), &cfg, t0);
        one.update(nav((300.0, 0.0), 1), &cfg, t0);
        one.update(nav((300.0, 0.0), 1), &cfg, t0 + Duration::from_millis(32));
        // Two 16ms steps.
        let mut two = CaretAnim::new();
        two.update(nav((0.0, 0.0), 0), &cfg, t0);
        two.update(nav((300.0, 0.0), 1), &cfg, t0);
        two.update(nav((300.0, 0.0), 1), &cfg, t0 + Duration::from_millis(16));
        two.update(nav((300.0, 0.0), 1), &cfg, t0 + Duration::from_millis(32));
        // Exponential decay composes over dt, so from the shared first step the same
        // elapsed time lands in the same place however it is subdivided.
        assert!((one.pos.unwrap().left - two.pos.unwrap().left).abs() < 0.5);
    }

    #[test]
    fn caret_settles_within_half_a_pixel() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // Sit just under a pixel from the target while easing (offset unchanged from
        // the move, so the in-flight step continues); the next step crosses the
        // half-pixel threshold and snaps exactly, with no asymptotic tail.
        a.pos = Some(bar(99.7, 0.0));
        a.in_flight = true;
        a.last_tick = Some(t0);
        a.last_cursor = Some(1);
        a.update(nav((100.0, 0.0), 1), &cfg, t0 + Duration::from_millis(16));
        assert_eq!(a.pos, Some(bar(100.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_requested_snap_lands_at_target() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        a.update(nav((50.0, 0.0), 1), &cfg, t0); // in flight
        a.request_snap();
        a.update(nav((50.0, 0.0), 1), &cfg, t0);
        assert_eq!(a.pos, Some(bar(50.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_jump_beyond_cap_snaps() {
        let cfg = anim_cfg(6.0); // cap = 6 * 20px = 120px
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        a.update(nav((500.0, 0.0), 1), &cfg, t0); // keyboard nav 500px > cap
        assert_eq!(a.pos, Some(bar(500.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_dt_is_capped_and_never_overshoots() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        // A capped (50ms) step, after the nominal first step.
        let mut capped = CaretAnim::new();
        capped.update(nav((0.0, 0.0), 0), &cfg, t0);
        capped.update(nav((400.0, 0.0), 1), &cfg, t0);
        capped.update(nav((400.0, 0.0), 1), &cfg, t0 + Duration::from_millis(50));
        // A huge elapsed duration clamps to the same cap.
        let mut huge = CaretAnim::new();
        huge.update(nav((0.0, 0.0), 0), &cfg, t0);
        huge.update(nav((400.0, 0.0), 1), &cfg, t0);
        huge.update(nav((400.0, 0.0), 1), &cfg, t0 + Duration::from_secs(10));
        assert!((capped.pos.unwrap().left - huge.pos.unwrap().left).abs() < 1e-3);
        // The exponential step approaches but never passes the target.
        assert!(huge.pos.unwrap().left < 400.0);
    }

    #[test]
    fn caret_draw_rect_is_the_bar_at_rest_and_a_smear_in_flight() {
        let cfg = anim_cfg(1000.0);
        let mut a = CaretAnim::new();
        a.update(nav((100.0, 40.0), 0), &cfg, Instant::now());
        // At rest the box is exactly the caret bar.
        assert_eq!(
            a.draw_rect(),
            Rect {
                x: 100,
                y: 40,
                w: 2,
                h: 20
            }
        );
        // A rightward in-flight box: the leading right edge has run ahead of the
        // trailing left edge, so the drawn rect spans from left to right.
        a.pos = Some(CaretBox {
            left: 100.0,
            top: 40.0,
            right: 148.0,
            bottom: 60.0,
        });
        a.in_flight = true;
        let smear = a.draw_rect();
        assert_eq!(smear.x, 100);
        assert_eq!(smear.x + smear.w, 148);
        assert_eq!(smear.y, 40);
        assert_eq!(smear.h, 20);
    }

    #[test]
    fn caret_smear_leads_in_the_travel_direction() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // Moving right, the first in-flight step stretches: both edges leave the
        // origin, but the leading right edge outruns the trailing left edge, so the
        // box is wider than the caret bar and starts near the origin, not the target.
        a.update(nav((200.0, 0.0), 1), &cfg, t0);
        let b = a.pos.unwrap();
        assert!(b.left > 0.0, "trailing edge left the origin");
        assert!(b.left < 200.0, "trailing edge has not reached the target");
        assert!(
            b.right - CARET_W as f32 > b.left,
            "leading edge outran the trailing edge (a stretch)"
        );
        assert!(
            b.right < 200.0 + CARET_W as f32,
            "leading edge still short of target"
        );
    }

    #[test]
    fn caret_drops_vertically_faster_than_it_slides() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        // The same distance, once horizontally and once vertically.
        let mut h = CaretAnim::new();
        h.update(nav((0.0, 0.0), 0), &cfg, t0);
        h.update(nav((100.0, 0.0), 1), &cfg, t0);
        let mut v = CaretAnim::new();
        v.update(nav((0.0, 0.0), 0), &cfg, t0);
        v.update(nav((0.0, 100.0), 1), &cfg, t0);
        // The vertical axis eases faster, so after the same first step the vertical
        // caret's trailing edge has covered more of the distance than the horizontal
        // one's, keeping a line change from dragging a tall smear.
        assert!(
            v.pos.unwrap().top > h.pos.unwrap().left,
            "vertical drops faster than horizontal slides"
        );
    }

    #[test]
    fn caret_typing_smears() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // Typing advances the offset with no pointer, so it is a keyboard move and
        // eases like navigation: the caret flows to the insertion point.
        a.update(nav((10.0, 0.0), 1), &cfg, t0 + Duration::from_millis(16));
        assert!(a.in_flight());
        assert!(a.pos.unwrap().left < 10.0, "still easing toward the caret");
    }

    #[test]
    fn caret_mouse_click_snaps() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // A click moves the offset, but the pointer flag makes it snap: the smear is a
        // keyboard affordance, not a mouse one.
        a.update(
            frame((300.0, 0.0), 9, true),
            &cfg,
            t0 + Duration::from_millis(16),
        );
        assert_eq!(a.pos, Some(bar(300.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_reveal_reflow_snaps() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((100.0, 0.0), 3), &cfg, t0);
        // The active line reveals its raw markers: the caret's screen x shifts right
        // but its logical offset is unchanged. That is a reflow, not a navigation, so
        // the caret snaps to the new x with no smear. (A pure scroll is the same case
        // with an unchanged content-space target, and is likewise a no-op.)
        a.update(nav((140.0, 0.0), 3), &cfg, t0 + Duration::from_millis(16));
        assert_eq!(a.pos, Some(bar(140.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_geometry_reflow_snaps() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // A resize/DPI/column move changes the geometry key: the whole document
        // reflows, so even a keyboard offset change snaps rather than smearing across
        // the jump.
        let reflowed = CaretFrame {
            key: (0, 700, FONT_SIZE.into(), 120),
            ..nav((200.0, 0.0), 1)
        };
        a.update(reflowed, &cfg, t0 + Duration::from_millis(16));
        assert_eq!(a.pos, Some(bar(200.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_pointer_interrupts_a_smear() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        a.update(nav((200.0, 0.0), 1), &cfg, t0); // smear in flight
        assert!(a.in_flight());
        // A click mid-smear cuts it short and snaps to where it pointed.
        a.update(
            frame((30.0, 0.0), 2, true),
            &cfg,
            t0 + Duration::from_millis(16),
        );
        assert_eq!(a.pos, Some(bar(30.0, 0.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_keyboard_move_midflight_reaims() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        a.update(nav((200.0, 0.0), 1), &cfg, t0); // smear in flight
        assert!(a.in_flight());
        // Typing (or another arrow) mid-smear re-aims the destination and keeps
        // easing: consecutive keystrokes flow into one continuous smear.
        a.update(nav((30.0, 0.0), 2), &cfg, t0 + Duration::from_millis(16));
        assert!(a.in_flight());
    }

    #[test]
    fn caret_disabled_is_the_plain_bar() {
        let cfg = CaretConfig {
            animate: false,
            rate: 40.0,
            spring: 0.65,
            max_jump_lines: 6.0,
        };
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((100.0, 40.0), 0), &cfg, t0);
        assert!(!a.in_flight());
        // With animation off the paint rect is the same Fill bar as the pre-animation
        // path (the caller draws radius zero because it never flies).
        assert_eq!(
            a.draw_rect(),
            Rect {
                x: 100,
                y: 40,
                w: 2,
                h: 20
            }
        );
        // A keyboard move snaps immediately; it never eases.
        a.update(nav((300.0, 40.0), 1), &cfg, t0 + Duration::from_millis(16));
        assert_eq!(a.pos, Some(bar(300.0, 40.0)));
        assert!(!a.in_flight());
    }

    #[test]
    fn caret_exposes_a_retry_only_while_in_flight() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        assert!(a.retry_at().is_none()); // settled
        a.update(nav((80.0, 0.0), 1), &cfg, t0); // in flight
        assert!(a.retry_at().is_some_and(|at| at > t0));
    }

    #[test]
    fn caret_move_after_idle_does_not_spend_the_idle_gap() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        // A move long after settling: the first step uses the nominal frame time, not
        // the 100s idle, so it eases a little rather than leaping most of the way.
        let t1 = t0 + Duration::from_secs(100);
        a.update(nav((60.0, 0.0), 1), &cfg, t1);
        assert!(a.in_flight());
        assert_eq!(a.last_tick, Some(t1));
        let moved = a.pos.unwrap().left;
        assert!(moved > 0.0 && moved < 40.0);
        // The next tick continues easing with the real 16ms elapsed.
        a.update(nav((60.0, 0.0), 1), &cfg, t1 + Duration::from_millis(16));
        assert!(a.pos.unwrap().left > moved);
    }

    #[test]
    fn caret_request_snap_clears_flight_immediately() {
        let cfg = anim_cfg(1000.0);
        let t0 = Instant::now();
        let mut a = CaretAnim::new();
        a.update(nav((0.0, 0.0), 0), &cfg, t0);
        a.update(nav((80.0, 0.0), 1), &cfg, t0); // in flight
        assert!(a.in_flight());
        // A hidden or off-window caret requests a snap; flight and timing clear at
        // once so it cannot keep scheduling retries.
        a.request_snap();
        assert!(!a.in_flight());
        assert!(a.retry_at().is_none());
    }

    fn moved(from: &Path, to: &Path) -> Moved {
        Moved {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        }
    }

    #[test]
    fn a_note_moved_outside_the_editor_takes_its_tab_and_edits_along() {
        let v = TestDir::new("follow");
        std::fs::create_dir_all(v.join("inbox")).unwrap();
        std::fs::create_dir_all(v.join("archive")).unwrap();
        let (a, other) = (v.join("inbox/a.md"), v.join("inbox/other.md"));
        std::fs::write(&a, "note\n").unwrap();
        std::fs::write(&other, "other\n").unwrap();
        let mut group = PaneGroup::empty();
        group.open_loaded(&other);
        group.open_loaded(&a);
        group.active_doc_mut().text.insert_str("edit ");

        let to = v.join("archive/a.md");
        std::fs::rename(&a, &to).unwrap();
        assert!(group.follow_now(&[moved(&a, &to)]));
        let paths: Vec<PathBuf> = group.docs().filter_map(|d| d.path.clone()).collect();
        assert_eq!(
            paths,
            [other.clone(), to.clone()],
            "only the moved note follows"
        );
        // The file is where the tab now says, so the check against disk that follows
        // every drain finds nothing to reload or flag.
        assert!(!group.recheck_now());
        assert!(group.docs().all(|d| d.conflict.is_none()));

        // A folder moved with the note inside takes the tab along too.
        let done = v.join("done");
        std::fs::rename(v.join("archive"), &done).unwrap();
        assert!(group.follow_now(&[moved(&v.join("archive"), &done)]));
        assert_eq!(
            group.active_doc_mut().path.as_deref(),
            Some(done.join("a.md").as_path())
        );
        assert!(!group.recheck_now());

        // The unsaved edit goes to the new place and nothing comes back at the old.
        assert!(matches!(
            group.active_doc_mut().save_now(),
            Ok(Saved::Written)
        ));
        assert_eq!(
            std::fs::read_to_string(done.join("a.md")).unwrap(),
            "edit note\n"
        );
        assert!(!a.exists() && !to.exists());
    }

    #[test]
    fn a_tab_follows_only_its_own_file() {
        let v = TestDir::new("identity");
        let (a, b, c) = (v.join("a.md"), v.join("b.md"), v.join("c.md"));
        std::fs::write(&a, "mine\n").unwrap();
        let mut ed = EditorPane::opened(&a);

        // Renamed twice in one burst: the first rename's name is empty again by the
        // time it is read, and the tab follows both to where the file is.
        std::fs::rename(&a, &b).unwrap();
        std::fs::rename(&b, &c).unwrap();
        assert!(ed.follow_now(&[moved(&a, &b), moved(&b, &c)]));
        assert_eq!(ed.path.as_deref(), Some(c.as_path()));

        // The file is deleted and another takes the name it was moved to: the tab
        // stays put, and the check against disk says the file is gone.
        std::fs::remove_file(&c).unwrap();
        std::fs::write(&a, "someone else's\n").unwrap();
        assert!(!ed.follow_now(&[moved(&c, &a)]));
        assert_eq!(ed.path.as_deref(), Some(c.as_path()));
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
    }

    #[test]
    fn a_save_that_renames_the_note_to_a_backup_keeps_the_tab_on_the_note() {
        // A save that renames the note to note.md~, writes the new contents as
        // note.md, then deletes the backup, read before the new file is written.
        let v = TestDir::new("backup");
        let (a, backup) = (v.join("a.md"), v.join("a.md~"));
        std::fs::write(&a, "old\n").unwrap();
        let mut ed = EditorPane::opened(&a);
        std::fs::rename(&a, &backup).unwrap();
        assert!(!ed.follow_now(&[moved(&a, &backup)]));
        std::fs::write(&a, "new\n").unwrap();
        std::fs::remove_file(&backup).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(
            ed.text.text(),
            "new\n",
            "the clean tab reloads the new contents"
        );
        assert_eq!(ed.conflict, None);

        // A move that keeps the extension, with the old name taken again by the time
        // it is read: the tab stays with the name.
        let kept = v.join("kept.md");
        std::fs::rename(&a, &kept).unwrap();
        std::fs::write(&a, "newer\n").unwrap();
        assert!(!ed.follow_now(&[moved(&a, &kept)]));
        assert!(ed.recheck_now());
        assert_eq!(ed.text.text(), "newer\n");
        assert_eq!(ed.path.as_deref(), Some(a.as_path()));
    }

    #[test]
    fn a_note_flagged_deleted_that_turns_up_moved_clears_the_banner() {
        // The two halves of a rename can reach the editor in separate drains, the
        // first raising Deleted before the second says where the file went.
        let v = TestDir::new("late");
        let (a, b) = (v.join("a.md"), v.join("b.md"));
        std::fs::write(&a, "note\n").unwrap();
        let mut ed = EditorPane::opened(&a);
        std::fs::rename(&a, &b).unwrap();
        assert!(ed.recheck_now());
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));

        assert!(ed.follow_now(&[moved(&a, &b)]));
        assert_eq!(ed.conflict, None);
        assert!(
            !ed.recheck_now(),
            "the file at the new path is the one tracked"
        );

        // An autosave between the two makes no note at the old name, and its text
        // goes to the new one.
        ed.text.insert_str("my ");
        assert!(ed.poll_edited());
        std::fs::rename(&b, &a).unwrap();
        ed.want_save();
        ed.serve_inline();
        assert_eq!(ed.conflict, Some(DiskConflict::Deleted));
        assert!(!b.exists());
        assert!(ed.follow_now(&[moved(&b, &a)]));
        assert_eq!(ed.conflict, None);
        assert!(ed.poll_edited());
        assert!(ed.want_save());
        ed.serve_inline();
        assert!(!b.exists());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "my note\n");
    }

    /// Hand the pane what the vault lane sends after a change outside the editor:
    /// the moves, then the folders it read again, then the pass's apply.
    fn catch_up(pane: &mut TreePane, moves: &[Moved], reread: &[&Path]) -> bool {
        let tree = pane.tree.as_mut().expect("a tree");
        for Moved { from, to } in moves {
            tree.index_mut().moved(from, to);
        }
        for dir in reread {
            let listing = crate::lane::vault::read_listing(dir, Caps::VAULT).expect("list");
            tree.index_mut()
                .merge(Arc::from(*dir), Arc::new(listing), 1);
        }
        pane.apply(moves)
    }

    #[test]
    fn the_tree_catches_up_with_changes_made_outside_the_editor() {
        let v = TestDir::new("tree");
        std::fs::create_dir_all(v.join("alpha")).unwrap();
        std::fs::write(v.join("alpha/a.md"), "a\n").unwrap();
        let expanded = [v.join("alpha")].into_iter().collect();
        let mut pane = TreePane {
            tree: Some(tree::Tree::new(crate::index::read(&v), expanded, true)),
            scroll_y: 0,
            content_height: 0,
            scrollbar: Scrollbar::hidden(),
            hovered: Some(0),
            selected: None,
            naming: None,
            clicks: ClickChain::new(),
            notice: None,
            moving: None,
        };
        pane.selected = pane.index_of(&v.join("alpha/a.md"));

        // Outside the editor: alpha is renamed and a note appears at the top. The
        // rename carries alpha's listing without a read; only the root is re-read.
        let (alpha, gamma) = (v.join("alpha"), v.join("gamma"));
        std::fs::rename(&alpha, &gamma).unwrap();
        std::fs::write(v.join("new.md"), "n\n").unwrap();
        let moves = [Moved {
            from: alpha.clone(),
            to: gamma.clone(),
        }];
        assert!(catch_up(&mut pane, &moves, &[&v]), "an open folder moved");
        let names: Vec<&str> = pane.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            ["gamma", "a", "new"],
            "gamma stays open and new is listed"
        );
        assert_eq!(
            pane.selected,
            Some(1),
            "the active note is followed into gamma"
        );
        assert_eq!(
            pane.hovered, None,
            "the next pointer motion finds the row again"
        );

        // A new note is being named in gamma, its pending row the active one, when
        // gamma is renamed again.
        let edit = tree::EntryEdit::NewNote { dir: gamma.clone() };
        pane.set_pending(edit.pending());
        pane.naming = Some(Naming::new(edit, None));
        pane.selected = pane.naming_row();
        let delta = v.join("delta");
        std::fs::rename(&gamma, &delta).unwrap();
        let moves = [Moved {
            from: gamma.clone(),
            to: delta.clone(),
        }];
        assert!(catch_up(&mut pane, &moves, &[&v]));
        let rows: Vec<(&str, bool)> = pane
            .rows()
            .iter()
            .map(|r| (r.name.as_str(), r.pending))
            .collect();
        assert_eq!(
            rows,
            [("delta", false), ("", true), ("a", false), ("new", false)]
        );
        assert_eq!(
            pane.selected,
            Some(1),
            "the pending row is still the active one"
        );
        assert_eq!(
            pane.naming.as_ref().map(|n| &n.edit),
            Some(&tree::EntryEdit::NewNote { dir: delta.clone() }),
            "the name being typed still makes its note in the moved folder"
        );

        // The folder is deleted outside the editor while the name is typed: the
        // field has no row left to sit in, so it closes.
        std::fs::remove_dir_all(&delta).unwrap();
        assert!(catch_up(&mut pane, &[], &[&v]));
        assert!(pane.naming.is_none(), "a name with no row is dropped");
        assert!(
            !pane.rows().iter().any(|r| r.pending),
            "and its pending row"
        );
        let names: Vec<&str> = pane.rows().iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["new"]);

        // A save of new.md comes back as a move from its hidden temp name and a
        // listing change. The rows are the same, so the highlights stay.
        pane.selected = Some(0);
        pane.hovered = Some(0);
        let tmp = v.join(".new.md.tmp.1");
        std::fs::write(&tmp, "saved\n").unwrap();
        std::fs::rename(&tmp, v.join("new.md")).unwrap();
        let moves = [Moved {
            from: tmp,
            to: v.join("new.md"),
        }];
        assert!(
            !catch_up(&mut pane, &moves, &[&v]),
            "the rows did not change"
        );
        assert_eq!((pane.selected, pane.hovered), (Some(0), Some(0)));
    }

    /// Settle what closing came to the way the window does, the save a departing
    /// document leaves with run inline through the desk: the document the panel
    /// asks about next, if any.
    fn settle(group: &mut PaneGroup, closing: Closing) -> Option<Item> {
        match closing {
            Closing::Ask(item) => Some(item),
            Closing::Departs(doc) => {
                let id = doc.id;
                let mut desk = FileDesk::default();
                desk.depart(*doc, 0);
                desk.serve_inline(std::slice::from_mut(group), 0);
                assert!(desk.departing().next().is_none(), "the save answered");
                group.docs().find(|d| d.id == id).and_then(Item::of)
            }
            Closing::Closed | Closing::Kept => None,
        }
    }

    fn close_now(group: &mut PaneGroup, i: usize) -> Option<Item> {
        let closing = group.close_tab(i);
        settle(group, closing)
    }

    fn answer_now(group: &mut PaneGroup, asked: &Item, choice: Choice) -> Option<Item> {
        let closing = group.answer_close(asked, choice);
        settle(group, closing)
    }

    /// A group holding one scratch tab with text typed into it.
    fn scratch_with(text: &str) -> PaneGroup {
        let mut group = PaneGroup::empty();
        group.new_tab();
        group.active_doc_mut().text.insert_str(text);
        group
    }

    #[test]
    fn closing_a_scratch_tab_with_text_asks_first() {
        let mut group = scratch_with("a thought");
        let at_risk = close_now(&mut group, 0).map(|item| item.risk);
        assert_eq!(at_risk, Some(AtRisk::Scratch));
        assert_eq!(group.tab_count(), 1, "the tab stays");
        assert_eq!(group.text.text(), "a thought");
    }

    #[test]
    fn closing_an_empty_scratch_tab_does_not_ask() {
        let mut group = PaneGroup::empty();
        group.new_tab();
        assert!(close_now(&mut group, 0).is_none());
        assert_eq!(group.tab_count(), 0);
    }

    #[test]
    fn closing_a_modified_note_saves_and_does_not_ask() {
        let (_dir, path) = tmp_note("close-saves", "v1\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&path);
        group.active_doc_mut().text.insert_str("more ");
        assert!(close_now(&mut group, 0).is_none());
        assert_eq!(group.tab_count(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "more v1\n");
    }

    /// A group with the note at path open and edited, and the file rewritten by
    /// another writer since.
    fn edited_under_another_writer(path: &Path) -> PaneGroup {
        let mut group = PaneGroup::empty();
        group.open_loaded(path);
        group.active_doc_mut().text.insert_str("mine ");
        std::fs::write(path, "theirs, longer\n").unwrap();
        group
    }

    #[test]
    fn a_closed_tabs_conflicting_save_brings_the_tab_back() {
        let (_dir, path) = tmp_note("close-conflict", "v1\n");
        let mut group = edited_under_another_writer(&path);
        // The change is not known at the close, so the tab goes at once with its save.
        let Closing::Departs(doc) = group.close_tab(0) else {
            panic!("the tab departs with its save");
        };
        assert_eq!(group.tab_count(), 0);
        let at_risk = settle(&mut group, Closing::Departs(doc)).map(|item| item.risk);
        assert_eq!(at_risk, Some(AtRisk::Changed));
        assert_eq!(group.tab_count(), 1, "the tab comes back with its edits");
        assert_eq!(group.text.text(), "mine v1\n");
        assert_eq!(group.conflict, Some(DiskConflict::Changed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
    }

    #[test]
    fn a_tab_that_came_back_asks_when_closed_again() {
        let (_dir, path) = tmp_note("close-came-back", "v1\n");
        let mut group = edited_under_another_writer(&path);
        assert!(close_now(&mut group, 0).is_some(), "the tab came back");
        let Closing::Ask(item) = group.close_tab(0) else {
            panic!("closing it again asks");
        };
        assert_eq!(item.risk, AtRisk::Changed);
        assert_eq!(group.tab_count(), 1);
    }

    #[test]
    fn overwrite_writes_the_buffer_and_closes() {
        let (_dir, path) = tmp_note("close-overwrite", "v1\n");
        let mut group = edited_under_another_writer(&path);
        let asked = close_now(&mut group, 0).unwrap();
        assert!(answer_now(&mut group, &asked, Choice::Save).is_none());
        assert_eq!(group.tab_count(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine v1\n");
    }

    #[test]
    fn discard_closes_and_leaves_the_other_writers_bytes() {
        let (_dir, path) = tmp_note("close-discard", "v1\n");
        let mut group = edited_under_another_writer(&path);
        let asked = close_now(&mut group, 0).unwrap();
        assert!(answer_now(&mut group, &asked, Choice::Discard).is_none());
        assert_eq!(group.tab_count(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
    }

    #[test]
    fn cancel_keeps_the_tab_its_text_and_its_banner() {
        let (_dir, path) = tmp_note("close-cancel", "v1\n");
        let mut group = edited_under_another_writer(&path);
        let asked = close_now(&mut group, 0).unwrap();
        assert!(answer_now(&mut group, &asked, Choice::Cancel).is_none());
        assert_eq!(group.tab_count(), 1);
        assert_eq!(group.text.text(), "mine v1\n");
        assert_eq!(group.conflict, Some(DiskConflict::Changed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
    }

    #[test]
    fn a_save_that_fails_at_close_asks_with_the_reason() {
        use std::os::unix::fs::PermissionsExt;
        let (dir, path) = tmp_note("close-fails", "v1\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&path);
        group.active_doc_mut().text.insert_str("kept ");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let asked = close_now(&mut group, 0);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let Some(asked) = asked else {
            panic!("asks with the reason, got None");
        };
        let AtRisk::SaveFailed(why) = &asked.risk else {
            panic!("asks with the reason, got {:?}", asked.risk);
        };
        assert!(why.contains("ermission denied"), "{why}");
        assert_eq!(group.tab_count(), 1);
        // With the folder writable again, Try again saves and closes.
        assert!(answer_now(&mut group, &asked, Choice::Save).is_none());
        assert_eq!(group.tab_count(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept v1\n");
    }

    #[test]
    fn try_again_asks_about_a_change_that_arrived_while_asking() {
        use std::os::unix::fs::PermissionsExt;
        let (dir, path) = tmp_note("close-fails-then-changes", "v1\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&path);
        group.active_doc_mut().text.insert_str("kept ");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let asked = close_now(&mut group, 0);
        // While the panel says the save failed, another writer changes the note.
        std::fs::write(&path, "theirs, longer\n").unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        group.recheck_now();
        let asked = asked.unwrap();
        let again = answer_now(&mut group, &asked, Choice::Save).map(|item| item.risk);
        assert_eq!(again, Some(AtRisk::Changed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theirs, longer\n");
        assert_eq!(group.text.text(), "kept v1\n");
    }

    #[test]
    fn closing_a_review_tab_does_not_ask() {
        let (_dir, path) = tmp_note("close-review", "teh cat\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&path);
        group.active_doc_mut().text.insert_str("x");
        open_review(&mut group);
        assert!(close_now(&mut group, 1).is_none());
        assert_eq!(tab_labels(&group), vec!["note"]);
    }

    #[test]
    fn closing_a_tab_after_a_review_tab_saves_that_tab() {
        let (_dir, a) = tmp_note("close-after-review-a", "teh cat\n");
        let (_dir, b) = tmp_note("close-after-review-b", "b\n");
        let mut group = PaneGroup::empty();
        group.open_loaded(&a);
        open_review(&mut group);
        group.open_loaded(&b);
        group.active_doc_mut().text.insert_str("typed ");
        // Tabs: a, its review, b. Closing b writes b's edits to b.
        assert!(close_now(&mut group, 2).is_none());
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "typed b\n");
        assert_eq!(tab_labels(&group), vec!["note", "Fix spelling & grammar"]);
    }

    #[test]
    fn closing_the_window_with_a_scratch_tab_asks_and_lists_it() {
        let (_dir, path) = tmp_note("quit-scratch", "v1\n");
        let mut a = PaneGroup::with_seed(0);
        a.open_loaded(&path);
        a.active_doc_mut().text.insert_str("saved ");
        let mut groups = [a, scratch_with("a thought")];
        let confirm = save_and_ask(Subject::Quit, &mut groups).unwrap();
        let listed: Vec<_> = confirm.items().iter().map(|i| confirm.line(i)).collect();
        assert_eq!(listed, ["untitled: not saved to a file"]);
        FileDesk::default().serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "saved v1\n");
    }

    #[test]
    fn closing_the_window_with_nothing_at_risk_quits_at_once() {
        let (_dir, path) = tmp_note("quit-clean", "v1\n");
        let mut a = PaneGroup::with_seed(0);
        a.open_loaded(&path);
        a.active_doc_mut().text.insert_str("saved ");
        let mut b = PaneGroup::with_seed(1);
        b.new_tab();
        let mut groups = [a, b];
        assert!(save_and_ask(Subject::Quit, &mut groups).is_none());
        FileDesk::default().serve_inline(&mut groups, 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "saved v1\n");
    }

    /// A group whose one note was deleted on disk, the banner up, then edited.
    fn edited_after_its_file_went(path: &Path) -> PaneGroup {
        let mut group = PaneGroup::with_seed(0);
        group.open_loaded(path);
        std::fs::remove_file(path).unwrap();
        assert!(group.active_doc_mut().recheck_now());
        assert_eq!(group.conflict, Some(DiskConflict::Deleted));
        group.active_doc_mut().text.insert_str("kept ");
        group
    }

    #[test]
    fn closing_an_edited_note_whose_file_is_gone_asks() {
        let (_dir, path) = tmp_note("close-deleted", "v1\n");
        let mut group = edited_after_its_file_went(&path);
        let asked = close_now(&mut group, 0).expect("the close asks");
        assert_eq!(asked.risk, AtRisk::Deleted);
        assert!(answer_now(&mut group, &asked, Choice::Cancel).is_none());
        assert_eq!((group.tab_count(), path.exists()), (1, false));
        assert_eq!(group.text.text(), "kept v1\n");
        assert!(answer_now(&mut group, &asked, Choice::Save).is_none());
        assert_eq!(group.tab_count(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept v1\n");

        // The same after the banner's Dismiss, and the file stays gone.
        let mut group = edited_after_its_file_went(&path);
        group.active_doc_mut().forget_disk();
        let asked = close_now(&mut group, 0).expect("the close asks");
        assert_eq!(asked.risk, AtRisk::Deleted);
        assert!(answer_now(&mut group, &asked, Choice::Discard).is_none());
        assert_eq!((group.tab_count(), path.exists()), (0, false));
    }

    #[test]
    fn a_tab_closed_before_its_files_deletion_is_noticed_comes_back() {
        let (_dir, path) = tmp_note("close-unnoticed", "v1\n");
        let mut group = PaneGroup::with_seed(0);
        group.open_loaded(&path);
        group.active_doc_mut().text.insert_str("kept ");
        std::fs::remove_file(&path).unwrap();
        let back = close_now(&mut group, 0).expect("the tab is back");
        assert_eq!(back.risk, AtRisk::Deleted);
        assert_eq!((group.tab_count(), path.exists()), (1, false));
        assert_eq!(group.text.text(), "kept v1\n");
        assert!(group.file_gone());
    }

    #[test]
    fn closing_the_window_over_an_edited_note_whose_file_is_gone_lists_it() {
        let (_dir, path) = tmp_note("quit-deleted", "v1\n");
        let mut groups = [edited_after_its_file_went(&path), PaneGroup::with_seed(1)];
        let confirm = save_and_ask(Subject::Quit, &mut groups).expect("the window asks");
        assert_eq!(confirm.line(&confirm.items()[0]), "note: deleted on disk");
        // Quit without saving writes nothing.
        crate::confirm::save_the_rest(&mut groups);
        FileDesk::default().serve_inline(&mut groups, 0);
        assert!(!path.exists());
    }

    #[test]
    fn switching_vault_with_a_scratch_tab_holding_text_asks() {
        let mut groups = [scratch_with("a thought"), PaneGroup::with_seed(1)];
        let switch = Subject::Switch {
            root: PathBuf::from("/home/user/work"),
            way: None,
        };
        let confirm = save_and_ask(switch, &mut groups).unwrap();
        assert_eq!(confirm.label(Choice::Discard), "Switch without saving");
        assert_eq!(confirm.items().len(), 1);
    }

    /// A vault folder holding the named notes and a link to it, after the folder that
    /// holds both.
    fn linked_vault(name: &str, notes: &[&str]) -> (TestDir, PathBuf, PathBuf) {
        let dir = TestDir::new(name);
        std::fs::create_dir(dir.join("real")).unwrap();
        let (real, link) = (dir.join("real"), dir.join("link"));
        std::os::unix::fs::symlink(&real, &link).unwrap();
        for note in notes {
            std::fs::write(real.join(note), format!("{note}\n")).unwrap();
        }
        (dir, real, link)
    }

    fn saved_tab(path: PathBuf, hold: Hold) -> store::PaneSession {
        store::PaneSession {
            path: Some(path),
            hold,
            ..Default::default()
        }
    }

    #[test]
    fn tabs_opened_under_a_link_stay_when_the_vault_takes_its_real_path() {
        let (_dir, real, link) = linked_vault("carry", &["a.md", "b.md", "d.md"]);
        // The window opened at the link: a note holding unsaved text, and the note
        // shown.
        let mut old = restore_group(&[], 0, Some(&link), 0);
        old.open_loaded(&link.join("a.md"));
        old.active_doc_mut().text.insert_str("unsaved ");
        let a = old.id;
        old.open_loaded(&link.join("b.md"));
        let b = old.id;
        // The real path remembers b pinned, and d shown.
        let tabs = [
            saved_tab(real.join("b.md"), Hold::Pinned),
            saved_tab(real.join("d.md"), Hold::Open),
        ];
        let mut group = restore_group(&tabs, 1, Some(&real), old.next_seed());
        group.carry(old, &link, &real);
        let open: Vec<(DocId, Option<PathBuf>)> =
            group.docs().map(|d| (d.id, d.path.clone())).collect();
        let d = open[1].0;
        assert!(d != a && d != b, "no id names two documents");
        assert_eq!(
            open,
            [
                (b, Some(real.join("b.md"))),
                (d, Some(real.join("d.md"))),
                (a, Some(real.join("a.md"))),
            ]
        );
        // The note the user was in is still shown, with its text, in the place the
        // real path remembers for it.
        assert_eq!(group.active_index(), 0);
        assert_eq!(group.text.text(), "b.md\n");
        assert!(group.is_pinned(0));
        // The unsaved text is written into the folder, and the remembered tab reads
        // its text.
        group.want_saves();
        group.serve_inline();
        let written = std::fs::read_to_string(real.join("a.md")).unwrap();
        assert_eq!(written, "unsaved a.md\n");
        group.activate(1);
        assert_eq!(group.text.text(), "d.md\n");
    }

    #[test]
    fn a_carried_tab_draws_its_pictures_under_the_real_path() {
        let (_dir, real, link) = linked_vault("carry-pictures", &[]);
        std::fs::write(real.join("n.md"), b"![](pic.png)\n").unwrap();
        let tiny = include_bytes!("../testdata/images/tiny.png");
        std::fs::write(real.join("pic.png"), tiny).unwrap();
        let fonts = Fonts::new(&markdown::all_sizes(FONT_SIZE)).expect("a default font");
        let rect = Rect {
            x: 0,
            y: 0,
            w: 800,
            h: 600,
        };
        // The note is open under the link, its picture drawn.
        let mut old = restore_group(&[], 0, Some(&link), 0);
        old.open_loaded(&link.join("n.md"));
        measured(&mut old, &fonts, rect);
        old.active_doc_mut().ensure_layout(&fonts, rect);
        assert!(picture_box(&old).is_some_and(|b| !b.pending));
        let height = old.content_height;
        // The vault takes its real path with nothing edited and the window the
        // size it was: the picture is looked up there, and drawn again.
        let mut group = restore_group(&[], 0, Some(&real), old.next_seed());
        group.carry(old, &link, &real);
        measured(&mut group, &fonts, rect);
        let doc = group.active_doc_mut();
        doc.ensure_layout(&fonts, rect);
        assert!(doc.images.get("pic.png").is_some());
        assert_eq!(
            doc.images.source("pic.png"),
            Some(real.join("pic.png").as_path())
        );
        assert!(picture_box(doc).is_some_and(|b| !b.pending));
        assert_eq!(doc.content_height, height);
    }

    #[test]
    fn two_tabs_on_one_note_both_stay_when_the_vault_takes_its_real_path() {
        // The same note open under the link and under its real path, each tab with
        // its own unsaved text.
        let (_dir, real, link) = linked_vault("carry-twice", &["a.md"]);
        let mut old = restore_group(&[], 0, Some(&link), 0);
        old.open_loaded(&link.join("a.md"));
        old.active_doc_mut().text.insert_str("one ");
        old.open_loaded(&real.join("a.md"));
        old.active_doc_mut().text.insert_str("two ");
        let tabs = [saved_tab(real.join("a.md"), Hold::Open)];
        let mut group = restore_group(&tabs, 0, Some(&real), old.next_seed());
        group.carry(old, &link, &real);
        let texts: Vec<String> = group.docs().map(|d| d.text.text()).collect();
        assert_eq!(texts, ["one a.md\n", "two a.md\n"]);
    }

    #[test]
    fn a_blank_tab_gives_way_to_the_tabs_the_real_path_remembers() {
        let (_dir, real, link) = linked_vault("carry-blank", &["d.md", "e.md"]);
        let tabs = [
            saved_tab(real.join("d.md"), Hold::Open),
            saved_tab(real.join("e.md"), Hold::Open),
        ];
        let mut old = restore_group(&[], 0, Some(&link), 0);
        old.new_tab();
        let mut group = restore_group(&tabs, 1, Some(&real), old.next_seed());
        group.carry(old, &link, &real);
        assert_eq!((group.tab_count(), group.active_index()), (2, 1));
        // A tab with no file that holds text is kept, and stays the tab shown.
        let old = scratch_with("a thought");
        let mut group = restore_group(&tabs, 0, Some(&real), old.next_seed());
        group.carry(old, &link, &real);
        assert_eq!((group.tab_count(), group.active_index()), (3, 2));
        assert_eq!(group.text.text(), "a thought");
    }

    #[test]
    fn a_restored_tab_takes_its_saved_place_when_its_text_arrives() {
        let (_dir, path) = tmp_note("restored-place", FOLDABLE);
        let saved = store::PaneSession {
            path: Some(path.clone()),
            cursor: 9,
            scroll_y: 40,
            folds: vec![2],
            hold: Hold::Open,
        };
        let mut group = restore_group(&[saved], 0, None, 0);
        assert!(!group.is_ready());
        assert_eq!(group.text.text(), "");
        group.serve_inline();
        assert!(group.is_ready());
        assert_eq!(group.text.text(), FOLDABLE);
        assert_eq!(group.text.cursor(), 9);
        assert_eq!(group.scroll_y, 40);
        assert_eq!(group.folds.lines().collect::<Vec<_>>(), vec![2]);
    }

    #[test]
    fn a_tab_that_never_loaded_keeps_its_saved_place_in_the_session() {
        let (_dir, path) = tmp_note("unloaded-place", "a\n");
        let saved = store::PaneSession {
            path: Some(path.clone()),
            cursor: 120,
            scroll_y: 300,
            folds: vec![4, 9],
            hold: Hold::Pinned,
        };
        let group = restore_group(std::slice::from_ref(&saved), 0, None, 0);
        assert_eq!(group.to_session().tabs, vec![saved]);
    }

    #[test]
    fn a_loading_tab_is_never_saved() {
        let (_dir, path) = tmp_note("loading-unsaved", "keep me\n");
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        groups[0].open_or_focus(&path, Opening::Keep);
        // Autosave and Ctrl+S ask for a save, and the window's close asks every
        // document; none of them has anything to write.
        assert!(!groups[0].want_saves());
        assert!(!groups[0].active_doc_mut().want_save());
        assert!(save_and_ask(Subject::Quit, &mut groups).is_none());
        let mut sent = Vec::new();
        FileDesk::default().pump(&mut groups, 0, Instant::now(), &mut |_, request| {
            sent.push(request);
            Ok(())
        });
        assert!(matches!(
            sent.as_slice(),
            [crate::lane::file::Request::Load { .. }]
        ));
        assert!(matches!(groups[0].close_tab(0), Closing::Closed));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "keep me\n");
    }

    #[test]
    fn a_loading_tab_takes_no_edits() {
        let (_dir, path) = tmp_note("loading-no-edits", "from disk\n");
        let mut ed = EditorPane::pending(&path, SavedView::default());
        let version = ed.text.version();
        ed.text.insert_str("typed ");
        ed.text.paste_str("pasted");
        ed.text.enter();
        // A replace-all and an accepted AI revision both land as replaced ranges.
        assert!(!ed.text.replace_ranges(&[(0, 0)], "replaced"));
        ed.text.undo();
        assert_eq!(ed.text.text(), "");
        assert_eq!(ed.text.version(), version);
        assert!(!ed.text.is_modified());
        ed.serve_inline();
        assert_eq!(ed.text.text(), "from disk\n");
        assert!(!ed.text.is_modified());
    }

    #[test]
    fn a_stale_load_answer_is_dropped() {
        let (_dir, path) = tmp_note("stale-load", "old\n");
        let mut ed = EditorPane::pending(&path, SavedView::default());
        let Some(first) = ed.take_load() else {
            panic!("the load goes out");
        };
        let early = crate::lane::file::serve(first);
        let ticket = match &early {
            crate::lane::file::Answer::Loaded { ticket, .. } => *ticket,
            _ => panic!("a load answers with Loaded"),
        };
        ed.finish(early);
        // The note changes and the user reloads it; the reload answers first, then an
        // answer carrying the first load's ticket and the old text arrives.
        std::fs::write(&path, "new\n").unwrap();
        ed.want_reload();
        ed.serve_inline();
        assert_eq!(ed.text.text(), "new\n");
        let late = crate::lane::file::Answer::Loaded {
            doc: ed.id,
            ticket,
            result: Ok(crate::lane::file::Loaded {
                text: "old\n".to_string(),
                format: FileFormat::default(),
                disk: None,
            }),
        };
        assert_eq!(ed.finish(late), Settled::default());
        assert_eq!(ed.text.text(), "new\n");
    }

    #[test]
    fn a_read_error_shows_in_the_tab() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, path) = tmp_note("read-error", "secret\n");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        let mut group = PaneGroup::empty();
        group.open_loaded(&path);
        let why = group.load_error().map(str::to_string);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let why = why.expect("the tab says why");
        assert!(why.contains("ermission denied"), "{why}");
        assert!(!group.is_ready());
        assert_eq!(group.at_risk(), None);
        assert!(matches!(group.close_tab(0), Closing::Closed));
        assert_eq!(group.tab_count(), 0);
    }

    #[test]
    fn saves_of_one_note_run_one_at_a_time_and_the_next_holds_the_latest_text() {
        let (_dir, path) = tmp_note("one-at-a-time", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("a ");
        assert!(ed.want_save());
        let Some(first) = ed.take_save() else {
            panic!("a save goes out");
        };
        for word in ["b ", "c ", "d "] {
            ed.text.insert_str(word);
            assert!(ed.want_save());
            assert!(ed.take_save().is_none(), "one save at a time");
        }
        ed.finish(crate::lane::file::serve(first));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a v1\n");
        let Some(crate::lane::file::Request::Save(next)) = ed.take_save() else {
            panic!("one more save");
        };
        assert_eq!(next.text.to_string(), "a b c d v1\n");
        assert!(ed.take_save().is_none(), "and only one");
        ed.finish(crate::lane::file::serve(crate::lane::file::Request::Save(
            next,
        )));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a b c d v1\n");
        assert!(!ed.text.is_modified());
    }

    #[test]
    fn typing_during_a_save_keeps_the_dot() {
        let (_dir, path) = tmp_note("typing-during-save", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("a ");
        ed.want_save();
        let Some(job) = ed.take_save() else {
            panic!("a save goes out");
        };
        ed.text.insert_str("b ");
        ed.finish(crate::lane::file::serve(job));
        assert!(
            ed.text.is_modified(),
            "the word typed during the write is unsaved"
        );
        assert!(ed.want_save(), "and the autosave still has it to write");
        // Undoing back to the written text reads clean.
        ed.text.undo();
        assert_eq!(ed.text.text(), "a v1\n");
        assert!(!ed.text.is_modified());
    }

    #[test]
    fn no_check_is_sent_while_a_save_is_in_flight() {
        let (_dir, path) = tmp_note("no-check-during-save", "v1\n");
        let mut ed = EditorPane::opened(&path);
        ed.text.insert_str("mine ");
        ed.want_save();
        let Some(job) = ed.take_save() else {
            panic!("a save goes out");
        };
        // The save's own write raises a watch event before its answer.
        ed.want_check();
        assert!(ed.take_check().is_none());
        ed.finish(crate::lane::file::serve(job));
        let Some(check) = ed.take_check() else {
            panic!("the check goes out once the save answers");
        };
        ed.finish(crate::lane::file::serve(check));
        assert_eq!(ed.conflict, None);
        assert!(!ed.text.is_modified());
    }

    #[test]
    fn a_clean_buffer_reloads_only_if_it_is_still_clean_at_arrival() {
        let (_dir, path) = tmp_note("clean-at-arrival", "v1\n");
        let mut ed = EditorPane::opened(&path);
        std::fs::write(&path, "v2, longer\n").unwrap();
        ed.want_check();
        let Some(check) = ed.take_check() else {
            panic!("the check goes out");
        };
        // The lane reads the file's text for the clean buffer; the user types before
        // the answer arrives.
        let answer = crate::lane::file::serve(check);
        ed.text.insert_str("typed ");
        ed.finish(answer);
        assert_eq!(ed.conflict, Some(DiskConflict::Changed));
        assert_eq!(ed.text.text(), "typed v1\n");
    }
}
