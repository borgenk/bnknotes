//! The editor's orchestration: it binds the compositor globals, builds the
//! xdg-shell surface stack, and runs the event loop.

mod clipboard;
mod entries;
mod input;
mod launch;
mod pacing;
mod present;
mod primary;

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::{Duration, Instant};

use self::clipboard::{PasteTarget, Selections, Which};
use self::input::KeyRepeat;
use self::launch::{Launch, launch_dir, rail_vaults};
use self::pacing::Pacing;
use self::present::GpuPresentation;
use self::primary::Unsettled;
use crate::ai::{self, Preview};
use crate::cli::{Mode, USAGE};
use crate::config::{self, CaretConfig, FONT_SIZE_RANGE, IconKeys, Vault, VaultKind, vault_name};
use crate::confirm::{self, Choice, Confirm, Subject};
use crate::header::{self, HeaderLayout, HeaderPart, HeaderView, NotePath, push_header};
use crate::history::{History, Led, Way};
use crate::icon::ChipPx;
use crate::index::{Caps, Cut, Index, Progress};
use crate::lane::file::{FileDesk, Settled};
use crate::lane::image::ImageDesk;
use crate::lane::search::SearchDesk;
use crate::lane::state::{Baked, Request as StateRequest, SessionDesk};
use crate::lane::{self, Lanes, Pass};
use crate::markdown::TextSizes;
use crate::menu::{Menu, MenuAction, MenuItem};
use crate::paint::{
    BarCtx, CaretPaint, PaintParams, RailDragView, RailView, TabStrip, TreeDrop, TreeMarks,
    build_display_list_into, build_find_paint, conflict_banner_layout, diff_columns, font_sizes,
    measure_tree, measure_tree_field, push_ai_preview, push_confirm, push_conflict_banner,
    push_diff_view, push_image_view, push_menu, push_missing_note, push_no_vault, push_palette,
    push_pane_status, push_quit_notice, push_rail, push_splitter, push_top_bar, push_tree,
    push_tree_drag_label, push_tree_note, top_bar_height, tree_metrics,
};
use crate::palette::{Palette, PaletteAction, PaletteRow, Rows};
use crate::pane::{
    CaretAnim, CaretBlink, CaretFrame, CaretOwner, ClickChain, Closing, Columns, EditorPane, Focus,
    Hit, Opening, PaneGroup, PaneLayout, TreePane, group_on, restore_group,
};
use crate::paste;
use crate::platform::conn::{self, Connection, Fill};
use crate::platform::error::{Error, Result};
use crate::platform::ffi::PollSet;
use crate::platform::freetype::{FontSelection, Fonts};
use crate::platform::geom::Rect;
use crate::platform::protocol::{
    self, wl_buffer, wl_callback, wl_compositor, wl_display, wl_output, wl_registry, wl_seat,
    wl_surface, wp_fractional_scale_manager_v1, wp_fractional_scale_v1, wp_viewporter,
    xdg_activation_token_v1, xdg_activation_v1, xdg_surface, xdg_toplevel, xdg_wm_base,
};
use crate::platform::scroll::{self, Scrollbar};
use crate::platform::wire::{self, Arg, Message, Reader};
use crate::platform::xkb::Xkb;
use crate::quit::{self, Quit};
use crate::rail::ChipMotion;
use crate::recent::{Command, RecentCommands};
use crate::render::display::{DisplayList, DrawCmd};
use crate::render::image::ImageStore;
use crate::scale::Scale;
use crate::search;
use crate::settings::{Knobs, NoteStyle, SettingsLayout, Slider, SliderDrag, push_settings};
use crate::store;
use crate::text::TextBuffer;
use crate::theme::{
    BACKGROUND, CARET_WIDTH, FONT_SIZE, PANE_STATUS_ERROR, PANE_STATUS_TEXT, TREE_BG,
};
use crate::tree;

/// Upper bound on either surface dimension, applied to a compositor-supplied
/// configure size. Far beyond any real display (8K is 7680 wide), it just keeps a
/// bogus or hostile size from blowing up the buffer-size arithmetic.
const MAX_DIMENSION: u32 = 16384;

/// First object id in Wayland's server-allocated range. Client-created ids stay
/// below this; the free list only ever recycles client ids.
const SERVER_ID_BASE: u32 = 0xff00_0000;

/// How long a document sits unsaved before the autosave writes it. The clock
/// restarts on every edit, so this is time since the typing stopped, not time since
/// it started: a save lands in the pause between sentences rather than mid-word.
/// Short enough that "did that save?" never comes up, and long enough that a fast
/// typist's pauses do not each cost a write.
const AUTOSAVE_IDLE: Duration = Duration::from_secs(2);

/// A compositor scale of 1.0, in the fractional-scale protocol's 120ths unit. The
/// scale is unknown until the compositor reports it, so the window opens at unity.
const SCALE_120_UNITY: u32 = 120;

/// The interface's size in device pixels when the user pinned one: `env`, which is
/// `BNKNOTES_FONT_SIZE` for a single launch, over the config's font_size.
fn pinned_font_px(env: Option<&str>, configured: Option<u32>) -> Option<u32> {
    env.and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&px| px > 0)
        .or(configured)
}

/// The device-pixel body font size at compositor scale `scale_120` (120ths). The
/// logical body [`FONT_SIZE`] is scaled by the display, so text keeps its physical
/// size as DPI changes. A `pinned` size is taken as it is. Either is held to
/// [`FONT_SIZE_RANGE`], so no scale or size opens an unusable face.
fn body_font_px(scale_120: u32, pinned: Option<u32>) -> u32 {
    pinned
        .unwrap_or_else(|| Scale::from_120(scale_120).font_px(FONT_SIZE))
        .clamp(*FONT_SIZE_RANGE.start(), *FONT_SIZE_RANGE.end())
}

/// The device-pixel sizes of a note's text where the interface's is `body`. The
/// style's own bounds keep them to a small multiple of a size already in range.
fn note_font_px(style: NoteStyle, body: u32) -> TextSizes {
    let least = *FONT_SIZE_RANGE.start();
    let sizes = style.sizes(body);
    TextSizes {
        body: sizes.body.max(least),
        heading: sizes.heading.max(least),
    }
}

/// Compositor scale tracking and the objects that deliver it.
///
/// Two mechanisms, in priority order. The fractional path is primary: a
/// `wp_fractional_scale_v1` reports `preferred_scale` in 120ths and a `wp_viewport`
/// maps the device-pixel buffer down to the logical window size, so a 1.25 or 1.5
/// display renders pixel-exact. The integer path is the fallback for compositors
/// with no fractional-scale global: each `wl_output`'s `scale` event, the surface's
/// scale being the max over the outputs it spans (`wl_surface.enter`/`leave`), and
/// `wl_surface.set_buffer_scale`. `viewport != 0` means the fractional path is live.
struct Scaling {
    /// Effective scale as 120ths (120 = 1.0); drives the font pixels and buffer size.
    factor_120: u32,
    /// Logical window size (surface-local px) from the last xdg configure. The
    /// device buffer is this scaled up; the viewport (or buffer scale) maps back.
    logical: (u32, u32),
    /// Whether the surface's geometry + viewport/buffer-scale state has been resent
    /// since `factor_120` or `logical` last changed. Cleared on change, set on sync.
    synced: bool,
    fractional_manager: Option<u32>,
    viewporter: Option<u32>,
    /// Per-surface objects the managers mint (0 when unavailable).
    fractional_scale: u32,
    viewport: u32,
    /// Integer fallback: each bound `wl_output`'s scale, and the ids the surface
    /// currently spans. Unused once the fractional path is live.
    outputs: Vec<(u32, i32)>,
    entered: Vec<u32>,
}

impl Scaling {
    fn new(logical: (u32, u32)) -> Self {
        Scaling {
            factor_120: SCALE_120_UNITY,
            logical,
            synced: false,
            fractional_manager: None,
            viewporter: None,
            fractional_scale: 0,
            viewport: 0,
            outputs: Vec::new(),
            entered: Vec::new(),
        }
    }

    /// Whether the fractional path is live (a viewport was created for the surface).
    fn is_fractional(&self) -> bool {
        self.viewport != 0
    }

    /// The integer scale the surface spans: the max scale over the outputs it is
    /// on, at least 1. Used only on the fallback path.
    fn integer_scale(&self) -> i32 {
        self.entered
            .iter()
            .filter_map(|id| self.outputs.iter().find(|(oid, _)| oid == id))
            .map(|(_, scale)| *scale)
            .max()
            .unwrap_or(1)
            .max(1)
    }
}

pub fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    #[cfg(any(test, feature = "dev"))]
    {
        let dev_args: Vec<String> = args.iter().map(|a| a.to_string_lossy().into()).collect();
        if let Some(result) = crate::dev::run(&dev_args) {
            return report(result);
        }
    }
    let result = match Mode::parse(args) {
        Ok(Mode::Run { path, demo_diff }) => run(path, demo_diff),
        Ok(Mode::GpuProbe) => gpu_probe(),
        Err(arg) => {
            eprintln!("bnknotes: unknown argument {arg:?}; {USAGE}");
            return ExitCode::from(2);
        }
    };
    report(result)
}

fn report(result: Result<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bnknotes: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(path: Option<PathBuf>, demo_diff: bool) -> Result<()> {
    let launch_token = take_launch_token();
    let mut state = State::new(path)?;
    state.launch_token = launch_token;
    if demo_diff {
        state.open_demo_diff();
    }
    state.bring_up()
}

/// The activation token a launcher handed the editor, taken out of the environment
/// so that no process the editor starts (a browser for a link, an AI command)
/// inherits it and claims activation it was not given.
fn take_launch_token() -> Option<String> {
    let token = std::env::var("XDG_ACTIVATION_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    // SAFETY: run calls this before anything starts a thread, so nothing reads the
    // environment while it changes.
    unsafe {
        std::env::remove_var("XDG_ACTIVATION_TOKEN");
        std::env::remove_var("DESKTOP_STARTUP_ID");
    }
    token
}

/// Runs the startup negotiation without opening a window, so a successful probe
/// means the GPU path's protocol prerequisites hold.
fn gpu_probe() -> Result<()> {
    State::new(None)?.probe_dmabuf()
}

/// The before and after text of the `--demo-diff` review, crafted so the diff exercises
/// every concept the view draws: unchanged lines carried through (heading, blanks, prose,
/// list items), a changed line with a word inserted, a long changed line that wraps
/// within its band, a wholly removed line (hatched on the right), a wholly added line
/// (hatched on the left), and a one-into-many replacement (a changed pair plus surplus
/// added lines). Kept as two line lists joined by newlines so the alignment reads clearly
/// from the source.
fn demo_diff_texts() -> (String, String) {
    let old = [
        "# Release checklist",
        "",
        "Run the full test suite before tagging.",
        "Update the changlog with the new version and link every entry to its pull \
         request so the release history stays easy to trace later.",
        "Remove this temporary debugging note before you cut the release.",
        "",
        "- Bump the version number",
        "- Tag the commit",
        "",
        "Deploy: build, smoke-test, then ship.",
    ]
    .join("\n");
    let new = [
        "# Release checklist",
        "",
        "Run the full test suite locally and in CI before tagging.",
        "Update the changelog with the new version and link every entry to its pull \
         request so the release history stays easy to trace later.",
        "",
        "- Bump the version number",
        "- Tag the commit",
        "- Push the tag to origin",
        "",
        "Deploy:",
        "1. build the release artifacts",
        "2. smoke-test, then ship",
    ]
    .join("\n");
    (old, new)
}

/// What the pointer is hovering in a pane's tab strip, so the painter can light
/// the right element: a tab body, that tab's close glyph, or the new-tab button.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TabHover {
    Tab {
        pane: usize,
        tab: usize,
        close: bool,
    },
    New {
        pane: usize,
    },
}

/// An in-progress tab drag-to-reorder. Records which pane and which tab (by its
/// current index, which the reorder keeps up to date), the pointer x at press and
/// the grab offset within the tab (so the floating tab stays under the cursor), and
/// whether the pointer has crossed the click threshold yet: a press that never
/// does is a plain tab click, not a drag.
#[derive(Clone, Copy)]
struct TabDrag {
    pane: usize,
    tab: usize,
    grab_x: f32,
    grab_dx: i32,
    moved: bool,
}

/// A picture shown over the whole window: which pane's it is (so its file resolves
/// against that pane's store, the same way the note's own copy of it does), and the
/// destination it was written with, which is what the store keys it by.
#[derive(Clone)]
struct ImageView {
    pane: usize,
    raw: String,
}

/// One AI command offered for a pane: a built-in action by its index, or the
/// free-form custom prompt. Built once by [`State::ai_commands`] and mapped into a
/// menu action or a palette action by whichever surface offers it.
#[derive(Clone, Copy)]
enum AiCommand {
    Run(usize),
    Custom,
}

/// An in-progress vault drag-to-reorder, the rail's answer to [`TabDrag`] and the
/// same shape down the y axis: which chip (by its current index, which the reorder
/// keeps up to date), the pointer y at press, the grab offset within the chip, and
/// whether the press has crossed the threshold into a drag.
///
/// Where it parts from a tab: a tab selects on press and may then be dragged, but a
/// chip only switches vault on release, and only if it never moved. Switching is not
/// a selection, it is saving both panes and rebuilding them around another vault's
/// tabs, and doing that to a chip the user meant to drag would swap the window's
/// contents out from under the drag.
#[derive(Clone, Copy)]
struct VaultDrag {
    vault: usize,
    grab_y: f32,
    grab_dy: i32,
    moved: bool,
}

/// A press on a tree row, which is a click until it travels past the drag
/// threshold and a move of the entry after: the entry, where the press landed,
/// whether it has traveled, and the folder it would land in if let go now.
struct TreeDrag {
    path: PathBuf,
    name: String,
    grab: (f32, f32),
    moved: bool,
    target: Option<PathBuf>,
    /// How a click on the row opens its note: a double-click keeps it.
    opening: Opening,
}

/// The wl_seat globals the compositor announced, and which one is bound. One is
/// bound at a time: the keyboard and pointer belong to the seat that created them,
/// so a second seat whose capabilities lack a keyboard must not release the
/// first seat's. The others wait, in case the bound one goes away.
#[derive(Default)]
struct SeatGlobals {
    bound: Option<u32>,
    /// Seats announced while one was bound, oldest first, as (name, version).
    spare: Vec<(u32, u32)>,
}

/// Most seats kept waiting; a desktop announces one.
const MAX_SPARE_SEATS: usize = 8;

/// What a removed global means for the bound seat.
#[derive(Debug, PartialEq, Eq)]
enum SeatRemoval {
    /// Not the bound seat.
    Other,
    /// The bound seat, with no other to take its place.
    Lost,
    /// The bound seat, and the spare to bind in its place.
    Replaced { name: u32, version: u32 },
}

impl SeatGlobals {
    /// A seat was announced; true when it is to be bound now, because none is.
    fn announced(&mut self, name: u32, version: u32) -> bool {
        if self.bound.is_none() {
            self.bound = Some(name);
            return true;
        }
        if self.spare.len() < MAX_SPARE_SEATS {
            self.spare.push((name, version));
        }
        false
    }

    /// A global went away.
    fn removed(&mut self, name: u32) -> SeatRemoval {
        self.spare.retain(|&(spare, _)| spare != name);
        if self.bound != Some(name) {
            return SeatRemoval::Other;
        }
        self.bound = None;
        if self.spare.is_empty() {
            return SeatRemoval::Lost;
        }
        let (name, version) = self.spare.remove(0);
        self.bound = Some(name);
        SeatRemoval::Replaced { name, version }
    }
}

/// Clicked links waiting for the activation token that lets the browser come to
/// the front, by token object.
#[derive(Default)]
struct LinkTokens {
    waiting: Vec<(u32, String)>,
}

/// Most links waiting for a token at once; past it a link opens without one.
const MAX_LINK_TOKENS: usize = 8;

impl LinkTokens {
    fn is_full(&self) -> bool {
        self.waiting.len() >= MAX_LINK_TOKENS
    }

    /// Hold target until token's done event. Ignored once full: the caller checks
    /// is_full first and opens the link without a token instead.
    fn wait(&mut self, token: u32, target: String) {
        if !self.is_full() {
            self.waiting.push((token, target));
        }
    }

    fn waits_on(&self, token: u32) -> bool {
        self.waiting.iter().any(|(id, _)| *id == token)
    }

    /// The target waiting on token, now that its token arrived.
    fn done(&mut self, token: u32) -> Option<String> {
        let at = self.waiting.iter().position(|(id, _)| *id == token)?;
        Some(self.waiting.remove(at).1)
    }
}

/// The drags the left button can carry, each None while it is not. They all end
/// together, when the button comes up or the pointer goes away with it held.
#[derive(Default)]
struct Drags {
    /// Which splitter: 0 = tree|A edge, 1 = A|B edge.
    splitter: Option<usize>,
    /// Whose scrollbar thumb is held. The grab's offset inside the thumb lives on
    /// that Scrollbar. Focus names the region because the scrollable regions are
    /// exactly the focusable ones: the sidebar and the two content panes.
    scroll: Option<Focus>,
    /// A tab being moved: which pane and tab, and the grab state.
    tab: Option<TabDrag>,
    /// A chip being moved to a new place in the rail.
    vault: Option<VaultDrag>,
    /// A tree row pressed, and maybe being dragged to another folder.
    tree: Option<TreeDrag>,
    /// A slider of the settings panel whose knob is held.
    slider: Option<SliderDrag>,
}

/// What ending the drags leaves to do.
#[derive(Debug, Default, PartialEq, Eq)]
struct DragEnd {
    /// A splitter, slider, tab or chip moved, so the session changed.
    save: bool,
    /// The region whose scrollbar thumb was let go of.
    scrollbar: Option<Focus>,
    /// A tab or chip moved, and settles into its slot.
    settle: bool,
    /// The vault of a chip pressed and released without moving.
    switch_vault: Option<usize>,
    /// The tree row pressed and released without moving, a click on it, and how
    /// it opens.
    tree_click: Option<(PathBuf, Opening)>,
    /// A tree entry let go of over a folder it can move into, and that folder.
    tree_drop: Option<(PathBuf, PathBuf)>,
}

impl Drags {
    /// End every drag, keeping where each got to. released is true when the
    /// button came up and false when the pointer went away with it held: only a
    /// release completes a click, so only then does a chip that never moved
    /// switch vault, a tree row that never moved open, or a dragged one land.
    fn end(&mut self, released: bool) -> DragEnd {
        let mut end = DragEnd {
            save: self.splitter.take().is_some() | self.slider.take().is_some(),
            scrollbar: self.scroll.take(),
            ..DragEnd::default()
        };
        if self.tab.take().is_some_and(|tab| tab.moved) {
            end.save = true;
            end.settle = true;
        }
        if let Some(chip) = self.vault.take() {
            if chip.moved {
                end.save = true;
                end.settle = true;
            } else if released {
                end.switch_vault = Some(chip.vault);
            }
        }
        if let Some(row) = self.tree.take()
            && released
        {
            if !row.moved {
                end.tree_click = Some((row.path, row.opening));
            } else if let Some(dir) = row.target {
                end.tree_drop = Some((row.path, dir));
            }
        }
        end
    }

    /// Whether the button carries anything.
    fn any(&self) -> bool {
        self.splitter.is_some()
            || self.scroll.is_some()
            || self.tab.is_some()
            || self.vault.is_some()
            || self.tree.is_some()
            || self.slider.is_some()
    }

    /// Let go of what names a tab or a row of the vault being left: a held
    /// scrollbar thumb, a carried tab, and a pressed tree row, which would open or
    /// land in the vault that takes its place. A splitter, a slider and a chip belong
    /// to the window, and carry on.
    fn leave_vault(&mut self) {
        self.scroll = None;
        self.tab = None;
        self.tree = None;
    }
}

impl TabHover {
    /// The hovered tab index in pane `g` (its body highlight), if any.
    fn tab_in(self, g: usize) -> Option<usize> {
        match self {
            TabHover::Tab { pane, tab, .. } if pane == g => Some(tab),
            _ => None,
        }
    }

    /// The tab whose close glyph is hovered in pane `g`, if any.
    fn close_in(self, g: usize) -> Option<usize> {
        match self {
            TabHover::Tab {
                pane,
                tab,
                close: true,
            } if pane == g => Some(tab),
            _ => None,
        }
    }
}

/// Protocol objects the editor released or destroyed whose events may still be in
/// flight, each with the opcode of its event that carries an fd. Such an event's fd
/// must be taken off the connection's fd queue, or every later fd-carrying event
/// receives the one before it. An entry leaves on wl_display.delete_id, and the
/// list is capped so a compositor that never confirms a deletion cannot grow it.
#[derive(Default)]
struct RetiredObjects {
    entries: Vec<(u32, u16)>,
}

impl RetiredObjects {
    const MAX: usize = 64;

    fn retire(&mut self, id: u32, fd_event: u16) {
        if self.entries.len() == Self::MAX {
            self.entries.remove(0);
        }
        self.entries.push((id, fd_event));
    }

    /// The compositor confirmed id is gone; it may now name a new object.
    fn deleted(&mut self, id: u32) {
        self.entries.retain(|&(retired, _)| retired != id);
    }

    /// The fd-carrying opcode of id, when id is retired.
    fn fd_event_of(&self, id: u32) -> Option<u16> {
        self.entries
            .iter()
            .find(|&&(retired, _)| retired == id)
            .map(|&(_, fd_event)| fd_event)
    }
}

struct State {
    conn: Connection,
    /// The font opened at every size the styles need (body and heading sizes),
    /// so each line can render at its own size.
    fonts: Fonts,
    /// Mask gamma for glyph coverage, read from the app config at startup and
    /// handed to the shader each frame (see [`crate::config::Config`]). Prose uses
    /// this; code uses [`Self::code_glyph_gamma`], baked per glyph at build time.
    glyph_gamma: f32,
    /// The gentler mask gamma for code glyphs (see [`crate::config::Config`]).
    code_glyph_gamma: f32,
    /// Caret motion settings, read from the app config at startup. When animation is
    /// off the caret snaps cell to cell; otherwise it eases toward its target.
    caret_config: CaretConfig,
    xkb: Xkb,
    /// The two content panes (editor A and B) and the file-tree sidebar, laid
    /// out as adjustable columns below the top bar. Each pane is a stack of open
    /// tabs with one active; `focus` selects which region takes keyboard input; a
    /// click moves focus (and, on a splitter, starts a drag).
    editors: [PaneGroup; 2],
    tree: TreePane,
    /// The vaults in the order the rail stacks their chips: the config's, then a
    /// temporary one for the directory this window was started with when the config
    /// does not name it (rail_vaults). Which one is active is not held here: it is
    /// the file tree's root, so the two can never disagree.
    vaults: Vec<Vault>,
    /// Which vault chip the pointer is over, for the rail's hover lift; `None` when
    /// off every chip.
    hovered_vault: Option<usize>,
    /// The chips' baked icons, keyed by each vault's IconKeys: a crop of a vault
    /// picture, resampled to the chip, tinted and rounded, ready for the renderer to
    /// blit like any other image. Baked by [`Self::sync_icons`].
    icons: ImageStore,
    /// The chip's motion between its resting size and the active vault's.
    chip_motion: ChipMotion,
    /// The chip size the icons in `icons` were baked for, the active vault's. A
    /// display-scale change bakes them again.
    icon_px: ChipPx,
    /// The next baked icon's key. A counter, so a newly pasted icon is a key nothing
    /// has drawn: the damage diff sees a command that changed, and the renderer
    /// uploads a texture it has not got, both of which a stable key would hide.
    icon_seq: u64,
    /// The open context menu, `None` when none is. It floats over the chrome and
    /// takes every press while it is up (see [`crate::menu`]).
    menu: Option<Menu>,
    /// How the notes are set, as the settings panel left it.
    note_style: NoteStyle,
    /// The knobs of the settings panel while it is open. It floats over the panes and
    /// takes every press while it is up.
    settings: Option<Knobs>,
    /// The open AI text-action preview, `None` when none is. While it is up it holds
    /// the keyboard (Enter accepts the diff, Escape discards it) and no editing
    /// reaches the buffer, so the captured selection stays valid until it resolves.
    ai: Option<Preview>,
    /// The worker lanes the storage calls run on, and the wake they and the AI job
    /// signal.
    lanes: Lanes,
    /// The session save in flight and the snapshots waiting behind it.
    sessions: SessionDesk,
    /// The file requests in flight, and the documents held for their saves.
    files: FileDesk,
    /// The picture decodes in flight, and the copies and pastes waiting on them.
    pictures: ImageDesk,
    /// The search query in flight, and the note set it reads.
    searches: SearchDesk,
    /// Where the window's way out stands once its close is taken.
    quit: Quit,
    /// What the loop waits on, rebuilt in place each pass.
    poll: PollSet,
    /// Numbers the chip picture requests, so an answer to one the user has since
    /// overtaken is known.
    state_op: u64,
    /// A chip bake the state lane had no room for, asked again once it answers.
    bake_refused: bool,
    /// Chip bakes sent and not yet answered, at most MAX_BAKES.
    bakes: usize,
    /// What the vault answers of the current pass came to.
    vault_pass: VaultPass,
    /// Whether the primary selection is used (config primary_selection). Off, it is
    /// never bound, so nothing is offered and a middle click has nothing to paste.
    primary_selection: bool,
    /// Whether the file tree lists folders holding no note anywhere beneath them
    /// (config folders_without_notes).
    folders_without_notes: bool,
    /// Whether the context menu offers AI transforms over a selection (config `ai`).
    ai_enabled: bool,
    /// The command-line backend the AI actions run through (config `ai provider`).
    ai_provider: ai::Provider,
    /// The AI jobs whose threads have not ended, waited for at quit.
    ai_jobs: lane::ai::Running,
    /// The open palette, `None` when none is. It floats over the window and takes
    /// every key while it is up (see [`crate::palette`]).
    palette: Option<Palette>,
    /// Counts palette closes, so a paste begun in one palette lands in no other.
    palette_epoch: u64,
    /// The clipboard paste being received, and the keys held behind it.
    pastes: paste::Desk<PasteTarget>,
    /// The modifiers the keyboard state reads: the ones each key was typed with,
    /// and the ones held down now while keys wait behind a paste.
    modifiers: paste::ModifierState,
    /// The question asked before text is let go, while it waits for an answer. It
    /// floats over everything and holds the keyboard and the pointer.
    confirm: Option<Confirm>,
    /// The search palette's answer so far: the hits that have arrived and how far
    /// the scan has come. Reset when a search palette opens or closes.
    search: search::Results,
    /// The vault the window was rooted at before the active one, so the palette can
    /// offer going back first. Set by [`Self::switch_vault`] and so within this run
    /// only: a "where I just was" that outlived the session would be answering a
    /// question nobody asked.
    last_vault: Option<PathBuf>,
    /// The notes shown before and after the one on screen, within this run.
    history: History,
    /// The commands the palette ran last, kept across runs in the session.
    recent: RecentCommands,
    /// The launch's choice of vault while the paths it rests on resolve.
    launch: Launch,
    /// A picture opened over the whole window by a double-click, `None` when none is.
    image_view: Option<ImageView>,
    /// Every vault's remembered settings (the sidebar's folder filter), kept whole
    /// so saving the active vault's choice leaves the other vaults' alone.
    vault_prefs: store::VaultPrefs,
    panes: PaneLayout,
    focus: Focus,
    /// The editor last given focus, so a file opened from the tree (which takes
    /// focus itself) lands in the content pane the user was last editing.
    last_editor: usize,
    /// What the pointer is over in a tab strip (a tab, its close glyph, or the
    /// new-tab button), for the hover highlights; `None` when off every strip.
    hovered_tab: Option<TabHover>,
    /// The header's button under the pointer, if any.
    hovered_header: Option<HeaderPart>,
    /// The pane whose Create note button the pointer is on.
    hovered_create: Option<usize>,
    /// Each pane's horizontal tab-strip scroll, in device pixels, when its tabs
    /// overflow. The wheel drives it while the pointer is over the strip; it is
    /// clamped and nudged to keep the active tab in view each frame (see
    /// [`Self::sync_tab_scroll`]).
    tab_scroll: [i32; 2],
    /// Chains presses on the tab strips, so a double-click on a preview keeps it.
    tab_clicks: ClickChain,
    /// The (active index, tab count) each strip's scroll was last reconciled for,
    /// so a tab switch or an open/close reveals the active tab while free wheeling
    /// leaves the offset alone.
    tab_anchor: [(usize, usize); 2],
    drags: Drags,
    /// The toplevel title last sent, so it is only re-set when it changes.
    title: String,
    /// Where the next title is formatted before the compare, so the check that runs
    /// after every edit costs no allocation on the common path (unchanged).
    title_scratch: String,

    /// Current surface size in device pixels (the buffer size). The logical window
    /// the compositor sees lives in `scaling.logical`; at scale 1.0 the two match.
    width: u32,
    height: u32,
    /// Compositor scale tracking and the objects that deliver it.
    scaling: Scaling,
    /// The interface's font size when the user pinned one, whatever the scale.
    pinned_size: Option<u32>,
    /// Device-pixel font size of the interface (the sidebar, the bars, the panels),
    /// derived from the scale or pinned; [`FONT_SIZE`] at scale 1.0.
    body_size: u32,
    /// Device-pixel font sizes of the notes: [`Self::body_size`] by the text and heading
    /// sizes in the settings.
    note_sizes: TextSizes,

    // Object ids. Globals are Option (discovered via the registry); ids we
    // create default to 0 (never valid) until assigned.
    registry: u32,
    compositor: Option<u32>,
    wm_base: Option<u32>,
    seat: Option<u32>,
    /// The version seat is bound at, which decides whether its keyboard and
    /// pointer can be released.
    seat_version: u32,
    seat_globals: SeatGlobals,
    /// Objects released or destroyed whose events may still be in flight.
    retired: RetiredObjects,
    surface: u32,
    xdg_surface: u32,
    toplevel: u32,
    keyboard: u32,
    pointer: u32,
    /// GPU/dmabuf presentation resources: feedback, backend, swap buffers,
    /// explicit sync, and per-frame presentation counters.
    presentation: GpuPresentation,
    /// The cursor-shape manager (if the compositor offers it) and the shape
    /// device we create for our pointer. The shape varies by what is under the
    /// pointer: a hand over an image's button, the plain arrow over a picture, the
    /// I-beam over text.
    cursor_shape_manager: Option<u32>,
    cursor_shape_device: u32,
    /// xdg_activation_v1, which mints the tokens that let a window come to the
    /// front: the browser's for a clicked link, and this window's own at launch.
    activation: Option<u32>,
    /// The token the launcher handed this window, until the window uses it.
    launch_token: Option<String>,
    link_tokens: LinkTokens,
    /// The most recent pointer `enter` serial (cursor-shape requests need it) and
    /// the shape currently set, so motion only re-requests when the shape changes.
    pointer_serial: u32,
    cursor_shape: u32,

    // Pointer state: latest position in surface-local pixels. Which pane the
    // pointer falls in (and any in-progress drag) is resolved per-pane at use;
    // the per-editor drag/selection transients live on `EditorPane`.
    pointer_x: f32,
    pointer_y: f32,
    /// The blink clock of the window's one caret, the one belonging to whatever
    /// holds the keyboard (caret_owner). Activity (bump_caret) resets it to shown
    /// and restarts the run. The caret only blinks, and only wakes the loop on its
    /// timer, while the window is focused.
    caret: CaretBlink,
    /// Whether the last input that moved the caret came from the pointer. The smear
    /// is a keyboard-navigation affordance, so a pointer-driven move (click, drag)
    /// snaps instead of easing. Set false by any keyboard action and true when the
    /// pointer places the caret; only consulted when the caret's logical offset
    /// actually moved.
    caret_from_pointer: bool,
    /// When the idle autosave is due, `None` when no document has unsaved edits
    /// waiting on it. Pushed back by every edit (see [`Self::poll_autosave`]), so it
    /// comes due once the typing stops.
    autosave_at: Option<Instant>,

    /// Key auto-repeat timers (delay, interval, held key, next deadline).
    key_repeat: KeyRepeat,
    /// The latest input event serial, needed to set a selection.
    last_serial: u32,

    /// The clipboard and the primary selection: the sources we own while holding
    /// them, and the offers a paste reads.
    selections: Selections,
    /// What a key selected, until the primary selection takes it.
    unsettled: Unsettled,

    // Id allocation: a bump counter plus a free list fed by `delete_id`.
    next_id: u32,
    free_ids: Vec<u32>,

    // Loop state.
    pending_sync: Option<u32>,
    /// A compositor-requested size awaiting the next configure ack.
    pending_size: Option<(u32, u32)>,
    configured: bool,
    closed: bool,
    /// The content changed and a frame should be drawn.
    dirty: bool,
    /// Holds the loop off redrawing until the compositor is ready, so input bursts,
    /// key repeat and caret blink coalesce into at most one frame per refresh.
    pacing: Pacing,
    /// When set (the `BNKNOTES_STATS` env var is present), each presented frame
    /// prints its render time and the glyph-cache hit rate to stderr. Plain
    /// instrumentation so an optimization can be measured rather than guessed at.
    stats: bool,
}

/// What the vault answers of one pass of the loop came to, acted on once the pass
/// has taken them all.
#[derive(Default)]
struct VaultPass {
    /// The index changed, so the tree re-flattens.
    stale: bool,
    /// Moves made outside the editor, for the tree to carry its open folders
    /// across. Cleared after each pass and kept for the next.
    moves: Vec<lane::vault::Moved>,
    /// What the file answers did to their documents.
    files: Settled,
    /// The tree's footer status line changed.
    status: bool,
}

/// Say on stderr where the vault at root stopped short, once per walk that does.
fn report_cut(root: &Path, folders: usize, notes: usize, cut: Option<Cut>) {
    let root = root.display();
    match cut {
        Some(Cut::Watches) => eprintln!(
            "bnknotes: inotify watch limit reached, {folders} folders of {root} are watched and the rest are not"
        ),
        Some(Cut::Folders) => eprintln!(
            "bnknotes: {root} has more folders than the index takes, {folders} of them are listed"
        ),
        Some(Cut::Notes) => eprintln!(
            "bnknotes: {root} has more notes than the index takes, {notes} of them are listed"
        ),
        None => {}
    }
}

/// Carry one column's scrollbar forward a frame. A column whose content fits has
/// nothing to point at, so its bar drops out of sight at once rather than fading from
/// a document it no longer describes.
fn tick_scrollbar(bar: &mut Scrollbar, content_height: i32, view_h: i32, now: Instant) {
    if scroll::scrollable(content_height, view_h) {
        bar.tick(now);
    } else {
        bar.hide();
    }
}

/// When the idle autosave is due, given what a loop pass found: `edited` is whether
/// any document changed since the last pass, `pending` whether any still holds
/// unsaved edits it has a file to write them to, and `current` the deadline standing
/// before this pass.
///
/// An edit pushes the window out to `now + AUTOSAVE_IDLE`, so a save lands once the
/// typing stops rather than during it. Nothing pending drops the deadline, which is
/// what an undo back to the saved text does, and what leaves an idle editor with no
/// timer waking the loop. A pass with no edit leaves the deadline alone to run out.
///
/// Pure, so the rules are tested without a window: the timer is the part of an
/// autosave that is easy to get subtly wrong and hard to notice.
fn autosave_deadline(
    edited: bool,
    pending: bool,
    current: Option<Instant>,
    now: Instant,
) -> Option<Instant> {
    if !pending {
        return None;
    }
    if edited {
        return Some(now + AUTOSAVE_IDLE);
    }
    current
}

/// The rail's vaults the window can go to, each with its place in the rail: all but
/// `active`.
fn other_vaults(vaults: &[Vault], active: Option<usize>) -> impl Iterator<Item = (usize, &Vault)> {
    vaults
        .iter()
        .enumerate()
        .filter(move |(i, _)| Some(*i) != active)
}

/// The header's list of vaults to switch to, in the rail's order.
fn vault_choices(vaults: &[Vault], active: Option<usize>) -> Vec<MenuItem> {
    other_vaults(vaults, active)
        .map(|(i, vault)| MenuItem {
            label: vault_name(&vault.path).to_string(),
            action: MenuAction::SwitchVault(i),
        })
        .collect()
}

/// The rail's vaults as palette rows, `active` left out: a row that goes where the
/// window already is would do nothing.
///
/// The vault the window was at before (`last`) comes first, so opening the palette
/// and pressing Enter is "back to where I just was". The rest hold the rail's order,
/// which is the order the chips were dragged into.
fn vault_rows(vaults: &[Vault], active: Option<usize>, last: Option<&Path>) -> Vec<PaletteRow> {
    let mut rows: Vec<(bool, PaletteRow)> = other_vaults(vaults, active)
        .map(|(i, vault)| {
            // A vault's name is the last component of its path, the same name the
            // chip takes its initials from.
            let name = vault.path.file_name().unwrap_or(vault.path.as_os_str());
            (
                Some(vault.path.as_path()) == last,
                PaletteRow {
                    label: format!("vault: {}", name.to_string_lossy()),
                    action: PaletteAction::SwitchVault(i),
                },
            )
        })
        .collect();
    // A stable sort by "was this the last one" leaves the rail's order standing under
    // the one row that jumps it.
    rows.sort_by_key(|(recent, _)| !recent);
    rows.into_iter().map(|(_, row)| row).collect()
}

/// The command a palette row runs, under the name it is remembered by. A search hit
/// is a place in a note, not a command.
fn command_of(action: &PaletteAction, vaults: &[Vault]) -> Option<Command> {
    match action {
        PaletteAction::SwitchVault(i) => vaults.get(*i).map(|v| Command::Vault(v.path.clone())),
        PaletteAction::RunAi(i) => ai::action(*i).map(|a| Command::Ai(a.label.to_string())),
        PaletteAction::AiCustomPrompt => Some(Command::CustomPrompt),
        PaletteAction::OpenMatch { .. } => None,
    }
}

/// Bring the commands used last to the top, newest first. The other rows keep their
/// order below them.
fn recent_first(rows: &mut [PaletteRow], recent: &RecentCommands, vaults: &[Vault]) {
    rows.sort_by_cached_key(|row| {
        command_of(&row.action, vaults).map_or(usize::MAX, |command| recent.rank(&command))
    });
}

/// The region that holds focus at startup: a file argument focuses its editor
/// pane; otherwise the saved focus, guarded so it never points at a hidden region
/// (a saved tree or pane-B focus falls back to editor A when that region is not
/// shown). Pure precedence, split out for testing.
fn initial_focus(
    has_cli_file: bool,
    saved: store::Focus,
    tree_visible: bool,
    second_open: bool,
) -> Focus {
    if has_cli_file {
        return Focus::Editor(0);
    }
    match saved {
        store::Focus::Tree if tree_visible => Focus::Tree,
        store::Focus::PaneB if second_open => Focus::Editor(1),
        store::Focus::Tree | store::Focus::PaneA | store::Focus::PaneB => Focus::Editor(0),
    }
}

impl State {
    fn new(path: Option<PathBuf>) -> Result<Self> {
        let conn = Connection::connect()?;
        // The config and the saved layout are the only user storage the frame
        // thread reads, both before the first frame, and a bad file falls back to
        // the defaults. Every font size the styles use is opened here.
        let config_dir = config::config_dir();
        #[allow(clippy::disallowed_methods, reason = "runs before the first frame")]
        let (config, session) = lane::state::startup(config_dir.as_deref());
        let mut lanes = Lanes::start(config_dir)?;
        let searches = SearchDesk::new(lanes.search_generation());
        // The window opens at scale 1.0 (the compositor reports the real scale
        // after the first configure), so the body size starts at the logical
        // FONT_SIZE unless the user pinned one.
        let env_size = std::env::var("BNKNOTES_FONT_SIZE").ok();
        let pinned_size = pinned_font_px(env_size.as_deref(), config.font_size);
        let body_size = body_font_px(SCALE_120_UNITY, pinned_size);
        let note_style = session.note_style;
        let note_sizes = note_font_px(note_style, body_size);
        let (selection, unmet) = FontSelection::resolve(&config.fonts, config.line_height_scale)?;
        for role in unmet {
            eprintln!("bnknotes: {role}");
        }
        let fonts = Fonts::open(selection, &font_sizes(body_size, note_sizes))?;

        // The vault is chosen from the paths as written. A path argument opens the
        // window with no vault until its own thread says what the path is, and
        // each answer moves the window where it leads.
        let arg = path.as_deref().map(config::absolute);
        let launch = Launch::new(
            arg.as_deref(),
            &session,
            &config.vaults,
            launch_dir(std::env::current_dir(), std::env::var_os("HOME")),
            Instant::now(),
        );
        let root = match launch.choice() {
            launch::Choice::Root(root, _) => Some(root),
            launch::Choice::Opening | launch::Choice::Nothing => None,
        };
        for vault in &config.vaults {
            lanes.resolve(
                lane::resolve::Subject::Vault(vault.path.clone()),
                vault.path.clone(),
            );
        }
        if let Some(arg) = arg {
            lanes.resolve(lane::resolve::Subject::Arg, arg);
        }
        // The rail as it was last left, plus a temporary vault for a root the config
        // does not name, so the rail shows where the window actually is.
        let vaults = rail_vaults(config.vaults, &session.rail, root.as_deref());

        // Tabs and expanded folders travel with the vault, not the window: restore
        // the resolved vault's own layout, defaulting to a first-run one (no tabs,
        // nothing expanded) for a vault seen for the first time. With no vault there
        // is no layout, and both panes open empty.
        let layout = root.as_ref().map(|root| {
            session
                .vaults
                .get(root)
                .cloned()
                .unwrap_or_else(|| store::VaultSession::new(root.clone()))
        });
        let panes: [store::PaneGroupSession; 2] =
            layout.as_ref().map(|l| l.panes.clone()).unwrap_or_default();

        let editor_a = restore_group(&panes[0].tabs, panes[0].active as usize, root.as_deref(), 0);
        let editor_b = restore_group(&panes[1].tabs, panes[1].active as usize, root.as_deref(), 1);

        let model = layout.map(|layout| {
            let expanded: BTreeSet<PathBuf> = layout.expanded.into_iter().collect();
            tree::Tree::new(
                Index::new(layout.root, Caps::VAULT),
                expanded,
                config.folders_without_notes,
            )
        });
        let tree = TreePane {
            tree: model,
            scroll_y: 0,
            content_height: 0,
            scrollbar: Scrollbar::default(),
            hovered: None,
            selected: None,
            naming: None,
            clicks: ClickChain::new(),
            notice: None,
            moving: None,
        };
        let panes = PaneLayout {
            tree_width: session.tree_width as i32,
            split_ratio: session.split_ratio,
            // With no vault, or one still being opened, the sidebar is where the
            // window says so.
            tree_visible: session.tree_visible || root.is_none(),
            second_open: session.second_open,
        };
        let focus = initial_focus(false, session.focus, panes.tree_visible, panes.second_open);
        // The vault lane walks and watches the vault while the window comes up.
        if let Some(model) = &tree.tree {
            lanes
                .vault()
                .open(model.root(), model.expanded_dirs(), Instant::now());
        }

        let mut state = Self {
            conn,
            fonts,
            glyph_gamma: config.glyph_coverage_gamma,
            code_glyph_gamma: config.code_glyph_coverage_gamma,
            caret_config: config.caret,
            xkb: Xkb::new()?,
            editors: [editor_a, editor_b],
            tree,
            vaults,
            hovered_vault: None,
            icons: ImageStore::new(None),
            chip_motion: ChipMotion::default(),
            icon_px: ChipPx::default(),
            icon_seq: 0,
            menu: None,
            note_style,
            settings: None,
            ai: None,
            lanes,
            sessions: SessionDesk::default(),
            files: FileDesk::default(),
            pictures: ImageDesk::default(),
            searches,
            quit: Quit::Running,
            poll: PollSet::new(),
            state_op: 0,
            bake_refused: false,
            bakes: 0,
            vault_pass: VaultPass::default(),
            primary_selection: config.primary_selection,
            folders_without_notes: config.folders_without_notes,
            ai_enabled: config.ai.enabled,
            ai_provider: config.ai.provider,
            ai_jobs: lane::ai::Running::default(),
            palette: None,
            palette_epoch: 0,
            pastes: paste::Desk::default(),
            modifiers: paste::ModifierState::default(),
            confirm: None,
            search: search::Results::default(),
            last_vault: None,
            history: History::default(),
            recent: session.recent,
            launch,
            image_view: None,
            vault_prefs: session.vaults,
            panes,
            focus,
            last_editor: match focus {
                Focus::Editor(i) => i,
                Focus::Tree => 0,
            },
            hovered_tab: None,
            hovered_header: None,
            hovered_create: None,
            tab_scroll: [0, 0],
            tab_clicks: ClickChain::new(),
            tab_anchor: [(0, 0); 2],
            drags: Drags::default(),
            title: String::new(),
            title_scratch: String::new(),
            width: session.window.0,
            height: session.window.1,
            scaling: Scaling::new(session.window),
            pinned_size,
            body_size,
            note_sizes,
            registry: 0,
            compositor: None,
            wm_base: None,
            seat: None,
            seat_version: 0,
            seat_globals: SeatGlobals::default(),
            retired: RetiredObjects::default(),
            surface: 0,
            xdg_surface: 0,
            toplevel: 0,
            keyboard: 0,
            pointer: 0,
            presentation: GpuPresentation::new(),
            cursor_shape_manager: None,
            activation: None,
            launch_token: None,
            link_tokens: LinkTokens::default(),
            cursor_shape_device: 0,
            pointer_serial: 0,
            cursor_shape: 0,
            pointer_x: 0.0,
            pointer_y: 0.0,
            caret: CaretBlink::new(),
            autosave_at: None,
            caret_from_pointer: false,
            key_repeat: KeyRepeat::new(),
            last_serial: 0,
            selections: Selections::new(),
            unsettled: Unsettled::default(),
            next_id: 2, // 1 is wl_display
            free_ids: Vec::new(),
            pending_sync: None,
            pending_size: None,
            configured: false,
            closed: false,
            dirty: true,
            pacing: Pacing::default(),
            stats: std::env::var_os("BNKNOTES_STATS").is_some(),
        };
        state.style_panes();
        Ok(state)
    }

    fn alloc_id(&mut self) -> u32 {
        self.free_ids.pop().unwrap_or_else(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        })
    }

    /// The editor pane that currently takes keyboard input. Falls back to editor
    /// 0 when the tree holds focus, a harmless default since the edit paths that
    /// call this only run while an editor is focused.
    fn active_editor(&self) -> usize {
        match self.focus {
            Focus::Editor(i) => i,
            Focus::Tree => 0,
        }
    }

    /// The column rectangle for editor `i` at the current window size, or an
    /// empty rect when that pane is hidden (only editor 1 can be).
    fn editor_rect(&self, i: usize) -> Rect {
        self.columns().editors[i].unwrap_or(Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        })
    }

    /// Which vault in the rail the file tree is rooted at, None when no vault is open.
    /// rail_vaults gives every root a chip, an unnamed one as a temporary vault, so
    /// with a vault open this resolves; the rail's marker still checks.
    fn active_vault(&self) -> Option<usize> {
        let root = self.tree.root()?;
        self.vaults.iter().position(|v| v.path == root)
    }

    /// The current column layout for this window size, below the header and the top
    /// bar. A diff review solos its pane (see [`Self::diff_solo`]), hiding the other
    /// pane so the two diff columns get its width.
    fn columns(&self) -> Columns {
        self.panes.columns(
            self.width as i32,
            self.height as i32,
            self.header_h(),
            self.top_bar_h(),
            self.scale(),
            self.diff_solo(),
        )
    }

    /// The pane a diff review has taken over, if one is open, so the layout hides
    /// everything else while it is up. The first pane showing a diff wins (only one is
    /// the norm); a normal document layout returns once the review is accepted or
    /// rejected.
    fn diff_solo(&self) -> Option<usize> {
        (0..self.editors.len()).find(|&i| self.editors[i].active_is_diff())
    }

    /// The header's device-pixel height at the current body size and scale.
    fn header_h(&self) -> i32 {
        header::height(self.fonts.ui_metrics(self.body_size), self.scale())
    }

    /// The top bar's device-pixel height at the current body size and scale.
    fn top_bar_h(&self) -> i32 {
        top_bar_height(self.fonts.ui_metrics(self.body_size), self.scale())
    }

    /// Reconcile each pane's tab-strip scroll with the current column layout: clamp
    /// it into range, and when the active tab or the tab count has changed since the
    /// last frame, slide it just far enough to bring the active tab into view. Free
    /// wheeling leaves the anchor unchanged, so the strip stays where the user
    /// parked it until they switch or open a tab.
    fn sync_tab_scroll(&mut self, cols: &Columns) {
        let scale = self.scale();
        for g in 0..self.editors.len() {
            let Some(strip) = cols.tab_strips[g] else {
                self.tab_scroll[g] = 0;
                self.tab_anchor[g] = (0, 0);
                continue;
            };
            let count = self.editors[g].tab_count();
            let active = self.editors[g].active_index();
            let tabs: Vec<_> = self.editors[g].tab_views().collect();
            let layout = crate::paint::tab_layout(strip, &tabs, scale);
            if self.tab_anchor[g] != (active, count) {
                // The run is variable-width, so the active tab's slot is the sum of
                // the widths before it, not `active * width`.
                let (start, size) = layout.tab_span(&tabs, active);
                self.tab_scroll[g] = scroll::reveal(
                    self.tab_scroll[g],
                    start,
                    size,
                    layout.avail,
                    layout.content,
                    0,
                );
                self.tab_anchor[g] = (active, count);
            }
            self.tab_scroll[g] = scroll::clamp(self.tab_scroll[g], layout.content, layout.avail);
        }
    }

    /// The current display scale, derived from the compositor's reported factor.
    fn scale(&self) -> Scale {
        Scale::from_120(self.scaling.factor_120)
    }

    /// A logical (surface-local) length in device pixels at the current scale.
    fn to_device(&self, logical: u32) -> u32 {
        self.scale().px(logical as i32).max(0) as u32
    }

    /// The logical window size scaled to the device buffer size, clamped so a bogus
    /// configure cannot blow up the buffer arithmetic.
    fn device_size(&self, logical_w: u32, logical_h: u32) -> (u32, u32) {
        (
            self.to_device(logical_w).clamp(1, MAX_DIMENSION),
            self.to_device(logical_h).clamp(1, MAX_DIMENSION),
        )
    }

    /// Adopt a new compositor scale (in 120ths): reopen the fonts at the size it
    /// calls for, re-derive the device buffer size from the logical window, and
    /// mark the surface state unsynced so the next frame resends it. A no-op if the
    /// scale is unchanged.
    fn set_scale_120(&mut self, factor_120: u32) {
        let factor_120 = factor_120.max(1);
        if factor_120 == self.scaling.factor_120 {
            return;
        }
        self.scaling.factor_120 = factor_120;
        self.scaling.synced = false; // geometry + viewport/buffer-scale must be resent
        self.apply_font_size(body_font_px(factor_120, self.pinned_size));
        let (lw, lh) = self.scaling.logical;
        let (dw, dh) = self.device_size(lw, lh);
        self.resize_to(dw, dh);
        // Force the next frame even if the device size happened to land the same, so
        // the resent scale state (and rescaled glyphs) reach the screen.
        self.dirty = true;
    }

    /// Reopen the fonts for an interface at device-pixel `size` and notes at their size
    /// beside it, then set both panes by them. When the fonts do not open, the working
    /// ones stay, so a DPI change never blanks the window.
    fn apply_font_size(&mut self, size: u32) {
        let note_sizes = note_font_px(self.note_style, size);
        if (size, note_sizes) != (self.body_size, self.note_sizes)
            && let Ok(fonts) = Fonts::open(
                self.fonts.selection().clone(),
                &font_sizes(size, note_sizes),
            )
        {
            self.fonts = fonts;
            self.body_size = size;
            self.note_sizes = note_sizes;
        }
        self.style_panes();
    }

    /// Hand both panes the display scale and the notes' size and padding, so their
    /// cached layouts invalidate and re-measure.
    fn style_panes(&mut self) {
        let scale = self.scale();
        for group in &mut self.editors {
            group.set_scale(scale, self.note_sizes);
            group.set_padding(self.note_style.padding as i32);
        }
    }

    /// Take hold of `slider` with a press at window x `px`.
    fn hold_slider(&mut self, slider: Slider, px: f32) {
        if let Some(knobs) = &self.settings {
            self.drags.slider = Some(self.settings_layout().hold(slider, knobs, px));
            self.drag_slider_to(px);
        }
    }

    /// Move the held knob to window x `px` and set the notes by the stop nearest it.
    fn drag_slider_to(&mut self, px: f32) {
        let layout = self.settings_layout();
        let Some(drag) = &mut self.drags.slider else {
            return;
        };
        drag.follow(&layout, px);
        let (slider, value) = drag.value();
        if self.note_style.set(slider, value) {
            self.apply_font_size(self.body_size);
        }
        self.dirty = true;
    }

    /// Where the settings panel is on screen this frame, under the button that opens it.
    fn settings_layout(&self) -> SettingsLayout {
        let scale = self.scale();
        let at = HeaderLayout::new(&self.columns(), scale).settings_at();
        SettingsLayout::new(&BarCtx::new(&self.fonts, scale, self.body_size), at)
    }

    /// Close the settings panel if it is open, reporting whether it was. A slider still
    /// held stays where it got to.
    fn close_settings(&mut self) -> bool {
        let was_open = self.settings.take().is_some();
        if self.drags.slider.take().is_some() {
            self.save_session();
        }
        self.dirty |= was_open;
        was_open
    }

    /// On the integer-scale fallback, recompute the surface scale as the max over
    /// the outputs it currently spans and adopt it. A no-op on the fractional path.
    fn refresh_integer_scale(&mut self) {
        if self.scaling.is_fractional() {
            return;
        }
        let factor_120 = self.scaling.integer_scale() as u32 * 120;
        self.set_scale_120(factor_120);
    }

    /// Bring the focused editor's caret on screen: open every section hiding it,
    /// then scroll the minimum to reveal it, repainting if that scrolled.
    ///
    /// Opening comes first because a caret inside a collapsed section has nowhere on
    /// screen to scroll to. Every way a caret arrives at an offset the view did not
    /// pick (an edit, a search hit, a find match, an applied revision) ends here, so
    /// this is where the "the caret is never on a line a fold hides" invariant is
    /// restored. Select-all is the one arrival that opens folds without scrolling.
    fn reveal_active_caret(&mut self) {
        let i = self.active_editor();
        let rect = self.editor_rect(i);
        self.editors[i].open_folds_at_cursor(&self.fonts, rect);
        if self.editors[i].scroll_caret_into_view(&self.fonts, rect) {
            // A keyboard scroll is a scroll: show the bar moving, the way the wheel does.
            self.flash_scrollbar(Focus::Editor(i));
        }
    }

    fn bring_up(&mut self) -> Result<()> {
        // Discover and bind globals.
        self.registry = self.alloc_id();
        self.conn.request(
            protocol::WL_DISPLAY,
            wl_display::GET_REGISTRY,
            &[Arg::NewId(self.registry)],
        );
        self.roundtrip()?;

        let compositor = self
            .compositor
            .ok_or_else(|| Error::msg("compositor lacks wl_compositor v4+"))?;
        let wm_base = self
            .wm_base
            .ok_or_else(|| Error::msg("compositor has no xdg_wm_base"))?;
        self.seat
            .ok_or_else(|| Error::msg("compositor has no wl_seat"))?;

        // The GPU (Vulkan + dmabuf) is mandatory: negotiate over dmabuf feedback
        // and bring Vulkan up, or exit with a clear message. There is no software
        // fallback. The feedback (device, modifiers) must be committed before
        // init_gpu can allocate, so wait out the burst here first.
        self.request_dmabuf_feedback();
        self.roundtrip()?;
        self.init_gpu()
            .map_err(|e| Error::msg(format!("requires a Vulkan device; none available: {e}")))?;

        // Surface stack: wl_surface -> xdg_surface -> xdg_toplevel.
        self.surface = self.alloc_id();
        self.conn.request(
            compositor,
            wl_compositor::CREATE_SURFACE,
            &[Arg::NewId(self.surface)],
        );
        self.xdg_surface = self.alloc_id();
        self.conn.request(
            wm_base,
            xdg_wm_base::GET_XDG_SURFACE,
            &[Arg::NewId(self.xdg_surface), Arg::Object(self.surface)],
        );
        self.toplevel = self.alloc_id();
        self.conn.request(
            self.xdg_surface,
            xdg_surface::GET_TOPLEVEL,
            &[Arg::NewId(self.toplevel)],
        );
        // The app_id ties the window to bnknotes.desktop, so the compositor can
        // show the right icon and group windows in the taskbar.
        self.conn.request(
            self.toplevel,
            xdg_toplevel::SET_APP_ID,
            &[Arg::Str("bnknotes")],
        );
        self.refresh_title();

        // Fractional scaling: a per-surface fractional-scale object delivers the
        // preferred scale, and a viewport maps the device-pixel buffer onto the
        // logical window size. They come as a pair; without both, the integer
        // fallback (wl_output scale + set_buffer_scale) is used instead.
        if let (Some(fmgr), Some(vp)) = (self.scaling.fractional_manager, self.scaling.viewporter) {
            let fractional = self.alloc_id();
            self.conn.request(
                fmgr,
                wp_fractional_scale_manager_v1::GET_FRACTIONAL_SCALE,
                &[Arg::NewId(fractional), Arg::Object(self.surface)],
            );
            self.scaling.fractional_scale = fractional;
            let viewport = self.alloc_id();
            self.conn.request(
                vp,
                wp_viewporter::GET_VIEWPORT,
                &[Arg::NewId(viewport), Arg::Object(self.surface)],
            );
            self.scaling.viewport = viewport;
        }

        self.bind_selections();

        self.create_buffers()?;
        // With buffers and a surface in place, negotiate explicit sync if the
        // compositor offers it and the GPU path is live; otherwise the bridge
        // stays. Best-effort: any failure leaves the bridge running.
        self.init_explicit_sync();

        // Empty commit to get the initial configure; the first frame is drawn
        // by the loop once `configured` is set.
        self.launch.shown(Instant::now());
        self.conn.request(self.surface, wl_surface::COMMIT, &[]);
        self.run_until(|s| s.configured)?;
        // With the window up, the launcher's token brings it to the front.
        if let (Some(activation), Some(token)) = (self.activation, self.launch_token.take()) {
            self.conn.request(
                activation,
                xdg_activation_v1::ACTIVATE,
                &[Arg::Str(&token), Arg::Object(self.surface)],
            );
        }

        // Name the GPU device under BNKNOTES_STATS, beside the per-frame stats it
        // belongs with. `--gpu-probe` reports the same thing without a window, so a
        // quiet startup costs nothing. The backend is mandatory (bring_up exits above
        // if it is missing), so it is present.
        if self.stats
            && let Some(gpu) = &self.presentation.backend
        {
            eprintln!("bnknotes: renderer: gpu ({})", gpu.name());
        }
        self.run_until(|s| s.closed)?;
        Ok(())
    }

    /// The current layout as a persistable session (see [`crate::store`]). The
    /// active vault's own entry is folded in by [`Self::save_session`] first, so
    /// this only reads what is already remembered.
    fn current_session(&self) -> store::Session {
        let focus = match self.focus {
            Focus::Tree => store::Focus::Tree,
            Focus::Editor(1) => store::Focus::PaneB,
            Focus::Editor(_) => store::Focus::PaneA,
        };
        let session = store::Session {
            // The persisted window is the logical size (scale-free); the device
            // buffer size lives in width/height.
            window: self.scaling.logical,
            tree_width: self.panes.tree_width.max(0) as u32,
            split_ratio: self.panes.split_ratio,
            tree_visible: self.panes.tree_visible,
            second_open: self.panes.second_open,
            focus,
            active_vault: self.tree.root().map(Path::to_path_buf),
            vaults: self.vault_prefs.clone(),
            rail: Vec::new(),
            recent: self.recent.clone(),
            note_style: self.note_style,
        };
        self.launch.session(session, &self.vaults)
    }

    /// Ask the state lane to persist the layout. A write that fails is reported when
    /// its answer comes; a lost layout must never take the editor down. The active
    /// vault's live tabs and expanded folders are folded back into its entry first,
    /// leaving every other vault's alone.
    ///
    /// Only the active vault's entry reaches the file: a save merges into what is
    /// already there (store::merged_session), which is what keeps an instance
    /// on one vault from writing its stale idea of another vault over an instance
    /// live on that one. So a vault's state has to be saved while it is still the
    /// active one, which is why switch_vault saves on the way out. With no
    /// vault open there is no vault entry to fold in, and only the window is saved.
    fn save_session(&mut self) {
        if let Some(tree) = &self.tree.tree {
            self.vault_prefs.set_layout(
                tree.root(),
                tree.expanded_dirs(),
                [self.editors[0].to_session(), self.editors[1].to_session()],
            );
        }
        self.sessions.want(self.current_session());
        self.send_session();
    }

    /// Send the next waiting session snapshot when none is in flight. A lane with no
    /// room leaves it waiting for the next drain.
    fn send_session(&mut self) {
        if let Some(request) = self.sessions.next()
            && let Err(request) = self.lanes.send_state(request)
        {
            self.sessions.refused(request);
        }
    }

    /// Switch the window to configured vault `i`: the file tree re-roots there and
    /// both panes reopen whatever that vault last had open. Each vault's tabs and
    /// expanded folders travel with it, so leaving one and coming back restores what
    /// it was showing, within the session as well as across launches. A click on the
    /// active vault's own chip changes nothing.
    ///
    /// Switching replaces both panes' documents wholesale, so the outgoing vault's
    /// notes are written first, and a document whose text that cannot keep is asked
    /// about before anything is let go.
    pub(super) fn switch_vault(&mut self, i: usize) {
        if let Some(root) = self.vaults.get(i).map(|v| v.path.clone()) {
            self.move_to_vault(root, None);
        }
    }

    /// Switch the window to the vault at root, by a step this way when there is one.
    fn move_to_vault(&mut self, root: PathBuf, way: Option<Way>) {
        if self.confirm.is_some() {
            return;
        }
        self.launch.settle();
        if self.tree.root() == Some(root.as_path()) {
            return;
        }
        let subject = Subject::Switch {
            root: root.clone(),
            way,
        };
        match confirm::save_and_ask(subject, &mut self.editors) {
            Some(confirm) => self.open_confirm(confirm),
            None => self.enter_vault(root, way),
        }
    }

    /// Replace the panes and the tree with those of the vault at root, and show the
    /// note a step this way leads to there.
    fn enter_vault(&mut self, root: PathBuf, way: Option<Way>) {
        self.watch_notes();
        let pane = self.last_editor;
        // A move the launch held gives way to the user's.
        self.launch.drop_held();
        self.rename_steps();
        let leaving = self.tree.root().map(Path::to_path_buf);
        // Where the window is leaving, for the palette to offer coming back to.
        self.last_vault = leaving
            .as_deref()
            .map(|r| self.launch.current(r).to_path_buf());
        // Save the outgoing vault while it is still the active one: a save carries
        // only the active vault's entry. A path that turned out to live elsewhere
        // is not kept under its old name.
        if !leaving.is_some_and(|r| self.launch.renamed(&r)) {
            self.save_session();
        }
        self.open_vault(root.clone(), None, None);
        let left = (self.last_vault.as_deref(), pane);
        let shown = &mut self.editors[..self.panes.shown()];
        if let Some(pane) = self.history.entered(left, &root, way, shown) {
            self.focus_pane(pane);
        }
        self.save_session();
    }

    /// The window is about to leave its root. Steps made there under a path that
    /// turned out to live elsewhere go by the real one from now on.
    fn rename_steps(&mut self) {
        if let Some(at) = self.tree.root() {
            self.history.follow(at, self.launch.current(at));
        }
    }

    /// Look for steps in what the panes show now. A tab being dragged counts where
    /// it is let go.
    fn watch_notes(&mut self) {
        if self.drags.tab.is_none() {
            let shown = &self.editors[..self.panes.shown()];
            self.history
                .watch(self.tree.root(), shown, self.last_editor);
        }
    }

    /// Go back or forward one step. A button carrying something keeps the window as
    /// it is until it is let go.
    pub(super) fn take_step(&mut self, way: Way) {
        if self.drags.any() || self.editors.iter().any(|group| group.dragging()) {
            return;
        }
        self.watch_notes();
        let shown = &mut self.editors[..self.panes.shown()];
        let (root, vaults) = (self.tree.root(), &self.vaults);
        let known = |root: &Path| vaults.iter().any(|v| v.path == root);
        let led = self.history.go(way, root, shown, self.last_editor, known);
        match led {
            Led::Nowhere => {}
            Led::Pane(pane) => {
                self.focus_pane(pane);
                self.save_session();
            }
            Led::Vault(root) => self.move_to_vault(root, Some(way)),
        }
    }

    /// Put the panes and the tree of the vault at root in place of the window's, with
    /// open alone in pane A when given. written is the window's root when that is
    /// another name for the folder at root: its tabs and open folders join root's.
    fn open_vault(&mut self, root: PathBuf, open: Option<PathBuf>, written: Option<&Path>) {
        let mut layout = self
            .vault_prefs
            .get(&root)
            .cloned()
            .unwrap_or_else(|| store::VaultSession::new(root.clone()));
        if let (Some(written), Some(tree)) = (written, &self.tree.tree) {
            for dir in tree.expanded_dirs() {
                if let Some(dir) = tree::renamed_path(&dir, written, &root)
                    && !layout.expanded.contains(&dir)
                {
                    layout.expanded.push(dir);
                }
            }
        }
        let now = Instant::now();
        for (g, pane) in layout.panes.iter().enumerate() {
            // The documents with a save to write stay held until it answers. The new
            // group mints ids past the old one's, so no id names two documents.
            let seed = self.editors[g].next_seed();
            let group = match &open {
                Some(path) if g == 0 => group_on(path, Some(&root), seed),
                _ => restore_group(&pane.tabs, pane.active as usize, Some(&root), seed),
            };
            let old = std::mem::replace(&mut self.editors[g], group);
            match written {
                Some(written) => self.editors[g].carry(old, written, &root),
                None => self.files.leave(old, g),
            }
        }
        // A restored group starts at scale 1.0 and the built-in size and padding.
        self.style_panes();
        self.lanes.vault().open(&root, layout.expanded.clone(), now);
        self.pictures.switched(now);
        self.searches.switched(now);
        // Under its real path the vault is the one the file lane's requests were
        // made for, so none of them is left behind.
        if let Some(written) = written {
            self.files.rename_root(written, &root);
        } else if let Some(edit) = self.files.switched(now) {
            let path = match &edit {
                tree::EntryOp::NewNote(path) | tree::EntryOp::NewFolder(path) => path,
                tree::EntryOp::Rename { from, .. } | tree::EntryOp::Move { from, .. } => from,
            };
            eprintln!(
                "bnknotes: {} is left as it was: the vault changed before the edit went out",
                path.display()
            );
        }
        self.tree.tree = Some(tree::Tree::new(
            Index::new(root, Caps::VAULT),
            layout.expanded.iter().cloned().collect(),
            self.folders_without_notes,
        ));
        self.tree.scroll_y = 0;
        self.tree.selected = None;
        self.tree.hovered = None;
        self.tree.naming = None;
        self.tree.notice = None;
        self.tree.moving = None;
        // Transients that name a tab or a row of the vault being left. A picture
        // opened over the window is one of them: it belongs to a note that is no
        // longer open, and the store it was drawn from goes with the pane.
        self.close_image_view();
        // A search palette open across the switch asks again, of the vault entered.
        if self.palette.as_ref().map(Palette::mode) == Some(Rows::AsGiven) {
            self.refresh_search();
        }
        self.tab_scroll = [0, 0];
        self.tab_anchor = [(0, 0); 2];
        self.drags.leave_vault();
        self.hovered_tab = None;
        if written.is_none() {
            self.focus = Focus::Editor(0);
            self.last_editor = 0;
        }
        // A file opened from the command line shows the sidebar, so its folder is
        // there to browse.
        if open.is_some() {
            self.panes.tree_visible = true;
        }
        self.refresh_title();
        self.dirty = true;
    }

    /// A launch path resolved: re-key the rail, and move the window where the launch
    /// asks.
    fn apply_resolved(&mut self, answer: lane::resolve::Resolved) {
        // The steps in the window's own vault are renamed when the window is, which
        // can be held.
        if let lane::resolve::Subject::Vault(written) = &answer.subject
            && self.tree.root() != Some(written.as_path())
        {
            self.history.follow(written, &answer.facts.real);
        }
        let active = self.tree.root().map(Path::to_path_buf);
        let pending = self.lanes.resolving();
        let outcome = self.launch.resolved(
            &mut self.vaults,
            answer,
            (active.as_deref(), pending),
            Instant::now(),
        );
        self.rail_changed(outcome.rail_moved, outcome.released);
        if let Some(landing) = outcome.land {
            self.land(landing);
        }
        self.dirty = true;
    }

    /// The launch changed the rail: drop the bitmaps released, and when chips left
    /// the rail or moved in it, what names a chip by its place.
    fn rail_changed(&mut self, moved: bool, released: Vec<IconKeys>) {
        for keys in released {
            self.drop_icon_bitmaps(Some(keys));
        }
        if moved {
            self.hovered_vault = None;
            self.drags.vault = None;
            self.close_menu();
            // The vault palette names its rows by their place in the rail.
            if self.palette.as_ref().map(Palette::mode) == Some(Rows::Ranked) {
                self.close_palette();
            }
        }
    }

    /// Move the window where the launch asks. A panel, a quit or an unanswered tree
    /// edit holds the landing, and text at risk is asked about as on a switch. A
    /// move to the window's own vault under its real path is never held.
    fn land(&mut self, landing: launch::Landing) {
        if landing.rename {
            self.land_held();
            return;
        }
        if self.holds_landing() {
            self.launch.hold(landing);
            return;
        }
        let subject = Subject::Switch {
            root: landing.root.clone(),
            way: None,
        };
        match confirm::save_and_ask(subject, &mut self.editors) {
            Some(confirm) => {
                self.launch.ask(landing);
                self.open_confirm(confirm);
            }
            None => self.complete_landing(landing),
        }
    }

    /// Whether a move of the window has to wait: a panel is up, the window is on
    /// its way out, or the tree has a name being typed or an edit on the lane,
    /// which name paths under the root the move would change.
    fn holds_landing(&self) -> bool {
        self.confirm.is_some()
            || !self.quit.is_running()
            || self.tree.naming.is_some()
            || self.tree.moving.is_some()
            || self.files.entry_pending()
    }

    /// Make the move the launch has waiting, once nothing holds it: the one it
    /// held, or the window's own vault taking its real path.
    pub(super) fn land_held(&mut self) {
        if self.holds_landing() {
            return;
        }
        match self.launch.next_landing(self.tree.root(), Instant::now()) {
            Some(landing) if landing.rename => self.complete_landing(landing),
            Some(landing) => self.land(landing),
            None => {}
        }
    }

    fn complete_landing(&mut self, landing: launch::Landing) {
        let written = self
            .tree
            .root()
            .filter(|at| self.launch.renames_own(&landing, Some(at)))
            .map(Path::to_path_buf);
        let launch::Landing { root, open, .. } = landing;
        let leaving = self.tree.root().map(Path::to_path_buf);
        let first = leaving.is_none();
        if leaving.is_some_and(|r| self.launch.keeps(&r)) {
            self.save_session();
        }
        let mut released = Vec::new();
        let moved = self.launch.landed(&mut self.vaults, &root, &mut released);
        self.rail_changed(moved, released);
        let has_file = open.is_some();
        self.rename_steps();
        if written.is_none() {
            self.history.landed();
        }
        self.open_vault(root, open, written.as_deref());
        if first {
            let (sidebar, focus) = self.launch.remembered_layout();
            self.panes.tree_visible = sidebar || has_file;
            self.focus = initial_focus(
                has_file,
                focus,
                self.panes.tree_visible,
                self.panes.second_open,
            );
            if let Focus::Editor(pane) = self.focus {
                self.last_editor = pane;
            }
        }
        self.save_session();
    }

    /// Open the context menu for whatever is at window point `(px, py)`, the
    /// right-click. A spot with nothing to offer (which is most of the window today)
    /// opens no menu, and closes any that was up.
    pub(super) fn open_menu(&mut self, px: f32, py: f32) {
        // Hit-test with any open menu out of the way: a right-click while one is up
        // is aimed at what is under it, not at the menu itself. The settings panel gives
        // way the same.
        self.close_menu();
        self.close_settings();
        let items = self.menu_items_at(px, py);
        if !items.is_empty() {
            self.menu = Some(Menu::new(items, (px as i32, py as i32)));
        }
        self.dirty = true;
    }

    /// Open the header's list of vaults, under the button that names this one.
    pub(super) fn open_vault_choices(&mut self) {
        let items = vault_choices(&self.vaults, self.active_vault());
        let at = HeaderLayout::new(&self.columns(), self.scale()).menu_at();
        if let Some(at) = at.filter(|_| !items.is_empty()) {
            self.menu = Some(Menu::new(items, at));
        }
        self.dirty = true;
    }

    /// What a right-click at (px, py) offers, by what is under it. A spot with no
    /// actions of its own offers nothing, and so opens no menu.
    fn menu_items_at(&mut self, px: f32, py: f32) -> Vec<MenuItem> {
        match self.hit_test(px, py) {
            Hit::Vault(i) => self.vault_menu_items(i),
            Hit::Editor(pane, rect) => {
                let picture = if self.editors[pane].active_is_diff() {
                    None
                } else {
                    self.editors[pane].picture_under_pointer(&self.fonts, rect, px, py)
                };
                match picture {
                    Some(line) => Self::image_menu_items(pane, line),
                    None => self.editor_menu_items(pane),
                }
            }
            Hit::Tab(g, i) | Hit::TabClose(g, i) => {
                Self::tab_menu_items(&self.editors[g], g, i, self.tree.root())
            }
            Hit::Tree(rect) => self.tree_menu_items(rect, py),
            _ => Vec::new(),
        }
    }

    /// What a right-click on the picture whose line starts at `line` in pane `pane`
    /// offers. The picture is the subject, so the text commands stay off.
    fn image_menu_items(pane: usize, line: usize) -> Vec<MenuItem> {
        vec![
            MenuItem {
                label: "Copy image".to_string(),
                action: MenuAction::CopyImage { pane, line },
            },
            MenuItem {
                label: "Copy image path".to_string(),
                action: MenuAction::CopyImagePath { pane, line },
            },
        ]
    }

    /// The menu of tab i in pane g: its pin, and the paths of its file. The relative
    /// path is from the vault's root, so only a file inside the vault has one. A diff
    /// review is transient, so it cannot be pinned and offers nothing.
    fn tab_menu_items(
        group: &PaneGroup,
        g: usize,
        i: usize,
        vault: Option<&Path>,
    ) -> Vec<MenuItem> {
        if group.tab_is_diff(i) {
            return Vec::new();
        }
        let label = if group.is_pinned(i) {
            "Unpin tab"
        } else {
            "Pin tab"
        };
        let mut items = vec![MenuItem {
            label: label.to_string(),
            action: MenuAction::TogglePin { pane: g, tab: i },
        }];
        if let Some(path) = group.tab_path(i) {
            items.push(MenuItem {
                label: "Copy path".to_string(),
                action: MenuAction::CopyPath(path.to_path_buf()),
            });
            if let Some(relative) = vault.and_then(|root| path.strip_prefix(root).ok()) {
                items.push(MenuItem {
                    label: "Copy relative path".to_string(),
                    action: MenuAction::CopyPath(relative.to_path_buf()),
                });
            }
        }
        items
    }

    /// The indices into [`ai::ACTIONS`] offered for pane `i` right now: all of them
    /// when there is a selection, else the ones that do not require one (they fall
    /// back to the caret's paragraph or the whole note). Empty when AI actions are
    /// off. Shared by the context menu and the AI palette so they offer the same set.
    fn available_ai_actions(&self, i: usize) -> Vec<usize> {
        if !self.ai_enabled {
            return Vec::new();
        }
        let has_selection = self.editors[i].text.selection().is_some();
        ai::ACTIONS
            .iter()
            .enumerate()
            .filter(|(_, action)| has_selection || action.scope != ai::Scope::Selection)
            .map(|(idx, _)| idx)
            .collect()
    }

    /// The AI commands offered for pane `i`, as `(label, command)` pairs shared by the
    /// context menu and the command palette so both offer the same set. Each label is
    /// prefixed with the configured provider, so it reads as an AI action and says
    /// which backend runs it. Empty when AI actions are off.
    fn ai_commands(&self, i: usize) -> Vec<(String, AiCommand)> {
        if !self.ai_enabled {
            return Vec::new();
        }
        let provider = self.ai_provider.label();
        let mut commands: Vec<(String, AiCommand)> = self
            .available_ai_actions(i)
            .into_iter()
            .filter_map(|idx| {
                ai::action(idx)
                    .map(|action| (format!("{provider}: {}", action.label), AiCommand::Run(idx)))
            })
            .collect();
        // A free-form prompt is always available: it auto-detects selection or whole
        // note, so it needs neither a selection nor a fixed scope.
        commands.push((format!("{provider}: Custom prompt…"), AiCommand::Custom));
        commands
    }

    /// What a right-click over editor pane `i` offers: the editing commands first,
    /// then the AI commands when they are on. The editing commands do not depend on
    /// the AI feature, so a pane holding a document always has a menu, and a new
    /// editing action is another row here rather than a second pop-up.
    fn editor_menu_items(&self, i: usize) -> Vec<MenuItem> {
        // A pane with no document has nothing to format; only the AI commands (which
        // fall back to the whole note) could apply, so leave the editing rows off.
        let mut items = if self.editors[i].has_tabs() {
            Self::edit_command_items(i)
        } else {
            Vec::new()
        };
        items.extend(
            self.ai_commands(i)
                .into_iter()
                .map(|(label, command)| MenuItem {
                    label,
                    action: match command {
                        AiCommand::Run(idx) => MenuAction::Ai(idx),
                        AiCommand::Custom => MenuAction::AiCustomPrompt,
                    },
                }),
        );
        items
    }

    /// The plain editing commands the editor context menu offers on pane `i`,
    /// independent of the AI feature: formatting the caret's line, or a whole
    /// selection, as a task list or a quote (the menu twins of Ctrl+L and
    /// Ctrl+Shift+Q).
    fn edit_command_items(i: usize) -> Vec<MenuItem> {
        vec![
            MenuItem {
                label: "Toggle task list".to_string(),
                action: MenuAction::ToggleTaskList { pane: i },
            },
            MenuItem {
                label: "Toggle quote".to_string(),
                action: MenuAction::ToggleQuote { pane: i },
            },
        ]
    }

    /// The icon actions a right-click offers on rail vault `i`: a picture for the
    /// chip, and, for a vault the config does not name, the action that makes it
    /// permanent.
    fn vault_menu_items(&self, i: usize) -> Vec<MenuItem> {
        let mut items = Vec::new();
        if self.is_temporary_vault(i) {
            items.push(MenuItem {
                label: "Save as vault".to_string(),
                action: MenuAction::SaveVault(i),
            });
        }
        let has_icon = self.vaults.get(i).is_some_and(|v| v.icon.is_some());
        // Offered only while there is a picture to take, so the item is never one that
        // would do nothing: snip a region with whatever tool puts a picture on the
        // clipboard, then right-click the chip. It names what it will use rather than
        // what it will do: "paste" at a chip that already looks like an icon reads as
        // pasting an icon, and the picture on the clipboard is the part in question.
        if self.clipboard_offers_image() {
            items.push(MenuItem {
                label: "Use image from clipboard".to_string(),
                action: MenuAction::PasteIcon(i),
            });
        }
        if has_icon {
            items.push(MenuItem {
                label: "Clear icon".to_string(),
                action: MenuAction::ClearIcon(i),
            });
        }
        items
    }

    /// Whether rail vault `i` is one the config does not name, the only thing the
    /// menu has an offer for.
    fn is_temporary_vault(&self, i: usize) -> bool {
        self.vaults
            .get(i)
            .is_some_and(|v| v.kind == VaultKind::Temporary)
    }

    /// Open the picture pane `i` has selected over the whole window, the double-click
    /// on it. A line that is no longer a picture (the source changed under the
    /// pointer) opens nothing.
    pub(super) fn open_image_view(&mut self, i: usize) {
        let Some(ls) = self.editors[i].selected_picture() else {
            return;
        };
        let Some(raw) = self.image_path_at(i, ls) else {
            return;
        };
        // A picture still to come has nothing to show yet.
        if self.editors[i].images.get(&raw).is_none() {
            return;
        }
        self.image_view = Some(ImageView { pane: i, raw });
        self.dirty = true;
    }

    /// Put the full-window picture away, reporting whether one was up.
    pub(super) fn close_image_view(&mut self) -> bool {
        let was_open = self.image_view.take().is_some();
        self.dirty |= was_open;
        was_open
    }

    /// Close the menu if one is open, reporting whether there was one. The caller
    /// repaints: the panel has to leave the frame it was drawn into.
    pub(super) fn close_menu(&mut self) -> bool {
        let was_open = self.menu.take().is_some();
        self.dirty |= was_open;
        was_open
    }

    /// Open the command palette over the window, or close an open one: Ctrl+K is the
    /// way in and the way back out. It is the generic command surface: the commands
    /// used last, then the focused pane's other AI actions, then the other vaults to
    /// switch to. A curated set, not one entry per feature.
    pub(super) fn toggle_palette(&mut self) {
        if self.close_palette() {
            return;
        }
        let pane = self.active_editor();
        let mut rows: Vec<PaletteRow> = self
            .ai_commands(pane)
            .into_iter()
            .map(|(label, command)| PaletteRow {
                label,
                action: match command {
                    AiCommand::Run(idx) => PaletteAction::RunAi(idx),
                    AiCommand::Custom => PaletteAction::AiCustomPrompt,
                },
            })
            .collect();
        rows.extend(vault_rows(
            &self.vaults,
            self.active_vault(),
            self.last_vault.as_deref(),
        ));
        recent_first(&mut rows, &self.recent, &self.vaults);
        // A window with nothing to offer opens nothing rather than an empty panel.
        if rows.is_empty() {
            return;
        }
        self.palette = Some(Palette::new("Run a command", Rows::Ranked, rows));
        self.dirty = true;
    }

    /// Open the palette on the active vault's contents, or close an open one:
    /// Ctrl+Shift+F. It opens with no rows, since a search with no query has no
    /// answer. With no vault open there is nothing to search, and it opens nothing.
    pub(super) fn toggle_search(&mut self) {
        if self.close_palette() || self.tree.tree.is_none() {
            return;
        }
        self.search = search::Results::default();
        self.palette = Some(Palette::new("Search this vault", Rows::AsGiven, Vec::new()));
        self.dirty = true;
    }

    /// Ask the search lane again for the search palette's query, after it changed.
    /// The rows empty and fill as the lane's answers arrive; a query too short to
    /// search stops the scan still running and asks nothing.
    pub(super) fn refresh_search(&mut self) {
        let (Some(palette), Some(tree)) = (&mut self.palette, &self.tree.tree) else {
            return;
        };
        let query = palette.query().to_string();
        let lanes = &self.lanes;
        let send = &mut |tag, request| lanes.send_search(tag, request);
        self.search = if query.chars().count() < search::MIN_QUERY {
            self.searches.stop();
            search::Results::default()
        } else {
            // A tab's buffer is what is on screen, so a hit in a note with unsaved
            // edits has to come from the buffer, not from the file those edits have
            // not reached.
            let open: Vec<(PathBuf, String)> = self
                .editors
                .iter()
                .flat_map(|group| group.docs())
                .filter(|doc| doc.text.is_modified())
                .filter_map(|doc| doc.path.clone().map(|p| (p, doc.text.text())))
                .collect();
            self.searches.query(tree.index(), query.clone(), open, send)
        };
        palette.set_rows(Vec::new());
        palette.set_note(self.search.note(&query));
        self.dirty = true;
    }

    /// Take one search answer: its hits join the palette's rows.
    fn apply_search(&mut self, answer: lane::search::Answer) {
        let (Some(palette), Some(root)) = (&mut self.palette, self.tree.root()) else {
            return;
        };
        self.dirty |= self
            .searches
            .answer(answer, &mut self.search, palette, root);
    }

    /// Run the search palette's query again once the vault's first walk has ended,
    /// when it went out while the walk was still reading.
    fn search_after_walk(&mut self) {
        let Some(tree) = &self.tree.tree else {
            return;
        };
        if self.searches.walk_ended(tree.index())
            && self.palette.as_ref().map(Palette::mode) == Some(Rows::AsGiven)
        {
            self.refresh_search();
        }
    }

    /// Close the palette if one is open, reporting whether there was one. Closing
    /// the search palette stops its scan and frees the text the search lane keeps.
    pub(super) fn close_palette(&mut self) -> bool {
        let Some(palette) = self.palette.take() else {
            return false;
        };
        self.palette_epoch += 1;
        if palette.mode() == Rows::AsGiven {
            let lanes = &self.lanes;
            self.searches
                .close(&mut |tag, request| lanes.send_search(tag, request));
            self.search = search::Results::default();
        }
        self.dirty = true;
        true
    }

    /// Run a palette row's action and close the palette behind it. A command is
    /// remembered as one of the last used.
    pub(super) fn run_palette_action(&mut self, action: PaletteAction) {
        self.close_palette();
        if let Some(command) = command_of(&action, &self.vaults) {
            self.recent.used(command);
            self.save_session();
        }
        match action {
            PaletteAction::SwitchVault(i) => self.switch_vault(i),
            PaletteAction::OpenMatch { path, offset } => self.open_match(&path, offset),
            PaletteAction::RunAi(index) => self.start_ai_action(index),
            PaletteAction::AiCustomPrompt => self.open_ai_prompt(),
        }
    }

    /// Open the palette as a single free-form field for a custom AI instruction. The
    /// scope is decided when it runs: the selection if there is one, else the whole
    /// note. Reached from the command palette's "Custom prompt" row and the context
    /// menu's item.
    pub(super) fn open_ai_prompt(&mut self) {
        if !self.ai_enabled {
            return;
        }
        self.close_palette();
        self.palette = Some(Palette::query_input("Describe the change to make"));
        self.dirty = true;
    }

    /// Open `path` and select the match at `offset`, the way the find bar lands on
    /// one: the caret goes there and the view scrolls to show it.
    fn open_match(&mut self, path: &Path, offset: usize) {
        self.history.jumps(self.last_editor);
        self.open_file(path, Opening::Keep);
        let i = self.active_editor();
        // A note that changed under the scan can be shorter than the hit's offset, so
        // the caret clamps into the text. A note still loading takes the place when
        // its text arrives.
        self.editors[i].active_doc_mut().place_cursor(offset);
        self.bump_caret();
        self.reveal_active_caret();
        self.dirty = true;
    }

    /// Run a menu item's action and close the menu behind it.
    pub(super) fn run_menu_action(&mut self, action: MenuAction) {
        self.close_menu();
        match action {
            MenuAction::SwitchVault(i) => self.switch_vault(i),
            MenuAction::SaveVault(i) => self.save_vault(i),
            MenuAction::PasteIcon(i) => self.paste_icon(i),
            MenuAction::ClearIcon(i) => self.clear_icon(i),
            MenuAction::ToggleTaskList { pane } => {
                self.edit_lines_in_pane(pane, TextBuffer::toggle_task_list);
            }
            MenuAction::ToggleQuote { pane } => {
                self.edit_lines_in_pane(pane, TextBuffer::toggle_quote);
            }
            MenuAction::Ai(i) => self.start_ai_action(i),
            MenuAction::AiCustomPrompt => self.open_ai_prompt(),
            MenuAction::TogglePin { pane, tab } => self.toggle_pin_tab(pane, tab),
            MenuAction::CopyPath(path) => self.copy_path(path),
            MenuAction::CopyImage { pane, line } => self.copy_image(pane, line),
            MenuAction::CopyImagePath { pane, line } => self.copy_image_path(pane, line),
            MenuAction::EditEntry(edit) => self.open_tree_field(edit),
        }
    }

    /// Run a line-formatting command from the context menu (a task list or quote
    /// toggle) on the given pane's caret line or selection. Focus the pane first so the
    /// caret revealed after the edit is the one that changed, then run the
    /// after-edit bookkeeping only when the buffer actually moved (an all-blank
    /// selection is a no-op).
    fn edit_lines_in_pane(&mut self, pane: usize, edit: fn(&mut TextBuffer) -> bool) {
        self.focus_pane(pane);
        if edit(&mut self.editors[pane].text) {
            self.after_edit();
        }
    }

    /// Pin or unpin tab `i` of pane `g` and remember it. A pinned tab keeps its
    /// place, wears a pin badge in its close slot, and is guarded against the click
    /// and the Ctrl+W that would otherwise close it.
    pub(super) fn toggle_pin_tab(&mut self, g: usize, i: usize) {
        self.editors[g].toggle_pin(i);
        self.save_session();
        self.dirty = true;
    }

    /// Start built-in AI action `index` on the focused pane.
    fn start_ai_action(&mut self, index: usize) {
        if let Some(action) = ai::action(index) {
            self.start_ai(action.instruction, action.label, action.scope);
        }
    }

    /// Start a free-form AI action from the prompt the user typed. The scope is the
    /// selection when there is one, else the whole note (auto-detected in
    /// [`Self::start_ai`] via [`ai::Scope::Document`]).
    fn start_ai_custom(&mut self, instruction: String) {
        if instruction.trim().is_empty() {
            return;
        }
        self.start_ai(&instruction, "Custom prompt", ai::Scope::Document);
    }

    /// Spawn the configured provider running `instruction` (titled `label`) over the
    /// focused pane's `scope` region, and put up the "thinking" preview. A selection,
    /// when present, always wins as the subject; otherwise the scope's region is used,
    /// and a selection-only action with nothing selected does nothing. Nothing reaches
    /// the buffer here; the answer lands through the diff preview once it arrives, and
    /// a spawn that fails shows the failure in its place.
    fn start_ai(&mut self, instruction: &str, label: &'static str, scope: ai::Scope) {
        let pane = self.active_editor();
        let span = {
            let text = &self.editors[pane].text;
            match text.selection() {
                Some(selection) => selection,
                None => match scope {
                    ai::Scope::Selection => return,
                    ai::Scope::Paragraph => text.paragraph_at(text.cursor()),
                    ai::Scope::Document => (0, text.rope().len()),
                },
            }
        };
        if span.0 >= span.1 {
            return;
        }
        self.keep_shown(pane);
        let original = self.editors[pane].text.rope().byte_slice(span.0..span.1);
        let version = self.editors[pane].text.version();
        // The document the answer applies back to, pinned now so a tab switch while the
        // tool thinks cannot retarget the edit.
        let source = self.editors[pane].id;
        let run = self.ai_provider.run(instruction, &original);
        let spawned = self
            .lanes
            .wake()
            .signal_fd()
            .and_then(|wake| lane::ai::Job::start(run, wake, &self.ai_jobs));
        self.ai = Some(match spawned {
            Ok(job) => Preview::Thinking {
                pane,
                source,
                span,
                version,
                original,
                label,
                job,
            },
            Err(e) => Preview::Failed {
                label,
                message: e.to_string(),
            },
        });
        self.dirty = true;
    }

    /// The shared wake fired, perhaps for a finished (or failed) AI job: when the
    /// running job has its answer, open a diff tab to review it or show the failure. A
    /// wake for anything else leaves the modal untouched.
    fn poll_ai(&mut self) {
        if !matches!(self.ai, Some(Preview::Thinking { .. })) {
            return;
        }
        let Some(Preview::Thinking {
            pane,
            source,
            span,
            version,
            original,
            label,
            mut job,
        }) = self.ai.take()
        else {
            return;
        };
        match job.take_outcome() {
            None => {
                // Still running: put the modal back as it was.
                self.ai = Some(Preview::Thinking {
                    pane,
                    source,
                    span,
                    version,
                    original,
                    label,
                    job,
                });
            }
            Some(lane::ai::Outcome::Revised(revised)) => {
                // The answer is a side-by-side diff in its own tab. Nothing massages
                // it: whatever the tool returned is diffed as-is against the selection.
                let view =
                    crate::pane::DiffView::new(source, span, version, original, revised, label);
                self.editors[pane].open_diff(view);
                self.focus = Focus::Editor(pane);
                self.ai = None;
                self.dirty = true;
            }
            Some(lane::ai::Outcome::Failed(message)) => {
                self.ai = Some(Preview::Failed { label, message });
                self.dirty = true;
            }
        }
    }

    /// Accept the active diff review: splice its revision over the source span as one
    /// undo step, select the result so the change is visible, focus the source, and
    /// close the review tab. A note that changed underneath (a disk reload, or a fresh
    /// edit, while the review was up) fails the version check and is left untouched; a
    /// source whose tab was closed has nowhere to land, so the review just closes.
    pub(super) fn accept_diff(&mut self) {
        let focus = self.active_editor();
        let Some((source, span, version, revised)) = self.editors[focus].active_diff().map(|d| {
            let (s, sp, v, r) = d.apply();
            (s, sp, v, r.to_string())
        }) else {
            return;
        };
        self.dirty = true;
        // Close the review first, so focusing the source next does not fight it for the
        // active tab. The source is found by id afterwards, robust to the index shift.
        self.editors[focus].close_active();
        // Find the source wherever its tab now sits (this pane or the other), apply only
        // if it still matches the version the span was captured at, then focus it.
        for g in 0..self.editors.len() {
            let Some(doc) = self.editors[g].doc_by_id_mut(source) else {
                continue;
            };
            if doc.text.version() == version && doc.text.replace_ranges(&[span], &revised) {
                doc.text.select_range(span.0, span.0 + revised.len());
            }
            self.editors[g].focus_doc(source);
            self.focus = Focus::Editor(g);
            self.bump_caret();
            self.reveal_active_caret();
            break;
        }
    }

    /// Reject the active diff review: close its tab, leaving the source untouched.
    pub(super) fn reject_diff(&mut self) {
        let focus = self.active_editor();
        if self.editors[focus].active_is_diff() {
            self.editors[focus].close_active();
            self.dirty = true;
        }
    }

    /// Open the demonstration diff review (the `--demo-diff` flag): a crafted before and
    /// after that exercises every diff concept in one tab, so the view can be seen and
    /// tuned without running a real AI action. It targets pane A's current document, so
    /// accept (Enter) splices the revision into it and reject (Escape) just closes; the
    /// content is for looking at, not for keeping.
    fn open_demo_diff(&mut self) {
        let (old, new) = demo_diff_texts();
        let source = self.editors[0].id;
        let version = self.editors[0].text.version();
        let view = crate::pane::DiffView::new(source, (0, 0), version, old, new, "Diff demo");
        self.editors[0].open_diff(view);
        self.focus = Focus::Editor(0);
        self.dirty = true;
    }

    /// Dismiss the AI modal (a still-running job, canceled by dropping it, or a shown
    /// failure). Reports whether one was up, for the caller's repaint.
    pub(super) fn close_ai(&mut self) -> bool {
        let was_open = self.ai.take().is_some();
        self.dirty |= was_open;
        was_open
    }

    /// Put the clipboard's picture on vault `i`'s chip, the menu's "Use image from
    /// clipboard".
    ///
    /// The clipboard is the whole interface: any tool that snips a region of the
    /// screen chooses the picture and frames it, which is a better judge of what a
    /// 34px square should show than anything here could be. The chip shows the middle
    /// square of what was pasted, since that is what the snip was aimed at. The state
    /// lane keeps the picture and bakes it; the chip wears its old look until then.
    /// The menu only offers this while the clipboard holds a picture; when it no
    /// longer does, the clipboard changed under the open menu and the chip stays as
    /// it was.
    pub(super) fn paste_icon(&mut self, i: usize) {
        if let Some(chip) = self.vaults.get(i) {
            let vault = chip.path.clone();
            self.begin_paste(PasteTarget::Icon { vault });
        }
    }

    /// Put bytes, a pasted picture, on the chip of the vault at path vault. A vault
    /// left since the paste began gets nothing.
    pub(super) fn set_icon(&mut self, vault: &Path, bytes: Vec<u8>) {
        let Some(i) = self.vaults.iter().position(|v| v.path == vault) else {
            eprintln!("bnknotes: the vault left before its picture arrived");
            return;
        };
        let Some(chip) = self.vaults.get(i) else {
            return;
        };
        self.state_op += 1;
        let op = self.state_op;
        let request = StateRequest::PasteIcon {
            op,
            vault: chip.path.clone(),
            bytes,
            px: self.icon_px,
            stale: chip.icon.as_ref().map(|icon| icon.source.clone()),
        };
        if self.lanes.send_state(request).is_err() {
            eprintln!("bnknotes: could not set the icon: the config folder is busy");
            return;
        }
        if let Some(vault) = self.vaults.get_mut(i) {
            vault.icon_op = op;
        }
    }

    /// Take vault `i`'s picture away, the menu's "Clear icon": the chip goes back to
    /// the color and letters it had before at once, and the state lane deletes the
    /// picture's file.
    pub(super) fn clear_icon(&mut self, i: usize) {
        let Some(vault) = self.vaults.get_mut(i) else {
            return;
        };
        let Some(source) = vault.icon.as_ref().map(|icon| icon.source.clone()) else {
            return;
        };
        self.state_op += 1;
        // Set whether or not the request is sent: a paste still in flight must not
        // put back a picture the user has cleared since.
        vault.icon_op = self.state_op;
        let keys = vault.icon_keys.take();
        vault.set_icon(None);
        let request = StateRequest::ClearIcon {
            vault: vault.path.clone(),
            source,
        };
        self.drop_icon_bitmaps(keys);
        if self.lanes.send_state(request).is_err() {
            eprintln!("bnknotes: could not delete the icon's picture: the config folder is busy");
        }
        self.save_session();
        self.dirty = true;
    }

    /// Ask for whatever chip icons are missing, and for all of them again when the
    /// chip size changed. Runs once per frame build and allocates nothing in the
    /// steady state.
    fn sync_icons(&mut self, px: ChipPx) {
        if px.side == 0 {
            return;
        }
        if self.icon_px != px {
            // The chips changed size, so every baked picture is the wrong one: drop
            // the keys and let the loop below ask for them again at the new size.
            self.icon_px = px;
            let stale: Vec<Option<IconKeys>> =
                self.vaults.iter_mut().map(|v| v.icon_keys.take()).collect();
            for keys in stale {
                self.drop_icon_bitmaps(keys);
            }
        }
        for i in 0..self.vaults.len() {
            // The rest are asked for as the bakes in flight answer.
            if self.bake_refused || self.bakes >= lane::state::MAX_BAKES {
                return;
            }
            let Some(vault) = self.vaults.get(i) else {
                continue;
            };
            let Some((icon, epoch)) = vault.bake_wanted(px) else {
                continue;
            };
            let request = StateRequest::BakeIcon {
                vault: vault.path.clone(),
                icon: icon.clone(),
                px,
                epoch,
            };
            if self.lanes.send_state(request).is_err() {
                self.bake_refused = true;
                return;
            }
            self.bakes += 1;
            if let Some(vault) = self.vaults.get_mut(i) {
                vault.bake_sent(epoch, px);
            }
        }
    }

    /// Put baked on chip `i`, under keys nothing has drawn.
    fn wear_icon(&mut self, i: usize, baked: Baked) {
        let keys = IconKeys {
            rest: self.next_icon_key(),
            hover: self.next_icon_key(),
        };
        self.icons.insert(keys.rest.clone(), baked.rest);
        self.icons.insert(keys.hover.clone(), baked.hover);
        if let Some(vault) = self.vaults.get_mut(i) {
            vault.icon_keys = Some(keys);
        }
    }

    fn vault_index(&self, root: &Path) -> Option<usize> {
        self.vaults.iter().position(|v| v.path == root)
    }

    /// A key nothing has drawn under, for a bitmap about to be baked. A counter, so a
    /// picture that replaced another is a key the damage diff and the renderer both
    /// see as new, which a name derived from the vault would hide.
    fn next_icon_key(&mut self) -> String {
        self.icon_seq += 1;
        format!("vault-icon-{}", self.icon_seq)
    }

    /// Drop the bitmaps `keys` names, once nothing draws them.
    fn drop_icon_bitmaps(&mut self, keys: Option<IconKeys>) {
        let Some(keys) = keys else {
            return;
        };
        self.icons.remove(&keys.rest);
        self.icons.remove(&keys.hover);
    }

    /// Save temporary vault `i` into the config file, the rail menu's one item: its
    /// chip stops being an outline and it is in the rail at every launch from here.
    ///
    /// The chip keeps its place and its color, since a temporary vault already sits
    /// where the config will name it, last. It stays a ring until the state lane
    /// confirms the write: a config that cannot be written leaves the vault temporary
    /// and says so, rather than showing a saved chip the next launch would not have.
    pub(super) fn save_vault(&mut self, i: usize) {
        if !self.is_temporary_vault(i) {
            return;
        }
        let Some(vault) = self.vaults.get(i).map(|v| v.path.clone()) else {
            return;
        };
        if self
            .lanes
            .send_state(StateRequest::AddVault { vault })
            .is_err()
        {
            eprintln!("bnknotes: could not save vault: the config folder is busy");
        }
    }

    /// Apply the answers the lanes have ready, within the pass's bounds, then send
    /// a session snapshot the state lane had no room for.
    fn drain_lanes(&mut self) {
        self.lanes.wake().drain();
        let mut pass = Pass::default();
        while let Some(answer) = self.lanes.next_answer(&mut pass) {
            match answer {
                lane::Answer::State(answer) => self.apply_state(answer),
                lane::Answer::Vault(event) => self.apply_vault(event),
                lane::Answer::File(lane::file::Answer::PictureWritten {
                    op,
                    doc,
                    replaces,
                    image,
                    result,
                }) => {
                    self.picture_written(op, doc, replaces, image, result);
                }
                lane::Answer::File(lane::file::Answer::EntryDone { op, result }) => {
                    self.entry_done(op, result);
                }
                lane::Answer::File(lane::file::Answer::LinkOpened { result }) => {
                    if let Err(e) = result {
                        eprintln!("bnknotes: {e}");
                    }
                }
                lane::Answer::File(answer) => {
                    let shown = self.panes.shown();
                    let settled = self.files.answer(answer, &mut self.editors, shown);
                    self.vault_pass.files.merge(settled);
                }
                lane::Answer::Image(answer) => self.apply_image(answer),
                lane::Answer::Search(answer) => self.apply_search(answer),
                lane::Answer::Resolved(answer) => self.apply_resolved(answer),
            }
        }
        self.finish_vault_pass();
        if self.bake_refused {
            self.bake_refused = false;
            self.dirty = true;
        }
        self.send_session();
    }

    /// Take one image lane answer: a picture for a note, a copy's file for the
    /// clipboard, or a paste's decode before its write.
    fn apply_image(&mut self, answer: lane::image::Answer) {
        use lane::image::Answer;
        match answer {
            Answer::Decoded {
                store,
                key,
                epoch,
                ticket,
                result,
            } => {
                if self
                    .pictures
                    .decoded(store, &key, epoch, ticket, result, &mut self.editors)
                {
                    self.dirty = true;
                }
            }
            Answer::BytesDecoded { op, result } => self.picture_decoded(op, result),
            Answer::Bytes { op, result } => self.picture_bytes(op, result),
            Answer::RealPath { op, result } => self.picture_path(op, result),
        }
    }

    /// Take one vault answer: listings merge into the index, tabs ask to follow what
    /// moved outside the editor, and open files in a touched folder ask to be
    /// compared with the disk.
    fn apply_vault(&mut self, event: lane::vault::Event) {
        use lane::vault::Event;
        let status = self.tree.status();
        let pass = &mut self.vault_pass;
        if let Some(tree) = &mut self.tree.tree {
            let before = tree.index().progress();
            pass.stale |= tree.index_mut().apply(&event);
            if let Event::Walked {
                folders,
                notes,
                cut,
                ..
            } = event
                && before != (Progress::Complete { cut })
            {
                report_cut(tree.root(), folders, notes, cut);
            }
        }
        // The footer's status line comes and goes without a row changing.
        pass.status |= self.tree.status() != status;
        match event {
            Event::Moves(moves) => {
                for group in &mut self.editors {
                    group.want_follows(&moves);
                }
                self.files.want_follows(&moves);
                for lane::vault::Moved { from, to } in &moves {
                    self.history.follow(from, to);
                }
                pass.moves.extend(moves);
            }
            Event::Touched(dirs) => {
                for group in &mut self.editors {
                    group.want_checks_in(&dirs);
                }
                self.searches.touched(&dirs);
            }
            Event::TouchedAll => {
                for group in &mut self.editors {
                    group.want_checks();
                }
                self.searches.touched_all();
            }
            Event::Walked { .. } => self.search_after_walk(),
            Event::Folders(_) | Event::Gone(_) | Event::Abandoned => {}
        }
    }

    /// Act on the vault and file answers this pass took: re-flatten the tree once,
    /// watch the folders of tabs that moved, and save the session when tabs or
    /// open folders moved.
    fn finish_vault_pass(&mut self) {
        let pass = &mut self.vault_pass;
        let (stale, files, status) = (
            std::mem::take(&mut pass.stale),
            std::mem::take(&mut pass.files),
            std::mem::take(&mut pass.status),
        );
        let mut moves = std::mem::take(&mut pass.moves);
        let (followed, changed) = (files.moved, files.changed || files.returned);
        if files.at_risk {
            self.ask_again();
        }
        let mut rows_changed = false;
        if stale {
            let hovering = self.tree.hovered.is_some();
            rows_changed = entries::apply_moves(&mut self.tree, &mut self.files, &moves);
            if rows_changed && hovering {
                // The rows shifted under a pointer resting on the tree.
                self.update_tree_hover();
                self.update_cursor_shape();
            }
        }
        if followed {
            // Tabs that moved watch their new folders.
            self.sync_watches();
        }
        if followed || changed {
            self.refresh_title();
        }
        // The session holds the tabs' paths and the open folders.
        if followed || files.returned || files.relisted || !moves.is_empty() {
            self.save_session();
        }
        if followed || changed || rows_changed || status {
            self.dirty = true;
        }
        moves.clear();
        self.vault_pass.moves = moves;
    }

    /// Ask the vault lane to read a folder just opened in the tree next, when the
    /// index does not hold it yet.
    fn read_opened(&mut self, path: &Path) {
        let Some(tree) = &self.tree.tree else {
            return;
        };
        if tree.is_expanded(path) && tree.index().listing(path).is_none() {
            self.lanes.vault().prioritize(path);
        }
    }

    fn apply_state(&mut self, answer: lane::state::Answer) {
        use lane::state::Answer;
        match answer {
            Answer::SessionSaved { seq, result } => {
                self.sessions.saved(seq);
                if let Err(e) = result {
                    eprintln!("bnknotes: could not save layout: {e}");
                }
            }
            Answer::VaultAdded { vault, result, .. } => match result {
                Ok(()) => {
                    if let Some(i) = self.vault_index(&vault)
                        && let Some(chip) = self.vaults.get_mut(i)
                    {
                        chip.kind = VaultKind::Saved;
                        // Now that it is a chip the rail keeps, where it sits is
                        // worth remembering.
                        self.save_session();
                        self.dirty = true;
                    }
                }
                Err(e) => eprintln!("bnknotes: could not save vault: {e}"),
            },
            Answer::IconPasted {
                op,
                vault,
                px,
                result,
            } => {
                // A later paste or clear decides the picture.
                let Some(i) = self.vault_index(&vault) else {
                    return;
                };
                if self.vaults.get(i).is_none_or(|v| v.icon_op != op) {
                    return;
                }
                match result {
                    Ok((icon, baked)) => {
                        let stale = self.vaults.get_mut(i).and_then(|v| {
                            let keys = v.icon_keys.take();
                            v.set_icon(Some(icon));
                            keys
                        });
                        self.drop_icon_bitmaps(stale);
                        if px == self.icon_px {
                            self.wear_icon(i, baked);
                        }
                        self.save_session();
                        self.dirty = true;
                    }
                    Err(e) => eprintln!("bnknotes: could not set the icon: {e}"),
                }
            }
            Answer::IconCleared { vault, result } => {
                if let Err(e) = result {
                    eprintln!(
                        "bnknotes: could not delete the picture for {}: {e}",
                        vault.display()
                    );
                }
            }
            Answer::IconBaked {
                vault,
                px,
                epoch,
                result,
            } => {
                self.bakes = self.bakes.saturating_sub(1);
                // Whatever this answer was, a chip still without bitmaps asks again.
                self.dirty = true;
                let now = self.icon_px;
                let Some(i) = self.vault_index(&vault) else {
                    return;
                };
                if !self
                    .vaults
                    .get_mut(i)
                    .is_some_and(|v| v.bake_landed(epoch, px, now))
                {
                    return;
                }
                match result {
                    Ok(baked) => self.wear_icon(i, baked),
                    // The picture is gone or no longer decodes: the chip keeps its
                    // color, and the icon goes rather than being asked for again.
                    Err(_) => {
                        if let Some(chip) = self.vaults.get_mut(i) {
                            chip.set_icon(None);
                        }
                    }
                }
            }
        }
    }

    fn roundtrip(&mut self) -> Result<()> {
        let callback = self.alloc_id();
        self.conn.request(
            protocol::WL_DISPLAY,
            wl_display::SYNC,
            &[Arg::NewId(callback)],
        );
        self.pending_sync = Some(callback);
        self.run_until(|s| s.pending_sync.is_none())
    }

    /// Drain buffered events, service key repeats, draw a frame if one is due,
    /// then wait for more (waking at the next repeat deadline).
    fn run_until(&mut self, done: impl Fn(&State) -> bool) -> Result<()> {
        loop {
            // The draw is judged by when the socket was last read. Handling the events
            // can take long (a reflow), and a frame callback that arrives meanwhile is
            // read on the next pass, not overdue.
            let turn = Instant::now();
            while let Some(msg) = self.conn.next_message()? {
                self.handle(msg)?;
            }
            self.pump_paste(Instant::now())?;
            self.fire_repeats()?;
            self.offer_settled();
            self.fire_autoscroll();
            self.fire_caret_blink();
            self.fire_caret_anim();
            self.fire_chrome_anim();
            // After the events this pass carried are in the buffers: an edit among
            // them pushes the idle window back, and the pass the window runs out on
            // writes. Both cost a version compare per open tab when nothing is
            // pending, which is the idle case.
            let now = Instant::now();
            self.keep_edited_previews();
            self.watch_notes();
            if self.quit.is_running() {
                self.poll_autosave(now);
                self.fire_autosave(now);
            }
            // A landing held behind a tree edit goes once the edit has answered.
            self.land_held();
            self.lanes.vault().check_held(now);
            let lanes = &mut self.lanes;
            let moved = self.files.check_held(now, &mut self.editors, &mut |vault| {
                lanes.look_file(now, vault)
            });
            if moved {
                self.pictures.file_lane_moved();
            }
            self.pictures
                .check_held(now, &mut self.editors, &mut |vault| {
                    lanes.look_image(now, vault)
                });
            if self
                .searches
                .check_held(now, &mut |vault| lanes.look_search(now, vault))
            {
                self.refresh_search();
            }
            let lanes = &self.lanes;
            self.searches
                .pump(&mut |tag, request| lanes.send_search(tag, request));
            self.pump_files(now);
            self.step_quit(now);
            // Pace to the compositor's clock, so a burst of edits or held keys
            // between refreshes collapses into a single repaint.
            if self.configured && self.dirty && self.pacing.may_draw(turn) && self.render_frame()? {
                self.dirty = false;
            }
            // After layout, which is where a note looks up its pictures.
            self.pump_images(now);
            if done(self) {
                return Ok(());
            }
            // Keep the file watches aligned with the open tabs (cheap when
            // unchanged), then wait on the compositor socket and the lanes' wake.
            self.sync_watches();
            self.conn.flush()?;
            let timeout = self.next_wake(turn);
            self.wait_for_events(timeout)?;
        }
    }

    /// Align the set of watched directories with the open tabs and the documents
    /// held for their saves. The steady state (no tab opened or closed since last
    /// time) allocates nothing.
    fn sync_watches(&mut self) {
        let (editors, files) = (&self.editors, &self.files);
        self.lanes.vault().watch_files(|| files.watched(editors));
    }

    /// Wait for the compositor socket or the file watcher to become ready, up to
    /// `timeout` (or indefinitely when `None`). A socket wake pulls the pending
    /// bytes; a watcher wake re-checks the open files against disk. A pure timeout
    /// returns so the caller can service its timers.
    fn wait_for_events(&mut self, timeout: Option<Duration>) -> Result<()> {
        let conn_fd = self.conn.fd();
        self.poll.clear();
        // While requests wait for room, the socket having room wakes the loop too,
        // and they go out as it does.
        let socket = if self.conn.has_pending_output() {
            self.poll.add_writable(conn_fd)
        } else {
            self.poll.add(conn_fd)
        };
        let wake = self.poll.add(self.lanes.wake().fd());
        // The paste being received wakes the loop as its bytes arrive; the pass
        // reads them.
        if let Some(fd) = self.pastes.fd() {
            self.poll.add(fd);
        }
        self.poll.wait(timeout)?;
        if self.poll.writable(socket) {
            self.conn.flush()?;
        }
        if self.poll.readable(socket) {
            self.pull_socket()?;
        }
        if self.poll.readable(wake) {
            self.drain_lanes();
            self.poll_ai();
        }
        Ok(())
    }

    /// Read whatever the compositor has queued. Called only when poll reports the
    /// socket readable, so the recv returns at once; a zero-length read means the
    /// compositor closed the connection.
    fn pull_socket(&mut self) -> Result<()> {
        if let Fill::Bytes(0) = self.conn.fill(Some(Duration::from_millis(1)))? {
            return Err(Error::msg("compositor closed the connection"));
        }
        Ok(())
    }

    /// Compose the whole window's display list: the vault rail, the file tree, then
    /// each visible editor pane built into its column, then the splitter bars.
    /// Refreshes each pane's layout and clamps its scroll first, so the list matches
    /// the current column sizes. Left to right, so an editor's background covers any
    /// overhanging filename; splitters last so they cover the inter-column gaps.
    fn build_frame_list(&mut self) -> Rc<DisplayList> {
        let cols = self.columns();
        self.sync_tab_scroll(&cols);
        // Bake any chip picture the rail is about to ask for.
        self.sync_icons(crate::paint::rail_icon_px(cols.rail_chips, self.scale()));
        let now = Instant::now();
        let active_vault = self.active_vault();
        self.chip_motion.tick(&mut self.vaults, active_vault, now);
        // Whatever took or gave back the keyboard since the last frame gets its caret
        // before anything draws one.
        self.caret.follow(self.caret_owner(), now);
        // The frame before this one is the best estimate of this one's size, so the
        // whole window composes into a single allocation that stops growing after the
        // first few frames.
        let mut list: DisplayList = Vec::with_capacity(self.presentation.present_list.len());
        push_rail(
            &mut list,
            &BarCtx::new(&self.fonts, self.scale(), self.body_size),
            cols.rail,
            cols.rail_chips,
            &RailView {
                vaults: &self.vaults,
                hovered: self.hovered_vault,
                // A press that never crossed the threshold is a click, not a drag, so
                // it lifts nothing.
                drag: self.drags.vault.filter(|d| d.moved).map(|d| RailDragView {
                    vault: d.vault,
                    top: (self.pointer_y - d.grab_dy as f32).round() as i32,
                }),
            },
        );
        let mut tree_field_drawn = false;
        if let Some(rect) = cols.tree
            && self.tree.tree.is_none()
        {
            push_no_vault(
                &mut list,
                &self.fonts,
                rect,
                (self.scale(), self.body_size),
                self.launch.opening(),
            );
        } else if let Some(rect) = cols.tree {
            let (scale, body_size) = (self.scale(), self.body_size);
            let m = tree_metrics(&self.fonts, body_size);
            // Measure before painting, so the tree's scroll clamp and its scrollbar
            // both see the rows this frame actually draws.
            measure_tree(&mut self.tree, rect, m, scale);
            measure_tree_field(&mut self.tree, &self.fonts, rect, body_size, scale);
            let rows_h = self.tree_column(rect).rows.h;
            let tree_h = self.tree.content_height;
            tick_scrollbar(&mut self.tree.scrollbar, tree_h, rows_h, now);
            let marks = TreeMarks {
                caret: self.caret.tone(CaretOwner::TreeField),
                drop: self.tree_drop(),
            };
            tree_field_drawn = push_tree(
                &mut list,
                &self.fonts,
                &self.tree,
                rect,
                scale,
                body_size,
                marks,
            );
        }
        for i in 0..self.editors.len() {
            let Some(rect) = cols.editors[i] else {
                continue;
            };
            // An empty pane (no tabs open) has no content and no caret to paint, but
            // it still has a surface: without one the window shows whatever the last
            // frame left in that column, and the sidebar's long names (which are cut
            // by the pane covering them, not by the sidebar) run on into it.
            if !self.editors[i].has_tabs() {
                list.push(DrawCmd::Fill {
                    rect,
                    color: BACKGROUND,
                });
                continue;
            }
            // A diff review owns its pane's body: the two side-by-side columns with
            // their word highlights, scrolling together, in place of a document. Its
            // scroll lives on the view; the column scrollbar rides the taller side.
            if self.editors[i].active_is_diff() {
                let (scale, sizes) = (self.scale(), self.note_sizes);
                let dc = diff_columns(rect, scale, sizes.body, &self.fonts);
                let Some(dv) = self.editors[i].active_diff_mut() else {
                    continue;
                };
                dv.ensure_layouts(&self.fonts, &dc, scale, sizes);
                dv.scroll_y = scroll::clamp(dv.scroll_y, dv.content_height(), rect.h);
                let content_h = dv.content_height();
                tick_scrollbar(&mut self.editors[i].scrollbar, content_h, rect.h, now);
                let Some(dv) = self.editors[i].active_diff() else {
                    continue;
                };
                push_diff_view(
                    &mut list,
                    &BarCtx::new(&self.fonts, scale, self.body_size),
                    rect,
                    dv,
                    sizes.body,
                    &self.editors[i].scrollbar,
                );
                continue;
            }
            self.editors[i].ensure_layout(&self.fonts, rect);
            if let Some(layout) = self.missing_note(i, rect) {
                let path = self.editors[i].missing_path().unwrap_or(Path::new(""));
                let root = self.tree.root().unwrap_or(Path::new(""));
                let shown = path.strip_prefix(root).unwrap_or(path);
                push_missing_note(
                    &mut list,
                    &self.fonts,
                    &layout,
                    self.body_size,
                    shown.display().to_string(),
                    self.hovered_create == Some(i),
                );
                continue;
            }
            if !self.editors[i].is_ready() {
                let ed = &self.editors[i];
                let corner = ed.body_corner(rect);
                let status = match ed.load_error() {
                    Some(why) => (why, PANE_STATUS_ERROR),
                    None => ("Loading", PANE_STATUS_TEXT),
                };
                push_pane_status(&mut list, &self.fonts, rect, corner, self.body_size, status);
                continue;
            }
            let ch = self.editors[i].content_height;
            self.editors[i].scroll_y = scroll::clamp(self.editors[i].scroll_y, ch, rect.h);
            tick_scrollbar(&mut self.editors[i].scrollbar, ch, rect.h, now);
            // Tick this pane's caret animation and reduce it to a paint rectangle
            // before borrowing the pane immutably for the rest of the frame.
            let caret = self.build_caret(i, rect, now);
            let ed = &self.editors[i];
            // Owned so it outlives the `FindPaint` that borrows it for this frame.
            let tick_tops = ed.find_tick_tops();
            // The table add-row/add-column strip under the pointer, when it hovers
            // this pane and no drag is in flight, recomputed each frame so it never
            // goes stale after a scroll or edit.
            let (px, py) = (self.pointer_x, self.pointer_y);
            let over = px >= rect.x as f32
                && px < (rect.x + rect.w) as f32
                && py >= rect.y as f32
                && py < (rect.y + rect.h) as f32;
            let hovering =
                over && !ed.dragging() && self.drags.splitter.is_none() && self.settings.is_none();
            let table_hover = if hovering {
                ed.layout_cache.as_ref().and_then(|l| {
                    l.table_button_at(&self.fonts, ed.text.rope(), px, ed.content_y(py))
                })
            } else {
                None
            };
            // The fold chevron under the pointer, recomputed the same way, so it
            // cannot go stale after a scroll or an edit moved the heading.
            let fold_hover = hovering
                .then(|| {
                    ed.layout_cache.as_ref().and_then(|l| {
                        let at = (px, ed.content_y(py));
                        l.fold_at(&self.fonts, at, self.note_sizes.body, l.left() - rect.x)
                    })
                })
                .flatten();
            let params = PaintParams {
                view: rect,
                scale: self.scale(),
                body_size: self.note_sizes.body,
                scroll_y: ed.scroll_y,
                content_height: ed.content_height,
                scrollbar: &ed.scrollbar,
                selection: ed.text.selection(),
                caret,
                find: build_find_paint(
                    &ed.find,
                    &tick_tops,
                    self.caret.tone(CaretOwner::Find(i)),
                    self.body_size,
                ),
                table_hover,
                fold_hover,
                diff: None,
            };
            if let Some(layout) = ed.layout_cache.as_ref() {
                build_display_list_into(&mut list, &self.fonts, layout, ed.text.rope(), &params);
            }
            // The disk-conflict banner floats over the pane's top edge, so it goes
            // after the content. Only the active tab's conflict is shown here.
            if let Some(kind) = ed.conflict {
                let banner = conflict_banner_layout(rect, kind, self.body_size, &self.fonts);
                let hover = banner.button_at(self.pointer_x, self.pointer_y);
                push_conflict_banner(&mut list, &self.fonts, &banner, kind, hover, self.body_size);
            }
        }
        // A document caret outside the painted band or under a selected picture,
        // and a name field scrolled out of the tree's rows, park the blink clock, so
        // it does not toggle a caret nobody sees and rebuild identical frames. This
        // is judged after the panes are laid out: before that, a tab that just took
        // focus or a caret that just jumped is measured against the last frame's band
        // and reads as out of view.
        let in_view = match self.caret_owner() {
            Some(CaretOwner::Editor(_)) => self.drawable_caret_anim().is_some(),
            Some(CaretOwner::TreeField) => tree_field_drawn,
            Some(CaretOwner::Find(_) | CaretOwner::Palette) => true,
            None => false,
        };
        self.caret.set_in_view(in_view, now);
        let scale = self.scale();
        // The column splitters, kept (Copy) so the top bar can join the panes' top
        // lines to their dividers.
        let splitter_rects = cols.splitters;
        for (s, left) in cols.splitters.into_iter().zip([TREE_BG, BACKGROUND]) {
            if let Some(s) = s {
                push_splitter(&mut list, s, left, scale);
            }
        }
        // The top bar, a tab strip above each pane, and the header above it and the
        // sidebar. Drawn last, over what scrolled past the columns' tops, and the bar
        // curves the panes' top corners over what they drew.
        let top = self.top_bar_h();
        if top > 0 {
            let bar = cols.bar;
            let views = [
                self.editors[0].tab_views().collect::<Vec<_>>(),
                self.editors[1].tab_views().collect::<Vec<_>>(),
            ];
            let strip = |g: usize| {
                cols.tab_strips[g].map(|rect| TabStrip {
                    rect,
                    tabs: &views[g],
                    active: self.editors[g].active_index(),
                    hovered: self.hovered_tab.and_then(|h| h.tab_in(g)),
                    close_hover: self.hovered_tab.and_then(|h| h.close_in(g)),
                    new_hover: self.hovered_tab == Some(TabHover::New { pane: g }),
                    scroll_x: self.tab_scroll[g],
                    // A tab reorder in progress lifts its tab to follow the pointer,
                    // but only once the press has grown into an actual drag.
                    drag: self.drags.tab.filter(|d| d.pane == g && d.moved).map(|d| {
                        crate::paint::TabDragView {
                            tab: d.tab,
                            left: (self.pointer_x - d.grab_dx as f32).round() as i32,
                        }
                    }),
                })
            };
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            let strips = [strip(0), strip(1)];
            push_top_bar(&mut list, &ctx, bar, strips, splitter_rects);
            let shown = &self.editors[self.last_editor];
            let tab = views[self.last_editor]
                .get(shown.active_index())
                .map(|tab| (tab.label, shown.path.as_deref()));
            let root = self.tree.root();
            let vault = root.map(vault_name);
            // The path names the vault while the sidebar, and the button over it that
            // does, is folded away.
            let unnamed = vault.filter(|_| cols.tree.is_none());
            let header = HeaderView {
                layout: HeaderLayout::new(&cols, scale),
                vault,
                selectable: other_vaults(&self.vaults, active_vault).next().is_some(),
                hovered: if self.settings.is_some() {
                    Some(HeaderPart::Settings)
                } else {
                    self.hovered_header
                },
                note: NotePath::new(tab, root, unnamed),
            };
            push_header(&mut list, &ctx, &header);
        }
        // Why a name or a move was refused floats over the rows below the one it
        // concerns, and may reach past the sidebar over the splitter and into the
        // pane beside it. A dragged entry's name rides over everything.
        if let Some(rect) = cols.tree {
            push_tree_note(
                &mut list,
                &self.fonts,
                &self.tree,
                rect,
                scale,
                self.body_size,
            );
        }
        if let Some(drag) = self.drags.tree.as_ref().filter(|d| d.moved) {
            let pointer = (self.pointer_x, self.pointer_y);
            push_tree_drag_label(
                &mut list,
                &self.fonts,
                &drag.name,
                pointer,
                scale,
                self.body_size,
            );
        }
        // A picture opened over the window covers all of it, chrome included. The
        // store keeps it ahead of the note's other pictures wherever the note is
        // scrolled.
        if let Some(view) = &self.image_view {
            self.editors[view.pane].images.shown(&view.raw);
        }
        if let Some(view) = &self.image_view
            && let Some(size) = self.editors[view.pane].images.dimensions(&view.raw)
        {
            push_image_view(
                &mut list,
                (self.width as i32, self.height as i32),
                size,
                &view.raw,
                scale,
            );
        }
        if let Some(knobs) = &mut self.settings {
            knobs.tick(self.note_style, self.drags.slider.as_ref(), now);
        }
        if let Some(knobs) = &self.settings {
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            let layout = self.settings_layout();
            push_settings(&mut list, &ctx, &layout, self.note_style, knobs);
        }
        // The context menu floats over everything, so it is pushed after everything.
        if let Some(menu) = &self.menu {
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            push_menu(&mut list, &ctx, menu, &self.menu_layout(menu));
        }
        // The palette floats over the menu too: it takes the keyboard, and a menu
        // cannot be open under it (opening one closes any that was up).
        if let Some(palette) = &self.palette {
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            let layout = self.palette_layout(palette);
            push_palette(
                &mut list,
                &ctx,
                palette,
                &layout,
                self.caret.tone(CaretOwner::Palette),
            );
        }
        // The AI modal (still-working or failed) floats over everything and holds the
        // keyboard until dismissed. A successful answer is not here: it opened a diff
        // tab, which the pane loop above already drew.
        if let Some(preview) = &self.ai {
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            push_ai_preview(
                &mut list,
                &ctx,
                preview,
                (self.width as i32, self.height as i32),
            );
        }
        // The confirm is asked over everything else, the AI modal included, and holds
        // the keyboard and the pointer until it is answered.
        if let Some(confirm) = &self.confirm {
            let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
            let window = (self.width as i32, self.height as i32);
            push_confirm(
                &mut list,
                &ctx,
                confirm,
                &self.confirm_layout(confirm),
                window,
            );
        } else {
            let names = self
                .editors
                .iter()
                .flat_map(PaneGroup::docs)
                .chain(self.files.departing())
                .filter(|d| d.saving())
                .map(EditorPane::tab_name);
            if let Some((heading, detail)) = self.quit.notice(names, self.pictures.pasting()) {
                let ctx = BarCtx::new(&self.fonts, scale, self.body_size);
                let window = (self.width as i32, self.height as i32);
                push_quit_notice(&mut list, &ctx, &heading, detail.as_deref(), window);
            }
        }
        Rc::new(list)
    }

    /// Tick pane `i`'s caret animation and reduce it to the rectangle to draw this
    /// frame, or `None` when no caret is drawn. The animation is ticked even when
    /// the caret is hidden (unfocused or blinked off) so it still settles; when the
    /// cursor has scrolled off the painted window it is snapped, so it never resumes
    /// a stale smear on the way back. The returned rectangle is content space; the
    /// painter shifts it by scroll.
    fn build_caret(&mut self, i: usize, rect: Rect, now: Instant) -> Option<CaretPaint> {
        let scale = self.scale();
        let sizes = self.note_sizes;
        let config = self.caret_config;
        let tone = self.caret.tone(CaretOwner::Editor(i));
        let from_pointer = self.caret_from_pointer;
        let fonts = &self.fonts;
        let ed = &mut self.editors[i];
        if !ed.has_tabs() || !ed.is_ready() {
            return None;
        }
        // Off-window: the cursor scrolled outside the painted band. Snap so a later
        // scroll back does not smear from a stale position, and draw nothing.
        if !ed.cursor_in_window() {
            ed.request_caret_snap();
            return None;
        }
        // A selected picture stands in for the caret on it, so no bar is drawn; snap
        // so the caret appears where it moves next rather than easing in from there.
        if ed.selected_picture().is_some() {
            ed.request_caret_snap();
            return None;
        }
        let cursor = ed.text.cursor();
        let (cx, cy, ch) = ed
            .layout_cache
            .as_ref()?
            .caret(fonts, ed.text.rope(), cursor);
        let caret_width = scale.px(CARET_WIDTH);
        let (left, wrap_width) = ed.text_column(rect);
        let frame = CaretFrame {
            target: (cx as f32, cy as f32),
            height: ch as f32,
            width: caret_width,
            cursor,
            from_pointer,
            key: (left, wrap_width, sizes, scale.factor_120()),
        };
        let anim = ed.caret_anim_mut();
        anim.update(frame, &config, now);
        // Hidden this frame (another caret holds the keyboard, an unfocused window, or
        // the blinked-off half): the anim is still ticked above so it settles, but
        // nothing is drawn.
        let tone = tone?;
        let paint_rect = anim.draw_rect();
        // A moving caret is a rounded smear; a settled one (and the whole
        // animation-off path) is the plain bar, drawn as a sharp Fill.
        let radius = if anim.in_flight() {
            caret_width.min(paint_rect.w.min(paint_rect.h) / 2)
        } else {
            0
        };
        Some(CaretPaint {
            rect: paint_rect,
            radius,
            tone,
        })
    }

    /// Where the tree entry being dragged would land if let go now, as the tree
    /// draws it.
    fn tree_drop(&self) -> Option<TreeDrop> {
        let dir = self
            .drags
            .tree
            .as_ref()
            .filter(|d| d.moved)?
            .target
            .as_ref()?;
        if Some(dir.as_path()) == self.tree.root() {
            Some(TreeDrop::Root)
        } else {
            self.tree.index_of(dir).map(TreeDrop::Row)
        }
    }

    /// What holds the keyboard and so draws the window's one caret, or None when the
    /// keyboard goes to something without one (the tree's rows, a diff review, a
    /// picture or the AI panel over the window). The order follows apply_action,
    /// which routes a key to the first of these that is up.
    pub(super) fn caret_owner(&self) -> Option<CaretOwner> {
        if self.ai.is_some() || self.image_view.is_some() {
            return None;
        }
        if let Some(naming) = &self.tree.naming
            && naming.holds_keyboard(self.focus == Focus::Tree)
        {
            // A name the file lane is making takes no edits, so no caret blinks.
            return naming.sent.is_none().then_some(CaretOwner::TreeField);
        }
        if self.palette.is_some() {
            return Some(CaretOwner::Palette);
        }
        let Focus::Editor(i) = self.focus else {
            return None;
        };
        let group = &self.editors[i];
        if !group.has_tabs() || group.active_is_diff() {
            None
        } else if group.find.is_open() {
            Some(CaretOwner::Find(i))
        } else {
            Some(CaretOwner::Editor(i))
        }
    }

    /// The focused document's caret animation when it is drawable this frame: the
    /// window has keyboard focus, the document holds the keyboard, and the cursor
    /// sits in its painted window. This is the caret whose in-flight motion keeps the
    /// loop ticking; nothing else animates the caret. The painted window is the one
    /// the last frame built, so a tab not yet drawn reads as no caret.
    fn drawable_caret_anim(&self) -> Option<&CaretAnim> {
        if !self.caret.window_focused() {
            return None;
        }
        let Some(CaretOwner::Editor(i)) = self.caret_owner() else {
            return None;
        };
        let ed = &self.editors[i];
        (ed.is_ready() && ed.cursor_in_window() && ed.selected_picture().is_none())
            .then(|| ed.caret_anim())
    }

    /// When the loop should next tick the caret while it eases, or `None` when it is
    /// settled or not drawable.
    fn caret_retry_at(&self) -> Option<Instant> {
        self.drawable_caret_anim().and_then(CaretAnim::retry_at)
    }

    /// While the caret eases and no compositor frame is pending, a tick whose integer
    /// rectangle did not change presents nothing and arms no frame callback, so the
    /// loop would sleep mid-motion. When its short retry deadline passes, mark a
    /// repaint so the next iteration ticks it again, until the rectangle moves (back
    /// to callback pacing) or the caret settles.
    fn fire_caret_anim(&mut self) {
        if self.pacing.in_flight() {
            return;
        }
        if self.caret_retry_at().is_some_and(|at| at <= Instant::now()) {
            self.dirty = true;
        }
    }

    /// Every scrollbar in the window: the sidebar's and one per content pane.
    fn scrollbars(&self) -> impl Iterator<Item = &Scrollbar> {
        [&self.tree.scrollbar, &self.editors[0].scrollbar]
            .into_iter()
            .chain([&self.editors[1].scrollbar])
    }

    /// Whether a scrollbar is still fading or growing, a vault chip is between sizes or
    /// a slider's knob is on its way, so the next compositor frame should carry it on.
    fn chrome_animating(&self) -> bool {
        self.chip_motion.animating()
            || self.settings.as_ref().is_some_and(Knobs::animating)
            || self.scrollbars().any(Scrollbar::animating)
    }

    /// When the loop should next tick the scrollbars, the vault chips and the sliders'
    /// knobs: the soonest deadline any of them wants, whether that is the next step of a transition or
    /// the moment a lit bar's hold lapses and it starts fading.
    fn chrome_retry_at(&self) -> Option<Instant> {
        self.scrollbars()
            .filter_map(Scrollbar::retry_at)
            .chain(self.chip_motion.retry_at())
            .chain(self.settings.as_ref().and_then(Knobs::retry_at))
            .min()
    }

    /// The chrome's counterpart to [`Self::fire_caret_anim`]: a step whose quantized
    /// color or size did not change presents nothing and arms no frame callback, so
    /// past the deadline mark a repaint and let the next frame tick it on.
    fn fire_chrome_anim(&mut self) {
        if self.pacing.in_flight() {
            return;
        }
        if self
            .chrome_retry_at()
            .is_some_and(|at| at <= Instant::now())
        {
            self.dirty = true;
        }
    }

    fn handle(&mut self, msg: Message) -> Result<()> {
        let mut r = Reader::new(msg.body());

        if msg.object == protocol::WL_DISPLAY {
            match msg.opcode {
                wl_display::EV_ERROR => return Err(conn::protocol_error(msg.body())),
                wl_display::EV_DELETE_ID => {
                    let id = r.u32()?;
                    // Only recycle ids from the client range. A server-range id
                    // (>= 0xff000000) must never be handed back out as a fresh
                    // object; the server allocates those itself.
                    if id < SERVER_ID_BASE {
                        self.retired.deleted(id);
                        self.free_ids.push(id);
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if msg.object == self.registry && msg.opcode == wl_registry::EV_GLOBAL {
            return self.on_global(&mut r);
        }
        if msg.object == self.registry && msg.opcode == wl_registry::EV_GLOBAL_REMOVE {
            match self.seat_globals.removed(r.u32()?) {
                SeatRemoval::Other => {}
                SeatRemoval::Lost => self.drop_seat(),
                SeatRemoval::Replaced { name, version } => {
                    self.drop_seat();
                    self.bind_seat(name, version);
                }
            }
            return Ok(());
        }

        if Some(msg.object) == self.pending_sync && msg.opcode == wl_callback::EV_DONE {
            self.pending_sync = None;
            return Ok(());
        }

        // The frame callback fired: the compositor is ready for the next frame. The
        // callback is one-shot, and the next frame presented asks for a fresh one.
        if msg.opcode == wl_callback::EV_DONE && self.pacing.done(msg.object) {
            // Keep the animations going: if the caret, a scrollbar or a vault chip is
            // still easing, request the next frame now that the compositor is ready.
            if self.drawable_caret_anim().is_some_and(CaretAnim::in_flight)
                || self.chrome_animating()
            {
                self.dirty = true;
            }
            return Ok(());
        }

        if msg.object == self.xdg_surface && msg.opcode == xdg_surface::EV_CONFIGURE {
            // The frame that commits the matching-size buffer carries the ack.
            self.pacing.configure(r.u32()?);
            if let Some((lw, lh)) = self.pending_size.take() {
                // The configure size is logical (surface-local); the buffer is device
                // pixels. Record the logical size (for the viewport destination) and
                // resize the buffer to the scaled device size.
                self.scaling.logical = (lw, lh);
                self.scaling.synced = false;
                let (dw, dh) = self.device_size(lw, lh);
                self.resize_to(dw, dh);
            }
            self.configured = true;
            self.dirty = true;
            return Ok(());
        }

        // wp_fractional_scale_v1.preferred_scale: the compositor's scale as 120ths.
        // This is the primary scale source; adopting it reopens the fonts and
        // resizes the buffer to exact device resolution.
        if self.scaling.fractional_scale != 0
            && msg.object == self.scaling.fractional_scale
            && msg.opcode == wp_fractional_scale_v1::EV_PREFERRED_SCALE
        {
            let scale_120 = r.u32()?;
            self.set_scale_120(scale_120);
            return Ok(());
        }

        // wl_surface.enter/leave and wl_output.scale drive the integer fallback
        // (used only when the fractional path is absent).
        if msg.object == self.surface
            && (msg.opcode == wl_surface::EV_ENTER || msg.opcode == wl_surface::EV_LEAVE)
        {
            let output = r.u32()?;
            if msg.opcode == wl_surface::EV_ENTER {
                if !self.scaling.entered.contains(&output) {
                    self.scaling.entered.push(output);
                }
            } else {
                self.scaling.entered.retain(|&o| o != output);
            }
            self.refresh_integer_scale();
            return Ok(());
        }
        if msg.opcode == wl_output::EV_SCALE
            && self.scaling.outputs.iter().any(|(id, _)| *id == msg.object)
        {
            let factor = r.u32()? as i32;
            for out in &mut self.scaling.outputs {
                if out.0 == msg.object {
                    out.1 = factor.max(1);
                }
            }
            self.refresh_integer_scale();
            return Ok(());
        }

        if msg.object == self.toplevel {
            match msg.opcode {
                xdg_toplevel::EV_CONFIGURE => {
                    let w = r.u32()?;
                    let h = r.u32()?;
                    let _states = r.array()?;
                    // A zero dimension means the compositor leaves it to us. Clamp
                    // to MAX_DIMENSION so the buffer geometry stays well inside the
                    // buffer-size arithmetic (see `create_buffers`).
                    if w > 0 && h > 0 {
                        self.pending_size = Some((w.min(MAX_DIMENSION), h.min(MAX_DIMENSION)));
                    }
                }
                xdg_toplevel::EV_CLOSE => {
                    return self.take_in_order(Message::new(msg.object, msg.opcode, msg.body()));
                }
                _ => {}
            }
            return Ok(());
        }

        if Some(msg.object) == self.wm_base && msg.opcode == xdg_wm_base::EV_PING {
            let serial = r.u32()?;
            self.conn
                .request(msg.object, xdg_wm_base::PONG, &[Arg::Uint(serial)]);
            return Ok(());
        }

        if Some(msg.object) == self.seat && msg.opcode == wl_seat::EV_CAPABILITIES {
            // A capability can go and come back: a keyboard unplugged, a KVM switch,
            // a Bluetooth device asleep. The compositor makes the old object inert
            // when it goes, so it is released then, and a fresh one is created when
            // it returns.
            let caps = r.u32()?;
            let has_keyboard = caps & wl_seat::CAP_KEYBOARD != 0;
            let has_pointer = caps & wl_seat::CAP_POINTER != 0;
            if !has_keyboard && self.keyboard != 0 {
                self.release_keyboard();
            }
            if !has_pointer && self.pointer != 0 {
                self.release_pointer();
            }
            if has_keyboard && self.keyboard == 0 {
                let keyboard = self.alloc_id();
                self.conn
                    .request(msg.object, wl_seat::GET_KEYBOARD, &[Arg::NewId(keyboard)]);
                self.keyboard = keyboard;
            }
            if has_pointer && self.pointer == 0 {
                let pointer = self.alloc_id();
                self.conn
                    .request(msg.object, wl_seat::GET_POINTER, &[Arg::NewId(pointer)]);
                self.pointer = pointer;
                self.init_cursor_shape();
            }
            return Ok(());
        }

        if let Some(fd_event) = self.retired.fd_event_of(msg.object) {
            if msg.opcode == fd_event {
                drop(self.conn.take_fd());
            }
            return Ok(());
        }

        if self.keyboard != 0 && msg.object == self.keyboard {
            return self.take_keyboard(msg);
        }

        if self.pointer != 0 && msg.object == self.pointer {
            return self.on_pointer(msg.opcode, &mut r);
        }

        if let Some(part) = self.selections.part_of(msg.object) {
            return self.on_selection(part, msg.opcode, &mut r);
        }

        if self.presentation.feedback_id != 0 && msg.object == self.presentation.feedback_id {
            return self.on_dmabuf_feedback(msg.opcode, &mut r);
        }

        if self.link_tokens.waits_on(msg.object) {
            if msg.opcode == xdg_activation_token_v1::EV_DONE {
                let token = r.string()?;
                if let Some(target) = self.link_tokens.done(msg.object) {
                    // The token is short-lived, so the opener starts the moment it
                    // arrives.
                    self.launch_link(target, Some(token.to_string()));
                    self.conn
                        .request(msg.object, xdg_activation_token_v1::DESTROY, &[]);
                }
            }
            return Ok(());
        }

        if msg.opcode == wl_buffer::EV_RELEASE {
            if msg.object == self.presentation.buffers[0] {
                self.presentation.busy[0] = false;
            } else if msg.object == self.presentation.buffers[1] {
                self.presentation.busy[1] = false;
            }
        }
        Ok(())
    }

    fn on_global(&mut self, r: &mut Reader) -> Result<()> {
        let name = r.u32()?;
        let interface = r.string()?;
        let version = r.u32()?;
        match interface {
            protocol::IFACE_COMPOSITOR if version >= protocol::VERSION_COMPOSITOR => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_COMPOSITOR);
                self.compositor = Some(id);
            }
            protocol::IFACE_WM_BASE => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_WM_BASE);
                self.wm_base = Some(id);
            }
            protocol::IFACE_SEAT => {
                if self.seat_globals.announced(name, version) {
                    self.bind_seat(name, version);
                }
            }
            protocol::IFACE_DATA_DEVICE_MANAGER => {
                let id = self.bind_capped(
                    name,
                    interface,
                    version,
                    protocol::VERSION_DATA_DEVICE_MANAGER,
                );
                self.selections[Which::Clipboard]
                    .set_manager(id, version.min(protocol::VERSION_DATA_DEVICE_MANAGER));
            }
            protocol::IFACE_PRIMARY_SELECTION if self.primary_selection => {
                let max = protocol::VERSION_PRIMARY_SELECTION;
                let id = self.bind_capped(name, interface, version, max);
                self.selections[Which::Primary].set_manager(id, version.min(max));
            }
            protocol::IFACE_ACTIVATION => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_ACTIVATION);
                self.activation = Some(id);
            }
            protocol::IFACE_CURSOR_SHAPE_MANAGER => {
                let id = self.bind_capped(
                    name,
                    interface,
                    version,
                    protocol::VERSION_CURSOR_SHAPE_MANAGER,
                );
                self.cursor_shape_manager = Some(id);
            }
            // Only useful at v4+ (the feedback object); an older advertisement
            // is left unbound and the GPU path simply stays unavailable.
            protocol::IFACE_DMABUF if version >= protocol::VERSION_DMABUF => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_DMABUF);
                self.presentation.dmabuf = Some(id);
                self.presentation.dmabuf_version = version.min(protocol::VERSION_DMABUF);
            }
            // The drm_syncobj timeline manager for explicit-sync present: the GPU
            // path waits on and signals timeline points through it, falling back to
            // the dmabuf's implicit fences where a compositor does not offer it.
            protocol::IFACE_DRM_SYNCOBJ => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_DRM_SYNCOBJ);
                self.presentation.syncobj_manager = Some(id);
            }
            // Display scaling. The fractional-scale manager and viewporter are the
            // primary path; each bound wl_output feeds the integer fallback (its
            // scale defaults to 1 until a `scale` event refines it).
            protocol::IFACE_OUTPUT => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_OUTPUT);
                self.scaling.outputs.push((id, 1));
            }
            protocol::IFACE_FRACTIONAL_SCALE_MANAGER => {
                let id = self.bind_capped(
                    name,
                    interface,
                    version,
                    protocol::VERSION_FRACTIONAL_SCALE_MANAGER,
                );
                self.scaling.fractional_manager = Some(id);
            }
            protocol::IFACE_VIEWPORTER => {
                let id = self.bind_capped(name, interface, version, protocol::VERSION_VIEWPORTER);
                self.scaling.viewporter = Some(id);
            }
            _ => {}
        }
        Ok(())
    }

    /// Common bookkeeping after a buffer edit: request a redraw, bring the caret on
    /// screen (which opens any section the edit wrote into), and refresh the title's
    /// modified indicator.
    fn after_edit(&mut self) {
        self.dirty = true;
        self.bump_caret();
        self.reveal_active_caret();
        self.refresh_title();
    }

    /// Bookkeeping after select-all. The caret moves to the end of the note but the
    /// user went nowhere, so the view stays where it is. A section folded over the
    /// end still opens, so the caret is never on a hidden line.
    fn after_select_all(&mut self) {
        self.dirty = true;
        self.bump_caret();
        let i = self.active_editor();
        let rect = self.editor_rect(i);
        self.editors[i].open_folds_at_cursor(&self.fonts, rect);
    }

    /// Save the focused document now, the Ctrl+S. The autosave already writes it
    /// seconds after the typing stops, so this is the "now, and I mean it" (and the
    /// way to force a write while the idle window is still running).
    ///
    /// A buffer with no file (a blank tab) has nowhere to go yet, and this is the
    /// one place a user asked in so many words, so it is the one place that says so.
    fn save(&mut self) {
        let i = self.active_editor();
        self.keep_shown(i);
        let doc = self.editors[i].active_doc_mut();
        if doc.path.is_none() {
            eprintln!("bnknotes: no file to save to; start bnknotes with a path");
        }
        doc.save_on_request();
    }

    /// Ask for every open document with unsaved edits to be written, across both
    /// panes and all their tabs. The idle autosave and the focus leaving call this.
    /// While a panel is open, a note at risk is left to its answer.
    fn save_all(&mut self) {
        confirm::save_all(self.confirm.as_ref(), &mut self.editors);
    }

    /// Send what the documents want of the file lane: their saves, checks, follows
    /// and loads.
    fn pump_files(&mut self, now: Instant) {
        let focused = self.active_editor();
        let lanes = &self.lanes;
        self.files
            .pump(&mut self.editors, focused, now, &mut |tag, request| {
                lanes.send_file(tag, request)
            });
    }

    /// Send the pictures the notes want decoded, the ones on screen first.
    fn pump_images(&mut self, now: Instant) {
        let shown = self.panes.shown();
        let lanes = &self.lanes;
        self.pictures
            .pump(&mut self.editors, shown, now, &mut |tag, request| {
                lanes.send_image(tag, request)
            });
    }

    /// The window was asked to close. The documents are asked to save first; the
    /// window waits for those saves when they keep all the text, and asks
    /// otherwise. A request while a question is up changes nothing.
    fn request_quit(&mut self) {
        if self.confirm.is_some() {
            return;
        }
        let next = self
            .quit
            .close(Instant::now(), &mut self.editors, self.files.departing());
        self.quit_next(next);
    }

    /// Act on what a close, or an answer the quit took, came to.
    fn quit_next(&mut self, next: quit::Next) {
        match next {
            // Input stops while the window waits, and the window says what for.
            quit::Next::Wait => {
                self.end_left_drags(false);
                self.dirty = true;
            }
            quit::Next::Ask(confirm) => self.open_confirm(confirm),
            // What is left goes unwaited for, but for the worker threads, which get
            // the same bounded wait; a running AI job is stopped so its thread
            // removes its files in that time.
            quit::Next::Exit => {
                self.close_ai();
                self.quit.exit(Instant::now());
                self.end_left_drags(false);
                self.dirty = true;
            }
            quit::Next::Stay => {}
        }
    }

    /// Take a pass of the quit wait.
    fn step_quit(&mut self, now: Instant) {
        if self.quit.is_running() {
            return;
        }
        let unwritten = (self.files.saving(&self.editors), self.pictures.pasting());
        let open = self.confirm.as_ref().map(Confirm::subject);
        let workers = self.selections.serving() + self.ai_jobs.count();
        match self
            .quit
            .step(now, unwritten, self.sessions.is_idle(), workers, open)
        {
            quit::Step::Nothing => {}
            quit::Step::Repaint => self.dirty = true,
            // Remember the layout for next launch: column sizes, tree root and open
            // folders, and each pane's file with its caret and scroll. An AI job
            // still running is stopped, so its thread removes its files in time.
            quit::Step::SaveLayout => {
                self.save_session();
                self.close_ai();
                self.dirty = true;
            }
            quit::Step::Exit => self.closed = true,
        }
    }

    /// A note may have come to be at risk: a save found a conflict or failed, or a
    /// pasted picture landed. A panel up for the window's close or a vault switch is
    /// asked again with that note listed, and the wait to quit turns into the panel.
    fn ask_again(&mut self) {
        let open = self.confirm.as_ref().map(Confirm::subject);
        if let Some(confirm) = self.quit.ask(open, &self.editors) {
            self.open_confirm(confirm);
        }
    }

    /// Ask before text is let go. Whatever else floats over the window gives way,
    /// and a drag in progress ends where it is, so nothing acts under the question.
    pub(super) fn open_confirm(&mut self, confirm: Confirm) {
        self.close_menu();
        self.close_settings();
        self.close_palette();
        self.cancel_tree_field();
        self.close_image_view();
        self.end_left_drags(false);
        self.hovered_tab = None;
        self.hovered_create = None;
        self.confirm = Some(confirm);
        self.update_confirm_hover();
        self.update_cursor_shape();
        self.dirty = true;
    }

    /// Carry out the answer to the open question.
    pub(super) fn resolve_confirm(&mut self, choice: Choice) {
        self.answer_confirm(choice);
        // A landing held behind the panel goes now that it is gone.
        self.land_held();
    }

    fn answer_confirm(&mut self, choice: Choice) {
        let Some(confirm) = self.confirm.take() else {
            return;
        };
        self.dirty = true;
        self.update_cursor_shape();
        match (confirm.subject(), choice) {
            (Subject::Quit | Subject::Saving, _) => {
                let next = self
                    .quit
                    .answer(&confirm, choice, Instant::now(), &mut self.editors);
                let stay = matches!(next, quit::Next::Stay);
                self.quit_next(next);
                if !stay {
                    return;
                }
            }
            (Subject::Switch { root, way }, Choice::Discard) => {
                // The text at risk is let go, and every other note leaves with its
                // save. A save already in flight still answers, and one that fails
                // brings its tab back.
                confirm::save_the_rest(&mut self.editors);
                match self.launch.take_asked() {
                    Some(landing) => self.complete_landing(landing),
                    None => self.enter_vault(self.launch.current(root).to_path_buf(), *way),
                }
                return;
            }
            // The launch's move is turned down: the window stays where it is, and
            // the launch moves it no more.
            (Subject::Switch { .. }, _) => self.launch.declined(),
            _ => {}
        }
        let Some(asked) = confirm.items().first() else {
            return;
        };
        let Some(g) = self
            .editors
            .iter()
            .position(|group| group.docs().any(|d| d.id == asked.doc))
        else {
            return;
        };
        match confirm.subject() {
            Subject::Tab => {
                let closing = self.editors[g].answer_close(asked, choice);
                self.settle_close(g, closing);
            }
            // The first document listed comes to the front, where its own banner
            // offers the finer choices.
            _ => {
                if g == 1 && !self.panes.second_open {
                    self.panes.second_open = true;
                    self.save_session();
                }
                self.editors[g].focus_doc(asked.doc);
                self.focus_pane(g);
                let shown = &self.editors[..self.panes.shown()];
                self.history.fronted(self.tree.root(), shown, g);
            }
        }
    }

    /// Act on what closing a tab of pane g came to.
    pub(super) fn settle_close(&mut self, g: usize, closing: Closing) {
        match closing {
            Closing::Closed => self.after_close(g),
            Closing::Departs(doc) => {
                self.files.depart(*doc, g);
                self.after_close(g);
            }
            Closing::Ask(item) => {
                if let Some(confirm) = Confirm::new(Subject::Tab, [item]) {
                    self.open_confirm(confirm);
                }
            }
            Closing::Kept => {}
        }
    }

    /// Keep the tab pane g shows when it is the preview: Ctrl+S asks to keep it, and
    /// an AI answer or a paste lands in it later, after an open from the tree could
    /// have replaced it.
    pub(super) fn keep_shown(&mut self, g: usize) {
        let active = self.editors[g].active_index();
        if self.editors[g].keep(active) {
            self.dirty = true;
            self.save_session();
        }
    }

    /// Keep each pane's preview once it has been edited, so the next open from the
    /// tree leaves it. Called once per loop pass, after the pass's events are in the
    /// buffers.
    fn keep_edited_previews(&mut self) {
        let mut kept = false;
        for group in &mut self.editors {
            kept |= group.keep_edited();
        }
        if kept {
            self.dirty = true;
            self.save_session();
        }
    }

    /// Re-time the idle autosave against what the documents look like now.
    ///
    /// Called once per loop pass, so it watches the buffers rather than the edits:
    /// every mutation reaches it (a keystroke, a paste, a replace-all, a table edit)
    /// without each having to arm the timer itself.
    fn poll_autosave(&mut self, now: Instant) {
        let mut edited = false;
        let mut pending = false;
        for group in &mut self.editors {
            let (changed, unsaved) = group.poll_unsaved();
            edited |= changed;
            pending |= unsaved;
        }
        self.autosave_at = autosave_deadline(edited, pending, self.autosave_at, now);
    }

    /// Ask for the pending documents to be written once the typing has stopped for
    /// AUTOSAVE_IDLE.
    fn fire_autosave(&mut self, now: Instant) {
        if self.autosave_at.is_some_and(|at| now >= at) {
            self.autosave_at = None;
            self.save_all();
        }
    }

    /// Write the focused editor's title into the scratch buffer. Formatting into a
    /// buffer the state keeps means the per-keystroke refresh below compares without
    /// allocating.
    fn write_window_title(&mut self) {
        let pane = &self.editors[self.active_editor()];
        let tabs = pane.has_tabs();
        let name = pane
            .path
            .as_ref()
            .and_then(|p| p.file_name())
            .filter(|_| tabs);
        write_title(
            &mut self.title_scratch,
            tabs && pane.text.is_modified(),
            name,
        );
    }

    /// Send the toplevel title only if it changed, so the modified indicator and
    /// filename stay current without re-setting an identical string each frame.
    /// The title tracks the active pane, its file, and its modified flag, so every
    /// focus change routes through `focus_pane` to call this; the compare then
    /// dedupes the protocol request on the unchanged common path.
    ///
    /// The startup's round trips run the loop, and a note's text can arrive in one
    /// before the toplevel exists; bring_up sends the title once it does.
    fn refresh_title(&mut self) {
        if self.toplevel == 0 {
            return;
        }
        self.write_window_title();
        if self.title_scratch == self.title {
            return;
        }
        self.conn.request(
            self.toplevel,
            xdg_toplevel::SET_TITLE,
            &[Arg::Str(&self.title_scratch)],
        );
        // The two buffers trade places, so the old title becomes next call's scratch
        // and neither is reallocated.
        std::mem::swap(&mut self.title, &mut self.title_scratch);
    }

    /// How long to block for input: the soonest deadline of everything that waits on
    /// time, or None when nothing does. turn is the instant this pass of the loop
    /// judged the draw by.
    fn next_wake(&self, turn: Instant) -> Option<Duration> {
        let now = Instant::now();
        let until = |at: Instant| {
            at.saturating_duration_since(now)
                .max(Duration::from_millis(1))
        };
        // Auto-scroll only ever runs in the focused editor (the one being dragged).
        let ed = &self.editors[self.active_editor()];
        let autoscroll = (ed.autoscroll != 0 && ed.dragging())
            .then_some(ed.autoscroll_at)
            .flatten()
            .map(until);
        let caret = self.caret.wake_at().map(until);
        // A caret still easing needs a follow-up tick, but only when no compositor
        // frame is pending: while a callback is outstanding, the frame-done event
        // paces the animation, so adding a deadline here would just wake early.
        let caret_anim = (!self.pacing.in_flight())
            .then(|| self.caret_retry_at())
            .flatten()
            .map(until);
        // A scrollbar wants the loop back either to step a fade or, once its hold
        // lapses, to start one, and a vault chip to step its size. Same pacing rule as
        // the caret: while a frame callback is outstanding the compositor drives them.
        let chrome = (!self.pacing.in_flight())
            .then(|| self.chrome_retry_at())
            .flatten()
            .map(until);
        // The idle autosave wakes the loop even on an unfocused window: focus leaving
        // is itself a save, but a window left dirty some other way (the pointer
        // dragging text into it, a find-replace as focus goes) must still land.
        let autosave = self.autosave_at.map(until);
        // A frame waiting for a free buffer under explicit sync looks again soon,
        // as long as it still wants drawing.
        let slot = (self.dirty && self.pacing.may_draw(turn))
            .then_some(self.presentation.slot_retry_at)
            .flatten()
            .map(until);
        [
            self.repeat_timeout(),
            autoscroll,
            caret,
            caret_anim,
            chrome,
            autosave,
            slot,
            self.pacing.wake_at(turn).map(until),
            self.lanes.vault_check_at().map(until),
            self.files.check_at().map(until),
            self.pictures.check_at().map(until),
            self.searches.check_at().map(until),
            self.quit.deadline().map(until),
            self.pastes.deadline().map(until),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Bind the just-advertised global at the version we negotiate: the
    /// compositor's advertised `version` capped at `max`, the highest interface
    /// version we support. Allocates the object id, sends the registry bind, and
    /// returns the id for the caller to store. The shared body of every
    /// [`on_global`](Self::on_global) arm.
    /// Bind seat global name, and the devices that drive the selections from it.
    fn bind_seat(&mut self, name: u32, version: u32) {
        let id = self.bind_capped(name, protocol::IFACE_SEAT, version, protocol::VERSION_SEAT);
        self.seat = Some(id);
        self.seat_version = version.min(protocol::VERSION_SEAT);
        self.bind_selections();
    }

    fn bind_capped(&mut self, name: u32, interface: &str, version: u32, max: u32) -> u32 {
        let id = self.alloc_id();
        self.conn.request(
            self.registry,
            wl_registry::BIND,
            &[
                Arg::Uint(name),
                Arg::Bind {
                    interface,
                    version: version.min(max),
                    new_id: id,
                },
            ],
        );
        id
    }
}

/// The toplevel title: the file's name, or the app name for an unnamed buffer, with
/// a leading dot while there are unsaved changes. A name too long for one set_title
/// request is cut at a character boundary.
fn write_title(out: &mut String, modified: bool, name: Option<&OsStr>) {
    use std::fmt::Write as _;
    out.clear();
    if modified {
        out.push_str("• ");
    }
    match name {
        Some(name) => {
            let _ = write!(out, "{} - bnknotes", name.to_string_lossy());
        }
        None => out.push_str("bnknotes"),
    }
    out.truncate(out.floor_char_boundary(wire::MAX_STR_ARG));
}

#[cfg(test)]
mod tests {
    use crate::app::*;
    use crate::platform::protocol::wl_keyboard;

    #[test]
    fn the_title_names_the_file_and_marks_unsaved_changes() {
        let mut title = String::new();
        write_title(&mut title, false, Some(OsStr::new("notes.md")));
        assert_eq!(title, "notes.md - bnknotes");
        write_title(&mut title, true, Some(OsStr::new("notes.md")));
        assert_eq!(title, "• notes.md - bnknotes");
        write_title(&mut title, true, None);
        assert_eq!(title, "• bnknotes");
        write_title(&mut title, false, None);
        assert_eq!(title, "bnknotes");
    }

    #[test]
    fn a_title_too_long_for_one_request_is_cut_at_a_character() {
        let mut title = String::new();
        // Two-byte letters, so the byte limit falls inside one.
        let name = "é".repeat(3000);
        write_title(&mut title, true, Some(OsStr::new(&name)));
        assert!(title.starts_with("• éé"));
        let mut request = Vec::new();
        wire::encode(
            &mut request,
            3,
            xdg_toplevel::SET_TITLE,
            &[Arg::Str(&title)],
        );
        assert!(
            request.len() <= wire::MAX_MESSAGE,
            "a {}-byte request",
            request.len()
        );
    }

    #[test]
    fn a_clicked_link_waits_for_its_own_token() {
        let mut links = LinkTokens::default();
        links.wait(40, "https://a.example/".to_string());
        links.wait(41, "https://b.example/".to_string());
        assert!(links.waits_on(41) && !links.waits_on(42));
        assert_eq!(links.done(41).as_deref(), Some("https://b.example/"));
        assert!(!links.waits_on(41), "a token answers once");
        assert_eq!(links.done(40).as_deref(), Some("https://a.example/"));
    }

    #[test]
    fn the_links_waiting_for_tokens_stay_bounded() {
        let mut links = LinkTokens::default();
        for id in 0..MAX_LINK_TOKENS as u32 {
            links.wait(id, format!("https://{id}.example/"));
        }
        assert!(links.is_full());
        links.wait(99, "https://late.example/".to_string());
        assert!(!links.waits_on(99), "the caller opens it without a token");
    }

    #[test]
    fn the_first_seat_is_bound_and_a_spare_replaces_it_when_it_goes() {
        let mut seats = SeatGlobals::default();
        assert!(seats.announced(10, 7), "the first seat is bound");
        assert!(!seats.announced(11, 5), "a second one waits");
        assert!(!seats.announced(12, 9));
        assert_eq!(seats.removed(30), SeatRemoval::Other, "another global");
        assert_eq!(
            seats.removed(10),
            SeatRemoval::Replaced {
                name: 11,
                version: 5
            },
            "the oldest spare takes the lost seat's place"
        );
        assert_eq!(
            seats.removed(12),
            SeatRemoval::Other,
            "a spare that went away"
        );
        assert_eq!(seats.removed(11), SeatRemoval::Lost, "nothing left to bind");
        assert!(seats.announced(13, 7), "a seat announced later is bound");
    }

    #[test]
    fn the_spare_seats_stay_bounded() {
        let mut seats = SeatGlobals::default();
        for name in 0..100 {
            seats.announced(name, 7);
        }
        assert_eq!(seats.spare.len(), MAX_SPARE_SEATS);
    }

    fn chip(moved: bool) -> VaultDrag {
        VaultDrag {
            vault: 2,
            grab_y: 0.0,
            grab_dy: 0,
            moved,
        }
    }

    fn tab(moved: bool) -> TabDrag {
        TabDrag {
            pane: 0,
            tab: 1,
            grab_x: 0.0,
            grab_dx: 0,
            moved,
        }
    }

    #[test]
    fn a_release_completes_a_chip_click_and_a_lost_pointer_does_not() {
        let mut drags = Drags {
            vault: Some(chip(false)),
            ..Drags::default()
        };
        assert_eq!(
            drags.end(false),
            DragEnd::default(),
            "no click without a release"
        );
        assert!(drags.vault.is_none(), "the press is over either way");

        let mut drags = Drags {
            vault: Some(chip(false)),
            ..Drags::default()
        };
        let clicked = DragEnd {
            switch_vault: Some(2),
            ..DragEnd::default()
        };
        assert_eq!(drags.end(true), clicked);
    }

    #[test]
    fn a_lost_pointer_ends_every_drag_and_keeps_what_moved() {
        let mut drags = Drags {
            splitter: Some(1),
            scroll: Some(Focus::Editor(0)),
            tab: Some(tab(true)),
            vault: Some(chip(true)),
            tree: Some(tree_row(true, Some("/home/user/vault/zeta"))),
            slider: Some(held_slider()),
        };
        // A row dragged over a folder lands only on a release.
        let ended = DragEnd {
            save: true,
            scrollbar: Some(Focus::Editor(0)),
            settle: true,
            ..DragEnd::default()
        };
        assert_eq!(drags.end(false), ended);
        assert_eq!(
            drags.end(false),
            DragEnd::default(),
            "nothing is left running"
        );
    }

    /// A press on the note readme in the tree, moved or not, over target.
    fn tree_row(moved: bool, target: Option<&str>) -> TreeDrag {
        TreeDrag {
            path: PathBuf::from("/home/user/vault/readme.md"),
            name: "readme".to_string(),
            grab: (0.0, 0.0),
            moved,
            target: target.map(PathBuf::from),
            opening: Opening::Preview,
        }
    }

    #[test]
    fn a_pinned_font_size_ignores_the_scale() {
        assert_eq!(pinned_font_px(None, None), None);
        assert_eq!(pinned_font_px(None, Some(18)), Some(18));
        assert_eq!(pinned_font_px(Some(" 20 "), Some(18)), Some(20));
        for unusable in ["", "0", "big"] {
            assert_eq!(pinned_font_px(Some(unusable), Some(18)), Some(18));
        }
        assert_eq!(body_font_px(240, None), 2 * body_font_px(120, None));
        assert_eq!(body_font_px(240, Some(18)), 18);
        assert_eq!(body_font_px(120, Some(5000)), *FONT_SIZE_RANGE.end());
    }

    #[test]
    fn every_text_size_differs_from_the_next_on_a_dense_display() {
        for factor_120 in [120, 240, 360, 480] {
            let body = Scale::from_120(factor_120).font_px(FONT_SIZE);
            let sizes: Vec<TextSizes> = (80..=200)
                .step_by(10)
                .map(|percent| {
                    let style = NoteStyle {
                        text_percent: percent,
                        heading_percent: percent,
                        ..NoteStyle::default()
                    };
                    note_font_px(style, body)
                })
                .collect();
            let grows = |a: &TextSizes, b: &TextSizes| a.body < b.body && a.heading < b.heading;
            assert!(sizes.is_sorted_by(grows), "at {factor_120}/120");
        }
    }

    fn held_slider() -> SliderDrag {
        let fonts = Fonts::at(&font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font");
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let layout = SettingsLayout::new(&ctx, (900, 30));
        layout.hold(Slider::Padding, &Knobs::default(), 800.0)
    }

    #[test]
    fn letting_go_of_a_slider_saves_where_it_got_to() {
        for released in [true, false] {
            let mut drags = Drags {
                slider: Some(held_slider()),
                ..Drags::default()
            };
            assert!(drags.any());
            let saved = DragEnd {
                save: true,
                ..DragEnd::default()
            };
            assert_eq!(drags.end(released), saved);
            assert!(!drags.any());
        }
    }

    #[test]
    fn a_tree_row_is_a_click_until_it_moves_and_a_drop_only_over_a_folder() {
        let readme = PathBuf::from("/home/user/vault/readme.md");
        let end = |drag: TreeDrag, released: bool| {
            let mut drags = Drags {
                tree: Some(drag),
                ..Drags::default()
            };
            let end = drags.end(released);
            assert!(drags.tree.is_none(), "the press is over either way");
            end
        };
        let clicked = DragEnd {
            tree_click: Some((readme.clone(), Opening::Preview)),
            ..DragEnd::default()
        };
        assert_eq!(end(tree_row(false, None), true), clicked);
        let zeta = "/home/user/vault/zeta";
        let dropped = DragEnd {
            tree_drop: Some((readme, PathBuf::from(zeta))),
            ..DragEnd::default()
        };
        assert_eq!(end(tree_row(true, Some(zeta)), true), dropped);
        // Let go over nowhere it can land, or with the pointer gone, nothing happens.
        assert_eq!(end(tree_row(true, None), true), DragEnd::default());
        assert_eq!(end(tree_row(false, None), false), DragEnd::default());
    }

    #[test]
    fn a_vault_switch_drops_the_drags_that_name_the_vault_left() {
        let mut drags = Drags {
            splitter: Some(1),
            scroll: Some(Focus::Tree),
            tab: Some(tab(true)),
            vault: Some(chip(true)),
            tree: Some(tree_row(true, Some("/home/user/vault/zeta"))),
            slider: Some(held_slider()),
        };
        drags.leave_vault();
        // The row, the tab and the thumb are gone, so the release moves no entry of
        // the vault left into the one shown. The splitter and the chip carry on.
        let ended = DragEnd {
            save: true,
            settle: true,
            ..DragEnd::default()
        };
        assert_eq!(drags.end(true), ended);

        // A row pressed and never moved opens nothing in the new vault either.
        let mut drags = Drags {
            tree: Some(tree_row(false, None)),
            ..Drags::default()
        };
        drags.leave_vault();
        assert_eq!(drags.end(true), DragEnd::default());
    }

    #[test]
    fn a_tab_click_that_never_moved_leaves_nothing_to_save() {
        let mut drags = Drags {
            tab: Some(tab(false)),
            ..Drags::default()
        };
        assert_eq!(drags.end(true), DragEnd::default());
        assert!(drags.tab.is_none());
    }

    #[test]
    fn a_retired_object_keeps_its_fd_event_until_the_compositor_deletes_it() {
        let mut retired = RetiredObjects::default();
        retired.retire(40, wl_keyboard::EV_KEYMAP);
        assert_eq!(retired.fd_event_of(40), Some(wl_keyboard::EV_KEYMAP));
        assert_eq!(
            retired.fd_event_of(41),
            None,
            "a live object is not retired"
        );
        retired.deleted(40);
        assert_eq!(
            retired.fd_event_of(40),
            None,
            "the id may now name a new object"
        );
    }

    #[test]
    fn retired_objects_stay_bounded() {
        let mut retired = RetiredObjects::default();
        for id in 0..RetiredObjects::MAX as u32 + 1 {
            retired.retire(id, 0);
        }
        assert_eq!(retired.entries.len(), RetiredObjects::MAX);
        assert_eq!(retired.fd_event_of(0), None, "the oldest goes first");
        assert!(retired.fd_event_of(RetiredObjects::MAX as u32).is_some());
    }

    // `Focus` is not `Debug`, so compare with `==` inside `assert!`.

    fn vaults(paths: &[&str]) -> Vec<Vault> {
        crate::config::vaults(paths.iter().map(PathBuf::from))
    }

    #[test]
    fn the_demo_diff_exercises_every_concept() {
        let (old, new) = demo_diff_texts();
        let rows = crate::ai::line_diff(&old, &new);
        // An unchanged line carried through on both sides.
        assert!(
            rows.iter()
                .any(|r| !r.changed && r.old.is_some() && r.new.is_some())
        );
        // A changed pair (both sides present, tinted).
        assert!(
            rows.iter()
                .any(|r| r.changed && r.old.is_some() && r.new.is_some())
        );
        // A wholly removed line (present on the left, hatched on the right).
        assert!(
            rows.iter()
                .any(|r| r.changed && r.old.is_some() && r.new.is_none())
        );
        // A wholly added line (present on the right, hatched on the left).
        assert!(
            rows.iter()
                .any(|r| r.changed && r.old.is_none() && r.new.is_some())
        );
        // Reading each side back reproduces it, so the demo is a real diff, not a mock.
        let a: Vec<&str> = old.split('\n').collect();
        let b: Vec<&str> = new.split('\n').collect();
        let left: Vec<&str> = rows.iter().filter_map(|r| r.old).map(|i| a[i]).collect();
        let right: Vec<&str> = rows.iter().filter_map(|r| r.new).map(|j| b[j]).collect();
        assert_eq!(left, a);
        assert_eq!(right, b);
    }

    #[test]
    fn the_editor_menu_offers_the_line_commands_per_pane() {
        // The editing commands are independent of AI, name their pane, and read as
        // actions, so a right-click over a pane always has these to click.
        let items = State::edit_command_items(1);
        let rows: Vec<(&str, MenuAction)> = items
            .iter()
            .map(|item| (item.label.as_str(), item.action.clone()))
            .collect();
        assert_eq!(
            rows,
            [
                ("Toggle task list", MenuAction::ToggleTaskList { pane: 1 }),
                ("Toggle quote", MenuAction::ToggleQuote { pane: 1 }),
            ]
        );
    }

    #[test]
    fn the_tab_menu_copies_the_paths_its_file_has() {
        let vault = Path::new("/home/user/vault");
        let mut group = PaneGroup::with_seed(0);
        let inside = group.open_or_focus(&vault.join("work/plan b.md"), Opening::Keep);
        // A folder whose name starts like the vault's is still outside it.
        let outside = group.open_or_focus(Path::new("/home/user/vault2/a.md"), Opening::Keep);
        group.toggle_pin(outside);
        group.new_tab();
        let blank = group.active_index();
        let rows = |tab: usize, vault: Option<&Path>| -> Vec<(String, MenuAction)> {
            State::tab_menu_items(&group, 1, tab, vault)
                .into_iter()
                .map(|item| (item.label, item.action))
                .collect()
        };
        let pin = |label: &str, tab: usize| {
            let action = MenuAction::TogglePin { pane: 1, tab };
            (label.to_string(), action)
        };
        let copy = |label: &str, path: &str| (label.to_string(), MenuAction::CopyPath(path.into()));

        let full = copy("Copy path", "/home/user/vault/work/plan b.md");
        assert_eq!(
            rows(inside, Some(vault)),
            [
                pin("Pin tab", inside),
                full.clone(),
                copy("Copy relative path", "work/plan b.md"),
            ]
        );
        assert_eq!(rows(inside, None), [pin("Pin tab", inside), full]);
        assert_eq!(
            rows(outside, Some(vault)),
            [
                pin("Unpin tab", outside),
                copy("Copy path", "/home/user/vault2/a.md"),
            ]
        );
        assert_eq!(rows(blank, Some(vault)), [pin("Pin tab", blank)]);
    }

    #[test]
    fn autosave_waits_out_the_typing() {
        // Each edit pushes the window out, so a run of typing writes once it stops,
        // not on every keystroke.
        let now = Instant::now();
        let armed = autosave_deadline(true, true, None, now);
        assert_eq!(armed, Some(now + AUTOSAVE_IDLE));
        let later = now + Duration::from_millis(500);
        assert_eq!(
            autosave_deadline(true, true, armed, later),
            Some(later + AUTOSAVE_IDLE),
            "a second keystroke moves the deadline with it"
        );
    }

    #[test]
    fn autosave_lets_a_quiet_pass_run_the_window_down() {
        // A pass that carried no edit (a repaint, a pointer move) must not keep
        // pushing the save away, or an idle document would never be written.
        let now = Instant::now();
        let armed = Some(now + AUTOSAVE_IDLE);
        assert_eq!(
            autosave_deadline(false, true, armed, now + Duration::from_millis(500)),
            armed
        );
    }

    #[test]
    fn autosave_disarms_when_there_is_nothing_to_save() {
        // Undoing back to the saved text leaves nothing pending: the deadline goes
        // rather than firing a write of a file that is already what it was. This is
        // also what keeps an idle editor's loop asleep, since the deadline is a
        // wake-up.
        let now = Instant::now();
        let armed = Some(now + AUTOSAVE_IDLE);
        assert_eq!(autosave_deadline(true, false, armed, now), None);
        assert_eq!(autosave_deadline(false, false, armed, now), None);
    }

    #[test]
    fn autosave_stays_disarmed_with_nothing_pending() {
        // The idle case: no timer, so nothing wakes the loop.
        let now = Instant::now();
        assert_eq!(autosave_deadline(false, false, None, now), None);
    }

    /// The labels of the rows the palette would list, in order.
    fn row_labels(rows: &[PaletteRow]) -> Vec<&str> {
        rows.iter().map(|r| r.label.as_str()).collect()
    }

    #[test]
    fn the_header_lists_the_other_vaults_by_their_place_in_the_rail() {
        let v = vaults(&["/home/user/notes", "/home/user/work", "/home/user/wiki"]);
        let listed = |active: Option<usize>| -> Vec<(String, MenuAction)> {
            vault_choices(&v, active)
                .into_iter()
                .map(|item| (item.label, item.action))
                .collect()
        };
        assert_eq!(
            listed(Some(1)),
            [
                ("notes".to_string(), MenuAction::SwitchVault(0)),
                ("wiki".to_string(), MenuAction::SwitchVault(2)),
            ]
        );
        assert_eq!(listed(None).len(), 3, "with no vault open, every one");
        assert!(vault_choices(&v[..1], Some(0)).is_empty());
    }

    #[test]
    fn vault_rows_leave_out_the_vault_the_window_is_already_at() {
        let v = vaults(&["/home/user/notes", "/home/user/work", "/home/user/wiki"]);
        let rows = vault_rows(&v, Some(1), None);
        assert_eq!(row_labels(&rows), ["vault: notes", "vault: wiki"]);
        // Each row still carries its own vault's index, not its place in the list.
        assert_eq!(rows[1].action, PaletteAction::SwitchVault(2));
    }

    #[test]
    fn vault_rows_keep_the_rails_order_when_there_is_nowhere_to_go_back_to() {
        // Nothing switched yet this run, so the rail's own order is all there is.
        let v = vaults(&["/home/user/notes", "/home/user/work", "/home/user/wiki"]);
        let rows = vault_rows(&v, None, None);
        assert_eq!(
            row_labels(&rows),
            ["vault: notes", "vault: work", "vault: wiki"]
        );
    }

    #[test]
    fn the_vault_the_window_came_from_is_the_first_row() {
        // Ctrl+K then Enter goes back where you just were, whatever the rail's order.
        let v = vaults(&["/home/user/notes", "/home/user/work", "/home/user/wiki"]);
        let rows = vault_rows(&v, Some(0), Some(Path::new("/home/user/wiki")));
        assert_eq!(row_labels(&rows), ["vault: wiki", "vault: work"]);
        assert_eq!(rows[0].action, PaletteAction::SwitchVault(2));
    }

    #[test]
    fn the_commands_used_last_come_first_and_the_rest_keep_their_order() {
        let ai = |i: usize| PaletteRow {
            label: format!("Claude: {}", ai::ACTIONS[i].label),
            action: PaletteAction::RunAi(i),
        };
        let v = vaults(&["/home/user/notes", "/home/user/work", "/home/user/wiki"]);
        let mut recent = RecentCommands::default();
        // Tighten prose is remembered and not offered now.
        for command in [
            Command::Vault(PathBuf::from("/home/user/wiki")),
            Command::Ai("Tighten prose".to_string()),
            Command::Ai("Summarize".to_string()),
        ] {
            recent.used(command);
        }
        let mut rows = vec![ai(0), ai(2)];
        rows.extend(vault_rows(&v, None, None));
        recent_first(&mut rows, &recent, &v);
        assert_eq!(
            row_labels(&rows),
            [
                "Claude: Summarize",
                "vault: wiki",
                "Claude: Fix spelling & grammar",
                "vault: notes",
                "vault: work",
            ]
        );
    }

    #[test]
    fn a_used_row_is_the_first_one_next_time_and_a_search_hit_is_not_remembered() {
        let v = vaults(&["/home/user/notes", "/home/user/work"]);
        let offered = || {
            let mut rows = vec![PaletteRow {
                label: "Claude: Custom prompt…".to_string(),
                action: PaletteAction::AiCustomPrompt,
            }];
            rows.extend(vault_rows(&v, None, None));
            rows
        };
        for row in offered() {
            let mut recent = RecentCommands::default();
            recent.used(command_of(&row.action, &v).expect("a command"));
            let mut rows = offered();
            recent_first(&mut rows, &recent, &v);
            assert_eq!(rows[0], row);
        }
        let hit = PaletteAction::OpenMatch {
            path: PathBuf::from("/home/user/notes/a.md"),
            offset: 0,
        };
        assert_eq!(command_of(&hit, &v), None);
    }

    #[test]
    fn a_rail_of_one_vault_offers_no_rows_at_all() {
        // The only vault is the active one, so there is nowhere to go and the palette
        // has nothing to open with.
        let v = vaults(&["/home/user/notes"]);
        assert!(vault_rows(&v, Some(0), None).is_empty());
    }

    #[test]
    fn a_vault_named_by_a_root_path_still_gets_a_label() {
        // A root directory has no last component to name it, so the label falls back
        // to the path rather than coming out empty.
        let v = vaults(&["/"]);
        let rows = vault_rows(&v, None, None);
        assert_eq!(row_labels(&rows), ["vault: /"]);
    }

    #[test]
    fn initial_focus_a_file_argument_always_focuses_editor_a() {
        // A file argument overrides any saved focus, even tree or pane B.
        assert!(initial_focus(true, store::Focus::Tree, true, true) == Focus::Editor(0));
        assert!(initial_focus(true, store::Focus::PaneB, true, true) == Focus::Editor(0));
    }

    #[test]
    fn initial_focus_restores_the_saved_region_when_shown() {
        assert!(initial_focus(false, store::Focus::Tree, true, true) == Focus::Tree);
        assert!(initial_focus(false, store::Focus::PaneB, true, true) == Focus::Editor(1));
        assert!(initial_focus(false, store::Focus::PaneA, true, true) == Focus::Editor(0));
    }

    #[test]
    fn initial_focus_falls_back_to_editor_a_for_a_hidden_region() {
        // Saved tree focus but the tree is hidden -> editor A.
        assert!(initial_focus(false, store::Focus::Tree, false, true) == Focus::Editor(0));
        // Saved pane-B focus but the second pane is closed -> editor A.
        assert!(initial_focus(false, store::Focus::PaneB, true, false) == Focus::Editor(0));
    }
}
