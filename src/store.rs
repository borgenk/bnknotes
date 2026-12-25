//! On-disk session state: a small binary blob at `~/.config/bnknotes/state.bin`
//! remembering the pane layout across restarts, so reopening bnknotes restores
//! the active vault and its expanded folders, the column widths, and each
//! content pane's open tabs with their cursors and scroll. Each vault's own
//! settings ride along, keyed by its root, so they follow the vault rather than
//! the window.
//!
//! The format is a 4-byte magic (`BNKN`), a version byte, little-endian
//! fixed-width fields, and length-prefixed UTF-8 strings, written atomically
//! through a temp file + rename. [`encode`] and [`decode`] below are its two
//! halves and must stay in step.
//!
//! A corrupt or wrong-version file is not fatal: losing the last layout must
//! never stop the editor opening, so a load logs and falls back to
//! [`Session::default`].
//!
//! Because several bnknotes can share one state file, a save is a read-merge-write
//! under an exclusive lock, not a blind overwrite: it re-reads the latest state and
//! replaces only the window fields and its own active vault, so a sibling instance
//! editing another vault does not lose its tabs. The state lane reads and writes the
//! file; this module is the format and [`merged_session`].

use std::path::{Path, PathBuf};

use crate::icon::VaultIcon;
use crate::pane::Hold;
use crate::platform::error::{Error, Result};
use crate::recent::{Command, MAX_RECENT, RecentCommands};
use crate::settings::NoteStyle;

pub(crate) const FILENAME: &str = "state.bin";
/// Sibling of the state file, flock'd for the duration of a save so concurrent
/// bnknotes instances serialize their read-merge-write instead of racing.
pub(crate) const LOCK_FILENAME: &str = "state.lock";
/// The most a state file is read at. One larger was not written by the editor.
pub(crate) const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAGIC: &[u8; 4] = b"BNKN";
/// The version written. Older versions still readable are listed in
/// [`MIN_VERSION`]; a decode fills anything they predate with its default, so a
/// schema addition costs the user nothing.
const VERSION: u8 = 13;
/// The oldest version [`decode`] understands. v6 is v7 without the per-tab fold
/// list; v7 is v8 without the per-tab hold byte, which v8 limits to pinned or not;
/// v9 is v10 without the recent commands; v10 is v11 with a folder filter byte per
/// vault, which is read past; v11 is v12 without the note style; v12 is v13 with one
/// size for text and headings.
/// Anything older is refused and the session falls back to defaults.
const MIN_VERSION: u8 = 6;
/// Cap on folded headings persisted per tab, matching the in-memory cap so a
/// state file cannot ask for a set the editor would not build.
const MAX_FOLDS: usize = crate::fold::MAX_FOLDS;

/// One vault's remembered state, keyed by its root directory: everything that
/// belongs to a vault's contents rather than to the window. What was open where
/// travels with the vault, so reopening a vault restores its tabs and its file
/// tree, not the last window's.
#[derive(Debug, Clone, PartialEq)]
pub struct VaultSession {
    pub root: PathBuf,
    /// The folders the file tree had expanded, as absolute paths under `root`.
    pub expanded: Vec<PathBuf>,
    /// Each content pane's open tabs and active index while this vault was shown.
    pub panes: [PaneGroupSession; 2],
}

impl VaultSession {
    /// A vault seen for the first time: nothing expanded, and no tabs open.
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            expanded: Vec::new(),
            panes: [PaneGroupSession::default(), PaneGroupSession::default()],
        }
    }
}

/// The remembered state of every vault the user has touched, not just the active
/// one, so switching vaults (or coming back to one) restores what that vault was
/// showing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VaultPrefs {
    vaults: Vec<VaultSession>,
}

impl VaultPrefs {
    /// The stored state for `root`, or `None` if this vault has never been seen.
    pub fn get(&self, root: &Path) -> Option<&VaultSession> {
        self.vaults.iter().find(|v| v.root == root)
    }

    /// Replace `vault.root`'s entry with `vault`, or append it if that vault is new.
    fn insert(&mut self, vault: VaultSession) {
        match self.vaults.iter().position(|v| v.root == vault.root) {
            Some(i) => self.vaults[i] = vault,
            None => self.vaults.push(vault),
        }
    }

    /// The entry for `root`, inserting a first-run one if this vault is new.
    fn entry_mut(&mut self, root: &Path) -> &mut VaultSession {
        let i = match self.vaults.iter().position(|v| v.root == root) {
            Some(i) => i,
            None => {
                self.vaults.push(VaultSession::new(root.to_path_buf()));
                self.vaults.len() - 1
            }
        };
        &mut self.vaults[i]
    }

    /// Forget root's entry.
    pub fn remove(&mut self, root: &Path) {
        self.vaults.retain(|v| v.root != root);
    }

    /// Fold the active vault's live layout back into its entry, adding one if this
    /// vault is new. The other vaults' entries are left untouched, so each vault
    /// keeps the tabs and expanded folders it last had.
    pub fn set_layout(
        &mut self,
        root: &Path,
        expanded: Vec<PathBuf>,
        panes: [PaneGroupSession; 2],
    ) {
        let entry = self.entry_mut(root);
        entry.expanded = expanded;
        entry.panes = panes;
    }
}

/// One open tab: its file, where the caret and viewport sat in it, and which
/// heading sections were folded.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaneSession {
    pub path: Option<PathBuf>,
    pub cursor: u64,
    pub scroll_y: i32,
    /// The logical line numbers of the folded headings, ascending. Like `cursor`,
    /// these are positions into the file as it was last seen: a line that no longer
    /// holds a heading is dropped when the document is re-indexed, so an external
    /// edit degrades to fewer folds rather than to nonsense.
    pub folds: Vec<u32>,
    /// How the tab held its place: a preview, open, or pinned.
    pub hold: Hold,
}

/// A content pane's remembered stack of open tabs and which one was active. An
/// empty tab list is a never-opened pane, restored as one blank tab.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaneGroupSession {
    pub tabs: Vec<PaneSession>,
    pub active: u32,
}

/// Which region last held keyboard focus, so it is restored on reopen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Tree,
    PaneA,
    PaneB,
}

impl Focus {
    fn tag(self) -> u8 {
        match self {
            Focus::Tree => 0,
            Focus::PaneA => 1,
            Focus::PaneB => 2,
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Focus::Tree),
            1 => Ok(Focus::PaneA),
            2 => Ok(Focus::PaneB),
            other => Err(Error::msg(format!("invalid focus tag {other}"))),
        }
    }
}

/// The whole persisted layout. [`Session::default`] is the first-run layout
/// (tree plus both content panes visible), used when there is no saved file.
#[derive(Debug, Clone, PartialEq)]
pub struct Session {
    pub window: (u32, u32),
    pub tree_width: u32,
    pub split_ratio: f32,
    pub tree_visible: bool,
    pub second_open: bool,
    pub focus: Focus,
    /// The active vault's root directory: the file tree roots here and every note
    /// reference resolves against it. `None` before a first vault is chosen. The
    /// active vault's tabs and expanded folders live in its [`VaultSession`],
    /// keyed by this root, not on the window.
    pub active_vault: Option<PathBuf>,
    /// The per-vault state, the active vault's among them.
    pub vaults: VaultPrefs,
    /// How the rail is arranged: its chips in order, each with the color it wears.
    /// Empty until a rail has been shown once.
    ///
    /// This sits on the window rather than in the per-vault entries because it is a
    /// fact about the whole rail, not about any one vault: an instance parked in one
    /// vault can only write that vault's entry (see [`merged_session`]), and could
    /// never record where the other chips sit.
    pub rail: Vec<RailVault>,
    /// The commands the palette ran last, whichever vault they ran in.
    pub recent: RecentCommands,
    /// The text sizes and padding of every note, as the settings panel left them.
    pub note_style: NoteStyle,
}

/// A chip's arrangement: which vault it is, and the color it wears. Its place in
/// [`Session::rail`] is its place in the rail.
///
/// The color is remembered rather than re-derived because the rail can be dragged
/// into any order: a color dealt by position would repaint every chip the drag
/// passed, when a chip's color is the one thing that says which vault it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RailVault {
    pub root: PathBuf,
    pub color: u32,
    /// The picture the chip was given, and the square of it shown. Stored rather
    /// than re-rolled at each launch: the roll is the user's, made once from the
    /// rail's menu, and a chip that dealt itself a new picture every morning would
    /// stop being the chip they know.
    pub icon: Option<VaultIcon>,
}

/// First-run defaults: sidebar and both content panes shown, an even split, no
/// remembered files. Column widths are clamped by [`Session::sanitized`] on the
/// way in, so these are also the fallback bounds.
impl Default for Session {
    fn default() -> Self {
        Self {
            window: (1100, 720),
            tree_width: 260,
            split_ratio: 0.5,
            tree_visible: true,
            second_open: true,
            focus: Focus::PaneA,
            active_vault: None,
            vaults: VaultPrefs::default(),
            rail: Vec::new(),
            recent: RecentCommands::default(),
            note_style: NoteStyle::default(),
        }
    }
}

impl Session {
    /// Clamp externally-sourced fields into sane ranges, so a hand-edited or
    /// truncated file can never yield a zero-width sidebar or an off-screen
    /// split. Applied after every decode.
    pub(crate) fn sanitized(mut self) -> Self {
        // A window smaller than this is unusable, and one past 16384 (the app's
        // surface-dimension cap) risks overflowing the buffer-size arithmetic, so
        // clamp a hand-edited or truncated size into a sane range.
        self.window = (
            self.window.0.clamp(400, 16384),
            self.window.1.clamp(300, 16384),
        );
        self.tree_width = self.tree_width.clamp(120, 800);
        self.split_ratio = if self.split_ratio.is_finite() {
            self.split_ratio.clamp(0.1, 0.9)
        } else {
            0.5
        };
        self.note_style = self.note_style.sanitized();
        // A chip color is 0x00RRGGBB, so a hand-edited one with anything in the top
        // byte is masked back to a color the painter can mean.
        for chip in &mut self.rail {
            chip.color &= 0x00ff_ffff;
        }
        // One vault, one chip: a file naming a vault twice would otherwise arrange two
        // chips for it, and a rail cannot say which of them the vault is.
        let mut seen: Vec<PathBuf> = Vec::new();
        self.rail.retain(|chip| {
            let fresh = !seen.contains(&chip.root);
            if fresh {
                seen.push(chip.root.clone());
            }
            fresh
        });
        self
    }
}

/// Fold a saving instance's live state onto the current on-disk state. The window
/// geometry, focus, and active vault come from the instance (last writer wins,
/// since they describe its window). Of the vaults, only the instance's active one
/// is replaced, the single entry it can have changed; every other vault keeps the
/// tabs and folders it has on disk, so a concurrent instance's vault survives.
pub(crate) fn merged_session(disk: &Session, incoming: &Session) -> Session {
    let mut out = disk.clone();
    out.window = incoming.window;
    out.tree_width = incoming.tree_width;
    out.split_ratio = incoming.split_ratio;
    out.tree_visible = incoming.tree_visible;
    out.second_open = incoming.second_open;
    out.focus = incoming.focus;
    out.active_vault = incoming.active_vault.clone();
    // The rail describes the window's own chips, so the saver's arrangement wins
    // whole. Merging two arrangements has no meaning: they are orderings of the same
    // list, and half of each is neither.
    out.rail = incoming.rail.clone();
    out.recent = incoming.recent.clone();
    out.note_style = incoming.note_style;
    if let Some(entry) = incoming
        .active_vault
        .as_deref()
        .and_then(|root| incoming.vaults.get(root))
    {
        out.vaults.insert(entry.clone());
    }
    out
}

pub(crate) fn encode(s: &Session) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.extend_from_slice(&s.window.0.to_le_bytes());
    out.extend_from_slice(&s.window.1.to_le_bytes());
    out.extend_from_slice(&s.tree_width.to_le_bytes());
    out.extend_from_slice(&s.split_ratio.to_le_bytes());
    out.push(u8::from(s.tree_visible));
    out.push(u8::from(s.second_open));
    out.push(s.focus.tag());
    out.extend_from_slice(&s.note_style.text_percent.to_le_bytes());
    out.extend_from_slice(&s.note_style.heading_percent.to_le_bytes());
    out.extend_from_slice(&s.note_style.padding.to_le_bytes());
    write_opt_path(&mut out, s.active_vault.as_deref())?;

    let vaults = u32::try_from(s.vaults.vaults.len())
        .map_err(|_| Error::msg("too many vaults to persist"))?;
    out.extend_from_slice(&vaults.to_le_bytes());
    for vault in &s.vaults.vaults {
        write_vault(&mut out, vault)?;
    }

    let rail = u32::try_from(s.rail.len()).map_err(|_| Error::msg("too many chips to persist"))?;
    out.extend_from_slice(&rail.to_le_bytes());
    for chip in &s.rail {
        write_path(&mut out, &chip.root)?;
        out.extend_from_slice(&chip.color.to_le_bytes());
        write_icon(&mut out, chip.icon.as_ref())?;
    }

    let recent =
        u32::try_from(s.recent.iter().len()).map_err(|_| Error::msg("too many commands"))?;
    out.extend_from_slice(&recent.to_le_bytes());
    for command in s.recent.iter() {
        write_command(&mut out, command)?;
    }
    Ok(out)
}

/// A command's tag and its name. Every command has the string, an empty one where
/// the tag says it all, so a reader can step over a tag it does not know.
fn write_command(out: &mut Vec<u8>, command: &Command) -> Result<()> {
    let (tag, name) = match command {
        Command::Ai(label) => (0, label.as_str()),
        Command::CustomPrompt => (1, ""),
        Command::Vault(root) => (2, root.to_str().unwrap_or("")),
    };
    out.push(tag);
    write_string(out, name)
}

/// Mirror of [`write_command`]; None for a tag no version wrote.
fn read_command(r: &mut Reader) -> Result<Option<Command>> {
    let tag = r.u8()?;
    let name = r.string()?;
    Ok(match tag {
        0 => Some(Command::Ai(name)),
        1 => Some(Command::CustomPrompt),
        2 => Some(Command::Vault(PathBuf::from(name))),
        _ => None,
    })
}

/// A chip's picture: an optional path, then the square of it, written only when
/// there is one. Mirror of [`read_icon`].
fn write_icon(out: &mut Vec<u8>, icon: Option<&VaultIcon>) -> Result<()> {
    // The path carries the tag: a picture whose path cannot be written (a non-UTF-8
    // path) is stored as no picture at all, rather than as a square of nothing.
    let icon = icon.filter(|i| i.source.to_str().is_some());
    write_opt_path(out, icon.map(|i| i.source.as_path()))?;
    if let Some(icon) = icon {
        out.extend_from_slice(&icon.x.to_le_bytes());
        out.extend_from_slice(&icon.y.to_le_bytes());
        out.extend_from_slice(&icon.side.to_le_bytes());
    }
    Ok(())
}

/// Mirror of [`write_icon`]: the square follows the path, and only when there is one.
fn read_icon(r: &mut Reader) -> Result<Option<VaultIcon>> {
    let Some(source) = r.opt_path()? else {
        return Ok(None);
    };
    Ok(Some(VaultIcon {
        source,
        x: r.u32()?,
        y: r.u32()?,
        side: r.u32()?,
    }))
}

/// One vault's block: its root, then the folders it had expanded and each content
/// pane's tabs. Mirror of [`read_vault`].
fn write_vault(out: &mut Vec<u8>, vault: &VaultSession) -> Result<()> {
    write_path(out, &vault.root)?;

    let expanded = u32::try_from(vault.expanded.len())
        .map_err(|_| Error::msg("too many expanded folders to persist"))?;
    out.extend_from_slice(&expanded.to_le_bytes());
    for dir in &vault.expanded {
        write_path(out, dir)?;
    }
    for pane in &vault.panes {
        write_pane_group(out, pane)?;
    }
    Ok(())
}

/// One pane's tab list and active index. Mirror of [`read_pane_group`].
fn write_pane_group(out: &mut Vec<u8>, pane: &PaneGroupSession) -> Result<()> {
    let count =
        u32::try_from(pane.tabs.len()).map_err(|_| Error::msg("too many tabs to persist"))?;
    out.extend_from_slice(&count.to_le_bytes());
    for tab in &pane.tabs {
        write_opt_path(out, tab.path.as_deref())?;
        out.extend_from_slice(&tab.cursor.to_le_bytes());
        out.extend_from_slice(&tab.scroll_y.to_le_bytes());
        let folds = u32::try_from(tab.folds.len().min(MAX_FOLDS))
            .map_err(|_| Error::msg("too many folds to persist"))?;
        out.extend_from_slice(&folds.to_le_bytes());
        for line in tab.folds.iter().take(MAX_FOLDS) {
            out.extend_from_slice(&line.to_le_bytes());
        }
        out.push(hold_byte(tab.hold));
    }
    out.extend_from_slice(&pane.active.to_le_bytes());
    Ok(())
}

pub(crate) fn decode(data: &[u8]) -> Result<Session> {
    let mut r = Reader::new(data);
    if r.take(4)? != MAGIC {
        return Err(Error::msg("not a bnknotes state file (bad magic)"));
    }
    let version = r.u8()?;
    if !(MIN_VERSION..=VERSION).contains(&version) {
        return Err(Error::msg(format!(
            "unsupported state version {version} (expected {MIN_VERSION}..={VERSION})"
        )));
    }
    r.version = version;
    let window = (r.u32()?, r.u32()?);
    let tree_width = r.u32()?;
    let split_ratio = r.f32()?;
    let tree_visible = r.u8()? != 0;
    let second_open = r.u8()? != 0;
    let focus = Focus::from_tag(r.u8()?)?;
    let note_style = if r.version >= 12 {
        let text_percent = r.u32()?;
        // Up to v12 headings went by the size of the text.
        let heading_percent = if r.version >= 13 {
            r.u32()?
        } else {
            text_percent
        };
        NoteStyle {
            text_percent,
            heading_percent,
            padding: r.u32()?,
        }
    } else {
        NoteStyle::default()
    };
    let active_vault = r.opt_path()?;

    let vault_count = r.u32()? as usize;
    let mut vaults = Vec::with_capacity(vault_count.min(4096));
    for _ in 0..vault_count {
        vaults.push(read_vault(&mut r)?);
    }

    let rail_count = r.u32()? as usize;
    let mut rail = Vec::with_capacity(rail_count.min(4096));
    for _ in 0..rail_count {
        rail.push(RailVault {
            root: r.path()?,
            color: r.u32()?,
            icon: read_icon(&mut r)?,
        });
    }

    // v9 predates the recent commands, so a session restored from one has none.
    let recent_count = if r.version >= 10 { r.u32()? } else { 0 };
    let mut recent = Vec::with_capacity((recent_count as usize).min(MAX_RECENT));
    for _ in 0..recent_count {
        let command = read_command(&mut r)?;
        if recent.len() < MAX_RECENT {
            recent.extend(command);
        }
    }
    r.expect_end()?;
    Ok(Session {
        window,
        tree_width,
        split_ratio,
        tree_visible,
        second_open,
        focus,
        active_vault,
        vaults: VaultPrefs { vaults },
        rail,
        recent: recent.into_iter().collect(),
        note_style,
    })
}

fn read_vault(r: &mut Reader) -> Result<VaultSession> {
    let root = r.path()?;
    if r.version < 11 {
        // The vault's own folder filter, which v11 leaves to the config.
        r.u8()?;
    }
    let expanded_count = r.u32()? as usize;
    let mut expanded = Vec::with_capacity(expanded_count.min(4096));
    for _ in 0..expanded_count {
        expanded.push(r.path()?);
    }
    let panes = [read_pane_group(r)?, read_pane_group(r)?];
    Ok(VaultSession {
        root,
        expanded,
        panes,
    })
}

fn read_pane_group(r: &mut Reader) -> Result<PaneGroupSession> {
    let count = r.u32()? as usize;
    let mut tabs = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        tabs.push(read_pane(r)?);
    }
    let active = r.u32()?;
    Ok(PaneGroupSession { tabs, active })
}

fn read_pane(r: &mut Reader) -> Result<PaneSession> {
    let path = r.opt_path()?;
    let cursor = r.u64()?;
    let scroll_y = r.i32()?;
    // v6 predates folds, so a tab restored from one simply opens unfolded.
    let mut folds = Vec::new();
    if r.version >= 7 {
        let count = r.u32()? as usize;
        folds.reserve(count.min(MAX_FOLDS));
        for _ in 0..count {
            let line = r.u32()?;
            if folds.len() < MAX_FOLDS {
                folds.push(line);
            }
        }
    }
    // v7 predates the hold byte, so a tab restored from one opens Open.
    let hold = if r.version >= 8 {
        read_hold(r.u8()?, r.version)
    } else {
        Hold::Open
    };
    Ok(PaneSession {
        path,
        cursor,
        scroll_y,
        folds,
        hold,
    })
}

/// The byte a tab's hold is stored as. Open and Pinned keep the values the v8
/// pinned flag had.
fn hold_byte(hold: Hold) -> u8 {
    match hold {
        Hold::Open => 0,
        Hold::Pinned => 1,
        Hold::Preview => 2,
    }
}

/// The hold a stored byte names. In v8 the byte is the pinned flag, so any value
/// but 0 is a pin; an unknown v9 value opens the tab as Open.
fn read_hold(byte: u8, version: u8) -> Hold {
    match byte {
        0 => Hold::Open,
        _ if version < 9 => Hold::Pinned,
        1 => Hold::Pinned,
        2 => Hold::Preview,
        _ => Hold::Open,
    }
}

/// Paths persist as UTF-8. A non-UTF-8 path (rare on Linux, where paths are
/// bytes) is stored as `None` rather than failing the whole save; the layout is
/// convenience state, not the document.
fn write_opt_path(out: &mut Vec<u8>, path: Option<&Path>) -> Result<()> {
    match path.and_then(Path::to_str) {
        Some(s) => {
            out.push(1);
            write_string(out, s)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

fn write_path(out: &mut Vec<u8>, path: &Path) -> Result<()> {
    write_string(out, path.to_str().unwrap_or(""))
}

fn write_string(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u16::try_from(s.len()).map_err(|_| Error::msg("string too long for state codec"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Sequential reader over the state blob. Wraps the shared bounds-checked
/// [`crate::platform::bytes::Cursor`], decoding every field little-endian (the on-disk
/// format is fixed little-endian, independent of the host).
struct Reader<'a> {
    cursor: crate::platform::bytes::Cursor<'a>,
    /// The version of the file being read, set once the header is parsed, so a
    /// nested reader knows which fields the format it is reading actually carries.
    version: u8,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            cursor: crate::platform::bytes::Cursor::new(data),
            version: VERSION,
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.cursor.take(n).ok_or_else(|| {
            Error::msg(format!(
                "unexpected end of state at offset {} (need {n} more)",
                self.cursor.pos()
            ))
        })
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u16()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| Error::msg("invalid utf-8 in state string"))
    }

    fn path(&mut self) -> Result<PathBuf> {
        Ok(PathBuf::from(self.string()?))
    }

    fn opt_path(&mut self) -> Result<Option<PathBuf>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.path()?)),
            tag => Err(Error::msg(format!("invalid optional tag {tag}"))),
        }
    }

    fn expect_end(&self) -> Result<()> {
        let left = self.cursor.remaining();
        if left != 0 {
            return Err(Error::msg(format!("trailing {left} bytes after state")));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::store::*;

    fn sample() -> Session {
        Session {
            window: (1280, 800),
            tree_width: 300,
            split_ratio: 0.4,
            tree_visible: true,
            second_open: false,
            focus: Focus::PaneB,
            active_vault: Some(PathBuf::from("/home/user/notes")),
            vaults: VaultPrefs {
                vaults: vec![
                    VaultSession {
                        root: PathBuf::from("/home/user/notes"),
                        expanded: vec![
                            PathBuf::from("/home/user/notes"),
                            PathBuf::from("/home/user/notes/journal"),
                        ],
                        panes: [
                            PaneGroupSession {
                                tabs: vec![
                                    PaneSession {
                                        path: Some(PathBuf::from("/home/user/notes/todo.md")),
                                        cursor: 42,
                                        scroll_y: 128,
                                        folds: vec![3, 17, 40],
                                        hold: Hold::Pinned,
                                    },
                                    PaneSession {
                                        path: Some(PathBuf::from(
                                            "/home/user/notes/journal/day.md",
                                        )),
                                        cursor: 7,
                                        scroll_y: 0,
                                        folds: Vec::new(),
                                        hold: Hold::Preview,
                                    },
                                ],
                                active: 1,
                            },
                            PaneGroupSession {
                                tabs: vec![PaneSession {
                                    path: None,
                                    cursor: 0,
                                    scroll_y: -5,
                                    folds: Vec::new(),
                                    hold: Hold::Open,
                                }],
                                active: 0,
                            },
                        ],
                    },
                    VaultSession {
                        root: PathBuf::from("/home/user/work"),
                        expanded: vec![PathBuf::from("/home/user/work")],
                        panes: [
                            PaneGroupSession {
                                tabs: vec![PaneSession {
                                    path: Some(PathBuf::from("/home/user/work/spec.md")),
                                    cursor: 3,
                                    scroll_y: 12,
                                    folds: vec![0],
                                    hold: Hold::Open,
                                }],
                                active: 0,
                            },
                            PaneGroupSession::default(),
                        ],
                    },
                ],
            },
            // Dragged into the reverse of the config's order, each chip wearing a
            // color of its own, and one of them a picture.
            rail: vec![
                RailVault {
                    root: PathBuf::from("/home/user/work"),
                    color: 0x0098_c379,
                    icon: Some(VaultIcon {
                        source: PathBuf::from("/home/user/work/@attachment/shot.png"),
                        x: 120,
                        y: 48,
                        side: 300,
                    }),
                },
                RailVault {
                    root: PathBuf::from("/home/user/notes"),
                    color: 0x005c_9cf6,
                    icon: None,
                },
            ],
            recent: [
                Command::Vault(PathBuf::from("/home/user/work")),
                Command::CustomPrompt,
                Command::Ai("Summarize".to_string()),
            ]
            .into_iter()
            .collect(),
            note_style: NoteStyle {
                text_percent: 130,
                heading_percent: 90,
                padding: 80,
            },
        }
    }

    #[test]
    fn default_round_trips() {
        let bytes = encode(&Session::default()).expect("encode");
        assert_eq!(decode(&bytes).expect("decode"), Session::default());
    }

    #[test]
    fn full_session_round_trips() {
        let original = sample();
        let bytes = encode(&original).expect("encode");
        assert_eq!(decode(&bytes).expect("decode"), original);
    }

    #[test]
    fn a_v7_tab_opens_open_a_v8_tab_keeps_its_pin_and_v9_keeps_every_hold() {
        let group = |hold| PaneGroupSession {
            tabs: vec![PaneSession {
                path: None,
                cursor: 11,
                scroll_y: 22,
                folds: Vec::new(),
                hold,
            }],
            active: 0,
        };
        let bytes = |hold| {
            let mut out = Vec::new();
            write_pane_group(&mut out, &group(hold)).expect("write");
            out
        };
        let read = |bytes: &[u8], version| {
            let mut r = Reader::new(bytes);
            r.version = version;
            read_pane_group(&mut r).expect("read")
        };
        for hold in [Hold::Preview, Hold::Open, Hold::Pinned] {
            assert_eq!(read(&bytes(hold), VERSION).tabs[0].hold, hold);
        }
        // v8 wrote the same byte as the pinned flag, 1 or 0, so no v8 tab is a
        // preview.
        assert_eq!(read(&bytes(Hold::Pinned), 8).tabs[0].hold, Hold::Pinned);
        assert_eq!(read(&bytes(Hold::Open), 8).tabs[0].hold, Hold::Open);
        // A byte no version wrote opens the tab Open.
        let mut odd = bytes(Hold::Pinned);
        let at = odd.len() - 5;
        odd[at] = 7;
        assert_eq!(read(&odd, VERSION).tabs[0].hold, Hold::Open);
        // A v7 record has no hold byte (it sits just before the active index): a v7
        // reader must not reach for it, so the tab opens Open and the fields after
        // it still line up.
        let mut v7 = bytes(Hold::Pinned);
        v7.remove(v7.len() - 5);
        let read7 = read(&v7, 7);
        assert_eq!(read7.tabs[0].hold, Hold::Open);
        assert_eq!(read7.tabs[0].cursor, 11);
        assert_eq!(read7.active, 0);
    }

    #[test]
    fn encode_starts_with_magic_and_version() {
        let bytes = encode(&Session::default()).expect("encode");
        assert_eq!(&bytes[0..4], MAGIC);
        assert_eq!(bytes[4], VERSION);
    }

    #[test]
    fn decode_rejects_bad_magic() {
        let mut bytes = encode(&sample()).expect("encode");
        bytes[0] = b'X';
        assert!(decode(&bytes).is_err());
    }

    #[test]
    fn decode_rejects_unknown_version() {
        let mut bytes = encode(&sample()).expect("encode");
        bytes[4] = 99;
        assert!(decode(&bytes).is_err());
    }

    #[test]
    fn decode_rejects_truncation() {
        let bytes = encode(&sample()).expect("encode");
        assert!(decode(&bytes[..bytes.len() - 3]).is_err());
    }

    #[test]
    fn decode_rejects_trailing_bytes() {
        let mut bytes = encode(&sample()).expect("encode");
        bytes.push(0xAB);
        assert!(decode(&bytes).is_err());
    }

    #[test]
    fn unicode_paths_round_trip() {
        let root = PathBuf::from("/home/user/notità/日本語");
        let s = Session {
            active_vault: Some(root.clone()),
            vaults: VaultPrefs {
                vaults: vec![VaultSession {
                    root: root.clone(),
                    expanded: vec![PathBuf::from("/home/user/notità/日本語/café")],
                    panes: [
                        PaneGroupSession {
                            tabs: vec![PaneSession {
                                path: Some(PathBuf::from("/home/user/café.md")),
                                ..Default::default()
                            }],
                            active: 0,
                        },
                        PaneGroupSession::default(),
                    ],
                }],
            },
            ..Session::default()
        };
        let loaded = decode(&encode(&s).expect("encode")).expect("decode");
        assert_eq!(loaded.active_vault, s.active_vault);
        let vault = loaded.vaults.get(&root).expect("vault entry");
        assert_eq!(
            vault.panes[0].tabs[0].path,
            Some(PathBuf::from("/home/user/café.md"))
        );
        assert_eq!(
            vault.expanded,
            vec![PathBuf::from("/home/user/notità/日本語/café")]
        );
    }

    #[test]
    fn multi_tab_vault_round_trips() {
        // A vault whose active pane holds several tabs at a non-zero active index
        // survives the codec, tabs, expanded folders and all.
        let loaded = decode(&encode(&sample()).expect("encode")).expect("decode");
        let notes = loaded
            .vaults
            .get(Path::new("/home/user/notes"))
            .expect("vault");
        assert_eq!(notes.panes[0].tabs.len(), 2);
        assert_eq!(notes.panes[0].active, 1);
        assert_eq!(notes.panes[1].tabs.len(), 1);
        assert_eq!(notes.expanded.len(), 2);
        assert_eq!(loaded, sample());
    }

    #[test]
    fn vault_prefs_round_trip_per_vault() {
        let loaded = decode(&encode(&sample()).expect("encode")).expect("decode");
        // Each vault keeps its own state, the inactive one included: the expanded
        // folders and the open tabs both travel with the root.
        let work = loaded
            .vaults
            .get(Path::new("/home/user/work"))
            .expect("vault");
        assert_eq!(
            work.panes[0].tabs[0].path,
            Some(PathBuf::from("/home/user/work/spec.md"))
        );
        assert_eq!(work.expanded, [PathBuf::from("/home/user/work")]);
    }

    /// Encode a session the way v6 to v12 did. Kept as a literal transcription of the
    /// old writers so the migrations are tested against the real historical bytes, and
    /// so a later change to [`encode`] cannot quietly redefine what an old file means.
    /// Every vault's folder filter, which v11 dropped, is written as hiding.
    fn encode_old(s: &Session, version: u8) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(version);
        out.extend_from_slice(&s.window.0.to_le_bytes());
        out.extend_from_slice(&s.window.1.to_le_bytes());
        out.extend_from_slice(&s.tree_width.to_le_bytes());
        out.extend_from_slice(&s.split_ratio.to_le_bytes());
        out.push(u8::from(s.tree_visible));
        out.push(u8::from(s.second_open));
        out.push(s.focus.tag());
        if version >= 12 {
            out.extend_from_slice(&s.note_style.text_percent.to_le_bytes());
            out.extend_from_slice(&s.note_style.padding.to_le_bytes());
        }
        write_opt_path(&mut out, s.active_vault.as_deref()).expect("path");
        out.extend_from_slice(&(s.vaults.vaults.len() as u32).to_le_bytes());
        for vault in &s.vaults.vaults {
            write_path(&mut out, &vault.root).expect("path");
            if version < 11 {
                out.push(0);
            }
            out.extend_from_slice(&(vault.expanded.len() as u32).to_le_bytes());
            for dir in &vault.expanded {
                write_path(&mut out, dir).expect("path");
            }
            for pane in &vault.panes {
                out.extend_from_slice(&(pane.tabs.len() as u32).to_le_bytes());
                for tab in &pane.tabs {
                    write_opt_path(&mut out, tab.path.as_deref()).expect("path");
                    out.extend_from_slice(&tab.cursor.to_le_bytes());
                    out.extend_from_slice(&tab.scroll_y.to_le_bytes());
                    if version >= 7 {
                        out.extend_from_slice(&(tab.folds.len() as u32).to_le_bytes());
                        for line in &tab.folds {
                            out.extend_from_slice(&line.to_le_bytes());
                        }
                    }
                    if version >= 8 {
                        out.push(hold_byte(tab.hold));
                    }
                }
                out.extend_from_slice(&pane.active.to_le_bytes());
            }
        }
        out.extend_from_slice(&(s.rail.len() as u32).to_le_bytes());
        for chip in &s.rail {
            write_path(&mut out, &chip.root).expect("path");
            out.extend_from_slice(&chip.color.to_le_bytes());
            write_icon(&mut out, chip.icon.as_ref()).expect("icon");
        }
        if version >= 10 {
            out.extend_from_slice(&(s.recent.iter().len() as u32).to_le_bytes());
            for command in s.recent.iter() {
                write_command(&mut out, command).expect("command");
            }
        }
        out
    }

    #[test]
    fn a_v6_state_file_still_loads_and_opens_unfolded() {
        // Adding folds must not cost anyone their session. A v6 file decodes with
        // every field it did carry intact, and its tabs simply open unfolded.
        let mut want = sample();
        for vault in &mut want.vaults.vaults {
            for pane in &mut vault.panes {
                for tab in &mut pane.tabs {
                    tab.folds.clear();
                    tab.hold = Hold::Open;
                }
            }
        }
        want.recent = RecentCommands::default();
        want.note_style = NoteStyle::default();
        let loaded = decode(&encode_old(&sample(), 6)).expect("a v6 file must still decode");
        assert_eq!(loaded, want);
    }

    #[test]
    fn a_v6_file_rewrites_as_v7() {
        // Reading old and writing new: what a v6 file becomes after one save.
        let loaded = decode(&encode_old(&sample(), 6)).expect("decode v6");
        let rewritten = encode(&loaded).expect("encode");
        assert_eq!(rewritten[4], VERSION, "saves write the current version");
        assert_eq!(decode(&rewritten).expect("decode v7"), loaded);
    }

    /// Where the recent commands start in the encoded form of `s`, the last thing in
    /// the file.
    fn recent_at(s: &Session, bytes: &[u8]) -> usize {
        let names = s.recent.iter().map(|c| match c {
            Command::Ai(label) => label.len(),
            Command::CustomPrompt => 0,
            Command::Vault(root) => root.as_os_str().len(),
        });
        bytes.len() - 4 - names.map(|len| 3 + len).sum::<usize>()
    }

    #[test]
    fn a_v9_state_file_still_loads_with_no_recent_commands() {
        // v9 ended at the rail.
        let want = Session {
            recent: RecentCommands::default(),
            note_style: NoteStyle::default(),
            ..sample()
        };
        let loaded = decode(&encode_old(&sample(), 9)).expect("a v9 file must still decode");
        assert_eq!(loaded, want);
    }

    #[test]
    fn a_v10_state_file_still_loads_past_its_folder_filters() {
        let want = Session {
            note_style: NoteStyle::default(),
            ..sample()
        };
        let loaded = decode(&encode_old(&sample(), 10)).expect("a v10 file must still decode");
        assert_eq!(loaded, want);
    }

    #[test]
    fn a_v11_state_file_still_loads_with_notes_in_their_built_in_style() {
        let want = Session {
            note_style: NoteStyle::default(),
            ..sample()
        };
        let loaded = decode(&encode_old(&sample(), 11)).expect("a v11 file must still decode");
        assert_eq!(loaded, want);
    }

    #[test]
    fn a_v12_state_file_still_loads_with_its_headings_the_size_they_were() {
        let mut want = sample();
        want.note_style.heading_percent = want.note_style.text_percent;
        let loaded = decode(&encode_old(&sample(), 12)).expect("a v12 file must still decode");
        assert_eq!(loaded, want);
    }

    #[test]
    fn a_recent_command_of_an_unknown_kind_is_dropped_and_the_rest_kept() {
        let s = sample();
        let mut bytes = encode(&s).expect("encode");
        let first_tag = recent_at(&s, &bytes) + 4;
        bytes[first_tag] = 200;
        let loaded = decode(&bytes).expect("decode");
        let kept: Vec<&Command> = loaded.recent.iter().collect();
        assert_eq!(
            kept,
            [
                &Command::CustomPrompt,
                &Command::Ai("Summarize".to_string())
            ]
        );
        assert_eq!(loaded.rail, s.rail);
    }

    #[test]
    fn a_state_file_cannot_ask_for_more_recent_commands_than_the_cap() {
        let s = Session::default();
        let mut bytes = encode(&s).expect("encode");
        bytes.truncate(recent_at(&s, &bytes));
        let count = MAX_RECENT as u32 * 3;
        bytes.extend_from_slice(&count.to_le_bytes());
        for i in 0..count {
            write_command(&mut bytes, &Command::Ai(i.to_string())).expect("write");
        }
        let loaded = decode(&bytes).expect("decode");
        assert_eq!(loaded.recent.iter().len(), MAX_RECENT);
        assert_eq!(loaded.recent.rank(&Command::Ai("0".to_string())), 0);
    }

    #[test]
    fn a_version_outside_the_supported_range_is_refused() {
        // Too old to understand and newer than this build: both fall back to
        // defaults rather than misreading the bytes.
        let mut old = encode(&sample()).expect("encode");
        old[4] = MIN_VERSION - 1;
        assert!(decode(&old).is_err());
        let mut future = encode(&sample()).expect("encode");
        future[4] = VERSION + 1;
        assert!(decode(&future).is_err());
    }

    #[test]
    fn a_tabs_folds_survive_the_codec() {
        let loaded = decode(&encode(&sample()).expect("encode")).expect("decode");
        let notes = loaded
            .vaults
            .get(Path::new("/home/user/notes"))
            .expect("vault");
        assert_eq!(notes.panes[0].tabs[0].folds, vec![3, 17, 40]);
        assert!(notes.panes[0].tabs[1].folds.is_empty());
    }

    #[test]
    fn a_persisted_fold_list_is_capped() {
        // A state file cannot make a tab carry an unbounded fold set.
        let mut s = sample();
        s.vaults.vaults[0].panes[0].tabs[0].folds = (0..MAX_FOLDS as u32 * 2).collect();
        let loaded = decode(&encode(&s).expect("encode")).expect("decode");
        let notes = loaded
            .vaults
            .get(Path::new("/home/user/notes"))
            .expect("vault");
        assert_eq!(notes.panes[0].tabs[0].folds.len(), MAX_FOLDS);
    }

    #[test]
    fn setting_a_vaults_layout_replaces_that_vaults_entry_only() {
        let mut prefs = sample().vaults;
        let [notes, work, other] =
            ["/home/user/notes", "/home/user/work", "/home/user/other"].map(Path::new);
        prefs.set_layout(notes, vec![notes.join("new")], Default::default());
        prefs.set_layout(other, vec![other.join("a")], Default::default());
        // The existing entry is updated in place, the new vault appended, and the
        // untouched vault left alone.
        assert_eq!(prefs.vaults.len(), 3);
        let expanded = |root| prefs.get(root).map(|v| v.expanded.clone());
        assert_eq!(expanded(notes), Some(vec![notes.join("new")]));
        assert_eq!(expanded(other), Some(vec![other.join("a")]));
        assert_eq!(prefs.get(work), sample().vaults.get(work));
    }

    #[test]
    fn sanitize_clamps_a_degenerate_layout() {
        let s = Session {
            tree_width: 5,
            split_ratio: 9.0,
            window: (10, 999_999),
            note_style: NoteStyle {
                text_percent: 0,
                heading_percent: 0,
                padding: 99_999,
            },
            ..Session::default()
        }
        .sanitized();
        assert_eq!(s.note_style, s.note_style.sanitized());
        assert_ne!(s.note_style.text_percent, 0);
        assert_eq!(s.tree_width, 120);
        assert_eq!(s.split_ratio, 0.9);
        assert_eq!(s.window, (400, 16384));
    }

    #[test]
    fn sanitize_leaves_a_sane_window_alone() {
        let s = Session {
            window: (1280, 800),
            ..Session::default()
        }
        .sanitized();
        assert_eq!(s.window, (1280, 800));
    }

    /// A vault rooted at `root` whose active pane holds the single tab `tab`.
    pub(crate) fn vault_with(root: &str, tab: &str) -> VaultSession {
        VaultSession {
            root: PathBuf::from(root),
            expanded: Vec::new(),
            panes: [
                PaneGroupSession {
                    tabs: vec![PaneSession {
                        path: Some(PathBuf::from(tab)),
                        ..Default::default()
                    }],
                    active: 0,
                },
                PaneGroupSession::default(),
            ],
        }
    }

    /// A session active on `root`, carrying the given vault entries.
    pub(crate) fn session_on(root: &str, vaults: Vec<VaultSession>) -> Session {
        Session {
            active_vault: Some(PathBuf::from(root)),
            vaults: VaultPrefs { vaults },
            ..Session::default()
        }
    }

    /// The first tab's path of `root`'s vault in `session`, as a string.
    pub(crate) fn tab_of(session: &Session, root: &str) -> String {
        session
            .vaults
            .get(Path::new(root))
            .and_then(|v| v.panes[0].tabs.first())
            .and_then(|t| t.path.as_ref())
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    }

    #[test]
    fn merge_replaces_only_the_incoming_active_vault() {
        // Disk has two vaults; the saver is active on the first and holds a stale
        // copy of the second. The merge takes the saver's first vault and keeps the
        // disk's second, so the other vault's tabs are never overwritten.
        let disk = session_on(
            "/x",
            vec![
                vault_with("/x", "/x/old.md"),
                vault_with("/y", "/y/live.md"),
            ],
        );
        let incoming = session_on(
            "/x",
            vec![
                vault_with("/x", "/x/new.md"),
                vault_with("/y", "/y/stale.md"),
            ],
        );
        let merged = merged_session(&disk, &incoming);
        assert_eq!(tab_of(&merged, "/x"), "/x/new.md");
        assert_eq!(tab_of(&merged, "/y"), "/y/live.md");
    }

    #[test]
    fn merge_takes_window_fields_from_the_saver() {
        let disk = Session {
            window: (100, 100),
            ..session_on("/x", vec![vault_with("/x", "/x/a.md")])
        };
        let incoming = Session {
            window: (1600, 900),
            focus: Focus::Tree,
            note_style: sample().note_style,
            ..session_on("/x", vec![vault_with("/x", "/x/a.md")])
        };
        let merged = merged_session(&disk, &incoming);
        assert_eq!(merged.window, (1600, 900));
        assert_eq!(merged.note_style, sample().note_style);
        assert_eq!(merged.focus, Focus::Tree);
    }

    #[test]
    fn merge_adds_a_vault_absent_from_disk() {
        let disk = Session::default();
        let incoming = session_on("/fresh", vec![vault_with("/fresh", "/fresh/note.md")]);
        let merged = merged_session(&disk, &incoming);
        assert_eq!(merged.active_vault, Some(PathBuf::from("/fresh")));
        assert_eq!(tab_of(&merged, "/fresh"), "/fresh/note.md");
    }

    /// A rail arrangement of `roots`, each chip wearing a color of its own.
    pub(crate) fn rail_of(roots: &[&str]) -> Vec<RailVault> {
        roots
            .iter()
            .enumerate()
            .map(|(i, root)| RailVault {
                root: PathBuf::from(root),
                color: i as u32,
                icon: None,
            })
            .collect()
    }

    #[test]
    fn a_hand_edited_rail_is_sanitized() {
        // The two ways a hand-edited rail could confuse the painter: a color with
        // something in the byte the format does not use, and a vault named twice,
        // which would arrange two chips for one vault.
        let session = Session {
            rail: vec![
                RailVault {
                    root: PathBuf::from("/x"),
                    color: 0xffab_cdef,
                    icon: None,
                },
                RailVault {
                    root: PathBuf::from("/x"),
                    color: 0x0011_2233,
                    icon: None,
                },
                RailVault {
                    root: PathBuf::from("/y"),
                    color: 0x0044_5566,
                    icon: None,
                },
            ],
            ..Session::default()
        };
        let clean = session.sanitized();
        assert_eq!(clean.rail.len(), 2, "the repeated vault is dropped");
        assert_eq!(
            clean.rail[0].color, 0x00ab_cdef,
            "the top byte is masked off"
        );
        assert_eq!(
            clean.rail[0].root,
            PathBuf::from("/x"),
            "the first one stands"
        );
        assert_eq!(clean.rail[1].root, PathBuf::from("/y"));
    }

    #[test]
    fn merge_takes_the_savers_whole_rail() {
        // The rail describes the saver's own window, so it crosses whole: half of one
        // arrangement and half of another is not an arrangement.
        let disk = Session {
            rail: rail_of(&["/x", "/y", "/z"]),
            ..Session::default()
        };
        let mut incoming = session_on("/x", vec![]);
        incoming.rail = rail_of(&["/z", "/y", "/x"]);
        let merged = merged_session(&disk, &incoming);
        assert_eq!(merged.rail, incoming.rail);
    }

    #[test]
    fn merge_takes_the_savers_recent_commands() {
        let disk = sample();
        let mut incoming = session_on("/x", vec![]);
        incoming.recent.used(Command::Ai("Summarize".to_string()));
        assert_eq!(merged_session(&disk, &incoming).recent, incoming.recent);
    }
}
