//! App configuration, gathered in one place. [`Config::default`] holds the
//! built-in values and [`parse`] lays over them what the config file names, which
//! the state lane reads at startup.
//!
//! The file is `$XDG_CONFIG_HOME/bnknotes/config` (else `~/.config/bnknotes/config`),
//! in a line-based format: one `field value` per line, `#` comments and blank
//! lines ignored, and a repeating field accumulating:
//!
//! ```text
//! # bnknotes config
//! vault ~/notes
//! vault ~/work/journal
//! font Source Serif 4
//! font serif
//! ui_font Inter
//! code_font Fira Code
//! fallback_font Symbols Nerd Font
//! emoji_font Noto Color Emoji
//! font_size 16
//! ai off
//! ai provider codex
//! primary_selection off
//! folders_without_notes off
//! ```
//!
//! Nothing here is fatal: a missing, oversized, or unreadable file leaves the
//! defaults standing, and a line that cannot be used is reported as a [`Problem`]
//! while the rest apply, because a bad config must never stop the editor opening.
//!
//! The one write is the rail's "Save as vault", made on the state lane. It appends
//! a [`vault_line`] to the file as it is on disk rather than re-encoding the config,
//! so the comments, the ordering, and any field this version does not know all
//! survive.
//!
//! This module also owns the [`Default`] for the portable [`FontConfig`] type,
//! since which fonts to ask for is this app's choice.

use std::ffi::OsStr;
use std::fmt;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

use crate::icon::{ChipPx, VaultIcon};
use crate::platform::error::{Error, Result};
use crate::platform::freetype::FontConfig;
use crate::theme::VAULT_COLORS;

pub(crate) const FILENAME: &str = "config";
/// In the state folder, flock'd while a vault is appended so two bnknotes saving a
/// vault at once serialize their read-append-write.
pub(crate) const LOCK_FILENAME: &str = "config.lock";

/// Largest config file read or appended to. The config is a handful of short
/// lines; anything this size is not one, and refusing to load it beats reading a
/// pasted note into memory line by line.
pub(crate) const CONFIG_MAX_BYTES: u64 = 64 * 1024;

/// Most vaults the config can name. The rail draws them in one column, and the
/// list is input-fed, so it is bounded on the way in rather than truncated after.
pub(crate) const MAX_VAULTS: usize = 64;

/// Most families one font list takes. Each costs fontconfig queries at startup.
pub(crate) const MAX_FAMILIES: usize = 16;

/// Most problems reported for one config, so a note saved over it does not flood the log.
const MAX_PROBLEMS: usize = 20;

/// The device-pixel sizes the interface's text can take, whether the display's scale or
/// the user picks one.
pub(crate) const FONT_SIZE_RANGE: RangeInclusive<u32> = 6..=72;

/// A notes vault: a root directory the editor roots its file tree and every note
/// reference (images, wikilink embeds) against. Its name is the last component of
/// the path.
///
/// The chip the vault rail shows for it is the rest: a color and the initials
/// drawn on it. [`Vault::new`] derives both, so a vault is a path plus where it
/// came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Vault {
    pub path: PathBuf,
    /// The rail chip's fill (0x00RRGGBB).
    pub color: u32,
    /// What the chip says: the first two characters of the vault's name, upper
    /// case. Derived once here rather than per frame.
    pub initials: String,
    /// Whether the config file names this vault, which decides both how the rail
    /// draws its chip and whether the chip offers to save it.
    pub kind: VaultKind,
    /// The picture the chip wears, if it was given one, and the square of it shown.
    pub icon: Option<VaultIcon>,
    /// The keys that picture's baked bitmaps are drawn under, `None` until they are
    /// baked (see the app's icon syncing). Derived, like the initials, rather than
    /// worked out per frame: a chip is drawn far more often than its icon changes.
    pub icon_keys: Option<IconKeys>,
    /// Counts the pictures this chip has worn, so a bake asked for one it has since
    /// put down is known when it lands.
    pub icon_epoch: u64,
    /// The bake in flight: the picture's epoch and the chip size it was asked at.
    pub baking: Option<(u64, ChipPx)>,
    /// The last paste or clear asked for this chip. An answer to an earlier one is
    /// dropped, since the later one decides the picture.
    pub icon_op: u64,
    /// How far the chip has grown from its resting size (0) to the active vault's (1).
    pub grown: f32,
}

/// What a chip's picture is drawn from: the bitmap it wears, and the one it wears
/// under the pointer, which is the same square of the same picture taken closer in.
///
/// Two bitmaps rather than one sampled two ways, because a chip's rounded corners
/// are baked into its picture's own alpha: drawing a smaller part of one bitmap
/// would leave the corners cut flat where the zoom crossed them, so each is rounded
/// as itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IconKeys {
    pub rest: String,
    pub hover: String,
}

/// Where a vault in the rail came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultKind {
    /// The config file names it: it is in the rail at every launch, and its chip
    /// is drawn solid.
    Saved,
    /// A directory opened from the command line (`bnknotes .`) that the config
    /// does not name. It rides in the rail for this session only, drawn as an
    /// outline, until its context menu saves it into the config.
    Temporary,
}

impl Vault {
    /// The vault at `path`, wearing `color`, with the initials its name gives and no
    /// picture yet.
    pub fn new(path: PathBuf, color: u32, kind: VaultKind) -> Self {
        Self {
            initials: vault_initials(&path),
            color,
            path,
            kind,
            icon: None,
            icon_keys: None,
            icon_epoch: 0,
            baking: None,
            icon_op: 0,
            grown: 0.0,
        }
    }

    /// Give the chip `icon` (or take its picture away with `None`), dropping the
    /// baked bitmaps' keys so the next frame bakes the new one.
    pub fn set_icon(&mut self, icon: Option<VaultIcon>) {
        self.icon = icon;
        self.icon_keys = None;
        self.icon_epoch += 1;
        self.baking = None;
    }

    /// The picture to bake at px and its epoch, when the chip wears one with no
    /// bitmaps and no bake of it at px is in flight.
    pub fn bake_wanted(&self, px: ChipPx) -> Option<(&VaultIcon, u64)> {
        let icon = self.icon.as_ref()?;
        let wanted = self.icon_keys.is_none() && self.baking != Some((self.icon_epoch, px));
        wanted.then_some((icon, self.icon_epoch))
    }

    pub fn bake_sent(&mut self, epoch: u64, px: ChipPx) {
        self.baking = Some((epoch, px));
    }

    /// A bake answered for the picture of epoch at px, with the chips now at now.
    /// True when it is the picture the chip wears at the size it is drawn and the
    /// chip has no bitmaps yet.
    pub fn bake_landed(&mut self, epoch: u64, px: ChipPx, now: ChipPx) -> bool {
        if self.baking == Some((epoch, px)) {
            self.baking = None;
        }
        self.icon.is_some() && self.icon_keys.is_none() && epoch == self.icon_epoch && px == now
    }
}

/// A color for a new chip: the first in [`VAULT_COLORS`] that no chip in the rail
/// wears yet, else (once every color is spoken for) the one position `i` lands on.
///
/// Handing out the unused colors first is the whole job of the color: a rail of
/// eight or fewer has no two chips that look alike, so a glance tells them apart.
/// Past eight the palette wraps and two vaults share a color, told apart by their
/// initials. A color is dealt once and then remembered (see [`crate::store`]),
/// because the rail can be dragged into any order and a color re-derived from a
/// chip's position would repaint every chip a drag passed.
pub fn deal_color(taken: &[u32], i: usize) -> u32 {
    VAULT_COLORS
        .iter()
        .copied()
        .find(|c| !taken.contains(c))
        .unwrap_or(VAULT_COLORS[i % VAULT_COLORS.len()])
}

/// The saved vaults for `paths`, in the order given, each dealt a color.
pub fn vaults(paths: impl IntoIterator<Item = PathBuf>) -> Vec<Vault> {
    let mut taken: Vec<u32> = Vec::new();
    paths
        .into_iter()
        .enumerate()
        .map(|(i, path)| {
            let color = deal_color(&taken, i);
            taken.push(color);
            Vault::new(path, color, VaultKind::Saved)
        })
        .collect()
}

/// The initials a vault's chip shows: the first two characters of its name, upper
/// case. A one-character name gives one letter. A character that upper-cases into
/// several (the German ß into SS) keeps its first, so two characters in are always
/// two out and the chip cannot overflow its square.
pub fn vault_initials(path: &Path) -> String {
    vault_name(path)
        .chars()
        .take(2)
        .filter_map(|c| c.to_uppercase().next())
        .collect()
}

/// The display name for a vault root shown in the top bar: the final path
/// component, or the whole path when it has none (a filesystem root). Takes a
/// path so the app can name the active vault straight from the file tree's root.
pub fn vault_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|s| s.to_str())
        .or_else(|| path.to_str())
        .unwrap_or("vault")
}

/// The folders bnknotes keeps files in. config holds the config file and nothing
/// else, so it can be shared between machines. state holds what the editor writes for
/// itself. One the environment names no place for is None, and nothing is kept in it.
#[derive(Clone, Debug, Default)]
pub struct Dirs {
    pub config: Option<PathBuf>,
    pub state: Option<PathBuf>,
}

impl Dirs {
    /// bnknotes in $XDG_CONFIG_HOME and $XDG_STATE_HOME, or in ~/.config and
    /// ~/.local/state without them.
    pub fn from_environment() -> Self {
        let var = |name| std::env::var_os(name).map(PathBuf::from);
        Self {
            config: app_dir(var("XDG_CONFIG_HOME"), var("HOME"), ".config"),
            state: app_dir(var("XDG_STATE_HOME"), var("HOME"), ".local/state"),
        }
    }

    pub(crate) fn config(&self) -> Result<&Path> {
        self.config
            .as_deref()
            .ok_or_else(|| Error::msg("no XDG_CONFIG_HOME or HOME to keep it in"))
    }

    pub(crate) fn state(&self) -> Result<&Path> {
        self.state
            .as_deref()
            .ok_or_else(|| Error::msg("no XDG_STATE_HOME or HOME to keep it in"))
    }
}

/// The bnknotes folder in base, or in home's in_home without one. A path that is not
/// absolute counts as not set, as the base directory specification asks.
fn app_dir(base: Option<PathBuf>, home: Option<PathBuf>, in_home: &str) -> Option<PathBuf> {
    let absolute = |dir: &PathBuf| dir.is_absolute();
    let base = base
        .filter(absolute)
        .or_else(|| Some(home.filter(absolute)?.join(in_home)))?;
    Some(base.join("bnknotes"))
}

/// A path from the config file or the command line made absolute without touching
/// the filesystem. Links and .. stay as written; the real location is resolved
/// once the window is up. A path with no absolute form is kept as given.
pub fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// A config line that could not be used, by its number from 1, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Problem {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.line, self.message)
    }
}

/// Parse config text into a config and the lines that could not be used, at most
/// [`MAX_PROBLEMS`] of them. A field with no usable line keeps its default.
pub(crate) fn parse(text: &str) -> (Config, Vec<Problem>) {
    let mut config = Config::default();
    let mut paths = Vec::new();
    let mut set = FontListsSet::default();
    let mut problems = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let used = match line.split_once(char::is_whitespace) {
            Some(("vault", path)) => add_vault_path(&mut paths, path.trim()),
            Some((field, value)) => apply(&mut config, &mut set, field, value.trim()),
            None => Err(format!("{line:?} has no value")),
        };
        if let Err(message) = used
            && problems.len() < MAX_PROBLEMS
        {
            problems.push(Problem {
                line: i + 1,
                message,
            });
        }
    }
    config.vaults = vaults(paths);
    (config, problems)
}

/// Which font lists the file has named so far. The first line of a list replaces the
/// built-in one, and the lines after it add to it, so the file reads as the order of
/// preference it is.
#[derive(Default)]
struct FontListsSet {
    text: bool,
    ui: bool,
    code: bool,
    fallback: bool,
    emoji: bool,
}

/// Set field in config to value, or say why it cannot be used. Vault lines are handled
/// by the caller, since a # in a path is part of the path and not a comment.
fn apply(
    config: &mut Config,
    set: &mut FontListsSet,
    field: &str,
    value: &str,
) -> std::result::Result<(), String> {
    let value = strip_comment(value);
    if value.is_empty() {
        return Err(format!("{field:?} has no value"));
    }
    let fonts = &mut config.fonts;
    match field {
        "font" => add_family(&mut fonts.families, &mut set.text, value)?,
        "ui_font" => add_family(&mut fonts.ui, &mut set.ui, value)?,
        "code_font" => add_family(&mut fonts.code, &mut set.code, value)?,
        "fallback_font" => add_family(&mut fonts.fallback, &mut set.fallback, value)?,
        "emoji_font" => add_family(&mut fonts.emoji, &mut set.emoji, value)?,
        "font_size" => {
            let (least, most) = (FONT_SIZE_RANGE.start(), FONT_SIZE_RANGE.end());
            let px = value.parse().ok().filter(|px| FONT_SIZE_RANGE.contains(px));
            config.font_size = Some(px.ok_or_else(|| {
                format!("font_size {value:?} is not a whole number from {least} to {most}")
            })?);
        }
        "ai" => match value {
            "provider claude" => config.ai.provider = crate::ai::Provider::Claude,
            "provider codex" => config.ai.provider = crate::ai::Provider::Codex,
            _ => config.ai.enabled = switch(field, value)?,
        },
        "primary_selection" => config.primary_selection = switch(field, value)?,
        "folders_without_notes" => config.folders_without_notes = switch(field, value)?,
        _ => return Err(format!("unknown field {field:?}, skipped")),
    }
    Ok(())
}

/// Add a family to a font list, clearing the built-in list for the file's first.
fn add_family(
    list: &mut Vec<String>,
    set: &mut bool,
    family: &str,
) -> std::result::Result<(), String> {
    if !std::mem::replace(set, true) {
        list.clear();
    }
    if list.len() >= MAX_FAMILIES {
        return Err(format!(
            "{family:?} is one more than the {MAX_FAMILIES} fonts a list takes"
        ));
    }
    list.push(family.to_string());
    Ok(())
}

/// Drop a comment after a value: a # with white space, or an end, on both sides.
fn strip_comment(value: &str) -> &str {
    let spaced = |c: Option<char>| c.is_none_or(char::is_whitespace);
    value
        .match_indices('#')
        .find(|&(at, _)| {
            spaced(value[..at].chars().next_back()) && spaced(value[at + 1..].chars().next())
        })
        .map_or(value, |(at, _)| value[..at].trim_end())
}

/// The field and value each line of a config names, in file order. The first
/// whitespace run splits them, so a value may hold spaces of its own.
fn fields(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once(char::is_whitespace))
        .map(|(field, value)| (field, value.trim()))
}

/// An on or off value.
fn switch(field: &str, value: &str) -> std::result::Result<bool, String> {
    match value {
        "on" | "true" => Ok(true),
        "off" | "false" => Ok(false),
        _ => Err(format!("{field} {value:?} is not on or off")),
    }
}

/// The vault paths a config's text names, in file order: made absolute,
/// deduplicated, and capped at MAX_VAULTS. The parse and the append share it, so
/// the append knows whether a vault is already named before it adds one.
pub(crate) fn vault_paths(text: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for (_, value) in fields(text).filter(|(field, _)| *field == "vault") {
        if add_vault_path(&mut paths, value).is_err() {
            break;
        }
    }
    paths
}

/// Add the path of a vault line, once, or say why it cannot be.
fn add_vault_path(paths: &mut Vec<PathBuf>, value: &str) -> std::result::Result<(), String> {
    let path = absolute(&expand_tilde(value));
    if paths.contains(&path) {
        return Ok(());
    }
    if paths.len() >= MAX_VAULTS {
        return Err(format!(
            "{value:?} is one more than the {MAX_VAULTS} vaults the rail takes"
        ));
    }
    paths.push(path);
    Ok(())
}

/// The `vault <path>` line for `vault`, or an error when the path cannot survive a
/// round trip through the line format: the format has no escaping, so a path that
/// is not UTF-8, or that a newline or edge whitespace would break or trim, has no
/// line that reads back as the same path.
pub(crate) fn vault_line(vault: &Path) -> Result<String> {
    let path = vault
        .to_str()
        .ok_or_else(|| Error::msg("cannot save a vault whose path is not valid UTF-8"))?;
    if path.is_empty() || path.trim() != path || path.contains('\n') {
        return Err(Error::msg(
            "cannot save a vault whose path holds a line break or leading/trailing spaces",
        ));
    }
    Ok(format!("vault {path}\n"))
}

/// Expand a leading `~/` (or a bare `~`) to the user's home directory; any other
/// path passes through unchanged. Keeps the vault paths in the config file short.
pub fn expand_tilde(path: &str) -> PathBuf {
    expand_tilde_in(
        path,
        std::env::var_os("HOME")
            .filter(|s| !s.is_empty())
            .as_deref(),
    )
}

/// The pure core of [`expand_tilde`], taking the home directory explicitly so it
/// can be tested with and without one, rather than mutating the process HOME.
fn expand_tilde_in(path: &str, home: Option<&OsStr>) -> PathBuf {
    match home {
        Some(h) if path == "~" => PathBuf::from(h),
        Some(h) => match path.strip_prefix("~/") {
            Some(rest) => Path::new(h).join(rest),
            None => PathBuf::from(path),
        },
        None => PathBuf::from(path),
    }
}

/// The editor's configurable settings: the built-in defaults, with what the config
/// file names laid over them by [`parse`].
#[derive(Clone, Debug)]
pub struct Config {
    /// Which fonts the editor opens for the notes, their code and the interface.
    pub fonts: FontConfig,
    /// The interface's text size in device pixels, whatever the display's scale. None
    /// takes the built-in size at that scale.
    pub font_size: Option<u32>,
    /// Mask gamma applied to glyph coverage in the fragment shader. Linear-light
    /// compositing renders light-on-dark text heavier than the gamma-space stacks
    /// beside it; raising coverage to this power thins the anti-aliased edges back
    /// to a matching weight. Higher is thinner; 1.0 disables it.
    pub glyph_coverage_gamma: f32,
    /// The same mask gamma for a fenced block's glyphs. A block renders a step
    /// smaller on the code panel, where its thin monospace stems are almost all
    /// anti-aliased edge, so the prose thinning leaves them faint; a gentler value
    /// keeps a block as crisp as the prose beside it. Higher is thinner. An inline
    /// code span is not covered: it renders at the prose size inside a line of
    /// prose, so it takes [`Self::glyph_coverage_gamma`] and reads at the weight of
    /// its own sentence.
    pub code_glyph_coverage_gamma: f32,
    /// Line height as a multiple of the font size, the CSS model. Each line box is
    /// grown to at least this many times its size (never below the font's own line
    /// height), and the extra space falls below the text. The default is 1.5.
    pub line_height_scale: f32,
    /// Caret motion: whether the caret eases toward its target and how it feels.
    pub caret: CaretConfig,
    /// The configured vaults, in priority order. The first is the default active
    /// vault when the session has no valid remembered one; the active vault roots
    /// the file tree and every note reference.
    pub vaults: Vec<Vault>,
    /// AI text actions: the settings for the subscription-backed transforms offered
    /// over a selection.
    pub ai: AiConfig,
    /// Whether text selected in a note is offered to other programs, and a middle
    /// click pastes what was last selected anywhere.
    pub primary_selection: bool,
    /// Whether the file tree lists folders holding no note anywhere beneath them.
    pub folders_without_notes: bool,
}

/// AI text-action settings: whether the feature is offered and which backend runs it.
/// The action table itself lives in [`crate::ai`] as a built-in until there is a
/// reason to name it here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AiConfig {
    /// Whether the context menu offers AI transforms over a selection. On by default;
    /// each action still runs only on an explicit click, and hands the selection to a
    /// local tool that sends it to the provider's cloud model, so a user who would
    /// rather it never leave the machine turns it off with `ai off` in the config.
    pub enabled: bool,
    /// The command-line tool that runs the transforms (`ai provider claude` or
    /// `ai provider codex`). Claude by default.
    pub provider: crate::ai::Provider,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            provider: crate::ai::Provider::Claude,
        }
    }
}

/// Caret motion settings: one master toggle plus the knobs that shape the motion.
/// When [`Self::animate`] is off the caret snaps cell to cell.
#[derive(Clone, Copy, Debug)]
pub struct CaretConfig {
    /// Whether keyboard-driven moves ease the caret toward its target and stretch it
    /// along the way. Covers typing, Enter, and navigation; mouse clicks and reflows
    /// always snap regardless of this flag.
    pub animate: bool,
    /// Exponential decay constant, 1/second, for the edge leading the caret's travel.
    /// Higher is snappier; this sets the overall speed.
    pub rate: f32,
    /// The trailing edge's share of `rate`, in 0..1. The trailing edge eases at
    /// `rate * spring`, so it lags the leading edge and the box stretches along the
    /// caret's path. Lower is a longer, more visible smear; 1.0 is a rigid bar with no
    /// stretch.
    pub spring: f32,
    /// Largest animated target distance in caret heights. A larger jump (jump to
    /// end, a click across the document) settles immediately rather than drawing a
    /// document-long streak.
    pub max_jump_lines: f32,
}

impl Default for CaretConfig {
    fn default() -> Self {
        Self {
            // On, to dogfood the smooth caret on real content.
            animate: true,
            // Fast enough to feel snappy while typing, still visibly a smear. Higher
            // shortens the motion; lower makes it lazier.
            rate: 72.0,
            // A pronounced tail so the smear stays visible at the higher rate; 1.0
            // removes the stretch, near 0 is a long comet.
            spring: 0.5,
            // Wide enough that an Enter, Home/End, or a click across a full-width
            // line still animates (a content column is tens of caret heights wide);
            // only a document-spanning jump is farther than this and snaps.
            max_jump_lines: 50.0,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            fonts: FontConfig::default(),
            font_size: None,
            // Around 1.8 undoes the linear-light fattening on its own, and a
            // little above that also matches the browser's edge lightening. 1.5
            // stays under both, so prose keeps some of the fattening: bolder,
            // with edges a little heavier than the browser's.
            glyph_coverage_gamma: 1.5,
            // A fenced block renders at a smaller size where the prose thinning
            // reads as faint, so it takes almost none: 1.0 leaves the coverage
            // untouched.
            code_glyph_coverage_gamma: 1.0,
            line_height_scale: 1.5,
            caret: CaretConfig::default(),
            // No vault until the config names one. Without one, a window opens a
            // vault only when started with a path, as a temporary vault the rail can
            // save.
            vaults: Vec::new(),
            ai: AiConfig::default(),
            primary_selection: true,
            folders_without_notes: true,
        }
    }
}

impl Default for FontConfig {
    fn default() -> Self {
        let names = |list: &[&str]| list.iter().map(|name| (*name).to_string()).collect();
        Self {
            // What the desktop uses for each role.
            families: names(&["sans-serif"]),
            ui: names(&["sans-serif"]),
            code: names(&["monospace"]),
            // fontconfig takes arrows and dingbats from whatever text font ranks first,
            // and private-use icons mean something only in the font that defines them.
            // Older Noto releases spell Symbols 2 without the space.
            fallback: names(&[
                "Noto Sans Symbols",
                "Noto Sans Symbols 2",
                "Noto Sans Symbols2",
                "Symbols Nerd Font",
                "Symbols Nerd Font Mono",
            ]),
            // The alias, then the font it usually names, for a fontconfig without it.
            emoji: names(&["emoji", "Noto Color Emoji"]),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::config::*;
    use crate::platform::test_dir::TestDir;

    #[test]
    fn a_folder_is_named_by_its_variable_then_by_home() {
        let dir = |base: Option<&str>, home: Option<&str>| {
            app_dir(
                base.map(PathBuf::from),
                home.map(PathBuf::from),
                ".local/state",
            )
        };
        let home = Some("/home/user");
        let in_home = Some(PathBuf::from("/home/user/.local/state/bnknotes"));
        assert_eq!(dir(Some("/s"), home), Some(PathBuf::from("/s/bnknotes")));
        assert_eq!(dir(Some("/s"), None), Some(PathBuf::from("/s/bnknotes")));
        // An empty or relative path would follow the folder the editor starts in.
        for unset in [None, Some(""), Some("state")] {
            assert_eq!(dir(unset, home), in_home);
            assert_eq!(dir(unset, None), None);
            assert_eq!(dir(None, unset), None);
        }
    }

    #[test]
    fn expand_tilde_joins_the_home_dir() {
        let home = OsStr::new("/home/user");
        assert_eq!(
            expand_tilde_in("~/notes", Some(home)),
            PathBuf::from("/home/user/notes")
        );
        assert_eq!(
            expand_tilde_in("~/a/b/c", Some(home)),
            PathBuf::from("/home/user/a/b/c")
        );
    }

    #[test]
    fn expand_tilde_handles_a_bare_tilde() {
        assert_eq!(
            expand_tilde_in("~", Some(OsStr::new("/home/user"))),
            PathBuf::from("/home/user")
        );
    }

    #[test]
    fn expand_tilde_leaves_non_tilde_paths_alone() {
        let home = Some(OsStr::new("/home/user"));
        assert_eq!(
            expand_tilde_in("/etc/notes", home),
            PathBuf::from("/etc/notes")
        );
        assert_eq!(
            expand_tilde_in("relative/dir", home),
            PathBuf::from("relative/dir")
        );
        // A tilde mid-path is not a home marker, only a leading one is.
        assert_eq!(expand_tilde_in("a/~/b", home), PathBuf::from("a/~/b"));
    }

    #[test]
    fn expand_tilde_without_a_home_passes_through() {
        assert_eq!(expand_tilde_in("~/notes", None), PathBuf::from("~/notes"));
        assert_eq!(expand_tilde_in("~", None), PathBuf::from("~"));
    }

    #[test]
    fn vault_name_is_the_last_path_component() {
        assert_eq!(vault_name(Path::new("/home/user/notes")), "notes");
    }

    #[test]
    fn vault_name_ignores_a_trailing_slash() {
        // A trailing separator does not hide the final component.
        assert_eq!(vault_name(Path::new("/home/user/work/")), "work");
    }

    #[test]
    fn vault_name_falls_back_to_the_whole_path_at_a_root() {
        assert_eq!(vault_name(Path::new("/")), "/");
    }

    #[test]
    fn default_config_names_no_vault() {
        // A built-in vault would open a folder the user never chose, and one that
        // may not exist.
        assert!(Config::default().vaults.is_empty());
    }

    #[test]
    fn vault_initials_are_the_first_two_letters_upper_cased() {
        assert_eq!(vault_initials(Path::new("/home/user/notes")), "NO");
        assert_eq!(vault_initials(Path::new("/home/user/Work")), "WO");
    }

    #[test]
    fn vault_initials_take_what_a_short_name_has() {
        assert_eq!(vault_initials(Path::new("/home/user/w")), "W");
    }

    #[test]
    fn vault_initials_never_run_past_two_characters() {
        // ß upper-cases into two letters on its own, which must not push the chip to
        // three or swallow the second character's own initial.
        assert_eq!(vault_initials(Path::new("/home/user/ßb")), "SB");
        assert_eq!(vault_initials(Path::new("/home/user/ßß")), "SS");
    }

    #[test]
    fn vault_initials_keep_a_non_latin_name() {
        // A name with no case of its own passes through, rather than emptying the
        // chip: two characters in, two out.
        assert_eq!(vault_initials(Path::new("/home/user/日本語")), "日本");
    }

    /// The vaults for a list of names under one parent.
    fn named(names: &[&str]) -> Vec<Vault> {
        vaults(names.iter().map(|n| PathBuf::from("/home/user").join(n)))
    }

    #[test]
    fn a_configured_vault_carries_its_chip() {
        let vs = named(&["notes"]);
        assert_eq!(vs[0].path, PathBuf::from("/home/user/notes"));
        assert_eq!(vs[0].initials, "NO");
        assert!(VAULT_COLORS.contains(&vs[0].color));
    }

    #[test]
    fn a_full_palette_of_vaults_is_all_different_colors() {
        // The point of the color: no two chips in a configured list look alike, so
        // the rail is glanceable rather than a column of near-identical squares.
        let names = [
            "notes", "work", "journal", "archive", "recipes", "code", "personal", "wiki",
        ];
        assert_eq!(names.len(), VAULT_COLORS.len());
        let colors: std::collections::BTreeSet<u32> =
            named(&names).iter().map(|v| v.color).collect();
        assert_eq!(colors.len(), VAULT_COLORS.len());
    }

    #[test]
    fn vaults_past_the_palette_wrap_rather_than_run_out() {
        let names: Vec<String> = (0..VAULT_COLORS.len() + 2)
            .map(|i| format!("vault{i}"))
            .collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let vs = named(&refs);
        assert_eq!(vs.len(), VAULT_COLORS.len() + 2);
        // The ninth vault comes back round to the first color, not off the end.
        assert_eq!(vs[VAULT_COLORS.len()].color, vs[0].color);
    }

    #[test]
    fn vaults_with_no_paths_configure_nothing() {
        assert!(vaults([]).is_empty());
    }

    #[test]
    fn a_configured_vault_is_saved_not_temporary() {
        assert_eq!(named(&["notes"])[0].kind, VaultKind::Saved);
    }

    fn config(text: &str) -> Config {
        parse(text).0
    }

    /// The lines of a config that could not be used.
    fn refused(text: &str) -> Vec<usize> {
        parse(text).1.into_iter().map(|p| p.line).collect()
    }

    /// The vault paths a parsed config names, which is what every parse test is
    /// really asking about.
    fn parsed(text: &str) -> Vec<PathBuf> {
        config(text).vaults.into_iter().map(|v| v.path).collect()
    }

    #[test]
    fn parse_reads_the_vaults_in_file_order() {
        assert_eq!(
            parsed("vault /home/user/notes\nvault /home/user/work\n"),
            [
                PathBuf::from("/home/user/notes"),
                PathBuf::from("/home/user/work")
            ]
        );
    }

    #[test]
    fn parse_ignores_blank_and_comment_lines() {
        assert_eq!(
            parsed("\n# my vaults\n   \nvault /home/user/notes\n"),
            [PathBuf::from("/home/user/notes")]
        );
    }

    #[test]
    fn parse_tolerates_unknown_fields() {
        // A config written for a later version (or for a knob still living in the
        // source) loads rather than being refused.
        assert_eq!(
            parsed("future_option whatever\nvault /home/user/notes\nmystery 42\n"),
            [PathBuf::from("/home/user/notes")]
        );
    }

    #[test]
    fn parse_tolerates_extra_whitespace() {
        assert_eq!(
            parsed("   vault    /home/user/notes   \n"),
            [PathBuf::from("/home/user/notes")]
        );
    }

    #[test]
    fn parse_keeps_a_vault_path_with_spaces_in_it() {
        // Only the first whitespace run splits the field from its value, so a folder
        // named like prose survives.
        assert_eq!(
            parsed("vault /home/user/My Notes\n"),
            [PathBuf::from("/home/user/My Notes")]
        );
    }

    #[test]
    fn parse_with_no_vault_path_configures_none() {
        for text in ["", "# nothing here\n", "vault\nvault   \n"] {
            assert_eq!(parsed(text), Vec::<PathBuf>::new(), "{text:?}");
        }
    }

    #[test]
    fn parse_drops_a_repeated_vault() {
        assert_eq!(
            parsed("vault /home/user/notes\nvault /home/user/notes\n"),
            [PathBuf::from("/home/user/notes")]
        );
    }

    #[test]
    fn parse_expands_a_tilde_path() {
        let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) else {
            return;
        };
        assert_eq!(
            parsed("vault ~/notes\n"),
            [PathBuf::from(home).join("notes")]
        );
    }

    #[test]
    fn parse_caps_the_vault_list() {
        // The list is input-fed, so it is bounded on the way in: a config naming a
        // thousand vaults cannot grow the rail past the cap.
        let text: String = (0..MAX_VAULTS + 10)
            .map(|i| format!("vault /home/user/v{i}\n"))
            .collect();
        assert_eq!(parsed(&text).len(), MAX_VAULTS);
        assert_eq!(
            refused(&text).len(),
            10,
            "each one past the cap is reported"
        );
    }

    #[test]
    fn parse_makes_a_vault_path_absolute() {
        // A relative path joins the working directory, so a vault rooted there gets a
        // name (not "." or ""), and two spellings of one path are one vault.
        let cwd = std::env::current_dir().expect("a working directory");
        assert_eq!(parsed("vault notes/\n"), [cwd.join("notes")]);
        assert_eq!(
            parsed("vault /home/user/./notes/\nvault /home/user/notes\n"),
            [PathBuf::from("/home/user/notes")]
        );
        // A vault named before it exists is kept, absolute, as written.
        assert_eq!(
            parsed("vault /no/such/vault\n"),
            [PathBuf::from("/no/such/vault")]
        );
    }

    #[test]
    fn parsing_a_config_follows_no_link() {
        let dir = TestDir::new("config-link");
        std::fs::create_dir_all(dir.join("real")).unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(dir.join("real"), &link).unwrap();
        let text = format!("vault {}\n", link.display());
        assert_eq!(parsed(&text), [link]);
    }

    fn icon(source: &str) -> VaultIcon {
        VaultIcon {
            source: PathBuf::from(source),
            x: 0,
            y: 0,
            side: 10,
        }
    }

    const PX: ChipPx = ChipPx {
        side: 34,
        radius: 8,
    };

    #[test]
    fn a_bake_for_a_replaced_icon_is_dropped() {
        let mut v = Vault::new(PathBuf::from("/v"), 0, VaultKind::Saved);
        v.set_icon(Some(icon("/a.png")));
        let (_, first) = v.bake_wanted(PX).expect("a picture without bitmaps");
        v.bake_sent(first, PX);
        assert!(v.bake_wanted(PX).is_none(), "one bake of it in flight");
        v.set_icon(Some(icon("/b.png")));
        let (_, second) = v.bake_wanted(PX).expect("the new picture asks for its own");
        v.bake_sent(second, PX);
        assert!(
            !v.bake_landed(first, PX, PX),
            "the old picture's bake is dropped"
        );
        assert!(v.bake_landed(second, PX, PX));
    }

    #[test]
    fn a_bake_for_a_size_the_chips_left_is_dropped_and_asked_again() {
        let bigger = ChipPx {
            side: 51,
            radius: 12,
        };
        let mut v = Vault::new(PathBuf::from("/v"), 0, VaultKind::Saved);
        v.set_icon(Some(icon("/a.png")));
        let (_, epoch) = v.bake_wanted(PX).expect("a picture without bitmaps");
        v.bake_sent(epoch, PX);
        assert!(v.bake_wanted(bigger).is_some(), "a new size asks again");
        v.bake_sent(epoch, bigger);
        assert!(!v.bake_landed(epoch, PX, bigger), "the old size is dropped");
        assert!(
            v.bake_wanted(bigger).is_none(),
            "the new size is still in flight"
        );
        assert!(v.bake_landed(epoch, bigger, bigger));
    }

    #[test]
    fn ai_is_on_by_default_and_the_config_can_turn_it_off() {
        // Silent by default, and the last ai line wins.
        assert!(config("").ai.enabled);
        assert!(config("vault ~/notes").ai.enabled);
        assert!(!config("ai off").ai.enabled);
        assert!(!config("ai true\nai off").ai.enabled);
        assert!(config("ai off\nai on").ai.enabled);
        // A value that is neither on nor off leaves the default standing.
        assert!(config("ai maybe").ai.enabled);
    }

    #[test]
    fn the_primary_selection_is_on_by_default_and_the_config_can_turn_it_off() {
        assert!(config("ai off").primary_selection);
        assert!(!config("primary_selection off").primary_selection);
        assert!(config("primary_selection off\nprimary_selection on").primary_selection);
        // A value that is neither changes nothing, and the other settings stand.
        let c = config("primary_selection off\nprimary_selection maybe");
        assert!(!c.primary_selection);
        assert!(c.ai.enabled);
    }

    #[test]
    fn folders_without_notes_are_listed_unless_the_config_turns_them_off() {
        assert!(config("ai off").folders_without_notes);
        assert!(!config("folders_without_notes off").folders_without_notes);
        assert!(
            config("folders_without_notes off\nfolders_without_notes on").folders_without_notes
        );
        // The other settings stand.
        assert!(config("folders_without_notes off").primary_selection);
    }

    #[test]
    fn ai_provider_defaults_to_claude_and_the_config_can_pick_codex() {
        use crate::ai::Provider;
        assert_eq!(config("").ai.provider, Provider::Claude);
        assert_eq!(config("ai provider codex").ai.provider, Provider::Codex);
        // Independent of the on/off toggle, and the last one wins.
        let c = config("ai off\nai provider codex");
        assert!(!c.ai.enabled);
        assert_eq!(c.ai.provider, Provider::Codex);
        assert_eq!(
            config("ai provider codex\nai provider claude").ai.provider,
            Provider::Claude
        );
    }

    #[test]
    fn the_first_line_of_a_font_list_replaces_the_built_in_one_and_the_rest_add() {
        let c = config("font Source Serif 4\nui_font Inter\nfont serif\n");
        assert_eq!(c.fonts.families, ["Source Serif 4", "serif"]);
        assert_eq!(c.fonts.ui, ["Inter"]);
        assert_eq!(c.fonts.code, FontConfig::default().code, "not named");
    }

    #[test]
    fn every_font_role_has_a_field() {
        let c = config("font A\nui_font B\ncode_font C\nfallback_font D\nemoji_font E\n");
        let fonts = c.fonts;
        assert_eq!(fonts.families, ["A"]);
        assert_eq!(fonts.ui, ["B"]);
        assert_eq!(fonts.code, ["C"]);
        assert_eq!(fonts.fallback, ["D"]);
        assert_eq!(fonts.emoji, ["E"]);
    }

    #[test]
    fn a_font_list_stops_at_its_cap() {
        let text: String = (0..MAX_FAMILIES + 2)
            .map(|i| format!("font F{i}\n"))
            .collect();
        assert_eq!(config(&text).fonts.families.len(), MAX_FAMILIES);
        assert_eq!(refused(&text), [MAX_FAMILIES + 1, MAX_FAMILIES + 2]);
    }

    #[test]
    fn a_font_size_out_of_range_is_refused_and_not_clamped() {
        assert_eq!(config("font_size 16").font_size, Some(16));
        for bad in ["5", "73", "-1", "14.5", "14px", "99999999999"] {
            let text = format!("font_size 16\nfont_size {bad}\n");
            assert_eq!(config(&text).font_size, Some(16), "{bad}");
            assert_eq!(refused(&text), [2], "{bad}");
        }
    }

    #[test]
    fn a_line_that_cannot_be_used_is_reported_by_its_number_and_the_rest_apply() {
        let text = "# fonts\nfnt Inter\n\nfont\nai maybe\nprimary_selection 1\nui_font Inter\n";
        assert_eq!(refused(text), [2, 4, 5, 6]);
        assert_eq!(config(text).fonts.ui, ["Inter"]);
        assert_eq!(
            parse(text).1[0].to_string(),
            "2: unknown field \"fnt\", skipped"
        );
        let good = "vault /home/user/notes\nai off\nai provider codex\nfont_size 15\n";
        assert_eq!(refused(good), Vec::<usize>::new());
    }

    #[test]
    fn a_file_of_nonsense_reports_a_bounded_number_of_lines() {
        assert_eq!(refused(&"lorem ipsum\n".repeat(500)).len(), MAX_PROBLEMS);
    }

    #[test]
    fn a_comment_can_follow_a_value_but_a_vault_path_keeps_its_hash() {
        assert_eq!(config("font Inter  # the notes").fonts.families, ["Inter"]);
        assert_eq!(config("font C# Mono").fonts.families, ["C# Mono"]);
        assert!(!config("ai off #").ai.enabled);
        assert_eq!(refused("font # nothing"), [1]);
        assert_eq!(
            parsed("vault /home/user/a # b"),
            [PathBuf::from("/home/user/a # b")]
        );
    }
}
