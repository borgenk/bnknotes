//! Where the window opens: the vault a launch roots at and the rail it opens with.
//! The launch chooses from the paths as written, then each resolves on a thread of
//! its own, and an answer can re-key a vault and move the window.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::config::{self, IconKeys, Vault, VaultKind};
use crate::lane::resolve::{Facts, Resolved, Subject};
use crate::store;
use crate::theme::VAULT_COLORS;

/// How long after launch an answer may still move the window to another vault.
/// Past it, an answer moves the window only to where its own vault really lives,
/// so storage that answers late does not pull the window away from work under way.
const SETTLES_AFTER: Duration = Duration::from_secs(2);

/// A launch's choice of vault while the paths it rests on resolve.
pub(super) struct Launch {
    /// The command-line path's facts once resolved.
    arg: Option<Arg>,
    /// The configured vaults in the config's order, each re-keyed to its real path
    /// as it resolves.
    configured: Vec<Vault>,
    /// The configured paths, as written, that have not answered.
    unresolved: Vec<PathBuf>,
    /// Each configured path, as written, that turned out to live elsewhere, and
    /// where.
    renames: Vec<(PathBuf, PathBuf)>,
    /// The vault the last session was in.
    remembered: Option<PathBuf>,
    launch_dir: PathBuf,
    /// Whether the last session showed the sidebar, and where its focus was, for the
    /// window to take back once the command-line path lands.
    sidebar: bool,
    focus: store::Focus,
    /// The remembered rail's roots in order, which place a chip a vault claims.
    stored: Vec<PathBuf>,
    /// Remembered chips no configured vault names as written. A vault named through a
    /// link claims its chip once its real path is known; until every path has
    /// answered, the rest are saved with the rail, so a quit meanwhile keeps them.
    unclaimed: Vec<store::RailVault>,
    /// The temporary vault a landing added, which a later landing takes out again.
    temporary: Option<PathBuf>,
    /// A landing waiting for a panel to close or for the text it asked about.
    held: Option<Landing>,
    /// The switch panel up now asks about the held landing.
    asking: bool,
    /// The window has a command-line path and has not landed anywhere yet.
    waiting: bool,
    /// When the window was about to show, from which answers may move it for a
    /// moment.
    started: Instant,
    /// The user picked a vault, so answers no longer move the window.
    settled: bool,
    /// What the sidebar says while the command-line path resolves.
    opening: String,
}

struct Arg {
    facts: Option<Facts>,
}

/// Where the launch roots the window, from what is known so far.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Choice {
    /// The command-line path has not resolved yet.
    Opening,
    /// No vault: none asked for and none configured.
    Nothing,
    /// The vault to root at, and a file the command line names for pane A.
    Root(PathBuf, Option<PathBuf>),
}

/// A move of the window the launch asks for.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Landing {
    pub root: PathBuf,
    /// A file the command line names, alone in pane A.
    pub open: Option<PathBuf>,
    /// The window's own vault turned out to live elsewhere, so the move stands even
    /// once the user has picked a vault.
    pub rename: bool,
}

/// What an answer leaves the window to do.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Outcome {
    /// Chips left the rail or moved in it, so what names a chip by its place is
    /// stale.
    pub rail_moved: bool,
    /// Bitmaps of chips that left the rail or changed picture, which nothing draws
    /// any more.
    pub released: Vec<IconKeys>,
    pub land: Option<Landing>,
}

impl Launch {
    /// A launch at now with arg (already absolute) on the command line, from the
    /// session and the configured vaults as the config names them.
    pub fn new(
        arg: Option<&Path>,
        session: &store::Session,
        configured: &[Vault],
        launch_dir: PathBuf,
        now: Instant,
    ) -> Self {
        let opening = arg.map_or_else(String::new, |p| {
            format!("Opening {}", config::vault_name(p))
        });
        Self {
            arg: arg.map(|_| Arg { facts: None }),
            configured: configured.to_vec(),
            unresolved: configured.iter().map(|v| v.path.clone()).collect(),
            renames: Vec::new(),
            remembered: session.active_vault.clone(),
            launch_dir,
            sidebar: session.tree_visible,
            focus: session.focus,
            stored: session.rail.iter().map(|c| c.root.clone()).collect(),
            unclaimed: session
                .rail
                .iter()
                .filter(|c| !configured.iter().any(|v| v.path == c.root))
                .cloned()
                .collect(),
            temporary: None,
            held: None,
            asking: false,
            waiting: arg.is_some(),
            started: now,
            settled: false,
            opening,
        }
    }

    /// Where the window roots, from what is known now.
    pub fn choice(&self) -> Choice {
        let arg = match &self.arg {
            Some(Arg { facts: None }) => return Choice::Opening,
            Some(Arg { facts: Some(facts) }) => Some(facts),
            None => None,
        };
        match resolve_vault(
            arg,
            self.remembered.as_deref().map(|r| self.current(r)),
            &self.configured,
            &self.launch_dir,
        ) {
            Some((root, open)) => Choice::Root(root, open),
            None => Choice::Nothing,
        }
    }

    /// What the sidebar says while the command-line path resolves, and nothing once
    /// it has or the user has picked a vault.
    pub fn opening(&self) -> Option<&str> {
        let waiting = matches!(self.arg, Some(Arg { facts: None }));
        (waiting && !self.settled).then_some(self.opening.as_str())
    }

    /// The session to save, from the window's own and its rail. While the window
    /// waits on the command-line path, the last session's vault, sidebar and focus
    /// are saved in its place and that vault's entry is left as it is on disk.
    pub fn session(&self, mut session: store::Session, rail: &[Vault]) -> store::Session {
        session.rail = self.rail_session(rail);
        // A root that has not answered, or that turned out to be a link, may be a
        // second name for a folder the session keeps under its real path. No layout
        // is saved under it, and what the file holds for it stays as it is.
        if let Some(root) = session.active_vault.clone()
            && !self.keeps(&root)
        {
            session.vaults.remove(&root);
        }
        if self.waiting && session.active_vault.is_none() {
            session.active_vault.clone_from(&self.remembered);
            if let Some(root) = &self.remembered {
                session.vaults.remove(root);
            }
            session.tree_visible = self.sidebar;
            session.focus = self.focus;
        }
        session
    }

    /// The sidebar and focus the last session had, for the first landing.
    pub fn remembered_layout(&self) -> (bool, store::Focus) {
        (self.sidebar, self.focus)
    }

    /// Whether the window's layout at root is kept when a landing moves it away.
    /// A path that has not answered, or that lives elsewhere, may be another name
    /// for a folder the session knows, so its layout is left unsaved.
    pub fn keeps(&self, root: &Path) -> bool {
        !self.unresolved.iter().any(|p| p == root) && !self.renamed(root)
    }

    /// Whether root is a configured path that turned out to live elsewhere.
    pub fn renamed(&self, root: &Path) -> bool {
        self.renames.iter().any(|(written, _)| written == root)
    }

    /// The path a configured vault written as path is known by now.
    pub fn current<'a>(&'a self, path: &'a Path) -> &'a Path {
        self.renames
            .iter()
            .find(|(written, _)| written == path)
            .map_or(path, |(_, real)| real.as_path())
    }

    /// Whether landing moves a window rooted at at to that same folder under its
    /// real path, so nothing open in it is left behind.
    pub fn renames_own(&self, landing: &Landing, at: Option<&Path>) -> bool {
        landing.rename && at.is_some_and(|at| self.current(at) == landing.root)
    }

    /// The window is about to show: the moment in which answers still move it
    /// counts from now.
    pub fn shown(&mut self, now: Instant) {
        self.started = now;
    }

    /// The user picked a vault: later answers re-key the rail but move the window
    /// only when its own vault turns out to live elsewhere.
    pub fn settle(&mut self) {
        self.settled = true;
    }

    /// Whether the launch's choice still moves the window, given whether it has a
    /// vault: while it has none, or for a moment after it shows, until the user
    /// picks one.
    fn following(&self, has_vault: bool, now: Instant) -> bool {
        !self.settled && (!has_vault || now < self.started + SETTLES_AFTER)
    }

    /// The user moved the window: a held landing no longer applies.
    pub fn drop_held(&mut self) {
        self.held = None;
        self.asking = false;
    }

    /// Keep landing, a move to another vault, until what holds it is gone: a
    /// panel, or a tree edit under way. A later landing replaces it.
    pub fn hold(&mut self, landing: Landing) {
        self.held = Some(landing);
    }

    /// Keep landing while the switch panel up now asks about the text it puts at
    /// risk.
    pub fn ask(&mut self, landing: Landing) {
        self.held = Some(landing);
        self.asking = true;
    }

    /// The landing the switch panel just answered asked about, if it was the
    /// launch's.
    pub fn take_asked(&mut self) -> Option<Landing> {
        if !std::mem::take(&mut self.asking) {
            return None;
        }
        self.held.take()
    }

    /// A switch panel was answered with anything but leaving: a landing it asked
    /// about is dropped, and the launch moves the window no more.
    pub fn declined(&mut self) {
        if self.take_asked().is_some() {
            self.settle();
        }
    }

    /// What the window, at at, does next once nothing holds it. A held move
    /// goes first while the launch's choice still moves the window; with none,
    /// a window whose vault turned out to live elsewhere takes the real path.
    pub fn next_landing(&mut self, at: Option<&Path>, now: Instant) -> Option<Landing> {
        if !self.asking
            && let Some(held) = self.held.take()
            && self.following(at.is_some(), now)
        {
            return Some(held);
        }
        let at = at?;
        let real = self.current(at);
        (real != at).then(|| Landing {
            root: real.to_path_buf(),
            open: None,
            rename: true,
        })
    }

    /// The window landed at root: the command-line path's wait is over, and root
    /// gets a temporary chip when no chip names it. True when chips left the rail.
    pub fn landed(
        &mut self,
        rail: &mut Vec<Vault>,
        root: &Path,
        released: &mut Vec<IconKeys>,
    ) -> bool {
        self.waiting = false;
        self.place_temporary(rail, root, released)
    }

    /// Apply answer at now to the rail, given the root the window is at (active) and
    /// whether any other path is still resolving (pending).
    pub fn resolved(
        &mut self,
        rail: &mut Vec<Vault>,
        answer: Resolved,
        (active, pending): (Option<&Path>, bool),
        now: Instant,
    ) -> Outcome {
        let mut outcome = Outcome::default();
        let mut renamed = None;
        match answer.subject {
            Subject::Arg => {
                if let Some(arg) = &mut self.arg {
                    arg.facts = Some(answer.facts);
                }
            }
            Subject::Vault(written) => {
                self.unresolved.retain(|p| *p != written);
                let real = answer.facts.real;
                if written != real {
                    rekey_configured(&mut self.configured, &written, &real);
                    outcome.rail_moved =
                        self.rekey_rail(rail, &written, &real, &mut outcome.released);
                    if active == Some(written.as_path()) {
                        renamed = Some(real.clone());
                    }
                    self.renames.push((written, real));
                }
            }
        }
        if !pending {
            self.unclaimed.clear();
        }
        let following = self.following(active.is_some(), now);
        let chosen = match self.choice() {
            Choice::Root(root, open) if following && active != Some(root.as_path()) => {
                Some((root, open))
            }
            Choice::Root(..) | Choice::Opening | Choice::Nothing => None,
        };
        let renamed_to = renamed.clone();
        if let Some((root, open)) = chosen.or_else(|| renamed.map(|root| (root, None))) {
            let rename = renamed_to.as_ref() == Some(&root);
            outcome.land = Some(Landing { root, open, rename });
        }
        outcome
    }

    /// The rail's arrangement to remember: rail_session of the chips shown, and the
    /// remembered chips not yet claimed, each at its old place.
    fn rail_session(&self, rail: &[Vault]) -> Vec<store::RailVault> {
        let mut chips = rail_session(rail);
        for chip in &self.unclaimed {
            let at = self
                .rank(&chip.root)
                .unwrap_or(chips.len())
                .min(chips.len());
            chips.insert(at, chip.clone());
        }
        chips
    }

    /// Re-key the saved chip named written to real, taking back the color, picture
    /// and place the rail remembers for real. A chip already at real is the same
    /// folder, and one chip stays. True when chips left the rail or moved in it.
    fn rekey_rail(
        &mut self,
        rail: &mut Vec<Vault>,
        written: &Path,
        real: &Path,
        released: &mut Vec<IconKeys>,
    ) -> bool {
        let Some(mut i) = rail
            .iter()
            .position(|v| v.kind == VaultKind::Saved && v.path == written)
        else {
            return false;
        };
        let mut moved = false;
        if let Some(j) = rail.iter().position(|v| v.path == real) {
            moved = true;
            if rail[j].kind == VaultKind::Saved && j < i {
                released.extend(rail.remove(i).icon_keys);
                return true;
            }
            released.extend(rail.remove(j).icon_keys);
            if self.temporary.as_deref() == Some(real) {
                self.temporary = None;
            }
            if j < i {
                i -= 1;
            }
        }
        rail[i].path = real.to_path_buf();
        rail[i].initials = config::vault_initials(real);
        // A bake asked for under the old path is dropped when it lands, so the chip
        // asks again.
        rail[i].baking = None;
        if let Some(k) = self.unclaimed.iter().position(|c| c.root == real) {
            let chip = self.unclaimed.remove(k);
            let mut vault = rail.remove(i);
            vault.color = chip.color;
            released.extend(vault.icon_keys.take());
            vault.set_icon(chip.icon);
            let rank = self.rank(real);
            let at = rail
                .iter()
                .take_while(|v| self.rank(&v.path).is_some_and(|r| Some(r) < rank))
                .count();
            moved |= at != i;
            rail.insert(at, vault);
        }
        moved
    }

    /// Put a temporary chip in the rail for root when no chip names it, and take out
    /// the one an earlier landing added. True when a chip left the rail.
    fn place_temporary(
        &mut self,
        rail: &mut Vec<Vault>,
        root: &Path,
        released: &mut Vec<IconKeys>,
    ) -> bool {
        let mut moved = false;
        if let Some(old) = self.temporary.take_if(|t| t != root)
            && let Some(i) = rail
                .iter()
                .position(|v| v.kind == VaultKind::Temporary && v.path == old)
        {
            released.extend(rail.remove(i).icon_keys);
            moved = true;
        }
        if !rail.iter().any(|v| v.path == root) {
            let worn: Vec<u32> = rail.iter().map(|v| v.color).collect();
            let kept: Vec<u32> = self.unclaimed.iter().map(|c| c.color).collect();
            let color = deal_color(&worn, &kept, rail.len());
            rail.push(Vault::new(root.to_path_buf(), color, VaultKind::Temporary));
            self.temporary = Some(root.to_path_buf());
        }
        moved
    }

    /// Where the remembered rail had root.
    fn rank(&self, root: &Path) -> Option<usize> {
        self.stored.iter().position(|r| r == root)
    }
}

/// Re-key the configured vault named written to real, or drop it when an earlier
/// one already names real.
fn rekey_configured(configured: &mut Vec<Vault>, written: &Path, real: &Path) {
    let Some(i) = configured.iter().position(|v| v.path == written) else {
        return;
    };
    match configured.iter().position(|v| v.path == real) {
        Some(j) if j < i => {
            configured.remove(i);
        }
        Some(j) => {
            configured[i].path = real.to_path_buf();
            configured.remove(j);
        }
        None => configured[i].path = real.to_path_buf(),
    }
}

/// The vault root and the file to open. A directory argument is the vault; a file
/// argument roots at the configured vault holding it, else its parent. No argument
/// takes the remembered vault if still configured, else the first configured.
fn resolve_vault(
    arg: Option<&Facts>,
    session_root: Option<&Path>,
    vaults: &[Vault],
    launch_dir: &Path,
) -> Option<(PathBuf, Option<PathBuf>)> {
    match arg {
        Some(facts) if facts.is_dir => Some((facts.real.clone(), None)),
        Some(facts) => {
            let p = &facts.real;
            let root = vault_containing(p, vaults).unwrap_or_else(|| {
                p.parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .map_or_else(|| launch_dir.to_path_buf(), Path::to_path_buf)
            });
            Some((root, Some(p.clone())))
        }
        None => {
            let remembered = session_root.filter(|r| vaults.iter().any(|v| v.path == *r));
            let root = remembered.or_else(|| vaults.first().map(|v| v.path.as_path()))?;
            Some((root.to_path_buf(), None))
        }
    }
}

/// The directory the editor was launched from, which a bare file name argument roots
/// at. A working directory removed before launch has no path, so home stands in,
/// then the filesystem root.
pub(super) fn launch_dir(cwd: std::io::Result<PathBuf>, home: Option<OsString>) -> PathBuf {
    cwd.ok()
        .or_else(|| home.filter(|h| !h.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// The rail this window opens with: the configured vaults in the stored rail's order,
/// those new to the config after them, and last the active root as a temporary vault
/// when the config does not name it.
pub(super) fn rail_vaults(
    configured: Vec<Vault>,
    stored: &[store::RailVault],
    root: Option<&Path>,
) -> Vec<Vault> {
    let kept: Vec<u32> = stored.iter().map(|c| c.color).collect();
    let mut worn: Vec<u32> = Vec::new();
    let mut arranged: Vec<Vault> = Vec::new();
    // The stored order first, keeping only the chips the config still names, and only
    // one chip per vault however a hand-edited file came to name one twice.
    for chip in stored {
        let named = configured.iter().any(|v| v.path == chip.root);
        if !named || arranged.iter().any(|v| v.path == chip.root) {
            continue;
        }
        worn.push(chip.color);
        let mut vault = Vault::new(chip.root.clone(), chip.color, VaultKind::Saved);
        vault.icon = chip.icon.clone();
        arranged.push(vault);
    }
    // Then whatever the config has that the rail has not shown before.
    for vault in &configured {
        if arranged.iter().any(|v| v.path == vault.path) {
            continue;
        }
        let color = deal_color(&worn, &kept, arranged.len());
        worn.push(color);
        arranged.push(Vault::new(vault.path.clone(), color, VaultKind::Saved));
    }
    if let Some(root) = root
        && !arranged.iter().any(|v| v.path == root)
    {
        let color = deal_color(&worn, &kept, arranged.len());
        arranged.push(Vault::new(root.to_path_buf(), color, VaultKind::Temporary));
    }
    arranged
}

/// A color for chip i: the first no chip wears (worn) and no remembered chip may
/// claim yet (kept), else the first no chip wears, else the palette's wrap.
fn deal_color(worn: &[u32], kept: &[u32], i: usize) -> u32 {
    VAULT_COLORS
        .iter()
        .copied()
        .find(|c| !worn.contains(c) && !kept.contains(c))
        .unwrap_or_else(|| config::deal_color(worn, i))
}

/// The rail's arrangement to remember: its saved chips, in order, each with the
/// color it wears. A temporary vault is left out.
fn rail_session(vaults: &[Vault]) -> Vec<store::RailVault> {
    vaults
        .iter()
        .filter(|v| v.kind == VaultKind::Saved)
        .map(|v| store::RailVault {
            root: v.path.clone(),
            color: v.color,
            icon: v.icon.clone(),
        })
        .collect()
}

/// The configured vault that holds `file`, if any: the vault whose root is an
/// ancestor of the file, choosing the deepest when several nest, so a note opened
/// deep in a vault still resolves its embeds against the whole vault root.
fn vault_containing(file: &Path, vaults: &[Vault]) -> Option<PathBuf> {
    vaults
        .iter()
        .filter(|v| file.starts_with(&v.path))
        .max_by_key(|v| v.path.components().count())
        .map(|v| v.path.clone())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use crate::app::launch::*;
    use crate::config::vault_name;
    use crate::theme::VAULT_COLORS;

    fn vaults(paths: &[&str]) -> Vec<Vault> {
        crate::config::vaults(paths.iter().map(PathBuf::from))
    }

    /// The rail's remembered arrangement for `names` under one parent, each chip
    /// wearing the color given.
    fn stored(chips: &[(&str, u32)]) -> Vec<store::RailVault> {
        chips
            .iter()
            .map(|(name, color)| store::RailVault {
                root: PathBuf::from("/home/user").join(name),
                color: *color,
                icon: None,
            })
            .collect()
    }

    /// The rail's vault names in order, which is what the arrangement tests ask.
    fn names(rail: &[Vault]) -> Vec<String> {
        rail.iter()
            .map(|v| vault_name(&v.path).to_string())
            .collect()
    }

    /// What a resolved command-line path turned out to be.
    fn file(path: &Path) -> Facts {
        Facts {
            real: path.to_path_buf(),
            is_dir: false,
        }
    }

    fn folder(path: &Path) -> Facts {
        Facts {
            real: path.to_path_buf(),
            is_dir: true,
        }
    }

    #[test]
    fn resolve_vault_prefers_a_directory_argument() {
        let dir = Path::new("/home/user/vault/sub");
        let vs = vaults(&["/home/user/vault"]);
        let (root, file) =
            resolve_vault(Some(&folder(dir)), None, &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, dir);
        assert_eq!(file, None);
    }

    #[test]
    fn rail_vaults_adds_an_unconfigured_root_as_a_temporary_vault() {
        // `bnknotes .` in a directory the config does not name: the rail shows where
        // the window actually is, as a chip that says it is not written down.
        let rail = rail_vaults(
            vaults(&["/home/user/notes"]),
            &[],
            Some(Path::new("/tmp/scratch")),
        );
        assert_eq!(rail.len(), 2);
        assert_eq!(rail[1].path, Path::new("/tmp/scratch"));
        assert_eq!(rail[1].kind, VaultKind::Temporary);
        // Last, so a saved chip never has to move to make room for a passing one.
        assert_eq!(rail[0].kind, VaultKind::Saved);
        assert_eq!(rail[0].path, Path::new("/home/user/notes"));
    }

    #[test]
    fn rail_vaults_leaves_a_configured_root_alone() {
        // Launching in a directory that is already a vault activates that chip rather
        // than adding a second one for the same place.
        let vs = vaults(&["/home/user/notes", "/home/user/work"]);
        let rail = rail_vaults(vs.clone(), &[], Some(Path::new("/home/user/work")));
        assert_eq!(rail, vs);
    }

    #[test]
    fn a_first_run_rail_is_the_config_order() {
        // Nothing remembered yet: the config's order is the rail's, each chip dealt a
        // color of its own.
        let rail = rail_vaults(
            vaults(&["/home/user/notes", "/home/user/work"]),
            &[],
            Some(Path::new("/home/user/notes")),
        );
        assert_eq!(names(&rail), ["notes", "work"]);
        assert_ne!(rail[0].color, rail[1].color);
    }

    #[test]
    fn a_dragged_rail_comes_back_in_the_order_it_was_left() {
        // The whole point of remembering the rail: the config still lists notes first,
        // but the chips were dragged, and the drag is what the rail shows.
        let rail = rail_vaults(
            vaults(&["/home/user/notes", "/home/user/work"]),
            &stored(&[("work", VAULT_COLORS[1]), ("notes", VAULT_COLORS[0])]),
            Some(Path::new("/home/user/notes")),
        );
        assert_eq!(names(&rail), ["work", "notes"]);
    }

    #[test]
    fn a_chip_keeps_the_color_it_was_dealt_wherever_it_sits() {
        // What makes a drag readable: the chip that was green is still green after it
        // moves, so its color keeps saying which vault it is.
        let rail = rail_vaults(
            vaults(&["/home/user/notes", "/home/user/work"]),
            &stored(&[("work", VAULT_COLORS[1]), ("notes", VAULT_COLORS[0])]),
            Some(Path::new("/home/user/notes")),
        );
        assert_eq!(rail[0].color, VAULT_COLORS[1], "work kept its color");
        assert_eq!(rail[1].color, VAULT_COLORS[0], "so did notes");
    }

    #[test]
    fn a_vault_added_to_the_config_joins_the_end_of_the_rail() {
        // Hand-editing the config still adds vaults, and a new one takes a color no
        // chip is wearing rather than one already spoken for.
        let rail = rail_vaults(
            vaults(&["/home/user/notes", "/home/user/work"]),
            &stored(&[("work", VAULT_COLORS[1])]),
            Some(Path::new("/home/user/work")),
        );
        assert_eq!(names(&rail), ["work", "notes"]);
        assert_ne!(rail[1].color, VAULT_COLORS[1]);
    }

    #[test]
    fn a_vault_dropped_from_the_config_leaves_the_rail() {
        // The config says which vaults there are; a chip the config no longer names is
        // gone, however the rail remembered it.
        let rail = rail_vaults(
            vaults(&["/home/user/notes"]),
            &stored(&[("work", VAULT_COLORS[1]), ("notes", VAULT_COLORS[0])]),
            Some(Path::new("/home/user/notes")),
        );
        assert_eq!(names(&rail), ["notes"]);
    }

    #[test]
    fn a_temporary_vault_is_not_part_of_the_remembered_rail() {
        // It belongs to this launch, not to the arrangement: a rail full of the
        // directories someone once opened is not worth keeping.
        let rail = rail_vaults(
            vaults(&["/home/user/notes"]),
            &[],
            Some(Path::new("/tmp/scratch")),
        );
        let session = rail_session(&rail);
        assert_eq!(session.len(), 1);
        assert_eq!(session[0].root, Path::new("/home/user/notes"));
    }

    #[test]
    fn a_window_with_no_vault_open_has_no_chip_at_all() {
        // Nothing configured and nothing asked for: no temporary chip stands in for a
        // vault, and a remembered chip the config no longer names stays gone.
        let rail = rail_vaults(Vec::new(), &stored(&[("notes", VAULT_COLORS[0])]), None);
        assert!(rail.is_empty());
    }

    #[test]
    fn the_remembered_rail_round_trips_through_an_arrangement() {
        // Save the rail, reopen with it, and the chips are where they were left,
        // wearing what they wore. The arrangement's whole contract, in one pass.
        let configured = vaults(&["/home/user/notes", "/home/user/work"]);
        let mut rail = rail_vaults(configured.clone(), &[], Some(Path::new("/home/user/notes")));
        rail.swap(0, 1);
        let reopened = rail_vaults(
            configured,
            &rail_session(&rail),
            Some(Path::new("/home/user/notes")),
        );
        assert_eq!(names(&reopened), names(&rail));
        assert_eq!(reopened[0].color, rail[0].color);
        assert_eq!(reopened[1].color, rail[1].color);
    }

    #[test]
    fn resolve_vault_roots_a_file_argument_at_its_containing_vault() {
        // A note deep inside a configured vault roots at the whole vault, not just
        // the note's own folder, so its embeds resolve vault-wide.
        let vs = vaults(&["/home/user/notes"]);
        let arg = Path::new("/home/user/notes/journal/day.md");
        let (root, opened) =
            resolve_vault(Some(&file(arg)), None, &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/home/user/notes"));
        assert_eq!(opened.as_deref(), Some(arg));
    }

    #[test]
    fn resolve_vault_prefers_the_deepest_containing_vault() {
        // Nested vaults: the note belongs to the innermost one that holds it.
        let vs = vaults(&["/home/user/notes", "/home/user/notes/work"]);
        let arg = Path::new("/home/user/notes/work/plan.md");
        let (root, _) =
            resolve_vault(Some(&file(arg)), None, &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/home/user/notes/work"));
    }

    #[test]
    fn resolve_vault_roots_a_file_outside_any_vault_at_its_parent() {
        let vs = vaults(&["/home/user/notes"]);
        let arg = Path::new("/tmp/scratch/note.md");
        let (root, opened) =
            resolve_vault(Some(&file(arg)), None, &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/tmp/scratch"));
        assert_eq!(opened.as_deref(), Some(arg));
    }

    #[test]
    fn resolve_vault_restores_a_configured_session_vault() {
        // The remembered vault is one of the configured ones (not the first), so it
        // is restored rather than snapping back to the default.
        let vs = vaults(&["/home/user/notes", "/home/user/other"]);
        let (root, file) = resolve_vault(
            None,
            Some(Path::new("/home/user/other")),
            &vs,
            Path::new("/launch"),
        )
        .expect("a vault");
        assert_eq!(root, Path::new("/home/user/other"));
        assert_eq!(file, None);
    }

    #[test]
    fn resolve_vault_ignores_an_unconfigured_session_vault() {
        // A remembered root the config does not name (a temporary vault, or one
        // since removed from the config) gives way to the configured default even
        // though it exists on disk.
        let vs = vaults(&["/home/user/notes", "/home/user/other"]);
        let stale = std::env::temp_dir();
        let (root, file) =
            resolve_vault(None, Some(&stale), &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/home/user/notes"));
        assert_eq!(file, None);
    }

    #[test]
    fn resolve_vault_with_no_argument_or_session_uses_the_first_vault() {
        let vs = vaults(&["/home/user/notes", "/home/user/other"]);
        let (root, file) = resolve_vault(None, None, &vs, Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/home/user/notes"));
        assert_eq!(file, None);
    }

    #[test]
    fn resolve_vault_with_no_argument_and_no_configured_vault_opens_none() {
        // A vault is a choice: the launch directory is not assumed, and the last
        // session's root, not configured either, does not come back.
        let last = std::env::temp_dir();
        for session in [None, Some(last.as_path())] {
            let resolved = resolve_vault(None, session, &[], Path::new("/launch"));
            assert_eq!(resolved, None, "{session:?}");
        }
    }

    #[test]
    fn resolve_vault_roots_a_bare_file_name_at_the_launch_dir() {
        // A relative name with no folder part, outside every vault, roots at an
        // absolute directory, not at "." as a vault of its own.
        let arg = Path::new("draft.md");
        let (root, opened) =
            resolve_vault(Some(&file(arg)), None, &[], Path::new("/launch")).expect("a vault");
        assert_eq!(root, Path::new("/launch"));
        assert_eq!(opened.as_deref(), Some(arg));
    }

    #[test]
    fn launch_dir_stands_in_home_for_a_removed_working_directory() {
        let gone = || Err(std::io::ErrorKind::NotFound.into());
        let home = || Some(OsString::from("/home/user"));
        assert_eq!(
            launch_dir(Ok(PathBuf::from("/home/user/notes")), home()),
            Path::new("/home/user/notes")
        );
        assert_eq!(launch_dir(gone(), home()), Path::new("/home/user"));
        assert_eq!(launch_dir(gone(), Some(OsString::new())), Path::new("/"));
        assert_eq!(launch_dir(gone(), None), Path::new("/"));
    }

    /// A folder under the system temp dir, by its real path, with a link to it.
    struct Linked {
        dir: PathBuf,
        real: PathBuf,
        link: PathBuf,
    }

    impl Linked {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("bnknotes-launch-{name}-{}", std::process::id()));
            std::fs::remove_dir_all(&dir).ok();
            std::fs::create_dir_all(dir.join("real")).unwrap();
            let dir = std::fs::canonicalize(&dir).unwrap();
            let link = dir.join("link");
            std::os::unix::fs::symlink(dir.join("real"), &link).unwrap();
            Self {
                real: dir.join("real"),
                link,
                dir,
            }
        }
    }

    impl Drop for Linked {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    /// The answer a resolver thread sends for a configured vault named written.
    fn vault_answer(written: &Path) -> Resolved {
        Resolved {
            subject: Subject::Vault(written.to_path_buf()),
            facts: crate::lane::resolve::resolve(written),
        }
    }

    fn arg_answer(path: &Path) -> Resolved {
        Resolved {
            subject: Subject::Arg,
            facts: crate::lane::resolve::resolve(path),
        }
    }

    /// A launch with arg from session and the configured vaults, and its first rail.
    fn start(
        arg: Option<&Path>,
        session: &store::Session,
        configured: &[Vault],
    ) -> (Launch, Vec<Vault>) {
        let launch = Launch::new(
            arg,
            session,
            configured,
            PathBuf::from("/launch"),
            Instant::now(),
        );
        let root = match launch.choice() {
            Choice::Root(root, _) => Some(root),
            Choice::Opening | Choice::Nothing => None,
        };
        let rail = rail_vaults(configured.to_vec(), &session.rail, root.as_deref());
        (launch, rail)
    }

    /// The launch's outcome for answer, given now, with the window at active, and
    /// the window landing at once where it asks.
    fn on_answer(
        launch: &mut Launch,
        rail: &mut Vec<Vault>,
        answer: Resolved,
        active: Option<&Path>,
        pending: bool,
    ) -> Outcome {
        let mut outcome = launch.resolved(rail, answer, (active, pending), Instant::now());
        if let Some(land) = &outcome.land {
            outcome.rail_moved |= launch.landed(rail, &land.root, &mut outcome.released);
        }
        outcome
    }

    /// A moment past the time an answer may move the window, for a launch started
    /// before it.
    fn late() -> Instant {
        Instant::now() + SETTLES_AFTER
    }

    /// Where an outcome moves the window, and the file it opens there.
    fn moved(outcome: &Outcome) -> Option<(PathBuf, Option<PathBuf>)> {
        outcome
            .land
            .as_ref()
            .map(|land| (land.root.clone(), land.open.clone()))
    }

    fn paths(rail: &[Vault]) -> Vec<&Path> {
        rail.iter().map(|v| v.path.as_path()).collect()
    }

    #[test]
    fn two_names_for_one_folder_merge_when_resolved() {
        // The config names one folder through a link and by its real path. Parsed as
        // written they are two chips; once the link resolves they are one, and the
        // window, at the link, moves to the folder's real path.
        let fx = Linked::new("merge");
        let configured = config::vaults([fx.link.clone(), fx.real.clone()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        assert_eq!(launch.choice(), Choice::Root(fx.link.clone(), None));
        assert_eq!(rail.len(), 2);
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            true,
        );
        assert_eq!(paths(&rail), [fx.real.as_path()]);
        assert!(outcome.rail_moved);
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
        // The real path's own answer changes nothing more.
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.real),
            Some(&fx.real),
            false,
        );
        assert_eq!(outcome, Outcome::default());
        assert_eq!(paths(&rail), [fx.real.as_path()]);
    }

    #[test]
    fn a_session_saved_under_the_real_path_restores_once_the_vault_resolves() {
        // The last session was in the linked vault under its real path, its chip
        // first in the rail with a picture. The config names it by the link, so the
        // window opens at the other vault and moves when the link resolves.
        let fx = Linked::new("session");
        let other = fx.dir.clone();
        let configured = config::vaults([other.clone(), fx.link.clone()]);
        let picture = crate::icon::VaultIcon {
            source: PathBuf::from("/home/user/pictures/chip.png"),
            x: 0,
            y: 0,
            side: 64,
        };
        let session = store::Session {
            active_vault: Some(fx.real.clone()),
            rail: vec![
                store::RailVault {
                    root: fx.real.clone(),
                    color: VAULT_COLORS[3],
                    icon: Some(picture.clone()),
                },
                store::RailVault {
                    root: other.clone(),
                    color: VAULT_COLORS[0],
                    icon: None,
                },
            ],
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        assert_eq!(launch.choice(), Choice::Root(other.clone(), None));
        assert_eq!(paths(&rail), [other.as_path(), fx.link.as_path()]);
        // A save before the link answers keeps the chip it has not claimed yet.
        let saved = launch.rail_session(&rail);
        assert_eq!(saved[0].root, fx.real);
        assert_eq!(saved[0].icon.as_ref(), Some(&picture));
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&other),
            Some(&other),
            true,
        );
        assert_eq!(outcome, Outcome::default());
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&other),
            false,
        );
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
        assert!(outcome.rail_moved);
        assert_eq!(paths(&rail), [fx.real.as_path(), other.as_path()]);
        assert_eq!(rail[0].color, VAULT_COLORS[3]);
        assert_eq!(rail[0].icon.as_ref(), Some(&picture));
        assert_eq!(launch.rail_session(&rail), session.rail);
    }

    #[test]
    fn a_file_argument_roots_at_its_vault_once_its_kind_is_known() {
        // The window opens with no vault, saying what it opens, and lands once the
        // path's answer says it is a file inside a configured vault.
        let fx = Linked::new("file");
        let note = fx.real.join("note.md");
        let configured = config::vaults([fx.real.clone()]);
        let (mut launch, mut rail) = start(Some(&note), &store::Session::default(), &configured);
        assert_eq!(launch.choice(), Choice::Opening);
        assert_eq!(launch.opening(), Some("Opening note.md"));
        let outcome = on_answer(&mut launch, &mut rail, vault_answer(&fx.real), None, true);
        assert_eq!(moved(&outcome), None, "the path's kind is not known yet");
        let outcome = on_answer(&mut launch, &mut rail, arg_answer(&note), None, false);
        assert_eq!(moved(&outcome), Some((fx.real.clone(), Some(note.clone()))));
        assert_eq!(paths(&rail), [fx.real.as_path()], "no temporary chip");
        assert_eq!(launch.opening(), None);
    }

    #[test]
    fn a_folder_argument_roots_at_itself_as_a_temporary_vault() {
        let fx = Linked::new("folder");
        let (mut launch, mut rail) = start(Some(&fx.link), &store::Session::default(), &[]);
        // The chip comes with the landing, which a panel can hold or turn down.
        let answer = arg_answer(&fx.link);
        let held = launch.resolved(&mut rail, answer, (None, false), Instant::now());
        assert!(held.land.is_some());
        assert!(rail.is_empty());
        let (mut launch, mut rail) = start(Some(&fx.link), &store::Session::default(), &[]);
        let outcome = on_answer(&mut launch, &mut rail, arg_answer(&fx.link), None, false);
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
        assert_eq!(rail.len(), 1);
        assert_eq!(rail[0].kind, VaultKind::Temporary);
        assert_eq!(rail[0].path, fx.real);
    }

    #[test]
    fn a_file_rooted_at_its_folder_moves_to_its_vault_when_the_vault_resolves() {
        // The file's answer comes first, while its vault is still named by a link:
        // it roots at its folder, and then at the vault once the link resolves. The
        // temporary chip for the folder goes.
        let fx = Linked::new("deeper");
        std::fs::create_dir(fx.real.join("sub")).unwrap();
        let note = fx.real.join("sub").join("note.md");
        let configured = config::vaults([fx.link.clone()]);
        let (mut launch, mut rail) = start(Some(&note), &store::Session::default(), &configured);
        let outcome = on_answer(&mut launch, &mut rail, arg_answer(&note), None, true);
        let sub = fx.real.join("sub");
        assert_eq!(moved(&outcome), Some((sub.clone(), Some(note.clone()))));
        assert_eq!(paths(&rail), [fx.link.as_path(), sub.as_path()]);
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&sub),
            false,
        );
        assert_eq!(moved(&outcome), Some((fx.real.clone(), Some(note.clone()))));
        assert!(outcome.rail_moved);
        assert_eq!(paths(&rail), [fx.real.as_path()]);
        assert_eq!(rail[0].kind, VaultKind::Saved);
    }

    #[test]
    fn a_vault_that_does_not_exist_yet_is_kept_as_written() {
        let missing = Path::new("/nonexistent/bnknotes/vault");
        let configured = config::vaults([missing.to_path_buf()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        assert_eq!(launch.choice(), Choice::Root(missing.to_path_buf(), None));
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(missing),
            Some(missing),
            false,
        );
        assert_eq!(outcome, Outcome::default());
        assert_eq!(paths(&rail), [missing]);
    }

    #[test]
    fn a_vault_that_never_resolves_holds_no_other() {
        // The first vault's storage never answers. The file argument in the second
        // still lands, and the first keeps its chip as written, with the chip the
        // rail remembered for it saved back untouched.
        let fx = Linked::new("held");
        let held = Path::new("/mnt/share/notes");
        let note = fx.real.join("note.md");
        let configured = config::vaults([held.to_path_buf(), fx.real.clone()]);
        let session = store::Session {
            rail: vec![store::RailVault {
                root: PathBuf::from("/mnt/share/real-notes"),
                color: VAULT_COLORS[5],
                icon: None,
            }],
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(Some(&note), &session, &configured);
        on_answer(&mut launch, &mut rail, vault_answer(&fx.real), None, true);
        let outcome = on_answer(&mut launch, &mut rail, arg_answer(&note), None, true);
        assert_eq!(moved(&outcome), Some((fx.real.clone(), Some(note.clone()))));
        assert_eq!(paths(&rail), [held, fx.real.as_path()]);
        assert_eq!(launch.rail_session(&rail)[0], session.rail[0]);
    }

    #[test]
    fn a_remembered_chip_no_vault_claims_is_dropped_once_every_path_answered() {
        let configured = vaults(&["/nonexistent/bnknotes/a"]);
        let session = store::Session {
            rail: stored(&[("gone", VAULT_COLORS[1])]),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        assert_eq!(launch.rail_session(&rail).len(), 2);
        let a = Path::new("/nonexistent/bnknotes/a");
        on_answer(&mut launch, &mut rail, vault_answer(a), Some(a), false);
        let saved = launch.rail_session(&rail);
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].root, a);
    }

    #[test]
    fn a_late_answer_does_not_move_a_window_the_user_moved() {
        // The user picked a vault, so the remembered one resolving later re-keys its
        // chip and leaves the window where it is. Only the window's own vault
        // turning out to live elsewhere still moves it, to the same folder.
        let fx = Linked::new("settled");
        let other = fx.dir.clone();
        let configured = config::vaults([other.clone(), fx.link.clone()]);
        let session = store::Session {
            active_vault: Some(fx.real.clone()),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        launch.settle();
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&other),
            true,
        );
        assert_eq!(moved(&outcome), None);
        assert_eq!(paths(&rail), [other.as_path(), fx.real.as_path()]);
        let (mut launch, mut rail) = start(None, &session, &configured);
        launch.settle();
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            true,
        );
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
    }

    #[test]
    fn a_save_while_opening_keeps_the_remembered_session() {
        // While the window waits on the command-line path, a save keeps the last
        // session's vault, sidebar and focus and leaves that vault's entry as it is
        // on disk. Once the path answers, the window's own state is saved.
        let notes = PathBuf::from("/home/user/notes");
        let mut prefs = store::VaultPrefs::default();
        prefs.set_layout(&notes, vec![notes.join("a")], Default::default());
        let remembered = store::Session {
            active_vault: Some(notes.clone()),
            tree_visible: false,
            focus: store::Focus::PaneA,
            vaults: prefs.clone(),
            ..store::Session::default()
        };
        let configured = vaults(&["/home/user/notes"]);
        let arg = Path::new("/nonexistent/bnknotes/note.md");
        let (mut launch, mut rail) = start(Some(arg), &remembered, &configured);
        let live = store::Session {
            active_vault: None,
            tree_visible: true,
            focus: store::Focus::Tree,
            vaults: prefs,
            ..store::Session::default()
        };
        let saved = launch.session(live.clone(), &rail);
        assert_eq!(saved.active_vault, Some(notes.clone()));
        assert!(!saved.tree_visible);
        assert_eq!(saved.focus, store::Focus::PaneA);
        assert_eq!(saved.vaults.get(&notes), None);
        // A first landing turned down leaves the window waiting with no vault.
        launch.resolved(&mut rail, arg_answer(arg), (None, true), Instant::now());
        let saved = launch.session(live.clone(), &rail);
        assert_eq!(saved.active_vault, Some(notes.clone()));
        launch.landed(&mut rail, &notes, &mut Vec::new());
        let saved = launch.session(live.clone(), &rail);
        assert_eq!(saved.active_vault, None);
        assert!(saved.tree_visible);
        assert_eq!(saved.vaults, live.vaults);
    }

    #[test]
    fn a_new_note_in_a_vault_named_through_a_link_roots_at_the_vault() {
        // The note does not exist yet, so its path is followed through the folders
        // above it: it lands in the vault's real folder, and the link's answer then
        // makes that folder the configured chip, with no move and no chip left over.
        let fx = Linked::new("new-note");
        let note = fx.link.join("new.md");
        let configured = config::vaults([fx.link.clone()]);
        let (mut launch, mut rail) = start(Some(&note), &store::Session::default(), &configured);
        let outcome = on_answer(&mut launch, &mut rail, arg_answer(&note), None, true);
        let real_note = fx.real.join("new.md");
        assert_eq!(moved(&outcome), Some((fx.real.clone(), Some(real_note))));
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.real),
            false,
        );
        assert_eq!(moved(&outcome), None);
        assert_eq!(paths(&rail), [fx.real.as_path()]);
        assert_eq!(rail[0].kind, VaultKind::Saved);
    }

    #[test]
    fn a_late_answer_moves_only_a_window_whose_own_vault_moved() {
        // The remembered vault, named through a link, answers long after launch. The
        // window keeps the vault it opened at, where the user may be at work; its
        // chip is re-keyed. A window at the link itself still moves to the folder.
        let fx = Linked::new("late");
        let other = fx.dir.clone();
        let configured = config::vaults([other.clone(), fx.link.clone()]);
        let session = store::Session {
            active_vault: Some(fx.real.clone()),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        let answer = vault_answer(&fx.link);
        let outcome = launch.resolved(&mut rail, answer, (Some(&other), false), late());
        assert_eq!(moved(&outcome), None);
        assert_eq!(paths(&rail), [other.as_path(), fx.real.as_path()]);
        let (mut launch, mut rail) = start(None, &session, &configured);
        let answer = vault_answer(&fx.link);
        let outcome = launch.resolved(&mut rail, answer, (Some(&fx.link), false), late());
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
        let land = outcome.land.expect("a move to the real path");
        assert!(land.rename);
        // The move is the window's own vault under its real name only while the
        // window is still at the link.
        assert!(launch.renames_own(&land, Some(&fx.link)));
        assert!(!launch.renames_own(&land, Some(&other)));
        assert!(!launch.renames_own(&land, None));
        // A window still opening lands whenever its path answers.
        let note = fx.real.join("note.md");
        let linked = config::vaults([fx.link.clone()]);
        let (mut launch, mut rail) = start(Some(&note), &session, &linked);
        let outcome = launch.resolved(&mut rail, arg_answer(&note), (None, true), late());
        assert_eq!(moved(&outcome), Some((fx.real.clone(), Some(note))));
    }

    #[test]
    fn a_held_landing_stands_only_while_the_launch_still_moves_the_window() {
        let (mut launch, _) = start(None, &store::Session::default(), &[]);
        let landing = |root: &str| Landing {
            root: PathBuf::from(root),
            open: None,
            rename: false,
        };
        let at = Some(Path::new("/home/user/here"));
        let now = Instant::now();
        launch.hold(landing("/home/user/a"));
        assert_eq!(launch.next_landing(at, now), Some(landing("/home/user/a")));
        assert_eq!(launch.next_landing(at, now), None, "taken once");
        // Past the moment after launch, a window with a vault stays; one with none
        // still lands.
        launch.hold(landing("/home/user/a"));
        assert_eq!(launch.next_landing(at, late()), None);
        launch.hold(landing("/home/user/a"));
        assert!(launch.next_landing(None, late()).is_some());
        launch.hold(landing("/home/user/a"));
        launch.settle();
        assert_eq!(launch.next_landing(None, now), None);
    }

    #[test]
    fn only_the_switch_the_launch_asked_about_is_its_own() {
        // Turning a launch's move down ends it, so the panel is not asked again; a
        // panel the user's own switch opened leaves a held move be.
        let (mut launch, _) = start(None, &store::Session::default(), &[]);
        let landing = || Landing {
            root: PathBuf::from("/home/user/b"),
            open: None,
            rename: false,
        };
        launch.hold(landing());
        assert_eq!(launch.take_asked(), None);
        launch.drop_held();
        launch.ask(landing());
        // The move a panel asks about waits for the answer.
        assert_eq!(launch.next_landing(None, Instant::now()), None);
        assert_eq!(launch.take_asked(), Some(landing()));
        assert_eq!(launch.take_asked(), None);
        assert_eq!(launch.next_landing(None, Instant::now()), None);
    }

    #[test]
    fn the_windows_vault_takes_its_real_path_when_the_move_chosen_over_it_is_turned_down() {
        // The window sits at the first link with text at risk, and the launch's
        // move to the vault behind the second link is asked about.
        let first = Linked::new("own-first");
        let second = Linked::new("own-second");
        let configured = config::vaults([first.link.clone(), second.link.clone()]);
        let session = store::Session {
            active_vault: Some(second.real.clone()),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        let window = Some(first.link.as_path());
        let now = Instant::now();
        let outcome = launch.resolved(&mut rail, vault_answer(&second.link), (window, true), now);
        let asked = outcome.land.unwrap();
        assert_eq!(asked.root, second.real);
        launch.ask(asked);
        // The window's own link answers while the panel is up, late enough that
        // the launch no longer chooses for the window. The window holds every
        // move while a panel is up, and nothing replaces what the panel asks about.
        let outcome = launch.resolved(
            &mut rail,
            vault_answer(&first.link),
            (window, false),
            late(),
        );
        assert!(outcome.land.is_some_and(|land| land.rename));
        // Cancel: the window stays in its vault, and takes that vault's real path.
        launch.declined();
        let own = launch.next_landing(window, late()).unwrap();
        assert!(own.rename && own.root == first.real);
        assert!(launch.renames_own(&own, window));
        assert_eq!(launch.next_landing(Some(&first.real), late()), None);

        // Switch without saving lands where the panel said, and the vault left
        // has no rename to make in the one entered.
        let (mut launch, mut rail) = start(None, &session, &configured);
        let outcome = launch.resolved(&mut rail, vault_answer(&second.link), (window, true), now);
        launch.ask(outcome.land.unwrap());
        launch.resolved(
            &mut rail,
            vault_answer(&first.link),
            (window, false),
            late(),
        );
        assert_eq!(
            launch.take_asked().map(|land| land.root),
            Some(second.real.clone())
        );
        assert_eq!(launch.next_landing(Some(&second.real), late()), None);
    }

    #[test]
    fn a_remembered_vault_saved_under_a_link_lands_at_its_real_path() {
        // The last session ended at a link that had not answered, so the session
        // names the vault by the link. Once it answers the window lands at the real
        // folder, not at the first configured vault.
        let fx = Linked::new("remembered-link");
        let other = fx.dir.clone();
        let configured = config::vaults([other.clone(), fx.link.clone()]);
        let session = store::Session {
            active_vault: Some(fx.link.clone()),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        assert_eq!(launch.choice(), Choice::Root(fx.link.clone(), None));
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            true,
        );
        assert_eq!(moved(&outcome), Some((fx.real.clone(), None)));
        assert!(outcome.land.is_some_and(|land| land.rename));
    }

    #[test]
    fn a_move_elsewhere_when_the_windows_vault_resolves_is_no_rename() {
        // The window sits at the first link, its move to the remembered vault behind
        // the second link held by a panel. The first link's answer keeps the move
        // where it was going, and it is not the window's own vault moving.
        let first = Linked::new("rename-first");
        let second = Linked::new("rename-second");
        let configured = config::vaults([first.link.clone(), second.link.clone()]);
        let session = store::Session {
            active_vault: Some(second.real.clone()),
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        let window = Some(first.link.as_path());
        let now = Instant::now();
        let outcome = launch.resolved(&mut rail, vault_answer(&second.link), (window, true), now);
        assert_eq!(moved(&outcome), Some((second.real.clone(), None)));
        let outcome = launch.resolved(&mut rail, vault_answer(&first.link), (window, false), now);
        assert_eq!(moved(&outcome), Some((second.real.clone(), None)));
        assert!(outcome.land.is_some_and(|land| !land.rename));
    }

    #[test]
    fn a_full_rail_deals_a_new_vault_the_color_a_dropped_one_left() {
        // Every color is remembered and one vault left the config. The vault that
        // took its place wears its color, not one another chip wears.
        let names = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"];
        let chips: Vec<(&str, u32)> = names.iter().copied().zip(VAULT_COLORS).collect();
        let mut paths: Vec<String> = names[1..]
            .iter()
            .map(|n| format!("/home/user/{n}"))
            .collect();
        paths.push("/home/user/new".to_string());
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        let rail = rail_vaults(vaults(&paths), &stored(&chips), None);
        assert_eq!(rail.len(), 8);
        assert_eq!(rail[7].color, VAULT_COLORS[0]);
    }

    #[test]
    fn a_temporary_chip_is_dealt_no_color_a_remembered_chip_may_claim() {
        let fx = Linked::new("temporary-color");
        let elsewhere = fx.dir.join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        let configured = config::vaults([fx.link.clone()]);
        let session = store::Session {
            rail: vec![store::RailVault {
                root: fx.real.clone(),
                color: VAULT_COLORS[0],
                icon: None,
            }],
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(Some(&elsewhere), &session, &configured);
        on_answer(&mut launch, &mut rail, arg_answer(&elsewhere), None, true);
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&elsewhere),
            false,
        );
        assert_eq!(paths(&rail), [fx.real.as_path(), elsewhere.as_path()]);
        assert_ne!(rail[0].color, rail[1].color);
    }

    #[test]
    fn a_layout_is_kept_only_under_a_path_that_answered_as_itself() {
        let fx = Linked::new("keeps");
        let other = fx.dir.clone();
        let configured = config::vaults([fx.link.clone(), other.clone()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        assert!(!launch.keeps(&fx.link));
        assert!(!launch.keeps(&other));
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&other),
            Some(&fx.link),
            true,
        );
        assert!(launch.keeps(&other));
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            false,
        );
        assert!(!launch.keeps(&fx.link));
        assert!(launch.renamed(&fx.link));
        assert!(launch.keeps(&fx.real));
        assert_eq!(launch.current(&fx.link), fx.real);
        assert_eq!(launch.current(&other), other);
    }

    #[test]
    fn a_save_writes_no_layout_under_a_path_that_may_be_a_link() {
        // A note opened before the vault's path answers saves the session. The
        // layout stays out of the file while the path may be a second name for a
        // folder, and once it is known to be one; it is saved under the real path.
        let fx = Linked::new("save-under-link");
        let configured = config::vaults([fx.link.clone()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        let live = |root: &Path| {
            let mut prefs = store::VaultPrefs::default();
            prefs.set_layout(root, vec![root.join("a")], Default::default());
            store::Session {
                active_vault: Some(root.to_path_buf()),
                vaults: prefs,
                ..store::Session::default()
            }
        };
        let saved = launch.session(live(&fx.link), &rail);
        assert_eq!(saved.active_vault.as_deref(), Some(fx.link.as_path()));
        assert_eq!(saved.vaults.get(&fx.link), None);
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            false,
        );
        let saved = launch.session(live(&fx.link), &rail);
        assert_eq!(saved.vaults.get(&fx.link), None);
        let saved = launch.session(live(&fx.real), &rail);
        assert!(saved.vaults.get(&fx.real).is_some());
    }

    #[test]
    fn a_vault_new_to_the_rail_is_dealt_no_color_a_remembered_chip_wears() {
        // The remembered chip of a vault the config names through a link is claimed
        // only once the link resolves, so its color is not dealt to another meanwhile.
        let fx = Linked::new("colors");
        let shared = fx.dir.join("shared");
        let fresh = fx.dir.join("fresh");
        let configured = config::vaults([fx.link.clone(), shared.clone(), fresh.clone()]);
        let session = store::Session {
            rail: vec![
                store::RailVault {
                    root: fx.real.clone(),
                    color: VAULT_COLORS[2],
                    icon: None,
                },
                store::RailVault {
                    root: shared.clone(),
                    color: VAULT_COLORS[0],
                    icon: None,
                },
            ],
            ..store::Session::default()
        };
        let (mut launch, mut rail) = start(None, &session, &configured);
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&shared),
            false,
        );
        assert_eq!(
            paths(&rail),
            [fx.real.as_path(), shared.as_path(), fresh.as_path()]
        );
        assert_eq!(rail[0].color, VAULT_COLORS[2]);
        let mut colors: Vec<u32> = rail.iter().map(|v| v.color).collect();
        colors.sort_unstable();
        colors.dedup();
        assert_eq!(colors.len(), 3, "every chip wears a color of its own");
    }

    #[test]
    fn a_chip_a_merge_removes_releases_its_bitmaps() {
        let fx = Linked::new("release");
        let configured = config::vaults([fx.link.clone(), fx.real.clone()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        let keys = IconKeys {
            rest: "vault-icon-1".to_string(),
            hover: "vault-icon-2".to_string(),
        };
        rail[1].icon_keys = Some(keys.clone());
        let outcome = on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            false,
        );
        assert_eq!(paths(&rail), [fx.real.as_path()]);
        assert_eq!(outcome.released, [keys]);
    }

    #[test]
    fn a_chip_re_keyed_asks_again_for_a_picture_baked_under_its_old_path() {
        // A bake in flight names the chip by its old path, so its answer finds no
        // chip; the re-keyed chip asks again rather than wait on it.
        let fx = Linked::new("rebake");
        let configured = config::vaults([fx.link.clone()]);
        let (mut launch, mut rail) = start(None, &store::Session::default(), &configured);
        rail[0].set_icon(Some(crate::icon::VaultIcon {
            source: PathBuf::from("/home/user/pictures/chip.png"),
            x: 0,
            y: 0,
            side: 64,
        }));
        let px = crate::icon::ChipPx {
            side: 32,
            radius: 6,
        };
        let epoch = rail[0].bake_wanted(px).map(|(_, epoch)| epoch).unwrap();
        rail[0].bake_sent(epoch, px);
        assert!(rail[0].bake_wanted(px).is_none());
        on_answer(
            &mut launch,
            &mut rail,
            vault_answer(&fx.link),
            Some(&fx.link),
            false,
        );
        assert_eq!(paths(&rail), [fx.real.as_path()]);
        assert!(rail[0].bake_wanted(px).is_some());
    }
}
