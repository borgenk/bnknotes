//! The state lane: what the editor keeps in the config and state folders. The session
//! state, the config file's vault lines and the chip pictures are read and written
//! here, one request at a time, so their writes keep the order they were asked in.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::config::{self, Config, Dirs};
use crate::icon::{self, ChipPx, VaultIcon};
use crate::lane::Outbox;
use crate::lane::disk::{self, FileLock};
use crate::lane::image::MAX_PICTURE_BYTES;
use crate::platform::error::{Error, Result};
use crate::render::image::{self, Image, Limits};
use crate::store::{self, Session};
use crate::theme::ICON_HOVER_ZOOM;

/// The tag every state request carries. The state lane is never replaced, since its
/// work is on the editor's own folders and not on any vault, so its requests name no
/// vault generation.
pub(crate) const TAG: u64 = 0;

/// Requests the lane's queue holds: one session save, MAX_BAKES chip bakes, and
/// room above both for what the rail's menu asks.
pub(crate) const QUEUE: usize = 8;

/// Most chip bakes the frame thread keeps in flight. Each reads and decodes a whole
/// picture, so a rail of pictured chips must not fill the queue and turn away a
/// paste, a clear or a new vault.
pub(crate) const MAX_BAKES: usize = 2;

const _: () = assert!(QUEUE >= 1 + MAX_BAKES + 4, "room for the menu's requests");

/// Most session snapshots waiting at once: one per vault the rail can hold (the
/// configured ones and a temporary one) and one for a window with no vault.
const MAX_WAITING: usize = config::MAX_VAULTS + 2;

/// One chip's two bitmaps: its square of the picture at rest, and the same square
/// taken ICON_HOVER_ZOOM closer in for under the pointer, both rounded to the chip's
/// corners.
pub(crate) struct Baked {
    pub rest: Image,
    pub hover: Image,
}

pub(crate) enum Request {
    SaveSession {
        seq: u64,
        session: Box<Session>,
    },
    AddVault {
        vault: PathBuf,
    },
    /// stale is the picture the chip wore when the paste was asked for, deleted
    /// once the new one is kept.
    PasteIcon {
        op: u64,
        vault: PathBuf,
        bytes: Vec<u8>,
        px: ChipPx,
        stale: Option<PathBuf>,
    },
    /// source is the picture the chip wore.
    ClearIcon {
        vault: PathBuf,
        source: PathBuf,
    },
    BakeIcon {
        vault: PathBuf,
        icon: VaultIcon,
        px: ChipPx,
        epoch: u64,
    },
}

pub(crate) enum Answer {
    SessionSaved {
        seq: u64,
        result: std::result::Result<(), String>,
    },
    VaultAdded {
        vault: PathBuf,
        result: std::result::Result<(), String>,
    },
    IconPasted {
        op: u64,
        vault: PathBuf,
        px: ChipPx,
        result: std::result::Result<(VaultIcon, Baked), String>,
    },
    IconCleared {
        vault: PathBuf,
        result: std::result::Result<(), String>,
    },
    IconBaked {
        vault: PathBuf,
        px: ChipPx,
        epoch: u64,
        result: std::result::Result<Baked, String>,
    },
}

/// The lane's core: the folders it keeps everything in. A write to one that has no
/// place fails and says why.
pub(crate) struct Core {
    dirs: Dirs,
}

impl Core {
    pub fn new(dirs: Dirs) -> Self {
        Self { dirs }
    }
}

impl crate::lane::Core for Core {
    type Request = Request;
    type Answer = Answer;

    fn serve(&mut self, request: Request, out: &Outbox<Answer>) {
        out.send(match request {
            Request::SaveSession { seq, session } => Answer::SessionSaved {
                seq,
                result: self
                    .dirs
                    .state()
                    .and_then(|dir| save_session(&dir.join(store::FILENAME), &session))
                    .map_err(text),
            },
            Request::AddVault { vault } => {
                let result = add_vault(&self.dirs, &vault).map_err(text);
                Answer::VaultAdded { vault, result }
            }
            Request::PasteIcon {
                op,
                vault,
                bytes,
                px,
                stale,
            } => {
                let result = self
                    .dirs
                    .state()
                    .and_then(|dir| paste_icon(dir, &vault, &bytes, px, stale.as_deref()))
                    .map_err(text);
                Answer::IconPasted {
                    op,
                    vault,
                    px,
                    result,
                }
            }
            Request::ClearIcon { vault, source } => {
                let result = self
                    .dirs
                    .state()
                    .and_then(|dir| clear_icon(dir, &vault, &source))
                    .map_err(text);
                Answer::IconCleared { vault, result }
            }
            Request::BakeIcon {
                vault,
                icon,
                px,
                epoch,
            } => Answer::IconBaked {
                vault,
                px,
                epoch,
                result: bake_icon(&icon, px).map_err(text),
            },
        });
    }
}

fn text(e: Error) -> String {
    e.to_string()
}

/// What the editor reads before its first frame: the config, and the session state
/// the window reopens as. Each falls back to its defaults, so a missing or broken
/// file never stops the editor opening.
pub(crate) fn startup(dirs: &Dirs) -> (Config, Session) {
    let config = dirs.config.as_ref().map(|dir| dir.join(config::FILENAME));
    let session = dirs.state.as_ref().map(|dir| dir.join(store::FILENAME));
    (
        config.map_or_else(Config::default, |path| load_config(&path)),
        session.map_or_else(Session::default, |path| load_session(&path)),
    )
}

/// Read and parse the config at path. A file that is not there is the common case
/// and stays silent; one that cannot be read, or is too big to be a config, logs and
/// leaves the defaults standing.
fn load_config(path: &Path) -> Config {
    match read_config(path) {
        Ok(Some(text)) => {
            let (config, problems) = config::parse(&text);
            for problem in problems {
                eprintln!("bnknotes: {}:{problem}", path.display());
            }
            config
        }
        Ok(None) => Config::default(),
        Err(e) => {
            eprintln!("bnknotes: ignoring config {}: {e}", path.display());
            Config::default()
        }
    }
}

/// The config file's text, None when there is no file yet. The size is checked
/// before the read allocates, so a huge file (a note saved over the config by
/// accident) is refused, as is anything that is not a regular file.
fn read_config(path: &Path) -> Result<Option<String>> {
    let Some((bytes, _)) = disk::read_regular(path, config::CONFIG_MAX_BYTES)? else {
        return Ok(None);
    };
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| Error::msg("the config is not UTF-8 text"))
}

/// Name vault in the config file, creating the file and its folder for the first one.
/// A vault the config already names is left alone. The line is appended under the
/// lock, so the rest of the file stays as the user wrote it.
fn add_vault(dirs: &Dirs, vault: &Path) -> Result<()> {
    let line = config::vault_line(vault)?;
    let dir = dirs.config()?;
    std::fs::create_dir_all(dir)?;
    let _lock = dirs.state.as_ref().and_then(|state| {
        std::fs::create_dir_all(state).ok()?;
        FileLock::acquire(&state.join(config::LOCK_FILENAME))
    });
    let path = dir.join(config::FILENAME);
    let mut text = read_config(&path)?.unwrap_or_default();
    if config::vault_paths(&text).iter().any(|p| p == vault) {
        return Ok(());
    }
    // A config whose last line has no break of its own would otherwise swallow the
    // new field onto the end of it.
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(&line);
    disk::save_atomic(&path, text.as_bytes())?;
    Ok(())
}

/// Read and decode the session state at path, falling back to the first-run default
/// on a missing, unreadable, corrupt or wrong-version file. Reads need no lock: a
/// save is an atomic rename.
fn load_session(path: &Path) -> Session {
    match disk::read_regular(path, store::MAX_BYTES) {
        Ok(Some((bytes, _))) => store::decode(&bytes)
            .map(Session::sanitized)
            .unwrap_or_else(|e| {
                eprintln!(
                    "bnknotes: ignoring unreadable state file {}: {e}",
                    path.display()
                );
                Session::default()
            }),
        Ok(None) => Session::default(),
        Err(e) => {
            eprintln!("bnknotes: cannot read state file {}: {e}", path.display());
            Session::default()
        }
    }
}

/// Write session to path, creating its folder if needed. The read, merge and
/// atomic write run under an exclusive lock, and only the window fields and
/// session's own active vault replace what is on disk.
fn save_session(path: &Path, session: &Session) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let _lock = FileLock::acquire(&path.with_file_name(store::LOCK_FILENAME));
    let merged = store::merged_session(&load_session(path), session);
    disk::save_atomic(path, &store::encode(&merged)?)?;
    Ok(())
}

/// Keep bytes as vault's chip picture in the state folder dir and bake the chip it
/// makes at px. They are decoded and baked before anything is written, so a failure
/// leaves the folder as it was. A vault keeps one file: its others are deleted.
fn paste_icon(
    dir: &Path,
    vault: &Path,
    bytes: &[u8],
    px: ChipPx,
    stale: Option<&Path>,
) -> Result<(VaultIcon, Baked)> {
    let picture = Image::decode(bytes, Limits::default())?;
    let ext = image::extension(bytes).ok_or_else(|| Error::msg("not a picture this reads"))?;
    let folder = icon::folder(dir);
    let (x, y, side) = icon::center_square(picture.width, picture.height);
    let icon = VaultIcon {
        source: folder.join(icon::file_name(vault, ext)),
        x,
        y,
        side,
    };
    let baked =
        bake(&picture, &icon, px).ok_or_else(|| Error::msg("the picture has no square to show"))?;
    std::fs::create_dir_all(&folder)?;
    disk::save_atomic(&icon.source, bytes)?;
    for other in image::extensions().filter(|other| *other != ext) {
        let _ = std::fs::remove_file(folder.join(icon::file_name(vault, other)));
    }
    if let Some(stale) = stale
        && stale != icon.source
    {
        let _ = std::fs::remove_file(stale);
    }
    Ok((icon, baked))
}

/// Delete source, the picture vault's chip wore, and the picture under every name
/// a paste into the state folder dir can give it. A file already gone is the
/// state wanted.
fn clear_icon(dir: &Path, vault: &Path, source: &Path) -> Result<()> {
    let folder = icon::folder(dir);
    let names = image::extensions().map(|ext| folder.join(icon::file_name(vault, ext)));
    let mut result = Ok(());
    for path in std::iter::once(source.to_path_buf()).chain(names) {
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => result = Err(e.into()),
            _ => {}
        }
    }
    result
}

/// Read icon's picture and bake it at px. Fails when the file has moved, been
/// deleted, or no longer decodes.
fn bake_icon(icon: &VaultIcon, px: ChipPx) -> Result<Baked> {
    let Some((bytes, _)) = disk::read_regular(&icon.source, MAX_PICTURE_BYTES)? else {
        return Err(Error::msg("the picture is gone"));
    };
    let picture = Image::decode(&bytes, Limits::default())?;
    bake(&picture, icon, px).ok_or_else(|| Error::msg("the picture has no square to show"))
}

/// One decode, two crops: icon's square of picture and the square closer in, each
/// resampled to the chip and rounded to its corners.
fn bake(picture: &Image, icon: &VaultIcon, px: ChipPx) -> Option<Baked> {
    let mut rest = picture.crop_scaled(icon.x, icon.y, icon.side, px.side)?;
    rest.round_corners(px.radius);
    let (hx, hy, hside) = zoomed_square(icon.x, icon.y, icon.side);
    let mut hover = picture.crop_scaled(hx, hy, hside, px.side)?;
    hover.round_corners(px.radius);
    Some(Baked { rest, hover })
}

/// The square (x, y, side) taken ICON_HOVER_ZOOM closer in, about the same middle:
/// what a chip shows under the pointer, so the picture pushes toward the pointer
/// while the chip itself stays where it was and the rail's rhythm never wobbles.
fn zoomed_square(x: u32, y: u32, side: u32) -> (u32, u32, u32) {
    let zoomed = ((side as f32 / ICON_HOVER_ZOOM) as u32).max(1).min(side);
    let inset = (side - zoomed) / 2;
    (x + inset, y + inset, zoomed)
}

/// The frame thread's side of saving the session: the save in flight, and the
/// snapshots waiting behind it. A waiting snapshot is replaced only by a newer one
/// for the same vault, so the tabs of a vault being left reach the file.
#[derive(Default)]
pub(crate) struct SessionDesk {
    in_flight: Option<u64>,
    waiting: Vec<Session>,
    next: u64,
}

impl SessionDesk {
    /// Take a snapshot to save. It replaces a waiting one for the same active vault
    /// and goes behind the others, since its window fields are the newest. Past the
    /// cap the oldest snapshot goes, and with it that vault's last layout change.
    pub fn want(&mut self, session: Session) {
        if let Some(i) = self
            .waiting
            .iter()
            .position(|w| w.active_vault == session.active_vault)
        {
            self.waiting.remove(i);
        } else if self.waiting.len() >= MAX_WAITING {
            self.waiting.remove(0);
        }
        self.waiting.push(session);
    }

    /// The save to send now: the oldest waiting snapshot, when none is in flight.
    pub fn next(&mut self) -> Option<Request> {
        if self.in_flight.is_some() || self.waiting.is_empty() {
            return None;
        }
        let session = Box::new(self.waiting.remove(0));
        let seq = self.next;
        self.next += 1;
        self.in_flight = Some(seq);
        Some(Request::SaveSession { seq, session })
    }

    /// The lane had no room for request, which next gave out: it waits again, first
    /// in line.
    pub fn refused(&mut self, request: Request) {
        if let Request::SaveSession { seq, session } = request
            && self.in_flight == Some(seq)
        {
            self.in_flight = None;
            self.waiting.insert(0, *session);
        }
    }

    /// The save seq answered, written or not.
    pub fn saved(&mut self, seq: u64) {
        if self.in_flight == Some(seq) {
            self.in_flight = None;
        }
    }

    /// Whether every snapshot wanted has been answered.
    pub fn is_idle(&self) -> bool {
        self.in_flight.is_none() && self.waiting.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use crate::platform::test_dir::TestDir;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use crate::config::{self, Config, Dirs, VaultKind};
    use crate::icon::{ChipPx, VaultIcon};
    use crate::lane::state::*;
    use crate::lane::{Lane, Wake};
    use crate::platform::ffi::PollSet;
    use crate::store::tests::{rail_of, session_on, tab_of, vault_with};

    fn snapshot(root: Option<&str>, width: u32) -> Session {
        Session {
            window: (width, 700),
            active_vault: root.map(PathBuf::from),
            ..Session::default()
        }
    }

    fn sent(request: Option<Request>) -> (u64, Box<Session>) {
        match request {
            Some(Request::SaveSession { seq, session }) => (seq, session),
            _ => panic!("expected a session save"),
        }
    }

    #[test]
    fn session_desk_holds_one_waiting_snapshot_per_vault() {
        let mut desk = SessionDesk::default();
        desk.want(snapshot(Some("/a"), 500));
        let (seq, _) = sent(desk.next());
        for width in 501..551 {
            desk.want(snapshot(Some("/a"), width));
        }
        assert!(desk.next().is_none(), "one save in flight");
        assert_eq!(desk.waiting.len(), 1, "fifty wants leave one waiting");
        desk.saved(seq);
        let (_, session) = sent(desk.next());
        assert_eq!(session.window.0, 550, "the newest snapshot is the one kept");
    }

    #[test]
    fn a_leaving_vaults_snapshot_survives_a_newer_one() {
        let mut desk = SessionDesk::default();
        desk.want(snapshot(Some("/x"), 500));
        let (first, _) = sent(desk.next());
        desk.want(snapshot(Some("/a"), 501));
        desk.want(snapshot(Some("/b"), 502));
        desk.saved(first);
        let (a, session) = sent(desk.next());
        assert_eq!(session.active_vault.as_deref(), Some(Path::new("/a")));
        desk.saved(a);
        let (b, session) = sent(desk.next());
        assert_eq!(session.active_vault.as_deref(), Some(Path::new("/b")));
        desk.saved(b);
        assert!(desk.is_idle());
    }

    #[test]
    fn a_newer_snapshot_goes_behind_the_other_vaults() {
        // B's snapshot waits while A's is replaced: the replacement is the newest
        // window, so it goes last and its window fields are the ones left on disk.
        let mut desk = SessionDesk::default();
        desk.want(snapshot(Some("/x"), 500));
        let (first, _) = sent(desk.next());
        desk.want(snapshot(Some("/a"), 501));
        desk.want(snapshot(Some("/b"), 502));
        desk.want(snapshot(Some("/a"), 503));
        desk.saved(first);
        let (b, session) = sent(desk.next());
        assert_eq!(session.window.0, 502);
        desk.saved(b);
        let (_, session) = sent(desk.next());
        assert_eq!(session.window.0, 503);
    }

    #[test]
    fn a_refused_save_is_sent_next() {
        let mut desk = SessionDesk::default();
        desk.want(snapshot(Some("/a"), 500));
        desk.want(snapshot(Some("/b"), 501));
        let request = desk.next().expect("a save");
        desk.refused(request);
        let (_, session) = sent(desk.next());
        assert_eq!(session.window.0, 500, "the refused save keeps its turn");
    }

    #[test]
    fn the_waiting_snapshots_are_capped() {
        let mut desk = SessionDesk::default();
        desk.want(snapshot(None, 400));
        let _ = sent(desk.next());
        for i in 0..(MAX_WAITING + 10) {
            desk.want(snapshot(Some(&format!("/v{i}")), 500));
        }
        assert_eq!(desk.waiting.len(), MAX_WAITING);
    }

    #[test]
    fn session_saves_land_in_order() {
        let dir = TestDir::new("order");
        let path = dir.join(store::FILENAME);
        save_session(&path, &snapshot(Some("/a"), 600)).expect("first save");
        save_session(&path, &snapshot(Some("/a"), 900)).expect("second save");
        assert_eq!(load_session(&path).window.0, 900);
    }

    #[test]
    fn a_save_then_a_load_round_trips() {
        // Only the active vault reaches a fresh file: an instance is in one vault, so
        // that is the only one it can have.
        let dir = TestDir::new("roundtrip");
        let path = dir.join(store::FILENAME);
        let s = session_on(
            "/home/user/notes",
            vec![vault_with("/home/user/notes", "/home/user/notes/todo.md")],
        );
        save_session(&path, &s).expect("save");
        assert_eq!(load_session(&path), s);
    }

    #[test]
    fn a_second_instance_save_keeps_the_first_instances_vault() {
        // Two instances on different vaults: the second save must not reset the
        // first's vault to stale state. Modeled sequentially on one file, since each
        // save re-reads the latest before writing.
        let dir = TestDir::new("concurrent");
        let path = dir.join(store::FILENAME);
        let both = |root, x, y| session_on(root, vec![vault_with("/x", x), vault_with("/y", y)]);
        save_session(&path, &both("/x", "/x/x1.md", "/y/y1.md")).expect("seed");
        // Instance A, on /x, advances /x to x2. Its /y copy is the stale y1.
        save_session(&path, &both("/x", "/x/x2.md", "/y/y1.md")).expect("save A");
        // Instance B, on /y, advances /y to y2. It never saw x2, so a blind
        // overwrite here would roll /x back to x1.
        save_session(&path, &both("/y", "/x/x1.md", "/y/y2.md")).expect("save B");
        let loaded = load_session(&path);
        assert_eq!(
            tab_of(&loaded, "/x"),
            "/x/x2.md",
            "A's vault survived B's save"
        );
        assert_eq!(tab_of(&loaded, "/y"), "/y/y2.md", "B's vault was written");
    }

    #[test]
    fn a_rail_survives_a_save_from_an_instance_in_another_vault() {
        // An instance parked in /y still writes the whole rail, so dragging a chip in
        // one window is not undone by a save from another.
        let dir = TestDir::new("rail");
        let path = dir.join(store::FILENAME);
        let mut dragged = session_on("/x", vec![vault_with("/x", "/x/x1.md")]);
        dragged.rail = rail_of(&["/y", "/x"]);
        save_session(&path, &dragged).expect("seed");
        let mut elsewhere = session_on("/y", vec![vault_with("/y", "/y/y1.md")]);
        elsewhere.rail = rail_of(&["/y", "/x"]);
        save_session(&path, &elsewhere).expect("save");
        assert_eq!(load_session(&path).rail, rail_of(&["/y", "/x"]));
    }

    /// A config and a state folder in dir, neither made yet.
    fn dirs_in(dir: &Path) -> Dirs {
        Dirs {
            config: Some(dir.join("config")),
            state: Some(dir.join("state")),
        }
    }

    fn config_file(dirs: &Dirs) -> PathBuf {
        dirs.config()
            .expect("a config folder")
            .join(config::FILENAME)
    }

    fn config_with(name: &str, text: &str) -> (TestDir, Dirs) {
        let dir = TestDir::new(name);
        let dirs = dirs_in(&dir);
        std::fs::create_dir(dirs.config().expect("a config folder")).expect("make it");
        std::fs::write(config_file(&dirs), text).expect("write config");
        (dir, dirs)
    }

    fn vault_paths(dirs: &Dirs) -> Vec<PathBuf> {
        load_config(&config_file(dirs))
            .vaults
            .iter()
            .map(|v| v.path.clone())
            .collect()
    }

    #[test]
    fn add_vault_writes_the_first_one_into_a_config_that_is_not_there_yet() {
        // The folder is made too, as a first "Save as vault" on a fresh account needs.
        let dir = TestDir::new("first");
        let dirs = dirs_in(&dir);
        add_vault(&dirs, Path::new("/home/user/notes")).expect("add");
        assert_eq!(
            std::fs::read_to_string(config_file(&dirs)).expect("read"),
            "vault /home/user/notes\n"
        );
    }

    #[test]
    fn add_vault_appends_and_leaves_the_rest_of_the_file_alone() {
        // A user's comments, their ordering, and a field this version does not read
        // all survive being written to.
        let before = "# my vaults\nvault /home/user/notes\n\nfuture_option whatever\n";
        let (_dir, dirs) = config_with("append", before);
        add_vault(&dirs, Path::new("/home/user/work")).expect("add");
        assert_eq!(
            std::fs::read_to_string(config_file(&dirs)).expect("read"),
            format!("{before}vault /home/user/work\n")
        );
    }

    #[test]
    fn add_vault_does_not_run_onto_a_last_line_without_a_break() {
        let (_dir, dirs) = config_with("nobreak", "vault /home/user/notes");
        add_vault(&dirs, Path::new("/home/user/work")).expect("add");
        assert_eq!(
            vault_paths(&dirs),
            [
                PathBuf::from("/home/user/notes"),
                PathBuf::from("/home/user/work")
            ]
        );
    }

    #[test]
    fn add_vault_leaves_a_vault_the_config_already_names() {
        let before = "vault /home/user/notes\n";
        let (_dir, dirs) = config_with("dup", before);
        add_vault(&dirs, Path::new("/home/user/notes")).expect("add");
        let after = std::fs::read_to_string(config_file(&dirs)).expect("read");
        assert_eq!(after, before);
    }

    #[test]
    fn add_vault_then_load_reads_it_back() {
        let dir = TestDir::new("readback");
        let dirs = dirs_in(&dir);
        add_vault(&dirs, Path::new("/home/user/notes")).expect("add");
        add_vault(&dirs, Path::new("/home/user/work")).expect("add");
        let vaults = load_config(&config_file(&dirs)).vaults;
        assert_eq!(
            vaults.iter().map(|v| v.path.clone()).collect::<Vec<_>>(),
            [
                PathBuf::from("/home/user/notes"),
                PathBuf::from("/home/user/work")
            ]
        );
        // Read back from the config, both are saved vaults, not temporary ones.
        assert!(vaults.iter().all(|v| v.kind == VaultKind::Saved));
    }

    #[test]
    fn a_linked_config_folder_is_written_where_it_points() {
        let (dir, shared) = config_with("linked", "font serif\n");
        let link = dir.join("link");
        std::os::unix::fs::symlink(shared.config().expect("a folder"), &link).expect("link");
        let dirs = Dirs {
            config: Some(link.clone()),
            ..shared.clone()
        };
        add_vault(&dirs, Path::new("/home/user/notes")).expect("add");
        assert_eq!(vault_paths(&shared), [PathBuf::from("/home/user/notes")]);
        assert!(link.is_symlink(), "the link stays");
    }

    #[test]
    fn add_vault_refuses_a_path_the_line_format_cannot_hold() {
        // No escaping in the format, so a path a parse could not read back is an
        // error rather than a line that silently names another directory.
        let dir = TestDir::new("unwritable");
        let dirs = dirs_in(&dir);
        assert!(add_vault(&dirs, Path::new("/home/user/two\nlines")).is_err());
        assert!(add_vault(&dirs, Path::new("/home/user/padded ")).is_err());
        assert!(add_vault(&dirs, Path::new("")).is_err());
        // None of them left a config behind.
        assert!(!config_file(&dirs).exists());
    }

    #[test]
    fn a_missing_config_is_the_defaults() {
        let dir = TestDir::new("missing");
        let path = dir.join("not-written");
        assert_eq!(load_config(&path).vaults, Config::default().vaults);
    }

    #[test]
    fn an_oversized_config_is_the_defaults() {
        // A note saved over the config by accident is refused, not read in.
        let huge = "# padding\n".repeat(config::CONFIG_MAX_BYTES as usize);
        let (_dir, dirs) = config_with("huge", &huge);
        assert_eq!(vault_paths(&dirs), Vec::<PathBuf>::new());
    }

    unsafe extern "C" {
        fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
    }

    #[test]
    fn a_state_file_or_icon_that_is_no_file_is_refused_without_waiting() {
        let dir = TestDir::new("no-file");
        // A fifo with no writer: a blocking open of it would never return.
        for name in [store::FILENAME, config::FILENAME, "icon.png"] {
            let c = std::ffi::CString::new(dir.join(name).to_str().unwrap()).unwrap();
            // SAFETY: c is a valid NUL-terminated path.
            assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0);
        }
        assert_eq!(load_session(&dir.join(store::FILENAME)), Session::default());
        let (config, session) = startup(&Dirs {
            config: Some(dir.to_path_buf()),
            state: Some(dir.to_path_buf()),
        });
        assert_eq!(session, Session::default());
        assert_eq!(config.vaults, Config::default().vaults);
        let icon = |name: &str| VaultIcon {
            source: dir.join(name),
            x: 0,
            y: 0,
            side: 16,
        };
        let refused = |name: &str| bake_icon(&icon(name), PX).map(|_| ()).map_err(text);
        assert_eq!(refused("icon.png"), Err("not a regular file".to_string()));
        assert_eq!(refused("gone.png"), Err("the picture is gone".to_string()));
        // A state file past the bound is not read in.
        let big = dir.join("big.bin");
        let file = std::fs::File::create(&big).expect("create");
        file.set_len(store::MAX_BYTES + 1).expect("a sparse file");
        assert_eq!(load_session(&big), Session::default());
    }

    #[test]
    fn startup_reads_the_config_and_the_session_from_their_folders() {
        let (_dir, dirs) = config_with("startup", "vault /home/user/notes\n");
        let state = dirs.state().expect("a state folder").join(store::FILENAME);
        save_session(&state, &snapshot(Some("/a"), 777)).expect("state");
        let (config, session) = startup(&dirs);
        assert_eq!(config.vaults.len(), 1);
        assert_eq!(session.window.0, 777);
        let (config, session) = startup(&Dirs::default());
        assert!(config.vaults.is_empty());
        assert_eq!(session, Session::default());
    }

    const PX: ChipPx = ChipPx {
        side: 34,
        radius: 8,
    };

    fn picture(width: u32, height: u32) -> Vec<u8> {
        crate::dev::corpus::png(width, height, |x, y| [x as u8, y as u8, 90])
    }

    #[test]
    fn a_pasted_picture_is_kept_once_per_vault_and_cleared() {
        let dir = TestDir::new("paste");
        let vault = Path::new("/home/user/notes");
        let (icon, baked) = paste_icon(&dir, vault, &picture(300, 120), PX, None).expect("paste");
        assert!(icon.source.starts_with(icon::folder(&dir)));
        assert_eq!(
            (icon.x, icon.y, icon.side),
            (90, 0, 120),
            "the middle square"
        );
        assert_eq!((baked.rest.width, baked.hover.width), (34, 34));
        // The same vault's next picture takes the same file.
        let stale = Some(icon.source.as_path());
        let (again, _) = paste_icon(&dir, vault, &picture(50, 50), PX, stale).expect("again");
        assert_eq!(again.source, icon.source);
        assert!(again.source.exists(), "a picture pasted over itself stays");
        assert!(bake_icon(&again, PX).is_ok());
        clear_icon(&dir, vault, &again.source).expect("clear");
        assert!(!again.source.exists());
        assert!(
            bake_icon(&again, PX).is_err(),
            "a cleared picture does not bake"
        );
        clear_icon(&dir, vault, &again.source).expect("clearing nothing is not an error");
    }

    #[test]
    fn a_paste_and_a_clear_delete_the_file_the_chip_wore() {
        // A chip's stored picture need not sit under the name the vault's path gives
        // it now; the file it wore is the one that goes.
        let dir = TestDir::new("wore");
        let vault = Path::new("/home/user/notes");
        let worn = dir.join("worn.png");
        std::fs::write(&worn, picture(20, 20)).expect("a worn picture");
        let (icon, _) = paste_icon(&dir, vault, &picture(20, 20), PX, Some(&worn)).expect("paste");
        assert!(!worn.exists(), "the replaced picture goes");
        std::fs::write(&worn, picture(20, 20)).expect("worn again");
        clear_icon(&dir, vault, &worn).expect("clear");
        assert!(!worn.exists(), "the worn picture goes");
        assert!(!icon.source.exists(), "and so does the vault's own name");
    }

    #[test]
    fn a_paste_that_is_not_a_picture_keeps_nothing() {
        let dir = TestDir::new("not-a-picture");
        let worn = dir.join("worn.png");
        std::fs::write(&worn, b"kept").expect("a worn picture");
        let stale = Some(worn.as_path());
        assert!(paste_icon(&dir, Path::new("/v"), b"not a picture", PX, stale).is_err());
        assert!(worn.exists(), "a failed paste deletes nothing");
        assert!(!icon::folder(&dir).exists());
    }

    #[test]
    fn the_hover_square_is_the_same_square_closer_in() {
        // Smaller, so the picture fills the chip more; centered on the same middle, so
        // it pushes toward the pointer rather than drifting to a corner.
        let (x, y, side) = zoomed_square(100, 200, 400);
        assert!(side < 400, "closer in");
        assert!(side > 300, "not so close the picture is lost");
        assert_eq!(x + side / 2, 100 + 400 / 2, "the same middle across");
        assert_eq!(y + side / 2, 200 + 400 / 2, "the same middle down");
    }

    #[test]
    fn the_hover_square_stays_inside_the_square_it_zooms() {
        // It is a crop of the picture, so it cannot reach past what was cropped.
        for side in [1u32, 2, 3, 34, 400, 4000] {
            let (x, y, zoomed) = zoomed_square(10, 20, side);
            assert!(zoomed >= 1, "side {side} keeps a pixel");
            assert!(zoomed <= side, "side {side} does not grow");
            assert!(x + zoomed <= 10 + side, "side {side} fits across");
            assert!(y + zoomed <= 20 + side, "side {side} fits down");
        }
    }

    fn state_lane(wake: &Wake, dirs: Dirs) -> Lane<Core> {
        Lane::start("state", QUEUE, 64, wake, move || Core::new(dirs.clone()))
            .expect("start the state lane")
    }

    /// The next answer, parked on the wake as the frame loop parks, or None once
    /// within passes the wake stays quiet for the given time.
    fn next(lane: &Lane<Core>, wake: &Wake, within: Duration) -> Option<Answer> {
        let deadline = Instant::now() + within;
        let mut poll = PollSet::new();
        loop {
            if let Some(answer) = lane.try_answer() {
                return Some(answer);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            poll.clear();
            poll.add(wake.fd());
            poll.wait(Some(left)).expect("poll the wake");
            wake.drain();
        }
    }

    const ANSWER_WITHIN: Duration = Duration::from_secs(10);

    #[test]
    fn a_held_state_lane_does_not_hold_its_caller() {
        let dir = TestDir::new("held");
        let wake = Wake::new().expect("wake");
        let dirs = dirs_in(&dir);
        let state = dirs.state().expect("a state folder").to_path_buf();
        std::fs::create_dir(&state).expect("make it");
        let lane = state_lane(&wake, dirs);
        let lock = crate::lane::disk::FileLock::acquire(&state.join(store::LOCK_FILENAME))
            .expect("hold the state lock");
        let mut desk = SessionDesk::default();
        desk.want(snapshot(Some("/a"), 640));
        let request = desk.next().expect("a save");
        let started = Instant::now();
        assert!(lane.send(0, request).is_ok(), "the request is queued");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "sending does not wait for the lane"
        );
        desk.want(snapshot(Some("/a"), 641));
        assert!(
            desk.next().is_none(),
            "the next snapshot waits behind the held one"
        );
        assert!(
            next(&lane, &wake, Duration::from_millis(200)).is_none(),
            "nothing answers while the lock is held"
        );
        drop(lock);
        match next(&lane, &wake, ANSWER_WITHIN) {
            Some(Answer::SessionSaved { seq, result }) => {
                assert!(result.is_ok());
                desk.saved(seq);
            }
            _ => panic!("expected the session save's answer"),
        }
        // A request after it answers after it, so its answer proves no second one.
        assert!(lane.send(0, desk.next().expect("the waiting save")).is_ok());
        assert!(matches!(
            next(&lane, &wake, ANSWER_WITHIN),
            Some(Answer::SessionSaved { result: Ok(()), .. })
        ));
        assert!(lane.try_answer().is_none());
    }

    /// One of every request, some of which fail in a healthy folder.
    fn every_request(dir: &Path) -> Vec<Request> {
        let vault = PathBuf::from("/home/user/notes");
        let kept = dir.join("kept.png");
        std::fs::write(&kept, picture(40, 40)).expect("a picture to bake");
        let icon = |source: PathBuf| VaultIcon {
            source,
            x: 0,
            y: 0,
            side: 40,
        };
        vec![
            Request::SaveSession {
                seq: 0,
                session: Box::new(snapshot(Some("/a"), 600)),
            },
            Request::AddVault {
                vault: vault.clone(),
            },
            Request::AddVault {
                vault: PathBuf::from("/two\nlines"),
            },
            Request::PasteIcon {
                op: 3,
                vault: vault.clone(),
                bytes: b"not a picture".to_vec(),
                px: PX,
                stale: None,
            },
            Request::PasteIcon {
                op: 4,
                vault: vault.clone(),
                bytes: picture(64, 48),
                px: PX,
                stale: None,
            },
            Request::ClearIcon {
                vault: vault.clone(),
                source: dir.join("never-written.png"),
            },
            Request::BakeIcon {
                vault: vault.clone(),
                icon: icon(kept),
                px: PX,
                epoch: 6,
            },
            Request::BakeIcon {
                vault,
                icon: icon(dir.join("gone.png")),
                px: PX,
                epoch: 7,
            },
        ]
    }

    /// Which kind of request an answer is for, and whether it succeeded.
    fn ticket(answer: &Answer) -> (&'static str, bool) {
        match answer {
            Answer::SessionSaved { result, .. } => ("save", result.is_ok()),
            Answer::VaultAdded { result, .. } => ("add", result.is_ok()),
            Answer::IconPasted { result, .. } => ("paste", result.is_ok()),
            Answer::IconCleared { result, .. } => ("clear", result.is_ok()),
            Answer::IconBaked { result, .. } => ("bake", result.is_ok()),
        }
    }

    /// Send every request to a lane over dirs and collect the answers until the last
    /// request's. One thread answers in order, so nothing comes after it.
    fn answers(dirs: Dirs, requests: Vec<Request>) -> Vec<(&'static str, bool)> {
        let wake = Wake::new().expect("wake");
        let lane = state_lane(&wake, dirs);
        let count = requests.len();
        for request in requests {
            assert!(
                lane.send(0, request).is_ok(),
                "the queue has room for one of each"
            );
        }
        let mut got = Vec::new();
        while got.len() < count {
            let answer = next(&lane, &wake, ANSWER_WITHIN).expect("every request answers");
            got.push(ticket(&answer));
        }
        assert!(
            next(&lane, &wake, Duration::from_millis(50)).is_none(),
            "no request answers twice"
        );
        got
    }

    #[test]
    fn every_state_request_gets_one_answer() {
        let dir = TestDir::new("every");
        let dirs = dirs_in(&dir);
        let got = answers(dirs.clone(), every_request(&dir));
        assert_eq!(
            got,
            [
                ("save", true),
                ("add", true),
                ("add", false),
                ("paste", false),
                ("paste", true),
                ("clear", true),
                ("bake", true),
                ("bake", false)
            ]
        );
        let kept: Vec<_> = std::fs::read_dir(dirs.config().expect("a config folder"))
            .expect("the config folder is made")
            .map(|entry| entry.expect("an entry").file_name())
            .collect();
        assert_eq!(kept, [config::FILENAME], "only the config is kept there");
        // Folders that cannot be made: a file stands where they would go.
        let blocked = dir.join("blocked");
        std::fs::write(&blocked, b"").expect("a file in the way");
        let got = answers(dirs_in(&blocked), every_request(&dir));
        assert_eq!(
            got.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(),
            [
                "save", "add", "add", "paste", "paste", "clear", "bake", "bake"
            ],
            "one answer each, in order"
        );
        assert!(got[..6].iter().all(|(_, ok)| !ok), "every write fails");
    }
}
