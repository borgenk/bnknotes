//! The reads, writes and the stat the lanes share: a bounded read of a regular
//! file, the atomic save, the lock two instances take around a read-modify-write,
//! and a file's current identity. Only the lanes can reach them.

use std::ffi::OsString;
use std::fs::{File, Metadata};
use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use crate::file::DiskSnapshot;
use crate::platform::error::{Error, Result};
use crate::platform::ffi::{self, O_NONBLOCK};

/// The bytes of the regular file at path and its metadata, or None when nothing is
/// there. The file is opened without waiting, and anything that is not a regular
/// file or is larger than max bytes is refused before a byte is read.
pub(in crate::lane) fn read_regular(path: &Path, max: u64) -> Result<Option<(Vec<u8>, Metadata)>> {
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(path);
    let mut f = match opened {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let meta = f.metadata()?;
    if !meta.is_file() {
        return Err(Error::msg("not a regular file"));
    }
    let too_big = || {
        const MIB: u64 = 1024 * 1024;
        let (most, unit) = if max >= MIB {
            (max / MIB, "MiB")
        } else {
            (max / 1024, "KiB")
        };
        Error::msg(format!("the file is larger than {most} {unit}"))
    };
    if meta.len() > max {
        return Err(too_big());
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    (&mut f)
        .take(max.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(too_big());
    }
    Ok(Some((bytes, meta)))
}

impl DiskSnapshot {
    /// The file's current identity, or None when it does not exist: a buffer whose
    /// file has not been saved yet, or one deleted under it. A change between None
    /// and Some is itself a change. An error says nothing about whether it exists.
    pub(in crate::lane) fn look(path: &Path) -> io::Result<Option<Self>> {
        match std::fs::metadata(path) {
            Ok(m) => Ok(Some(Self::from_metadata(&m))),
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// The identity of a file that is there and can be looked at.
    pub(in crate::lane) fn of(path: &Path) -> Option<Self> {
        Self::look(path).ok().flatten()
    }
}

/// What comes between the target's name and the thread's id in the name of the
/// file an atomic save stages its bytes in.
const SAVE_TEMP_MARK: &str = ".tmp.";

/// Whether name is one save_atomic stages bytes under. The rename of such a file
/// onto its target ends a save and moves nothing.
pub(in crate::lane) fn is_save_temp(name: &str) -> bool {
    name.starts_with('.')
        && name
            .rsplit_once(SAVE_TEMP_MARK)
            .is_some_and(|(_, id)| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
}

/// Write bytes to path durably: stage them in a sibling temp file, flush, rename
/// over the target, then flush the directory. Returns the identity of the file now
/// at path, taken from the temp file before the rename.
pub(in crate::lane) fn save_atomic(path: &Path, bytes: &[u8]) -> Result<DiskSnapshot> {
    let file_name = path
        .file_name()
        .ok_or_else(|| Error::msg("cannot save: path has no file name"))?;
    // A dotfile sibling (".name.tmp.<tid>") in the target's directory, so the
    // rename stays on the same filesystem and the temp name will not collide
    // with the target or with a save made by another process or thread.
    let mut tmp_name = OsString::from(".");
    tmp_name.push(file_name);
    tmp_name.push(format!("{SAVE_TEMP_MARK}{}", ffi::thread_id()));
    let tmp = path.with_file_name(tmp_name);

    match write_then_rename(&tmp, path, bytes) {
        Ok(disk) => Ok(disk),
        Err(e) => {
            // Best effort: don't leave the staging file behind on failure.
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// An exclusive advisory lock held across one read-modify-write. It guards a
/// sibling lock file, since save_atomic replaces the target's inode. Best effort:
/// when the lock cannot be taken, the caller proceeds unlocked.
pub(in crate::lane) struct FileLock {
    _file: File,
}

impl FileLock {
    /// Take the lock at path, creating the lock file if it is not there.
    pub(in crate::lane) fn acquire(path: &Path) -> Option<Self> {
        let file = File::create(path).ok()?;
        file.lock().ok()?;
        Some(Self { _file: file })
    }
}

fn write_then_rename(tmp: &Path, path: &Path, bytes: &[u8]) -> Result<DiskSnapshot> {
    let mut file = File::create(tmp)?;
    file.write_all(bytes)?;
    // Carry the target's permission bits onto the temp before it replaces it,
    // so a private 0600 note stays private. A new file keeps the default
    // permissions.
    if let Ok(meta) = std::fs::metadata(path) {
        file.set_permissions(meta.permissions())?;
    }
    // Flush the contents to disk before the rename publishes them, so the
    // renamed file is never an empty or truncated placeholder.
    file.sync_all()?;
    drop(file);
    // Read once the temp is closed, which is when some servers settle its mtime.
    // The temp's name is this thread's own, and a rename keeps the device, inode,
    // size and mtime.
    let disk = DiskSnapshot::from_metadata(&std::fs::metadata(tmp)?);
    std::fs::rename(tmp, path)?;
    sync_parent_dir(path);
    Ok(disk)
}

/// Flush the directory entry the rename just wrote, so a crash straight after a save
/// cannot leave the previous version in place. Best effort: a directory that cannot
/// be opened or synced is not a failed save.
fn sync_parent_dir(path: &Path) {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return;
    };
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    use crate::lane::disk::*;

    #[test]
    fn save_atomic_writes_then_replaces_without_leftovers() {
        let dir = tmp_dir("save_replace");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.md");

        save_atomic(&path, b"first").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first");

        // Overwriting an existing file works and leaves no staging file behind.
        save_atomic(&path, b"second contents").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second contents");

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .filter(|name| name != "note.md")
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp files left behind: {leftovers:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn save_atomic_preserves_an_existing_files_permissions() {
        let dir = tmp_dir("save_perms");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.md");

        // A private 0600 note must stay 0600 after a save, not revert to the
        // temp file's default 0644.
        save_atomic(&path, b"secret").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        save_atomic(&path, b"still secret").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "permissions survive an atomic save");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_save_succeeds_even_when_the_directory_cannot_be_flushed() {
        let dir = tmp_dir("save_nosync");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.md");
        save_atomic(&path, b"first").unwrap();

        // A directory that cannot be opened for the flush (here: no read permission)
        // must not turn a completed save into an error. As root the open succeeds;
        // either way the save returns Ok.
        let before = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o300)).unwrap();
        let result = save_atomic(&path, b"second");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(before)).unwrap();

        assert!(result.is_ok(), "the save itself must still succeed");
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn disk_snapshot_tracks_existence_and_change() {
        let dir = tmp_dir("snapshot");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.md");

        // A file that does not exist yet snapshots to None.
        assert_eq!(DiskSnapshot::of(&path), None);

        save_atomic(&path, b"first").unwrap();
        let a = DiskSnapshot::of(&path).expect("exists after save");
        // A re-stat with nothing touched is equal to itself.
        assert_eq!(DiskSnapshot::of(&path), Some(a));

        // A different-length write changes the size, so the snapshot differs.
        save_atomic(&path, b"second, longer").unwrap();
        let b = DiskSnapshot::of(&path).expect("still exists");
        assert_ne!(a, b, "a rewrite must change the snapshot");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn disk_snapshot_notices_an_atomic_replace_with_identical_content() {
        // The subtle case: another editor replaces the file with byte-identical
        // content via rename. Size and (often) mtime match, but the inode does
        // not, so the snapshot still reports a change.
        let dir = tmp_dir("snapshot_replace");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.md");

        save_atomic(&path, b"same").unwrap();
        let before = DiskSnapshot::of(&path).unwrap();

        // A fresh inode carrying the same bytes, renamed over the target.
        save_atomic(&path, b"same").unwrap();
        let after = DiskSnapshot::of(&path).unwrap();
        assert_ne!(before, after, "an inode swap must register as a change");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A unique scratch directory under the system temp dir, distinct per test
    /// name so parallel tests in one process do not collide.
    fn tmp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("bnknotes-{}-{}", std::process::id(), name))
    }
}
