//! A folder of its own for each test that touches the disk.

use std::io::ErrorKind;
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// A new, empty folder in the system temp folder. It is deleted with everything in it
/// when the value goes out of scope, so a test holds the value while it uses the folder.
#[must_use]
pub(crate) struct TestDir(PathBuf);

impl TestDir {
    /// Make a folder named after the test, by its real path. It is always one this call
    /// made: a name already taken is passed over, never emptied or reused.
    pub(crate) fn new(name: &str) -> Self {
        let temp = std::env::temp_dir()
            .canonicalize()
            .expect("the system temp folder");
        let pid = std::process::id();
        let mut n = 0;
        loop {
            let dir = temp.join(format!("bnknotes-{name}-{pid}-{n}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => n += 1,
                Err(e) => panic!("cannot create {}: {e}", dir.display()),
            }
        }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        // A test may have deleted or moved the folder itself.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Deref for TestDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TestDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use crate::platform::test_dir::*;

    #[test]
    fn each_folder_is_new_and_goes_alone_with_its_contents() {
        let a = TestDir::new("twice");
        std::fs::create_dir(a.join("sub")).unwrap();
        std::fs::write(a.join("sub/note.md"), "kept").unwrap();
        let b = TestDir::new("twice");
        assert_eq!(std::fs::read_dir(&b).unwrap().count(), 0, "a new folder");
        let gone = b.to_path_buf();
        drop(b);
        assert!(!gone.exists());
        assert!(a.join("sub/note.md").exists(), "the other one stays");
        let gone = a.to_path_buf();
        drop(a);
        assert!(!gone.exists(), "deleted with what was in it");
    }
}
