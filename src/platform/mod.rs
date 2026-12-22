//! The portable platform layer: the parts that are not about what the app does at
//! all, but about talking to the machine.
//!
//! - **Wayland**: the wire codec (`wire`), the connection (`conn`), the
//!   protocol constants (`protocol`), and dmabuf feedback (`dmabuf`).
//! - **Input**: keyboard translation via libxkbcommon (`xkb`).
//! - **Font**: font discovery via libfontconfig (`fontconfig`), FreeType
//!   rasterization (`freetype`), the color-emoji face (`emoji`), HarfBuzz
//!   shaping/measurement (`shape`), UAX #29 grapheme segmentation (`grapheme`),
//!   and ARGB pixel math (`pixel`).
//! - **Foundation**: the syscall FFI surface (`ffi`), the minimal error type
//!   (`error`), branchless byte scanning (`bytes`), scroll math (`scroll`), and
//!   finding a URL in text (`link`) so it can be opened in the browser (`browser`)
//!   once its host is read the one way a browser would not rewrite (`host`).
//!
//! This layer is self-contained enough to lift out whole. It is a clean leaf: a
//! module here may depend only on other `platform` modules and `std`, never on
//! the app or GPU-render layers above it. Rust does not enforce that direction
//! within a crate, so the test at the bottom does.

pub(crate) mod browser;
pub(crate) mod bytes;
pub(crate) mod conn;
pub(crate) mod dmabuf;
pub(crate) mod emoji;
pub(crate) mod error;
pub(crate) mod ffi;
pub(crate) mod fontconfig;
pub(crate) mod freetype;
pub(crate) mod geom;
pub(crate) mod grapheme;
pub(crate) mod host;
pub(crate) mod inotify;
#[cfg(test)]
pub(crate) mod layering;
pub(crate) mod link;
pub(crate) mod pixel;
pub(crate) mod protocol;
pub(crate) mod scroll;
pub(crate) mod shape;
#[cfg(test)]
pub(crate) mod test_dir;
pub(crate) mod wire;
pub(crate) mod xkb;

#[cfg(test)]
mod tests {
    use crate::platform::layering;

    /// Rust checks no direction between modules of one crate, so this reads the
    /// sources and does.
    #[test]
    fn platform_only_depends_on_itself() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/platform");
        let offenders = layering::offenders(dir, &["platform"]);
        assert!(
            offenders.is_empty(),
            "platform modules must not reach outside the layer:\n{}",
            offenders.join("\n")
        );
    }
}
