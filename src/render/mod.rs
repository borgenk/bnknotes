//! The GPU presentation layer: everything about turning a frame's worth of
//! drawing commands into pixels on the compositor's surface.
//!
//! - `display`: the drawing vocabulary — `DrawCmd`, the `DisplayList` an app
//!   builds each frame, and the damage diff between frames. These are concrete,
//!   fixed types (no generics): an app builds a `DisplayList` however it likes
//!   and the rest of this layer consumes it identically, so the renderer never
//!   needs to know anything about the app driving it.
//! - `gpu`: batching a `DisplayList` into vertices against the glyph/image
//!   atlases (the CPU half of a frame).
//! - `atlas` and `glyph_cache`: the shelf-packed atlases the batcher packs
//!   glyph rasters into, and the placements and image ids it caches across
//!   frames.
//! - `vulkan`: the device backend — bring-up, the exported dmabuf render
//!   targets, explicit sync, and the pipeline (the GPU half).
//! - `image`: decoded images cached by (path, size) for upload as textures.
//!
//! Like `platform`, this is a self-contained layer: it depends only on
//! `platform` and itself, never on the app above it (the test at the bottom
//! enforces that). An app sits on top and hands it a `DisplayList`.

pub(crate) mod atlas;
pub(crate) mod display;
pub(crate) mod glyph_cache;
pub(crate) mod gpu;
pub(crate) mod image;
pub(crate) mod vulkan;

#[cfg(test)]
mod tests {
    use crate::platform::layering;

    /// Rust checks no direction between modules of one crate, so this reads the
    /// sources and does.
    #[test]
    fn render_only_depends_on_platform_and_itself() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/render");
        let offenders = layering::offenders(dir, &["render", "platform"]);
        assert!(
            offenders.is_empty(),
            "render must depend only on itself and platform:\n{}",
            offenders.join("\n")
        );
    }
}
