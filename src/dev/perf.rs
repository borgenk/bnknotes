//! Two performance harnesses for the editor, sharing one embedded-fixture and
//! FFI-font setup.
//!
//! **Tier 1, the gate** (`bnknotes --perf`): a handful of hot-path microbenchmarks
//! (full re-layout, pointer hit-testing, glyph rasterization, frame batching,
//! image resample/reflow/upload), timed CPU-only (no Wayland, no GPU submission)
//! against the committed baselines in `perf/baseline.txt` and
//! `perf/instructions.txt`. It writes `perf/latest.txt` and exits nonzero if any
//! scenario retires [`INSTRUCTION_RATIO`] more instructions, takes [`TIME_RATIO`]
//! longer or, built with `--features perf-alloc` (what `make perf` does), allocates
//! even once more. `--save` accepts the current numbers as the new baselines.
//!
//! **Tier 2, the lab** (`bnknotes --perf-lab`): whole-pipeline scenarios over large
//! generated stress corpora (see [`crate::dev::corpus`]), reporting throughput,
//! CPU-seconds, resident memory, and allocations, and appending each run to
//! `perf/history.jsonl` keyed by the git commit. This is for finding work and
//! learning, not gating; it needs no GPU either, but it is not deterministic in
//! wall-clock the way the gate's counters are.
//!
//! Always build `--release`: a debug build's numbers are meaningless and not
//! comparable to a release baseline.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::dev::alloc;
use crate::dev::corpus;
use crate::dev::instructions::Counter;
use crate::dev::sys;
use crate::find::FindState;
use crate::fold::FoldMap;
use crate::index::{Caps, Index, Listing};
use crate::lane::search::{Answer, KEPT_BYTES, NoteSet, Query, Stale, scan_notes};
use crate::layout::{ImageUi, Layout, LayoutCtx, LineIndex};
use crate::markdown;
use crate::paint::{CaretPaint, PaintParams, build_display_list};
use crate::pane::CaretTone;
use crate::platform::error::{Error, Result};
use crate::platform::freetype::{FontConfig, Fonts};
use crate::platform::geom::Rect;
use crate::platform::scroll::Scrollbar;
use crate::render::image::{Image, ImageStore};
use crate::rope::Rope;
use crate::scale::Scale;
use crate::text::TextBuffer;
use crate::theme::{FONT_SIZE, MARGIN};

/// Where the committed baselines live, where each run records its numbers, and where
/// the lab appends its time series. The instruction baseline is a file of its own
/// because only a run the kernel lets count can write it.
const BASELINE_PATH: &str = "perf/baseline.txt";
const INSTRUCTIONS_PATH: &str = "perf/instructions.txt";
const LATEST_PATH: &str = "perf/latest.txt";
const HISTORY_PATH: &str = "perf/history.jsonl";

/// Instructions regress this far above their baseline. Runs of one build and of the
/// same code linked another way agree within 0.6%.
const INSTRUCTION_RATIO: f64 = 1.03;

/// A time regresses this far above its baseline, which shows what instructions cannot,
/// such as cache misses. Code placement alone moves most times under 10%, but
/// layout_table_window and lanes_empty_drain by up to 27%.
const TIME_RATIO: f64 = 1.25;

/// Timing rounds per Tier 1 scenario; the best one is the scenario's time.
const GATE_ROUNDS: u32 = 5;

/// Ops an instruction count averages over, so that reading the counter weighs little.
const COUNTED_OPS: u64 = 64;

/// The surface the harness paints into, matching the app's initial window.
const WIDTH: i32 = 800;
const HEIGHT: i32 = 600;
/// The pane's column: the whole (windowless) surface, so the harness paints the
/// frame the app paints with a single pane and no chrome above it.
const VIEW: Rect = Rect {
    x: 0,
    y: 0,
    w: WIDTH,
    h: HEIGHT,
};
/// A scrollbar at rest: hidden, so the measured frame is the steady-state one.
const RESTING_BAR: Scrollbar = Scrollbar::hidden();

/// Repetitions per lab scenario. The macro scenarios are expensive (a full
/// layout over megabytes), so a handful of rounds is enough to take the minimum.
const LAB_REPS: u32 = 5;

/// The default and maximum corpus size for the lab, in mebibytes.
const LAB_DEFAULT_MIB: usize = 4;
const LAB_MAX_MIB: usize = 512;

/// One measured Tier 1 scenario, per operation: its best time, its allocations (0
/// with the counting allocator absent) and its instructions, where the kernel lets a
/// process count them.
struct Sample {
    name: &'static str,
    ns: u64,
    allocs: u64,
    instructions: Option<u64>,
}

/// A baseline entry: the recorded time and allocations.
struct Base {
    ns: u64,
    allocs: u64,
}

// ---------------------------------------------------------------------------
// Tier 1: the regression gate.
// ---------------------------------------------------------------------------

/// Run the gate: measure, write `latest`, then compare to (or establish) the
/// baselines. Returns an error when a scenario regressed and `--save` was not
/// given, so the process exit code signals the regression to a script or CI.
pub fn run(args: &[String]) -> Result<()> {
    let save = args.iter().any(|a| a == "--save");
    eprintln!("bnknotes perf: measuring (build --release for meaningful numbers)...");
    // Measure on one fixed core. On a hybrid CPU an unpinned run lands on either a
    // performance or an efficiency core, and the spread between the two is wider than
    // the time ratio.
    match sys::pin_to_measuring_core() {
        Some(cpu) => eprintln!("  pinned to cpu{cpu}"),
        None => eprintln!("  could not pin to a core; numbers will be noisier"),
    }
    if !alloc::ENABLED {
        eprintln!(
            "  allocations unmeasured; build --features perf-alloc (or `make perf`) to gate them"
        );
    }
    if Counter::open().is_none() {
        eprintln!("  instructions unmeasured; the kernel refuses performance counters here");
    }
    let samples = measure(GATE_ROUNDS)?;
    write_samples(LATEST_PATH, &samples)?;
    let compared = gate(&samples, save, BASELINE_PATH, INSTRUCTIONS_PATH)?;
    if save {
        return Ok(());
    }
    if compared.regressed.is_empty() {
        println!(
            "\nNo regressions ({}). Latest written to {LATEST_PATH}.",
            rules_held(compared.instructions)
        );
        return Ok(());
    }
    Err(Error::msg(format!(
        "perf regression in: {}. Re-run with --save to accept.",
        compared.regressed.join(", ")
    )))
}

/// The rules a passing run held to, leaving out what it could not compare.
fn rules_held(instructions: bool) -> String {
    let pct = |ratio: f64| (ratio - 1.0) * 100.0;
    let mut rules = Vec::new();
    if instructions {
        rules.push(format!(
            "instructions within {:.0}%",
            pct(INSTRUCTION_RATIO)
        ));
    }
    rules.push(format!("time within {:.0}%", pct(TIME_RATIO)));
    if alloc::ENABLED {
        rules.push("no new allocations".to_string());
    }
    rules.join(", ")
}

/// What comparing the samples against their baselines found.
#[derive(Default)]
struct Compared {
    regressed: Vec<&'static str>,
    /// Whether any scenario had an instruction count on both sides.
    instructions: bool,
}

/// Print the samples against their baselines, then write the baselines when saving,
/// or the one that is missing. A run that could not count instructions leaves their
/// file as it is.
fn gate(
    samples: &[Sample],
    save: bool,
    baseline_path: &str,
    instructions_path: &str,
) -> Result<Compared> {
    let baseline = read_if_present(baseline_path)?
        .map(|text| parse_baseline(&text))
        .transpose()?;
    let instructions = read_if_present(instructions_path)?
        .map(|text| parse_instructions(&text))
        .transpose()?;
    let (no_baseline, no_instructions) = (HashMap::new(), HashMap::new());
    let compared = print_table(
        samples,
        baseline.as_ref().unwrap_or(&no_baseline),
        instructions.as_ref().unwrap_or(&no_instructions),
        alloc::ENABLED,
    );
    println!();
    if save || baseline.is_none() {
        if !alloc::ENABLED {
            return Err(Error::msg(format!(
                "refusing to write {baseline_path} without allocation counts; \
                 build with --features perf-alloc (`make perf-save` does)"
            )));
        }
        write_samples(baseline_path, samples)?;
        println!("Wrote {baseline_path}. Commit it to compare future runs.");
    }
    if save || instructions.is_none() {
        if samples.iter().any(|s| s.instructions.is_some()) {
            write_instructions(instructions_path, samples)?;
            println!("Wrote {instructions_path}. Commit it to compare future runs.");
        } else {
            println!("Instructions were not counted, so {instructions_path} was not written.");
        }
    }
    Ok(compared)
}

/// The environment every perf mode boots from: the faces at all body/heading sizes,
/// the content wrap width (the window less its margins), and an empty image store (the
/// perf corpora carry no images, but build/paint need one to borrow).
///
/// The fonts are named, since a generic alias differs between desktops and a font's
/// own cost to rasterize would move the numbers with it.
fn boot() -> Result<(Fonts, i32, ImageStore)> {
    let named = |name: &str| vec![name.to_string()];
    let config = FontConfig {
        families: named("Roboto"),
        ui: named("Roboto"),
        code: named("JetBrains Mono"),
        ..FontConfig::default()
    };
    let fonts = Fonts::with_config(&config, &markdown::all_sizes(FONT_SIZE), 1.0)?;
    let wrap = WIDTH - 2 * MARGIN;
    Ok((fonts, wrap, ImageStore::new(None)))
}

/// Measure every scenario against the embedded fixture and a warm font set, timing
/// each over the given rounds. With no rounds it only counts allocations.
fn measure(rounds: u32) -> Result<Vec<Sample>> {
    let (fonts, wrap, images) = boot()?;
    let text = fixture();
    let rope = Rope::from_str(&text);

    // Build once up front: this warms the per-character advance cache, so the
    // timed `layout_build` below measures the steady re-layout cost (the per-frame
    // cost while editing), not the one-time cold measure of every glyph.
    let layout = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));

    let mut out = Vec::new();

    // Full re-layout of the document. Guards the advance cache above all: if glyph
    // measuring went uncached again, this scenario balloons roughly 75x.
    out.push(sample(rounds, "layout_build", 50, || {
        Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0))
            .lines()
            .len()
    }));

    // Windowed re-layout: build only a viewport-sized band, the cost now paid on a
    // cursor move or a reveal change instead of a full `layout_build`. Bounded by
    // the window, not the document, so it should sit far below `layout_build` and
    // stay flat as documents grow. The index is warmed first (its build is the
    // per-edit cost, guarded separately below).
    let index = LineIndex::build(&fonts, &rope, wrap, FONT_SIZE, &images, Scale::ONE);
    let band = 30.min(index.len());
    let window_ctx = LayoutCtx::new(
        &fonts,
        &rope,
        wrap,
        FONT_SIZE,
        (0, 0),
        &images,
        ImageUi::default(),
        FoldMap::NONE,
        Scale::ONE,
    );
    out.push(sample(rounds, "layout_window", 500, || {
        Layout::build_window(&window_ctx, MARGIN, MARGIN, &index, 0, band)
            .lines()
            .len()
    }));

    // The same windowed build over a large table. A table's rows share one set of
    // column widths, so a row's geometry depends on the whole block: the guard is
    // that a window into a big table stays bounded by the window, like the scenario
    // above, instead of paying for every row of the table on every frame.
    let table_rope = Rope::from_str(&table_fixture(400, 3));
    let table_index = LineIndex::build(&fonts, &table_rope, wrap, FONT_SIZE, &images, Scale::ONE);
    let table_ctx = LayoutCtx::new(
        &fonts,
        &table_rope,
        wrap,
        FONT_SIZE,
        (0, 0),
        &images,
        ImageUi::default(),
        FoldMap::NONE,
        Scale::ONE,
    );
    let table_band = 40.min(table_index.len());
    out.push(sample(rounds, "layout_table_window", 20, || {
        Layout::build_window(&table_ctx, MARGIN, MARGIN, &table_index, 0, table_band)
            .lines()
            .len()
    }));

    // Incremental index update after a one-character edit: the per-keystroke cost
    // that replaces a full `layout_build`. It re-measures only the edited line and
    // reuses the rest, so it stays flat as documents grow. (The clone per iteration
    // is measurement scaffolding, since `update` mutates in place.)
    let edited = edited_middle(&text);
    let update_ctx = LayoutCtx::for_index(&fonts, &edited, wrap, FONT_SIZE, &images, Scale::ONE);
    out.push(sample(rounds, "index_update", 500, || {
        let mut idx = index.clone();
        idx.update(&update_ctx, &rope);
        idx.len()
    }));

    // Hit-test the pointer against the layout: the per-motion cost of a drag.
    //
    // Aimed at a visual line rather than a fixed pixel. `offset_at` resolves the
    // line by walking from the top, so the work is set by how many lines it passes,
    // and a fixed pixel would silently change that whenever a block's height changed
    // (heading spacing did exactly this, quietly turning the scenario into a no-op
    // that measured nothing). Halfway down the document is a representative walk.
    // Halfway down, then on to the first line carrying text: the midpoint of this
    // fixture is a blank line, which would leave the scenario measuring the line
    // search alone and never the run walk that resolves the offset within it.
    let hit_y = {
        let lines = layout.lines();
        lines[lines.len() / 2..]
            .iter()
            .find(|l| !layout.run_slice(l).is_empty())
            .or_else(|| lines.last())
            .map_or((HEIGHT / 2) as f32, |l| l.baseline as f32)
    };
    let hit_x = (WIDTH / 2) as f32;
    out.push(sample(rounds, "offset_at", 2000, || {
        layout.offset_at(&fonts, &rope, hit_x, hit_y)
    }));

    // A decoded image the editor sizes and uploads to the GPU, reused by the image
    // scenarios below (reflow at a fresh width, and the GPU texture upload).
    let image_rope = Rope::from_str("# Perf\n\n![pic](perf.png)\n\nbody text under the image\n");
    let image_store = ImageStore::from_decoded(vec![(
        "perf.png".to_string(),
        Image {
            pixels: vec![0xff_30_60_90; 400 * 300],
            width: 400,
            height: 300,
        },
    )]);
    // Cursor on the heading (active `(0, 0)`): the image renders as a picture.
    let image_ctx = LayoutCtx::new(
        &fonts,
        &image_rope,
        wrap,
        FONT_SIZE,
        (0, 0),
        &image_store,
        ImageUi::default(),
        FoldMap::NONE,
        Scale::ONE,
    );
    let image_layout = Layout::build_with_images(&image_ctx, MARGIN, MARGIN);

    // Raw glyph rasterization of printable ASCII (the uncached FreeType path), so a
    // regression in the rasterizer itself is visible independent of the cache. The
    // GPU path still rasterizes every glyph once, into its texture atlas.
    let face = fonts.face(FONT_SIZE, crate::platform::freetype::FontStyle::Regular);
    out.push(sample(rounds, "glyph_raster_ascii", 20, || {
        let mut sum = 0usize;
        for c in 0x20u8..0x7f {
            sum += face.rasterize(c as char).coverage.len();
        }
        sum
    }));

    // A full text frame's display list, batched below into GPU vertices.
    let frame_list = build_display_list(&fonts, &layout, &rope, &params(0, None));

    // The GPU path's CPU-side frame cost: batch the display list into vertices
    // (glyph lookups against warm atlases, quad emission, batch splitting).
    // This runs even without a GPU, so the harness can hold it; the GPU-side
    // frame time is only observable via BNKNOTES_STATS on a live run.
    let mut glyph_cache = crate::render::glyph_cache::GlyphCache::new();
    // One frame buffer across the runs, as the app keeps one across presents, so the
    // steady state this measures is the pooled one.
    let mut gpu_frame = crate::render::gpu::FrameData::default();
    // Warm the atlases so the steady state (no uploads) is what is measured.
    crate::render::gpu::build_frame(
        &fonts,
        &[&images],
        &frame_list,
        &mut glyph_cache,
        &|_| true,
        1.0,
        &mut gpu_frame,
    );
    out.push(sample(rounds, "gpu_batch_frame", 500, || {
        crate::render::gpu::build_frame(
            &fonts,
            &[&images],
            &frame_list,
            &mut glyph_cache,
            &|_| true,
            1.0,
            &mut gpu_frame,
        );
        gpu_frame.vertices.len()
    }));

    // The damage diff of a caret blink (the frame with and without its caret,
    // which is drawn last) and of a one-line scroll, which moves every command.
    let mut blink = frame_list.clone();
    blink.pop();
    let scrolled = build_display_list(&fonts, &layout, &rope, &params(FONT_SIZE as i32, None));
    // One Damage across the runs, as the presentation keeps one.
    let mut damage = crate::render::display::Damage::default();
    damage.diff(&frame_list, &scrolled, WIDTH, HEIGHT);
    out.push(sample(rounds, "damage_blink", 500, || {
        damage.diff(&frame_list, &blink, WIDTH, HEIGHT).len()
    }));
    out.push(sample(rounds, "damage_scroll", 50, || {
        damage.diff(&frame_list, &scrolled, WIDTH, HEIGHT).len()
    }));

    // The frame loop's lane drain on an idle pass, which must not touch the
    // allocator. One pass is a few nanoseconds, so a call is a hundred of them to
    // stay above the gate's rounding.
    let mut lanes = crate::lane::Lanes::start(crate::config::Dirs::default())?;
    out.push(sample(rounds, "lanes_empty_drain", 1_000, || {
        let mut taken = 0u32;
        for _ in 0..100 {
            let mut pass = crate::lane::Pass::default();
            while lanes.next_answer(&mut pass).is_some() {
                taken += 1;
            }
        }
        taken
    }));

    // Merging one vault's listings into a fresh index, as a first walk does: 1,024
    // folders eight to a level with 8,192 notes, in four batches. The listings are
    // built once and a merge only borrows them.
    let shape = vault_shape(Path::new("/home/user/notes"), 1_024, 8_192, 12);
    out.push(sample(rounds, "index_merge", 50, || {
        indexed(Path::new("/home/user/notes"), &shape).folders()
    }));

    // The same merge, then an outside delete and a sync tool's renames: a Gone for
    // the 952 folders three and four levels down, deepest first, and 1,000 note
    // renames.
    let deepest: Vec<Arc<Path>> = shape
        .iter()
        .rev()
        .filter(|(dir, _)| dir.components().count() >= 7)
        .map(|(dir, _)| dir.clone())
        .collect();
    let gone = crate::lane::vault::Event::Gone(deepest);
    let renames = crate::lane::vault::Event::Moves(
        (0..1_000)
            .map(|j| crate::lane::vault::Moved {
                from: PathBuf::from(format!("/home/user/notes/{j:09}.md")),
                to: PathBuf::from(format!("/home/user/notes/r{j:08}.md")),
            })
            .collect(),
    );
    out.push(sample(rounds, "index_churn", 50, || {
        let mut index = indexed(Path::new("/home/user/notes"), &shape);
        index.apply(&gone);
        index.apply(&renames);
        index.folders()
    }));

    // Flattening the tree's rows from that index with the root and its folders
    // open, the cost of every rebuild the vault's answers or a toggle cause.
    let open = shape
        .iter()
        .filter(|(dir, _)| dir.components().count() <= 5)
        .map(|(dir, _)| dir.to_path_buf())
        .collect();
    let mut tree =
        crate::tree::Tree::new(indexed(Path::new("/home/user/notes"), &shape), open, false);
    out.push(sample(rounds, "tree_rebuild_from_index", 200, || {
        tree.rebuild();
        tree.rows().len()
    }));

    // Image resampling: the area/bilinear pass that scales a source bitmap to a
    // display size. It is cached per (source, size), so it runs off the frame path;
    // this guards the resampler itself (now used for color-emoji glyph strikes).
    let native: Vec<u32> = vec![0xff_30_60_90; 400 * 300];
    out.push(sample(rounds, "image_resample", 200, || {
        crate::platform::pixel::resample_argb(&native, 400, 300, 200, 150).len()
    }));

    // Re-laying-out a document containing an image at a fresh width, as a splitter
    // or window resize does on every drag event (the layout build has no cache).
    let reflow_ctx = LayoutCtx::new(
        &fonts,
        &image_rope,
        wrap - 40,
        FONT_SIZE,
        (0, 0),
        &image_store,
        ImageUi::default(),
        FoldMap::NONE,
        Scale::ONE,
    );
    out.push(sample(rounds, "layout_reflow_image", 200, || {
        Layout::build_with_images(&reflow_ctx, MARGIN, MARGIN).text_height()
    }));

    // The GPU frame build for an image the renderer does not yet hold: it uploads
    // the native texture (`known_images` = false forces it each call). After the
    // resize fix this is paid once per image, not once per drag event, because the
    // key is the native size rather than the changing display size.
    let image_list = build_display_list(&fonts, &image_layout, &image_rope, &params(0, None));
    out.push(sample(rounds, "image_upload_gpu", 200, || {
        crate::render::gpu::build_frame(
            &fonts,
            &[&image_store],
            &image_list,
            &mut glyph_cache,
            &|_| false,
            1.0,
            &mut gpu_frame,
        );
        gpu_frame.image_uploads.len()
    }));

    Ok(out)
}

/// The listings of a vault at root with folders folders eight to a level and notes
/// notes dealt round-robin over them, as the generated vault lays them out, each
/// note's name name_len bytes long.
fn vault_shape(
    root: &Path,
    folders: usize,
    notes: usize,
    name_len: usize,
) -> Vec<(Arc<Path>, Arc<Listing>)> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(1 + folders);
    let mut items: Vec<Vec<(String, bool)>> = vec![Vec::new(); 1 + folders];
    dirs.push(root.to_path_buf());
    for i in 1..=folders {
        let parent = (i - 1) / 8;
        let name = format!("f{i}");
        dirs.push(dirs[parent].join(&name));
        items[parent].push((name, true));
    }
    for j in 0..notes {
        let name = format!("{j:0width$}.md", width = name_len.saturating_sub(3));
        items[j % dirs.len()].push((name, false));
    }
    dirs.into_iter()
        .zip(items)
        .map(|(dir, items)| (Arc::from(dir), Arc::new(Listing::new(items))))
        .collect()
}

/// A fresh index of the vault at root with every listing of shape merged.
fn indexed(root: &Path, shape: &[(Arc<Path>, Arc<Listing>)]) -> Index {
    let mut index = Index::new(root.to_path_buf(), Caps::VAULT);
    for (dir, listing) in shape {
        index.merge(dir.clone(), listing.clone(), 1);
    }
    index.walked(1, None);
    index
}

/// Paint parameters for a frame at `scroll_y` with an optional `selection`.
fn params(scroll_y: i32, selection: Option<(usize, usize)>) -> PaintParams<'static> {
    PaintParams {
        view: VIEW,
        scroll_y,
        content_height: HEIGHT,
        scrollbar: &RESTING_BAR,
        scale: Scale::ONE,
        body_size: FONT_SIZE,
        selection,
        table_hover: None,
        fold_hover: None,
        diff: None,
        // A settled caret bar: one Fill command, matching the app's steady state so
        // the batch benchmark counts the caret exactly as a live frame does.
        caret: Some(CaretPaint {
            rect: Rect {
                x: MARGIN,
                y: MARGIN,
                w: 2,
                h: FONT_SIZE as i32,
            },
            radius: 0,
            tone: CaretTone::Bright,
        }),
        find: None,
    }
}

/// Measure one Tier 1 scenario into a [`Sample`]: allocations from one clean
/// (untimed) run, then the best time over the rounds and the instructions.
fn sample<T>(rounds: u32, name: &'static str, iters: u64, mut f: impl FnMut() -> T) -> Sample {
    let (ns, allocs) = bench(rounds, iters, &mut f);
    let instructions = if rounds > 0 {
        instructions_per_op(f)
    } else {
        None
    };
    Sample {
        name,
        ns,
        allocs,
        instructions,
    }
}

/// The instructions one warm call retires, averaged over [`COUNTED_OPS`], or `None`
/// where the kernel refuses to count.
fn instructions_per_op<T>(mut f: impl FnMut() -> T) -> Option<u64> {
    let mut counter = Counter::open()?;
    black_box(f());
    let start = counter.read()?;
    for _ in 0..COUNTED_OPS {
        black_box(f());
    }
    Some(counter.read()?.saturating_sub(start) / COUNTED_OPS)
}

/// The best ns per call over the rounds, each timing inner calls, and the
/// allocations one warm, untimed call makes. The best round is the one the scheduler
/// disturbed least. With no rounds it only counts, and the time is zero.
fn best_of<T>(rounds: u32, inner: u64, mut f: impl FnMut() -> T) -> (u64, u64) {
    black_box(f());
    alloc::reset();
    black_box(f());
    let allocs = alloc::snapshot().allocs;

    let best = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..inner.max(1) {
                black_box(f());
            }
            (start.elapsed().as_nanos() as u64) / inner.max(1)
        })
        .min()
        .unwrap_or(0);
    (best, allocs)
}

/// Time a Tier 1 scenario: warm the cache, then the best per-call ns over the
/// rounds, each of iters calls.
fn bench<T>(rounds: u32, iters: u64, mut f: impl FnMut() -> T) -> (u64, u64) {
    for _ in 0..iters.min(16) {
        black_box(f());
    }
    best_of(rounds, iters, f)
}

/// How a measured number compares to its baseline: the one classification behind
/// both the printed columns and the gate, so they agree by construction.
#[derive(Clone, Copy)]
enum Delta {
    Regressed,
    Improved,
    Flat,
}

impl Delta {
    /// A number with noise in it, where only a move of the ratio either way counts.
    fn of_ratio(current: u64, base: u64, ratio: f64) -> Delta {
        if current as f64 >= base.max(1) as f64 * ratio {
            Delta::Regressed
        } else if base as f64 / current.max(1) as f64 >= ratio {
            Delta::Improved
        } else {
            Delta::Flat
        }
    }

    /// An allocation count, the same on every run, so any change is real.
    fn of_count(current: u64, base: u64) -> Delta {
        match current.cmp(&base) {
            Ordering::Greater => Delta::Regressed,
            Ordering::Less => Delta::Improved,
            Ordering::Equal => Delta::Flat,
        }
    }

    /// The word printed beside the change, empty when flat.
    fn label(self) -> &'static str {
        match self {
            Delta::Regressed => "REGRESSION",
            Delta::Improved => "improved",
            Delta::Flat => "",
        }
    }

    fn regressed(self) -> bool {
        matches!(self, Delta::Regressed)
    }
}

/// One compared number of a scenario: how it moved, and the text of its Δ column.
struct Change {
    delta: Delta,
    text: String,
}

impl Change {
    fn at_ratio(current: u64, base: u64, ratio: f64) -> Change {
        let delta = Delta::of_ratio(current, base, ratio);
        let text = format!("{:+.1}% {}", ratio_pct(current, base), delta.label());
        Change { delta, text }
    }

    /// The signed difference, since a percentage of a zero baseline says nothing.
    fn of_count(current: u64, base: u64) -> Change {
        let delta = Delta::of_count(current, base);
        let diff = i128::from(current) - i128::from(base);
        let text = format!("{diff:+} {}", delta.label());
        Change { delta, text }
    }
}

/// Print a current-vs-baseline table and return what the comparison found. Time is
/// always compared, allocations only when this run counted them, and instructions only
/// where both sides hold a count, so an unmeasured number never reads as an improvement.
fn print_table(
    samples: &[Sample],
    baseline: &HashMap<String, Base>,
    instructions: &HashMap<String, u64>,
    counted: bool,
) -> Compared {
    let mut sorted: Vec<&Sample> = samples.iter().collect();
    sorted.sort_by_key(|s| s.name);
    let row = |name: &str, cells: [String; 9]| {
        let [i, i_base, i_move, ns, ns_base, ns_move, a, a_base, a_move] = cells;
        println!(
            "{name:<24} {i:>10} {i_base:>10} {i_move:<17}  {ns:>9} {ns_base:>9} {ns_move:<17}  {a:>6} {a_base:>6} {a_move}"
        );
    };
    println!();
    row(
        "metric",
        [
            "instr", "base", "Δ", "ns", "base", "Δ", "allocs", "base", "Δ",
        ]
        .map(String::from),
    );
    let text = |n: Option<u64>| n.map_or("-".to_string(), |n| n.to_string());
    let mut compared = Compared::default();
    for s in sorted {
        let base = baseline.get(s.name);
        let instr_base = instructions.get(s.name).copied();
        let allocs = counted.then_some(s.allocs);
        let allocs_base = base.map(|b| b.allocs);

        let changes = [
            s.instructions
                .zip(instr_base)
                .map(|(n, b)| Change::at_ratio(n, b, INSTRUCTION_RATIO)),
            base.map(|b| Change::at_ratio(s.ns, b.ns, TIME_RATIO)),
            allocs.zip(allocs_base).map(|(n, b)| Change::of_count(n, b)),
        ];
        compared.instructions |= changes[0].is_some();
        if changes.iter().flatten().any(|c| c.delta.regressed()) {
            compared.regressed.push(s.name);
        }
        let [instr_move, ns_move, allocs_move] =
            changes.map(|change| change.map_or(String::new(), |c| c.text));
        row(
            s.name,
            [
                text(s.instructions),
                text(instr_base),
                instr_move,
                s.ns.to_string(),
                text(base.map(|b| b.ns)),
                ns_move,
                text(allocs),
                text(allocs_base),
                allocs_move,
            ],
        );
    }
    compared
}

/// Percentage change of `current` over `base` (positive is a regression).
fn ratio_pct(current: u64, base: u64) -> f64 {
    (current as f64 / base.max(1) as f64 - 1.0) * 100.0
}

/// Write samples to `path` (creating its directory), sorted by name for a stable,
/// diff-friendly file. The allocation column is written only when this run
/// measured it, so a non-`perf-alloc` run never records zeros a later comparison
/// would misread.
fn write_samples(path: &str, samples: &[Sample]) -> Result<()> {
    ensure_parent(path)?;
    let mut sorted: Vec<&Sample> = samples.iter().collect();
    sorted.sort_by_key(|s| s.name);
    let mut text =
        String::from("# bnknotes perf results: name, ns/op, allocs/op (lower is better)\n");
    for s in sorted {
        if alloc::ENABLED {
            let _ = writeln!(text, "{}\t{}\t{}", s.name, s.ns, s.allocs);
        } else {
            let _ = writeln!(text, "{}\t{}", s.name, s.ns);
        }
    }
    std::fs::write(path, text).map_err(|e| Error::msg(format!("write {path}: {e}")))
}

/// Write the instruction baseline, sorted by name. A scenario without a count has no
/// line.
fn write_instructions(path: &str, samples: &[Sample]) -> Result<()> {
    ensure_parent(path)?;
    let mut counts: Vec<(&str, u64)> = samples
        .iter()
        .filter_map(|s| Some((s.name, s.instructions?)))
        .collect();
    counts.sort_unstable();
    let mut text = String::from(
        "# bnknotes perf instructions: name, user-space instructions/op (lower is better)\n",
    );
    for (name, count) in counts {
        let _ = writeln!(text, "{name}\t{count}");
    }
    std::fs::write(path, text).map_err(|e| Error::msg(format!("write {path}: {e}")))
}

/// The text of a file, or `None` if it does not exist.
fn read_if_present(path: &str) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::msg(format!("read {path}: {e}"))),
    }
}

/// Parse a baseline of a time and an allocation count per scenario.
fn parse_baseline(text: &str) -> Result<HashMap<String, Base>> {
    let rows = parse_rows(text)?.into_iter();
    Ok(rows
        .map(|(name, [ns, allocs])| (name, Base { ns, allocs }))
        .collect())
}

/// Parse a baseline of one instruction count per scenario.
fn parse_instructions(text: &str) -> Result<HashMap<String, u64>> {
    let rows = parse_rows(text)?.into_iter();
    Ok(rows.map(|(name, [count])| (name, count)).collect())
}

/// Parse lines of a name and exactly N numbers, skipping blank and # lines. A line
/// short of a number is an error, since that number would go ungated.
fn parse_rows<const N: usize>(text: &str) -> Result<HashMap<String, [u64; N]>> {
    let mut out = HashMap::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let malformed = || Error::msg(format!("malformed perf line: {line:?}"));
        let mut fields = line.split_whitespace();
        let name = fields.next().ok_or_else(malformed)?;
        let numbers: Vec<u64> = fields
            .map(|field| field.parse().map_err(|_| malformed()))
            .collect::<Result<_>>()?;
        let row = <[u64; N]>::try_from(numbers).map_err(|_| malformed())?;
        out.insert(name.to_string(), row);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tier 2: the lab.
// ---------------------------------------------------------------------------

/// One measured lab scenario over a corpus.
struct LabResult {
    name: &'static str,
    ns: u64,
    allocs: u64,
    /// Whether a throughput number is meaningful: true for the whole-document
    /// passes, false for the viewport-only paint (its cost is not the doc size).
    doc_wide: bool,
}

/// Run the lab: generate each selected corpus, drive whole-pipeline scenarios over
/// it, print a per-corpus table, and append the numbers to `perf/history.jsonl`.
pub fn run_lab(args: &[String]) -> Result<()> {
    let size_mib = parse_size(args)
        .unwrap_or(LAB_DEFAULT_MIB)
        .clamp(1, LAB_MAX_MIB);
    let target = size_mib * 1024 * 1024;
    let (selected, vault) = select_corpora(args);

    let (fonts, wrap, images) = boot()?;
    eprintln!(
        "bnknotes perf-lab: {} MiB/corpus, {} corpus/corpora{}",
        size_mib,
        selected.len() + usize::from(vault),
        if alloc::ENABLED {
            ""
        } else {
            " (allocs unmeasured; build --features perf-alloc)"
        }
    );

    let commit = git_head();
    let ts = unix_seconds();
    let mut history: Vec<String> = Vec::new();

    for &name in selected.iter() {
        let text = corpus::generate(name, target)
            .ok_or_else(|| Error::msg(format!("unknown corpus: {name}")))?;
        let rope = Rope::from_str(&text);
        let bytes = text.len();
        let lines = rope.len_lines();

        // Warm the caches the real editor warms before it reaches steady state.
        let warm = Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0));
        let frame = build_display_list(&fonts, &warm, &rope, &params(0, None));
        let mut glyphs = crate::render::glyph_cache::GlyphCache::new();
        crate::render::gpu::build_frame(
            &fonts,
            &[&images],
            &frame,
            &mut glyphs,
            &|_| true,
            1.0,
            &mut crate::render::gpu::FrameData::default(),
        );

        // Windowed layout + incremental index: the per-cursor-move and per-keystroke
        // costs that replace a full `layout` rebuild. A warm index, a viewport band,
        // and a one-character edit (at a char boundary near the middle) set them up.
        let index = LineIndex::build(&fonts, &rope, wrap, FONT_SIZE, &images, Scale::ONE);
        let band = 30.min(index.len());
        let edited = edited_middle(&text);
        let window_ctx = LayoutCtx::new(
            &fonts,
            &rope,
            wrap,
            FONT_SIZE,
            (0, 0),
            &images,
            ImageUi::default(),
            FoldMap::NONE,
            Scale::ONE,
        );
        let update_ctx =
            LayoutCtx::for_index(&fonts, &edited, wrap, FONT_SIZE, &images, Scale::ONE);

        let cpu_before = sys::cpu_time();

        let find_buf = TextBuffer::from_text(text.clone());
        let results = [
            lab("rope_build", LAB_REPS, true, || Rope::from_str(&text).len()),
            lab("layout", LAB_REPS, true, || {
                Layout::build(&fonts, &rope, MARGIN, MARGIN, wrap, FONT_SIZE, (0, 0))
                    .lines()
                    .len()
            }),
            lab("paint", LAB_REPS, false, || {
                build_display_list(&fonts, &warm, &rope, &params(0, None)).len()
            }),
            lab("find", LAB_REPS, true, || {
                let mut f = FindState::new();
                f.open_at(0, &find_buf);
                f.push_str("the", &find_buf);
                f.matches().len()
            }),
            lab("window", LAB_REPS, false, || {
                Layout::build_window(&window_ctx, MARGIN, MARGIN, &index, 0, band)
                    .lines()
                    .len()
            }),
            lab("index_upd", LAB_REPS, false, || {
                let mut idx = index.clone();
                idx.update(&update_ctx, &rope);
                idx.len()
            }),
        ];

        let cpu = sys::cpu_time().saturating_sub(cpu_before);
        let rss = sys::current_rss_bytes();
        let peak = sys::peak_rss_bytes();

        print_lab(
            name,
            bytes,
            lines,
            &results,
            cpu.as_nanos() as u64,
            rss,
            peak,
        );
        collect_history(
            &mut history,
            &commit,
            ts,
            name,
            bytes,
            &results,
            cpu.as_nanos() as u64,
            rss,
        );
    }
    // The rows already timed are kept even when a vault run fails.
    let vault_run = if vault {
        run_vault_lab(&mut history, &commit, ts)
    } else {
        Ok(())
    };

    append_history(&history)?;
    println!(
        "\nAppended {} rows to {HISTORY_PATH} (commit {commit}).",
        history.len()
    );
    vault_run
}

/// The corpora to run: any named on the command line, else all of them. The vault
/// search runs are one more corpus, VAULT_CORPUS, reported in the flag.
fn select_corpora(args: &[String]) -> (Vec<&'static str>, bool) {
    let named: Vec<&'static str> = corpus::NAMES
        .iter()
        .copied()
        .filter(|n| args.iter().any(|a| a == n))
        .collect();
    let vault = args.iter().any(|a| a == VAULT_CORPUS);
    if named.is_empty() && !vault {
        (corpus::NAMES.to_vec(), true)
    } else {
        (named, vault)
    }
}

/// The name that selects the vault search runs, and the corpus their history rows
/// carry.
const VAULT_CORPUS: &str = "vault";

/// The query the vault search runs time. It matches nothing, so every note is read
/// and scanned to its end, the most a first query can cost per note.
const VAULT_QUERY: &str = "zq";

/// The vault search runs: (scenario, folders, notes, chain), the chain being folders
/// nested past the index's depth limit. A small vault, a large notes tree, and one
/// that spends the index's folder limit.
const VAULT_RUNS: &[(&str, usize, usize, usize)] = &[
    ("search_small", 400, 3_500, 0),
    ("search_notes", 8_000, 60_000, 40),
    ("search_dirs", 60_000, 600, 40),
];

/// Time the search lane's first query over generated vaults on disk, warm: each
/// vault is read into an index and the query scans every note it lists. The
/// numbers go to history.
fn run_vault_lab(history: &mut Vec<String>, commit: &str, ts: u64) -> Result<()> {
    let caps = crate::index::Caps::VAULT;
    println!(
        "\ncorpus {VAULT_CORPUS}  (query {VAULT_QUERY:?}, index limits depth {} folders {} notes {})",
        caps.depth, caps.folders, caps.notes
    );
    println!(
        "  {:<14} {:>8} {:>8} {:>12} {:>10}",
        "scenario", "folders", "notes", "time", "scanned"
    );
    for &(name, folders, notes, chain) in VAULT_RUNS {
        let root =
            std::env::temp_dir().join(format!("bnknotes-perf-vault-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        if let Err(e) = corpus::write_vault(&root, folders, notes, chain) {
            let _ = std::fs::remove_dir_all(&root);
            return Err(Error::msg(format!("write {}: {e}", root.display())));
        }
        let set: NoteSet = crate::index::read(&root).walk_order().0.into();
        let run = || {
            let query = Query {
                generation: 1,
                vault: 0,
                set: set.clone(),
                set_version: 1,
                query: VAULT_QUERY.to_string(),
                open: Vec::new(),
                stale: Stale::default(),
            };
            let mut scanned = 0;
            scan_notes(query, &mut None, KEPT_BYTES, &mut || true, &mut |answer| {
                if let Answer::Done { scanned: n, .. } = answer {
                    scanned = n;
                }
            });
            scanned
        };
        let scanned = run();
        let result = lab(name, LAB_REPS, false, run);
        let _ = std::fs::remove_dir_all(&root);
        println!(
            "  {:<14} {:>8} {:>8} {:>12} {:>10}",
            name,
            folders,
            notes,
            human_time(result.ns),
            scanned
        );
        history.push(json_row(
            commit,
            ts,
            VAULT_CORPUS,
            name,
            "time_ns",
            result.ns as f64,
        ));
    }
    Ok(())
}

/// Parse `--size <MiB>` or `--size=<MiB>` from the arguments.
fn parse_size(args: &[String]) -> Option<usize> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--size" {
            return it.next().and_then(|v| v.parse().ok());
        }
        if let Some(v) = a.strip_prefix("--size=") {
            return v.parse().ok();
        }
    }
    None
}

/// Measure one lab scenario: the best whole-document time over [`LAB_REPS`] rounds
/// (one call each), with allocations from a warmed, untimed run.
fn lab<T>(name: &'static str, reps: u32, doc_wide: bool, f: impl FnMut() -> T) -> LabResult {
    let (ns, allocs) = best_of(reps, 1, f);
    LabResult {
        name,
        ns,
        allocs,
        doc_wide,
    }
}

/// Throughput in megabytes per second for a whole-document pass.
fn mbps(bytes: usize, ns: u64) -> f64 {
    if ns == 0 {
        return 0.0;
    }
    bytes as f64 / (ns as f64 / 1e9) / 1e6
}

fn print_lab(
    name: &str,
    bytes: usize,
    lines: usize,
    results: &[LabResult],
    cpu_ns: u64,
    rss: u64,
    peak: u64,
) {
    println!(
        "\ncorpus {name}  ({}, {lines} lines)",
        human_bytes(bytes as u64)
    );
    println!(
        "  {:<12} {:>12} {:>14} {:>12}",
        "scenario", "time", "throughput", "allocs"
    );
    for r in results {
        let throughput = if r.doc_wide {
            format!("{:.0} MB/s", mbps(bytes, r.ns))
        } else {
            "-".to_string()
        };
        let allocs = if alloc::ENABLED {
            r.allocs.to_string()
        } else {
            "-".to_string()
        };
        println!(
            "  {:<12} {:>12} {:>14} {:>12}",
            r.name,
            human_time(r.ns),
            throughput,
            allocs
        );
    }
    println!(
        "  cpu {} user+sys   rss {} (peak {})",
        human_time(cpu_ns),
        human_bytes(rss),
        human_bytes(peak)
    );
}

/// Turn a run's numbers into JSONL rows for the history log.
#[allow(clippy::too_many_arguments)]
fn collect_history(
    out: &mut Vec<String>,
    commit: &str,
    ts: u64,
    corpus: &str,
    bytes: usize,
    results: &[LabResult],
    cpu_ns: u64,
    rss: u64,
) {
    for r in results {
        out.push(json_row(commit, ts, corpus, r.name, "time_ns", r.ns as f64));
        if alloc::ENABLED {
            out.push(json_row(
                commit,
                ts,
                corpus,
                r.name,
                "allocs",
                r.allocs as f64,
            ));
        }
        if r.doc_wide {
            out.push(json_row(
                commit,
                ts,
                corpus,
                r.name,
                "mbps",
                mbps(bytes, r.ns),
            ));
        }
    }
    out.push(json_row(
        commit,
        ts,
        corpus,
        "corpus",
        "cpu_ns",
        cpu_ns as f64,
    ));
    out.push(json_row(
        commit,
        ts,
        corpus,
        "corpus",
        "rss_bytes",
        rss as f64,
    ));
}

/// One JSON object per line. Values are machine identifiers or numbers, so the
/// writer emits them without escaping.
fn json_row(
    commit: &str,
    ts: u64,
    corpus: &str,
    scenario: &str,
    metric: &str,
    value: f64,
) -> String {
    format!(
        "{{\"commit\":\"{commit}\",\"ts\":{ts},\"corpus\":\"{corpus}\",\"scenario\":\"{scenario}\",\"metric\":\"{metric}\",\"value\":{value}}}"
    )
}

/// Append the run's rows to the history log, creating it (and its directory) if
/// needed. A no-op for an empty run.
fn append_history(rows: &[String]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    ensure_parent(HISTORY_PATH)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(HISTORY_PATH)
        .map_err(|e| Error::msg(format!("open {HISTORY_PATH}: {e}")))?;
    for row in rows {
        writeln!(file, "{row}").map_err(|e| Error::msg(format!("write {HISTORY_PATH}: {e}")))?;
    }
    Ok(())
}

/// The current commit, short form, or `"unknown"` outside a git tree. Read-only.
fn git_head() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

/// The command-line argument immediately following `flag`, if `flag` is present
/// and has a following token. Folds the harness's flag-then-value scans.
fn arg_after<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let i = args.iter().position(|a| a == flag)?;
    args.get(i + 1).map(String::as_str)
}

/// Run `f`, returning its result paired with the wall-clock nanoseconds it took.
/// Folds the load bench's repeated `Instant::now()` / `elapsed` stage timing.
fn timed<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed().as_nanos() as u64)
}

/// Create `path`'s parent directory if it has one.
fn ensure_parent(path: &str) -> Result<()> {
    if let Some(dir) = Path::new(path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        std::fs::create_dir_all(dir)
            .map_err(|e| Error::msg(format!("create {}: {e}", dir.display())))?;
    }
    Ok(())
}

/// Human-readable byte count.
fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

/// Human-readable duration from nanoseconds.
fn human_time(ns: u64) -> String {
    if ns < 1_000 {
        format!("{ns} ns")
    } else if ns < 1_000_000 {
        format!("{:.1} us", ns as f64 / 1_000.0)
    } else if ns < 1_000_000_000 {
        format!("{:.1} ms", ns as f64 / 1_000_000.0)
    } else {
        format!("{:.2} s", ns as f64 / 1_000_000_000.0)
    }
}

/// Clone `text` and insert one character near its middle, returning the edited
/// rope. Models the single-keystroke edit the incremental-index benches measure;
/// the insertion point is advanced to the next char boundary so a multibyte
/// corpus cannot panic `String::insert`.
fn edited_middle(text: &str) -> Rope {
    let mut t = text.to_string();
    let mut at = t.len() / 2;
    while at < t.len() && !t.is_char_boundary(at) {
        at += 1;
    }
    t.insert(at, 'x');
    Rope::from_str(&t)
}

/// A few hundred lines of representative markdown: headings, wrapping prose with
/// inline emphasis and code, nested lists, a blockquote, a fenced code block, and
/// a rule. Embedded so the baseline never drifts with an external file, and tall
/// enough that scrolling has somewhere to go.
fn fixture() -> String {
    const BLOCK: &str = r#"# Heading one

A paragraph with **bold**, *italic*, and `inline code` that runs long enough to
soft-wrap across the content width when laid out at the body size, so the wrap
path and run measuring are exercised on real prose, not one short line.

## Heading two

- first list item
- second item with `code` inside it
  - a nested item that is also long enough to wrap onto a second visual line under
    its parent, exercising the hanging-indent continuation geometry
- third item

> A blockquote that likewise wraps because it is comfortably longer than the
> available content width, so the quote bar is drawn down several wrapped lines.

```
fn rendered_as_code() {
    let x = 42; // inside a fenced block, not parsed as markdown
}
```

---

"#;
    BLOCK.repeat(13)
}

/// A markdown table of `rows` body rows and `cols` columns, generated so the
/// baseline carries the shape rather than a committed file. Cell text varies by
/// row and column so the columns fit to real content.
fn table_fixture(rows: usize, cols: usize) -> String {
    let mut s = String::new();
    for c in 0..cols {
        let _ = write!(s, "| header {c} ");
    }
    s.push_str("|\n");
    for _ in 0..cols {
        s.push_str("| --- ");
    }
    s.push_str("|\n");
    for r in 0..rows {
        for c in 0..cols {
            let _ = write!(s, "| cell {r}.{c} ");
        }
        s.push_str("|\n");
    }
    s
}

// ---------------------------------------------------------------------------
// Load bench: the real file-open pipeline, timed stage by stage.
// ---------------------------------------------------------------------------

/// Measure opening `path` the way the editor does, stage by stage: read the
/// bytes off disk, decode them ([`crate::file::decode`]: BOM strip, UTF-8
/// validation, newline normalization), build the rope, build the line-metrics
/// index (the O(document) cost the first frame pays), and lay out the opening
/// viewport. This is the whole synchronous open path minus the window system,
/// so a large-file stall can be pinned to a stage. Invoked as
/// `--load-bench <path>`.
pub fn run_load_bench(args: &[String]) -> Result<()> {
    let path =
        arg_after(args, "--load-bench").ok_or_else(|| Error::msg("usage: --load-bench <path>"))?;

    let (fonts, wrap, images) = boot()?;

    eprintln!("bnknotes load-bench: {path}\n");
    println!("  {:<14}{:>10}{:>17}", "stage", "time", "throughput");

    let (bytes, read_ns) = timed(|| std::fs::read(path));
    let bytes = bytes.map_err(|e| Error::msg(format!("read {path}: {e}")))?;
    let n = bytes.len();
    report_stage("read (disk)", read_ns, n);

    let (decoded, decode_ns) = timed(|| crate::file::decode(&bytes));
    let (text, _format) = decoded?;
    report_stage("decode", decode_ns, n);

    let (rope, rope_ns) = timed(|| Rope::from_str(&text));
    report_stage("rope build", rope_ns, n);

    // The image pre-scan the editor runs before building the index: one walk over
    // every line looking for a standalone `![](...)`. Cheap per line (no glyph
    // work), but O(document), so it counts toward a large-file open.
    let lines = rope.len_lines();
    let (image_lines, scan_ns) = timed(|| {
        let mut image_lines = 0usize;
        for (ls, le, _) in rope.lines() {
            if markdown::standalone_image(&rope.slice(ls..le).as_cow()).is_some() {
                image_lines += 1;
            }
        }
        image_lines
    });
    report_stage("scan images", scan_ns, n);

    let (_index_seq, index_seq_ns) =
        timed(|| LineIndex::build(&fonts, &rope, wrap, FONT_SIZE, &images, Scale::ONE));
    report_stage("index (1 core)", index_seq_ns, n);

    // An optional positional arg after the path overrides the worker count, so the
    // memory/speed knee can be swept.
    let threads = arg_after(args, path)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
        });
    let (index, index_ns) = timed(|| {
        LineIndex::build_parallel(&fonts, &rope, wrap, FONT_SIZE, &images, Scale::ONE, threads)
    });
    report_stage(&format!("index ({threads} cores)"), index_ns, n);

    let band = 60.min(index.len());
    let window_ctx = LayoutCtx::new(
        &fonts,
        &rope,
        wrap,
        FONT_SIZE,
        (0, 0),
        &images,
        ImageUi::default(),
        FoldMap::NONE,
        Scale::ONE,
    );
    let (window, window_ns) =
        timed(|| Layout::build_window(&window_ctx, MARGIN, MARGIN, &index, 0, band));
    report_stage("first window", window_ns, n);

    let total = read_ns + decode_ns + rope_ns + scan_ns + index_ns + window_ns;
    println!("  {:<14}{:>10}", "TOTAL", human_time(total));
    println!(
        "\n  {} on disk, {lines} lines ({image_lines} image), {} visual rows in the first window, RSS {}",
        human_bytes(n as u64),
        window.lines().len(),
        human_bytes(sys::current_rss_bytes()),
    );
    Ok(())
}

/// Print one load-bench stage: its wall-clock time and throughput over `bytes`.
fn report_stage(label: &str, ns: u64, bytes: usize) {
    let secs = ns as f64 / 1e9;
    let mbps = if secs > 0.0 {
        bytes as f64 / secs / 1e6
    } else {
        0.0
    };
    println!("  {label:<14}{:>10}{:>12.0} MB/s", human_time(ns), mbps);
}

// ---------------------------------------------------------------------------
// Memory report: the retained footprint of an open document, by component.
// ---------------------------------------------------------------------------

/// Open `path` and report the memory it retains, broken down by the structures
/// that scale with the file, so caps can be set against real numbers. Rope and
/// index heap are computed exactly; RSS shows what the process actually holds,
/// including the transient decode peak. Invoked as `--mem-report <path>`.
pub fn run_mem_report(args: &[String]) -> Result<()> {
    let path =
        arg_after(args, "--mem-report").ok_or_else(|| Error::msg("usage: --mem-report <path>"))?;

    let (fonts, wrap, images) = boot()?;

    // Build the document as an open does, then free the transient decode buffers
    // so the current RSS reflects the steady state.
    let bytes = std::fs::read(path).map_err(|e| Error::msg(format!("read {path}: {e}")))?;
    let file_bytes = bytes.len();
    let (text, _format) = crate::file::decode(&bytes)?;
    drop(bytes);
    let rope = Rope::from_str(&text);
    drop(text);
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let index =
        LineIndex::build_parallel(&fonts, &rope, wrap, FONT_SIZE, &images, Scale::ONE, threads);

    let peak = sys::peak_rss_bytes();
    let rope_heap = rope.heap_bytes();
    let index_heap = index.heap_bytes();
    let lines = rope.len_lines();
    let retained = rope_heap + index_heap;
    // The one uncapped, file-variable structure: a query matching every byte would
    // hold that many (start, end) pairs.
    let find_worst = rope.len() * std::mem::size_of::<(usize, usize)>();

    eprintln!("bnknotes mem-report: {path}\n");
    println!("  {:<16}{:>12}   note", "component", "heap");
    report_mem("rope", rope_heap as u64, "document text + tree");
    report_mem(
        "line index",
        index_heap as u64,
        &format!("16 B x {lines} lines"),
    );
    report_mem(
        "= retained",
        retained as u64,
        "steady state, scales with the file",
    );
    println!();
    report_mem(
        "peak on open",
        peak,
        "incl. ~2x-decode + per-worker font sets, freed after",
    );
    println!(
        "\n  {} on disk, {lines} lines\n  find worst case: every byte a match = {} of (start,end) pairs, UNBOUNDED",
        human_bytes(file_bytes as u64),
        human_bytes(find_worst as u64),
    );

    // The vault index at its caps, with names of 30 bytes, built in memory.
    let caps = Caps::VAULT;
    let root = Path::new("/home/user/notes");
    let index = indexed(root, &vault_shape(root, caps.folders - 1, caps.notes, 30));
    println!();
    report_mem(
        "vault index",
        index.bytes() as u64,
        &format!(
            "{} folders, {} notes of 30-byte names, at the caps",
            index.folders(),
            index.notes()
        ),
    );
    Ok(())
}

/// Print one memory-report line: a component's heap and a note.
fn report_mem(label: &str, bytes: u64, note: &str) {
    println!("  {label:<16}{:>12}   {note}", human_bytes(bytes));
}

#[cfg(test)]
mod tests {
    use crate::dev::perf::*;
    use crate::platform::test_dir::TestDir;

    #[test]
    fn a_baseline_line_holds_exactly_its_numbers() {
        let map = parse_baseline("# a comment\n\nlayout_build\t1234\t42\noffset_at   5   0\n")
            .expect("valid baseline");
        assert_eq!(map.len(), 2);
        assert_eq!(
            (map["layout_build"].ns, map["layout_build"].allocs),
            (1234, 42)
        );
        let counts = parse_instructions("layout_build\t99\n").expect("valid counts");
        assert_eq!(counts["layout_build"], 99);
        for bad in [
            "layout_build\t10",
            "layout_build\t10\tnope",
            "layout_build\t1\t2\t3",
        ] {
            assert!(parse_baseline(bad).is_err(), "{bad:?} parsed");
        }
        assert!(parse_instructions("layout_build\t1\t2\n").is_err());
    }

    #[test]
    fn allocations_gate_exactly_and_instructions_and_time_at_their_ratios() {
        let baseline = parse_baseline(
            "first_alloc\t1000\t0\none_more\t1000\t2908\none_fewer\t1000\t2908\n\
             slow\t1000\t5\nmoved_in_the_binary\t1000\t5\nmore_work\t1000\t5\n\
             count_jitter\t1000\t5\nno_count_saved\t1000\t5\nnot_counted\t1000\t5\n",
        )
        .expect("valid baseline");
        let instructions = parse_instructions(
            "first_alloc\t1000\none_more\t1000\none_fewer\t1000\nslow\t1000\n\
             moved_in_the_binary\t1000\nmore_work\t1000\ncount_jitter\t1000\nnot_counted\t1000\n",
        )
        .expect("valid counts");
        let samples = [
            ("first_alloc", 1000, 1, Some(1000)),
            ("one_more", 1000, 2909, Some(1000)),
            ("one_fewer", 1000, 2907, Some(1000)),
            ("slow", 1251, 5, Some(1000)),
            ("moved_in_the_binary", 1249, 5, Some(1000)),
            ("more_work", 1000, 5, Some(1031)),
            ("count_jitter", 1000, 5, Some(1029)),
            ("no_count_saved", 1000, 5, Some(9000)),
            ("not_counted", 1000, 5, None),
        ]
        .map(|(name, ns, allocs, instructions)| Sample {
            name,
            ns,
            allocs,
            instructions,
        });
        let regressed =
            |counted| print_table(&samples, &baseline, &instructions, counted).regressed;
        assert_eq!(
            regressed(true),
            ["first_alloc", "more_work", "one_more", "slow"]
        );
        assert_eq!(regressed(false), ["more_work", "slow"]);
    }

    /// The paths of a baseline and an instruction baseline in a fresh folder, the
    /// first already written.
    fn baseline_files(test: &str) -> (TestDir, String, String) {
        let dir = TestDir::new(test);
        let path = |file: &str| dir.join(file).to_str().unwrap().to_string();
        let (baseline, instructions) = (path("baseline.txt"), path("instructions.txt"));
        std::fs::write(&baseline, "scenario\t100\t0\n").unwrap();
        (dir, baseline, instructions)
    }

    fn scenario(instructions: Option<u64>) -> [Sample; 1] {
        [Sample {
            name: "scenario",
            ns: 100,
            allocs: 0,
            instructions,
        }]
    }

    #[test]
    fn a_run_that_cannot_count_leaves_the_instruction_baseline_alone() {
        let (_dir, baseline, instructions) = baseline_files("uncounted");
        gate(&scenario(None), false, &baseline, &instructions).unwrap();
        assert!(!Path::new(&instructions).exists());

        std::fs::write(&instructions, "scenario\t1000\n").unwrap();
        let compared = gate(&scenario(None), false, &baseline, &instructions).unwrap();
        assert!(!compared.instructions && compared.regressed.is_empty());
        // Saving also needs a build that counts allocations.
        let saved = gate(&scenario(None), true, &baseline, &instructions);
        assert_eq!(saved.is_ok(), alloc::ENABLED);
        let text = std::fs::read_to_string(&instructions).unwrap();
        assert_eq!(text, "scenario\t1000\n");
    }

    #[test]
    fn a_counting_run_starts_the_instruction_baseline_and_later_runs_compare_with_it() {
        let (_dir, baseline, instructions) = baseline_files("counted");
        let saved = || {
            let text = std::fs::read_to_string(&instructions).unwrap();
            parse_instructions(&text).unwrap()["scenario"]
        };
        let first = gate(&scenario(Some(1000)), false, &baseline, &instructions).unwrap();
        assert!(!first.instructions && first.regressed.is_empty());
        assert_eq!(saved(), 1000);

        let more = gate(&scenario(Some(1031)), false, &baseline, &instructions).unwrap();
        assert!(more.instructions);
        assert_eq!(more.regressed, ["scenario"]);
        assert_eq!(saved(), 1000, "a comparison does not rewrite the file");
    }

    #[test]
    fn instructions_per_op_follow_the_work_each_op_does() {
        let work = |n: u64| {
            instructions_per_op(move || (0..n).fold(0u64, |sum, i| black_box(sum.wrapping_add(i))))
        };
        // Where the kernel refuses performance events there is nothing to count.
        let (Some(light), Some(heavy)) = (work(100), work(10_000)) else {
            return;
        };
        assert!(heavy > 10_000, "at least one per iteration: {heavy}");
        assert!(heavy > light * 20, "{light} for 100, {heavy} for 10000");
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn warm_frame_paths_allocate_nothing() {
        let samples = measure(0).expect("measure the scenarios");
        for name in [
            "damage_blink",
            "damage_scroll",
            "gpu_batch_frame",
            "lanes_empty_drain",
            "offset_at",
        ] {
            let sample = samples.iter().find(|s| s.name == name).expect(name);
            assert_eq!(sample.allocs, 0, "{name} allocated");
        }
    }

    #[cfg(feature = "perf-alloc")]
    #[test]
    fn watching_for_steps_allocates_nothing_while_the_same_notes_show() {
        use crate::pane::{Opening, PaneGroup};
        let dir = TestDir::new("watch");
        std::fs::write(dir.join("a.md"), "# One\nhid\n# Two\n").unwrap();
        let mut groups = [PaneGroup::with_seed(0), PaneGroup::with_seed(1)];
        for group in &mut groups {
            group.open_or_focus(&dir.join("a.md"), Opening::Keep);
            group.serve_inline();
            assert!(group.folds.toggle(0));
        }
        let mut history = crate::history::History::default();
        history.watch(Some(&dir), &groups, 0);
        alloc::reset();
        for at in 0..10 {
            groups[0].text.set_cursor(at, false);
            groups[1].scroll_y += 1;
            history.watch(Some(&dir), &groups, at % 2);
        }
        assert_eq!(alloc::snapshot().allocs, 0);
    }

    #[test]
    fn arg_after_reads_the_following_token() {
        let args: Vec<String> = ["--load-bench", "notes.md", "4"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(arg_after(&args, "--load-bench"), Some("notes.md"));
        // The token after the path is the next positional (the worker count).
        assert_eq!(arg_after(&args, "notes.md"), Some("4"));
        // Absent flag, or a flag with nothing after it, is None.
        assert_eq!(arg_after(&args, "--missing"), None);
        assert_eq!(arg_after(&args, "4"), None);
    }

    #[test]
    fn parse_size_reads_both_spellings() {
        assert_eq!(parse_size(&["--size".into(), "16".into()]), Some(16));
        assert_eq!(parse_size(&["--size=32".into()]), Some(32));
        assert_eq!(parse_size(&["--perf-lab".into()]), None);
    }

    #[test]
    fn select_corpora_defaults_to_all_then_filters() {
        let (all, vault) = select_corpora(&["--perf-lab".into()]);
        assert_eq!((all.len(), vault), (corpus::NAMES.len(), true));
        let one = select_corpora(&["--perf-lab".into(), "emoji".into()]);
        assert_eq!(one, (vec!["emoji"], false));
        let searches = select_corpora(&["--perf-lab".into(), VAULT_CORPUS.into()]);
        assert_eq!(searches, (vec![], true));
    }

    #[test]
    fn throughput_is_bytes_over_time() {
        // 1 MB in 1 ms is 1000 MB/s.
        assert!((mbps(1_000_000, 1_000_000) - 1000.0).abs() < 1e-6);
        assert_eq!(mbps(1000, 0), 0.0);
    }

    #[test]
    fn json_row_is_well_formed() {
        let row = json_row("abc123", 42, "emoji", "layout", "time_ns", 1500.0);
        assert!(row.starts_with('{') && row.ends_with('}'));
        assert!(row.contains("\"commit\":\"abc123\""));
        assert!(row.contains("\"corpus\":\"emoji\""));
        assert!(row.contains("\"value\":1500"));
    }

    #[test]
    fn human_helpers_are_readable() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_time(500), "500 ns");
        assert_eq!(human_time(1_500_000), "1.5 ms");
    }

    #[test]
    fn fixture_is_tall_enough_to_scroll() {
        // Many lines, so the layout and frame-batch scenarios have real work.
        assert!(fixture().lines().count() > 200);
    }
}
