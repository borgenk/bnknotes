//! Deterministic, seeded generators for the performance lab's stress corpora.
//! Each produces a document of roughly a requested byte size, built to hammer one
//! of the editor's hot paths (wrapping, grapheme segmentation, emoji shaping,
//! inline parsing). Deterministic by construction (a fixed-seed SplitMix64, no
//! `rand` crate, no clock), so a lab run is reproducible and a regression is real
//! rather than a different random document.
//!
//! The vault search runs read a tree of folders and notes on disk, which
//! write_vault builds.

use std::path::{Path, PathBuf};

/// A corpus generator: builds a document of roughly the requested byte size.
type Generator = fn(usize) -> String;

/// The corpora the lab knows how to generate, in the order it runs them: each
/// name paired with its generator. The single registry both [`NAMES`] and
/// [`generate`] derive from, so a name and its dispatch can never drift apart.
const CORPORA: &[(&str, Generator)] = &[
    ("ascii_prose", ascii_prose),
    ("giant_line", giant_line),
    ("many_tiny_lines", many_tiny_lines),
    ("unicode", unicode),
    ("emoji", emoji),
    ("combining", combining),
    ("markdown", markdown),
];

/// The corpus names, in run order. Derived from [`CORPORA`].
pub const NAMES: &[&str] = &corpus_names();

/// Peel the names off [`CORPORA`] into a fixed array at compile time.
const fn corpus_names() -> [&'static str; CORPORA.len()] {
    let mut names = [""; CORPORA.len()];
    let mut i = 0;
    while i < CORPORA.len() {
        names[i] = CORPORA[i].0;
        i += 1;
    }
    names
}

/// Generate the named corpus at approximately `target_bytes`, or `None` for an
/// unknown name. The result may overshoot the target by one unit (a word, a
/// line, a block); it never undershoots.
pub fn generate(name: &str, target_bytes: usize) -> Option<String> {
    CORPORA
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, build)| build(target_bytes))
}

/// A minimal SplitMix64: enough spread to shape realistic text, fully
/// deterministic from its seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..n` (n > 0).
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const WORDS: &[&str] = &[
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "eiusmod",
    "tempor",
    "incididunt",
    "labore",
    "magna",
    "aliqua",
    "enim",
];

/// Long prose paragraphs of common ASCII words: the throughput baseline for
/// layout and wrapping on ordinary notes.
fn ascii_prose(target: usize) -> String {
    let mut rng = Rng::new(1);
    let mut out = String::with_capacity(target + 64);
    while out.len() < target {
        let sentences = 3 + rng.below(4);
        for _ in 0..sentences {
            let words = 6 + rng.below(12);
            for w in 0..words {
                if w > 0 {
                    out.push(' ');
                }
                out.push_str(WORDS[rng.below(WORDS.len())]);
            }
            out.push_str(". ");
        }
        out.push_str("\n\n");
    }
    out
}

/// One enormous logical line with no newline: the worst case for soft-wrap and
/// the O(document) layout, which must wrap it into thousands of visual lines.
fn giant_line(target: usize) -> String {
    let mut rng = Rng::new(2);
    let mut out = String::with_capacity(target + 16);
    while out.len() < target {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(WORDS[rng.below(WORDS.len())]);
    }
    out
}

/// Hundreds of thousands of very short lines: the per-line loop and any
/// line-start index, the case windowed layout exists to fix.
fn many_tiny_lines(target: usize) -> String {
    let mut rng = Rng::new(3);
    let mut out = String::with_capacity(target + 16);
    while out.len() < target {
        out.push_str(WORDS[rng.below(WORDS.len())]);
        out.push('\n');
    }
    out
}

const SCRIPTS: &[&str] = &[
    "Съешь же ещё этих мягких французских булок да выпей чаю",
    "いろはにほへとちりぬるをわかよたれそつねならむ",
    "동해물과 백두산이 마르고 닳도록 하느님이 보우하사",
    "الأبجدية العربية تكتب من اليمين إلى اليسار دائما",
    "עברית היא שפה שמית עתיקה הנכתבת מימין לשמאל",
    "Ελληνικά γράμματα και πολυτονική ορθογραφία",
    "中文字符测试文本包含常用的汉字组合",
    "ภาษาไทยทดสอบการตัดคำและการวางสระ",
];

/// Mixed-script Unicode, including right-to-left runs: grapheme segmentation and
/// the advance cache across a wide codepoint range.
fn unicode(target: usize) -> String {
    let mut rng = Rng::new(4);
    let mut out = String::with_capacity(target + 128);
    while out.len() < target {
        out.push_str(SCRIPTS[rng.below(SCRIPTS.len())]);
        out.push('\n');
    }
    out
}

const EMOJI: &[&str] = &["😀", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇳🇴", "🧑🏿‍🚀", "❤️", "🤦🏼‍♂️", "🎉", "🌍"];

/// Emoji-dense lines, including skin-tone modifiers and ZWJ sequences: the
/// HarfBuzz cluster-shaping path and the color-strike resample cache.
fn emoji(target: usize) -> String {
    let mut rng = Rng::new(5);
    let mut out = String::with_capacity(target + 128);
    while out.len() < target {
        let count = 8 + rng.below(24);
        for _ in 0..count {
            out.push_str(EMOJI[rng.below(EMOJI.len())]);
        }
        out.push('\n');
    }
    out
}

const BASES: &[char] = &['a', 'e', 'o', 'n', 'u', 's', 'z'];
const MARKS: &[char] = &[
    '\u{0300}', '\u{0301}', '\u{0302}', '\u{0303}', '\u{0308}', '\u{0323}', '\u{0327}', '\u{0331}',
];

/// Base letters buried under stacks of combining marks (Zalgo): the UAX #29
/// grapheme-clustering worst case, where one column is many codepoints.
fn combining(target: usize) -> String {
    let mut rng = Rng::new(6);
    let mut out = String::with_capacity(target + 128);
    while out.len() < target {
        let letters = 20 + rng.below(30);
        for _ in 0..letters {
            out.push(BASES[rng.below(BASES.len())]);
            let stack = 1 + rng.below(6);
            for _ in 0..stack {
                out.push(MARKS[rng.below(MARKS.len())]);
            }
        }
        out.push('\n');
    }
    out
}

/// Every markdown construct in rotation: headings, wrapped prose with inline
/// emphasis and code and links, nested and ordered lists, quotes, fenced code,
/// rules. Exercises the block classifier and the inline span parser at once.
fn markdown(target: usize) -> String {
    let mut rng = Rng::new(7);
    let mut out = String::with_capacity(target + 256);
    let word = |rng: &mut Rng| WORDS[rng.below(WORDS.len())];
    while out.len() < target {
        let level = 1 + rng.below(3);
        for _ in 0..level {
            out.push('#');
        }
        out.push(' ');
        out.push_str(word(&mut rng));
        out.push('\n');
        out.push('\n');

        out.push_str("A paragraph with **");
        out.push_str(word(&mut rng));
        out.push_str("** and *");
        out.push_str(word(&mut rng));
        out.push_str("* and `");
        out.push_str(word(&mut rng));
        out.push_str("` and a [");
        out.push_str(word(&mut rng));
        out.push_str("](https://example.com/");
        out.push_str(word(&mut rng));
        out.push_str(") that runs on long enough to wrap across the content width.\n\n");

        for i in 0..3 {
            out.push_str("- ");
            out.push_str(word(&mut rng));
            out.push('\n');
            if i == 1 {
                out.push_str("  - ");
                out.push_str(word(&mut rng));
                out.push('\n');
            }
        }
        out.push('\n');

        for i in 1..=3 {
            out.push_str(&i.to_string());
            out.push_str(". ");
            out.push_str(word(&mut rng));
            out.push('\n');
        }
        out.push('\n');

        out.push_str("> ");
        out.push_str(word(&mut rng));
        out.push_str(" quoted text\n\n```\nfn code() { let x = 42; }\n```\n\n---\n\n");
    }
    out
}

/// How many folders each folder of a generated vault holds.
const VAULT_FANOUT: usize = 8;

/// The size of each note in a generated vault.
const VAULT_NOTE_BYTES: usize = 2048;

/// Write a vault under root for the lab's search runs: folders folders in a tree
/// that fans out VAULT_FANOUT to a level, chain more folders nested one in the next,
/// and notes notes dealt round-robin over all of them. Every note holds the same
/// text from the markdown corpus, so a scan costs the same per note.
pub fn write_vault(root: &Path, folders: usize, notes: usize, chain: usize) -> std::io::Result<()> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(1 + folders + chain);
    dirs.push(root.to_path_buf());
    for i in 1..=folders {
        let dir = dirs[(i - 1) / VAULT_FANOUT].join(format!("f{i}"));
        std::fs::create_dir_all(&dir)?;
        dirs.push(dir);
    }
    let mut nested = root.to_path_buf();
    for _ in 0..chain {
        nested.push("deep");
        std::fs::create_dir_all(&nested)?;
        dirs.push(nested.clone());
    }
    let text = markdown(VAULT_NOTE_BYTES);
    for j in 0..notes {
        std::fs::write(dirs[j % dirs.len()].join(format!("n{j}.md")), &text)?;
    }
    Ok(())
}

/// The words the slow-storage vault's notes are drawn from.
const SLOW_WORDS: &[&str] = &[
    "alpha", "beta", "gamma", "delta", "river", "stone", "paper", "light", "orbit", "cedar",
    "maple", "quiet", "signal", "harbor", "ember", "lantern", "meadow", "copper", "falcon",
    "willow",
];

/// Write the slow-storage harness's vault under root and return its note count:
/// 100,000 notes in Notes/Area NN/Topic NN/, 3,000 folders under Assets/, Home.md,
/// and a 1600x1200 photo at the root embedded in the first note.
pub fn write_slow_vault(root: &Path) -> std::io::Result<usize> {
    let mut rng = Rng::new(7);
    let sentence = |rng: &mut Rng, words: usize| {
        let mut s = String::new();
        for i in 0..words {
            let word = SLOW_WORDS[rng.below(SLOW_WORDS.len())];
            if i == 0 {
                let mut chars = word.chars();
                s.extend(chars.next().map(|c| c.to_ascii_uppercase()));
                s.push_str(chars.as_str());
            } else {
                s.push(' ');
                s.push_str(word);
            }
        }
        s.push('.');
        s
    };
    let mut n = 0;
    for area in 1..=40 {
        for topic in 1..=50 {
            let dir = root
                .join("Notes")
                .join(format!("Area {area:02}"))
                .join(format!("Topic {topic:02}"));
            std::fs::create_dir_all(&dir)?;
            for _ in 0..50 {
                n += 1;
                let other = 1 + rng.below(100_000);
                let text = format!(
                    "# Note {n:06}\n\n{}\n\nSee [[Note {other:06}]].\n\n- {}\n- {}\n\n{}\n",
                    sentence(&mut rng, 30),
                    sentence(&mut rng, 8),
                    sentence(&mut rng, 8),
                    sentence(&mut rng, 40),
                );
                std::fs::write(dir.join(format!("Note {n:06}.md")), text)?;
            }
        }
    }
    for batch in 1..=3000 {
        let dir = root.join("Assets").join(format!("Batch {batch:04}"));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("scan.pdf"), b"%PDF-1.4\n%placeholder\n")?;
    }
    let diagram = png(256, 256, |x, y| {
        [(x * 4 % 256) as u8, (y * 4 % 256) as u8, 128]
    });
    std::fs::write(
        root.join("Assets").join("Batch 1500").join("diagram.png"),
        diagram,
    )?;
    std::fs::write(
        root.join("Home.md"),
        "# Home\n\nA vault with a hundred thousand notes.\n\nLink: [[Note 054321]]\n\n\
         Embedded note:\n\n![[Note 012345]]\n\nEmbedded image:\n\n![[diagram.png]]\n\n\
         Typing goes here: \n",
    )?;
    let mut noise = Rng::new(3);
    let photo = png(1600, 1200, |_, _| {
        let v = noise.next().to_le_bytes();
        [v[0], v[1], v[2]]
    });
    std::fs::write(root.join("photo.png"), photo)?;
    let first = root
        .join("Notes")
        .join("Area 01")
        .join("Topic 01")
        .join("Note 000001.md");
    let mut text = std::fs::read_to_string(&first)?;
    text.push_str("\n![[photo.png]]\n");
    std::fs::write(&first, text)?;
    Ok(n)
}

/// Write the harness's second vault: three notes in two folders.
pub fn write_small_vault(root: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(root.join("Inbox"))?;
    std::fs::write(root.join("Welcome.md"), "# Welcome\n\nA small vault.\n")?;
    std::fs::write(
        root.join("Inbox").join("Today.md"),
        "# Today\n\n- one\n- two\n",
    )?;
    std::fs::write(
        root.join("Inbox").join("Later.md"),
        "# Later\n\nSome day.\n",
    )?;
    Ok(())
}

/// An 8-bit RGB PNG of width by height whose pixels pixel(x, y) gives. The image
/// data is stored uncompressed, so a picture of noise is as large on disk as it is
/// in memory.
pub(crate) fn png(width: u32, height: u32, mut pixel: impl FnMut(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((height * (1 + width * 3)) as usize);
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend_from_slice(&pixel(x, y));
        }
    }
    // A zlib stream of stored deflate blocks of at most 65,535 bytes each.
    let mut zlib = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65_535).peekable();
    while let Some(block) = blocks.next() {
        zlib.push(u8::from(blocks.peek().is_none()));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, data) in [(b"IHDR", &header), (b"IDAT", &zlib), (b"IEND", &Vec::new())] {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    out
}

/// The CRC-32 PNG chunks carry (the reflected 0xEDB88320 polynomial).
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use crate::dev::corpus::*;
    use crate::render::image::{Image, Limits};

    #[test]
    fn a_generated_png_decodes_to_its_pixels() {
        // 120 rows of 601 bytes need two stored blocks, so the block framing and
        // both checksums are exercised.
        let pixel = |x: u32, y: u32| [x as u8, y as u8, (x ^ y) as u8];
        let image = Image::decode(&png(200, 120, pixel), Limits::default()).unwrap();
        assert_eq!((image.width, image.height), (200, 120));
        for (x, y) in [(0, 0), (199, 0), (17, 63), (199, 119)] {
            let [r, g, b] = pixel(x, y);
            let want = 0xFF00_0000 | u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b);
            assert_eq!(image.pixels[(y * 200 + x) as usize], want, "pixel {x},{y}");
        }
    }

    #[test]
    fn every_named_corpus_generates_and_meets_its_target() {
        for name in NAMES {
            let doc = generate(name, 32 * 1024).unwrap_or_else(|| panic!("{name} missing"));
            assert!(
                doc.len() >= 32 * 1024,
                "{name} undershot: {} bytes",
                doc.len()
            );
            // Every generator must emit valid UTF-8 (String guarantees it) and be
            // non-trivial, so a scenario has real work.
            assert!(doc.chars().count() > 1000, "{name} too small");
        }
    }

    #[test]
    fn unknown_corpus_is_none() {
        assert!(generate("does_not_exist", 1024).is_none());
    }

    #[test]
    fn generation_is_deterministic() {
        // Same name and size, byte-identical output: the property the whole lab
        // rests on (a regression is real, not a reroll).
        for name in NAMES {
            let a = generate(name, 16 * 1024).unwrap();
            let b = generate(name, 16 * 1024).unwrap();
            assert_eq!(a, b, "{name} is not deterministic");
        }
    }

    #[test]
    fn giant_line_has_no_newline() {
        let doc = generate("giant_line", 64 * 1024).unwrap();
        assert!(!doc.contains('\n'), "giant_line must be one logical line");
    }

    #[test]
    fn many_tiny_lines_are_actually_many() {
        let doc = generate("many_tiny_lines", 64 * 1024).unwrap();
        assert!(doc.lines().count() > 5000, "expected many short lines");
    }
}
