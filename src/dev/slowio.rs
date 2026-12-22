//! The slow-storage harness: a driver that plays a scenario into the editor through a
//! virtual keyboard and pointer, and a report over the log the latency shim writes.
//! The driver marks each step in the log, so the report can cost it.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::platform::conn::{Connection, Fill};
use crate::platform::error::{Error, Result};
use crate::platform::wire::{Arg, Reader};

/// The output extent the pointer coordinates are given against.
const EXTENT: (u32, u32) = (1280, 720);

/// How long the log must stay unchanged for the editor to count as idle.
const QUIET_FOR: Duration = Duration::from_millis(1500);

/// The longest a quiet step waits for the editor to go idle.
const QUIET_LIMIT: Duration = Duration::from_secs(3000);

/// The pause between typed characters, so key repeat never fires.
const TYPE_GAP: Duration = Duration::from_millis(60);

/// A pass slower than this is reported even when it made no filesystem call.
const SLOW_PASS_NS: u64 = 50_000_000;

/// Labels the run charges that the frame-thread rule leaves out: system fonts,
/// which the platform layer reads through the C font libraries. The report shows
/// their units and does not count them.
const OUTSIDE_THE_RULE: &[&str] = &["fonts"];

/// One scenario step, as the driver's arguments spell it.
#[derive(Debug, PartialEq)]
enum Step {
    Move(u32, u32),
    Click(u32, u32),
    RightClick(u32, u32),
    MiddleClick(u32, u32),
    /// The left button goes down at a point and stays down, for a drag.
    Press(u32, u32),
    /// The left button comes up at a point.
    Release(u32, u32),
    Tap(u32),
    Shift(u32),
    Ctrl(u32),
    CtrlShift(u32),
    Type(Vec<(u32, bool)>),
    Sleep(u64),
    Mark(String),
    Quiet,
    Sh(String),
}

/// Parse the driver's arguments into steps. An unknown step, a missing or bad
/// argument, or a character the driver cannot type is an error that names it.
fn parse_steps(args: &[String]) -> std::result::Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut rest = args.iter();
    while let Some(word) = rest.next() {
        let mut arg = |what: &str| {
            rest.next()
                .cloned()
                .ok_or_else(|| format!("step {word:?} needs {what}"))
        };
        let number = |text: String| {
            text.parse::<u32>()
                .map_err(|_| format!("step {word:?}: {text:?} is not a number"))
        };
        let step = match word.as_str() {
            "move" => Step::Move(number(arg("x")?)?, number(arg("y")?)?),
            "click" => Step::Click(number(arg("x")?)?, number(arg("y")?)?),
            "rclick" => Step::RightClick(number(arg("x")?)?, number(arg("y")?)?),
            "mclick" => Step::MiddleClick(number(arg("x")?)?, number(arg("y")?)?),
            "press" => Step::Press(number(arg("x")?)?, number(arg("y")?)?),
            "release" => Step::Release(number(arg("x")?)?, number(arg("y")?)?),
            "tap" => Step::Tap(named_key(&arg("a key")?)?),
            "shift" => Step::Shift(named_key(&arg("a key")?)?),
            "ctrl" => Step::Ctrl(named_key(&arg("a key")?)?),
            "ctrlshift" => Step::CtrlShift(named_key(&arg("a key")?)?),
            "type" => {
                let text = arg("text")?;
                let codes = text
                    .chars()
                    .map(|c| char_code(c).ok_or_else(|| format!("cannot type {c:?}")))
                    .collect::<std::result::Result<_, _>>()?;
                Step::Type(codes)
            }
            "sleep" => Step::Sleep(u64::from(number(arg("milliseconds")?)?)),
            "mark" => Step::Mark(arg("a name")?),
            "quiet" => Step::Quiet,
            "sh" => Step::Sh(arg("a command")?),
            other => return Err(format!("unknown step {other:?}")),
        };
        steps.push(step);
    }
    Ok(steps)
}

/// The evdev code of a key named on the command line.
fn named_key(name: &str) -> std::result::Result<u32, String> {
    let code = match name {
        "esc" => 1,
        "backspace" => 14,
        "tab" => 15,
        "enter" => 28,
        "f2" => 60,
        "home" => 102,
        "up" => 103,
        "left" => 105,
        "right" => 106,
        "end" => 107,
        "down" => 108,
        "delete" => 111,
        _ => {
            let mut chars = name.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => char_code(c).map(|(code, _)| code),
                _ => None,
            }
            .ok_or_else(|| format!("unknown key {name:?}"))?
        }
    };
    Ok(code)
}

/// The evdev code of a character on a US layout, and whether it needs Shift.
fn char_code(c: char) -> Option<(u32, bool)> {
    let row = |keys: &str, base: u32| {
        keys.find(c.to_ascii_lowercase())
            .and_then(|i| u32::try_from(i).ok())
            .map(|i| base + i)
    };
    let code = row("qwertyuiop", 16)
        .or_else(|| row("asdfghjkl", 30))
        .or_else(|| row("zxcvbnm", 44))
        .or_else(|| row("1234567890", 2))
        .or(match c {
            ' ' => Some(57),
            '-' => Some(12),
            '.' => Some(52),
            ',' => Some(51),
            '\n' => Some(28),
            _ => None,
        })?;
    Some((code, c.is_ascii_uppercase()))
}

/// --slowio-drive STEP...: play the steps into the compositor the environment names.
pub(crate) fn run_drive(args: &[String]) -> Result<()> {
    let at = args
        .iter()
        .position(|a| a == "--slowio-drive")
        .map_or(args.len(), |i| i + 1);
    let steps = parse_steps(&args[at..]).map_err(Error::msg)?;
    let log = std::env::var_os("SLOWFS_LOG")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("SLOWFS_LOG is not set"))?;
    // The compositor is reached only for input steps. A second process's virtual
    // pointer has its clicks dropped, so a run creates its devices in one process.
    let mut devices: Option<Input> = None;
    for step in steps {
        match step {
            Step::Move(x, y) => connected(&mut devices)?.move_to(x, y)?,
            Step::Click(x, y) => connected(&mut devices)?.click(BTN_LEFT, x, y)?,
            Step::RightClick(x, y) => connected(&mut devices)?.click(BTN_RIGHT, x, y)?,
            Step::MiddleClick(x, y) => connected(&mut devices)?.click(BTN_MIDDLE, x, y)?,
            Step::Press(x, y) => connected(&mut devices)?.button(BTN_LEFT, PRESSED, x, y)?,
            Step::Release(x, y) => connected(&mut devices)?.button(BTN_LEFT, RELEASED, x, y)?,
            Step::Tap(code) => connected(&mut devices)?.chord(&[], code)?,
            Step::Shift(code) => connected(&mut devices)?.chord(&[(KEY_SHIFT, MOD_SHIFT)], code)?,
            Step::Ctrl(code) => connected(&mut devices)?.chord(&[(KEY_CTRL, MOD_CTRL)], code)?,
            Step::CtrlShift(code) => connected(&mut devices)?
                .chord(&[(KEY_CTRL, MOD_CTRL), (KEY_SHIFT, MOD_SHIFT)], code)?,
            Step::Type(codes) => {
                for (code, shift) in codes {
                    let held: &[(u32, u32)] = if shift {
                        &[(KEY_SHIFT, MOD_SHIFT)]
                    } else {
                        &[]
                    };
                    connected(&mut devices)?.chord(held, code)?;
                    std::thread::sleep(TYPE_GAP);
                }
            }
            Step::Sleep(ms) => std::thread::sleep(Duration::from_millis(ms)),
            Step::Mark(name) => {
                mark(&log, &name)?;
                eprintln!("step: {name}");
            }
            Step::Quiet => {
                let waited = quiet(&log);
                eprintln!("  quiet after {:.1}s", waited.as_secs_f64());
            }
            Step::Sh(command) => {
                let ok = std::process::Command::new("/bin/sh")
                    .arg("-c")
                    .arg(&command)
                    .status()?
                    .success();
                if !ok {
                    return Err(Error::msg(format!("shell step failed: {command}")));
                }
            }
        }
    }
    Ok(())
}

/// The run's input devices, created on first use.
fn connected(devices: &mut Option<Input>) -> Result<&mut Input> {
    match devices {
        Some(input) => Ok(input),
        None => Ok(devices.insert(Input::connect()?)),
    }
}

/// Append a step's MARK line to the log, stamped with the clock the shim uses.
fn mark(log: &Path, name: &str) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(log)?;
    writeln!(file, "MARK {} {name}", monotonic_ns())?;
    Ok(())
}

/// Wait until the log has not grown for QUIET_FOR, the sign the editor is idle.
fn quiet(log: &Path) -> Duration {
    let start = Instant::now();
    let (mut last, mut since) = (u64::MAX, Instant::now());
    while start.elapsed() < QUIET_LIMIT {
        let size = std::fs::metadata(log).map_or(0, |m| m.len());
        if size != last {
            last = size;
            since = Instant::now();
        } else if since.elapsed() >= QUIET_FOR {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    start.elapsed()
}

/// CLOCK_MONOTONIC in nanoseconds, the clock the shim stamps its lines with.
fn monotonic_ns() -> u64 {
    let mut ts = [0i64; 2];
    // SAFETY: clock_gettime writes one timespec, two longs, into ts.
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    let secs = u64::try_from(ts[0]).unwrap_or(0);
    let nanos = u64::try_from(ts[1]).unwrap_or(0);
    secs * 1_000_000_000 + nanos
}

const CLOCK_MONOTONIC: i32 = 1;

unsafe extern "C" {
    fn clock_gettime(clock: i32, ts: *mut [i64; 2]) -> i32;
}

// The virtual input interfaces are not part of the editor's protocol subset, so
// their opcodes live here.
const WL_DISPLAY: u32 = 1;
const DISPLAY_SYNC: u16 = 0;
const DISPLAY_GET_REGISTRY: u16 = 1;
const DISPLAY_EV_ERROR: u16 = 0;
const REGISTRY_BIND: u16 = 0;
const REGISTRY_EV_GLOBAL: u16 = 0;
const KEYBOARD_MANAGER_CREATE: u16 = 0;
const KEYBOARD_KEYMAP: u16 = 0;
const KEYBOARD_KEY: u16 = 1;
const KEYBOARD_MODIFIERS: u16 = 2;
const KEYMAP_FORMAT_XKB_V1: u32 = 1;
const POINTER_MANAGER_CREATE: u16 = 0;
const POINTER_MOTION_ABSOLUTE: u16 = 1;
const POINTER_BUTTON: u16 = 2;
const POINTER_FRAME: u16 = 4;
const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const BTN_MIDDLE: u32 = 0x112;
const KEY_SHIFT: u32 = 42;
const KEY_CTRL: u32 = 29;
const MOD_SHIFT: u32 = 1;
const MOD_CTRL: u32 = 1 << 2;
const RELEASED: u32 = 0;
const PRESSED: u32 = 1;
const ROUNDTRIP_LIMIT: Duration = Duration::from_secs(5);

/// A US layout, by reference to the system's xkb data.
const KEYMAP: &str = "xkb_keymap {\n\
    xkb_keycodes { include \"evdev+aliases(qwerty)\" };\n\
    xkb_types { include \"complete\" };\n\
    xkb_compat { include \"complete\" };\n\
    xkb_symbols { include \"pc+us+inet(evdev)\" };\n\
};\n";

/// A keyboard and a pointer that exist only inside the compositor. The compositor
/// delivers what they send to the focused window as it would real input, so the
/// editor's whole input path runs.
struct Input {
    conn: Connection,
    next_id: u32,
    keyboard: u32,
    pointer: u32,
    started: Instant,
}

impl Input {
    fn connect() -> Result<Input> {
        let mut input = Input {
            conn: Connection::connect()?,
            next_id: 2,
            keyboard: 0,
            pointer: 0,
            started: Instant::now(),
        };
        let registry = input.new_id();
        input
            .conn
            .request(WL_DISPLAY, DISPLAY_GET_REGISTRY, &[Arg::NewId(registry)]);
        let mut globals: Vec<(u32, String, u32)> = Vec::new();
        input.roundtrip(|object, opcode, body| {
            if object == registry && opcode == REGISTRY_EV_GLOBAL {
                let mut r = Reader::new(body);
                if let (Ok(name), Ok(interface), Ok(version)) = (r.u32(), r.string(), r.u32()) {
                    globals.push((name, interface.to_string(), version));
                }
            }
        })?;
        let seat = input.bind(registry, &globals, "wl_seat", 1)?;
        let keyboards = input.bind(registry, &globals, "zwp_virtual_keyboard_manager_v1", 1)?;
        let pointers = input.bind(registry, &globals, "zwlr_virtual_pointer_manager_v1", 2)?;

        input.keyboard = input.new_id();
        input.conn.request(
            keyboards,
            KEYBOARD_MANAGER_CREATE,
            &[Arg::Object(seat), Arg::NewId(input.keyboard)],
        );
        // The keymap travels as a descriptor the compositor maps, so it is a file
        // in the rig's private runtime folder.
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .ok_or_else(|| Error::msg("XDG_RUNTIME_DIR is not set"))?;
        let path = Path::new(&runtime).join("slowio-keymap.xkb");
        let mut bytes = KEYMAP.as_bytes().to_vec();
        bytes.push(0);
        std::fs::write(&path, &bytes)?;
        let file = std::fs::File::open(&path)?;
        let size = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        input.conn.request_with_fd(
            input.keyboard,
            KEYBOARD_KEYMAP,
            &[Arg::Uint(KEYMAP_FORMAT_XKB_V1), Arg::Uint(size)],
            file.as_raw_fd(),
        )?;

        input.pointer = input.new_id();
        input.conn.request(
            pointers,
            POINTER_MANAGER_CREATE,
            &[Arg::Object(seat), Arg::NewId(input.pointer)],
        );
        input.settle()?;
        Ok(input)
    }

    /// Press code with the given modifier keys held, then let all of them go.
    fn chord(&mut self, held: &[(u32, u32)], code: u32) -> Result<()> {
        let mut mask = 0;
        for &(key, bit) in held {
            self.key(key, PRESSED);
            mask |= bit;
            self.modifiers(mask);
        }
        self.key(code, PRESSED);
        self.key(code, RELEASED);
        for &(key, _) in held.iter().rev() {
            self.key(key, RELEASED);
        }
        self.modifiers(0);
        self.settle()
    }

    fn click(&mut self, button: u32, x: u32, y: u32) -> Result<()> {
        self.move_to(x, y)?;
        for state in [PRESSED, RELEASED] {
            self.press(button, state);
        }
        self.settle()
    }

    /// Move to a point, then press or release button there.
    fn button(&mut self, button: u32, state: u32, x: u32, y: u32) -> Result<()> {
        self.move_to(x, y)?;
        self.press(button, state);
        self.settle()
    }

    fn press(&mut self, button: u32, state: u32) {
        let time = self.time();
        self.conn.request(
            self.pointer,
            POINTER_BUTTON,
            &[Arg::Uint(time), Arg::Uint(button), Arg::Uint(state)],
        );
        self.conn.request(self.pointer, POINTER_FRAME, &[]);
    }

    fn move_to(&mut self, x: u32, y: u32) -> Result<()> {
        let time = self.time();
        self.conn.request(
            self.pointer,
            POINTER_MOTION_ABSOLUTE,
            &[
                Arg::Uint(time),
                Arg::Uint(x),
                Arg::Uint(y),
                Arg::Uint(EXTENT.0),
                Arg::Uint(EXTENT.1),
            ],
        );
        self.conn.request(self.pointer, POINTER_FRAME, &[]);
        self.settle()
    }

    fn key(&mut self, code: u32, state: u32) {
        let time = self.time();
        self.conn.request(
            self.keyboard,
            KEYBOARD_KEY,
            &[Arg::Uint(time), Arg::Uint(code), Arg::Uint(state)],
        );
    }

    fn modifiers(&mut self, depressed: u32) {
        self.conn.request(
            self.keyboard,
            KEYBOARD_MODIFIERS,
            &[
                Arg::Uint(depressed),
                Arg::Uint(0),
                Arg::Uint(0),
                Arg::Uint(0),
            ],
        );
    }

    /// Wait until the compositor has handled everything sent so far.
    fn settle(&mut self) -> Result<()> {
        self.roundtrip(|_, _, _| {})
    }

    fn time(&self) -> u32 {
        u32::try_from(self.started.elapsed().as_millis()).unwrap_or(u32::MAX)
    }

    fn new_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn bind(
        &mut self,
        registry: u32,
        globals: &[(u32, String, u32)],
        interface: &str,
        version: u32,
    ) -> Result<u32> {
        let (name, _, _) = globals
            .iter()
            .find(|(_, offered, _)| offered == interface)
            .ok_or_else(|| Error::msg(format!("the compositor does not offer {interface}")))?;
        let id = self.new_id();
        self.conn.request(
            registry,
            REGISTRY_BIND,
            &[
                Arg::Uint(*name),
                Arg::Bind {
                    interface,
                    version,
                    new_id: id,
                },
            ],
        );
        Ok(id)
    }

    /// Send a wl_display.sync and hand every event to on_event until it answers.
    fn roundtrip(&mut self, mut on_event: impl FnMut(u32, u16, &[u8])) -> Result<()> {
        let callback = self.new_id();
        self.conn
            .request(WL_DISPLAY, DISPLAY_SYNC, &[Arg::NewId(callback)]);
        self.conn.flush()?;
        let deadline = Instant::now() + ROUNDTRIP_LIMIT;
        loop {
            while let Some(msg) = self.conn.next_message()? {
                if msg.object == callback {
                    return Ok(());
                }
                if msg.object == WL_DISPLAY && msg.opcode == DISPLAY_EV_ERROR {
                    return Err(crate::platform::conn::protocol_error(msg.body()));
                }
                on_event(msg.object, msg.opcode, msg.body());
            }
            let left = deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| Error::msg("the compositor stopped answering the driver"))?;
            if let Fill::Bytes(0) = self.conn.fill(Some(left))? {
                return Err(Error::msg("the compositor closed the driver's connection"));
            }
        }
    }
}

/// One timed pass of the frame loop: from one return of its poll to the next.
#[derive(Debug, Clone, Copy)]
struct Pass {
    start: u64,
    end: u64,
    busy: u64,
    units: u64,
    /// The pass from the start of the program to the frame loop's first poll.
    first: bool,
}

/// One filesystem call the shim charged.
#[derive(Debug)]
struct Op {
    t: u64,
    frame_thread: bool,
    label: String,
    op: String,
    units: u64,
    frames: Vec<u64>,
}

#[derive(Debug, Default)]
struct Log {
    marks: Vec<(u64, String)>,
    passes: Vec<Pass>,
    ops: Vec<Op>,
}

/// Parse the shim's log. A line that does not parse is skipped: the shim writes
/// whole lines, but a process killed mid-write can leave one torn.
fn parse_log(text: &str) -> Log {
    let mut log = Log::default();
    let mut next_is_first = false;
    for line in text.lines() {
        let mut words = line.split(' ');
        match words.next() {
            Some("MARK") => {
                let Some(t) = words.next().and_then(|w| w.parse().ok()) else {
                    continue;
                };
                let name = words.collect::<Vec<_>>().join(" ");
                log.marks.push((t, name));
            }
            Some("ITER") => {
                let numbers: Vec<u64> = words
                    .by_ref()
                    .take(5)
                    .filter_map(|w| w.parse().ok())
                    .collect();
                // The shim's first pass ends at the standard library's start-up
                // poll of the standard descriptors. The pass after it runs to
                // the frame loop's first poll.
                if words.next() == Some("startup") {
                    next_is_first = true;
                } else if let [start, end, busy, units, _ops] = numbers[..] {
                    log.passes.push(Pass {
                        start,
                        end,
                        busy,
                        units,
                        first: std::mem::take(&mut next_is_first),
                    });
                }
            }
            Some("OP") => {
                let (head, frames) = line.split_once(" |").unwrap_or((line, ""));
                let fields: Vec<&str> = head.splitn(8, ' ').collect();
                let (Some(t), Some(units)) = (
                    fields.get(1).and_then(|w| w.parse().ok()),
                    fields.get(5).and_then(|w| w.parse().ok()),
                ) else {
                    continue;
                };
                log.ops.push(Op {
                    t,
                    frame_thread: fields.get(2) == Some(&"M"),
                    label: fields.get(3).unwrap_or(&"?").to_string(),
                    op: fields.get(4).unwrap_or(&"?").to_string(),
                    units,
                    frames: frames
                        .split_whitespace()
                        .filter_map(|f| u64::from_str_radix(f, 16).ok())
                        .collect(),
                });
            }
            _ => {}
        }
    }
    log
}

/// What one row of the report covers: a step's passes after the loop's first, or
/// the first pass of a launch on its own.
#[derive(Debug, Default)]
struct Row {
    name: String,
    passes: usize,
    /// Units the rule counts, and units charged to labels outside it.
    units: u64,
    outside: u64,
    worst_units: u64,
    worst_busy: u64,
    /// The longest of the row's passes, whatever it counted.
    longest: u64,
    /// Units by label and call kind, and by call site, largest first.
    kinds: Vec<(String, u64)>,
    sites: Vec<(String, u64)>,
}

/// Function name and file:line for a code address, from the debug binary.
type Symbols = HashMap<u64, (String, String)>;

/// Sum each step's frame-thread passes into rows, in the order the steps ran.
fn summarize(log: &Log, symbols: &Symbols) -> Vec<Row> {
    #[derive(Default)]
    struct Tally {
        row: Row,
        kinds: HashMap<String, u64>,
        sites: HashMap<String, u64>,
    }
    let mut tallies: Vec<Tally> = Vec::new();
    for (_, name) in &log.marks {
        if !tallies.iter().any(|t| t.row.name == *name) {
            tallies.push(Tally {
                row: Row {
                    name: name.clone(),
                    ..Row::default()
                },
                ..Tally::default()
            });
        }
    }
    for pass in &log.passes {
        let step = log
            .marks
            .iter()
            .rev()
            .find(|(t, _)| *t <= pass.start)
            .map_or("before the first step", |(_, name)| name.as_str());
        // A step's longest pass counts every pass, the ones too short and too
        // idle to report included.
        if !pass.first
            && let Some(tally) = tallies.iter_mut().find(|t| t.row.name == step)
        {
            tally.row.longest = tally.row.longest.max(pass.busy);
        }
        if pass.units == 0 && pass.busy < SLOW_PASS_NS {
            continue;
        }
        let name = if pass.first {
            format!("{step}: first pass")
        } else {
            step.to_string()
        };
        let i = match tallies.iter().position(|t| t.row.name == name) {
            Some(i) => i,
            None => {
                // A first pass's row goes ahead of its step's row.
                let at = tallies
                    .iter()
                    .position(|t| t.row.name == step)
                    .unwrap_or(tallies.len());
                let row = Row {
                    name,
                    ..Row::default()
                };
                tallies.insert(
                    at,
                    Tally {
                        row,
                        ..Tally::default()
                    },
                );
                at
            }
        };
        let tally = &mut tallies[i];
        let inside = log
            .ops
            .iter()
            .filter(|op| op.frame_thread && pass.start <= op.t && op.t <= pass.end);
        let mut units = 0;
        for op in inside {
            if OUTSIDE_THE_RULE.contains(&op.label.as_str()) {
                tally.row.outside += op.units;
            } else {
                units += op.units;
            }
            *tally
                .kinds
                .entry(format!("{}:{}", op.label, op.op))
                .or_default() += op.units;
            *tally.sites.entry(site(op, symbols)).or_default() += op.units;
        }
        tally.row.passes += 1;
        tally.row.units += units;
        tally.row.longest = tally.row.longest.max(pass.busy);
        if (units, pass.busy) > (tally.row.worst_units, tally.row.worst_busy) {
            tally.row.worst_units = units;
            tally.row.worst_busy = pass.busy;
        }
    }
    let largest = |map: HashMap<String, u64>| {
        let mut list: Vec<(String, u64)> = map.into_iter().collect();
        list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        list
    };
    tallies
        .into_iter()
        .map(|t| Row {
            kinds: largest(t.kinds),
            sites: largest(t.sites),
            ..t.row
        })
        .collect()
}

/// The first four editor frames of a call's backtrace, innermost first.
fn site(op: &Op, symbols: &Symbols) -> String {
    let mut chain: Vec<String> = Vec::new();
    for frame in &op.frames {
        let Some((function, place)) = symbols.get(frame) else {
            continue;
        };
        if !function.contains("bnknotes::")
            || function.starts_with("std::")
            || function.starts_with("core::")
            || function.starts_with("alloc::")
        {
            continue;
        }
        let entry = format!(
            "{} ({})",
            function.replace("bnknotes::", ""),
            place.split(' ').next().unwrap_or(place)
        );
        if chain.last() != Some(&entry) {
            chain.push(entry);
        }
        if chain.len() == 4 {
            break;
        }
    }
    if chain.is_empty() {
        "?".to_string()
    } else {
        chain.join(" <- ")
    }
}

/// Symbolize the frame-thread calls' frames with addr2line against binary.
fn symbolize(log: &Log, binary: &Path) -> Result<Symbols> {
    let mut addresses: Vec<u64> = log
        .ops
        .iter()
        .filter(|op| op.frame_thread)
        .flat_map(|op| op.frames.iter().copied())
        .collect();
    addresses.sort_unstable();
    addresses.dedup();
    let mut symbols = Symbols::new();
    for chunk in addresses.chunks(2000) {
        let out = std::process::Command::new("addr2line")
            .args(["-f", "-C", "-e"])
            .arg(binary)
            .args(chunk.iter().map(|a| format!("0x{a:x}")))
            .output()
            .map_err(|e| Error::msg(format!("run addr2line: {e}")))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let mut lines = text.lines();
        for address in chunk {
            let (Some(function), Some(place)) = (lines.next(), lines.next()) else {
                break;
            };
            let place = place.rsplit_once("/src/").map_or(place, |(_, p)| p);
            symbols.insert(*address, (function.to_string(), place.to_string()));
        }
    }
    Ok(symbols)
}

/// The report's text: per row, its passes, units, the stall the worst pass would
/// be at each latency, and the call kinds and sites that spent the units.
fn render(rows: &[Row], latencies_ms: &[f64]) -> String {
    let mut out = String::new();
    let models: Vec<String> = latencies_ms.iter().map(|l| format!("{l} ms")).collect();
    let _ = writeln!(
        out,
        "units are storage round trips on the frame thread; stalls at {} a unit; \
         labels outside the rule: {}\n",
        models.join(", "),
        OUTSIDE_THE_RULE.join(", ")
    );
    for row in rows {
        if row.passes == 0 {
            let _ = writeln!(out, "== {}: no frame-thread filesystem work\n", row.name);
            continue;
        }
        let busy_ms = row.worst_busy as f64 / 1e6;
        let stalls: Vec<String> = latencies_ms
            .iter()
            .map(|l| {
                format!(
                    "{:.2} s at {l} ms",
                    (busy_ms + row.worst_units as f64 * l) / 1000.0
                )
            })
            .collect();
        let outside = if row.outside > 0 {
            format!(" (and {} outside the rule)", row.outside)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "== {}: {} pass(es), {} units{outside}; worst pass {} units, {busy_ms:.0} ms, stalls {}",
            row.name,
            row.passes,
            row.units,
            row.worst_units,
            stalls.join(", ")
        );
        let kinds: Vec<String> = row
            .kinds
            .iter()
            .take(8)
            .map(|(k, v)| format!("{k} {v}"))
            .collect();
        if !kinds.is_empty() {
            let _ = writeln!(out, "   by kind: {}", kinds.join(", "));
        }
        for (site, units) in row.sites.iter().take(6) {
            let _ = writeln!(out, "   {units:7}  {site}");
        }
        let _ = writeln!(out);
    }
    out
}

/// Parse expect.txt: one row per line, the allowed units, a tab, the row's name.
fn parse_expect(text: &str) -> std::result::Result<Vec<(String, u64)>, String> {
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (units, name) = line
            .split_once('\t')
            .ok_or_else(|| format!("expect line {}: no tab", i + 1))?;
        let units = units
            .trim()
            .parse()
            .map_err(|_| format!("expect line {}: {units:?} is not a number", i + 1))?;
        rows.push((name.to_string(), units));
    }
    Ok(rows)
}

/// Compare the measured rows with the allowed units. Every expected row must have
/// run and stay within its units, and every row that spent units must be expected.
/// A launch always has a first pass, so an expected one with no row did not run.
fn check_expect(rows: &[Row], expect: &[(String, u64)]) -> (String, bool) {
    let mut out = String::new();
    let mut ok = true;
    let _ = writeln!(out, "{:>9} {:>9}  step", "allowed", "measured");
    for (name, allowed) in expect {
        let row = rows.iter().find(|r| &r.name == name);
        let ran = row.is_some();
        let measured = row.map_or(0, |r| r.units);
        let verdict = if !ran {
            ok = false;
            "  MISSING: the step did not run"
        } else if measured > *allowed {
            ok = false;
            "  OVER"
        } else if measured < *allowed {
            "  under"
        } else {
            ""
        };
        let _ = writeln!(out, "{allowed:>9} {measured:>9}  {name}{verdict}");
    }
    for row in rows {
        if row.units > 0 && !expect.iter().any(|(name, _)| *name == row.name) {
            ok = false;
            let _ = writeln!(
                out,
                "{:>9} {:>9}  {}  NOT EXPECTED",
                "-", row.units, row.name
            );
        }
    }
    (out, ok)
}

/// Compare each step's longest pass with the same step in a run without added
/// latency: within 10% or 5 ms, whichever is larger. A launch's first pass is
/// shown and not compared.
fn check_against(rows: &[Row], baseline: &[Row]) -> (String, bool) {
    let mut out = String::new();
    let mut ok = true;
    let _ = writeln!(out, "{:>9} {:>9}  step (longest pass, ms)", "count", "real");
    for row in rows {
        let base = baseline
            .iter()
            .find(|b| b.name == row.name)
            .map_or(0, |b| b.longest);
        let limit = (base + base / 10).max(base + 5_000_000);
        let verdict = if row.name.ends_with(": first pass") {
            "  (not compared)"
        } else if row.longest > limit {
            ok = false;
            "  OVER"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "{:>9.1} {:>9.1}  {}{verdict}",
            base as f64 / 1e6,
            row.longest as f64 / 1e6,
            row.name
        );
    }
    (out, ok)
}

fn read_log(path: &str) -> Result<Log> {
    let bytes = std::fs::read(path).map_err(|e| Error::msg(format!("read {path}: {e}")))?;
    Ok(parse_log(&String::from_utf8_lossy(&bytes)))
}

/// --slowio-report LOG [--expect FILE] [--against COUNT_LOG]: print the report,
/// then the comparison asked for, failing when a step exceeds it.
pub(crate) fn run_report(args: &[String]) -> Result<()> {
    let after = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
    };
    let path = after("--slowio-report")
        .ok_or_else(|| Error::msg("usage: --slowio-report LOG [--expect FILE] [--against LOG]"))?;
    let log = read_log(path)?;
    let symbols = symbolize(&log, &std::env::current_exe()?)?;
    let rows = summarize(&log, &symbols);
    print!("{}", render(&rows, &[10.0, 50.0]));
    let mut background: HashMap<String, u64> = HashMap::new();
    for op in log.ops.iter().filter(|op| !op.frame_thread) {
        *background
            .entry(format!("{}:{}", op.label, op.op))
            .or_default() += op.units;
    }
    if !background.is_empty() {
        let mut list: Vec<_> = background.into_iter().collect();
        list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let list: Vec<String> = list.iter().map(|(k, v)| format!("{k} {v}")).collect();
        println!("other threads (not stalls): {}\n", list.join(", "));
    }
    let mut ok = true;
    if let Some(file) = after("--expect") {
        let text =
            std::fs::read_to_string(file).map_err(|e| Error::msg(format!("read {file}: {e}")))?;
        let expect = parse_expect(&text).map_err(Error::msg)?;
        let (table, passed) = check_expect(&rows, &expect);
        print!("{table}");
        ok &= passed;
    }
    if let Some(baseline) = after("--against") {
        let baseline = summarize(&read_log(baseline)?, &Symbols::new());
        let (table, passed) = check_against(&rows, &baseline);
        print!("{table}");
        ok &= passed;
    }
    if ok {
        Ok(())
    } else {
        Err(Error::msg("the slow-I/O run exceeded its expectation"))
    }
}

/// --slowio-vault DIR [--small]: write the harness's large vault, or its small one.
pub(crate) fn run_vault(args: &[String]) -> Result<()> {
    let dir = args
        .iter()
        .position(|a| a == "--slowio-vault")
        .and_then(|i| args.get(i + 1))
        .ok_or_else(|| Error::msg("usage: --slowio-vault DIR [--small]"))?;
    if args.iter().any(|a| a == "--small") {
        crate::dev::corpus::write_small_vault(Path::new(dir))?;
    } else {
        let notes = crate::dev::corpus::write_slow_vault(Path::new(dir))?;
        println!("{notes} notes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::dev::slowio::*;

    const LOG: &str = "\
MARK 1000 launch
START 1050 4242 lat_us=0
ITER 1050 1060 10 0 0 startup
OP 1100 M vault opendir 8 -1 /v/Notes | 10 20
OP 1120 M config open 1 -1 /c/config | 20
OP 1130 M fonts open 3 -1 /usr/share/fonts/a.ttf | 20
OP 1150 B vault opendir 1 -1 /v/Other | 30
ITER 1060 2000 1100000 12 3
OP 2500 M config open 1 -1 /c/state | 40
ITER 2400 2600 200 1 1
MARK 3000 tree: open Notes
ITER 3100 3200 100 0 0
OP 3350 M vault opendir 1 -1 /v/Notes | 10
OP 3360 M vault read 4 7 - | 50
ITER 3300 3400 60000000 5 2
OP 3550 M vault stat 2 -1 /v/a | 60
ITER 3500 3600 3000 2 1
OP 3700 M vault stat 7 -1 /v/outside-any-pass |
MARK 4000 close
";

    #[test]
    fn a_report_sums_each_steps_frame_thread_units() {
        let log = parse_log(LOG);
        let rows = summarize(&log, &Symbols::new());
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            ["launch: first pass", "launch", "tree: open Notes", "close"]
        );
        let row = |name: &str| rows.iter().find(|r| r.name == name).unwrap();

        // The first pass is a row of its own; the pass after it is the step's. Font
        // reads are shown apart and not counted.
        assert_eq!(row("launch: first pass").units, 9);
        assert_eq!(row("launch: first pass").outside, 3);
        assert_eq!(row("launch: first pass").worst_busy, 1_100_000);
        assert_eq!(row("launch").units, 1);
        assert_eq!(row("launch").passes, 1);

        // An idle pass is skipped, two passes with work add up, and the worst pass
        // is the one with the most units.
        let tree = row("tree: open Notes");
        assert_eq!(tree.passes, 2);
        assert_eq!(tree.units, 7);
        assert_eq!(tree.worst_units, 5);
        assert_eq!(tree.worst_busy, 60_000_000);
        let kinds: Vec<(&str, u64)> = tree.kinds.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        assert_eq!(
            kinds,
            [("vault:read", 4), ("vault:stat", 2), ("vault:opendir", 1)]
        );

        // A step with no work has a row with nothing in it, and calls from other
        // threads or outside every pass are not charged to a step.
        assert_eq!(row("close").passes, 0);
        let charged: u64 = rows.iter().map(|r| r.units).sum();
        assert_eq!(charged, 9 + 1 + 7);

        let (table, ok) = check_expect(
            &rows,
            &[
                ("launch: first pass".to_string(), 9),
                ("launch".to_string(), 1),
                ("tree: open Notes".to_string(), 6),
                ("close".to_string(), 0),
            ],
        );
        assert!(!ok, "{table}");
        assert!(table.contains("tree: open Notes  OVER"), "{table}");
        let (table, ok) = check_expect(
            &rows,
            &[
                ("launch: first pass".to_string(), 9),
                ("launch".to_string(), 1),
                ("tree: open Notes".to_string(), 7),
                ("close".to_string(), 0),
                ("never ran".to_string(), 0),
            ],
        );
        assert!(!ok);
        assert!(table.contains("never ran  MISSING"), "{table}");
        // A step that ran with no first pass in the log was not measured.
        let (table, ok) = check_expect(
            &rows,
            &[
                ("launch: first pass".to_string(), 9),
                ("launch".to_string(), 1),
                ("tree: open Notes".to_string(), 7),
                ("close: first pass".to_string(), 4),
                ("close".to_string(), 0),
            ],
        );
        assert!(!ok);
        assert!(table.contains("close: first pass  MISSING"), "{table}");
    }

    #[test]
    fn the_run_with_latency_is_held_to_each_steps_longest_pass() {
        let count = summarize(&parse_log(LOG), &Symbols::new());
        let row = |name: &str| count.iter().find(|r| r.name == name).unwrap();
        assert_eq!(row("tree: open Notes").longest, 60_000_000);
        assert_eq!(row("launch").longest, 200);
        // With latency the launch's first pass sleeps for the calls it may make,
        // and nothing else is slower: the run passes.
        let slept = LOG.replace(
            "ITER 1060 2000 1100000 12 3",
            "ITER 1060 2000 700000000 12 3",
        );
        let real = summarize(&parse_log(&slept), &Symbols::new());
        let (table, ok) = check_against(&real, &count);
        assert!(ok, "{table}");
        assert!(
            table.contains("launch: first pass  (not compared)"),
            "{table}"
        );
        // A pass that makes no counted call and stalls is its step's longest: 40 ms
        // in a step whose other pass counted a call, and 90 ms beside a pass that
        // counted more.
        let stalled = slept
            .replace("MARK 3000", "ITER 2700 2800 40000000 0 0\nMARK 3000")
            .replace("ITER 3100 3200 100 0 0", "ITER 3100 3200 90000000 0 0");
        let real = summarize(&parse_log(&stalled), &Symbols::new());
        let (table, ok) = check_against(&real, &count);
        assert!(!ok, "{table}");
        assert!(table.contains("  launch  OVER"), "{table}");
        assert!(table.contains("  tree: open Notes  OVER"), "{table}");
    }

    #[test]
    fn steps_parse_or_name_the_bad_one() {
        let args = |line: &str| -> Vec<String> { line.split(' ').map(str::to_string).collect() };
        assert_eq!(
            parse_steps(&args(
                "move 640 400 click 100 81 mclick 5 6 press 1 2 release 3 4 shift left ctrl s tap esc quiet sleep 250"
            ))
            .unwrap(),
            [
                Step::Move(640, 400),
                Step::Click(100, 81),
                Step::MiddleClick(5, 6),
                Step::Press(1, 2),
                Step::Release(3, 4),
                Step::Shift(105),
                Step::Ctrl(31),
                Step::Tap(1),
                Step::Quiet,
                Step::Sleep(250),
            ]
        );
        assert_eq!(
            parse_steps(&["type".to_string(), "Hi".to_string()]).unwrap(),
            [Step::Type(vec![(35, true), (23, false)])]
        );

        let error = |line: &str| parse_steps(&args(line)).unwrap_err();
        assert!(error("move 1 2 clik 3 4").contains("\"clik\""));
        assert!(error("click 10").contains("\"click\""));
        assert!(error("click ten 10").contains("\"ten\""));
        assert!(error("tap hyper").contains("\"hyper\""));
        let bad = parse_steps(&["type".to_string(), "a~b".to_string()]).unwrap_err();
        assert!(bad.contains("'~'"), "{bad}");
    }
}
