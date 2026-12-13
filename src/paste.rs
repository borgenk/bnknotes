//! A clipboard paste received from another program, read from the frame thread's
//! poll loop without waiting on the sender, and the keyboard input held behind it so
//! keys typed after the paste land after the pasted text.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::time::{Duration, Instant};

use crate::platform::ffi;
use crate::platform::wire::{Message, Reader};
use crate::platform::xkb::Xkb;

/// How much a paste may bring and how long its sender may take. The sender is
/// another program, which chooses the size and the pace.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub max_bytes: usize,
    /// How long the sender may go without sending more.
    pub idle: Duration,
    /// How long the whole paste may take.
    pub total: Duration,
}

impl Limits {
    /// The size is the ceiling a note opens at, since a paste lands in the same
    /// rope (and, for a picture, the same vault) a file would.
    pub(crate) const CLIPBOARD: Limits = Limits {
        max_bytes: 64 * 1024 * 1024,
        idle: Duration::from_secs(3),
        total: Duration::from_secs(30),
    };
}

/// Bytes read in one pass of the loop at most, so a fast sender of a large paste
/// leaves the loop time to paint between passes.
const PASS_BYTES: usize = 1 << 20;

/// One read's size: a pipe's default buffer.
const CHUNK: usize = 64 * 1024;

/// Most keyboard events held behind a paste.
pub(crate) const MAX_HELD: usize = 256;

/// The read end of a paste's pipe and what has come through it.
pub(crate) struct Receive {
    fd: OwnedFd,
    buf: Vec<u8>,
    limits: Limits,
    started: Instant,
    /// When bytes last arrived, or the start.
    last: Instant,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Progress {
    Waiting,
    Done(Vec<u8>),
    /// The paste is given up; the message says why.
    Failed(String),
}

impl Receive {
    /// Receive from fd, the read end of the pipe whose write end went to the sender.
    pub fn new(fd: OwnedFd, limits: Limits, now: Instant) -> crate::platform::error::Result<Self> {
        ffi::set_nonblocking(fd.as_raw_fd())?;
        Ok(Self {
            fd,
            buf: Vec::new(),
            limits,
            started: now,
            last: now,
        })
    }

    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// When the paste is given up unless more arrives.
    pub fn deadline(&self) -> Instant {
        (self.last + self.limits.idle).min(self.started + self.limits.total)
    }

    /// Read what the pipe holds now, and say whether the paste is whole.
    pub fn read(&mut self, now: Instant) -> Progress {
        let mut passed = 0;
        while passed < PASS_BYTES {
            let start = self.buf.len();
            // One byte past the cap is room enough to tell a paste over it.
            let room = (self.limits.max_bytes + 1).saturating_sub(start).min(CHUNK);
            self.reserve(start + room);
            self.buf.resize(start + room, 0);
            let read = ffi::read_once(self.fd(), self.buf.get_mut(start..).unwrap_or_default());
            match read {
                Ok(Some(0)) => {
                    self.buf.truncate(start);
                    return Progress::Done(std::mem::take(&mut self.buf));
                }
                Ok(Some(n)) => {
                    self.buf.truncate(start + n);
                    self.last = now;
                    passed += n;
                    if self.buf.len() > self.limits.max_bytes {
                        return Progress::Failed(format!(
                            "the clipboard holds more than {} bytes",
                            self.limits.max_bytes
                        ));
                    }
                }
                Ok(None) => {
                    self.buf.truncate(start);
                    break;
                }
                Err(e) => return Progress::Failed(e.to_string()),
            }
        }
        if now >= self.started + self.limits.total {
            Progress::Failed(format!(
                "the clipboard's owner took longer than {} s",
                self.limits.total.as_secs()
            ))
        } else if now >= self.last + self.limits.idle {
            Progress::Failed(format!(
                "the clipboard's owner sent nothing for {} s",
                self.limits.idle.as_secs()
            ))
        } else {
            Progress::Waiting
        }
    }

    /// Grow the buffer to hold len bytes, doubling, never past one byte over the cap.
    fn reserve(&mut self, len: usize) {
        if len <= self.buf.capacity() {
            return;
        }
        let target = (self.buf.capacity() * 2)
            .max(len)
            .min(self.limits.max_bytes + 1);
        self.buf
            .reserve_exact(target.saturating_sub(self.buf.len()));
    }
}

/// Where keyboard input goes while a paste is received.
pub(crate) enum Hold {
    /// Held behind the paste.
    Held,
    /// No paste is being received: handle it now.
    Now(Message),
    /// The hold is full, so the paste is given up: handle what is held, then this.
    Full(Message),
}

/// The paste being received, the target it lands in, and the keyboard events held
/// behind it. One paste is received at a time.
pub(crate) struct Desk<T> {
    receiving: Option<(Receive, T)>,
    held: VecDeque<Message>,
}

impl<T> Default for Desk<T> {
    fn default() -> Self {
        Self {
            receiving: None,
            held: VecDeque::new(),
        }
    }
}

impl<T> Desk<T> {
    pub fn is_receiving(&self) -> bool {
        self.receiving.is_some()
    }

    /// Start receiving for target. Handing back the target means a paste is
    /// already being received.
    pub fn begin(&mut self, receive: Receive, target: T) -> Result<(), T> {
        if self.receiving.is_some() {
            return Err(target);
        }
        self.receiving = Some((receive, target));
        Ok(())
    }

    /// The pipe the poll loop waits on, while a paste is received.
    pub fn fd(&self) -> Option<RawFd> {
        self.receiving.as_ref().map(|(receive, _)| receive.fd())
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.receiving
            .as_ref()
            .map(|(receive, _)| receive.deadline())
    }

    /// Read what has arrived. A paste that is whole or given up comes back with its
    /// target, and the held events come out of next_held after it.
    pub fn read(&mut self, now: Instant) -> Option<(T, Result<Vec<u8>, String>)> {
        let (receive, _) = self.receiving.as_mut()?;
        let result = match receive.read(now) {
            Progress::Waiting => return None,
            Progress::Done(bytes) => Ok(bytes),
            Progress::Failed(why) => Err(why),
        };
        self.receiving.take().map(|(_, target)| (target, result))
    }

    /// Take a keyboard event: held while a paste is received.
    pub fn hold(&mut self, event: Message) -> Hold {
        if self.receiving.is_none() {
            return Hold::Now(event);
        }
        if self.held.len() >= MAX_HELD {
            self.receiving = None;
            return Hold::Full(event);
        }
        self.held.push_back(event);
        Hold::Held
    }

    /// The next held event to handle, in the order they came, with the keyboard
    /// state at the modifiers it was typed with. None while a paste is received, so
    /// an event that begins a paste keeps the rest held behind it.
    pub fn next_held(&mut self, modifiers: &mut ModifierState, xkb: &Xkb) -> Option<Message> {
        let next = match self.receiving {
            Some(_) => None,
            None => self.held.pop_front(),
        };
        match next {
            Some(_) => modifiers.rewind(xkb),
            None => modifiers.resume(self.receiving.is_some(), xkb),
        }
        next
    }
}

/// The modifiers and the layout a wl_keyboard modifiers event carries.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Modifiers {
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
}

impl Modifiers {
    /// Read them from a modifiers event whose serial is already read.
    pub fn read(r: &mut Reader) -> crate::platform::error::Result<Modifiers> {
        Ok(Modifiers {
            depressed: r.u32()?,
            latched: r.u32()?,
            locked: r.u32()?,
            group: r.u32()?,
        })
    }

    fn apply(self, xkb: &Xkb) {
        xkb.update_modifiers(self.depressed, self.latched, self.locked, self.group);
    }
}

/// The modifiers the keyboard state reads around a paste. A key reads the
/// modifiers it was typed with: a change that comes while keys are held behind
/// a paste reaches the pointer at once and the held keys in its turn.
#[derive(Debug, Default)]
pub(crate) struct ModifierState {
    /// As of the last modifiers event handled in its turn.
    typed: Modifiers,
    /// The latest change that came ahead of its turn, while it is still ahead.
    now: Option<Modifiers>,
}

impl ModifierState {
    /// A modifiers event handled in its turn: the keys after it read these.
    pub fn in_turn(&mut self, modifiers: Modifiers, xkb: &Xkb) {
        self.typed = modifiers;
        modifiers.apply(xkb);
    }

    /// A modifiers event that came while keys are held behind a paste. The
    /// keyboard state takes it at once for the pointer, and the event waits its
    /// turn with the keys.
    pub fn ahead(&mut self, modifiers: Modifiers, xkb: &Xkb) {
        self.now = Some(modifiers);
        modifiers.apply(xkb);
    }

    /// A held event is about to be handled: the keyboard state is at the modifiers
    /// handled in turn so far, which a change ahead of them had replaced.
    fn rewind(&self, xkb: &Xkb) {
        if self.now.is_some() {
            self.typed.apply(xkb);
        }
    }

    /// No held event is handled next. With the rest held behind another paste,
    /// the keyboard state reads the keys held down now again. With none left,
    /// every change has had its turn.
    fn resume(&mut self, held: bool, xkb: &Xkb) {
        match (held, self.now) {
            (true, Some(now)) => now.apply(xkb),
            (true, None) => {}
            (false, _) => self.now = None,
        }
    }

    /// The keyboard left the window in its turn: no modifier is held down, and a
    /// half-typed compose sequence is dropped.
    pub fn left(&mut self, xkb: &Xkb) {
        self.typed = Modifiers::default();
        xkb.reset_held_state();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use crate::keymap::{self, KeyAction};
    use crate::paste::*;
    use crate::platform::ffi::PollSet;
    use crate::platform::protocol::wl_keyboard;

    const SMALL: Limits = Limits {
        max_bytes: 1000,
        idle: Duration::from_secs(3),
        total: Duration::from_secs(30),
    };

    fn pipe(limits: Limits, now: Instant) -> (Receive, std::fs::File) {
        let (read_end, write_end) = ffi::pipe().expect("pipe");
        (
            Receive::new(read_end, limits, now).expect("receive"),
            std::fs::File::from(write_end),
        )
    }

    /// A key press or release, as the compositor sends it.
    fn key(keycode: u32, pressed: bool) -> Message {
        let body: Vec<u8> = [1, 0, keycode, u32::from(pressed)]
            .iter()
            .flat_map(|w: &u32| w.to_ne_bytes())
            .collect();
        Message::new(7, wl_keyboard::EV_KEY, &body)
    }

    /// The key and whether it is pressed, of a key event.
    fn which(event: &Message) -> (u32, bool) {
        let mut r = crate::platform::wire::Reader::new(event.body());
        let (_serial, _time) = (r.u32().unwrap(), r.u32().unwrap());
        (r.u32().unwrap(), r.u32().unwrap() == 1)
    }

    fn held(hold: Hold) -> bool {
        matches!(hold, Hold::Held)
    }

    /// The next held event, in a test where no modifier is typed.
    fn next(desk: &mut Desk<&'static str>) -> Option<Message> {
        let xkb = Xkb::new().expect("xkb context");
        desk.next_held(&mut ModifierState::default(), &xkb)
    }

    /// Real modifier masks, as a modifiers event carries them: Control is index 2.
    const CTRL: u32 = 1 << 2;
    const NONE: u32 = 0;
    const KEY_A: u32 = 30;

    /// A modifiers event with the given keys held down, as the compositor sends it.
    fn modifiers(depressed: u32) -> Message {
        let body: Vec<u8> = [2, depressed, 0, 0, 0]
            .iter()
            .flat_map(|w: &u32| w.to_ne_bytes())
            .collect();
        Message::new(7, wl_keyboard::EV_MODIFIERS, &body)
    }

    /// What a modifiers event carries, read as the window reads it.
    fn carried(event: &Message) -> Modifiers {
        let mut r = Reader::new(event.body());
        r.u32().unwrap();
        Modifiers::read(&mut r).unwrap()
    }

    /// The window's keyboard, a paste desk and the keys' actions in the order
    /// they are handled, fed events the way the window feeds them.
    struct Typing {
        xkb: Xkb,
        state: ModifierState,
        desk: Desk<&'static str>,
        acted: Vec<KeyAction>,
    }

    impl Typing {
        fn new() -> Typing {
            let mut xkb = Xkb::new().expect("xkb context");
            xkb.load_minimal_keymap()
                .expect("the minimal keymap compiles");
            Typing {
                xkb,
                state: ModifierState::default(),
                desk: Desk::default(),
                acted: Vec::new(),
            }
        }

        /// A keyboard event from the compositor.
        fn take(&mut self, event: Message) {
            if event.opcode == wl_keyboard::EV_MODIFIERS && self.desk.is_receiving() {
                self.state.ahead(carried(&event), &self.xkb);
            }
            match self.desk.hold(event) {
                Hold::Held => {}
                Hold::Now(event) => self.handle(&event),
                Hold::Full(event) => {
                    self.replay();
                    self.take(event);
                }
            }
        }

        fn handle(&mut self, event: &Message) {
            match event.opcode {
                wl_keyboard::EV_MODIFIERS => self.state.in_turn(carried(event), &self.xkb),
                wl_keyboard::EV_LEAVE => self.state.left(&self.xkb),
                _ => {
                    let (code, pressed) = which(event);
                    if pressed {
                        self.acted.push(keymap::action(&self.xkb, code));
                    }
                }
            }
        }

        /// The paste is over: handle what was held behind it. The event counted
        /// by again, when there is one, begins the paste it comes with.
        fn replay_until(&mut self, again: Option<(usize, Receive)>) {
            let mut again = again;
            let mut handled = 0;
            while let Some(event) = self.desk.next_held(&mut self.state, &self.xkb) {
                self.handle(&event);
                handled += 1;
                if again.as_ref().is_some_and(|(at, _)| *at == handled) {
                    let (_, receive) = again.take().unwrap();
                    self.desk.begin(receive, "again").expect("free");
                }
            }
        }

        fn replay(&mut self) {
            self.replay_until(None);
        }

        /// A keymap from the compositor, which is loaded at once and never held.
        fn keymap(&mut self) {
            self.xkb.load_minimal_keymap().expect("the keymap loads");
        }

        /// Begin a paste whose sender has sent nothing yet.
        fn paste(&mut self, t0: Instant) -> std::fs::File {
            let (receive, writer) = pipe(SMALL, t0);
            self.desk.begin(receive, "note").expect("free");
            writer
        }

        /// The sender finishes, and the held events are handled.
        fn land(&mut self, writer: std::fs::File, t0: Instant) {
            drop(writer);
            assert!(self.desk.read(t0).is_some(), "the paste is whole");
            self.replay();
        }
    }

    #[test]
    fn a_paste_that_arrives_in_pieces_lands_whole() {
        // Three pieces with pauses between them, past a pipe's buffer: the frame
        // side waits on the pipe with the loop's poll set and reads what is there.
        let sent: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let (receive, mut writer) = pipe(Limits::CLIPBOARD, Instant::now());
        let mut desk = Desk::default();
        desk.begin(receive, "target")
            .expect("nothing else is received");
        let pieces = sent.clone();
        let sender = std::thread::spawn(move || {
            for piece in pieces.chunks(80_000) {
                writer.write_all(piece).expect("write");
                std::thread::sleep(Duration::from_millis(30));
            }
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        let landed = loop {
            let mut poll = PollSet::new();
            let slot = poll.add(desk.fd().expect("receiving"));
            poll.wait(Some(Duration::from_secs(1))).expect("poll");
            if poll.readable(slot)
                && let Some(landed) = desk.read(Instant::now())
            {
                break landed;
            }
            assert!(Instant::now() < deadline, "the paste never landed");
        };
        sender.join().expect("the sender");
        assert_eq!(landed, ("target", Ok(sent)));
        assert!(!desk.is_receiving());
    }

    #[test]
    fn a_sender_that_stalls_is_dropped_at_the_idle_limit() {
        let t0 = Instant::now();
        let (mut receive, mut writer) = pipe(SMALL, t0);
        writer.write_all(b"part").expect("write");
        assert_eq!(receive.read(t0), Progress::Waiting);
        assert_eq!(receive.deadline(), t0 + SMALL.idle);
        let almost = t0 + SMALL.idle - Duration::from_millis(1);
        assert_eq!(receive.read(almost), Progress::Waiting);
        assert!(matches!(
            receive.read(t0 + SMALL.idle),
            Progress::Failed(why) if why.contains("sent nothing")
        ));
        // Bytes that keep coming restart the idle limit, but not the total one.
        let (mut receive, mut writer) = pipe(SMALL, t0);
        let mut now = t0;
        while now < t0 + SMALL.total - SMALL.idle {
            now += SMALL.idle / 2;
            writer.write_all(b"x").expect("write");
            assert_eq!(receive.read(now), Progress::Waiting);
        }
        assert_eq!(receive.deadline(), t0 + SMALL.total);
        writer.write_all(b"x").expect("write");
        assert!(matches!(
            receive.read(t0 + SMALL.total),
            Progress::Failed(why) if why.contains("longer than")
        ));
    }

    #[test]
    fn a_paste_over_the_cap_is_refused() {
        let t0 = Instant::now();
        let (mut receive, mut writer) = pipe(SMALL, t0);
        writer.write_all(&[b'a'; 1000]).expect("write");
        drop(writer);
        assert_eq!(receive.read(t0), Progress::Done(vec![b'a'; 1000]));
        let (mut receive, mut writer) = pipe(SMALL, t0);
        writer.write_all(&[b'a'; 1001]).expect("write");
        assert!(matches!(
            receive.read(t0),
            Progress::Failed(why) if why.contains("more than 1000 bytes")
        ));
        // Past one read's size, the buffer still grows no further than a byte over
        // the cap.
        let limits = Limits {
            max_bytes: 100_000,
            ..SMALL
        };
        let (mut receive, mut writer) = pipe(limits, t0);
        writer.write_all(&[b'a'; CHUNK]).expect("fill the pipe");
        assert_eq!(receive.read(t0), Progress::Waiting);
        writer
            .write_all(&[b'a'; 100_001 - CHUNK])
            .expect("write the rest");
        assert!(matches!(receive.read(t0), Progress::Failed(_)));
        assert!(
            receive.buf.capacity() <= 100_001,
            "the buffer stays bounded"
        );
    }

    #[test]
    fn keys_typed_after_ctrl_v_land_after_the_paste() {
        let t0 = Instant::now();
        let mut desk = Desk::default();
        assert!(matches!(desk.hold(key(30, true)), Hold::Now(e) if which(&e) == (30, true)));
        let (receive, mut writer) = pipe(SMALL, t0);
        desk.begin(receive, "note")
            .expect("nothing else is received");
        // A second paste while one is received is turned away.
        let (second, _writer) = pipe(SMALL, t0);
        assert_eq!(desk.begin(second, "other").err(), Some("other"));
        // x typed while the sender is slow waits behind the paste.
        assert!(held(desk.hold(key(45, true))));
        assert!(held(desk.hold(key(45, false))));
        assert!(
            next(&mut desk).is_none(),
            "nothing comes out before the paste"
        );
        writer.write_all(b"pasted").expect("write");
        assert_eq!(desk.read(t0), None);
        drop(writer);
        assert_eq!(desk.read(t0), Some(("note", Ok(b"pasted".to_vec()))));
        assert_eq!(next(&mut desk).map(|e| which(&e)), Some((45, true)));
        // A held event that begins another paste keeps the rest behind that one.
        let (receive, writer) = pipe(SMALL, t0);
        desk.begin(receive, "again")
            .expect("the first paste is done");
        assert!(next(&mut desk).is_none());
        drop(writer);
        assert_eq!(desk.read(t0), Some(("again", Ok(Vec::new()))));
        assert_eq!(next(&mut desk).map(|e| which(&e)), Some((45, false)));
        assert!(next(&mut desk).is_none());
        // A failed paste lets the held keys through too.
        let (receive, writer) = pipe(SMALL, t0);
        desk.begin(receive, "stalled").expect("free");
        assert!(held(desk.hold(key(46, true))));
        assert!(matches!(
            desk.read(t0 + SMALL.idle),
            Some(("stalled", Err(_)))
        ));
        drop(writer);
        assert_eq!(next(&mut desk).map(|e| which(&e)), Some((46, true)));
    }

    #[test]
    fn a_key_typed_with_ctrl_reads_ctrl_after_ctrl_is_let_go() {
        // Ctrl+V begins a paste, a is pressed with Ctrl still down, and Ctrl is
        // let go while the sender is slow.
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(CTRL));
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.take(key(KEY_A, false));
        typing.take(modifiers(NONE));
        assert!(
            !typing.xkb.ctrl_active(),
            "a click reads the keys held down now"
        );
        typing.land(writer, t0);
        assert_eq!(typing.acted, [KeyAction::SelectAll]);
        assert!(!typing.xkb.ctrl_active(), "Ctrl is up once all is handled");
        // Nothing is ahead any more, so a later paste with no change behind it
        // leaves the keyboard state as it is.
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.land(writer, t0);
        assert_eq!(typing.acted, [KeyAction::SelectAll, KeyAction::Char('a')]);
    }

    #[test]
    fn text_typed_before_ctrl_goes_down_stays_text() {
        // A paste begun with no key held, a typed behind it, then Ctrl pressed
        // while the sender is slow.
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(NONE));
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.take(modifiers(CTRL));
        typing.take(key(KEY_A, true));
        assert!(typing.xkb.ctrl_active(), "a click reads Ctrl held down");
        typing.land(writer, t0);
        assert_eq!(
            typing.acted,
            [KeyAction::Char('a'), KeyAction::SelectAll],
            "each key reads the modifiers it was typed with"
        );
        assert!(typing.xkb.ctrl_active(), "Ctrl is still down");
    }

    #[test]
    fn keys_held_behind_a_second_paste_read_their_own_modifiers() {
        // Ctrl is let go behind the first paste. The first held key begins
        // another paste, and the rest wait behind that one.
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(CTRL));
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.take(key(KEY_A, true));
        typing.take(modifiers(NONE));
        typing.take(key(KEY_A, true));
        drop(writer);
        assert!(typing.desk.read(t0).is_some());
        let (second, writer) = pipe(SMALL, t0);
        typing.replay_until(Some((1, second)));
        assert_eq!(typing.acted, [KeyAction::SelectAll]);
        assert!(
            !typing.xkb.ctrl_active(),
            "held again, a click reads the keys held down now"
        );
        // Ctrl goes down again behind the second paste.
        typing.take(modifiers(CTRL));
        typing.land(writer, t0);
        assert_eq!(
            typing.acted,
            [
                KeyAction::SelectAll,
                KeyAction::SelectAll,
                KeyAction::Char('a')
            ]
        );
        assert!(typing.xkb.ctrl_active(), "Ctrl is down once all is handled");
    }

    #[test]
    fn a_full_hold_handles_its_keys_with_the_modifiers_they_were_typed_with() {
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(CTRL));
        let _writer = typing.paste(t0);
        for _ in 0..MAX_HELD {
            typing.take(key(KEY_A, true));
        }
        // The change that finds the hold full gives the paste up. The held keys
        // are older than it, and the key after it is not.
        typing.take(modifiers(NONE));
        typing.take(key(KEY_A, true));
        assert_eq!(typing.acted.len(), MAX_HELD + 1);
        assert!(
            typing.acted[..MAX_HELD]
                .iter()
                .all(|a| *a == KeyAction::SelectAll)
        );
        assert_eq!(typing.acted[MAX_HELD], KeyAction::Char('a'));
    }

    #[test]
    fn a_key_held_after_the_keyboard_left_reads_no_modifier_from_before() {
        // Ctrl is down when the keyboard leaves behind a paste. A key after the
        // leave, with Ctrl pressed again later, reads no Ctrl.
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(CTRL));
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.take(Message::new(7, wl_keyboard::EV_LEAVE, &[]));
        typing.take(key(KEY_A, true));
        typing.take(modifiers(CTRL));
        typing.land(writer, t0);
        assert_eq!(typing.acted, [KeyAction::SelectAll, KeyAction::Char('a')]);
    }

    #[test]
    fn a_keymap_loaded_behind_a_paste_leaves_the_held_keys_their_modifiers() {
        // The keymap is loaded at once, ahead of the key typed with Ctrl, and the
        // compositor sends the modifiers again after it.
        let t0 = Instant::now();
        let mut typing = Typing::new();
        typing.take(modifiers(CTRL));
        let writer = typing.paste(t0);
        typing.take(key(KEY_A, true));
        typing.keymap();
        typing.take(modifiers(CTRL));
        typing.land(writer, t0);
        assert_eq!(typing.acted, [KeyAction::SelectAll]);
    }

    #[test]
    fn a_full_hold_gives_up_the_paste() {
        let t0 = Instant::now();
        let mut desk = Desk::default();
        let (receive, _writer) = pipe(SMALL, t0);
        desk.begin(receive, "note").expect("free");
        for _ in 0..MAX_HELD {
            assert!(held(desk.hold(key(30, true))));
        }
        assert!(matches!(desk.hold(key(31, true)), Hold::Full(e) if which(&e) == (31, true)));
        assert!(!desk.is_receiving());
        assert_eq!(std::iter::from_fn(|| next(&mut desk)).count(), MAX_HELD);
    }
}
