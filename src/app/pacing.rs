//! When the loop may draw. Frames are paced to the compositor's frame callback, and a
//! configure waiting for its ack may draw past a callback that is overdue.

use std::time::{Duration, Instant};

/// How long after the latest frame a waiting configure stops holding for the frame
/// callback. A few refreshes at any common rate, and short of the 100 ms a compositor
/// may wait for an ack before it carries on without one.
const CALLBACK_OVERDUE: Duration = Duration::from_millis(50);

/// The frame callback in flight and the configure whose ack rides the next frame.
#[derive(Default)]
pub(super) struct Pacing {
    callback: Option<FrameCallback>,
    /// The serial of the latest xdg_surface.configure not yet acked. The ack commits
    /// together with the buffer sized to it: acked on arrival, an anchored (left/top)
    /// resize edge moves a frame before its buffer lands, which reads as jitter.
    configure: Option<u32>,
}

struct FrameCallback {
    id: u32,
    /// When the latest frame was committed, by the frame that asked for this callback
    /// or by one drawn past it since.
    last_frame: Instant,
}

impl Pacing {
    /// Take a configure to ack. Only the latest serial needs an ack.
    pub(super) fn configure(&mut self, serial: u32) {
        self.configure = Some(serial);
    }

    /// The configure to ack with the commit about to be made.
    pub(super) fn take_configure(&mut self) -> Option<u32> {
        self.configure.take()
    }

    /// Whether the compositor still owes a frame callback, and so drives whatever is
    /// animating.
    pub(super) fn in_flight(&self) -> bool {
        self.callback.is_some()
    }

    /// Whether the loop may draw. A burst of changes coalesces behind the callback in
    /// flight, but a hidden window gets no callbacks, so a waiting configure draws
    /// once the callback is overdue.
    pub(super) fn may_draw(&self, now: Instant) -> bool {
        self.callback.is_none() || self.overdue_at().is_some_and(|at| at <= now)
    }

    /// When the loop should wake to draw a waiting configure. None once turn, the
    /// instant the loop judged the draw by, has reached it: that draw is done or waits
    /// for a free buffer, which wakes the loop itself.
    pub(super) fn wake_at(&self, turn: Instant) -> Option<Instant> {
        self.overdue_at().filter(|&at| at > turn)
    }

    fn overdue_at(&self) -> Option<Instant> {
        self.configure?;
        self.callback
            .as_ref()
            .map(|callback| callback.last_frame + CALLBACK_OVERDUE)
    }

    /// Count a frame drawn past the callback in flight, or return false when none is
    /// and the frame has to ask for one. The callback stays, since it answers for the
    /// next frame shown, and the next configure waits a full period from this frame.
    pub(super) fn drew_past_callback(&mut self, now: Instant) -> bool {
        let Some(callback) = &mut self.callback else {
            return false;
        };
        callback.last_frame = now;
        true
    }

    /// The frame being committed asked for callback id.
    pub(super) fn arm(&mut self, id: u32, now: Instant) {
        self.callback = Some(FrameCallback {
            id,
            last_frame: now,
        });
    }

    /// Lift the gate if id is the callback in flight, and say whether it was.
    pub(super) fn done(&mut self, id: u32) -> bool {
        self.callback
            .take_if(|callback| callback.id == id)
            .is_some()
    }
}

#[cfg(test)]
mod tests {
    use crate::app::pacing::*;

    const MS: Duration = Duration::from_millis(1);

    /// A window that drew a frame at the returned instant and waits for callback 40.
    fn waiting() -> (Pacing, Instant) {
        let mut pacing = Pacing::default();
        let drawn = Instant::now();
        assert!(!pacing.drew_past_callback(drawn), "nothing in flight yet");
        pacing.arm(40, drawn);
        (pacing, drawn)
    }

    #[test]
    fn changes_wait_for_the_frame_callback_however_late() {
        let (mut pacing, drawn) = waiting();
        let late = drawn + Duration::from_secs(60);
        assert!(!pacing.may_draw(late));
        assert_eq!(pacing.wake_at(drawn), None, "nothing to wake for");
        assert!(!pacing.done(41), "another object's event");
        assert!(!pacing.may_draw(late));
        assert!(pacing.done(40));
        assert!(pacing.may_draw(drawn) && !pacing.in_flight());
    }

    /// A hidden window's callback never comes. A configure that waited for it stayed
    /// unacked until the window was shown again.
    #[test]
    fn a_configure_does_not_wait_for_an_overdue_frame_callback() {
        let (mut pacing, drawn) = waiting();
        let overdue = drawn + CALLBACK_OVERDUE;
        pacing.configure(6);
        pacing.configure(7);
        assert!(
            !pacing.may_draw(overdue - MS),
            "a recent callback paces the configure"
        );
        assert_eq!(pacing.wake_at(overdue - MS), Some(overdue));
        assert!(pacing.may_draw(overdue));
        assert_eq!(
            pacing.wake_at(overdue),
            None,
            "a turn that could draw does not wait on the deadline again"
        );
        assert_eq!(pacing.take_configure(), Some(7), "the latest serial");
        assert!(
            !pacing.may_draw(overdue + MS),
            "with the configure acked, changes wait for the callback again"
        );
    }

    #[test]
    fn a_frame_drawn_past_the_callback_keeps_it_and_paces_the_next_configure() {
        let (mut pacing, drawn) = waiting();
        pacing.configure(7);
        let second = drawn + CALLBACK_OVERDUE;
        assert_eq!(pacing.take_configure(), Some(7));
        assert!(pacing.drew_past_callback(second), "no second callback");

        pacing.configure(8);
        assert!(!pacing.may_draw(second + MS));
        assert_eq!(
            pacing.wake_at(second + MS),
            Some(second + CALLBACK_OVERDUE),
            "a period from the frame drawn past it"
        );
        assert!(pacing.done(40), "the first callback still answers");
        assert!(pacing.may_draw(second + MS));
    }
}
