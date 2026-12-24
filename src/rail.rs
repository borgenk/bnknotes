//! The vault rail's motion. The active vault's chip is larger than the others, and a
//! switch eases the chip left and the chip entered between the two sizes.

use std::time::{Duration, Instant};

use crate::config::Vault;
use crate::platform::scroll::{RETRY, STEP_CAP, approach};

/// How long a chip takes from one size to the other.
const GROW: Duration = Duration::from_millis(140);

/// The clock the chips' growth runs on. How far each has grown is kept on its vault,
/// so it stays with the chip through a reorder, and a switch made while another is
/// still easing carries on from the sizes shown.
#[derive(Default)]
pub struct ChipMotion {
    last_tick: Option<Instant>,
    animating: bool,
}

impl ChipMotion {
    /// Carry every chip a frame toward its size: grown for the active vault, at rest
    /// for the others. The first tick puts them there at once, so a window opens
    /// settled.
    pub fn tick(&mut self, vaults: &mut [Vault], active: Option<usize>, now: Instant) {
        let dt = match self.last_tick {
            None => GROW,
            Some(at) if self.animating => now.saturating_duration_since(at).min(STEP_CAP),
            // The frame that finds a new active vault starts the clock.
            Some(_) => Duration::ZERO,
        };
        self.last_tick = Some(now);
        self.animating = false;
        for (i, vault) in vaults.iter_mut().enumerate() {
            let target = if active == Some(i) { 1.0 } else { 0.0 };
            vault.grown = approach(vault.grown, target, dt, GROW);
            self.animating |= vault.grown != target;
        }
    }

    /// Whether a chip is between sizes, so the next compositor frame should carry it
    /// further.
    pub fn animating(&self) -> bool {
        self.animating
    }

    /// When the loop should next tick the chips, `None` when they are settled.
    pub fn retry_at(&self) -> Option<Instant> {
        self.last_tick
            .filter(|_| self.animating)
            .map(|at| at + RETRY)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::rail::*;

    const FRAME: Duration = Duration::from_millis(16);

    fn grown(vaults: &[Vault]) -> Vec<f32> {
        vaults.iter().map(|v| v.grown).collect()
    }

    /// Three vaults settled on the first, and the instant they settled at.
    fn settled() -> (ChipMotion, Vec<Vault>, Instant) {
        let paths = ["/home/user/a", "/home/user/b", "/home/user/c"];
        let mut vaults = crate::config::vaults(paths.iter().map(PathBuf::from));
        let mut motion = ChipMotion::default();
        let now = Instant::now();
        motion.tick(&mut vaults, Some(0), now);
        (motion, vaults, now)
    }

    #[test]
    fn a_window_opens_with_its_chips_settled() {
        let (motion, vaults, _) = settled();
        assert_eq!(grown(&vaults), [1.0, 0.0, 0.0]);
        assert!(!motion.animating());
        assert_eq!(motion.retry_at(), None, "a settled rail wakes nothing");
    }

    #[test]
    fn a_switch_eases_both_chips_and_then_rests() {
        let (mut motion, mut vaults, start) = settled();
        // An hour idle is no part of the switch: its first frame shows the old sizes.
        let mut now = start + Duration::from_secs(3600);
        motion.tick(&mut vaults, Some(1), now);
        assert_eq!(grown(&vaults), [1.0, 0.0, 0.0]);
        assert_eq!(motion.retry_at(), Some(now + RETRY));

        let mut frames = 0;
        while motion.animating() {
            let before = grown(&vaults);
            now += FRAME;
            motion.tick(&mut vaults, Some(1), now);
            let after = grown(&vaults);
            assert!(after[0] < before[0] && after[1] > before[1]);
            assert_eq!(after[2], 0.0, "a chip with no part in the switch stays");
            frames += 1;
            assert!(frames < 60, "the switch ends");
        }
        assert_eq!(grown(&vaults), [0.0, 1.0, 0.0]);
        assert!(frames > 4, "it is seen on the way, not only at its ends");
        assert_eq!(motion.retry_at(), None);
    }

    #[test]
    fn a_switch_and_a_reorder_mid_way_carry_on_from_the_sizes_shown() {
        let (mut motion, mut vaults, mut now) = settled();
        for _ in 0..4 {
            motion.tick(&mut vaults, Some(1), now);
            now += FRAME;
        }
        let shown = grown(&vaults);
        assert!(shown[0] < 1.0 && shown[1] > 0.0);

        // Back to the first vault, dragged to the end of the rail meanwhile.
        vaults.rotate_left(1);
        motion.tick(&mut vaults, Some(2), now);
        let step = FRAME.as_secs_f32() / GROW.as_secs_f32();
        for (after, before) in grown(&vaults).iter().zip([shown[1], shown[2], shown[0]]) {
            assert!((after - before).abs() <= step + 1e-6, "no chip jumps");
        }
        assert!(vaults[2].grown > shown[0], "the first vault grows back");
        assert!(vaults[0].grown < shown[1], "the second shrinks again");
    }
}
