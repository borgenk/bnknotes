//! The commands the palette ran last, which it lists first.

use std::path::PathBuf;

/// How many commands are remembered.
pub(crate) const MAX_RECENT: usize = 8;

/// A palette command under a name that holds across runs. An index does not: the
/// rail can be dragged into another order between two of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// The AI action with this label, whichever provider runs it.
    Ai(String),
    /// The free-form AI prompt.
    CustomPrompt,
    /// Switching to the vault at this root.
    Vault(PathBuf),
}

/// The last commands run, newest first, each held once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecentCommands(Vec<Command>);

impl RecentCommands {
    /// Put command first, dropping the oldest one past the cap.
    pub fn used(&mut self, command: Command) {
        self.0.retain(|c| *c != command);
        self.0.insert(0, command);
        self.0.truncate(MAX_RECENT);
    }

    /// Where command sorts: its place among the recent ones, or behind them all.
    pub fn rank(&self, command: &Command) -> usize {
        self.0
            .iter()
            .position(|c| c == command)
            .unwrap_or(usize::MAX)
    }

    /// The commands, newest first.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Command> {
        self.0.iter()
    }
}

/// Collects commands given newest first, up to the cap.
impl FromIterator<Command> for RecentCommands {
    fn from_iter<I: IntoIterator<Item = Command>>(commands: I) -> Self {
        Self(commands.into_iter().take(MAX_RECENT).collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::recent::*;

    fn vault(i: usize) -> Command {
        Command::Vault(PathBuf::from(format!("/home/user/v{i}")))
    }

    #[test]
    fn a_command_used_again_moves_to_the_front_and_is_held_once() {
        let mut recent = RecentCommands::default();
        for command in [vault(0), Command::CustomPrompt, vault(1), vault(0)] {
            recent.used(command);
        }
        let held: Vec<&Command> = recent.iter().collect();
        assert_eq!(held, [&vault(0), &vault(1), &Command::CustomPrompt]);
    }

    #[test]
    fn past_the_cap_the_oldest_command_is_forgotten() {
        let mut recent = RecentCommands::default();
        for i in 0..=MAX_RECENT {
            recent.used(vault(i));
        }
        assert_eq!(recent.iter().len(), MAX_RECENT);
        assert_eq!(recent.rank(&vault(MAX_RECENT)), 0);
        assert_eq!(recent.rank(&vault(0)), usize::MAX);
    }
}
