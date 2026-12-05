//! SHAG `src/engine/core/CvarConfig.ts`.
//!
//! Cvar config files for a game: a shipped defaults file and a player's
//! autoexec, both in the console's own `name value` line format (what a tuner
//! or `cvarlist` prints), applied from game code on top of the cvars.
//!
//!  - Defaults ([`CvarConfig::defaults`]) become each cvar's *default*: the
//!    value it starts at and the one `reset` (or a tuner's Reset) returns to.
//!    Only unsaved cvars (`persist: false`) take them, so a game's defaults
//!    never write the engine's saved cvars, which other games share.
//!  - An autoexec ([`CvarConfig::exec`]) runs like the console: cvar lines
//!    set the current value, other lines run as console commands.
//!
//! Games register cvars at different times (some only when a map loads), so a
//! line whose cvar is not registered yet is held and applied by
//! [`CvarConfig::apply_pending`] once it is. With no config text, nothing
//! changes.
//!
//! What changed: `exec` takes the command registry and its context, where
//! SHAG reaches its registry singleton, and runs synchronously. Warnings go
//! to standard error, as `console.warn`.

use super::cvar::{CvarValue, with_cvars};
use crate::console::command::CommandOutput;
use crate::console::command_registry::CommandRegistry;

/// `CvarLine`: one `name value` line of a config file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CvarLine {
    pub name: String,
    /// The value as written, quotes removed (several words join with spaces).
    pub value: String,
    /// 1-based line number in its file, for warnings.
    pub line: usize,
    /// The whole line, for running it as a console command.
    pub text: String,
}

/// `parseCvarConfig`: one command per line, `//` and `#` comments, blank
/// lines skipped, `set name value` accepted for `name value`, quotes group
/// words.
#[must_use]
pub fn parse_cvar_config(text: &str) -> Vec<CvarLine> {
    let mut lines = Vec::new();
    // `text.split(/\r?\n/)`
    for (index, raw) in text.split('\n').enumerate() {
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let trimmed = shagger_shared::js::js_trim(strip_comment(raw));
        if trimmed.is_empty() {
            continue;
        }
        let mut words = split_words(trimmed);
        if words
            .first()
            .is_some_and(|w| w.to_lowercase() == "set" || w.to_lowercase() == "seta")
        {
            words.remove(0);
        }
        let Some((name, rest)) = words.split_first() else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        lines.push(CvarLine {
            name: name.to_lowercase(),
            value: rest.join(" "),
            line: index + 1,
            text: trimmed.to_owned(),
        });
    }
    lines
}

/// A line without its `//` or `#` comment (outside quotes).
fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    let bytes = line.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'"' {
            quoted = !quoted;
        } else if !quoted && (c == b'#' || (c == b'/' && bytes.get(i + 1) == Some(&b'/'))) {
            return &line[..i];
        }
    }
    line
}

/// Words split on spaces and tabs, double quotes grouping.
fn split_words(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut started = false;
    for c in line.chars() {
        if c == '"' {
            quoted = !quoted;
            started = true;
        } else if !quoted && (c == ' ' || c == '\t') {
            if started {
                words.push(std::mem::take(&mut current));
            }
            current.clear();
            started = false;
        } else {
            current.push(c);
            started = true;
        }
    }
    if started {
        words.push(current);
    }
    words
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Default,
    Value,
}

#[derive(Debug, Clone)]
struct Pending {
    line: CvarLine,
    mode: Mode,
    source: String,
}

/// `CvarConfig`: config layers applied to the cvar registry, holding lines
/// for cvars not registered yet.
#[derive(Debug, Default)]
pub struct CvarConfig {
    pending: Vec<Pending>,
}

impl CvarConfig {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `waiting`: lines still waiting for their cvar to be registered.
    #[must_use]
    pub fn waiting(&self) -> Vec<&CvarLine> {
        self.pending.iter().map(|p| &p.line).collect()
    }

    /// `defaults`: make each line's value its cvar's default (and current
    /// value). `source` names the file in warnings (SHAG's default is
    /// `"defaults"`).
    pub fn defaults(&mut self, text: &str, source: &str) {
        for line in parse_cvar_config(text) {
            if line.value.is_empty() {
                eprintln!("[CvarConfig] {source}:{}: \"{}\" has no value", line.line, line.name);
                continue;
            }
            self.queue(Pending {
                line,
                mode: Mode::Default,
                source: source.to_owned(),
            });
        }
    }

    /// `exec`: run config text like the console: a line naming a cvar sets
    /// its current value (held if the cvar is not registered yet); any other
    /// line naming a console command runs it. SHAG's default `source` is
    /// `"autoexec"`.
    pub fn exec<C>(&mut self, text: &str, source: &str, registry: &mut CommandRegistry<C>, ctx: &mut C) {
        for line in parse_cvar_config(text) {
            if !with_cvars(|c| c.exists(&line.name)) && registry.definition(&line.name).is_some() {
                let result = registry.execute_checked(&line.text, ctx);
                if !result.ok {
                    let output = match result.output {
                        CommandOutput::Text(t) | CommandOutput::Fail(t) => t,
                        CommandOutput::None | CommandOutput::Clear => "failed".to_owned(),
                    };
                    eprintln!("[CvarConfig] {source}:{}: {output}", line.line);
                }
                continue;
            }
            if line.value.is_empty() {
                continue;
            }
            self.queue(Pending {
                line,
                mode: Mode::Value,
                source: source.to_owned(),
            });
        }
    }

    /// `applyPending`: apply held lines whose cvars are registered now, in
    /// file order. Cheap when nothing is held, so it can run every frame.
    pub fn apply_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut still = Vec::new();
        for line in std::mem::take(&mut self.pending) {
            if with_cvars(|c| c.exists(&line.line.name)) {
                Self::apply_line(&line);
            } else {
                still.push(line);
            }
        }
        self.pending = still;
    }

    fn queue(&mut self, line: Pending) {
        if with_cvars(|c| c.exists(&line.line.name)) {
            Self::apply_line(&line);
        } else {
            self.pending.push(line);
        }
    }

    fn apply_line(line: &Pending) {
        let name = &line.line.name;
        let value = &line.line.value;
        let place = format!("{}:{}", line.source, line.line.line);
        with_cvars(|cvars| {
            let Some(cvar) = cvars.get_cvar(name) else { return };
            if line.mode == Mode::Default && cvar.flags.persist {
                eprintln!("[CvarConfig] {place}: {name} is a saved cvar; set it in an autoexec instead");
                return;
            }
            if !cvars.set(name, CvarValue::String(value.clone())) {
                eprintln!("[CvarConfig] {place}: could not set {name} to \"{value}\"");
                return;
            }
            // The coerced value (clamped to the cvar's range) becomes its default
            if line.mode == Mode::Default
                && let Some(cvar) = cvars.get_cvar_mut(name)
            {
                cvar.default_value = cvar.value.clone();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cvar::{CvarFlags, CvarOptions, init_cvars};

    #[test]
    fn parses_comments_quotes_and_set() {
        let lines = parse_cvar_config("// header\r\nset R_Fog 1 # on\n\nseta name \"two words\"\n  cl_x\t5 // tail\n");
        let got: Vec<_> = lines
            .iter()
            .map(|l| (l.name.as_str(), l.value.as_str(), l.line))
            .collect();
        assert_eq!(got, vec![("r_fog", "1", 2), ("name", "two words", 4), ("cl_x", "5", 5)]);
        assert_eq!(lines[0].text, "set R_Fog 1");
    }

    #[test]
    fn defaults_wait_for_registration_and_skip_saved_cvars() {
        init_cvars(None, false);
        let unsaved = CvarOptions {
            flags: CvarFlags {
                persist: false,
                ..CvarFlags::default()
            },
            ..CvarOptions::default()
        };
        let mut config = CvarConfig::new();
        config.defaults("g_test_late 7\ng_test_saved 3\n", "default.cfg");
        assert_eq!(config.waiting().len(), 2);
        with_cvars(|c| {
            c.register("g_test_late", 1.0, unsaved.clone().range(0.0, 5.0));
            c.register("g_test_saved", 1.0, CvarOptions::default());
        });
        config.apply_pending();
        assert!(config.waiting().is_empty());
        with_cvars(|c| {
            // Clamped to its range, and that is now its default.
            assert_eq!(c.get_number("g_test_late"), 5.0);
            assert_eq!(c.get_cvar("g_test_late").unwrap().default_value, CvarValue::Number(5.0));
            // A saved cvar keeps its own default.
            assert_eq!(c.get_number("g_test_saved"), 1.0);
        });
    }
}
