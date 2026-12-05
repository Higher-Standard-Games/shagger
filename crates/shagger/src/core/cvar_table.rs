//! SHAG `src/engine/core/CvarTable.ts`.
//!
//! Register a table of number cvars at once: each `{ name, value, min, max,
//! description }` becomes a float cvar that is not saved (project defaults
//! come from a cfg file instead). Names already registered are left alone,
//! so calling it again, per map, is safe.
//!
//! What changed: no `onChange`. SHAGGER's cvars keep no callbacks; whoever
//! cares reads the values, and [`Cvars::serial`] says when any changed.

use super::cvar::{CvarFlags, CvarOptions, CvarType, Cvars};

/// `FloatCvarSpec`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatCvarSpec {
    pub name: &'static str,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub description: &'static str,
}

/// `registerFloatCvars`: register every cvar of `specs` not registered yet.
pub fn register_float_cvars(cvars: &mut Cvars, specs: &[FloatCvarSpec]) {
    for v in specs {
        if cvars.exists(v.name) {
            continue;
        }
        cvars.register(
            v.name,
            v.value,
            CvarOptions {
                flags: CvarFlags {
                    persist: false,
                    ..CvarFlags::default()
                },
                kind: Some(CvarType::Float),
                min: Some(v.min),
                max: Some(v.max),
                description: v.description.to_owned(),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECS: [FloatCvarSpec; 2] = [
        FloatCvarSpec {
            name: "g_fog_near",
            value: 120.0,
            min: 0.0,
            max: 4096.0,
            description: "Fog start",
        },
        FloatCvarSpec {
            name: "g_fog_far",
            value: 900.0,
            min: 0.0,
            max: 8192.0,
            description: "Fog end",
        },
    ];

    #[test]
    fn registers_unsaved_floats_once() {
        let mut cvars = Cvars::new(None, false);
        register_float_cvars(&mut cvars, &SPECS);
        assert!(cvars.set("g_fog_near", 9000.0));
        assert_eq!(cvars.get_number("g_fog_near"), 4096.0);
        // Again: the value it has stays.
        register_float_cvars(&mut cvars, &SPECS);
        assert_eq!(cvars.get_number("g_fog_near"), 4096.0);
        let near = cvars.get_cvar("g_fog_near").unwrap();
        assert!(!near.flags.persist);
        assert_eq!(near.kind, CvarType::Float);
    }
}
