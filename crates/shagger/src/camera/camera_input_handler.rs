//! SHAG `src/engine/camera/CameraInputHandler.ts`, the look maths of
//! `applyLookDelta` only: a pointer move in counts becomes a turn in radians,
//! with vertical look inverted by the controller's `invertY` or `m_invert`.
//! Pointer capture, the look modifier (ADS) and the pitch clamp stay with the
//! game's window, which owns the mouse natively.

use crate::core::cvar::Cvars;

/// `applyLookDelta`'s turn: `(yaw, pitch)` radians for `dx`, `dy` pointer
/// units at `sensitivity` radians per unit (after any look modifier). Pitch is
/// negated when `invert_y` (the controller's config) or `m_invert` is set.
#[must_use]
pub fn look_delta(cvars: &Cvars, dx: f64, dy: f64, sensitivity: f64, invert_y: bool) -> (f64, f64) {
    let invert = if invert_y || cvars.get_bool("m_invert") {
        -1.0
    } else {
        1.0
    };
    (dx * sensitivity, dy * sensitivity * invert)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movement::movement_vars::register_movement_vars;

    #[test]
    fn m_invert_negates_pitch_only_and_is_off_by_default() {
        let mut cvars = Cvars::new(None, false);
        // Before registration, as the browser's getBool on an unknown cvar.
        assert_eq!(look_delta(&cvars, 10.0, 4.0, 0.01, false), (10.0 * 0.01, 4.0 * 0.01));
        register_movement_vars(&mut cvars);
        assert_eq!(look_delta(&cvars, 10.0, 4.0, 0.01, false), (10.0 * 0.01, 4.0 * 0.01));
        assert_eq!(look_delta(&cvars, 10.0, 4.0, 0.01, true), (10.0 * 0.01, -(4.0 * 0.01)));
        assert!(cvars.set("m_invert", 1));
        assert_eq!(look_delta(&cvars, 10.0, 4.0, 0.01, false), (10.0 * 0.01, -(4.0 * 0.01)));
        // Both set is still one inversion, as `invertY || m_invert`.
        assert_eq!(look_delta(&cvars, 10.0, 4.0, 0.01, true), (10.0 * 0.01, -(4.0 * 0.01)));
    }
}
