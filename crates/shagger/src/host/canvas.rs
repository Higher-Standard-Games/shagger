//! Where a game's logical canvas sits in a window of another shape.
//!
//! No SHAG source: SHAG's pages lay the canvas out with CSS. Adapted from
//! SHAGR's `app::canvas_mapping` (Higher Standard Games, MIT).

/// How a logical canvas meets a window of another shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CanvasLayout {
    /// Scale it to fit, centred, with bands around it.
    #[default]
    Letterbox,
    /// Scale it to fit, centred, and keep drawing past it: the logical size
    /// becomes a safe area at the origin, and the window shows more logical
    /// space around it (negative coordinates and beyond the size).
    Extend,
}

/// A logical canvas laid out in a surface of pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasFit {
    /// The pixel rectangle the logical size maps to, `[x, y, width, height]`:
    /// scaled to fit and centred, in both layouts.
    pub fitted: [f32; 4],
    /// The pixel rectangle drawing covers: `fitted` when letterboxed, the
    /// whole surface when extended.
    pub drawn: [f32; 4],
    /// The logical rectangle the window shows, `[x, y, width, height]`.
    pub bounds: [f32; 4],
    /// Pixels per logical unit.
    pub scale: f32,
}

impl CanvasFit {
    /// Lays a logical canvas of `size` out in a `surface` of pixels. A zero
    /// or non-finite size or surface gives a scale of 1 at the origin.
    #[must_use]
    pub fn new(layout: CanvasLayout, size: [f32; 2], surface: [f32; 2]) -> Self {
        let valid = |v: [f32; 2]| v.iter().all(|x| x.is_finite() && *x > 0.0);
        if !valid(size) || !valid(surface) {
            return Self {
                fitted: [0.0, 0.0, size[0], size[1]],
                drawn: [0.0, 0.0, size[0], size[1]],
                bounds: [0.0, 0.0, size[0], size[1]],
                scale: 1.0,
            };
        }
        let scale = (surface[0] / size[0]).min(surface[1] / size[1]);
        let (w, h) = (size[0] * scale, size[1] * scale);
        let fitted = [(surface[0] - w) * 0.5, (surface[1] - h) * 0.5, w, h];
        match layout {
            CanvasLayout::Letterbox => Self {
                fitted,
                drawn: fitted,
                bounds: [0.0, 0.0, size[0], size[1]],
                scale,
            },
            CanvasLayout::Extend => Self {
                fitted,
                drawn: [0.0, 0.0, surface[0], surface[1]],
                bounds: [
                    -fitted[0] / scale,
                    -fitted[1] / scale,
                    surface[0] / scale,
                    surface[1] / scale,
                ],
                scale,
            },
        }
    }

    /// A point in surface pixels (a cursor position) in logical units.
    #[must_use]
    pub fn to_logical(&self, pixel: [f32; 2]) -> [f32; 2] {
        [
            (pixel[0] - self.fitted[0]) / self.scale,
            (pixel[1] - self.fitted[1]) / self.scale,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_keeps_the_canvas_and_extend_shows_more_around_its_safe_area() {
        let size = [1280.0, 800.0];
        // Twice the height and wider: a scale of 2 and 640 px bands at the sides.
        let surface = [3840.0, 1600.0];
        let fit = CanvasFit::new(CanvasLayout::Letterbox, size, surface);
        assert_eq!(fit.fitted, [640.0, 0.0, 2560.0, 1600.0]);
        assert_eq!(fit.drawn, fit.fitted);
        assert_eq!(fit.bounds, [0.0, 0.0, 1280.0, 800.0]);
        let fit = CanvasFit::new(CanvasLayout::Extend, size, surface);
        assert_eq!(fit.fitted, [640.0, 0.0, 2560.0, 1600.0], "the same pixel mapping");
        assert_eq!(fit.drawn, [0.0, 0.0, 3840.0, 1600.0], "drawn edge to edge");
        assert_eq!(fit.bounds, [-320.0, 0.0, 1920.0, 800.0]);
        // A taller window extends above and below instead.
        let fit = CanvasFit::new(CanvasLayout::Extend, size, [1280.0, 1000.0]);
        assert_eq!(fit.bounds, [0.0, -100.0, 1280.0, 1000.0]);
        // The configured shape: no extension at all.
        let fit = CanvasFit::new(CanvasLayout::Extend, size, [2560.0, 1600.0]);
        assert_eq!(fit.bounds, [0.0, 0.0, 1280.0, 800.0]);
    }

    #[test]
    fn a_cursor_maps_into_logical_units_in_both_layouts() {
        let fit = CanvasFit::new(CanvasLayout::Letterbox, [1280.0, 800.0], [3840.0, 1600.0]);
        assert_eq!(fit.to_logical([640.0, 0.0]), [0.0, 0.0]);
        assert_eq!(fit.to_logical([3200.0, 1600.0]), [1280.0, 800.0]);
        let fit = CanvasFit::new(CanvasLayout::Extend, [1280.0, 800.0], [3840.0, 1600.0]);
        assert_eq!(fit.to_logical([0.0, 0.0]), [-320.0, 0.0]);
    }

    #[test]
    fn an_empty_surface_does_not_divide_by_zero() {
        let fit = CanvasFit::new(CanvasLayout::Extend, [1280.0, 800.0], [0.0, 0.0]);
        assert_eq!(fit.scale, 1.0);
        assert!(fit.bounds.iter().all(|v| v.is_finite()));
    }
}
