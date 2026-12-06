//! Port of SHAG `src/engine/effects/WashTonesPlugin.ts`, its settings. The
//! tones themselves are in the world shader (`rendering/world.wgsl`), which
//! SHAGGER's world renderer switches with `WorldRenderer::set_wash_tones`.

/// `WashTonesSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WashTonesSettings {
    /// The light each tone gets (deep, shade, lit); 1 shows the albedo as it is.
    pub tones: [f64; 3],
    /// Where deep turns to shade and shade to lit, as a share of full light.
    pub cuts: [f64; 2],
    /// Full light: what a surface facing the light gets, unshadowed.
    pub full_light: f64,
    /// Softness of a border between tones, 0 crisp.
    pub softness: f64,
    /// How far the world noise moves the borders.
    pub uneven: f64,
    /// Size of the noise's blotches, world units.
    pub blotch: f64,
}

/// `DEFAULT_WASH_TONES`.
pub const DEFAULT_WASH_TONES: WashTonesSettings = WashTonesSettings {
    tones: [0.38, 0.6, 0.95],
    cuts: [0.3, 0.62],
    full_light: 1.5,
    softness: 0.03,
    uneven: 0.35,
    blotch: 64.0,
};

impl Default for WashTonesSettings {
    fn default() -> Self {
        DEFAULT_WASH_TONES
    }
}

impl WashTonesSettings {
    /// `bindForSubMesh`'s uniforms: `washTones`, `washShape` and `washScale`.
    #[must_use]
    pub fn uniforms(&self) -> ([f64; 4], [f64; 4], f64) {
        (
            [self.tones[0], self.tones[1], self.tones[2], self.full_light.max(1e-3)],
            [self.cuts[0], self.cuts[1], self.softness.max(0.0), self.uneven],
            1.0 / self.blotch.max(1e-3),
        )
    }
}
