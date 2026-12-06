//! Port of SHAG `src/engine/effects/WatercolorCvars.ts`, with the switches
//! `PostProcessingManager.initWatercolor` registers (`r_watercolor`,
//! `r_watercolor_tones`, `r_watercolor_mode`).
//!
//! The `r_watercolor_*` tuning cvars: one for every setting of the
//! watercolour pass and of the flat tones, and the texture-space painter's.
//! Colours are "r g b" strings (0-1).
//!
//! What changed: no `onChange`. SHAGGER's cvars keep no callbacks;
//! [`super::watercolor::Watercolor`] reads them again when
//! [`Cvars::serial`] moves.

use crate::core::cvar::{CvarOptions, CvarType, Cvars};
use shagger_shared::effects::wash_tones_plugin::{DEFAULT_WASH_TONES, WashTonesSettings};
use shagger_shared::effects::watercolor_post_process::{DEFAULT_WATERCOLOR, Rgb, WatercolorSettings};
use shagger_shared::effects::watercolor_texture_painter::{DEFAULT_PAINT, PaintParams};
use shagger_shared::js::{is_js_whitespace, js_max, js_min, js_number_to_string, js_round, js_string_to_number};

/// A tunable's default: a number, or an "r g b" colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TunableDefault {
    Number(f64),
    Rgb(Rgb),
}

/// `Tunable`, with its setting: where the value goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tunable<K> {
    pub name: &'static str,
    pub key: K,
    pub default: TunableDefault,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub description: &'static str,
}

/// `keyof WatercolorSettings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintKey {
    Strength,
    Darkest,
    Pigment,
    PigmentColor,
    PaperColor,
    Wobble,
    WobbleScale,
    DistanceFade,
    SkyWash,
    Blur,
    EdgeDarken,
    Gaps,
    Bleed,
    WetEdge,
    Grain,
    Relief,
    PaperZoom,
    Outline,
    OutlineWidth,
    OutlineWobble,
    OutlineThreshold,
    InkColor,
    Dabs,
    DabLength,
    DabWidth,
}

/// `keyof WashTonesSettings`, with `index` for its arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneKey {
    Tones(usize),
    Cuts(usize),
    FullLight,
    Softness,
    Uneven,
    Blotch,
}

/// `keyof PaintParams | "scale"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureKey {
    Scale,
    Spacing,
    DabLength,
    DabWidth,
    FlowScale,
    Steps,
    EdgeEvaporate,
    Seep,
    Grain,
    Seed,
}

pub type PaintCvar = Tunable<PaintKey>;
pub type ToneCvar = Tunable<ToneKey>;
pub type TextureCvar = Tunable<TextureKey>;

const fn num<K>(name: &'static str, key: K, default: f64, min: f64, max: f64, description: &'static str) -> Tunable<K> {
    Tunable {
        name,
        key,
        default: TunableDefault::Number(default),
        min: Some(min),
        max: Some(max),
        description,
    }
}

const fn rgb<K>(name: &'static str, key: K, default: Rgb, description: &'static str) -> Tunable<K> {
    Tunable {
        name,
        key,
        default: TunableDefault::Rgb(default),
        min: None,
        max: None,
        description,
    }
}

const W: WatercolorSettings = DEFAULT_WATERCOLOR;
const T: WashTonesSettings = DEFAULT_WASH_TONES;
const P: PaintParams = DEFAULT_PAINT;

/// `WATERCOLOR_PAINT_CVARS`.
pub const WATERCOLOR_PAINT_CVARS: [PaintCvar; 25] = [
    num(
        "r_watercolor_strength",
        PaintKey::Strength,
        W.strength,
        0.1,
        3.0,
        "How much pigment the paint carries",
    ),
    num(
        "r_watercolor_darkest",
        PaintKey::Darkest,
        W.darkest,
        0.05,
        6.0,
        "Pigment density the darkest wash rolls off toward",
    ),
    num(
        "r_watercolor_pigment",
        PaintKey::Pigment,
        W.pigment,
        0.0,
        1.0,
        "0 the scene's colours, 1 a single pigment (r_watercolor_pigment_color)",
    ),
    rgb(
        "r_watercolor_pigment_color",
        PaintKey::PigmentColor,
        W.pigment_color,
        "The single pigment on paper, \"r g b\" (0-1)",
    ),
    rgb(
        "r_watercolor_paper_color",
        PaintKey::PaperColor,
        W.paper_color,
        "Paper colour, \"r g b\" (0-1)",
    ),
    num(
        "r_watercolor_wobble",
        PaintKey::Wobble,
        W.wobble,
        0.0,
        10.0,
        "Hand tremor, pixels",
    ),
    num(
        "r_watercolor_wobble_scale",
        PaintKey::WobbleScale,
        W.wobble_scale,
        1.0,
        300.0,
        "Size of the tremor's features, pixels",
    ),
    num(
        "r_watercolor_distance_fade",
        PaintKey::DistanceFade,
        W.distance_fade,
        0.0,
        1.0,
        "Distance thins the paint toward bare paper",
    ),
    num(
        "r_watercolor_sky_wash",
        PaintKey::SkyWash,
        W.sky_wash,
        0.0,
        1.0,
        "How much of the sky's colour is painted",
    ),
    num(
        "r_watercolor_blur",
        PaintKey::Blur,
        W.blur,
        0.0,
        12.0,
        "Radius of the wash blur behind edges and bleeding, pixels",
    ),
    num(
        "r_watercolor_edge_darken",
        PaintKey::EdgeDarken,
        W.edge_darken,
        0.0,
        4.0,
        "Pigment pooled along the dense side of wash edges",
    ),
    num(
        "r_watercolor_gaps",
        PaintKey::Gaps,
        W.gaps,
        0.0,
        2.0,
        "Paper showing between touching washes",
    ),
    num(
        "r_watercolor_bleed",
        PaintKey::Bleed,
        W.bleed,
        0.0,
        1.0,
        "Colour bleeding across depth edges",
    ),
    num(
        "r_watercolor_wet_edge",
        PaintKey::WetEdge,
        W.wet_edge,
        0.0,
        2.0,
        "Thin, crisp line where a wash dried",
    ),
    num(
        "r_watercolor_grain",
        PaintKey::Grain,
        W.grain,
        0.0,
        1.0,
        "Pigment settling into the paper's grain",
    ),
    num(
        "r_watercolor_relief",
        PaintKey::Relief,
        W.relief,
        0.0,
        0.5,
        "Paper relief shading",
    ),
    num(
        "r_watercolor_paper_zoom",
        PaintKey::PaperZoom,
        W.paper_zoom,
        0.25,
        8.0,
        "Paper texels per screen pixel",
    ),
    num(
        "r_watercolor_outline",
        PaintKey::Outline,
        W.outline,
        0.0,
        1.0,
        "Strength of the ink outline",
    ),
    num(
        "r_watercolor_outline_width",
        PaintKey::OutlineWidth,
        W.outline_width,
        0.25,
        6.0,
        "Ink outline width, pixels",
    ),
    num(
        "r_watercolor_outline_wobble",
        PaintKey::OutlineWobble,
        W.outline_wobble,
        0.0,
        12.0,
        "Ink outline wobble, pixels",
    ),
    num(
        "r_watercolor_outline_threshold",
        PaintKey::OutlineThreshold,
        W.outline_threshold,
        0.005,
        2.0,
        "Relative depth jump that draws an outline (lower = more lines)",
    ),
    rgb(
        "r_watercolor_ink_color",
        PaintKey::InkColor,
        W.ink_color,
        "Ink density per channel, \"r g b\"",
    ),
    num(
        "r_watercolor_dabs",
        PaintKey::Dabs,
        W.dabs,
        0.0,
        1.0,
        "Brush dabs (experimental: they slide a little over moving objects)",
    ),
    num(
        "r_watercolor_dab_length",
        PaintKey::DabLength,
        W.dab_length,
        2.0,
        120.0,
        "Brush dab length, pixels",
    ),
    num(
        "r_watercolor_dab_width",
        PaintKey::DabWidth,
        W.dab_width,
        1.0,
        60.0,
        "Brush dab width, pixels",
    ),
];

/// `WATERCOLOR_TONE_CVARS`.
pub const WATERCOLOR_TONE_CVARS: [ToneCvar; 9] = [
    num(
        "r_watercolor_tone_deep",
        ToneKey::Tones(0),
        T.tones[0],
        0.0,
        2.0,
        "Light given to the deepest tone (1 shows the albedo as it is)",
    ),
    num(
        "r_watercolor_tone_shade",
        ToneKey::Tones(1),
        T.tones[1],
        0.0,
        2.0,
        "Light given to the shade tone",
    ),
    num(
        "r_watercolor_tone_lit",
        ToneKey::Tones(2),
        T.tones[2],
        0.0,
        2.0,
        "Light given to the lit tone",
    ),
    num(
        "r_watercolor_tone_cut_deep",
        ToneKey::Cuts(0),
        T.cuts[0],
        0.0,
        2.0,
        "Where deep turns to shade, share of full light",
    ),
    num(
        "r_watercolor_tone_cut_lit",
        ToneKey::Cuts(1),
        T.cuts[1],
        0.0,
        2.0,
        "Where shade turns to lit, share of full light",
    ),
    num(
        "r_watercolor_tone_full",
        ToneKey::FullLight,
        T.full_light,
        0.05,
        8.0,
        "The light a fully lit surface gets",
    ),
    num(
        "r_watercolor_tone_softness",
        ToneKey::Softness,
        T.softness,
        0.0,
        0.5,
        "Softness of the borders between tones",
    ),
    num(
        "r_watercolor_tone_uneven",
        ToneKey::Uneven,
        T.uneven,
        0.0,
        2.0,
        "How far world noise moves the tone borders",
    ),
    num(
        "r_watercolor_tone_blotch",
        ToneKey::Blotch,
        T.blotch,
        1.0,
        2048.0,
        "Size of the tone borders' noise blotches, world units",
    ),
];

/// `DEFAULT_PAINT_SCALE`: paint texels per lightmap texel.
pub const DEFAULT_PAINT_SCALE: f64 = 2.0;

/// `WATERCOLOR_TEXTURE_CVARS`.
pub const WATERCOLOR_TEXTURE_CVARS: [TextureCvar; 10] = [
    num(
        "r_watercolor_paint_scale",
        TextureKey::Scale,
        DEFAULT_PAINT_SCALE,
        1.0,
        4.0,
        "Texture mode: paint texels per lightmap texel (1-4)",
    ),
    num(
        "r_watercolor_paint_spacing",
        TextureKey::Spacing,
        6.0,
        2.0,
        40.0,
        "Texture mode: brush dab spacing, paint texels",
    ),
    num(
        "r_watercolor_paint_dab_length",
        TextureKey::DabLength,
        P.dab_length,
        0.5,
        8.0,
        "Texture mode: dab length, multiples of the spacing",
    ),
    num(
        "r_watercolor_paint_dab_width",
        TextureKey::DabWidth,
        P.dab_width,
        0.5,
        4.0,
        "Texture mode: dab width, multiples of the spacing",
    ),
    num(
        "r_watercolor_paint_flow",
        TextureKey::FlowScale,
        96.0,
        1.0,
        2048.0,
        "Texture mode: size of the dabs' world-fixed direction field, world units",
    ),
    num(
        "r_watercolor_paint_steps",
        TextureKey::Steps,
        P.steps,
        0.0,
        120.0,
        "Texture mode: wet-paper simulation steps (0 none)",
    ),
    num(
        "r_watercolor_paint_pool",
        TextureKey::EdgeEvaporate,
        P.edge_evaporate,
        0.0,
        0.3,
        "Texture mode: how fast wash edges dry, which pools pigment there",
    ),
    num(
        "r_watercolor_paint_seep",
        TextureKey::Seep,
        P.seep,
        0.0,
        1.0,
        "Texture mode: how readily water seeps into dry paper",
    ),
    num(
        "r_watercolor_paint_grain",
        TextureKey::Grain,
        0.2,
        0.0,
        1.0,
        "Texture mode: granulation",
    ),
    num(
        "r_watercolor_paint_seed",
        TextureKey::Seed,
        P.seed,
        0.0,
        100_000.0,
        "Texture mode: seed of the brushwork",
    ),
];

/// `cvarOptions`: floats with a range, colours as strings.
#[must_use]
pub fn cvar_options<K>(c: &Tunable<K>) -> CvarOptions {
    let options = CvarOptions::describe(&format!("Watercolour: {}", c.description));
    match c.default {
        TunableDefault::Rgb(_) => options.kind(CvarType::String),
        TunableDefault::Number(_) => {
            let mut options = options.kind(CvarType::Float);
            options.min = c.min;
            options.max = c.max;
            options
        }
    }
}

/// `rgb`: a colour's default as the cvar holds it, "r g b".
#[must_use]
pub fn rgb_string(c: &Rgb) -> String {
    c.iter().map(|&n| js_number_to_string(n)).collect::<Vec<_>>().join(" ")
}

fn register<K>(cvars: &mut Cvars, c: &Tunable<K>) {
    let options = cvar_options(c);
    match c.default {
        TunableDefault::Number(n) => cvars.register(c.name, n, options),
        TunableDefault::Rgb(rgb) => cvars.register(c.name, rgb_string(&rgb), options),
    };
}

/// `PostProcessingManager.initWatercolor`'s registrations, in its order.
pub fn register_watercolor_cvars(cvars: &mut Cvars) {
    let switch = |d: &str| CvarOptions::describe(d).range(0.0, 1.0).kind(CvarType::Int);
    cvars.register(
        "r_watercolor",
        0,
        switch("Watercolour style: paint the frame on paper with flat tones (0/1)"),
    );
    cvars.register(
        "r_watercolor_tones",
        1,
        switch("Watercolour: flatten lighting into three painted tones (0/1)"),
    );
    for c in &WATERCOLOR_PAINT_CVARS {
        register(cvars, c);
    }
    for c in &WATERCOLOR_TONE_CVARS {
        register(cvars, c);
    }
    cvars.register(
        "r_watercolor_mode",
        0,
        switch(
            "Watercolour: 0 paints the screen every frame, 1 paints the world's lightmaps once (texture space, nothing slides with the camera)",
        ),
    );
    for c in &WATERCOLOR_TEXTURE_CVARS {
        register(cvars, c);
    }
}

/// `parseRgb`: "r g b" (0-1); the fallback for anything else.
#[must_use]
pub fn parse_rgb(value: &str, fallback: &Rgb) -> Rgb {
    let parts: Vec<f64> = value
        .trim_matches(is_js_whitespace)
        .split(is_js_whitespace)
        .filter(|p| !p.is_empty())
        .map(js_string_to_number)
        .collect();
    // `"".split(/\s+/)` is `[""]`: one part, as an empty string never is three.
    if parts.len() != 3 || parts.iter().any(|n| !n.is_finite()) {
        return *fallback;
    }
    [
        js_max(0.0, js_min(1.0, parts[0])),
        js_max(0.0, js_min(1.0, parts[1])),
        js_max(0.0, js_min(1.0, parts[2])),
    ]
}

/// `readPaintSettings`: the painting pass's settings as the cvars read now.
#[must_use]
pub fn read_paint_settings(cvars: &Cvars) -> WatercolorSettings {
    let mut s = DEFAULT_WATERCOLOR;
    for c in &WATERCOLOR_PAINT_CVARS {
        let n = || cvars.get_number(c.name);
        let colour = |fallback: &Rgb| parse_rgb(&cvars.get_string(c.name), fallback);
        match c.key {
            PaintKey::Strength => s.strength = n(),
            PaintKey::Darkest => s.darkest = n(),
            PaintKey::Pigment => s.pigment = n(),
            PaintKey::PigmentColor => s.pigment_color = colour(&DEFAULT_WATERCOLOR.pigment_color),
            PaintKey::PaperColor => s.paper_color = colour(&DEFAULT_WATERCOLOR.paper_color),
            PaintKey::Wobble => s.wobble = n(),
            PaintKey::WobbleScale => s.wobble_scale = n(),
            PaintKey::DistanceFade => s.distance_fade = n(),
            PaintKey::SkyWash => s.sky_wash = n(),
            PaintKey::Blur => s.blur = n(),
            PaintKey::EdgeDarken => s.edge_darken = n(),
            PaintKey::Gaps => s.gaps = n(),
            PaintKey::Bleed => s.bleed = n(),
            PaintKey::WetEdge => s.wet_edge = n(),
            PaintKey::Grain => s.grain = n(),
            PaintKey::Relief => s.relief = n(),
            PaintKey::PaperZoom => s.paper_zoom = n(),
            PaintKey::Outline => s.outline = n(),
            PaintKey::OutlineWidth => s.outline_width = n(),
            PaintKey::OutlineWobble => s.outline_wobble = n(),
            PaintKey::OutlineThreshold => s.outline_threshold = n(),
            PaintKey::InkColor => s.ink_color = colour(&DEFAULT_WATERCOLOR.ink_color),
            PaintKey::Dabs => s.dabs = n(),
            PaintKey::DabLength => s.dab_length = n(),
            PaintKey::DabWidth => s.dab_width = n(),
        }
    }
    s
}

/// `readToneSettings`: the flat tones' settings as the cvars read now.
#[must_use]
pub fn read_tone_settings(cvars: &Cvars) -> WashTonesSettings {
    let mut s = DEFAULT_WASH_TONES;
    for c in &WATERCOLOR_TONE_CVARS {
        let v = cvars.get_number(c.name);
        match c.key {
            ToneKey::Tones(i) => s.tones[i] = v,
            ToneKey::Cuts(i) => s.cuts[i] = v,
            ToneKey::FullLight => s.full_light = v,
            ToneKey::Softness => s.softness = v,
            ToneKey::Uneven => s.uneven = v,
            ToneKey::Blotch => s.blotch = v,
        }
    }
    s
}

/// `readTextureSettings`: the texture-space painter's settings and paint
/// scale as the cvars read now (the rest of the painter's defaults).
#[must_use]
pub fn read_texture_settings(cvars: &Cvars) -> (f64, PaintParams) {
    let mut paint = DEFAULT_PAINT;
    let mut scale = DEFAULT_PAINT_SCALE;
    for c in &WATERCOLOR_TEXTURE_CVARS {
        let v = cvars.get_number(c.name);
        match c.key {
            TextureKey::Scale => scale = js_round(v),
            TextureKey::Spacing => paint.spacing = v,
            TextureKey::DabLength => paint.dab_length = v,
            TextureKey::DabWidth => paint.dab_width = v,
            TextureKey::FlowScale => paint.flow_scale = v,
            TextureKey::Steps => paint.steps = v,
            TextureKey::EdgeEvaporate => paint.edge_evaporate = v,
            TextureKey::Seep => paint.seep = v,
            TextureKey::Grain => paint.grain = v,
            TextureKey::Seed => paint.seed = v,
        }
    }
    (scale, paint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cvars() -> Cvars {
        let mut cvars = Cvars::new(None, false);
        register_watercolor_cvars(&mut cvars);
        cvars
    }

    #[test]
    fn defaults_read_back_as_the_defaults() {
        let c = cvars();
        assert_eq!(read_paint_settings(&c), DEFAULT_WATERCOLOR);
        assert_eq!(read_tone_settings(&c), DEFAULT_WASH_TONES);
        let (scale, paint) = read_texture_settings(&c);
        assert_eq!(scale, 2.0);
        assert_eq!(paint.spacing, 6.0);
        assert_eq!(paint.flow_scale, 96.0);
        assert_eq!(paint.grain, 0.2);
        assert_eq!(paint.water, DEFAULT_PAINT.water);
        assert_eq!(c.get_string("r_watercolor_paper_color"), "0.957 0.937 0.89");
        assert!(!c.get_bool("r_watercolor"));
        assert!(c.get_bool("r_watercolor_tones"));
    }

    #[test]
    fn colours_parse_as_the_typescript_does() {
        let fallback = [0.1, 0.2, 0.3];
        assert_eq!(parse_rgb(" 0.5\t1  2 ", &fallback), [0.5, 1.0, 1.0]);
        assert_eq!(parse_rgb("-1 0x10 .25", &fallback), [0.0, 1.0, 0.25]);
        assert_eq!(parse_rgb("", &fallback), fallback);
        assert_eq!(parse_rgb("1 2", &fallback), fallback);
        assert_eq!(parse_rgb("1 2 x", &fallback), fallback);
        assert_eq!(parse_rgb("1 2 Infinity", &fallback), fallback);
        assert_eq!(parse_rgb("1 2 3 4", &fallback), fallback);
    }

    #[test]
    fn a_set_cvar_moves_its_setting() {
        let mut c = cvars();
        c.set("r_watercolor_ink_color", "1 0 0.5");
        c.set("r_watercolor_tone_cut_lit", 0.8);
        c.set("r_watercolor_paint_scale", 2.6);
        assert_eq!(read_paint_settings(&c).ink_color, [1.0, 0.0, 0.5]);
        assert_eq!(read_tone_settings(&c).cuts, [0.3, 0.8]);
        assert_eq!(read_texture_settings(&c).0, 3.0);
    }
}
