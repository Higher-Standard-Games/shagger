//! A village that turns from a 3D miniature into a flat 2D map and back.
//!
//! `cargo run --release -p shagger --example flat_village`. Space (or Tab)
//! switches, dragging turns the 3D view, the wheel zooms, Escape closes.
//!
//! One number, the blend (0 miniature, 1 map), drives the whole switch:
//!
//! - the camera tilts to straight down while its lens narrows and it backs
//!   away, so the village keeps its size as the perspective goes
//!   ([`View::at`]); at 1 the projection is orthographic;
//! - every height sinks to [`FLAT_HEIGHT`] of itself, which keeps the
//!   layers (road over grass, roof over road) in order;
//! - the sun and its shadows, the sky's shading and the diorama pass's blur
//!   and grade fade to one even light, so a surface shows its own colour.
//!
//! `FLAT_VILLAGE_TOWN_HALL=file.glb` stands a model where the box town hall
//! is: one unit a metre, its origin on the ground, its front to glTF's -Z.
//! Several files with `;` between them are its levels of detail, the finest
//! first, switched by how wide it is on the screen ([`LEVEL_WIDTHS`]).
//!
//! It draws with the engine as it is. `FLAT_VILLAGE_VIDEO=1280x720` writes a
//! scripted run to standard output instead of opening a window, as RGBA
//! frames at [`VIDEO_RATE`] a second, for `ffmpeg -f rawvideo`.
//! `FLAT_VILLAGE_ZOOM=1` films a run that zooms out and in instead.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::io::Write as _;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use shagger::babylon::post_processes::fxaa_post_process::FxaaPostProcess;
use shagger::babylon::post_processes::image_processing_post_process::{
    ImageProcessingConfiguration, ImageProcessingPostProcess,
};
use shagger::effects::diorama_post_process::{DEFAULT_PASS_SETTINGS, DioramaPostProcess, DioramaPostProcessSettings};
use shagger::effects::post_pass::PassInput;
use shagger::host::{self, Frame, HostApp, HostConfig};
use shagger::loader::model::gltf_model::GltfModel;
use shagger::loader::model::model_builder::ModelBuilder;
use shagger::rendering::camera::Camera;
use shagger::rendering::gpu::Gpu;
use shagger::rendering::hdr_target::{HDR_FORMAT, HdrTarget};
use shagger::rendering::model_renderer::{
    ModelDraw, ModelHandle, ModelLight, ModelMaterialMode, ModelRenderer, ModelShadow,
};
use shagger::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::Window;

/// Engine units per village unit: the diorama pass compares depths to about
/// one engine unit, so a house should be many wide.
const SCALE: f32 = 10.0;
/// Seconds a switch takes.
const SWITCH_SECONDS: f32 = 1.2;
/// What is left of a height on the map.
const FLAT_HEIGHT: f32 = 0.01;
/// The miniature's vertical field of view: a long lens.
const LENS: f32 = 0.42;
/// How far the miniature's camera looks down.
const PITCH: f32 = 0.72;
/// The narrowest lens before the projection turns orthographic (its tangent).
const NARROWEST: f32 = 0.004;
/// The scripted run's frames a second.
const VIDEO_RATE: u32 = 30;

/// Where the town hall stands, x and z.
const TOWN_HALL: (f32, f32) = (-19.0, 18.0);
/// How much larger than its file its own model stands: it suits the
/// big-headed figures.
const TOWN_HALL_SIZE: f32 = 1.25;
/// The model's width in its file.
const TOWN_HALL_WIDTH: f32 = 9.0;
/// The widths on the screen, in pixels, at which the second and the third
/// level of detail take over.
const LEVEL_WIDTHS: [f32; 2] = [250.0, 100.0];
/// How much wider it has to get before a finer level comes back, so a zoom
/// resting on a border does not flicker.
const LEVEL_SLACK: f32 = 1.1;

/// The level of detail for a town hall `width` pixels wide, of `count`,
/// when the last frame drew `last`.
fn level(width: f32, last: usize, count: usize) -> usize {
    let coarser = |slack: f32| LEVEL_WIDTHS.iter().filter(|&&w| width < w * slack).count();
    last.clamp(coarser(1.0), coarser(LEVEL_SLACK))
        .min(count.saturating_sub(1))
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// `0xrrggbb` as linear light.
fn paint(hex: u32) -> [f32; 4] {
    let channel = |shift: u32| (((hex >> shift) & 255) as f32 / 255.0).powf(2.2);
    [channel(16), channel(8), channel(0), 1.0]
}

/// Where the person looks, whatever the blend.
#[derive(Clone, Copy)]
struct Look {
    /// Village units.
    target: Vec3,
    yaw: f32,
    /// Half the picture's height at the target, village units.
    reach: f32,
}

/// A frame's camera.
struct View {
    camera: Camera,
    /// From the camera to the target.
    distance: f32,
    /// Half the picture's height at the target, engine units.
    reach: f32,
    view_proj: Mat4,
}

impl View {
    /// The camera at `blend` from the miniature to the map.
    fn at(look: Look, blend: f32, aspect: f32) -> Self {
        let turn = smoothstep(0.0, 0.9, blend);
        let narrow = smoothstep(0.05, 1.0, blend);
        // The map has north up: the short way round to it.
        let yaw = (look.yaw + PI).rem_euclid(TAU) - PI;
        // The map shows a little more of the village.
        let reach = look.reach * mix(1.0, 1.35, turn) * SCALE;
        let tangent = mix((LENS * 0.5).tan(), NARROWEST, narrow);
        let distance = reach / tangent;
        let mut camera = Camera {
            yaw: yaw * (1.0 - turn),
            pitch: mix(PITCH, FRAC_PI_2, turn),
            fov_y: 2.0 * tangent.atan(),
            // Tight planes: the far-off camera keeps its depth precision.
            near: (distance - 1500.0).max(10.0),
            far: distance + 4000.0,
            ..Camera::default()
        };
        camera.position = look.target * SCALE - camera.forward() * distance;
        let projection = if blend >= 1.0 {
            glam::camera::lh::proj::directx::orthographic(
                -reach * aspect,
                reach * aspect,
                -reach,
                reach,
                camera.near,
                camera.far,
            )
        } else {
            camera.projection(aspect)
        };
        Self {
            view_proj: projection * camera.view(),
            camera,
            distance,
            reach,
        }
    }
}

/// The lights at `flat` from the miniature's to the map's: at 1 every
/// surface gets the same light from everywhere.
fn lights(flat: f32) -> Vec<ModelLight> {
    let even = Vec3::ONE;
    vec![
        ModelLight::Directional {
            direction: Vec3::new(0.55, -0.9, 0.5),
            diffuse: Vec3::new(1.0, 0.9, 0.74),
            specular: Vec3::ONE,
            intensity: 3.0 * (1.0 - flat),
        },
        ModelLight::Hemispheric {
            direction: Vec3::Y,
            diffuse: Vec3::new(0.52, 0.58, 0.68).lerp(even, flat),
            specular: Vec3::ZERO,
            ground: Vec3::new(0.2, 0.18, 0.16).lerp(even, flat),
            intensity: 1.0,
        },
    ]
}

fn diorama_settings(flat: f32) -> DioramaPostProcessSettings {
    let mini = f64::from(1.0 - flat);
    DioramaPostProcessSettings {
        blur: 9.0 * mini,
        focus_band: 0.1,
        falloff: 0.32,
        near_blur: 1.3,
        mist_density: 0.0,
        mist_max: 0.0,
        sky_mist: 0.0,
        saturation: 1.0 + 0.12 * mini,
        split_tone: 0.5 * mini,
        vignette: 0.6 * mini,
        ..DEFAULT_PASS_SETTINGS
    }
}

/// Turned about the vertical: `profile` is radius and height from the bottom up.
fn lathe(b: &mut ModelBuilder, centre: Vec3, sides: u32, profile: &[[f32; 2]], color: [f32; 4]) {
    let at = |[radius, y]: [f32; 2], i: u32| {
        let a = TAU * i as f32 / sides as f32;
        (centre + Vec3::new(a.cos() * radius, y, a.sin() * radius)).to_array()
    };
    for pair in profile.windows(2) {
        for i in 0..sides {
            let [low, high] = [pair[0], pair[1]];
            if low[0] > 0.0 {
                b.triangle([at(low, i), at(high, i), at(low, i + 1)], color);
            }
            if high[0] > 0.0 {
                b.triangle([at(high, i), at(high, i + 1), at(low, i + 1)], color);
            }
        }
    }
}

/// A ball's profile, squashed to `height` across, from `from` (0 bottom) to 1 (top).
fn ball(radius: f32, height: f32, middle: f32, from: f32) -> Vec<[f32; 2]> {
    (0..=10)
        .map(|i| {
            let a = PI * mix(from, 1.0, i as f32 / 10.0);
            [
                if i == 10 || (i == 0 && from == 0.0) {
                    0.0
                } else {
                    a.sin() * radius
                },
                middle - a.cos() * height * 0.5,
            ]
        })
        .collect()
}

/// Averages the normals that meet at a point where the faces are within
/// about 60 degrees, so round things look round and boxes keep their edges.
fn smooth(mut model: GltfModel) -> GltfModel {
    for primitive in &mut model.primitives {
        let key = |p: &[f32; 3]| p.map(|x| (x * 512.0).round() as i32);
        let mut meeting: HashMap<[i32; 3], Vec<Vec3>> = HashMap::new();
        for (p, n) in primitive.positions.iter().zip(&primitive.normals) {
            meeting.entry(key(p)).or_default().push(Vec3::from(*n));
        }
        for (p, n) in primitive.positions.iter().zip(&mut primitive.normals) {
            let own = Vec3::from(*n);
            let sum: Vec3 = meeting[&key(p)].iter().filter(|m| m.dot(own) > 0.5).sum();
            *n = sum.normalize_or(own).to_array();
        }
    }
    model
}

/// A house `w` by `d`, walls `h` high, with its door to -Z.
fn house([w, d, h]: [f32; 3], wall: u32, roof: [u32; 2], gable: bool) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let trim = paint(0xefe6d2);
    b.cuboid([0.0, 0.15, 0.0], [w + 0.3, 0.3, d + 0.3], paint(0x77746c));
    b.cuboid([0.0, h * 0.5, 0.0], [w, h, d], paint(wall));
    for side in [-1.0f32, 1.0] {
        let count = (w / 1.9) as i32;
        for i in 0..count {
            let x = (i as f32 - (count - 1) as f32 * 0.5) * 1.8;
            if side < 0.0 && i == count / 2 {
                b.cuboid([x, 0.95, side * d * 0.5], [1.05, 1.9, 0.16], paint(0x4d3326));
                b.cuboid([x, 0.12, side * (d * 0.5 + 0.5)], [1.5, 0.24, 1.0], paint(0x9b988e));
                continue;
            }
            b.cuboid([x, h * 0.55, side * d * 0.5], [1.15, 1.25, 0.14], trim);
            b.cuboid([x, h * 0.55, side * d * 0.5], [0.9, 1.0, 0.2], paint(0xf6cf7c));
        }
    }
    let [sunny, shaded] = roof.map(paint);
    let (x, z) = (w * 0.5 + 0.4, d * 0.5 + 0.45);
    if gable {
        let (low, top) = (h - 0.15, h + d * 0.36);
        let p = |sx: f32, y: f32, sz: f32| [sx * x, y, sz * z];
        for (side, color) in [(-1.0, sunny), (1.0, shaded)] {
            // The slope, its underside and the wall under it.
            let slope = [
                p(-side, low, side),
                p(side, low, side),
                p(side, top, 0.0),
                p(-side, top, 0.0),
            ];
            b.quad(slope, color);
            b.quad([slope[3], slope[2], slope[1], slope[0]], color);
            let w = w * 0.5 * side;
            let gable = [[w, h, side * d * 0.5], [w, h, -side * d * 0.5], [w, top - 0.25, 0.0]];
            b.triangle(gable, paint(wall));
        }
        b.cuboid([0.0, top, 0.0], [w + 0.9, 0.16, 0.34], trim);
        b.cuboid([w * 0.24, top, d * 0.16], [0.8, 1.7, 0.8], paint(0x8d4a38));
        b.cuboid([w * 0.24, top + 0.9, d * 0.16], [0.95, 0.16, 0.95], paint(0x3a3330));
    } else {
        b.cuboid([0.0, h + 0.2, 0.0], [2.0 * x, 0.5, 2.0 * z], trim);
        b.cuboid([0.0, h + 0.4, 0.0], [2.0 * x - 0.5, 0.2, 2.0 * z - 0.5], sunny);
        b.cuboid([-w * 0.25, h + 0.9, 0.6], [1.7, 1.1, 1.5], shaded);
        b.cuboid([w * 0.28, h + 0.7, -0.5], [0.9, 0.6, 0.9], paint(0xb9b5a8));
    }
    b
}

fn spruce(height: f32) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    lathe(&mut b, Vec3::ZERO, 8, &[[0.3, 0.0], [0.3, 1.2]], paint(0x5b4030));
    for (i, color) in [0x24513a, 0x2f6446, 0x3d7a54].into_iter().enumerate() {
        let i = i as f32;
        let base = 0.8 + i * height * 0.25;
        let radius = 1.75 - i * 0.48;
        let cone = [[0.0, base + 0.3], [radius, base], [0.0, base + height * 0.42]];
        lathe(&mut b, Vec3::ZERO, 11, &cone, paint(color));
    }
    b
}

fn birch() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    lathe(&mut b, Vec3::ZERO, 8, &[[0.22, 0.0], [0.16, 3.2]], paint(0xe9e4d6));
    for (centre, r, color) in [
        (Vec3::new(0.0, 4.2, 0.0), 1.7, 0xc99a35),
        (Vec3::new(0.8, 5.0, 0.4), 1.15, 0xdcb24c),
        (Vec3::new(-0.7, 5.3, -0.3), 1.0, 0xe6c365),
    ] {
        lathe(&mut b, centre, 12, &ball(r, r * 1.8, 0.0, 0.0), paint(color));
    }
    b
}

/// A car along +Z.
fn car(body: u32) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    b.cuboid([0.0, 0.62, 0.0], [1.7, 0.6, 3.7], paint(body));
    b.cuboid([0.0, 1.12, -0.2], [1.45, 0.5, 1.9], paint(0x2c3a42));
    b.cuboid([0.0, 1.4, -0.25], [1.4, 0.12, 1.4], paint(body));
    for (x, z) in [(-0.8, 1.15), (0.8, 1.15), (-0.8, -1.15), (0.8, -1.15)] {
        b.cuboid([x, 0.36, z], [0.3, 0.72, 0.72], paint(0x24211f));
    }
    b
}

/// A figure facing +Z without its legs: coat, scarf, arms, head and hat.
fn figure(coat: u32, hat: u32, skin: u32) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let coat = paint(coat);
    let body = [[0.0, 0.75], [0.62, 0.78], [0.6, 1.2], [0.42, 1.85], [0.0, 1.95]];
    lathe(&mut b, Vec3::ZERO, 14, &body, coat);
    lathe(&mut b, Vec3::ZERO, 14, &ball(0.47, 0.34, 1.9, 0.0), paint(0xf1e3c6));
    for side in [-1.0, 1.0] {
        lathe(
            &mut b,
            Vec3::new(side * 0.62, 0.0, 0.05),
            10,
            &ball(0.2, 1.0, 1.36, 0.0),
            coat,
        );
        lathe(
            &mut b,
            Vec3::new(side * 0.64, 0.0, 0.1),
            8,
            &ball(0.15, 0.3, 0.86, 0.0),
            paint(skin),
        );
        lathe(
            &mut b,
            Vec3::new(side * 0.2, 0.0, 0.58),
            8,
            &ball(0.075, 0.17, 2.44, 0.0),
            paint(0x241c1a),
        );
    }
    lathe(&mut b, Vec3::ZERO, 16, &ball(0.63, 1.16, 2.45, 0.0), paint(skin));
    lathe(
        &mut b,
        Vec3::new(0.0, 0.0, 0.63),
        8,
        &ball(0.09, 0.14, 2.32, 0.0),
        paint(skin),
    );
    lathe(
        &mut b,
        Vec3::new(0.0, 0.0, -0.03),
        16,
        &ball(0.7, 1.24, 2.5, 0.52),
        paint(hat),
    );
    lathe(
        &mut b,
        Vec3::new(0.0, 0.0, -0.03),
        10,
        &ball(0.2, 0.36, 3.2, 0.0),
        paint(0xfaf3e2),
    );
    b
}

/// A leg hanging from its hip.
fn leg() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    b.cuboid([0.0, -0.32, 0.0], [0.32, 0.7, 0.34], paint(0x39414f));
    b.cuboid([0.0, -0.72, 0.09], [0.36, 0.2, 0.56], paint(0x2b2220));
    b
}

fn place(x: f32, z: f32, turn: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, 0.0, z)) * Mat4::from_rotation_y(turn)
}

/// Everything that stands still. North is +Z, east +X; the layout follows
/// the Kurjankoski town plan round its roundabout.
fn village(town_hall: bool) -> GltfModel {
    let mut b = ModelBuilder::new();
    b.cuboid([0.0, -1.0, 0.0], [900.0, 2.0, 900.0], paint(0x8fa468));
    let mut slab = |x: f32, z: f32, w: f32, d: f32, top: f32, color: u32| {
        b.cuboid([x, top * 0.5, z], [w, top, d], paint(color));
    };
    // The river, the lake and their banks.
    slab(25.0, 0.0, 14.5, 260.0, 0.06, 0xb9a57c);
    slab(25.0, 0.0, 12.0, 260.0, 0.1, 0x4d92ab);
    slab(45.0, -48.0, 50.0, 34.5, 0.06, 0xb9a57c);
    slab(44.0, -48.0, 48.0, 32.0, 0.1, 0x4d92ab);
    // Kerbs under the roads, so the roads sit in the ground.
    let roads = [
        (0.0, 0.0, 175.0, 6.0),
        (-8.0, 0.0, 6.0, 115.0),
        (-39.0, -18.0, 70.0, 4.0),
        (52.0, 6.0, 4.0, 64.0),
        (-39.0, 28.0, 65.0, 4.0),
        (-61.0, 5.0, 4.0, 46.0),
    ];
    for (i, (x, z, w, d)) in roads.into_iter().enumerate() {
        let lift = i as f32 * 0.004;
        slab(x, z, w + 1.6, d + 1.6, 0.2 + lift, 0xbdb39b);
        slab(x, z, w, d, 0.3 + lift, 0x666a6c);
    }
    for i in -21..21 {
        let x = i as f32 * 4.0;
        if (x + 8.0).abs() > 9.5 {
            slab(x, 0.0, 2.0, 0.22, 0.36, 0xf3e6c3);
        }
    }
    let disc = |r: f32, top: f32| [[r, 0.0], [r, top], [0.0, top]];
    for (r, top, color) in [
        (9.8, 0.34, 0xbdb39b),
        (9.0, 0.4, 0x666a6c),
        (4.9, 0.6, 0xcfc6ae),
        (4.4, 0.7, 0x7d9c55),
    ] {
        lathe(&mut b, Vec3::new(-8.0, 0.0, 0.0), 48, &disc(r, top), paint(color));
    }
    // The forecourt before the town hall and the shops.
    b.cuboid([-29.0, 0.12, 11.6], [32.0, 0.24, 5.0], paint(0xc9bfa8));
    b.append(&birch(), place(-8.0, 0.0, 0.4));

    let slate = [0x4b565c, 0x3e484e];
    let rust = [0xa65a41, 0x8d4734];
    let red = 0xa44a38;
    let cream = 0xe3d0a4;
    for (x, z, size, wall, roof, gable, turn) in [
        // Kunnantalo, Alko, Ruokakauppa, Kirpputori, Pubi.
        (
            TOWN_HALL.0,
            TOWN_HALL.1,
            [9.0, 6.0, 5.0],
            0xbcb6a6,
            [0x7d8385, 0x969a98],
            false,
            0,
        ),
        (-31.0, 18.0, [7.0, 5.0, 3.4], 0xd8a94e, slate, false, 0),
        (-39.5, 18.0, [8.0, 5.5, 3.6], cream, rust, false, 0),
        (-48.0, -10.0, [7.5, 5.0, 3.0], red, slate, true, 2),
        (-20.0, -11.0, [7.0, 5.0, 3.0], cream, rust, true, 2),
        // Sanomat, Uimahalli, Koulu, Terveyskeskus.
        (8.0, 13.0, [7.5, 5.0, 4.0], red, slate, true, 0),
        (7.0, 38.0, [8.0, 6.0, 4.0], 0x8fb3b5, [0xe5dcc4, 0xb9b5a8], false, 0),
        (-21.0, -29.0, [9.0, 6.0, 4.5], cream, rust, true, 0),
        (-46.0, -29.0, [9.0, 5.5, 3.6], 0xe9e2d2, [0x7d8385, 0x969a98], false, 0),
        // Oma koti, Huoltoasema, Rakennusliike, Minigolf.
        (-69.0, -31.0, [6.0, 5.0, 3.0], 0xd8a94e, rust, true, 0),
        (-70.0, 10.0, [6.0, 5.0, 3.0], red, slate, true, 3),
        (-60.0, 36.0, [8.0, 5.0, 3.4], cream, slate, true, 0),
        (-29.0, 38.0, [6.0, 4.5, 2.6], 0x8fb3b5, rust, true, 0),
        // Kesämökki, Edustussauna, Tehdashallit, Rautatieasema.
        (10.0, -34.0, [6.0, 5.0, 3.0], red, slate, true, 1),
        (37.0, 46.0, [6.0, 5.0, 3.0], 0x7d5138, slate, true, 1),
        (63.0, -20.0, [10.0, 7.0, 5.0], cream, slate, false, 0),
        (-17.0, -43.0, [8.0, 5.0, 3.6], 0xd8a94e, rust, true, 0),
    ] {
        if town_hall || (x, z) != TOWN_HALL {
            b.append(&house(size, wall, roof, gable), place(x, z, turn as f32 * FRAC_PI_2));
        }
    }
    for (x, z, turn, color) in [
        (-26.0, 11.8, 0.1, 0x9c3b32),
        (-37.0, 11.6, 3.2, 0x2f7fa8),
        (-30.0, -1.6, -FRAC_PI_2, 0x86604a),
        (-60.0, 14.0, 0.0, 0x4f7a55),
        (-9.4, 30.0, PI, 0xe2d6bb),
    ] {
        b.append(&car(color), place(x, z, turn));
    }
    // Trees at fixed pseudo-random places, clear of roads, water and houses.
    let mut seed = 732u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };
    let taken = |x: f32, z: f32| {
        roads
            .iter()
            .any(|&(rx, rz, w, d)| (x - rx).abs() < w * 0.5 + 3.2 && (z - rz).abs() < d * 0.5 + 3.2)
            || (x - 25.0).abs() < 9.5
            || (18.0..71.0).contains(&x) && z < -29.0
            || (x + 29.0).abs() < 19.0 && (8.0..23.0).contains(&z)
            || (x + 34.0).abs() < 20.0 && (-34.0..-5.0).contains(&z)
            || (x - 8.0).abs() < 7.0 && (8.0..18.0).contains(&z)
            || (x + 8.0).hypot(z) < 12.0
    };
    for _ in 0..420 {
        let (x, z) = (random() * 210.0 - 105.0, random() * 150.0 - 75.0);
        let (kind, height, turn) = (random(), 5.0 + random() * 3.0, random() * TAU);
        if taken(x, z) {
            continue;
        }
        let tree = if kind < 0.8 { spruce(height) } else { birch() };
        b.append(&tree, place(x, z, turn));
    }
    smooth(b.build("village"))
}

/// Somebody walking a closed round.
struct Walker {
    body: ModelHandle,
    round: Vec<Vec3>,
    offset: f32,
    speed: f32,
}

impl Walker {
    /// Where they are after `time` seconds and which way they face.
    fn at(&self, time: f32) -> (Vec3, f32) {
        let legs = || (0..self.round.len()).map(|i| (self.round[i], self.round[(i + 1) % self.round.len()]));
        let total: f32 = legs().map(|(a, b)| a.distance(b)).sum();
        let mut left = (self.offset + time * self.speed).rem_euclid(total);
        for (a, b) in legs() {
            let length = a.distance(b);
            if left <= length {
                let way = (b - a) / length;
                return (a + way * left, way.x.atan2(way.z));
            }
            left -= length;
        }
        (self.round[0], 0.0)
    }
}

struct Scene {
    models: ModelRenderer,
    village: ModelHandle,
    leg: ModelHandle,
    /// The town hall's own model by level of detail, when one is given, and
    /// the level drawn last.
    town_hall: Vec<ModelHandle>,
    level: usize,
    walkers: Vec<Walker>,
    hdr: HdrTarget,
    diorama: DioramaPostProcess,
    post: ImageProcessingPostProcess,
    fxaa: FxaaPostProcess,
    shadowed: bool,
}

impl Scene {
    fn new(gpu: &Gpu, format: wgpu::TextureFormat, town_hall: &[GltfModel]) -> Self {
        let mut models = ModelRenderer::new(gpu, HDR_FORMAT);
        models.set_packed_occlusion(true);
        let mut upload = |model: &GltfModel| models.upload(gpu, model, |_| ModelMaterialMode::Lit);
        let village = upload(&village(town_hall.is_empty()));
        let leg = upload(&leg().build("leg"));
        let town_hall = town_hall.iter().map(&mut upload).collect();
        let bodies = [
            (0xc8503c, 0x2f7f86, 0xf0c19c),
            (0x2f7f86, 0xe0a23a, 0xc98f68),
            (0x5a4d86, 0xc8503c, 0x8a5a40),
            (0x6d8f4e, 0xefe3c8, 0xf0c19c),
            (0xd99a35, 0x5a4d86, 0x6a4232),
        ]
        .map(|(coat, hat, skin)| upload(&smooth(figure(coat, hat, skin).build("figure"))));
        // Rounds along the pavements, clear of houses, cars and the roundabout.
        let rounds: [&[[f32; 2]]; 5] = [
            &[[-44.5, 8.8], [-13.6, 9.8], [-13.6, 14.2], [-44.5, 14.2]],
            &[[-56.5, 4.2], [-19.0, 4.2], [-12.8, 9.6], [-12.8, 24.5], [-56.5, 24.5]],
            &[
                [-56.5, -4.2],
                [-19.0, -4.2],
                [-13.0, -9.4],
                [-13.0, -15.0],
                [-56.5, -15.0],
            ],
            &[[2.3, 4.2], [15.5, 4.2], [15.5, 24.0], [2.3, 24.0]],
            &[[-52.0, -21.6], [-13.0, -21.6], [-13.0, -20.4], [-52.0, -20.4]],
        ];
        let walkers = (0..18)
            .map(|i| {
                let mut round = rounds[i % rounds.len()].to_vec();
                if i % 2 == 1 {
                    round.reverse();
                }
                Walker {
                    body: bodies[(i * 3 + i / 5) % bodies.len()],
                    round: round.into_iter().map(|[x, z]| Vec3::new(x, 0.3, z)).collect(),
                    offset: i as f32 * 17.3,
                    speed: 2.6 + (i % 4) as f32 * 0.35,
                }
            })
            .collect();
        let mut diorama = DioramaPostProcess::new(DEFAULT_PASS_SETTINGS);
        diorama.enable();
        Self {
            models,
            village,
            leg,
            town_hall,
            level: 0,
            walkers,
            hdr: HdrTarget::new(gpu, 1, 1),
            diorama,
            post: ImageProcessingPostProcess::new(gpu, format),
            fxaa: FxaaPostProcess::new(gpu, format),
            shadowed: false,
        }
    }

    /// Everything to draw, with heights scaled by `height`.
    fn draws(&self, time: f32, height: f32) -> Vec<ModelDraw> {
        let sink = Mat4::from_scale(Vec3::new(SCALE, SCALE * height, SCALE));
        let mut draws = Vec::new();
        let mut add = |model: ModelHandle, world: Mat4| {
            draws.extend((0..self.models.primitive_count(model)).map(|i| ModelDraw::new(model, i, sink * world)));
        };
        add(self.village, Mat4::IDENTITY);
        if let Some(&model) = self.town_hall.get(self.level) {
            // glTF is right-handed and the engine left-handed: mirrored in
            // x, as Babylon's `__root__` does, the front stays to -Z.
            let size = Vec3::new(-TOWN_HALL_SIZE, TOWN_HALL_SIZE, TOWN_HALL_SIZE);
            add(
                model,
                place(TOWN_HALL.0 - 0.5, TOWN_HALL.1 + 1.6, 0.0) * Mat4::from_scale(size),
            );
        }
        for walker in &self.walkers {
            let (position, facing) = walker.at(time);
            let step = (time * walker.speed * 2.6 + walker.offset).sin();
            let stand = Mat4::from_translation(position + Vec3::Y * step.abs() * 0.08) * Mat4::from_rotation_y(facing);
            add(walker.body, stand);
            for side in [-1.0, 1.0] {
                let hip = Mat4::from_translation(Vec3::new(side * 0.25, 0.82, 0.0));
                add(self.leg, stand * hip * Mat4::from_rotation_x(side * step * 0.6));
            }
        }
        draws
    }

    /// Records a frame at `blend` into `output`.
    fn record(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        size: (u32, u32),
        (look, blend, time): (Look, f32, f32),
    ) {
        let view = View::at(look, blend, size.0 as f32 / size.1.max(1) as f32);
        // The village starts to sink once the camera is on its way up, and
        // loses its light and shadow as it goes.
        let sunk = smoothstep(0.25, 1.0, blend);
        let flat = smoothstep(0.3, 1.0, blend);
        let shadowed = flat < 1.0;
        if shadowed || self.shadowed {
            let reach = look.reach * SCALE;
            self.models.set_shadow(
                gpu,
                shadowed.then(|| ModelShadow {
                    light: 0,
                    center: look.target * SCALE,
                    radius: reach * 3.2,
                    resolution: 4096,
                    softness: 2.0,
                    light_angle: 0.03,
                }),
            );
            self.shadowed = shadowed;
        }
        self.models.set_lights(lights(flat));
        let width = TOWN_HALL_WIDTH * TOWN_HALL_SIZE * SCALE * size.1 as f32 / (2.0 * view.reach);
        self.level = level(width, self.level, self.town_hall.len());
        let draws = self.draws(time, mix(1.0, FLAT_HEIGHT, sunk));
        self.models
            .prepare(gpu, view.view_proj, view.camera.position, &draws, &[]);
        self.hdr.resize(gpu, size.0, size.1);
        {
            let mut pass = begin_main_pass(encoder, &self.hdr.color, &self.hdr.depth, wgpu::Color::BLACK);
            self.models.draw_opaque(&mut pass);
        }
        // The pass reads depth as a perspective camera's, so it has to be
        // done by the time the projection is orthographic: its settings
        // are neutral there.
        let painted = if flat < 1.0 {
            let mut settings = diorama_settings(flat);
            // Ranges in village units, however far the camera backs away.
            settings.lens = f64::from((view.camera.fov_y * 0.5).tan() / (LENS * 0.5).tan());
            self.diorama.set(settings);
            let input = PassInput::scene(&self.hdr, &view.camera);
            self.diorama.apply(gpu, encoder, input, f64::from(view.distance), None)
        } else {
            None
        };
        let config = ImageProcessingConfiguration::default();
        let image = self.fxaa.input(gpu, size);
        self.hdr
            .resolve_through(gpu, encoder, &self.post, &config, painted, image);
        self.fxaa.apply(encoder, output);
    }
}

const START: Look = Look {
    target: Vec3::new(-20.0, 0.0, 9.0),
    yaw: -0.6,
    reach: 15.0,
};

/// The first look: closer, at the town hall, when it has its own model.
fn first_look(town_hall: bool) -> Look {
    if town_hall {
        Look {
            target: Vec3::new(TOWN_HALL.0, 1.0, TOWN_HALL.1 - 1.5),
            yaw: -0.75,
            reach: 9.5,
        }
    } else {
        START
    }
}

struct Village {
    town_hall: Vec<GltfModel>,
    scene: Option<Scene>,
    look: Look,
    time: f32,
    blend: f32,
    map: bool,
    drag: Option<Option<[f64; 2]>>,
    closed: bool,
}

impl HostApp for Village {
    fn ready(&mut self, gpu: &Gpu, _window: &Arc<Window>, format: wgpu::TextureFormat) {
        self.scene = Some(Scene::new(gpu, format, &self.town_hall));
    }

    fn window_event(&mut self, _window: &Window, event: &WindowEvent) {
        match event {
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && !event.repeat => {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Space | KeyCode::Tab) => self.map = !self.map,
                    PhysicalKey::Code(KeyCode::Escape) => self.closed = true,
                    _ => {}
                }
            }
            WindowEvent::MouseInput { state, button, .. } if *button == MouseButton::Left => {
                self.drag = (*state == ElementState::Pressed).then_some(None);
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(last) = &mut self.drag {
                    let now = [position.x, position.y];
                    if let Some(before) = last.replace(now) {
                        self.look.yaw += (now[0] - before[0]) as f32 * 0.005;
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                self.look.reach = (self.look.reach * 0.9f32.powf(lines)).clamp(6.0, 50.0);
            }
            _ => {}
        }
    }

    fn frame(&mut self, frame: Frame<'_>) {
        self.time += frame.dt;
        let step = frame.dt / SWITCH_SECONDS;
        self.blend = (self.blend + if self.map { step } else { -step }).clamp(0.0, 1.0);
        let Some(scene) = &mut self.scene else { return };
        let mut encoder = frame
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let size = (frame.size[0], frame.size[1]);
        let now = (self.look, self.blend, self.time);
        scene.record(frame.gpu, &mut encoder, frame.view, size, now);
        frame.gpu.queue.submit([encoder.finish()]);
    }

    fn should_exit(&self) -> bool {
        self.closed
    }

    fn failed(&mut self, error: &str) {
        eprintln!("flat_village: {error}");
    }
}

/// The scripted run: the miniature, the map, the miniature from another
/// side, and the map again from there. Seconds and the blend to go to.
const SCRIPT: [(f32, f32); 5] = [(2.0, 0.0), (3.6, 1.0), (3.6, 0.0), (3.2, 1.0), (1.8, 0.0)];
/// The zoom's run: out and in as a miniature, then as a map.
const ZOOM_SCRIPT: [(f32, f32); 3] = [(9.0, 0.0), (9.0, 1.0), (1.8, 0.0)];
/// How far the zoom's run goes out.
const ZOOM_OUT: f32 = 5.0;

fn script(zoom: bool) -> &'static [(f32, f32)] {
    if zoom { &ZOOM_SCRIPT } else { &SCRIPT }
}

fn scripted(mut look: Look, time: f32, zoom: bool) -> (Look, f32) {
    let mut start = 0.0;
    let mut from = 0.0;
    let mut blend = 0.0;
    for &(length, to) in script(zoom) {
        if time >= start {
            blend = mix(from, to, ((time - start) / SWITCH_SECONDS).clamp(0.0, 1.0));
        }
        start += length;
        from = to;
    }
    if zoom {
        // Out over three seconds, a rest, and in again, once in each view.
        let t = time % ZOOM_SCRIPT[0].0;
        let out = smoothstep(1.5, 4.5, t) - smoothstep(5.5, 8.5, t);
        look.reach *= ZOOM_OUT.powf(out);
    } else {
        look.yaw += time * 0.09;
    }
    (look, blend)
}

/// Writes the scripted run's frames, or only those named in
/// `FLAT_VILLAGE_FRAMES` (numbers with commas).
fn film(size: &str, town_hall: &[GltfModel]) -> Result<(), String> {
    let (w, h) = size
        .split_once('x')
        .ok_or("FLAT_VILLAGE_VIDEO takes a size, such as 1280x720")?;
    let number = |s: &str| s.parse::<u32>().map_err(|e| format!("{s}: {e}"));
    let size = (number(w)?, number(h)?);
    let zoom = std::env::var("FLAT_VILLAGE_ZOOM").is_ok();
    let frames: Vec<u32> = match std::env::var("FLAT_VILLAGE_FRAMES") {
        Ok(list) => list.split(',').map(number).collect::<Result<_, _>>()?,
        Err(_) => {
            let seconds: f32 = script(zoom).iter().map(|s| s.0).sum();
            (0..(seconds * VIDEO_RATE as f32) as u32).collect()
        }
    };
    let gpu = Gpu::headless().map_err(|e| e.to_string())?;
    eprintln!("flat_village: {}, {} frames", gpu.describe(), frames.len());
    let mut scene = Scene::new(&gpu, OFFSCREEN_FORMAT, town_hall);
    let mut out = std::io::stdout().lock();
    for frame in frames {
        let time = frame as f32 / VIDEO_RATE as f32;
        let (look, blend) = scripted(first_look(!town_hall.is_empty()), time, zoom);
        let color = output_texture(&gpu, size.0, size.1);
        let view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        scene.record(&gpu, &mut encoder, &view, size, (look, blend, time));
        let pixels = read_back(&gpu, encoder, &color, size.0, size.1);
        out.write_all(&pixels).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// `FLAT_VILLAGE_TOWN_HALL`'s models.
fn town_hall() -> Result<Vec<GltfModel>, String> {
    let paths = std::env::var("FLAT_VILLAGE_TOWN_HALL").unwrap_or_default();
    let load = |path: &str| {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        GltfModel::from_glb(&bytes).map_err(|e| format!("{path}: {e}"))
    };
    paths.split(';').filter(|p| !p.is_empty()).map(load).collect()
}

fn run() -> Result<(), String> {
    let town_hall = town_hall()?;
    if let Ok(size) = std::env::var("FLAT_VILLAGE_VIDEO") {
        return film(&size, &town_hall);
    }
    host::run(
        HostConfig {
            title: "Flat village: Space switches between 3D and the map".into(),
            ..HostConfig::default()
        },
        Village {
            look: first_look(!town_hall.is_empty()),
            town_hall,
            scene: None,
            time: 0.0,
            blend: 0.0,
            map: false,
            drag: None,
            closed: false,
        },
    )
}

fn main() {
    if let Err(e) = run() {
        eprintln!("flat_village: {e}");
        std::process::exit(1);
    }
}
