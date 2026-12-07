//! SHAG `src/engine/rendering/InteriorRooms.ts`: rooms behind windows
//! ("interior mapping"). A flat quad on a window's glass shows a little
//! room behind it (back wall, side walls, floor and ceiling), found per
//! pixel by casting the view ray into a box behind the glass, so the room
//! shifts with the view like a real one. Pixel art rooms come from an
//! atlas, one row per room and five faces per row (back, left, right,
//! floor, ceiling); which room a window shows is a hash of where it is.
//!
//! The plugin replaces the material's diffuse colour before lighting, so
//! the room takes the window's lightmap like the wall round it; a lit room
//! adds its own light after lighting, by `glow` (for example the clock's
//! lamp level).
//!
//! What changed: there are no material plugins. [`InteriorRooms::attach`]
//! keeps which materials took it (by the caller's id) and their looks;
//! [`InteriorRooms::uniforms`] is a plugin's `bindForSubMesh` (`roomParams`,
//! `roomEmit`, `roomClock`, `roomHours`), and [`INTERIOR_ROOMS_WGSL`] its
//! WGSL code as functions. Not drawn yet: SHAGGER's world shader has no
//! hooks for it (the diffuse update before lighting and the light added
//! before the fog). A material counts as having the plugin when this
//! `InteriorRooms` attached it (Babylon asks the material).

use std::collections::{BTreeMap, HashSet};

use shagger_shared::effects::flutter::{MaterialClass, PluginTarget};

use crate::core::color::Rgb;

/// `RoomLook`: how a window's room is lit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomLook {
    /// Light the room gives off itself (0 for a dark room).
    pub emit: Rgb,
    /// Daylight reaching the room through the window, 0..1.
    pub daylight: f64,
    /// Glass over the room, 0 (none: broken) .. 1.
    pub glass: f64,
}

/// `ROOM_LOOKS`.
#[must_use]
pub fn room_looks() -> BTreeMap<String, RoomLook> {
    let look = |emit, daylight, glass| RoomLook { emit, daylight, glass };
    [
        ("dark", look([0.0, 0.0, 0.0], 0.55, 1.0)),
        ("broken", look([0.0, 0.0, 0.0], 0.45, 0.0)),
        ("lit", look([1.0, 0.78, 0.48], 0.8, 0.7)),
        ("candle", look([0.75, 0.42, 0.18], 0.6, 0.8)),
        ("fluor", look([0.7, 0.92, 0.76], 0.8, 0.7)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// `RoomShared`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomShared {
    /// Room depth behind the glass, world units.
    pub depth: f64,
    /// Scale of lit rooms' own light.
    pub glow: f64,
    /// Rooms in the atlas (rows).
    pub rooms: f64,
    /// The clock's hour (0..24) for windows that keep their own hours: each
    /// lit window comes on at its own time between `on[0]` and `on[1]` and
    /// goes dark at its own time between `off[0]` and `off[1]` (past
    /// midnight as 24 and up). Negative: every lit window stays lit.
    pub hour: f64,
    pub on: [f64; 2],
    pub off: [f64; 2],
}

impl Default for RoomShared {
    fn default() -> Self {
        Self {
            depth: 48.0,
            glow: 1.0,
            rooms: 8.0,
            hour: -1.0,
            on: [17.5, 20.5],
            off: [23.0, 27.0],
        }
    }
}

/// A plugin's uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomUniforms {
    /// x depth, y daylight, z rooms, w glass.
    pub room_params: [f64; 4],
    pub room_emit: [f64; 3],
    /// x hour (negative: always lit), y z first and last switch-on, w
    /// first switch-off.
    pub room_clock: [f64; 4],
    /// Last switch-off.
    pub room_hours: f64,
}

/// `InteriorRoomPlugin.bindForSubMesh`'s numbers.
#[must_use]
pub fn room_uniforms(look: &RoomLook, shared: &RoomShared) -> RoomUniforms {
    RoomUniforms {
        room_params: [shared.depth, look.daylight, shared.rooms, look.glass],
        room_emit: look.emit.map(|c| c * shared.glow),
        room_clock: [shared.hour, shared.on[0], shared.on[1], shared.off[0]],
        room_hours: shared.off[1],
    }
}

/// `InteriorRooms`: puts rooms behind the windows of the given meshes.
#[derive(Debug, Clone, Default)]
pub struct InteriorRooms {
    pub shared: RoomShared,
    plugins: Vec<(u64, RoomLook)>,
    attached: HashSet<u64>,
}

impl InteriorRooms {
    /// `new InteriorRooms(atlas)` (the atlas is bound by the renderer).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `attach(meshes, stateOf, looks)`: attach to each mesh's material
    /// that `state_of` (given the mesh's index) names a room state for, a
    /// key of `looks` ([`room_looks`] by default); others are left alone.
    /// Returns how many materials took it.
    pub fn attach(
        &mut self,
        meshes: &[PluginTarget],
        mut state_of: impl FnMut(usize) -> Option<String>,
        looks: Option<&BTreeMap<String, RoomLook>>,
    ) -> usize {
        let defaults;
        let looks = match looks {
            Some(looks) => looks,
            None => {
                defaults = room_looks();
                &defaults
            }
        };
        let mut count = 0;
        let mut done = HashSet::new();
        for (i, mesh) in meshes.iter().enumerate() {
            let Some((id, class)) = mesh.material else {
                continue;
            };
            if !done.insert(id) {
                continue;
            }
            let state = state_of(i).filter(|s| !s.is_empty());
            let Some(look) = state.and_then(|s| looks.get(&s)) else {
                continue;
            };
            if class != MaterialClass::Standard || self.attached.contains(&id) {
                continue;
            }
            self.attached.insert(id);
            self.plugins.push((id, *look));
            count += 1;
        }
        count
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.plugins.len()
    }

    /// The materials that took it and their looks, in order.
    #[must_use]
    pub fn plugins(&self) -> &[(u64, RoomLook)] {
        &self.plugins
    }

    /// The uniforms material `id` binds now, if it took the rooms.
    #[must_use]
    pub fn uniforms(&self, id: u64) -> Option<RoomUniforms> {
        self.plugins
            .iter()
            .find(|p| p.0 == id)
            .map(|(_, look)| room_uniforms(look, &self.shared))
    }

    /// [`RoomUniforms`] as the WGSL's `RoomUniforms` struct (three vec4s:
    /// params, emit with the last switch-off in w, clock).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn gpu_uniforms(u: &RoomUniforms) -> [[f32; 4]; 3] {
        let f = |v: f64| v as f32;
        [
            u.room_params.map(f),
            [f(u.room_emit[0]), f(u.room_emit[1]), f(u.room_emit[2]), f(u.room_hours)],
            u.room_clock.map(f),
        ]
    }
}

/// The plugin's fragment code as WGSL functions. A world surface with a
/// room, with `atlas` and `atlas_sampler` bound and `room` its
/// [`InteriorRooms::gpu_uniforms`]:
///
/// - before lighting (`CUSTOM_FRAGMENT_UPDATE_DIFFUSE`):
///   `let seen = room_color(room, atlas, atlas_sampler, diffuse_uv, position, normalize(position - eye), dpdx(position), dpdy(position), dpdx(diffuse_uv), dpdy(diffuse_uv));`
///   then `base = room_diffuse(room, seen, base)`;
/// - before the fog (`CUSTOM_FRAGMENT_BEFORE_FOG`):
///   `color = room_emit(room, seen, position, color)`.
pub const INTERIOR_ROOMS_WGSL: &str = r"
struct RoomUniforms {
    // x depth, y daylight, z rooms, w glass
    params: vec4f,
    // rgb emit, w last switch-off
    emit: vec4f,
    // x hour (negative: always lit), y z first and last switch-on, w first switch-off
    clock: vec4f,
};
fn room_hash(p: vec3f) -> f32 {
    return fract(sin(dot(p, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
}
fn room_lit_now(room: RoomUniforms, p: vec3f) -> f32 {
    if room.clock.x < 0.0 {
        return 1.0;
    }
    let cell = floor(p / 96.0);
    let on_at = mix(room.clock.y, room.clock.z, room_hash(cell + vec3f(3.1, 7.7, 1.3)));
    let off_at = mix(room.clock.w, room.emit.w, room_hash(cell + vec3f(9.4, 2.2, 5.8)));
    let t = select(room.clock.x, room.clock.x + 24.0, room.clock.x < 12.0);
    return select(0.0, 1.0, t >= on_at && t < off_at);
}
fn room_face(room: RoomUniforms, atlas: texture_2d<f32>, atlas_sampler: sampler, column: f32, row: f32, f: vec2f) -> vec3f {
    let uv = vec2f((column + clamp(f.x, 0.001, 0.999)) / 5.0, 1.0 - (row + 1.0 - clamp(f.y, 0.001, 0.999)) / room.params.z);
    return textureSampleLevel(atlas, atlas_sampler, uv, 0.0).rgb;
}
// The room seen through this pixel of the glass (rgb) and how squarely the
// glass is seen (a); uv on the quad, p world, v eye-to-p
fn room_color(room: RoomUniforms, atlas: texture_2d<f32>, atlas_sampler: sampler, uv: vec2f, pw: vec3f, v: vec3f, dpx: vec3f, dpy: vec3f, dux: vec2f, duy: vec2f) -> vec4f {
    var n = normalize(cross(dpx, dpy));
    if dot(n, v) > 0.0 {
        n = -n;
    }
    let dpy_perp = cross(dpy, n);
    let dpx_perp = cross(n, dpx);
    let det = dot(dpx, dpy_perp);
    let gu = (dpy_perp * dux.x + dpx_perp * duy.x) / det;
    let gv = (dpy_perp * dux.y + dpx_perp * duy.y) / det;
    // Room space: x across, y up, z into the room (0 at the glass, 1 at the back)
    let up = select(1.0, -1.0, gv.y < 0.0);
    let p = vec3f(fract(uv.x), select(1.0 - fract(uv.y), fract(uv.y), up > 0.0), 0.0);
    let d = vec3f(dot(gu, v), dot(gv, v) * up, max(dot(v, -n), 1e-3) / room.params.x);
    let facing = abs(dot(v, n));
    let t3 = vec3f(
        select(p.x / max(-d.x, 1e-5), (1.0 - p.x) / max(d.x, 1e-5), d.x > 0.0),
        select(p.y / max(-d.y, 1e-5), (1.0 - p.y) / max(d.y, 1e-5), d.y > 0.0),
        1.0 / d.z,
    );
    let t = min(t3.x, min(t3.y, t3.z));
    let h = p + d * t;
    let row = floor(room_hash(floor(pw / 96.0)) * room.params.z);
    // Every face sampled, then picked: sampling stays in uniform control flow
    let back = room_face(room, atlas, atlas_sampler, 0.0, row, h.xy);
    let left = room_face(room, atlas, atlas_sampler, 1.0, row, vec2f(1.0 - h.z, h.y));
    let right = room_face(room, atlas, atlas_sampler, 2.0, row, vec2f(h.z, h.y));
    let floor_c = room_face(room, atlas, atlas_sampler, 3.0, row, vec2f(h.x, h.z));
    let ceiling = room_face(room, atlas, atlas_sampler, 4.0, row, vec2f(h.x, 1.0 - h.z));
    var c: vec3f;
    if t == t3.z {
        c = back;
    } else if t == t3.x {
        c = select(right, left, d.x < 0.0) * 0.8;
    } else {
        c = select(ceiling * 0.86, floor_c * 0.72, d.y < 0.0);
    }
    // Deeper is darker; a sash bar across the middle of the glass
    c = c * mix(1.0, 0.55, h.z);
    if abs(p.y - 0.5) < 0.025 {
        c = vec3f(0.16, 0.13, 0.11);
    }
    return vec4f(c, facing);
}
// The diffuse colour with the room in it (before lighting)
fn room_diffuse(room: RoomUniforms, seen: vec4f, base: vec4f) -> vec4f {
    let fresnel = pow(1.0 - seen.a, 3.0);
    let glass = room.params.w;
    return vec4f(mix(seen.rgb * room.params.y, base.rgb, glass * (0.18 + 0.5 * fresnel)), base.a);
}
// The lit colour with the room's own light added (before the fog)
fn room_emit(room: RoomUniforms, seen: vec4f, pw: vec3f, color: vec4f) -> vec4f {
    let glass = room.params.w;
    return vec4f(color.rgb + seen.rgb * room.emit.rgb * room_lit_now(room, pw) * (1.0 - glass * 0.2), color.a);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::effect_mesh::validate_wgsl;

    #[test]
    fn the_wgsl_validates() {
        validate_wgsl(INTERIOR_ROOMS_WGSL);
    }

    #[test]
    fn lit_standard_windows_take_rooms() {
        let t = |id, class| PluginTarget {
            material: Some((id, class)),
        };
        let mut rooms = InteriorRooms::new();
        let meshes = [
            t(1, MaterialClass::Standard),
            t(1, MaterialClass::Standard),
            t(2, MaterialClass::Pbr),
            t(3, MaterialClass::Standard),
            PluginTarget { material: None },
            t(4, MaterialClass::Standard),
        ];
        let states = ["lit", "dark", "lit", "nope", "lit", ""];
        let count = rooms.attach(&meshes, |i| Some(states[i].to_owned()), None);
        assert_eq!(count, 1);
        assert_eq!(rooms.attach(&meshes, |_| Some("dark".into()), None), 2);
        rooms.shared.glow = 2.0;
        let u = rooms.uniforms(1).expect("attached");
        assert_eq!(u.room_emit, [2.0, 1.56, 0.96]);
        assert_eq!(u.room_params, [48.0, 0.8, 8.0, 0.7]);
        assert_eq!(rooms.uniforms(3).map(|u| u.room_params[3]), Some(1.0));
    }
}
