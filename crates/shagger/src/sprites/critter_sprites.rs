//! SHAG `src/engine/sprites/CritterSprites.ts`: critters, small animated
//! pixel-art sprites that live in a map and react to a threat (the player):
//! birds perched on wires that fly off when it comes near and come back
//! later, strays and rats that wander round their spot and run from it, and
//! paper that lies still in calm air and tumbles along with the wind. Every
//! critter is a camera-facing quad of one sheet frame, mirrored when it
//! moves to the viewer's left; all of them are one mesh and one draw, moved
//! on the CPU each frame (they are few, hundreds at most).
//!
//! Light comes from the caller's light source, like `ScatterSprites`,
//! refreshed a slice of the critters per frame. Nothing is drawn until
//! `build` is called.
//!
//! What changed:
//! - The TypeScript steps in the scene's before-render observer, reading
//!   `performance.now()` and the active camera. Here the game calls
//!   [`CritterSprites::before_render`] once a frame with the clock (seconds)
//!   and the camera's view matrix (`None`: no active camera), and passes the
//!   light source to it and to [`CritterSprites::build`] (the TypeScript
//!   keeps it from its constructor). `build` takes the clock too.
//! - `CritterKind.move` is [`CritterKind::moving`] (`move` is a Rust
//!   keyword). Frame indices are numbers, as in the TypeScript.
//! - The Babylon mesh's buffers are kept here ([`CritterSprites::buffers`])
//!   and drawn with [`CritterPipelines`]; `dispose` is `Drop`.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::{js_cos, js_hypot, js_min, js_sin};
use shagger_shared::server::simulation::types::Vec3;
use shagger_shared::sprites::walk_mask::WalkMask;

use super::scatter_sprites::ScatterSprites;
use super::sprite_materials::{FrameSheet, SpritePipelines, SpriteSheetTexture};
use crate::babylon::maths::math_vector::Vector3;
use crate::rendering::gpu::Gpu;
use crate::rendering::world_renderer::DEPTH_FORMAT;

/// The critters' shader (MIT).
const CRITTER_WGSL: &str = include_str!("critter_sprites.wgsl");

/// `CritterSheet`.
pub type CritterSheet = FrameSheet;

/// `CritterKind.behaviour`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CritterBehaviour {
    /// Birds: sits at home; flies off up and away from the threat inside
    /// `shy`, gone a while, back when the threat has left.
    Perch,
    /// Strays, rats: walks to points within `range` of home and rests; runs
    /// from the threat inside `shy`.
    Wander,
    /// Paper: lies still; with wind it tumbles downwind and starts again
    /// from home once it is `range` away.
    Drift,
}

/// `CritterKind`: how a kind of critter looks and behaves.
#[derive(Debug, Clone, PartialEq)]
pub struct CritterKind {
    pub behaviour: CritterBehaviour,
    /// Frames at rest (cycled slowly).
    pub rest: Vec<f64>,
    /// `move`: frames moving (cycled at `fps`).
    pub moving: Vec<f64>,
    pub fps: f64,
    /// World units per art pixel.
    pub units_per_pixel: f64,
    /// Units per second when moving (fleeing is twice this).
    pub speed: f64,
    /// Threat distance that scares it, in units (0: never).
    pub shy: f64,
    /// How far from home it goes, in units.
    pub range: f64,
}

/// `Critter`.
#[derive(Debug, Clone, PartialEq)]
pub struct Critter {
    pub kind: CritterKind,
    /// Where it lives (Babylon axes): its feet.
    pub home: Vector3,
}

/// `CritterLightSource`: light at a point (Babylon axes) as linear RGB;
/// `None` when there is none.
pub type CritterLightSource<'a> = &'a mut dyn FnMut(Vector3) -> Option<[f64; 3]>;

/// `State`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CritterState {
    Rest,
    Move,
    Flee,
    Away,
}

/// `Live`: a critter as it lives.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveCritter {
    pub critter: Critter,
    pub position: Vector3,
    pub velocity: Vector3,
    pub target: Vector3,
    pub state: CritterState,
    pub timer: f64,
    pub phase: f64,
    pub flip: bool,
}

/// The critter mesh's vertex data.
#[derive(Debug, Clone, Copy)]
pub struct CritterBuffers<'a> {
    pub positions: &'a [f32],
    pub uvs: &'a [f32],
    pub corners: &'a [f32],
    pub indices: &'a [u32],
    pub lights: &'a [f32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CritterUniforms {
    view_proj: [[f32; 4]; 4],
    right_exposure: [f32; 4],
}

/// The mesh on the GPU.
struct CritterGpu {
    positions: wgpu::Buffer,
    uvs: wgpu::Buffer,
    corners: wgpu::Buffer,
    lights: wgpu::Buffer,
    indices: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    index_count: u32,
}

/// The `walkMask` point for a Babylon vector.
fn vec3(v: Vector3) -> Vec3 {
    Vec3 { x: v.x, y: v.y, z: v.z }
}

/// `scaleAndAddToRef(scale, result)`: `result += v * scale`.
fn scale_and_add(v: Vector3, scale: f64, result: &mut Vector3) {
    result.x += v.x * scale;
    result.y += v.y * scale;
    result.z += v.z * scale;
}

/// `frames[i]`: `NaN` (`undefined`) outside the list.
fn frame_at(frames: &[f64], i: f64) -> f64 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    if i >= 0.0 && i.fract() == 0.0 && i < frames.len() as f64 {
        frames[i as usize]
    } else {
        f64::NAN
    }
}

/// `pickTarget`: a point in range it can walk straight to; false (and no
/// target) if none was found.
fn pick_target(l: &mut LiveCritter, rand: &mut dyn FnMut() -> f64, walk_mask: Option<&mut WalkMask>) -> bool {
    let r = l.critter.kind.range;
    let home = l.critter.home;
    let mut walk_mask = walk_mask;
    for _ in 0..8 {
        let a = rand() * std::f64::consts::PI * 2.0;
        let d = r * (0.3 + 0.7 * rand());
        l.target = Vector3::new(home.x + js_cos(a) * d, home.y, home.z + js_sin(a) * d);
        match walk_mask.as_deref_mut() {
            None => return true,
            Some(mask) => {
                if mask.line_walkable(vec3(l.position), vec3(l.target)) {
                    return true;
                }
            }
        }
    }
    l.target = l.position;
    false
}

/// `CritterSprites`.
pub struct CritterSprites {
    pub exposure: f64,
    /// Wind, 0..1.
    pub wind: f64,
    /// The direction the wind blows (Babylon axes, horizontal).
    pub wind_direction: Vector3,
    /// What scares critters (the player's position), or `None`.
    pub threat: Option<Vector3>,
    pub relight_per_frame: usize,
    /// Where walkers may go (see [`WalkMask`]); `None` lets them walk
    /// anywhere in range, through walls. Ground walkers keep to their
    /// home's height.
    pub walk_mask: Option<WalkMask>,
    /// `setEnabled`.
    pub enabled: bool,
    sheet: CritterSheet,
    rand: Box<dyn FnMut() -> f64>,
    live: Vec<LiveCritter>,
    positions: Vec<f32>,
    uvs: Vec<f32>,
    corners: Vec<f32>,
    lights: Vec<f32>,
    indices: Vec<u32>,
    cursor: usize,
    last: f64,
    /// The observer's `right`: the camera's flat right axis, kept when there
    /// is no camera.
    right: Vector3,
    /// Whether the mesh exists (`build` with critters).
    built: bool,
    geometry_dirty: bool,
    gpu: Option<CritterGpu>,
}

impl std::fmt::Debug for CritterSprites {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CritterSprites")
            .field("exposure", &self.exposure)
            .field("wind", &self.wind)
            .field("threat", &self.threat)
            .field("count", &self.live.len())
            .finish_non_exhaustive()
    }
}

impl CritterSprites {
    /// `new CritterSprites(scene, sheet, lightAt, rand)`: `rand` is
    /// `Math.random` in the TypeScript by default.
    #[must_use]
    pub fn new(sheet: CritterSheet, rand: impl FnMut() -> f64 + 'static) -> Self {
        Self {
            exposure: 1.0,
            wind: 0.0,
            wind_direction: Vector3::new(1.0, 0.0, 0.3).normalize(),
            threat: None,
            relight_per_frame: 24,
            walk_mask: None,
            enabled: true,
            sheet,
            rand: Box::new(rand),
            live: Vec::new(),
            positions: Vec::new(),
            uvs: Vec::new(),
            corners: Vec::new(),
            lights: Vec::new(),
            indices: Vec::new(),
            cursor: 0,
            last: 0.0,
            right: Vector3::new(0.0, 0.0, 0.0),
            built: false,
            geometry_dirty: false,
            gpu: None,
        }
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.live.len()
    }

    /// The critters as they live.
    #[must_use]
    pub fn live(&self) -> &[LiveCritter] {
        &self.live
    }

    /// The mesh's vertex data (empty before `build`).
    #[must_use]
    pub fn buffers(&self) -> CritterBuffers<'_> {
        CritterBuffers {
            positions: &self.positions,
            uvs: &self.uvs,
            corners: &self.corners,
            indices: &self.indices,
            lights: &self.lights,
        }
    }

    /// The vertex shader's `cameraRightFlat`.
    #[must_use]
    pub fn camera_right_flat(&self) -> Vector3 {
        self.right
    }

    /// `build`: replace the critters and build the mesh. `now` is the clock
    /// in seconds (`performance.now() / 1000`).
    #[allow(clippy::cast_possible_truncation)]
    pub fn build(&mut self, critters: &[Critter], now: f64, light_at: Option<CritterLightSource<'_>>) {
        self.built = false;
        self.gpu = None;
        let rand = &mut self.rand;
        self.live = critters
            .iter()
            .map(|c| LiveCritter {
                critter: c.clone(),
                position: c.home,
                velocity: Vector3::new(0.0, 0.0, 0.0),
                target: c.home,
                state: CritterState::Rest,
                timer: rand() * 4.0,
                phase: rand() * 10.0,
                flip: rand() < 0.5,
            })
            .collect();
        let n = self.live.len();
        if n == 0 {
            return;
        }
        self.positions = vec![0.0; n * 12];
        self.uvs = vec![0.0; n * 8];
        self.corners = vec![0.0; n * 8];
        self.lights = vec![1.0; n * 12];
        self.indices = (0..n as u32)
            .flat_map(|i| [i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3])
            .collect();
        self.built = true;
        self.geometry_dirty = true;
        self.cursor = 0;
        self.step(0.0, now, Vector3::new(1.0, 0.0, 0.0));
        self.relight(n, light_at);
    }

    /// The before-render observer: moves and animates every critter and
    /// re-lights a slice of them. Call once a frame, before
    /// [`Self::prepare`]. `now` is the clock in seconds; `view` the active
    /// camera's view matrix (Babylon's, as wgpu takes it), `None` when there
    /// is no camera.
    pub fn before_render(&mut self, now: f64, view: Option<Mat4>, light_at: Option<CritterLightSource<'_>>) {
        if !self.built {
            return;
        }
        let dt = if self.last != 0.0 && !self.last.is_nan() {
            js_min(0.1, now - self.last)
        } else {
            0.0
        };
        self.last = now;
        if let Some(view) = view {
            self.right = ScatterSprites::camera_right_flat(view);
        }
        self.step(dt, now, self.right);
        self.relight(self.relight_per_frame, light_at);
    }

    /// `step`: move and animate every critter by `dt` seconds, and write the
    /// quads.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn step(&mut self, dt: f64, now: f64, right: Vector3) {
        let threat = self.threat;
        let FrameSheet {
            frame_width,
            frame_height,
            columns,
            rows,
        } = self.sheet;
        let in_u = 0.5 / (frame_width * columns);
        let in_v = 0.5 / (frame_height * rows);
        let wind = self.wind;
        let wind_direction = self.wind_direction;
        let rand = &mut *self.rand;
        let mut walk_mask = self.walk_mask.as_mut();
        for (i, l) in self.live.iter_mut().enumerate() {
            let k = l.critter.kind.clone();
            let home = l.critter.home;
            let near = threat.is_some_and(|t| {
                k.shy > 0.0
                    && js_hypot(&[t.x - l.position.x, t.z - l.position.z]) < k.shy
                    && (t.y - l.position.y).abs() < k.shy * 2.0
            });
            l.timer -= dt;
            match k.behaviour {
                CritterBehaviour::Perch => {
                    if l.state == CritterState::Rest && near {
                        // Off, up and away from the threat
                        l.state = CritterState::Flee;
                        let mut away = threat.map_or(Vector3::new(1.0, 0.0, 0.0), |t| l.position.subtract(t));
                        away.y = 0.0;
                        if away.length_squared() < 1.0 {
                            let x = rand() - 0.5;
                            let z = rand() - 0.5;
                            away = Vector3::new(x, 0.0, z);
                        }
                        let away = away.normalize().scale(k.speed * (0.8 + 0.4 * rand()));
                        l.velocity = Vector3::new(away.x, k.speed * (0.5 + 0.3 * rand()), away.z);
                        l.timer = 4.0;
                    } else if l.state == CritterState::Flee {
                        scale_and_add(l.velocity, dt, &mut l.position);
                        l.velocity.y += 20.0 * dt;
                        if l.timer <= 0.0 {
                            l.state = CritterState::Away;
                            l.timer = 15.0 + rand() * 25.0;
                        }
                    } else if l.state == CritterState::Away && l.timer <= 0.0 && !near {
                        l.state = CritterState::Rest;
                        l.position = home;
                        l.velocity = Vector3::new(0.0, 0.0, 0.0);
                    }
                }
                CritterBehaviour::Wander => {
                    if near && l.state != CritterState::Flee {
                        l.state = CritterState::Flee;
                        let mut away = threat.map_or(Vector3::new(1.0, 0.0, 0.0), |t| l.position.subtract(t));
                        away.y = 0.0;
                        let away = away.normalize();
                        l.target = home.add(away.scale(k.range));
                        // Cornered: a flight it cannot make becomes any open way off
                        if let Some(mask) = walk_mask.as_deref_mut()
                            && !mask.line_walkable(vec3(l.position), vec3(l.target))
                        {
                            pick_target(l, rand, Some(mask));
                        }
                        l.timer = 3.0;
                    }
                    if l.state == CritterState::Rest && l.timer <= 0.0 {
                        if pick_target(l, rand, walk_mask.as_deref_mut()) {
                            l.state = CritterState::Move;
                        } else {
                            l.timer = 2.0 + rand() * 4.0;
                        }
                    }
                    if l.state == CritterState::Move || l.state == CritterState::Flee {
                        let mut to = l.target.subtract(l.position);
                        to.y = 0.0;
                        let dist = to.length();
                        let speed = k.speed * if l.state == CritterState::Flee { 2.0 } else { 1.0 };
                        if dist < speed * dt + 1.0 {
                            l.position = l.target;
                            l.velocity = Vector3::new(0.0, 0.0, 0.0);
                            l.state = CritterState::Rest;
                            l.timer = 2.0 + rand() * 8.0;
                        } else {
                            l.velocity = to.scale(speed / dist);
                            let nx = l.position.x + l.velocity.x * dt;
                            let nz = l.position.z + l.velocity.z * dt;
                            if let Some(mask) = walk_mask.as_deref_mut()
                                && !mask.walkable(nx, home.y, nz)
                            {
                                // Something in the way after all: stop and think again
                                l.velocity = Vector3::new(0.0, 0.0, 0.0);
                                l.state = CritterState::Rest;
                                l.timer = 1.0 + rand() * 3.0;
                            } else {
                                l.position.x = nx;
                                l.position.z = nz;
                            }
                        }
                    }
                }
                CritterBehaviour::Drift => {
                    // Drift: tumble downwind while it blows
                    if wind > 0.25 {
                        l.state = CritterState::Move;
                        let gust = 0.6 + 0.4 * js_sin(now * 0.7 + l.phase);
                        l.velocity = wind_direction.scale(k.speed * wind * gust);
                        scale_and_add(l.velocity, dt, &mut l.position);
                        l.position.y = home.y + js_sin(now * 2.0 + l.phase).abs() * 6.0 * wind;
                        if Vector3::distance_squared(l.position, home) > k.range * k.range {
                            l.position = home;
                        }
                    } else if l.state == CritterState::Move {
                        l.state = CritterState::Rest;
                        l.velocity = Vector3::new(0.0, 0.0, 0.0);
                        l.position.y = home.y;
                    }
                }
            }
            // Face the way it moves, as the viewer sees it
            let side = l.velocity.x * right.x + l.velocity.z * right.z;
            if side.abs() > 0.5 {
                l.flip = side < 0.0;
            }
            // Frame
            let moving = l.state == CritterState::Move || l.state == CritterState::Flee;
            let frames = if moving { &k.moving } else { &k.rest };
            let rate = if moving { k.fps } else { 0.4 };
            #[allow(clippy::cast_precision_loss)]
            let frame = frame_at(frames, (now * rate + l.phase).floor() % frames.len() as f64);
            let column = frame % columns;
            let row = (frame / columns).floor() % rows;
            let u0 = column / columns + in_u;
            let u1 = (column + 1.0) / columns - in_u;
            let v1 = 1.0 - row / rows - in_v;
            let v0 = 1.0 - (row + 1.0) / rows + in_v;
            let (ua, ub) = if l.flip { (u1, u0) } else { (u0, u1) };
            let w = frame_width * k.units_per_pixel;
            let h = if l.state == CritterState::Away {
                0.0
            } else {
                frame_height * k.units_per_pixel
            };
            let quad = [
                [-w / 2.0, 0.0, ua, v0],
                [w / 2.0, 0.0, ub, v0],
                [w / 2.0, h, ub, v1],
                [-w / 2.0, h, ua, v1],
            ];
            for (c, [x, y, u, v]) in quad.into_iter().enumerate() {
                let o = i * 4 + c;
                self.positions[o * 3] = l.position.x as f32;
                self.positions[o * 3 + 1] = l.position.y as f32;
                self.positions[o * 3 + 2] = l.position.z as f32;
                self.uvs[o * 2] = u as f32;
                self.uvs[o * 2 + 1] = v as f32;
                self.corners[o * 2] = x as f32;
                // `h ? y : 0`
                self.corners[o * 2 + 1] = if h != 0.0 && !h.is_nan() { y as f32 } else { 0.0 };
            }
        }
    }

    /// `relight`.
    #[allow(clippy::cast_possible_truncation)]
    fn relight(&mut self, count: usize, light_at: Option<CritterLightSource<'_>>) {
        let Some(light_at) = light_at else {
            return;
        };
        if !self.built || self.live.is_empty() {
            return;
        }
        let n = count.min(self.live.len());
        for _ in 0..n {
            let index = self.cursor;
            self.cursor = (self.cursor + 1) % self.live.len();
            let mut probe = self.live[index].position;
            probe.y += 8.0;
            let Some(sample) = light_at(probe) else {
                continue;
            };
            for k in 0..4 {
                let o = (index * 4 + k) * 3;
                for (j, value) in sample.iter().enumerate() {
                    self.lights[o + j] = *value as f32;
                }
            }
        }
    }

    /// Uploads the mesh and the frame's uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &CritterPipelines, view_proj: Mat4) {
        if !self.built {
            return;
        }
        let device = &gpu.device;
        if self.gpu.is_none() || self.geometry_dirty {
            let buffer = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
                wgpu::util::DeviceExt::create_buffer_init(
                    device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage,
                    },
                )
            };
            let vertex = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
            let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("critter sprites"),
                size: std::mem::size_of::<CritterUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("critter sprites"),
                layout: &pipelines.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                }],
            });
            self.gpu = Some(CritterGpu {
                positions: buffer("critter positions", bytemuck::cast_slice(&self.positions), vertex),
                uvs: buffer("critter uvs", bytemuck::cast_slice(&self.uvs), vertex),
                corners: buffer("critter corners", bytemuck::cast_slice(&self.corners), vertex),
                lights: buffer("critter lights", bytemuck::cast_slice(&self.lights), vertex),
                indices: buffer(
                    "critter indices",
                    bytemuck::cast_slice(&self.indices),
                    wgpu::BufferUsages::INDEX,
                ),
                uniforms,
                bind_group,
                index_count: self.indices.len() as u32,
            });
            self.geometry_dirty = false;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        // Every critter moves every frame: the TypeScript re-sends all four
        // buffers each frame too.
        gpu.queue
            .write_buffer(&on_gpu.positions, 0, bytemuck::cast_slice(&self.positions));
        gpu.queue.write_buffer(&on_gpu.uvs, 0, bytemuck::cast_slice(&self.uvs));
        gpu.queue
            .write_buffer(&on_gpu.corners, 0, bytemuck::cast_slice(&self.corners));
        gpu.queue
            .write_buffer(&on_gpu.lights, 0, bytemuck::cast_slice(&self.lights));
        let right = self.right;
        let uniforms = CritterUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            right_exposure: [right.x as f32, right.y as f32, right.z as f32, self.exposure as f32],
        };
        gpu.queue
            .write_buffer(&on_gpu.uniforms, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the critters (opaque: alpha-tested, writing depth).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &CritterPipelines, sheet: &SpriteSheetTexture) {
        let Some(on_gpu) = self.gpu.as_ref().filter(|_| self.enabled && self.built) else {
            return;
        };
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, &on_gpu.bind_group, &[]);
        pass.set_bind_group(1, &sheet.bind_group, &[]);
        pass.set_vertex_buffer(0, on_gpu.positions.slice(..));
        pass.set_vertex_buffer(1, on_gpu.uvs.slice(..));
        pass.set_vertex_buffer(2, on_gpu.corners.slice(..));
        pass.set_vertex_buffer(3, on_gpu.lights.slice(..));
        pass.set_index_buffer(on_gpu.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..on_gpu.index_count, 0, 0..1);
    }
}

/// The critters' `ShaderMaterial`: one pipeline, alpha-tested, two-sided,
/// writing depth, over the sprite sheets' bind group layout.
pub struct CritterPipelines {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl std::fmt::Debug for CritterPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CritterPipelines").finish_non_exhaustive()
    }
}

impl CritterPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, sprites: &SpritePipelines, color_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("critter sprites"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("critter sprites"),
            bind_group_layouts: &[Some(&layout), Some(&sprites.sheet_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("critter sprites"),
            source: wgpu::ShaderSource::Wgsl(CRITTER_WGSL.into()),
        });
        let attributes = [
            wgpu::vertex_attr_array![0 => Float32x3],
            wgpu::vertex_attr_array![1 => Float32x2],
            wgpu::vertex_attr_array![2 => Float32x2],
            wgpu::vertex_attr_array![3 => Float32x3],
        ];
        let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = attributes
            .iter()
            .map(|attributes| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: attributes[0].format.size(),
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes,
                })
            })
            .collect();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("critter sprites"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_critter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // backFaceCulling = false.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_critter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { layout, pipeline }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
    use crate::rendering::world_renderer::Rgba8Image;

    const W: u32 = 64;
    const H: u32 = 64;

    fn kind(behaviour: CritterBehaviour) -> CritterKind {
        CritterKind {
            behaviour,
            rest: vec![0.0],
            moving: vec![0.0, 1.0],
            fps: 8.0,
            units_per_pixel: 1.0,
            speed: 40.0,
            shy: 50.0,
            range: 60.0,
        }
    }

    #[test]
    fn a_bird_flies_off_and_comes_back() {
        let sheet = FrameSheet {
            frame_width: 8.0,
            frame_height: 8.0,
            columns: 2.0,
            rows: 1.0,
        };
        let mut critters = CritterSprites::new(sheet, || 0.25);
        let home = Vector3::new(0.0, 100.0, 0.0);
        critters.build(
            &[Critter {
                kind: kind(CritterBehaviour::Perch),
                home,
            }],
            1.0,
            None,
        );
        assert_eq!(critters.count(), 1);
        critters.before_render(1.0, None, None);
        critters.threat = Some(Vector3::new(10.0, 90.0, 0.0));
        let mut now = 1.0;
        for _ in 0..10 {
            now += 0.05;
            critters.before_render(now, None, None);
        }
        let l = &critters.live()[0];
        assert_eq!(l.state, CritterState::Flee);
        assert!(l.position.y > home.y && l.position.x < home.x, "{:?}", l.position);
        critters.threat = None;
        for _ in 0..1000 {
            now += 0.1;
            critters.before_render(now, None, None);
        }
        let l = &critters.live()[0];
        assert_eq!(l.state, CritterState::Rest);
        assert_eq!(l.position, home);
    }

    #[test]
    fn critters_draw_lit_where_they_stand() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        // Two 8x8 frames: a white square and nothing.
        let (sw, sh) = (16usize, 8usize);
        let mut pixels = vec![0u8; sw * sh * 4];
        for y in 0..sh {
            for x in 0..8 {
                pixels[(y * sw + x) * 4..][..4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let image = Rgba8Image {
            width: sw as u32,
            height: sh as u32,
            pixels,
        };
        let sheet = FrameSheet {
            frame_width: 8.0,
            frame_height: 8.0,
            columns: 2.0,
            rows: 1.0,
        };
        let sprites = SpritePipelines::new(&gpu, OFFSCREEN_FORMAT);
        let pipelines = CritterPipelines::new(&gpu, &sprites, OFFSCREEN_FORMAT);
        let texture = SpriteSheetTexture::new(&gpu, &sprites, "critters", &image);
        let mut critters = CritterSprites::new(sheet, || 0.75);
        let mut still = kind(CritterBehaviour::Drift);
        still.units_per_pixel = 2.0;
        critters.build(
            &[
                Critter {
                    kind: still.clone(),
                    home: Vector3::new(-20.0, 0.0, 0.0),
                },
                Critter {
                    kind: still,
                    home: Vector3::new(20.0, 0.0, 0.0),
                },
            ],
            1.0,
            Some(&mut |p: Vector3| Some(if p.x < 0.0 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] })),
        );
        let camera = Camera {
            position: glam::Vec3::new(0.0, 8.0, -60.0),
            ..Camera::default()
        };
        critters.before_render(1.0, Some(camera.view()), None);
        critters.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, W, H);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test depth"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth_view, wgpu::Color::BLACK);
            critters.draw(&mut pass, &pipelines, &texture);
        }
        let rgba = read_back(&gpu, encoder, &out, W, H);
        let count = |test: &dyn Fn(&[u8]) -> bool| rgba.chunks(4).filter(|p| test(p)).count();
        let red = count(&|p| p[0] > 200 && p[2] < 40);
        let blue = count(&|p| p[2] > 200 && p[0] < 40);
        assert!(red > 20 && blue > 20, "red {red}, blue {blue}");
        // Which is on which side depends on the camera's handedness; each
        // keeps to one half.
        let side = |test: &dyn Fn(&[u8]) -> bool| {
            let xs: Vec<usize> = rgba
                .chunks(4)
                .enumerate()
                .filter(|(_, p)| test(p))
                .map(|(i, _)| i % W as usize)
                .collect();
            (xs.iter().min().copied(), xs.iter().max().copied())
        };
        let (r0, r1) = side(&|p| p[0] > 200 && p[2] < 40);
        let (b0, b1) = side(&|p| p[2] > 200 && p[0] < 40);
        assert!(r1 < b0 || b1 < r0, "red {r0:?}..{r1:?}, blue {b0:?}..{b1:?}");
    }
}
