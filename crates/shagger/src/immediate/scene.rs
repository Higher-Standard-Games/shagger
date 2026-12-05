//! Generic indexed 3D submission and projection/picking math.
//! Bevy was the first reference (2026-10-28): examples/3d/3d_scene.rs and
//! crates/bevy_render/src/{view,mesh}/mod.rs. No Bevy source is copied/adapted.
use crate::animation::rig::{AnimationError, Skeleton, SkinPalette, TransformMatrix};
use crate::immediate::draw::{Color, Rect};
use crate::immediate::resources::{MeshHandle, ResourceError, SkinnedMeshHandle, TextureHandle};
use glam::{Mat4, Quat, Vec3};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex3d {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: Color,
}
/// GPU skinning layout: the static vertex plus four joint indices and weights.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkinnedVertex3d {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: Color,
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}
/// Per-draw data for retained meshes, laid out as an instance-stepped vertex buffer.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Instance {
    pub model: [[f32; 4]; 4],
    pub tint: Color,
    pub uv_offset: [f32; 2],
    /// First matrix of this draw's palette in the frame's palette buffer (skinned draws).
    pub palette: u32,
    /// Ink outline width as f32 bits (0 = none); the shader reads it with a bitcast.
    pub outline: u32,
    /// Lit surface response: roughness, specular reflectance (F0), mirror reflection strength
    /// and emissive strength (see `Material`).
    pub surface: [f32; 4],
}
impl Instance {
    pub(crate) const IDENTITY: Self = Self {
        model: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        tint: [1.0; 4],
        uv_offset: [0.0; 2],
        palette: 0,
        outline: 0,
        surface: Material::IMMEDIATE_SURFACE,
    };
}

/// Y-up, right-handed world; WebGPU depth range 0..1.
#[derive(Clone, Copy)]
pub struct Camera3d {
    pub(crate) matrix: Mat4,
    /// Where the view is taken from (lit specular and mirror views need it).
    pub(crate) eye: Vec3,
}
impl Camera3d {
    /// Finite perspective, vertical FOV in radians and WebGPU 0..1 depth.
    /// Invalid/nonfinite bounds or a degenerate Y-up view return None.
    /// Reference inspected: Bevy v0.17.2 crates/bevy_camera/src/projection.rs (MIT).
    /// Original adapter using glam's finite projection; no Bevy source copied/adapted.
    pub fn perspective(
        eye: [f32; 3],
        target: [f32; 3],
        vertical_fov: f32,
        aspect: f32,
        near_far: [f32; 2],
    ) -> Option<Self> {
        let eye = Vec3::from_array(eye);
        let target = Vec3::from_array(target);
        let direction = target - eye;
        let [near, far] = near_far;
        if !eye.is_finite()
            || !target.is_finite()
            || !vertical_fov.is_finite()
            || !aspect.is_finite()
            || !near.is_finite()
            || !far.is_finite()
            || !(0.0..std::f32::consts::PI).contains(&vertical_fov)
            || vertical_fov == 0.0
            || aspect <= 0.0
            || near <= 0.0
            || far <= near
            || direction.length() <= 0.001
            || direction.normalize().cross(Vec3::Y).length() <= 0.0001
        {
            return None;
        }
        let matrix = glam::camera::rh::proj::directx::perspective(vertical_fov, aspect, near, far)
            * glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        (matrix.is_finite() && matrix.inverse().is_finite()).then_some(Self { matrix, eye })
    }
    /// Orthographic view of `height` world units with WebGPU 0..1 depth. Like `perspective`,
    /// invalid/nonfinite inputs or a degenerate Y-up view return None instead of a NaN matrix.
    pub fn orthographic(eye: [f32; 3], target: [f32; 3], height: f32, aspect: f32) -> Option<Self> {
        let eye = Vec3::from_array(eye);
        let target = Vec3::from_array(target);
        let direction = target - eye;
        if !eye.is_finite()
            || !target.is_finite()
            || !height.is_finite()
            || !aspect.is_finite()
            || height <= 0.0
            || aspect <= 0.0
            || direction.length() <= 0.001
            || direction.normalize().cross(Vec3::Y).length() <= 0.0001
        {
            return None;
        }
        let h = height * 0.5;
        let matrix = glam::camera::rh::proj::directx::orthographic(-h * aspect, h * aspect, -h, h, 0.1, 5000.0)
            * glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        (matrix.is_finite() && matrix.inverse().is_finite()).then_some(Self { matrix, eye })
    }
    pub fn project(&self, point: [f32; 3], viewport: Rect) -> [f32; 2] {
        let p = self.matrix.project_point3(Vec3::from_array(point));
        [
            viewport.x + (p.x + 1.0) * viewport.w * 0.5,
            viewport.y + (1.0 - p.y) * viewport.h * 0.5,
        ]
    }
    /// Intersect a screen ray with a horizontal world plane. None for parallel rays.
    pub fn pick_plane(&self, point: [f32; 2], viewport: Rect, height: f32) -> Option<[f32; 3]> {
        if viewport.w <= 0.0 || viewport.h <= 0.0 {
            return None;
        }
        let x = (point[0] - viewport.x) / viewport.w * 2.0 - 1.0;
        let y = 1.0 - (point[1] - viewport.y) / viewport.h * 2.0;
        let inverse = self.matrix.inverse();
        let near = inverse.project_point3(Vec3::new(x, y, 0.0));
        let far = inverse.project_point3(Vec3::new(x, y, 1.0));
        let ray = far - near;
        if ray.y.abs() < 0.0001 {
            return None;
        }
        let t = (height - near.y) / ray.y;
        if t < 0.0 {
            return None;
        }
        Some((near + ray * t).to_array())
    }
}

#[derive(Clone, Copy)]
pub struct Transform3d {
    pub translation: [f32; 3],
    /// XYZ Euler angles in radians.
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
}
impl Default for Transform3d {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
        }
    }
}
impl Transform3d {
    pub fn to_matrix(self) -> TransformMatrix {
        TransformMatrix(self.matrix())
    }
    fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            Quat::from_euler(
                glam::EulerRot::XYZ,
                self.rotation[0],
                self.rotation[1],
                self.rotation[2],
            ),
            Vec3::from_array(self.translation),
        )
    }
}

/// One vertex of a [`Mesh3d`] as read back by [`Mesh3d::attributes`], in the mesh's own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexAttributes {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}
/// CPU-owned source geometry. No host/GPU dependency or application policy.
#[derive(Clone, Default)]
pub struct Mesh3d {
    pub(crate) vertices: Vec<Vertex3d>,
    pub(crate) indices: Vec<u32>,
}
impl Mesh3d {
    /// Arbitrary indexed geometry (importers, generated meshes). Normals are normalized, an
    /// empty colour slice means white, and every index must address a vertex.
    pub fn from_parts(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        colors: &[Color],
        indices: &[u32],
    ) -> Result<Self, ResourceError> {
        let n = positions.len();
        if n == 0
            || normals.len() != n
            || uvs.len() != n
            || (!colors.is_empty() && colors.len() != n)
            || !indices.len().is_multiple_of(3)
            || indices.iter().any(|i| *i as usize >= n)
            || positions.iter().any(|p| !Vec3::from_array(*p).is_finite())
            || normals.iter().any(|p| !Vec3::from_array(*p).is_finite())
        {
            return Err(ResourceError(
                "Mesh parts must have matching counts, finite values and in-range indices".into(),
            ));
        }
        Ok(Self {
            vertices: (0..n)
                .map(|i| Vertex3d {
                    position: positions[i],
                    normal: Vec3::from_array(normals[i])
                        .try_normalize()
                        .unwrap_or(Vec3::Y)
                        .to_array(),
                    uv: uvs[i],
                    color: colors.get(i).copied().unwrap_or([1.0; 4]),
                })
                .collect(),
            indices: indices.to_vec(),
        })
    }
    /// Quad with corner UVs (0,0) (1,0) (1,1) (0,1) in point order.
    pub fn quad(&mut self, points: [[f32; 3]; 4], color: Color) {
        self.quad_uv(points, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], color);
    }
    pub fn quad_uv(&mut self, points: [[f32; 3]; 4], uvs: [[f32; 2]; 4], color: Color) {
        let normal = (Vec3::from_array(points[1]) - Vec3::from_array(points[0]))
            .cross(Vec3::from_array(points[2]) - Vec3::from_array(points[0]))
            .normalize_or_zero()
            .to_array();
        let base = self.vertices.len() as u32;
        self.vertices
            .extend(points.iter().zip(uvs).map(|(position, uv)| Vertex3d {
                position: *position,
                normal,
                uv,
                color,
            }));
        self.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    pub fn triangle(&mut self, points: [[f32; 3]; 3], color: Color) {
        let normal = (Vec3::from_array(points[1]) - Vec3::from_array(points[0]))
            .cross(Vec3::from_array(points[2]) - Vec3::from_array(points[0]))
            .normalize_or_zero()
            .to_array();
        let base = self.vertices.len() as u32;
        self.vertices.extend(points.map(|position| Vertex3d {
            position,
            normal,
            uv: [0.0; 2],
            color,
        }));
        self.indices.extend([base, base + 1, base + 2]);
    }
    pub fn cuboid(&mut self, center: [f32; 3], size: [f32; 3], color: Color) {
        let c = Vec3::from_array(center);
        let h = Vec3::from_array(size) * 0.5;
        let p = [
            c + Vec3::new(-h.x, -h.y, -h.z),
            c + Vec3::new(h.x, -h.y, -h.z),
            c + Vec3::new(h.x, h.y, -h.z),
            c + Vec3::new(-h.x, h.y, -h.z),
            c + Vec3::new(-h.x, -h.y, h.z),
            c + Vec3::new(h.x, -h.y, h.z),
            c + Vec3::new(h.x, h.y, h.z),
            c + Vec3::new(-h.x, h.y, h.z),
        ];
        for face in [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
            [3, 7, 6, 2],
            [0, 1, 5, 4],
        ] {
            self.quad(face.map(|i| p[i].to_array()), color);
        }
    }
    pub fn append(&mut self, source: &Self, transform: Transform3d) {
        self.append_matrix(source, transform.to_matrix());
    }
    pub fn append_matrix(&mut self, source: &Self, transform: TransformMatrix) {
        let matrix = transform.0;
        let normal = matrix.inverse().transpose();
        let base = self.vertices.len() as u32;
        self.vertices.extend(source.vertices.iter().map(|v| {
            Vertex3d {
                position: matrix.transform_point3(Vec3::from_array(v.position)).to_array(),
                normal: normal
                    .transform_vector3(Vec3::from_array(v.normal))
                    .normalize_or_zero()
                    .to_array(),
                uv: v.uv,
                color: v.color,
            }
        }));
        self.indices.extend(source.indices.iter().map(|i| base + i));
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }
    /// Each vertex's position, normal and texture coordinate, in vertex-buffer order (read
    /// only): for bounds, picking, or finding where a landmark on a model lands in its texture.
    pub fn attributes(&self) -> impl ExactSizeIterator<Item = VertexAttributes> + '_ {
        self.vertices.iter().map(|v| VertexAttributes {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
        })
    }
    pub fn recolor(&mut self, color: Color) {
        for vertex in &mut self.vertices {
            vertex.color = color;
        }
    }
}

/// Four influences per source vertex, in the bound skeleton's joint order.
#[derive(Clone, Copy)]
pub struct VertexWeights {
    pub joints: [usize; 4],
    pub weights: [f32; 4],
}
impl VertexWeights {
    pub fn rigid(joint: usize) -> Self {
        Self {
            joints: [joint; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}
/// Immutable model-space bind geometry; CPU output is owned by the caller.
pub struct SkinnedMesh3d {
    mesh: Mesh3d,
    weights: Vec<VertexWeights>,
    signature: u64,
}
impl SkinnedMesh3d {
    pub fn new(mesh: Mesh3d, weights: Vec<VertexWeights>, skeleton: &Skeleton) -> Result<Self, AnimationError> {
        if weights.len() != mesh.vertices.len()
            || weights.iter().any(|v| {
                v.joints.iter().any(|j| *j >= skeleton.joints().len())
                    || v.weights.iter().any(|w| !w.is_finite() || *w < 0.0)
                    || (v.weights.iter().sum::<f32>() - 1.0).abs() > 0.001
            })
            || mesh
                .vertices
                .iter()
                .any(|v| !Vec3::from_array(v.position).is_finite() || !Vec3::from_array(v.normal).is_finite())
        {
            return Err(AnimationError("Invalid vertex weights or bind geometry".into()));
        }
        Ok(Self {
            mesh,
            weights,
            signature: skeleton.signature,
        })
    }
    pub fn deform(&self, palette: &SkinPalette) -> Result<Mesh3d, AnimationError> {
        if palette.signature != self.signature {
            return Err(AnimationError("Skin palette belongs to another skeleton".into()));
        }
        let normals: Vec<Mat4> = palette.matrices.iter().map(|m| m.0.inverse().transpose()).collect();
        let vertices = self
            .mesh
            .vertices
            .iter()
            .zip(&self.weights)
            .map(|(vertex, influences)| {
                let mut position = Vec3::ZERO;
                let mut normal = Vec3::ZERO;
                for slot in 0..4 {
                    let joint = influences.joints[slot];
                    let weight = influences.weights[slot];
                    position += palette.matrices[joint]
                        .0
                        .transform_point3(Vec3::from_array(vertex.position))
                        * weight;
                    normal += normals[joint].transform_vector3(Vec3::from_array(vertex.normal)) * weight;
                }
                Vertex3d {
                    position: position.to_array(),
                    normal: normal.try_normalize().unwrap_or(Vec3::Y).to_array(),
                    uv: vertex.uv,
                    color: vertex.color,
                }
            })
            .collect();
        Ok(Mesh3d {
            vertices,
            indices: self.mesh.indices.clone(),
        })
    }
    pub fn vertex_count(&self) -> usize {
        self.mesh.vertices.len()
    }
    pub(crate) fn signature(&self) -> u64 {
        self.signature
    }
    pub(crate) fn indices(&self) -> &[u32] {
        &self.mesh.indices
    }
    /// Bind vertices in the GPU skinning layout; joints were validated against the skeleton.
    pub(crate) fn gpu_vertices(&self) -> Vec<SkinnedVertex3d> {
        self.mesh
            .vertices
            .iter()
            .zip(&self.weights)
            .map(|(v, w)| SkinnedVertex3d {
                position: v.position,
                normal: v.normal,
                uv: v.uv,
                color: v.color,
                joints: w.joints.map(|j| j as u16),
                weights: w.weights,
            })
            .collect()
    }
}

/// How a retained mesh is shaded: an optional texture (white when absent) multiplied by the
/// vertex colours and this tint, with a UV offset for atlas frames, and an optional ink
/// outline: an inverted hull drawn after the mesh, pushed out along the vertex normals by
/// `outline` logical pixels of the scene viewport (the width keeps its size on screen whatever the
/// distance; 0 draws no outline). A tint alpha below 1 draws the mesh translucent: blended over
/// every opaque draw in submission order, without writing depth, and left out of shadows and
/// the mirror view.
///
/// The remaining fields only matter when the scene sets `Lighting`: `roughness` (0 mirror-smooth
/// to 1 fully rough) and `specular` (reflectance at normal incidence, about 0.04 for most
/// non-metals) shape the highlights; `normal_map` perturbs the surface normal (a linear
/// tangent-space map, see `Texture::linear`; the frame comes from screen-space derivatives, so
/// meshes need no tangents; its alpha is baked ambient occlusion, scaling all of the ambient
/// light and half of the direct); `reflection` mixes in the scene's `Mirror` view, stronger toward
/// grazing angles and blurred by roughness; `emissive` adds the surface's own colour unlit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub texture: Option<TextureHandle>,
    pub tint: Color,
    pub uv_offset: [f32; 2],
    pub outline: f32,
    pub normal_map: Option<TextureHandle>,
    pub roughness: f32,
    pub specular: f32,
    pub reflection: f32,
    pub emissive: f32,
    /// Drawn into the sun's shadow map (lamps and overlays usually are not).
    pub casts_shadow: bool,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            texture: None,
            tint: [1.0; 4],
            uv_offset: [0.0; 2],
            outline: 0.0,
            normal_map: None,
            roughness: Self::IMMEDIATE_SURFACE[0],
            specular: Self::IMMEDIATE_SURFACE[1],
            reflection: 0.0,
            emissive: 0.0,
            casts_shadow: true,
        }
    }
}
impl Material {
    /// The surface immediate geometry is lit with: rough and dielectric.
    pub const IMMEDIATE_SURFACE: [f32; 4] = [0.8, 0.04, 0.0, 0.0];
    fn surface(&self) -> [f32; 4] {
        [
            self.roughness.clamp(0.02, 1.0),
            self.specular.clamp(0.0, 1.0),
            self.reflection.clamp(0.0, 1.0),
            self.emissive.max(0.0),
        ]
    }
    pub fn textured(texture: TextureHandle) -> Self {
        Self {
            texture: Some(texture),
            ..Self::default()
        }
    }
    /// The same material drawn with an ink outline of `pixels` width.
    pub fn outlined(self, pixels: f32) -> Self {
        Self {
            outline: pixels.max(0.0),
            ..self
        }
    }
}
pub(crate) struct DrawCall {
    pub mesh: u32,
    pub skinned: bool,
    pub texture: Option<TextureHandle>,
    pub normal_map: Option<TextureHandle>,
    pub casts_shadow: bool,
    pub instance: Instance,
}

/// Light arriving from one direction everywhere (the sun, a hall's key light).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Towards the light (normalized when used).
    pub direction: [f32; 3],
    /// Linear colour times intensity.
    pub color: [f32; 3],
}
/// A light at a point, fading smoothly to nothing at `range`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub position: [f32; 3],
    /// Linear colour times intensity (at about one unit away).
    pub color: [f32; 3],
    pub range: f32,
}
/// The box the directional light's shadow map covers: a square of `radius` around `center` seen
/// from the light, `depth` deep either side of it. Smaller boxes give sharper shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowVolume {
    pub center: [f32; 3],
    pub radius: f32,
    pub depth: f32,
    /// Filter radius in shadow-map texels (penumbra softness).
    pub softness: f32,
}
impl ShadowVolume {
    /// The light's view-projection over this volume, looking along `-direction`.
    pub(crate) fn matrix(&self, direction: [f32; 3]) -> Option<Mat4> {
        let dir = Vec3::from_array(direction).try_normalize()?;
        let center = Vec3::from_array(self.center);
        if !center.is_finite() || self.radius.is_nan() || self.radius <= 0.0 || self.depth.is_nan() || self.depth <= 0.0
        {
            return None;
        }
        let up = if dir.cross(Vec3::Z).length() > 0.1 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let r = self.radius;
        let m = glam::camera::rh::proj::directx::orthographic(-r, r, -r, r, 0.0, self.depth * 2.0)
            * glam::camera::rh::view::look_at_mat4(center + dir * self.depth, center, up);
        m.is_finite().then_some(m)
    }
}
/// Physically based scene lighting. Without it (`Scene3d::lighting` None) the scene keeps the
/// fixed diffuse it always had.
#[derive(Clone, Debug, PartialEq)]
pub struct Lighting {
    /// Hemisphere ambient: linear light from above and from below.
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    pub sun: DirectionalLight,
    /// At most `Lighting::MAX_POINT_LIGHTS` are used, in order.
    pub points: Vec<PointLight>,
    /// Shadows cast by the sun, or none.
    pub shadow: Option<ShadowVolume>,
    /// Scales light before the filmic tone curve.
    pub exposure: f32,
}
impl Lighting {
    pub const MAX_POINT_LIGHTS: usize = 32;
}
impl Default for Lighting {
    fn default() -> Self {
        Self {
            sky: [0.35, 0.38, 0.42],
            ground: [0.12, 0.11, 0.1],
            sun: DirectionalLight {
                direction: [-0.3, 0.9, 0.2],
                color: [2.2, 2.1, 2.0],
            },
            points: Vec::new(),
            shadow: None,
            exposure: 1.0,
        }
    }
}
/// A horizontal mirror plane at `height`: the scene is also drawn reflected through it (at half
/// resolution) and materials with `reflection` show that view. Geometry within `clearance`
/// above the plane (the floor itself, decals on it) is left out of the reflection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mirror {
    pub height: f32,
    pub clearance: f32,
}
impl Mirror {
    /// Reflects a world point through the plane.
    pub fn reflect(&self, point: [f32; 3]) -> [f32; 3] {
        [point[0], 2.0 * self.height - point[1], point[2]]
    }
    pub(crate) fn matrix(&self) -> Mat4 {
        Mat4::from_translation(Vec3::new(0.0, self.height, 0.0))
            * Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0))
            * Mat4::from_translation(Vec3::new(0.0, -self.height, 0.0))
    }
}

/// One world view per frame, drawn before the independent 2D overlay.
pub struct Scene3d {
    pub camera: Option<Camera3d>,
    pub viewport: Rect,
    /// Lit shading; cleared every frame like the camera (None keeps the fixed diffuse).
    pub lighting: Option<Lighting>,
    /// A reflecting floor plane; cleared every frame.
    pub mirror: Option<Mirror>,
    pub(crate) mesh: Mesh3d,
    pub(crate) calls: Vec<DrawCall>,
    /// Column-major joint matrices of every skinned draw this frame, addressed by `Instance::palette`.
    pub(crate) palettes: Vec<[f32; 16]>,
}
impl Default for Scene3d {
    fn default() -> Self {
        Self {
            camera: None,
            viewport: Rect::new(0.0, 0.0, 1280.0, 800.0),
            lighting: None,
            mirror: None,
            mesh: Mesh3d::default(),
            calls: Vec::new(),
            palettes: Vec::new(),
        }
    }
}
impl Scene3d {
    /// Immediate geometry: copied and transformed on the CPU every frame.
    pub fn draw(&mut self, mesh: &Mesh3d, transform: Transform3d) {
        self.mesh.append(mesh, transform);
    }
    pub fn draw_matrix(&mut self, mesh: &Mesh3d, transform: TransformMatrix) {
        self.mesh.append_matrix(mesh, transform);
    }
    /// A retained mesh uploaded through `Resources`, drawn with its own transform and material.
    pub fn draw_mesh(&mut self, mesh: MeshHandle, transform: TransformMatrix, material: Material) {
        self.calls.push(DrawCall {
            mesh: mesh.0,
            skinned: false,
            texture: material.texture,
            normal_map: material.normal_map,
            casts_shadow: material.casts_shadow,
            instance: Instance {
                model: transform.0.to_cols_array_2d(),
                tint: material.tint,
                uv_offset: material.uv_offset,
                palette: 0,
                outline: material.outline.to_bits(),
                surface: material.surface(),
            },
        });
    }
    /// A retained skinned mesh deformed on the GPU by `palette` (from the skeleton it was bound to).
    pub fn draw_skinned(
        &mut self,
        mesh: SkinnedMeshHandle,
        transform: TransformMatrix,
        palette: &SkinPalette,
        material: Material,
    ) -> Result<(), AnimationError> {
        if palette.signature != mesh.signature {
            return Err(AnimationError("Skin palette belongs to another skeleton".into()));
        }
        let first = self.palettes.len() as u32;
        self.palettes.extend(palette.matrices.iter().map(|m| m.to_cols_array()));
        self.calls.push(DrawCall {
            mesh: mesh.id,
            skinned: true,
            texture: material.texture,
            normal_map: material.normal_map,
            casts_shadow: material.casts_shadow,
            instance: Instance {
                model: transform.0.to_cols_array_2d(),
                tint: material.tint,
                uv_offset: material.uv_offset,
                palette: first,
                outline: material.outline.to_bits(),
                surface: material.surface(),
            },
        });
        Ok(())
    }
    /// Immediate triangles this frame (retained draws are counted by `draw_calls`).
    pub fn triangle_count(&self) -> usize {
        self.mesh.triangle_count()
    }
    pub fn draw_calls(&self) -> usize {
        self.calls.len()
    }
    pub(crate) fn clear(&mut self) {
        self.mesh.vertices.clear();
        self.mesh.indices.clear();
        self.calls.clear();
        self.palettes.clear();
        self.camera = None;
        self.lighting = None;
        self.mirror = None;
    }
    pub(crate) fn vertices(&self) -> &[Vertex3d] {
        &self.mesh.vertices
    }
    pub(crate) fn indices(&self) -> &[u32] {
        &self.mesh.indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::rig::{Joint, JointTransform};

    fn column() -> Skeleton {
        Skeleton::new(vec![
            Joint {
                name: "base".into(),
                parent: None,
                rest: JointTransform::default(),
            },
            Joint {
                name: "tip".into(),
                parent: Some(0),
                rest: JointTransform::translated([0.0, 1.0, 0.0]),
            },
        ])
        .unwrap()
    }

    #[test]
    fn attributes_read_back_positions_normals_and_uvs_in_buffer_order() {
        let mut mesh = Mesh3d::default();
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        mesh.quad_uv(points, uvs, [1.0; 4]);
        let read: Vec<_> = mesh.attributes().collect();
        assert_eq!(read.len(), mesh.vertex_count());
        for (v, (point, uv)) in read.iter().zip(points.iter().zip(uvs)) {
            assert_eq!((v.position, v.uv), (*point, uv));
            assert_eq!(v.normal, [0.0, 0.0, 1.0]);
        }
    }
    #[test]
    fn weighted_skinning_deforms_bind_vertices_and_validates_influences() {
        let skeleton = column();
        let mut mesh = Mesh3d::default();
        mesh.quad(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
            [1.0; 4],
        );
        let weights = vec![
            VertexWeights {
                joints: [0, 1, 0, 0],
                weights: [0.5, 0.5, 0.0, 0.0]
            };
            4
        ];
        let skin = SkinnedMesh3d::new(mesh.clone(), weights, &skeleton).unwrap();
        let mut pose = skeleton.rest_pose();
        pose.set_local(1, JointTransform::translated([2.0, 1.0, 0.0])).unwrap();
        let result = skin.deform(&skeleton.skin_palette(&pose).unwrap()).unwrap();
        assert!((result.vertices[0].position[0] - 1.0).abs() < 0.0001);
        assert!(
            result
                .vertices
                .iter()
                .all(|v| (Vec3::from_array(v.normal).length() - 1.0).abs() < 0.0001)
        );
        assert_eq!(result.indices, mesh.indices);
        // The GPU layout carries the same influences and bind geometry.
        let gpu = skin.gpu_vertices();
        assert_eq!(gpu.len(), 4);
        assert_eq!(gpu[2].joints, [0, 1, 0, 0]);
        assert_eq!(gpu[2].weights, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(gpu[2].position, [1.0, 2.0, 0.0]);
        assert_eq!(gpu[2].uv, [1.0, 1.0]);
        assert_eq!(std::mem::size_of::<SkinnedVertex3d>(), 72);
        assert_eq!(std::mem::size_of::<Instance>(), 112);
        let mut other_joints = skeleton.joints().to_vec();
        other_joints[0].name = "other-base".into();
        let other = Skeleton::new(other_joints).unwrap();
        assert!(skin.deform(&other.skin_palette(&other.rest_pose()).unwrap()).is_err());
        assert!(SkinnedMesh3d::new(mesh.clone(), vec![VertexWeights::rigid(9); 4], &skeleton).is_err());
        assert!(
            SkinnedMesh3d::new(
                mesh,
                vec![
                    VertexWeights {
                        joints: [0; 4],
                        weights: [0.0; 4]
                    };
                    4
                ],
                &skeleton
            )
            .is_err()
        );
    }

    #[test]
    fn retained_draws_record_instances_and_palettes_for_their_own_skeleton() {
        use crate::immediate::resources::{Resources, Sampling, Texture};
        let skeleton = column();
        let mut mesh = Mesh3d::default();
        mesh.cuboid([0.0; 3], [1.0; 3], [1.0; 4]);
        let skin = SkinnedMesh3d::new(
            mesh.clone(),
            vec![VertexWeights::rigid(1); mesh.vertex_count()],
            &skeleton,
        )
        .unwrap();
        let mut resources = Resources::default();
        let texture = resources.upload_texture(Texture::solid(2, 2, [255, 0, 0, 255]).unwrap(), Sampling::default());
        let solid = resources.upload_mesh(&mesh);
        let skinned = resources.upload_skinned_mesh(&skin);
        let mut scene = Scene3d::default();
        let at = Transform3d {
            translation: [1.0, 2.0, 3.0],
            ..Default::default()
        }
        .to_matrix();
        scene.draw_mesh(solid, at, Material::textured(texture));
        let mut pose = skeleton.rest_pose();
        pose.set_local(1, JointTransform::translated([0.0, 1.5, 0.0])).unwrap();
        let palette = skeleton.skin_palette(&pose).unwrap();
        scene.draw_skinned(skinned, at, &palette, Material::default()).unwrap();
        scene.draw_skinned(skinned, at, &palette, Material::default()).unwrap();
        assert_eq!(scene.draw_calls(), 3);
        assert_eq!(scene.triangle_count(), 0, "retained draws copy no vertices");
        assert_eq!(scene.calls[0].texture, Some(texture));
        assert!(!scene.calls[0].skinned);
        assert_eq!(scene.calls[0].instance.model[3], [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(scene.calls[1].instance.palette, 0);
        assert_eq!(scene.calls[2].instance.palette, 2, "second palette follows the first");
        assert_eq!(scene.palettes.len(), 4);
        assert!((scene.palettes[1][13] - 0.5).abs() < 1e-6, "tip moved up by half");
        // Another skeleton's palette is refused; a reset forgets everything.
        let mut other_joints = skeleton.joints().to_vec();
        other_joints[1].name = "other-tip".into();
        let other = Skeleton::new(other_joints).unwrap();
        assert!(
            scene
                .draw_skinned(
                    skinned,
                    at,
                    &other.skin_palette(&other.rest_pose()).unwrap(),
                    Material::default()
                )
                .is_err()
        );
        scene.clear();
        assert_eq!(scene.draw_calls(), 0);
        assert!(scene.palettes.is_empty());
    }

    #[test]
    fn outlined_materials_carry_their_width_to_the_instance() {
        use crate::immediate::resources::Resources;
        let mut mesh = Mesh3d::default();
        mesh.cuboid([0.0; 3], [1.0; 3], [1.0; 4]);
        let mut resources = Resources::default();
        let solid = resources.upload_mesh(&mesh);
        let mut scene = Scene3d::default();
        let at = Transform3d::default().to_matrix();
        scene.draw_mesh(solid, at, Material::default());
        scene.draw_mesh(solid, at, Material::default().outlined(2.5));
        scene.draw_mesh(solid, at, Material::default().outlined(-1.0));
        assert_eq!(scene.calls[0].instance.outline, 0, "no outline by default");
        assert_eq!(f32::from_bits(scene.calls[1].instance.outline), 2.5);
        assert_eq!(scene.calls[2].instance.outline, 0, "a negative width draws no outline");
        assert_eq!(Instance::IDENTITY.outline, 0);
    }

    #[test]
    fn mesh_parts_validate_and_quads_carry_corner_uvs() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals = [[0.0, 0.0, 2.0]; 3];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let mesh = Mesh3d::from_parts(&positions, &normals, &uvs, &[], &[0, 1, 2]).unwrap();
        assert_eq!(mesh.vertices[1].normal, [0.0, 0.0, 1.0], "normalized");
        assert_eq!(mesh.vertices[1].color, [1.0; 4], "white by default");
        assert!(Mesh3d::from_parts(&positions, &normals, &uvs, &[], &[0, 1, 3]).is_err());
        assert!(Mesh3d::from_parts(&positions, &normals, &uvs, &[], &[0, 1]).is_err());
        assert!(Mesh3d::from_parts(&positions, &normals[..2], &uvs, &[], &[0, 1, 2]).is_err());
        let mut quad = Mesh3d::default();
        quad.quad(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            [1.0; 4],
        );
        assert_eq!(quad.vertices[2].uv, [1.0, 1.0]);
        assert_eq!(quad.vertices[3].uv, [0.0, 1.0]);
    }

    #[test]
    fn projected_points_round_trip_to_the_world_plane() {
        let c = Camera3d::orthographic([0.0, 8.0, 6.0], [0.0, 0.0, 0.0], 8.0, 1.6).unwrap();
        assert!(
            Camera3d::orthographic([0.0, 8.0, 0.0], [0.0; 3], 8.0, 1.6).is_none(),
            "looking down Y"
        );
        assert!(Camera3d::orthographic([0.0, 8.0, 6.0], [0.0; 3], 0.0, 1.6).is_none());
        assert!(Camera3d::orthographic([f32::NAN, 8.0, 6.0], [0.0; 3], 8.0, 1.6).is_none());
        let v = Rect::new(20.0, 30.0, 800.0, 500.0);
        for p in [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [-3.0, 0.0, 2.0]] {
            let result = c.pick_plane(c.project(p, v), v, 0.0).unwrap();
            assert!(Vec3::from_array(result).distance(Vec3::from_array(p)) < 0.002);
        }
    }
    #[test]
    fn perspective_round_trips_picks_and_uses_finite_webgpu_depth() {
        let camera = Camera3d::perspective([0.0, 8.0, 10.0], [0.0; 3], 0.8, 1.6, [0.1, 100.0]).unwrap();
        let viewport = Rect::new(20.0, 30.0, 800.0, 500.0);
        for p in [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [-3.0, 0.0, 2.0]] {
            let picked = camera.pick_plane(camera.project(p, viewport), viewport, 0.0).unwrap();
            assert!(Vec3::from_array(picked).distance(Vec3::from_array(p)) < 0.002);
        }
        let straight = Camera3d::perspective([0.0; 3], [0.0, 0.0, -1.0], 0.8, 1.6, [0.1, 100.0]).unwrap();
        let near = straight.matrix.project_point3(Vec3::new(0.0, 0.0, -0.1));
        let far = straight.matrix.project_point3(Vec3::new(0.0, 0.0, -100.0));
        assert!(near.z.abs() < 0.00001 && (far.z - 1.0).abs() < 0.00001);
        let width_at = |z| straight.project([1.0, 0.0, z], viewport)[0] - straight.project([-1.0, 0.0, z], viewport)[0];
        assert!((width_at(-2.0) / width_at(-4.0) - 2.0).abs() < 0.0001);
    }
    #[test]
    fn invalid_perspective_parameters_never_construct_a_bad_matrix() {
        for (fov, aspect, bounds) in [
            (0.0, 1.0, [0.1, 100.0]),
            (f32::NAN, 1.0, [0.1, 100.0]),
            (0.8, 0.0, [0.1, 100.0]),
            (0.8, 1.0, [0.0, 100.0]),
            (0.8, 1.0, [100.0, 0.1]),
            (0.8, 1.0, [0.1, f32::INFINITY]),
        ] {
            assert!(Camera3d::perspective([0.0, 1.0, 2.0], [0.0; 3], fov, aspect, bounds).is_none());
        }
        for eye in [[0.0; 3], [0.0, 1.0, 0.0], [f32::NAN, 1.0, 2.0]] {
            assert!(Camera3d::perspective(eye, [0.0; 3], 0.8, 1.6, [0.1, 100.0]).is_none());
        }
    }
    #[test]
    fn indexed_mesh_transform_preserves_normals_and_frame_reset_clears_the_view() {
        let mut mesh = Mesh3d::default();
        mesh.cuboid([0.0; 3], [1.0; 3], [1.0; 4]);
        let mut scene = Scene3d::default();
        scene.draw(
            &mesh,
            Transform3d {
                translation: [3.0, 4.0, 5.0],
                scale: [2.0, 3.0, 4.0],
                ..Default::default()
            },
        );
        assert_eq!(scene.triangle_count(), 12);
        assert_eq!(scene.mesh.vertices.len(), 24);
        assert!(
            scene
                .mesh
                .vertices
                .iter()
                .all(|v| (Vec3::from_array(v.normal).length() - 1.0).abs() < 0.001)
        );
        scene.clear();
        assert_eq!(scene.triangle_count(), 0);
        assert!(scene.camera.is_none());
    }
}
