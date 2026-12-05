//! Retained GPU resources an application creates once and then draws by handle: RGBA textures
//! with generated mip chains, static meshes and skinned meshes. Applications never touch the
//! device; they queue commands here and the renderer applies them before the next frame's pass,
//! so a handle can be drawn in the very frame it was created. Releasing a handle that a frame
//! still draws skips that draw. Bevy's asset/handle split (bevy_asset) was reviewed first as a
//! design reference; this implementation is independent and far smaller.
use crate::immediate::scene::{Mesh3d, SkinnedMesh3d, SkinnedVertex3d, Vertex3d};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceError(pub String);
impl std::fmt::Display for ResourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ResourceError {}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureHandle(pub(crate) u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MeshHandle(pub(crate) u32);
/// A skinned mesh remembers the skeleton definition it was bound to; palettes of another
/// skeleton are rejected at draw time.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SkinnedMeshHandle {
    pub(crate) id: u32,
    pub(crate) signature: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Wrap {
    #[default]
    Clamp,
    Repeat,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Filter {
    #[default]
    Linear,
    Nearest,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Sampling {
    pub wrap: Wrap,
    pub filter: Filter,
}

/// CPU image of 8-bit RGBA texels, sRGB-encoded like a PNG; the GPU samples it as linear colour.
/// A `linear` texture (normal maps and other data) is sampled as stored instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Texture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    linear: bool,
}
impl Texture {
    /// Largest side accepted: the WebGPU downlevel default the renderer requests.
    pub const MAX_SIDE: u32 = 2048;
    pub fn rgba8(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, ResourceError> {
        if width == 0 || height == 0 || width > Self::MAX_SIDE || height > Self::MAX_SIDE {
            return Err(ResourceError(format!(
                "Texture sides must be 1..={} texels, got {width}x{height}",
                Self::MAX_SIDE
            )));
        }
        if rgba.len() != (width * height * 4) as usize {
            return Err(ResourceError(format!(
                "Texture {width}x{height} needs {} bytes, got {}",
                width * height * 4,
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
            linear: false,
        })
    }
    /// The same texels marked as data: sampled without the sRGB decode (normal maps).
    pub fn linear(self) -> Self {
        Self { linear: true, ..self }
    }
    pub fn is_linear(&self) -> bool {
        self.linear
    }
    pub fn solid(width: u32, height: u32, color: [u8; 4]) -> Result<Self, ResourceError> {
        Self::rgba8(width, height, color.repeat((width * height) as usize))
    }
    /// Decodes a PNG (8-bit RGB, RGBA, grey or grey-alpha; palettes expanded, 16-bit reduced)
    /// with the `image` crate.
    pub fn from_png(bytes: &[u8]) -> Result<Self, ResourceError> {
        crate::immediate::glb_model::decode_png(bytes)
    }
    /// A copy of the texels as mutable bytes for application-side composition.
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
    pub fn texel(&self, x: u32, y: u32) -> [u8; 4] {
        let at = ((y.min(self.height - 1) * self.width + x.min(self.width - 1)) * 4) as usize;
        [self.rgba[at], self.rgba[at + 1], self.rgba[at + 2], self.rgba[at + 3]]
    }
    /// Every mip level from this image down to 1x1, each a 2x2 box filter of the previous one
    /// (averaged on the encoded bytes, which slightly darkens high-contrast detail; fine for
    /// stylised art). Odd sides repeat their last texel.
    pub fn mip_levels(&self) -> Vec<Texture> {
        let mut levels = vec![self.clone()];
        while let Some(last) = levels.last()
            && (last.width > 1 || last.height > 1)
        {
            let width = (last.width / 2).max(1);
            let height = (last.height / 2).max(1);
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            for y in 0..height {
                for x in 0..width {
                    let samples = [
                        last.texel(x * 2, y * 2),
                        last.texel(x * 2 + 1, y * 2),
                        last.texel(x * 2, y * 2 + 1),
                        last.texel(x * 2 + 1, y * 2 + 1),
                    ];
                    for channel in 0..4 {
                        let sum: u32 = samples.iter().map(|s| u32::from(s[channel])).sum();
                        rgba.push(((sum + 2) / 4) as u8);
                    }
                }
            }
            levels.push(Texture {
                width,
                height,
                rgba,
                linear: last.linear,
            });
        }
        levels
    }
}

pub(crate) enum Command {
    Texture {
        handle: TextureHandle,
        texture: Texture,
        sampling: Sampling,
    },
    Mesh {
        id: u32,
        vertices: Vec<Vertex3d>,
        indices: Vec<u32>,
    },
    SkinnedMesh {
        id: u32,
        vertices: Vec<SkinnedVertex3d>,
        indices: Vec<u32>,
    },
    ReleaseTexture(TextureHandle),
    ReleaseMesh(u32),
}

/// Handle allocator and command queue, owned by the host and offered to `App::resources`.
#[derive(Default)]
pub struct Resources {
    next: u32,
    commands: Vec<Command>,
    live_textures: usize,
    live_meshes: usize,
}
impl Resources {
    fn allocate(&mut self) -> u32 {
        self.next += 1;
        self.next
    }
    pub fn upload_texture(&mut self, texture: Texture, sampling: Sampling) -> TextureHandle {
        let handle = TextureHandle(self.allocate());
        self.live_textures += 1;
        self.commands.push(Command::Texture {
            handle,
            texture,
            sampling,
        });
        handle
    }
    pub fn upload_mesh(&mut self, mesh: &Mesh3d) -> MeshHandle {
        let id = self.allocate();
        self.live_meshes += 1;
        self.commands.push(Command::Mesh {
            id,
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
        });
        MeshHandle(id)
    }
    pub fn upload_skinned_mesh(&mut self, mesh: &SkinnedMesh3d) -> SkinnedMeshHandle {
        let id = self.allocate();
        self.live_meshes += 1;
        self.commands.push(Command::SkinnedMesh {
            id,
            vertices: mesh.gpu_vertices(),
            indices: mesh.indices().to_vec(),
        });
        SkinnedMeshHandle {
            id,
            signature: mesh.signature(),
        }
    }
    pub fn release_texture(&mut self, handle: TextureHandle) {
        self.live_textures = self.live_textures.saturating_sub(1);
        self.commands.push(Command::ReleaseTexture(handle));
    }
    pub fn release_mesh(&mut self, handle: MeshHandle) {
        self.live_meshes = self.live_meshes.saturating_sub(1);
        self.commands.push(Command::ReleaseMesh(handle.0));
    }
    pub fn release_skinned_mesh(&mut self, handle: SkinnedMeshHandle) {
        self.live_meshes = self.live_meshes.saturating_sub(1);
        self.commands.push(Command::ReleaseMesh(handle.id));
    }
    /// Commands queued since the renderer last took them.
    pub fn pending(&self) -> usize {
        self.commands.len()
    }
    /// Textures and meshes created minus released, as the application sees them.
    pub fn live(&self) -> (usize, usize) {
        (self.live_textures, self.live_meshes)
    }
    pub(crate) fn take(&mut self) -> Vec<Command> {
        std::mem::take(&mut self.commands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn textures_validate_sizes_and_build_box_filtered_mip_chains() {
        assert!(Texture::rgba8(0, 4, vec![]).is_err());
        assert!(Texture::rgba8(4, 4, vec![0; 10]).is_err());
        assert!(Texture::rgba8(Texture::MAX_SIDE + 1, 1, vec![0; 4 * 2049]).is_err());
        let mut rgba = Vec::new();
        for y in 0..48 {
            for x in 0..64 {
                let on = (x / 8 + y / 8) % 2 == 0;
                rgba.extend(if on { [200, 100, 0, 255] } else { [0, 100, 200, 255] });
            }
        }
        let texture = Texture::rgba8(64, 48, rgba).unwrap();
        let levels = texture.mip_levels();
        let sizes: Vec<_> = levels.iter().map(|l| (l.width(), l.height())).collect();
        assert_eq!(sizes, [(64, 48), (32, 24), (16, 12), (8, 6), (4, 3), (2, 1), (1, 1)]);
        // Three halvings turn 8-texel checks into single texels; the fourth averages them.
        assert_eq!(levels[3].texel(0, 0), [200, 100, 0, 255]);
        assert_eq!(levels[3].texel(1, 0), [0, 100, 200, 255]);
        assert_eq!(levels[4].texel(0, 0), [100, 100, 100, 255]);
        assert_eq!(levels[6].texel(0, 0)[3], 255);
        assert!(!texture.is_linear());
        assert!(texture.clone().linear().mip_levels().iter().all(Texture::is_linear));
        let solid = Texture::solid(5, 3, [9, 8, 7, 6]).unwrap();
        assert!(
            solid
                .mip_levels()
                .iter()
                .all(|l| l.rgba().chunks(4).all(|t| t == [9, 8, 7, 6]))
        );
    }

    #[test]
    fn handles_are_unique_and_commands_queue_until_taken() {
        let mut resources = Resources::default();
        let a = resources.upload_texture(Texture::solid(1, 1, [255; 4]).unwrap(), Sampling::default());
        let mut mesh = Mesh3d::default();
        mesh.cuboid([0.0; 3], [1.0; 3], [1.0; 4]);
        let b = resources.upload_mesh(&mesh);
        assert_ne!(a.0, b.0);
        assert_eq!(resources.pending(), 2);
        assert_eq!(resources.live(), (1, 1));
        let taken = resources.take();
        assert_eq!(taken.len(), 2);
        assert_eq!(resources.pending(), 0);
        resources.release_mesh(b);
        resources.release_texture(a);
        assert_eq!(resources.live(), (0, 0));
        assert!(matches!(
            resources.take().as_slice(),
            [Command::ReleaseMesh(_), Command::ReleaseTexture(_)]
        ));
    }
}
