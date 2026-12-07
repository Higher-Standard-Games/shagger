//! SHAG `src/engine/sprites/RigSprite.ts`: a rig-driven pixel figure in the
//! world, a [`RigFigure`](super::rig::rig_figure) drawn on the CPU into a
//! small RGBA texture, shown on a [`LitSprite`] standing at the figure's
//! feet. The sprite then gets the light grid, the shadow, the outline and
//! the rim light like a drawn sprite.
//!
//! The caller decides when the picture changes (a pose step, a new view
//! angle) and hands over RGBA pixels with `upload`; the drawing itself is
//! `rasterize_figure` + `colorize_figure`, so pictures can be cached and
//! shared between figures.
//!
//! The picture is drawn looking down at `pitch`, while the sprite stands
//! upright; the sprite is stretched by 1 / cos(pitch) so the picture lands
//! on screen at the size it was drawn.
//!
//! What changed: the texture is a [`RigSpriteTexture`] the game makes and
//! uploads to (`upload` takes the GPU). SHAGGER's `LitSprite` has no
//! vertical scale, so the stretch is the rig sprite's own
//! ([`RigSprite::scale_y`]): draw it with [`RigSprite::instance`] and
//! [`RigSprite::glow_instance`] (the sprite's own, scaled) and the
//! sprite's `shadow_instance` (which, as SHAG's, does not stretch).

use shagger_shared::js::{js_cos, js_max};

use super::lit_sprite::{LitSprite, LitSpriteOptions};
use super::sprite_glow::SpriteGlowInstance;
use super::sprite_materials::{FrameSheet, SpriteInstance, SpritePipelines, SpriteSheetTexture, sprite_instance};
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose};
use crate::rendering::gpu::Gpu;

/// `RigSprite`.
#[derive(Debug, Clone)]
pub struct RigSprite {
    pub sprite: LitSprite,
    pub width: u32,
    pub height: u32,
    /// Art pixels to raise the figure by. The quad stands upright at the
    /// feet, but the picture is drawn looking down, so a foot stepping
    /// towards the camera lands below the feet point and the ground hides
    /// it; a lift of a few pixels keeps feet on the ground. 0 = off.
    pub lift: f64,
    /// `sprite.mesh.scaling.y`: the stretch for a picture drawn looking
    /// down.
    pub scale_y: f64,
    foot_margin: f64,
    units_per_pixel: f64,
}

impl RigSprite {
    /// `new RigSprite(name, scene, width, height, options)`; `foot_margin`
    /// is 1 when left out.
    #[must_use]
    pub fn new(width: u32, height: u32, foot_margin: Option<f64>, sprite: &LitSpriteOptions) -> Self {
        let mut lit = LitSprite::new(
            FrameSheet {
                frame_width: f64::from(width),
                frame_height: f64::from(height),
                columns: 1.0,
                rows: 1.0,
            },
            sprite,
        );
        lit.set_frame(0, 0);
        Self {
            sprite: lit,
            width,
            height,
            lift: 0.0,
            scale_y: 1.0,
            foot_margin: foot_margin.unwrap_or(1.0),
            units_per_pixel: sprite.units_per_pixel,
        }
    }

    /// `place`: stand at `feet`, stretched for a picture drawn looking down
    /// at `pitch` radians.
    pub fn place(&mut self, feet: Vector3, pitch: f64) {
        let cos_pitch = js_max(0.2, js_cos(pitch));
        self.sprite.position = feet;
        self.scale_y = 1.0 / cos_pitch;
        self.sprite.position.y += ((self.lift - self.foot_margin) * self.units_per_pixel) / cos_pitch;
    }

    /// The quad's world matrix: the sprite's, stretched by `scale_y`.
    #[must_use]
    pub fn world_matrix(&self) -> Matrix {
        let scaling = Vector3::new(if self.sprite.flipped() { -1.0 } else { 1.0 }, self.scale_y, 1.0);
        compose(
            scaling,
            Quaternion::rotation_yaw_pitch_roll(self.sprite.rotation_y(), 0.0, 0.0),
            self.sprite.position,
        )
    }

    /// The figure for the sprite pipeline, drawn over its
    /// [`RigSpriteTexture`]; `None` when hidden.
    #[must_use]
    pub fn instance(&self) -> Option<SpriteInstance> {
        let sprite = &self.sprite;
        if !sprite.visible {
            return None;
        }
        let half = sprite.width / 2.0;
        let e = sprite.emissive();
        Some(sprite_instance(
            &self.world_matrix(),
            [e[0], e[1], e[2], 1.0],
            sprite.edges().map(super::sprite_edge_plugin::SpriteEdgeState::uniforms),
            sprite.uvs(),
            [-half, 0.0, half, sprite.height],
        ))
    }

    /// The sprite's glow, stretched with it; `None` without one or while
    /// it is hidden.
    #[must_use]
    pub fn glow_instance(&self) -> Option<SpriteGlowInstance> {
        let glow = self.sprite.glow.as_ref().filter(|g| g.visible())?;
        Some(glow.instance(&self.world_matrix(), self.sprite.pixel_aa))
    }
}

/// The figure's texture (`RawTexture`, RGBA, nearest, clamped, no
/// mipmaps), bound as the sprite pipelines bind a sheet.
pub struct RigSpriteTexture {
    texture: wgpu::Texture,
    pub sheet: SpriteSheetTexture,
}

impl RigSpriteTexture {
    /// A clear `width` × `height` picture.
    #[must_use]
    pub fn new(gpu: &Gpu, pipelines: &SpritePipelines, label: &str, width: u32, height: u32) -> Self {
        let device = &gpu.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rig sprite nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipelines.sheet_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            texture,
            sheet: SpriteSheetTexture {
                bind_group,
                width,
                height,
            },
        }
    }

    /// `upload`: new pixels (RGBA, row 0 at the top, width × height).
    pub fn upload(&self, gpu: &Gpu, rgba: &[u8]) {
        let (width, height) = (self.sheet.width, self.sheet.height);
        if width == 0 || height == 0 {
            return;
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
    use crate::rendering::world_renderer::DEPTH_FORMAT;
    use crate::sprites::lit_sprite::SpriteLightContext;
    use crate::sprites::sprite_materials::SpriteDrawList;
    use shagger_shared::animation::rig_clip::RigPose;
    use shagger_shared::sprites::rig::rig_figure::{
        Part, PartShape, RasterOptions, RigBuffer, RigFigure, RigView, colorize_figure, rasterize_figure,
    };

    const W: u32 = 96;
    const H: u32 = 96;

    /// A green post 1.6 units tall, drawn 30 pixels to the unit.
    fn picture(width: usize, height: usize) -> Vec<u8> {
        let pose = RigPose {
            positions: vec![0.0, 0.0, 0.0, 0.0, 1.6, 0.0],
            rotations: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        let figure = RigFigure {
            parts: vec![Part {
                slot: 1,
                frame: 0,
                paint: None,
                bias: None,
                flat: true,
                shape: PartShape::Tube {
                    a: 0,
                    b: 1,
                    radius: vec![[0.0, 5.0]],
                    squash: None,
                    extend_a: None,
                    extend_b: None,
                    offset: None,
                },
            }],
            marks: Vec::new(),
            pixels_per_unit: 30.0,
        };
        let mut buffer = RigBuffer::new(width, height);
        rasterize_figure(
            &figure,
            &pose,
            RigView::default(),
            &mut buffer,
            &RasterOptions::default(),
        );
        let green = [0.0, 255.0, 0.0];
        colorize_figure(&buffer, &[None, Some(vec![green, green, green, [0.0, 60.0, 0.0]])])
    }

    #[test]
    fn a_rig_sprite_shows_its_picture_stretched() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (width, height) = (24u32, 56u32);
        let mut sprite = RigSprite::new(
            width,
            height,
            None,
            &LitSpriteOptions {
                units_per_pixel: 1.0,
                ..LitSpriteOptions::default()
            },
        );
        let eye = Vector3::new(0.0, 28.0, -90.0);
        let draw = |sprite: &mut RigSprite, pitch: f64| {
            sprite.place(Vector3::zero(), pitch);
            let grid = |_| None;
            let mut random = || 0.5;
            let mut ctx = SpriteLightContext {
                keep_hue: false,
                grid: &grid,
                occlusion: None,
                dt: 0.016,
                random: &mut random,
            };
            sprite.sprite.update_lighting(eye, &mut ctx);
            let pipelines = SpritePipelines::new(&gpu, OFFSCREEN_FORMAT);
            let texture = RigSpriteTexture::new(&gpu, &pipelines, "rig", width, height);
            texture.upload(&gpu, &picture(width as usize, height as usize));
            let camera = Camera {
                position: glam::Vec3::new(0.0, 28.0, -90.0),
                ..Camera::default()
            };
            pipelines.prepare(&gpu, camera.view_projection(1.0));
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
                let mut list = SpriteDrawList::new();
                list.sprites.extend(sprite.instance());
                list.upload(&gpu);
                list.draw_opaque(&mut pass, &pipelines, &texture.sheet);
            }
            read_back(&gpu, encoder, &out, W, H)
        };
        let rows = |rgba: &[u8]| {
            (0..H as usize)
                .filter(|y| {
                    (0..W as usize).any(|x| {
                        let p = &rgba[(y * W as usize + x) * 4..];
                        p[1] > 200 && p[0] < 40
                    })
                })
                .count()
        };
        let upright = draw(&mut sprite, 0.0);
        let tall = rows(&upright);
        assert!(tall > 20, "the post shows: {tall} rows");
        // Drawn looking down, the sprite stands 1 / cos(pitch) taller.
        let stretched = draw(&mut sprite, 0.9);
        assert!((sprite.scale_y - 1.0 / 0.9f64.cos()).abs() < 1e-12);
        assert!(
            rows(&stretched) > tall + 5,
            "stretched taller: {} > {tall}",
            rows(&stretched)
        );
    }
}
