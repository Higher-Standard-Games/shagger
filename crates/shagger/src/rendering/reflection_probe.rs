//! Optional prefiltered static specular environment for PBR models.
//!
//! Native extension: the application provides linear radiance in cubemap
//! face order (+X, -X, +Y, -Y, +Z, -Z), top-to-bottom rows.
use super::gpu::Gpu;

/// Six faces of linear RGB radiance per mip (sharp to rough). Mip roughness
/// is linearly spaced between zero and one. Coordinates are engine Y-up.
#[derive(Debug, Clone)]
pub struct SpecularProbe {
    pub base_size: u32,
    pub levels: Vec<[Vec<[f32; 3]>; 6]>,
    pub intensity: f32,
}

impl SpecularProbe {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.base_size == 0
            || !self.base_size.is_power_of_two()
            || self.levels.is_empty()
            || self.levels.len() > self.base_size.ilog2() as usize + 1
            || !self.intensity.is_finite()
            || self.intensity < 0.0
        {
            return Err("invalid specular probe dimensions, levels or intensity");
        }
        for (mip, faces) in self.levels.iter().enumerate() {
            let n = (self.base_size >> mip).max(1) as usize;
            let count = n.checked_mul(n).ok_or("probe face too large")?;
            if faces.iter().any(|face| {
                face.len() != count
                    || face
                        .iter()
                        .flatten()
                        .any(|c| !c.is_finite() || !(0.0..=65504.0).contains(c))
            }) {
                return Err("invalid specular probe face radiance");
            }
        }
        Ok(())
    }

    pub(crate) fn upload(&self, gpu: &Gpu) -> Result<wgpu::TextureView, &'static str> {
        self.validate()?;
        if self.base_size > gpu.device.limits().max_texture_dimension_2d {
            return Err("specular probe exceeds GPU texture limits");
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("specular environment"),
            size: wgpu::Extent3d {
                width: self.base_size,
                height: self.base_size,
                depth_or_array_layers: 6,
            },
            mip_level_count: self.levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Linear half-float storage allows filtering in radiance space.
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip, faces) in self.levels.iter().enumerate() {
            let size = (self.base_size >> mip).max(1);
            for (face, pixels) in faces.iter().enumerate() {
                let data: Vec<u16> = pixels
                    .iter()
                    .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 1.0].map(|v| half::f16::from_f32(v).to_bits()))
                    .collect();
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: mip as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: face as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&data),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size * 8),
                        rows_per_image: Some(size),
                    },
                    wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        Ok(texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        }))
    }

    pub(crate) fn black() -> Self {
        Self {
            base_size: 1,
            levels: vec![std::array::from_fn(|_| vec![[0.0; 3]])],
            intensity: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_checks_all_faces_and_levels() {
        let mut probe = SpecularProbe {
            base_size: 2,
            levels: vec![
                std::array::from_fn(|_| vec![[2.0; 3]; 4]),
                std::array::from_fn(|_| vec![[1.0; 3]]),
            ],
            intensity: 1.0,
        };
        assert!(probe.validate().is_ok());
        probe.levels[1][2][0][0] = f32::NAN;
        assert!(probe.validate().is_err());
        probe.levels[1][2][0][0] = 1.0;
        probe.levels[0][4].pop();
        assert!(probe.validate().is_err());
    }
    #[test]
    fn disabled_probe_is_valid() {
        assert!(SpecularProbe::black().validate().is_ok());
    }
}
