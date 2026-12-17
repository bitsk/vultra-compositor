// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Atlas, colour_layers, colour_range, generate_mips, image_barrier, mip_count};
use crate::environment::{Environment, astc_level_bytes};
use anyhow::{Result, ensure};
use ash::vk;
use std::{path::Path, rc::Rc};
use vultra_gpu::{Buffer, Gpu};

/// A world-fixed equirectangular image with an upload retired by its frame slot.
pub struct PanoramaTexture {
    image: Atlas,
    sampler: vk::Sampler,
    yaw: f32,
    pixels: Option<Vec<u8>>,
    astc: bool,
    upload: Option<(usize, Buffer)>,
    bytes_uploaded: u64,
}

impl PanoramaTexture {
    pub fn load(gpu: Rc<Gpu>, manifest: &Path) -> Result<Self> {
        Self::from_environment(gpu, Environment::load(manifest)?)
    }

    pub fn from_environment(gpu: Rc<Gpu>, env: Environment) -> Result<Self> {
        let levels = mip_count(env.width, env.height);
        let astc_format = vk::Format::ASTC_4X4_SRGB_BLOCK;
        let astc_usable = env.astc.is_some()
            && unsafe {
                let features = gpu
                    .instance
                    .get_physical_device_format_properties(gpu.physical, astc_format);
                features
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
                    && gpu
                        .instance
                        .get_physical_device_image_format_properties(
                            gpu.physical,
                            astc_format,
                            vk::ImageType::TYPE_2D,
                            vk::ImageTiling::OPTIMAL,
                            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                            vk::ImageCreateFlags::empty(),
                        )
                        .is_ok_and(|p| {
                            p.max_extent.width >= env.width
                                && p.max_extent.height >= env.height
                                && p.max_mip_levels >= levels
                        })
            };
        let (format, pixels, reason) =
            if let Some(asset) = env.astc.as_ref().filter(|_| astc_usable) {
                (astc_format, asset.read(env.width, env.height)?, "packaged")
            } else {
                let format = vk::Format::R8G8B8A8_SRGB;
                let f = unsafe {
                    gpu.instance
                        .get_physical_device_format_properties(gpu.physical, format)
                };
                ensure!(
                    f.optimal_tiling_features.contains(
                        vk::FormatFeatureFlags::BLIT_SRC
                            | vk::FormatFeatureFlags::BLIT_DST
                            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                    ),
                    "sRGB equirectangular images require linearly filtered mip blits"
                );
                (
                    format,
                    env.rgba,
                    if env.astc.is_some() {
                        "unsupported_format"
                    } else {
                        "png_only"
                    },
                )
            };
        eprintln!(
            "PANORAMA_TEXTURE theme={} format={format:?} levels={levels} upload_bytes={} source={reason}",
            env.id,
            pixels.len()
        );
        let image = Atlas::with_levels(
            gpu,
            env.width,
            env.height,
            levels,
            format,
            vk::ComponentMapping::default(),
        )?;
        let sampler = unsafe {
            image.gpu.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod((levels - 1) as f32),
                None,
            )?
        };
        Ok(Self {
            image,
            sampler,
            yaw: env.yaw,
            pixels: Some(pixels),
            astc: astc_usable,
            upload: None,
            bytes_uploaded: 0,
        })
    }

    pub(super) fn retire_upload(&mut self, slot: usize) {
        if self
            .upload
            .as_ref()
            .is_some_and(|(owner, _)| *owner == slot)
        {
            self.upload = None;
        }
    }

    /// Call after begin retires this slot and before beginning the panel render pass.
    pub fn record_upload(&mut self, cmd: vk::CommandBuffer, slot: usize) -> Result<()> {
        self.retire_upload(slot);
        let Some(pixels) = self.pixels.as_ref() else {
            return Ok(());
        };
        let gpu = &self.image.gpu;
        let staging = Buffer::host(
            Rc::clone(gpu),
            pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(pixels)?;
        let extent = vk::Extent3D {
            width: self.image.width,
            height: self.image.height,
            depth: 1,
        };
        unsafe {
            let barrier = image_barrier(
                self.image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            )
            .subresource_range(colour_range().level_count(self.image.levels));
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            let mut offset = 0;
            let copies: Vec<_> = (0..if self.astc { self.image.levels } else { 1 })
                .map(|level| {
                    let width = (extent.width >> level).max(1);
                    let height = (extent.height >> level).max(1);
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(colour_layers().mip_level(level))
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        });
                    offset += u64::from(astc_level_bytes(width, height));
                    region
                })
                .collect();
            gpu.device.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                self.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
            if self.astc {
                let ready = image_barrier(
                    self.image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )
                .subresource_range(colour_range().level_count(self.image.levels));
                gpu.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[ready],
                );
            } else {
                generate_mips(
                    gpu,
                    cmd,
                    self.image.image,
                    extent.width,
                    extent.height,
                    self.image.levels,
                    None,
                );
            }
        }
        self.bytes_uploaded = staging.size;
        self.upload = Some((slot, staging));
        self.pixels = None;
        Ok(())
    }

    pub fn view(&self) -> vk::ImageView {
        self.image.view
    }

    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    pub fn yaw(&self) -> f32 {
        self.yaw
    }

    pub fn bytes_uploaded(&self) -> u64 {
        self.bytes_uploaded
    }
}

impl Drop for PanoramaTexture {
    fn drop(&mut self) {
        unsafe { self.image.gpu.device.destroy_sampler(self.sampler, None) }
    }
}
