// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Atlas, colour_layers, colour_range, generate_mips, image_barrier, mip_count};
use crate::environment::Environment;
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
    upload: Option<(usize, Buffer)>,
    bytes_uploaded: u64,
}

impl PanoramaTexture {
    pub fn load(gpu: Rc<Gpu>, manifest: &Path) -> Result<Self> {
        Self::from_environment(gpu, Environment::load(manifest)?)
    }

    pub fn from_environment(gpu: Rc<Gpu>, env: Environment) -> Result<Self> {
        let features = unsafe {
            gpu.instance
                .get_physical_device_format_properties(gpu.physical, vk::Format::R8G8B8A8_SRGB)
        };
        ensure!(
            features.optimal_tiling_features.contains(
                vk::FormatFeatureFlags::BLIT_SRC
                    | vk::FormatFeatureFlags::BLIT_DST
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            ),
            "sRGB equirectangular images require linearly filtered mip blits"
        );
        let levels = mip_count(env.width, env.height);
        let image = Atlas::with_levels(
            gpu,
            env.width,
            env.height,
            levels,
            vk::Format::R8G8B8A8_SRGB,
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
                    // Panorama shaders specify their LOD. No derivative-based
                    // anisotropic footprint is required for these samples.
                    .max_lod((levels - 1) as f32),
                None,
            )?
        };
        Ok(Self {
            image,
            sampler,
            yaw: env.yaw,
            pixels: Some(env.rgba),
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
            gpu.device.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                self.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(colour_layers())
                    .image_extent(extent)],
            );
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
