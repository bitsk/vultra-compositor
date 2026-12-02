// SPDX-License-Identifier: GPL-3.0-or-later
//! Requested readback of the actual pre-present panel. Capture runs are
//! opt-in and carry transfer overhead. Both eyes remain in their native layout.
use crate::atw::Source;
use crate::native::{Display, Frame, Pose, Scanout};
use anyhow::{Context, Result, ensure};
use ash::vk;
use std::{fs, path::PathBuf, rc::Rc};
use vultra_gpu::{Buffer, Gpu};
struct Pending {
    bytes: Buffer,
    frame: i64,
    metadata: String,
}
pub(crate) struct Capture {
    dir: PathBuf,
    pending: [Option<Pending>; 2],
}
impl Capture {
    pub fn configured() -> Result<Option<Self>> {
        let Some(dir) = std::env::var_os("VULTRA_ATW_CAPTURE_DIR").map(PathBuf::from) else {
            return Ok(None);
        };
        ensure!(dir.is_dir(), "ATW capture directory must exist");
        Ok(Some(Self {
            dir,
            pending: [None, None],
        }))
    }
    pub fn retire(&mut self, slot: usize) -> Result<()> {
        if let Some(p) = self.pending[slot].take() {
            let base = self.dir.join(format!("panel-{}", p.frame));
            std::fs::write(base.with_extension("rgba8"), p.bytes.read()?)?;
            std::fs::write(base.with_extension("json"), p.metadata)?;
        }
        Ok(())
    }
    pub fn request(&self) -> Result<Option<String>> {
        match fs::read_to_string(self.dir.join("request")) {
            Ok(spec) => Ok(Some(spec)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        gpu: &Rc<Gpu>,
        display: &Display,
        f: &Frame,
        scan: &Scanout,
        source: Source,
        poses: [Pose; 2],
        latch: i64,
        mode: &str,
        focus: bool,
        spec: &str,
    ) -> Result<()> {
        let mut fields = spec.split_whitespace();
        let requested = fields.next().unwrap_or("");
        ensure!(
            matches!(requested, "scan" | "warp" | "scene"),
            "capture request needs scan, scene or warp"
        );
        let min_angle = fields
            .next()
            .unwrap_or("0")
            .parse::<f64>()
            .context("minimum physical rotation in degrees")?;
        ensure!(
            min_angle.is_finite() && (0.0..=180.).contains(&min_angle) && fields.next().is_none(),
            "invalid capture angle"
        );
        let delta = super::atw::relative(source.poses[0].rotation, poses[0].rotation);
        let sine = delta[..3]
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        let angle = 2. * sine.atan2(f64::from(delta[3]).abs()).to_degrees();
        if (requested != "scan" && mode != requested) || angle < min_angle {
            return Ok(());
        }
        let extent = display.info.extent;
        let slot = f.slot as usize;
        ensure!(self.pending[slot].is_none(), "unretired ATW readback");
        let bytes = Buffer::host(
            gpu.clone(),
            4 * u64::from(extent.width) * u64::from(extent.height),
            vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(scan.image)
                .subresource_range(range)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        unsafe {
            gpu.device.cmd_pipeline_barrier(
                f.cmd,
                S::COLOR_ATTACHMENT_OUTPUT | S::TRANSFER,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    L::PRESENT_SRC_KHR,
                    L::TRANSFER_SRC_OPTIMAL,
                    A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_READ,
                    A::TRANSFER_READ,
                )],
            );
            gpu.device.cmd_copy_image_to_buffer(
                f.cmd,
                scan.image,
                L::TRANSFER_SRC_OPTIMAL,
                bytes.handle,
                &[region],
            );
            let host = vk::BufferMemoryBarrier::default()
                .buffer(bytes.handle)
                .size(vk::WHOLE_SIZE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_access_mask(A::HOST_READ);
            gpu.device.cmd_pipeline_barrier(
                f.cmd,
                S::TRANSFER,
                S::HOST | S::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[host],
                &[barrier(
                    L::TRANSFER_SRC_OPTIMAL,
                    L::PRESENT_SRC_KHR,
                    A::TRANSFER_READ,
                    A::empty(),
                )],
            );
        }
        let fmt = if display.info.format == vk::Format::B8G8R8A8_SRGB {
            "BGRA8_SRGB"
        } else {
            "RGBA8_SRGB"
        };
        let viewports = display.info.eyes.map(|e| e.viewport);
        let rotations = poses.map(|p| p.rotation);
        let source_rotations = source.poses.map(|p| p.rotation);
        let positions = poses.map(|p| p.position);
        let source_positions = source.poses.map(|p| p.position);
        let metadata = format!(
            "{{\"width\":{},\"height\":{},\"format\":\"{}\",\"viewports\":{:?},\"mode\":\"{}\",\"frame\":{},\"source_frame\":{},\"prediction_ns\":{},\"source_prediction_ns\":{},\"sensor_sample_ns\":{},\"latch_ns\":{},\"source_latch_ns\":{},\"source_rotations\":{:?},\"rotations\":{:?},\"source_positions\":{:?},\"positions\":{:?},\"angle_degrees\":{},\"focus_direct_eligible\":{}}}\n",
            extent.width,
            extent.height,
            fmt,
            viewports,
            mode,
            f.id,
            source.frame,
            f.predicted_ns,
            source.predicted,
            scan.sensor_sample_ns,
            latch,
            source.read,
            source_rotations,
            rotations,
            source_positions,
            positions,
            angle,
            focus
        );
        self.pending[slot] = Some(Pending {
            bytes,
            frame: f.id,
            metadata,
        });
        fs::remove_file(self.dir.join("request"))?;
        Ok(())
    }
}
