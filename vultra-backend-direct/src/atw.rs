// SPDX-License-Identifier: GPL-3.0-or-later
//! Full-resolution, already lens-corrected history. Only ordinary scene renders
//! populate this ring. A reprojected frame is never used as its own source.
use crate::atw_optics::{DIM, inverse};
use crate::{
    DirectRenderer, Eye, Panorama, Surface, Texture, bytes,
    native::{Display, Pose, Scanout},
};
use anyhow::{Result, ensure};
use ash::vk;
use hyperspace_scene::spatial::Frame;
use std::rc::Rc;
use vultra_gpu::{Buffer, Gpu};

const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
struct HistoryImage {
    gpu: Rc<Gpu>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    source: Option<Source>,
    ready_after: i64,
    initialized: bool,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct FocusProof {
    uncovered: Option<vk::Rect2D>,
    hidden: Option<vk::Rect2D>,
}
#[derive(Clone, Copy)]
pub(crate) struct Source {
    pub frame: i64,
    pub predicted: i64,
    pub read: i64,
    pub poses: [Pose; 2],
    pub focus: Option<Frame>,
    pub focus_key: u64,
    pub revision: u64,
    pub settled: bool,
    pub presentation: Option<xr_agent_avatar::Presentation>,
    pub sensor_ns: i64,
    pub packets: u64,
    pub camera_until: i64,
    pub clear: [FocusProof; 2],
}
impl Source {
    // Rotation-only history cannot fill disocclusions caused by translation.
    // Restrict reuse to short measured excursions from the actual rendered eyes.
    pub fn near(&self, poses: &[Pose; 2], rotation_degrees: f32, distance_m: f32) -> bool {
        poses_near(&self.poses, poses, rotation_degrees, distance_m)
    }
}

pub(super) fn poses_near(reference: &[Pose; 2], poses: &[Pose; 2], rotation_degrees: f32, distance_m: f32) -> bool {
    let max_sine = (0.5 * rotation_degrees.to_radians()).sin();
    reference.iter().zip(poses).all(|(a, b)| {
        let q = relative(a.rotation, b.rotation);
        let shift = a
            .position
            .iter()
            .zip(b.position)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>();
        q[..3].iter().map(|x| x * x).sum::<f32>() <= max_sine * max_sine
            && shift <= distance_m * distance_m
    })
}

/// Compare the cyclopean neck pivots so the rotated eye offsets, including
/// half the IPD, do not look like translational disocclusion.
pub(super) fn turn_delta(previous: &[Pose; 2], current: &[Pose; 2]) -> (f32, f32) {
    fn pivot(eyes: &[Pose; 2]) -> [f32; 3] {
        let [x, y, z, w] = eyes[0].rotation;
        let back = [
            2. * (x * z + w * y),
            2. * (y * z - w * x),
            1. - 2. * (x * x + y * y),
        ];
        std::array::from_fn(|i| (eyes[0].position[i] + eyes[1].position[i]) * 0.5 + 0.10 * back[i])
    }
    let turn = relative(previous[0].rotation, current[0].rotation);
    let pivot_shift = pivot(previous)
        .into_iter()
        .zip(pivot(current))
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>();
    (
        2. * turn[3].abs().min(1.).acos().to_degrees(),
        pivot_shift.sqrt(),
    )
}

pub(super) const AGE: u32 = 1;
pub(super) const ANGLE: u32 = 2;
pub(super) const PIVOT: u32 = 4;
pub(super) const FOCUS: u32 = 8;
pub(super) const CAMERA: u32 = 16;
pub(super) const VIDEO: u32 = 32;
pub(super) const NO_MATURE: u32 = 64;
pub(super) const REFRESH: u32 = 128;
pub(super) const READBACK: u32 = 256;
pub(super) const SESSION: u32 = 512;

// A new native scan can refresh the ring while a partially written scene
// keeps its target and input leases. A change of content ownership or
// expired camera/video invalidates that job independently of head motion.
pub(super) fn compatible_job(reasons: u32) -> bool {
    reasons & (FOCUS | CAMERA | VIDEO | SESSION) == 0
}

#[derive(Clone, Copy)]
pub(super) struct HistoryMotion {
    pub age: i64,
    pub angle: f32,
    pub pivot: f32,
}
impl HistoryMotion {
    pub fn refresh(self) -> bool {
        self.age >= 250_000_000 || self.angle >= 10. || self.pivot >= 0.012
    }
    pub fn reject(self) -> u32 {
        AGE * u32::from(self.age >= 600_000_000)
            | ANGLE * u32::from(self.angle > 24.)
            | PIVOT * u32::from(self.pivot > 0.025)
    }
    pub fn keep_in_flight(self, mask: u32, pending: bool, fits: bool) -> bool {
        pending
            && !fits
            && mask & !(AGE | ANGLE | PIVOT) == 0
            && self.age < 1_200_000_000
            && self.angle <= 45.
            && self.pivot <= 0.08
    }
}
pub(super) fn within_turn(previous: &[Pose; 2], current: &[Pose; 2]) -> bool {
    let (angle, pivot) = turn_delta(previous, current);
    angle <= 24. && pivot <= 0.025
}

#[cfg(test)]
mod neck_tests {
    use super::*;

    #[test]
    fn only_a_moving_fully_panoramic_eye_can_skip_the_sky_blend() {
        let threshold = 1.0 / ((1_u64 << 60) as f32);
        assert!(!moving_panorama(&[-0.0, 0.0, 0.0, -1.0], 1.0));
        assert!(!moving_panorama(&[f32::from_bits(1), 0.0, 0.0, 1.0], 1.0));
        assert!(!moving_panorama(&[threshold / 2.0, 0.0, 0.0, 1.0], 1.0));
        assert!(moving_panorama(&[0.0, -threshold, 0.0, 1.0], 1.0));
        for blend in [0.0, 0.5, f32::from_bits(1.0_f32.to_bits()-1)] {
            assert!(!moving_panorama(&[0.0, 0.0, 0.25, 0.968], blend));
        }
    }

    #[test]
    fn fast_entry_finishes_all_bands_and_waits_for_retirement() {
        let mut completed_bands = 0;
        let mut emergency = 0;
        // 18 strips plus two frames waiting for their fence, 150 degrees/s,
        // an independent 4 cm translation and an already expensive desktop.
        for scan in 1..=20 {
            let motion = HistoryMotion {
                age: 250_000_000 + scan * 13_888_888,
                angle: scan as f32 * 150. / 72.,
                pivot: 0.04 * scan as f32 / 20.,
            };
            let mask = motion.reject();
            assert!(motion.refresh());
            let in_job = completed_bands < 18;
            let awaiting_copy = !in_job;
            assert!(mask == 0 || motion.keep_in_flight(mask, in_job || awaiting_copy, false));
            emergency += usize::from(mask != 0);
            completed_bands += usize::from(in_job);
        }
        assert_eq!(completed_bands, 18);
        assert!(emergency > 0);
        let motion = HistoryMotion {
            age: 700_000_000,
            angle: 34.,
            pivot: 0.04,
        };
        for hard in [CAMERA, SESSION, FOCUS, READBACK, VIDEO, NO_MATURE] {
            assert!(!motion.keep_in_flight(motion.reject() | hard, true, false));
        }
        assert!(
            !HistoryMotion {
                age: 1_200_000_000,
                ..motion
            }
            .keep_in_flight(AGE, true, false)
        );
    }

    #[test]
    fn emergency_native_preserves_partial_job_on_large_turn() {
        let motion = HistoryMotion {
            age: 320_000_000,
            angle: 48.,
            pivot: 0.04,
        };
        assert!(!motion.keep_in_flight(motion.reject(), true, false));
        assert!(compatible_job(motion.reject()));
        for reason in [FOCUS, CAMERA, VIDEO, SESSION] {
            assert!(!compatible_job(motion.reject() | reason));
        }
    }

    #[test]
    fn neck_turn_reuses_history_while_translation_and_large_disocclusions_do_not() {
        fn eyes(degrees: f32, lean: f32) -> [Pose; 2] {
            let a = degrees.to_radians();
            let (s, c) = (a * 0.5).sin_cos();
            [-0.032, 0.032].map(|ipd| Pose {
                rotation: [0., s, 0., c],
                position: [lean + ipd * a.cos() - 0.10 * a.sin(), 0.,
                    0.10 * (1. - a.cos()) - ipd * a.sin()],
            })
        }
        let forward = eyes(0., 0.);
        assert!(within_turn(&forward, &eyes(18., 0.)));
        assert!(!within_turn(&forward, &eyes(18., 0.04)));
        assert!(!within_turn(&forward, &eyes(30., 0.)));
    }
}

impl HistoryImage {
    fn new(gpu: &Rc<Gpu>, extent: vk::Extent2D, format: vk::Format) -> Result<Self> {
        let mut h = Self {
            gpu: gpu.clone(),
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            source: None,
            ready_after: -1,
            initialized: false,
        };
        let d = &gpu.device;
        unsafe {
            h.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_image_memory_requirements(h.image);
            let ty =
                gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            h.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )?;
            d.bind_image_memory(h.image, h.memory, 0)?;
            h.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(h.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(RANGE),
                None,
            )?;
        }
        Ok(h)
    }
}
impl Drop for HistoryImage {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_image_view(self.view, None);
            self.gpu.device.destroy_image(self.image, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}
// Keep exactly the driver's native triangle split and calibration vertices in
// the focused window. A contiguous native strip spans the panel's whole width;
// crop its rows and columns to the physical scissor instead. The two scan slots
// own independent host-coherent index buffers and reuse matching crops.
struct FocusMesh {
    base: u32,
    x: Vec<f32>,
    y: Vec<f32>,
    slots: Vec<(Buffer, Option<[usize; 4]>, u32)>,
    backgrounds: Vec<(Buffer, Option<[usize; 5]>, u32)>,
}
impl FocusMesh {
    fn new(gpu: &Rc<Gpu>, vertices: &[[f32; 8]], grid: [i32; 3]) -> Result<Self> {
        let [base, cols, rows] = grid.map(|v| v as usize);
        let x = (0..cols).map(|i| vertices[base + i][0]).collect();
        let y = (0..rows).map(|i| vertices[base + i * cols][1]).collect();
        let n = (2 * cols + 2) * (rows - 1);
        let slots = (0..2)
            .map(|_| {
                Ok((
                    Buffer::host(
                        gpu.clone(),
                        (4 * n) as u64,
                        vk::BufferUsageFlags::INDEX_BUFFER,
                    )?,
                    None,
                    0,
                ))
            })
            .collect::<Result<_>>()?;
        let backgrounds = (0..2)
            .map(|_| {
                Ok((
                    Buffer::host(
                        gpu.clone(),
                        (4 * (2 * cols + 8) * (rows - 1)) as u64,
                        vk::BufferUsageFlags::INDEX_BUFFER,
                    )?,
                    None,
                    0,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            backgrounds,
            base: base as u32,
            x,
            y,
            slots,
        })
    }
    fn bounds(&self, eye: &Eye, clip: vk::Rect2D, inside: bool) -> [usize; 4] {
        let guard = if inside { -1. } else { 1. };
        let view = eye.viewport;
        let edges = |offset: i32, extent: u32, origin: i32, size: u32| {
            [
                2. * ((offset - origin) as f32 - guard) / (size as f32) - 1.,
                2. * ((offset - origin) as f32 + extent as f32 + guard) / (size as f32) - 1.,
            ]
        };
        let x = edges(
            clip.offset.x,
            clip.extent.width,
            view.offset.x,
            view.extent.width,
        );
        let y = edges(
            clip.offset.y,
            clip.extent.height,
            view.offset.y,
            view.extent.height,
        );
        let [a, b, c, d] = eye.panel_rotation;
        let crop = |v: &[f32], m: f32, n: f32| {
            let lo = m * x[0] + n * y[0];
            let hi = m * x[1] + n * y[1];
            let first = v.partition_point(|&v| v < lo.min(hi));
            let after = v.partition_point(|&v| v <= lo.max(hi));
            if inside {
                [first, after.saturating_sub(1)]
            } else {
                [first.saturating_sub(1), after.min(v.len() - 1)]
            }
        };
        let [left, right] = crop(&self.x, a, b);
        let [top, bottom] = crop(&self.y, c, d);
        [left, right, top, bottom]
    }
    fn background(
        &mut self,
        index: usize,
        eye: &Eye,
        clip: vk::Rect2D,
        step: usize,
    ) -> Result<Option<(vk::Buffer, u32)>> {
        let [l, r, t, b] = self.bounds(eye, clip, true);
        if r <= l + step || b <= t + step {
            return Ok(None);
        }
        let key = [l, r, t, b, step];
        let (buffer, cached, count) = &mut self.backgrounds[index];
        if *cached != Some(key) {
            let grid = |n| (0..n - 1).step_by(step).chain([n - 1]).collect::<Vec<_>>();
            let xs = grid(self.x.len());
            let ys = grid(self.y.len());
            let left = xs.partition_point(|&x| x < l);
            let right = xs.partition_point(|&x| x <= r).saturating_sub(1);
            let cols = self.x.len() as u32;
            let mut strip = Vec::with_capacity((2 * xs.len() + 8) * (ys.len() - 1));
            for rows in ys.windows(2) {
                let top = self.base + rows[0] as u32 * cols;
                let bottom = self.base + rows[1] as u32 * cols;
                let mut append = |xs: &[usize]| {
                    if xs.len() < 2 {
                        return;
                    }
                    strip.push(top + xs[0] as u32);
                    for &x in xs {
                        strip.extend([top + x as u32, bottom + x as u32]);
                    }
                    strip.push(bottom + xs[xs.len() - 1] as u32);
                };
                if rows[0] >= t && rows[1] <= b && left < right {
                    append(&xs[..=left]);
                    append(&xs[right..]);
                } else {
                    append(&xs);
                }
            }
            *count = u32::try_from(strip.len())?;
            buffer.write(unsafe { bytes(&strip) })?;
            *cached = Some(key);
        }
        Ok(Some((buffer.handle, *count)))
    }
    fn indices(&mut self, index: usize, eye: &Eye, clip: vk::Rect2D) -> Result<(vk::Buffer, u32)> {
        let [left, right, top, bottom] = self.bounds(eye, clip, false);
        let key = [left, right, top, bottom];
        let (buffer, cached, count) = &mut self.slots[index];
        if *cached != Some(key) {
            let cols = self.x.len() as u32;
            let mut strip = Vec::with_capacity((bottom - top) * (2 * (right - left + 1) + 2));
            for row in top..bottom {
                let start = self.base + row as u32 * cols;
                strip.push(start + left as u32);
                for col in left..=right {
                    strip.extend([start + col as u32, start + cols + col as u32]);
                }
                strip.push(start + cols + right as u32);
            }
            buffer.write(unsafe { bytes(&strip) })?;
            *count = u32::try_from(strip.len())?;
            *cached = Some(key);
        }
        Ok((buffer.handle, *count))
    }
}
pub(crate) struct Atw {
    images: Vec<HistoryImage>,
    focus_mesh: [FocusMesh; 2],
    next: usize,
    pub grid: [[i32; 3]; 2],
    pub last_scene_gpu_ns: u64,
    previous_scene_gpu_ns: u64,
    measured_scene: Option<i64>,
    native_submissions: [Option<i64>; 8],
}
pub(crate) struct OpticalAtlas {
    pub(crate) coverage: crate::atw_optics::InverseCoverage,
    lut: HistoryImage,
    staging: Buffer,
    uploaded: bool,
    sampler: vk::Sampler,
    slope: f32,
}
impl OpticalAtlas {
    pub fn new(gpu: &Rc<Gpu>, display: &Display) -> Result<Self> {
        let (vertices, indices) = display.mesh();
        let lut_extent = vk::Extent2D {
            width: DIM as u32,
            height: DIM as u32 * 6,
        };
        let lut = HistoryImage::new(gpu, lut_extent, vk::Format::R16G16_UNORM)?;
        let (table, slope) = inverse(vertices, indices, &display.info.eyes)?;
        let packed = unsafe { bytes(&table) };
        if let Some(dir) = std::env::var_os("VULTRA_ATW_CAPTURE_DIR") {
            // Same RGB inverse, orientation and sampled calibration as this scan.
            std::fs::write(std::path::Path::new(&dir).join("inverse384"), packed)?;
        }
        let staging = Buffer::host(
            gpu.clone(),
            packed.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(packed)?;
        let sampler = unsafe {
            gpu.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .min_filter(vk::Filter::LINEAR)
                    .mag_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        Ok(Self { coverage: crate::atw_optics::InverseCoverage::new(&table), lut, staging, sampler, uploaded: false, slope })
    }
    pub fn texture(&self, view: vk::ImageView) -> Texture {
        Texture {
            chroma: None,
            view,
            sampler: self.sampler,
        }
    }
    pub fn optics(&self) -> Texture {
        self.texture(self.lut.view)
    }
    pub fn upload_optics(&mut self, cmd: vk::CommandBuffer) {
        if self.uploaded {
            return;
        }
        let d = &self.lut.gpu.device;
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(self.lut.image)
                .subresource_range(RANGE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        unsafe {
            d.cmd_pipeline_barrier(
                cmd,
                S::TOP_OF_PIPE,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                    A::empty(),
                    A::TRANSFER_WRITE,
                )],
            );
            let regions = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: DIM as u32,
                    height: DIM as u32 * 6,
                    depth: 1,
                })];
            d.cmd_copy_buffer_to_image(
                cmd,
                self.staging.handle,
                self.lut.image,
                L::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            d.cmd_pipeline_barrier(
                cmd,
                S::TRANSFER,
                S::VERTEX_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    L::TRANSFER_DST_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                    A::TRANSFER_WRITE,
                    A::SHADER_READ,
                )],
            );
        }
        self.uploaded = true;
    }
}
impl Atw {
    pub fn new(gpu: &Rc<Gpu>, display: &Display) -> Result<Self> {
        let (vertices, indices) = display.mesh();
        let mut grid = [[0; 3]; 2];
        for (i, o) in display.info.eyes.iter().enumerate() {
            let strip = &indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
            ensure!(
                crate::optical_indices::covers_viewport(vertices, strip, o.rotation),
                "ATW requires the calibrated rectangular native RGB mesh"
            );
            let cols = strip[2] - strip[0];
            grid[i] = [
                strip[0] as i32,
                cols as i32,
                1 + (strip.len() as i32 / (2 * cols as i32 + 2)),
            ];
        }
        let extent = display.info.extent;
        let images = (0..3)
            .map(|_| HistoryImage::new(gpu, extent, display.info.format))
            .collect::<Result<_>>()?;
        Ok(Self {
            focus_mesh: [
                FocusMesh::new(gpu, vertices, grid[0])?,
                FocusMesh::new(gpu, vertices, grid[1])?,
            ],
            images,
            next: 0,
            grid,
            last_scene_gpu_ns: 0,
            previous_scene_gpu_ns: 0,
            measured_scene: None,
            native_submissions: [None; 8],
        })
    }
    pub fn invalidate(&mut self) {
        for image in &mut self.images {
            image.source = None;
        }
    }
    /// A single marginal overrun does not justify retiring a moving desktop
    /// into a multi-scan history job. A full-period miss still acts immediately.
    pub fn native_fits(&self, period_ns: i64, external: bool) -> bool {
        let period = period_ns.max(1) as u64;
        if external {
            return self.last_scene_gpu_ns <= period * 3 / 4;
        }
        self.last_scene_gpu_ns < period
            && self.last_scene_gpu_ns.min(self.previous_scene_gpu_ns) <= period * 15 / 16
    }
    pub fn submitted_native(&mut self, frame: i64) {
        self.native_submissions[frame.rem_euclid(8) as usize] = Some(frame);
    }

    pub fn mature(&mut self, status: &Scanout) -> Option<(Source, vk::ImageView)> {
        if status.gpu_valid != 0
            && self.measured_scene != Some(status.completed_frame)
            && self.native_submissions[status.completed_frame.rem_euclid(8) as usize] == Some(status.completed_frame)
        {
            self.previous_scene_gpu_ns = self.last_scene_gpu_ns;
            self.last_scene_gpu_ns = status.completed_gpu_ns;
            self.measured_scene = Some(status.completed_frame);
        }
        self.images
            .iter()
            .filter(|i| i.ready_after <= status.completed_frame)
            .filter_map(|i| Some((i.source?, i.view)))
            .max_by_key(|(s, _)| s.frame)
    }
    /// Used only to avoid scheduling a duplicate transfer. Sampling a history
    /// image still requires its display fence to have retired in mature().
    pub fn latest_submitted_source(&self) -> Option<Source> {
        self.images.iter().filter_map(|image| image.source).max_by_key(|source| source.frame)
    }
    pub fn history_pending(&self, completed: i64) -> bool {
        self.images
            .iter()
            .any(|image| image.source.is_some() && image.ready_after > completed)
    }
    pub fn writable_target(&self, scanning: i64, completed: i64) -> Option<usize> {
        // Start recording the successor while the last strip retires. Never
        // recycle the current scan or the just-published, unretired history.
        (0..self.images.len()).map(|i| (self.next + i) % self.images.len()).find(|&i| {
            let h = &self.images[i];
            h.source.is_none_or(|s| s.frame != scanning && h.ready_after <= completed)
        })
    }
    pub fn reserve(&mut self, target: usize) { self.next = target; }
    pub fn copy_native(
        &mut self,
        cmd: vk::CommandBuffer,
        panel: vk::Image,
        source: Source,
        frame: i64,
        rect: vk::Rect2D,
        preserve_job: bool,
        mature: Option<i64>,
    ) {
        let reserved = self.next;
        if preserve_job {
            // Three images: the unfinished strip target, the displayed source,
            // and a scratch image. Queue ordering protects outstanding reads.
            self.next = (0..self.images.len())
                .filter(|&i| i != reserved)
                .min_by_key(|&i| {
                    let id = self.images[i].source.map(|s| s.frame);
                    (id.is_some() && id == mature, id)
                })
                .expect("native history ring");
        }
        self.copy(cmd, panel, source, frame, rect, true);
        if preserve_job {
            self.next = reserved;
        }
    }
    pub fn copy(
        &mut self,
        cmd: vk::CommandBuffer,
        panel: vk::Image,
        source: Source,
        frame: i64,
        rect: vk::Rect2D,
        complete: bool,
    ) {
        let h = &mut self.images[self.next];
        let d = &h.gpu.device;
        let barrier = |image, old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(RANGE)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        unsafe {
            let old = if h.initialized {
                L::SHADER_READ_ONLY_OPTIMAL
            } else {
                L::UNDEFINED
            };
            d.cmd_pipeline_barrier(
                cmd,
                S::COLOR_ATTACHMENT_OUTPUT | S::FRAGMENT_SHADER,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        panel,
                        L::PRESENT_SRC_KHR,
                        L::TRANSFER_SRC_OPTIMAL,
                        A::COLOR_ATTACHMENT_WRITE,
                        A::TRANSFER_READ,
                    ),
                    barrier(
                        h.image,
                        old,
                        L::TRANSFER_DST_OPTIMAL,
                        if h.initialized {
                            A::SHADER_READ
                        } else {
                            A::empty()
                        },
                        A::TRANSFER_WRITE,
                    ),
                ],
            );
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .src_offset(vk::Offset3D {
                    x: rect.offset.x,
                    y: rect.offset.y,
                    z: 0,
                })
                .dst_offset(vk::Offset3D {
                    x: rect.offset.x,
                    y: rect.offset.y,
                    z: 0,
                })
                .extent(vk::Extent3D {
                    width: rect.extent.width,
                    height: rect.extent.height,
                    depth: 1,
                });
            d.cmd_copy_image(
                cmd,
                panel,
                L::TRANSFER_SRC_OPTIMAL,
                h.image,
                L::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            d.cmd_pipeline_barrier(
                cmd,
                S::TRANSFER,
                S::FRAGMENT_SHADER | S::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        panel,
                        L::TRANSFER_SRC_OPTIMAL,
                        L::PRESENT_SRC_KHR,
                        A::TRANSFER_READ,
                        A::empty(),
                    ),
                    barrier(
                        h.image,
                        L::TRANSFER_DST_OPTIMAL,
                        L::SHADER_READ_ONLY_OPTIMAL,
                        A::TRANSFER_WRITE,
                        A::SHADER_READ,
                    ),
                ],
            );
        }
        h.initialized = true;
        h.source = complete.then_some(source);
        if complete {
            h.ready_after = frame;
            self.next = (self.next + 1) % self.images.len();
        }
    }
}
impl Drop for OpticalAtlas {
    fn drop(&mut self) {
        unsafe { self.lut.gpu.device.destroy_sampler(self.sampler, None) }
    }
}
pub(crate) fn relative(reference: [f32; 4], current: [f32; 4]) -> [f32; 4] {
    // Equal orientations have exactly zero displacement, including antipodal
    // quaternion encodings. Preserve the actual scanout texel at unity.
    if reference == current || reference == current.map(|n| -n) {
        return [0., 0., 0., 1.];
    }
    let [x, y, z, w] = reference;
    let [a, b, c, d] = current;
    [
        w * a - x * d - y * c + z * b,
        w * b + x * c - y * d - z * a,
        w * c - x * b + y * a - z * d,
        w * d + x * a + y * b + z * c,
    ]
}
#[repr(C, align(16))]
struct WarpUniform {
    delta: [f32; 4],
    rotation: [f32; 4],
    fov: [f32; 4],
    panel: [f32; 4],
    rect: [f32; 4],
    right: [f32; 4],
    down: [f32; 4],
    offset: [f32; 4],
    origin: [f32; 4],
    grid: [i32; 4],
    sky: [f32; 4],
    sky_colours: [[f32; 4]; 3],
}
#[derive(Default)]
pub(crate) struct WarpStats {
    pub scan: crate::VisibilityStats,
    pub identity_eyes: u32,
    pub moving_panorama_eyes: u32,
    pub focus_pixels: [u64; 2],
    pub hidden_pixels: [u64; 2],
}
// Squaring any component >= 2^-60 yields a normal, positive float even on a
// shader that flushes subnormals. Keep the original shader dot-product
// decision for tiny nonzero rotations and the full sky blend during fades.
fn moving_panorama(delta: &[f32; 4], blend: f32) -> bool {
    const MIN_COMPONENT: f32 = 1.0 / ((1_u64 << 60) as f32);
    blend == 1.0 && delta[..3].iter().any(|v| v.abs() >= MIN_COMPONENT)
}

impl DirectRenderer {
    pub(crate) fn focus_core(
        &self,
        eyes: &[Eye; 2],
        focus: Option<&Surface>,
        surfaces: &[Surface],
        projected: bool,
    ) -> [FocusProof; 2] {
        let diagnostic = std::env::var_os("VULTRA_ATW_DIAGNOSTICS").is_some();
        let area = |r: &vk::Rect2D| u64::from(r.extent.width) * u64::from(r.extent.height);
        std::array::from_fn(|i| {
            let mut proof = FocusProof::default();
            let Some(f) = focus.filter(|_| !projected) else {
                return proof;
            };
            let eye = &eyes[i];
            let grid = &self.grids[i];
            let Some((bounds, _, _)) = grid.surface_mesh(eye, f.frame) else {
                return proof;
            };
            proof.uncovered = grid.solid_scissor(eye, f, bounds);
            let Some(focus_position) = surfaces.iter().position(|s| {
                s.frame == f.frame && s.texture.map(|t| t.view) == f.texture.map(|t| t.view)
            }) else {
                return FocusProof::default();
            };
            for (index, other) in surfaces.iter().enumerate() {
                let selected = (focus_position, *f);
                let candidate = (index, *other);
                if index == focus_position
                    || !crate::optical_tiles::can_occlude(eye, selected, candidate)
                {
                    continue;
                }
                let Some((rect, _, _)) =
                    grid.surface_mesh_with_volume(eye, other.bounds_frame(), other.volume_radius())
                else {
                    continue;
                };
                let Some(hit) = crate::intersect_scissor(bounds, rect) else {
                    continue;
                };
                if !crate::optical_tiles::can_occlude(eye, candidate, selected) {
                    if let Some(hidden) = grid
                        .solid_scissor(eye, other, hit)
                        .and_then(|r| crate::intersect_scissor(r, hit))
                    {
                        proof.hidden = proof.hidden.into_iter().chain([hidden]).max_by_key(area);
                    }
                }
                let Some(core) = proof.uncovered else {
                    continue;
                };
                let Some(hit) = crate::intersect_scissor(core, rect) else {
                    continue;
                };
                // A transparent decoration may share the full content plane.
                // Its certified empty texels behind the guarded filter footprint
                // allow the original focused content to pass unchanged.
                let mut empty = *other;
                empty.coverage.solid = other.coverage.empty;
                empty.coverage.encoding =
                    hyperspace_scene::coverage::SampleEncoding::LinearPremultiplied;
                empty.tint[3] = 1.;
                let transparent = grid
                    .solid_scissor(eye, &empty, hit)
                    .and_then(|r| crate::intersect_scissor(r, hit));
                proof.uncovered = crate::outside_window(core, hit, false)
                    .chain(transparent)
                    .max_by_key(area);
                if diagnostic {
                    eprintln!(
                        "DIRECT_ATW_OCCLUDER eye={} focus_index={} other_index={} solid_bits={} empty_bits={} transparent_px={} hidden_px={}",
                        i,
                        focus_position,
                        index,
                        other
                            .coverage
                            .solid
                            .iter()
                            .map(|n| n.count_ones())
                            .sum::<u32>(),
                        other
                            .coverage
                            .empty
                            .iter()
                            .map(|n| n.count_ones())
                            .sum::<u32>(),
                        transparent.as_ref().map_or(0, area),
                        proof.hidden.as_ref().map_or(0, area)
                    );
                }
            }
            if diagnostic {
                eprintln!(
                    "DIRECT_ATW_CERT eye={} native_px={} hidden_px={} focus_bounds_px={}",
                    i,
                    proof.uncovered.as_ref().map_or(0, area),
                    proof.hidden.as_ref().map_or(0, area),
                    area(&bounds)
                );
            }
            proof
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn warp(
        &mut self,
        cmd: vk::CommandBuffer,
        flight: usize,
        eyes: &[Eye; 2],
        source: Source,
        view: vk::ImageView,
        atw: &mut Atw,
        atlas: &OpticalAtlas,
        pass_index: usize,
        focus: Option<&Surface>,
        panorama: Option<Panorama>,
        theme: &crate::AetherUniformBlock,
        extent: vk::Extent2D,
    ) -> Result<WarpStats> {
        let mut stats = WarpStats::default();
        stats.scan.overwrites_panel = true;
        let slot = &self.warp_slots[flight];
        let history = atlas.texture(view);
        let optics = atlas.optics();
        let slope = atlas.slope;
        let grid = atw.grid;
        let d = &self.graphics.gpu.device;
        let layouts = [self.graphics.descriptors; 2];
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(slot.pool)
                    .set_layouts(&layouts),
            )?
        };
        unsafe {
            d.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.graphics.pipelines[pass_index][21],
            );
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.vertices.handle], &[0]);
            d.cmd_bind_index_buffer(cmd, self.indices.handle, 0, vk::IndexType::UINT32);
        }
        for (i, eye) in eyes.iter().enumerate() {
            let rect = eye.viewport;
            let x = rect.offset.x as f32;
            let y = rect.offset.y as f32;
            let width = rect.extent.width as f32;
            let height = rect.extent.height as f32;
            // A focus plane crossing the eye plane has unbounded projected UVs.
            // Cull its conservative world-space bound before building a full-eye clip.
            let focus = focus.filter(|f| {
                f.texture.is_some() && Some(f.frame) == source.focus && eye.visible(f.frame)
            });
            let mut u = WarpUniform {
                sky: [panorama.map_or(0., |p| p.blend), panorama.map_or(0., |p| p.yaw_radians), theme.optics[0], theme.optics[1]],
                sky_colours: theme.sky,
                delta: relative(source.poses[i].rotation, eye.rotation),
                rotation: eye.rotation,
                fov: eye.fov,
                panel: eye.panel_rotation,
                rect: [
                    x / extent.width as f32,
                    y / extent.height as f32,
                    width / extent.width as f32,
                    height / extent.height as f32,
                ],
                right: [0.; 4],
                down: [0.; 4],
                offset: [0.; 4],
                origin: [0.5 / width, 0.5 / height, 0., 0.],
                grid: [i as i32, grid[i][1], grid[i][2], i32::from(focus.is_some())],
            };
            if let Some(s) = focus {
                if s.coverage.encoding
                    == hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied
                {
                    u.grid[3] |= 4;
                }
                for k in 0..3 {
                    u.right[k] = s.frame.right[k];
                    u.down[k] = s.frame.down[k];
                    u.offset[k] = eye.origin[k] - s.frame.position[k];
                }
                u.origin[2..].copy_from_slice(&s.frame.logical);
                u.offset[3] = s.corner_radius_px;
                u.right[3] = s.frame.size[0];
                u.down[3] = s.frame.size[1];
            }
            let clip = focus
                .and_then(|s| self.grids[i].surface_mesh(eye, s.frame))
                .map(|r| r.0);
            if let Some(clip) = clip {
                let eroded = |old: vk::Rect2D| {
                    let [l, r, t, b] = eye.fov;
                    let xx = l.abs().max(r.abs());
                    let yy = t.abs().max(b.abs());
                    let angle = u.delta[..3].iter().map(|a| a * a).sum::<f32>().sqrt();
                    let d = 2. * angle * (1. + xx * xx + yy * yy).sqrt();
                    if d >= 1. {
                        return None;
                    }
                    let shift = slope * d / (1. - d)
                        * ((1. + xx) / (r - l).abs() + (1. + yy) / (b - t).abs());
                    let mx = (shift * width).ceil() as u32 + 2;
                    let my = (shift * height).ceil() as u32 + 2;
                    if mx >= old.extent.width / 2 || my >= old.extent.height / 2 {
                        return None;
                    }
                    let safe = vk::Rect2D {
                        offset: vk::Offset2D {
                            x: old.offset.x + mx as i32,
                            y: old.offset.y + my as i32,
                        },
                        extent: vk::Extent2D {
                            width: old.extent.width - 2 * mx,
                            height: old.extent.height - 2 * my,
                        },
                    };
                    crate::intersect_scissor(safe, clip)
                };
                let hidden = source.clear[i].hidden.and_then(eroded);
                let fast = source.clear[i].uncovered.and_then(eroded).and_then(|safe| {
                    let current = self.grids[i].solid_scissor(eye, focus?, clip)?;
                    crate::intersect_scissor(current, safe)
                });
                let area = |r: vk::Rect2D| u64::from(r.extent.width) * u64::from(r.extent.height);
                let choice = fast
                    .map(|r| (r, 8))
                    .into_iter()
                    .chain(hidden.map(|r| (r, 16)))
                    .max_by_key(|(r, _)| area(*r));
                if let Some((r, flag)) = choice {
                    let left = r.offset.x;
                    let top = r.offset.y;
                    let right = left as i64 + i64::from(r.extent.width);
                    let bottom = top as i64 + i64::from(r.extent.height);
                    if left >= 0 && top >= 0 && right <= 65535 && bottom <= 65535 {
                        u.grid[1] = left | (top << 16);
                        u.grid[2] = right as i32 | ((bottom as i32) << 16);
                        u.grid[3] |= flag;
                        if flag == 8 {
                            stats.focus_pixels[i] = area(r);
                        } else {
                            stats.hidden_pixels[i] = area(r);
                        }
                    }
                }
            }
            let identity = u.delta[..3].iter().all(|&value| value == 0.);
            let moving = moving_panorama(&u.delta, u.sky[0]);
            stats.moving_panorama_eyes += u32::from(moving);
            stats.identity_eyes += u32::from(identity);
            let offset = slot.stride * i as u64;
            slot.uniform
                .write_at(offset as usize, unsafe { bytes(std::slice::from_ref(&u)) })?;
            let ub = [vk::DescriptorBufferInfo::default()
                .buffer(slot.uniform.handle)
                .range(size_of::<WarpUniform>() as u64)];
            let vb = [vk::DescriptorBufferInfo::default()
                .buffer(self.vertices.handle)
                .range(vk::WHOLE_SIZE)];
            let info = |t: Texture| {
                vk::DescriptorImageInfo::default()
                    .sampler(t.sampler)
                    .image_view(t.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            };
            let cache = [info(history)];
            let sky = [info(panorama.map_or(history, |p| p.texture))];
            let lut = [info(optics)];
            let original = [info(focus.and_then(|s| s.texture).unwrap_or(history))];
            let write = |binding, ty| {
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(binding)
                    .descriptor_type(ty)
            };
            let writes = [
                write(0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).buffer_info(&ub),
                write(9, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&vb),
                write(11, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sky),
                write(10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&lut),
                write(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&cache),
                write(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&original),
            ];
            let dense = u.delta[..3].iter().map(|v| v * v).sum::<f32>() > 0.0019;
            let (first, count) = if dense {
                self.panel_ranges.as_ref().expect("validated regular mesh")[i].full()
            } else {
                self.atw_periphery[i]
            };
            unsafe {
                d.update_descriptor_sets(&writes, &[]);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.graphics.layout,
                    0,
                    &[sets[i]],
                    &[u32::try_from(offset)?],
                );
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport {
                        x,
                        y,
                        width,
                        height,
                        min_depth: 0.,
                        max_depth: 1.,
                    }],
                );
                d.cmd_bind_index_buffer(cmd, self.indices.handle, 0, vk::IndexType::UINT32);
                let mut draw = |pipe: usize, clip: vk::Rect2D, first: u32, count: u32| {
                    let pipe = match (identity, moving, pipe) {
                        (true, _, 21) => 45,
                        (true, _, 23) => 46,
                        (_, true, 21) => 47,
                        (_, true, 23) => 48,
                        _ => pipe,
                    };
                    d.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.graphics.pipelines[pass_index][pipe],
                    );
                    d.cmd_set_scissor(cmd, 0, &[clip]);
                    d.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
                    stats.scan.optical_draws += 1;
                    stats.scan.submitted_indices += u64::from(count);
                };
                // Every fragment of the focus draw writes a final colour unless
                // a certified hidden rectangle reads the already drawn background.
                let outside = if let Some(clip) = clip.filter(|_| u.grid[3] & 16 == 0) {
                    atw.focus_mesh[i].background(flight, eye, clip, if dense { 1 } else { 4 })?
                } else {
                    None
                };
                if let Some((buffer, count)) = outside {
                    d.cmd_bind_index_buffer(cmd, buffer, 0, vk::IndexType::UINT32);
                    draw(21, rect, 0, count);
                } else {
                    draw(21, rect, first, count);
                }
                if let Some(clip) = clip {
                    let (buffer, count) = atw.focus_mesh[i].indices(flight, eye, clip)?;
                    d.cmd_bind_index_buffer(cmd, buffer, 0, vk::IndexType::UINT32);
                    draw(23, clip, 0, count);
                }
            }
        }
        Ok(stats)
    }
}
