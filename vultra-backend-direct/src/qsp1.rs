// SPDX-License-Identifier: GPL-3.0-or-later
use crate::{Texture, native::Display};
use anyhow::{Context, Result, bail};
use ash::vk::{self, Handle};
use libloading::Library;
use std::{
    ffi::{CString, c_char, c_void},
    mem::MaybeUninit,
    os::unix::ffi::OsStrExt,
    path::Path,
    rc::Rc,
};
use vultra_gpu::Gpu;

#[repr(C)]
struct Frame {
    view: u64,
    sampler: u64,
    received_ns: [u64; 2],
    image_extent: [u32; 2],
    intrinsics: [[f32; 4]; 2],
    distortion: [[f32; 4]; 2],
    camera_from_view: [[[f32; 3]; 3]; 2],
    gains: [f32; 3],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct CameraEye {
    intrinsics: [f32; 4],
    distortion: [f32; 4],
    camera_from_world: [[f32; 4]; 3],
    extent_and_eye: [f32; 4],
    gains: [f32; 4],
}

#[derive(Clone,Copy)]
pub(crate) struct StereoCamera {
    pub dim: bool,
    pub texture: Texture,
    pub eyes: [CameraEye; 2],
    pub received_ns: [u64; 2],
}

impl StereoCamera {
    pub fn fresh_at(&self, display_ns: u64) -> bool {
        self.received_ns.iter().all(|&t| {
            display_ns
                .checked_sub(t)
                .is_some_and(|age| age < 150_000_000)
        })
    }
}

type Create = unsafe extern "C" fn(
    vk::PFN_vkGetInstanceProcAddr,
    u64,
    u64,
    u64,
    u32,
    *const c_char,
) -> *mut c_void;
type Visible = unsafe extern "C" fn(*mut c_void, bool);
type Requested = unsafe extern "C" fn(*mut c_void) -> bool;
type Prepare = unsafe extern "C" fn(*mut c_void, u64, u32, *mut Frame) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);

pub(crate) struct Camera {
    handle: std::ptr::NonNull<c_void>,
    visible: Visible,
    requested: Requested,
    dim: unsafe extern "C" fn(*const c_void) -> bool,
    prepare: Prepare,
    destroy: Destroy,
    history: crate::native::History,
    _gpu: Rc<Gpu>,
    _lib: Library,
}

impl Camera {
    pub fn open(display: &Rc<Display>, gpu: Rc<Gpu>, config: &Path) -> Result<Self> {
        let config = CString::new(config.as_os_str().as_bytes())?;
        let history = display.history()?;
        unsafe {
            let lib =
                Library::new("libxros-passthrough.so").context("load QSP1 camera provider")?;
            let create: Create = *lib.get(b"xros_qsp1_create\0")?;
            let visible = *lib.get(b"xros_qsp1_visible\0")?;
            let requested = *lib.get(b"xros_qsp1_requested\0")?;
            let prepare = *lib.get(b"xros_qsp1_prepare\0")?;
            let destroy = *lib.get(b"xros_qsp1_destroy\0")?;
            let handle = std::ptr::NonNull::new(create(
                gpu.instance_proc_addr(),
                gpu.instance.handle().as_raw(),
                gpu.physical.as_raw(),
                gpu.device.handle().as_raw(),
                gpu.family,
                config.as_ptr(),
            ))
            .context("open trusted QSP1 calibration and camera tap")?;
            Ok(Self {
                handle,
                visible,
                requested,
                dim: *lib.get(b"xros_qsp1_dim\0")?,
                prepare,
                destroy,
                history,
                _gpu: gpu,
                _lib: lib,
            })
        }
    }

    pub fn set_visible(&self, visible: bool) {
        unsafe { (self.visible)(self.handle.as_ptr(), visible) };
    }

    pub fn prepare(&self, cmd: vk::CommandBuffer, slot: u32) -> Result<Option<StereoCamera>> {
        let mut frame = MaybeUninit::uninit();
        let frame = unsafe {
            match (self.prepare)(self.handle.as_ptr(), cmd.as_raw(), slot, frame.as_mut_ptr()) {
                1 if (self.requested)(self.handle.as_ptr()) => frame.assume_init(),
                1 | 0 => return Ok(None),
                status => bail!("decode QSP1 pair for frame slot {slot}: status {status}"),
            }
        };
        let mut eyes = [CameraEye::default(); 2];
        for (i, eye) in eyes.iter_mut().enumerate() {
            let Some(poses) = self.history.at(frame.received_ns[i].try_into()?)? else {
                return Ok(None);
            };
            // The shader receives a world ray. Rotating each camera basis row by
            // the recorded eye orientation takes its dot product in that space.
            *eye = CameraEye {
                intrinsics: frame.intrinsics[i],
                distortion: frame.distortion[i],
                camera_from_world: frame.camera_from_view[i]
                    .map(|row| rotate_row(poses[i].rotation, row)),
                extent_and_eye: [
                    frame.image_extent[0] as f32,
                    frame.image_extent[1] as f32,
                    i as f32,
                    0.,
                ],
                gains: [frame.gains[0], frame.gains[1], frame.gains[2], 0.],
            };
        }
        Ok(Some(StereoCamera {
            dim: unsafe { (self.dim)(self.handle.as_ptr()) },
            texture: Texture {
                chroma: None,
                view: vk::ImageView::from_raw(frame.view),
                sampler: vk::Sampler::from_raw(frame.sampler),
            },
            eyes,
            received_ns: frame.received_ns,
        }))
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle.as_ptr()) };
    }
}

fn rotate_row(q: [f32; 4], v: [f32; 3]) -> [f32; 4] {
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let u = [q[0], q[1], q[2]];
    let t = cross(u, v);
    let w = cross(u, t);
    let r: [f32; 3] = std::array::from_fn(|i| v[i] + 2. * (q[3] * t[i] + w[i]));
    [r[0], r[1], r[2], 0.]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn captured_eye_basis_projects_a_world_ray_in_the_recorded_camera_frame() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let camera_x = rotate_row([0., h, 0., h], [1., 0., 0.]);
        let camera_z = rotate_row([0., h, 0., h], [0., 0., -1.]);
        assert!(camera_x[0].abs() < 1e-6 && (camera_x[2] + 1.).abs() < 1e-6);
        assert!((camera_z[0] + 1.).abs() < 1e-6 && camera_z[2].abs() < 1e-6);
        let camera = StereoCamera {
            dim: false,
            texture: Texture {
                chroma: None,
                view: vk::ImageView::null(),
                sampler: vk::Sampler::null(),
            },
            eyes: Default::default(),
            received_ns: [200_000_000, 200_000_020],
        };
        assert!(camera.fresh_at(349_999_999));
        assert!(!camera.fresh_at(350_000_000));
        assert!(!camera.fresh_at(200_000_019));
    }
}
