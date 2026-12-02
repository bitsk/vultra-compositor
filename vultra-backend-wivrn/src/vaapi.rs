// SPDX-License-Identifier: GPL-3.0-or-later
//! Persistent GStreamer VA encoder for single-plane side-by-side AR24 exports.
use super::{Encoder, EncoderRelease, StereoFrame};
use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    io::Write,
    os::fd::AsRawFd,
    ptr::{self, NonNull},
};

#[derive(Clone, Copy)]
pub enum Codec {
    H264,
    H265,
}

unsafe extern "C" {
    fn vultra_va_open(
        width: u32,
        height: u32,
        rate: u32,
        modifier: u64,
        hevc: c_int,
        error: *mut *mut c_char,
    ) -> *mut c_void;
    fn vultra_va_encode(
        stream: *mut c_void,
        fd: c_int,
        size: usize,
        offset: u32,
        stride: c_int,
        writer: *mut c_void,
        emit: extern "C" fn(*mut c_void, *const u8, usize) -> c_int,
        error: *mut *mut c_char,
    ) -> c_int;
    fn vultra_va_finish(
        stream: *mut c_void,
        writer: *mut c_void,
        emit: extern "C" fn(*mut c_void, *const u8, usize) -> c_int,
        error: *mut *mut c_char,
    ) -> c_int;
    fn vultra_va_close(stream: *mut c_void);
    fn vultra_va_free(error: *mut c_char);
}

fn native_error(error: *mut c_char) -> anyhow::Error {
    let message = unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned();
    unsafe { vultra_va_free(error) };
    anyhow::anyhow!(message)
}

pub struct VaEncoder<W: Write> {
    stream: NonNull<c_void>,
    extent: [u32; 2],
    modifier: u64,
    access_unit: Vec<u8>,
    sink: W,
}

impl<W: Write> VaEncoder<W> {
    pub fn new(codec: Codec, extent: [u32; 2], fps: u32, modifier: u64, sink: W) -> Result<Self> {
        ensure!(
            extent
                .iter()
                .all(|&v| v > 0 && v <= i32::MAX as u32 && v % 2 == 0)
                && (1..=240).contains(&fps),
            "invalid NV12 video geometry or rate"
        );
        let mut error = ptr::null_mut();
        let stream = unsafe {
            vultra_va_open(
                extent[0],
                extent[1],
                fps,
                modifier,
                matches!(codec, Codec::H265) as c_int,
                &mut error,
            )
        };
        Ok(Self {
            stream: NonNull::new(stream).ok_or_else(|| native_error(error))?,
            extent,
            modifier,
            access_unit: Vec::new(),
            sink,
        })
    }
}

extern "C" fn collect_au(target: *mut c_void, data: *const u8, size: usize) -> c_int {
    if size == 0 {
        return 0;
    }
    // The C bridge holds the compressed sample mapped for the duration of this synchronous call.
    unsafe {
        (&mut *target.cast::<Vec<u8>>()).extend_from_slice(std::slice::from_raw_parts(data, size))
    };
    1
}

impl<W: Write> Encoder for VaEncoder<W> {
    fn finish(&mut self) -> Result<()> {
        self.access_unit.clear();
        let mut error = ptr::null_mut();
        let ok = unsafe {
            vultra_va_finish(
                self.stream.as_ptr(),
                (&mut self.access_unit as *mut Vec<u8>).cast(),
                collect_au,
                &mut error,
            )
        };
        if ok == 0 {
            return Err(native_error(error));
        }
        self.sink.write_all(&self.access_unit)?;
        self.sink.flush()?;
        Ok(())
    }
    fn submit(&mut self, frame: StereoFrame) -> Result<EncoderRelease> {
        let image = frame.image;
        ensure!(
            [image.width, image.height] == self.extent
                && image.fourcc == u32::from_le_bytes(*b"AR24")
                && image.modifier == self.modifier,
            "VA input differs from negotiated format"
        );
        let [plane] = image.planes.as_slice() else {
            bail!("VA input requires a single AR24 plane")
        };
        let [fd] = image.fds.as_slice() else {
            bail!("VA input requires a single DMA-BUF")
        };
        ensure!(
            plane.index == 0 && plane.fd_index == 0,
            "invalid AR24 plane mapping"
        );
        if let Some(acquire) = frame.acquire {
            let mut event = libc::pollfd {
                fd: acquire.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut event, 1, 3000) };
            if ready < 0 {
                return Err(std::io::Error::last_os_error()).context("wait for Vulkan acquire");
            }
            ensure!(
                ready == 1 && event.revents == libc::POLLIN,
                "Vulkan acquire timed out or failed"
            );
        }
        let size = unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_END) };
        ensure!(
            size > 0 && unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_SET) } == 0,
            "query DMA-BUF extent"
        );
        self.access_unit.clear();
        let mut error = ptr::null_mut();
        let ok = unsafe {
            vultra_va_encode(
                self.stream.as_ptr(),
                fd.as_raw_fd(),
                usize::try_from(size)?,
                plane.offset,
                plane.stride.try_into()?,
                (&mut self.access_unit as *mut Vec<u8>).cast(),
                collect_au,
                &mut error,
            )
        };
        if ok == 0 {
            return Err(native_error(error));
        }
        self.sink.write_all(&self.access_unit)?;
        Ok(EncoderRelease::Complete)
    }
}
impl<W: Write> Drop for VaEncoder<W> {
    fn drop(&mut self) {
        unsafe { vultra_va_close(self.stream.as_ptr()) }
    }
}
