// SPDX-License-Identifier: GPL-3.0-or-later
//! Linux DRM syncobj UAPI. Handles belong to the file description that imported them.
use anyhow::{Context, Result};
use std::{
    fs::File,
    io,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    rc::Rc,
};

fn ioctl<T>(node: &File, nr: u32, data: &mut T) -> io::Result<()> {
    let op = libc::_IOWR::<T>(u32::from(b'd'), nr);
    if unsafe { libc::ioctl(node.as_raw_fd(), op, data) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[repr(C)]
struct HandleFd {
    handle: u32,
    flags: u32,
    fd: i32,
    pad: u32,
}
#[repr(C)]
struct Transfer {
    src: u32,
    dst: u32,
    from: u64,
    to: u64,
    flags: u32,
    pad: u32,
}
#[repr(C)]
struct Points {
    handles: u64,
    points: u64,
    count: u32,
    flags: u32,
}

pub(super) fn timelines(node: &File) -> Result<bool> {
    let mut cap = [0x14u64, 0]; // DRM_CAP_SYNCOBJ_TIMELINE
    ioctl(node, 0x0c, &mut cap).context("query DRM syncobj timeline capability")?;
    Ok(cap[1] != 0)
}
pub(super) struct Point {
    node: Rc<File>,
    handle: u32,
    point: u64,
}
impl Point {
    pub fn import(node: &Rc<File>, fd: &OwnedFd, point: u64) -> Result<Self> {
        let mut h = HandleFd {
            handle: 0,
            flags: 0,
            fd: fd.as_raw_fd(),
            pad: 0,
        };
        ioctl(node, 0xc2, &mut h).context("import DRM syncobj timeline FD")?;
        Ok(Self {
            node: Rc::clone(node),
            handle: h.handle,
            point,
        })
    }
    pub fn sync_file(&self) -> Result<OwnedFd> {
        let mut h = [0u32; 2];
        ioctl(&self.node, 0xbf, &mut h).context("create acquire syncobj")?;
        let binary = Point {
            node: Rc::clone(&self.node),
            handle: h[0],
            point: 0,
        };
        ioctl(
            &self.node,
            0xcc,
            &mut Transfer {
                src: self.handle,
                dst: binary.handle,
                from: self.point,
                to: 0,
                flags: 0,
                pad: 0,
            },
        )
        .context("acquire timeline point has no submitted fence")?;
        let mut export = HandleFd {
            handle: binary.handle,
            flags: 1,
            fd: -1,
            pad: 0,
        };
        ioctl(&self.node, 0xc1, &mut export).context("export acquire sync_file")?;
        Ok(unsafe { OwnedFd::from_raw_fd(export.fd) })
    }
    pub fn publish(&self, completion: Option<OwnedFd>) -> Result<()> {
        if let Some(fd) = completion {
            let mut h = [0u32; 2];
            ioctl(&self.node, 0xbf, &mut h).context("create release syncobj")?;
            let binary = Point {
                node: Rc::clone(&self.node),
                handle: h[0],
                point: 0,
            };
            ioctl(
                &self.node,
                0xc2,
                &mut HandleFd {
                    handle: binary.handle,
                    flags: 1,
                    fd: fd.as_raw_fd(),
                    pad: 0,
                },
            )
            .context("import GPU release sync_file")?;
            return ioctl(
                &self.node,
                0xcc,
                &mut Transfer {
                    src: binary.handle,
                    dst: self.handle,
                    from: 0,
                    to: self.point,
                    flags: 0,
                    pad: 0,
                },
            )
            .context("publish GPU completion to DRM release timeline");
        }
        // Vulkan's -1 SYNC_FD is an already-signaled GPU completion.

        let mut points = Points {
            handles: (&self.handle as *const u32) as u64,
            points: (&self.point as *const u64) as u64,
            count: 1,
            flags: 0,
        };
        ioctl(&self.node, 0xcd, &mut points).context("signal released DMA-BUF timeline")
    }
}
impl Drop for Point {
    fn drop(&mut self) {
        if let Err(e) = ioctl(&self.node, 0xc0, &mut [self.handle, 0u32]) {
            eprintln!("DRM syncobj destruction failed: {e}");
        }
    }
}
