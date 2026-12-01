// SPDX-License-Identifier: GPL-3.0-or-later
//! The DRM lease broker supplies the file description; the backend only queries it.
use anyhow::{Context, Result, ensure};
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd};

fn request<T>(fd: BorrowedFd<'_>, number: u32, data: &mut T) -> io::Result<()> {
    let op = libc::_IOWR::<T>(u32::from(b'd'), number);
    if unsafe { libc::ioctl(fd.as_raw_fd(), op, data) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[repr(C)]
#[derive(Default)]
struct LeaseObjects {
    count: u32,
    pad: u32,
    ids: u64,
}

#[repr(C)]
#[derive(Default)]
struct Connector {
    encoders: u64,
    modes: u64,
    properties: u64,
    values: u64,
    mode_count: u32,
    property_count: u32,
    encoder_count: u32,
    encoder: u32,
    id: u32,
    connector_type: u32,
    connector_type_id: u32,
    connection: u32,
    width_mm: u32,
    height_mm: u32,
    subpixel: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Mode {
    pub clock_khz: u32,
    pub width: u16,
    hsync_start: u16,
    hsync_end: u16,
    pub htotal: u16,
    hskew: u16,
    pub height: u16,
    vsync_start: u16,
    vsync_end: u16,
    pub vtotal: u16,
    pub vscan: u16,
    pub nominal_hz: u32,
    pub flags: u32,
    mode_type: u32,
    name: [u8; 32],
}
const _: () = assert!(size_of::<Mode>() == 68);

impl Mode {
    pub fn blob(&self) -> &[u8; 68] {
        // The DRM UAPI layout comprises initialized integer fields and 32 name
        // bytes. Its asserted size also rules out uninitialized padding.
        unsafe { &*(std::ptr::from_ref(self).cast()) }
    }

    pub fn millihertz(self) -> Option<u32> {
        // Progressive single-scan SBS. Reject interlaced and double-scan modes,
        // whose clock cannot be interpreted as one stereo refresh.
        if self.flags & 0x30 != 0 || self.vscan > 1 {
            return None;
        }
        let pixels = u64::from(self.htotal) * u64::from(self.vtotal);
        (u64::from(self.clock_khz) * 1_000_000)
            .checked_div(pixels)
            .and_then(|hz| hz.try_into().ok())
    }
}

#[repr(C)]
#[derive(Default)]
struct Property {
    values: u64,
    enums: u64,
    id: u32,
    flags: u32,
    name: [u8; 32],
    value_count: u32,
    enum_count: u32,
}

pub(crate) fn modes(fd: BorrowedFd<'_>, connector_id: u32) -> Result<Vec<Mode>> {
    let mut lease = LeaseObjects::default();
    request(fd, 0xc8, &mut lease).context("query DRM lease")?;
    let mut objects = vec![0u32; lease.count as usize];
    lease.ids = objects.as_mut_ptr() as u64;
    request(fd, 0xc8, &mut lease).context("read DRM lease objects")?;
    ensure!(
        lease.count as usize == objects.len() && objects.contains(&connector_id),
        "DisplayPort connector {connector_id} is absent from the DRM lease"
    );

    // GETCONNECTOR count_modes=0 would force a monitor probe on a master fd.
    let mut first = Mode::default();
    let mut connector = Connector {
        id: connector_id,
        mode_count: 1,
        modes: (&mut first as *mut Mode) as u64,
        ..Default::default()
    };
    request(fd, 0xa7, &mut connector).context("query leased DisplayPort connector")?;
    ensure!(
        connector.connector_type == 10 && connector.connection == 1,
        "leased connector {connector_id} is not a connected DisplayPort sink"
    );
    ensure!(
        connector.mode_count > 0,
        "leased connector advertises no modes"
    );
    let mut modes = vec![Mode::default(); connector.mode_count as usize];
    let mut ids = vec![0u32; connector.property_count as usize];
    let mut values = vec![0u64; ids.len()];
    let mut encoders = vec![0u32; connector.encoder_count as usize];
    connector.modes = modes.as_mut_ptr() as u64;
    connector.properties = ids.as_mut_ptr() as u64;
    connector.values = values.as_mut_ptr() as u64;
    connector.encoders = encoders.as_mut_ptr() as u64;
    request(fd, 0xa7, &mut connector).context("read leased DisplayPort modes and properties")?;
    ensure!(
        connector.connection == 1
            && connector.mode_count as usize == modes.len()
            && connector.property_count as usize == ids.len()
            && connector.encoder_count as usize == encoders.len(),
        "leased DisplayPort connector changed during enumeration"
    );
    for (id, value) in ids.into_iter().zip(values) {
        let mut prop = Property {
            id,
            ..Default::default()
        };
        request(fd, 0xaa, &mut prop).context("read DRM connector property")?;
        if prop.name.starts_with(b"non-desktop\0") {
            ensure!(value == 1, "leased connector is marked as a desktop output");
            return Ok(modes);
        }
    }
    anyhow::bail!("leased connector has no NON_DESKTOP property")
}
