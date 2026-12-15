// SPDX-License-Identifier: GPL-3.0-or-later
//! Companion-session DisplayPort lease and stereo mode planning.
mod drm;

use anyhow::{Context, Result, ensure};
use hyperspace_scene::backend::{
    BlendMode, DeviceCapabilityProfile, FieldOfView, FormFactor, Input, TrackingDof,
};
use hyperspace_wm::desktop::Desktop;
use std::{
    io,
    os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd},
};
use vultra_backend_direct::{AetherPreset, AetherUniformBlock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    Hz60,
    Hz90,
    Hz120,
}
impl Refresh {
    fn hertz(self) -> u32 {
        match self {
            Self::Hz60 => 60,
            Self::Hz90 => 90,
            Self::Hz120 => 120,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbsMode {
    pub panel_size: [u32; 2],
    pub eye_viewports: [[u32; 4]; 2],
    pub refresh_millihz: u32,
}

#[derive(Clone, Copy)]
pub struct Optics {
    /// Left and right horizontal angles in degrees in the headset's forward frame.
    pub horizontal_degrees: [f32; 2],
    pub vertical: FieldOfView,
}

pub struct ArDisplay {
    lease: OwnedFd,
    connector: u32,
    pub mode: SbsMode,
    timing: drm::Mode,
    profile: DeviceCapabilityProfile,
    optics: Optics,
}

fn select_mode(
    modes: &[drm::Mode],
    eye_size: [u32; 2],
    refresh: Refresh,
) -> Result<(SbsMode, drm::Mode)> {
    let [w, h] = eye_size;
    ensure!(w > 0 && h > 0, "SBS eye dimensions must be positive");
    let width = w.checked_mul(2).context("SBS width overflows")?;
    let (mhz, mode) = modes
        .iter()
        .filter(|mode| {
            u32::from(mode.width) == width
                && u32::from(mode.height) == h
                && mode.nominal_hz == refresh.hertz()
        })
        .filter_map(|m| m.millihertz().map(|mhz| (mhz, *m)))
        .min_by_key(|(actual, _)| actual.abs_diff(refresh.hertz() * 1000))
        .context("leased connector does not advertise the requested progressive SBS mode")?;
    Ok((
        SbsMode {
            panel_size: [width, h],
            eye_viewports: [[0, 0, w, h], [w, 0, w, h]],
            refresh_millihz: mhz,
        },
        mode,
    ))
}

impl ArDisplay {
    /// Validate the broker grant against the mode actually selected by Vulkan.
    pub fn from_direct(display: &vultra_backend_direct::Display) -> Result<Self> {
        let (lease, connector, mhz) = display.ar_lease()?;
        let refresh = match (mhz + 500) / 1000 {
            60 => Refresh::Hz60,
            90 => Refresh::Hz90,
            120 => Refresh::Hz120,
            other => anyhow::bail!("unsupported AR refresh {other} Hz"),
        };
        let eye = display.info.eyes[0];
        let [left, right, up, down] = eye.tan_fov.map(|v| v.atan().to_degrees());
        let optics = Optics {
            horizontal_degrees: [left, right],
            vertical: FieldOfView::degrees(f64::from((up - down).abs())).map_err(anyhow::Error::msg)?,
        };
        let tracking = if display.info.position_tracking_supported != 0 {
            TrackingDof::Six
        } else {
            TrackingDof::Three
        };
        let output = Self::from_lease(
            lease, connector, [eye.viewport[2], eye.viewport[3]], refresh, optics,
            tracking, vec![Input::HostKeyboardPointer],
        )?;
        ensure!(
            output.mode.eye_viewports == display.info.eyes.map(|e| e.viewport)
                && output.mode.panel_size == [display.info.extent.width, display.info.extent.height]
                && output.mode.refresh_millihz.abs_diff(mhz) <= 100,
            "DRM and Vulkan disagree on the stereo mode"
        );
        Ok(output)
    }

    /// `lease` is transferred by the desktop's DRM lease broker for this connector.
    pub fn from_lease(
        lease: OwnedFd,
        connector: u32,
        eye_size: [u32; 2],
        refresh: Refresh,
        optics: Optics,
        tracking_dof: TrackingDof,
        input_capabilities: Vec<Input>,
    ) -> Result<Self> {
        let [left, right] = optics.horizontal_degrees;
        ensure!(
            left > -90. && right < 90. && left < right,
            "invalid AR optical bounds"
        );
        let horizontal =
            FieldOfView::degrees(f64::from(right - left)).map_err(anyhow::Error::msg)?;
        let modes = drm::modes(lease.as_fd(), connector)?;
        let (mode, timing) = select_mode(&modes, eye_size, refresh)?;
        Ok(Self {
            lease,
            connector,
            mode,
            timing,
            optics,
            profile: DeviceCapabilityProfile {
                form_factor: FormFactor::TetheredArGlasses,
                tracking_dof,
                horizontal,
                vertical: optics.vertical,
                supported_blend_modes: vec![BlendMode::Additive],
                input_capabilities,
            },
        })
    }

    pub fn capabilities(&self) -> &DeviceCapabilityProfile {
        &self.profile
    }

    pub fn lease(&self) -> BorrowedFd<'_> {
        self.lease.as_fd()
    }

    pub fn connector(&self) -> u32 {
        self.connector
    }

    /// Exact kernel mode timing for the leased connector's atomic MODE_ID blob.
    pub fn mode_blob(&self) -> &[u8; 68] {
        self.timing.blob()
    }

    pub fn theme(&self) -> AetherUniformBlock {
        AetherPreset::Jingtou.uniform()
    }

    pub fn configure_layout(&self, desktop: &mut Desktop) -> Result<()> {
        desktop.observe_view_bounds(self.optics.horizontal_degrees)
    }

    /// Reports a DRM transport hangup or error. Broker revocation also enters
    /// through the Wayland lease object's finished event.
    fn disconnected(&self) -> io::Result<bool> {
        let mut descriptor = libc::pollfd {
            fd: self.lease.as_raw_fd(),
            events: libc::POLLHUP,
            revents: 0,
        };
        if unsafe { libc::poll(&mut descriptor, 1, 0) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(descriptor.revents & (libc::POLLHUP | libc::POLLERR) != 0)
    }
}

#[derive(Default)]
pub enum Companion {
    #[default]
    Headless,
    Attached(ArDisplay),
}

impl Companion {
    pub fn attach(&mut self, display: ArDisplay) -> Result<()> {
        ensure!(
            matches!(self, Self::Headless),
            "release the existing AR lease before attaching"
        );
        *self = Self::Attached(display);
        Ok(())
    }

    /// Called after the session's Wayland lease `finished` event or device removal.
    pub fn detach(&mut self) {
        *self = Self::Headless;
    }

    pub fn poll_disconnect(&mut self) -> Result<bool> {
        if let Self::Attached(display) = self {
            if display.disconnected().context("poll DisplayPort lease")? {
                self.detach();
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn display(&self) -> Option<&ArDisplay> {
        match self {
            Self::Headless => None,
            Self::Attached(display) => Some(display),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_exact_progressive_sbs_mode_for_both_refresh_rates() {
        let mut mode90 = drm::Mode::default();
        mode90.clock_khz = 400_950;
        mode90.width = 3840;
        mode90.height = 1080;
        mode90.htotal = 3960;
        mode90.vtotal = 1125;
        mode90.nominal_hz = 90;
        let mut mode120 = mode90;
        mode120.clock_khz = 534_600;
        mode120.nominal_hz = 120;
        let mut interlaced = mode90;
        interlaced.flags = 0x10;
        let modes = [interlaced, mode120, mode90];
        let expected = SbsMode {
            panel_size: [3840, 1080],
            eye_viewports: [[0, 0, 1920, 1080], [1920, 0, 1920, 1080]],
            refresh_millihz: 90_000,
        };
        assert_eq!(
            select_mode(&modes, [1920, 1080], Refresh::Hz90).unwrap().0,
            expected
        );
        assert_eq!(
            select_mode(&modes, [1920, 1080], Refresh::Hz120).unwrap().0,
            SbsMode {
                refresh_millihz: 120_000,
                ..expected
            }
        );
        assert!(select_mode(&[interlaced], [1920, 1080], Refresh::Hz90).is_err());
        assert!(select_mode(&modes, [1920, 1200], Refresh::Hz90).is_err());
        assert_eq!(AetherPreset::Jingtou.uniform().sky, [[0.; 4]; 3]);
    }

    #[test]
    fn non_drm_descriptor_is_rejected_without_activating_companion() {
        let mut companion = Companion::default();
        let (broker, lease) = std::os::unix::net::UnixStream::pair().unwrap();
        let lease = OwnedFd::from(lease);
        let result = ArDisplay::from_lease(
            lease,
            1,
            [1920, 1080],
            Refresh::Hz90,
            Optics {
                horizontal_degrees: [-22., 24.],
                vertical: FieldOfView::degrees(28.).unwrap(),
            },
            TrackingDof::Three,
            vec![],
        );
        let Err(error) = result else {
            panic!("socket accepted as a DRM lease")
        };
        assert!(error.to_string().contains("query DRM lease"));
        assert!(companion.display().is_none());
        assert!(!companion.poll_disconnect().unwrap());
        drop(broker);
    }
}
