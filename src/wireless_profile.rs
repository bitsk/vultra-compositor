// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};
use hyperspace_scene::backend::{
    BlendMode, DeviceCapabilityProfile, FieldOfView, FormFactor, Input, TrackingDof,
};
use hyperspace_wm::desktop::Desktop;
use openxr as xr;

pub struct Wireless {
    tracking: TrackingDof,
    blends: Vec<BlendMode>,
    hands: bool,
    gaze: bool,
    refresh_rate_hz: Option<f32>,
    last: Option<([i32; 2], i64, bool)>,
}

impl Wireless {
    pub fn new(
        instance: &xr::Instance,
        system: xr::SystemId,
        modes: &[xr::EnvironmentBlendMode],
        hands: bool,
    ) -> Result<Self> {
        let tracking = instance.system_properties(system)?.tracking_properties;
        ensure!(
            tracking.orientation_tracking,
            "wireless headset lacks orientation tracking"
        );
        let gaze = if instance.exts().ext_eye_gaze_interaction.is_some() {
            unsafe {
                let mut gaze =
                    xr::sys::SystemEyeGazeInteractionPropertiesEXT::out(std::ptr::null_mut());
                let mut properties = xr::sys::SystemProperties::out(gaze.as_mut_ptr().cast());
                let result = (instance.fp().get_system_properties)(
                    instance.as_raw(),
                    system,
                    properties.as_mut_ptr(),
                );
                ensure!(
                    result == xr::sys::Result::SUCCESS,
                    "query gaze capability: {result:?}"
                );
                bool::from(gaze.assume_init().supports_eye_gaze_interaction)
            }
        } else {
            false
        };
        Ok(Self {
            tracking: if tracking.position_tracking {
                TrackingDof::Six
            } else {
                TrackingDof::Three
            },
            hands,
            gaze,
            blends: modes
                .iter()
                .filter_map(|mode| match *mode {
                    xr::EnvironmentBlendMode::OPAQUE => Some(BlendMode::Opaque),
                    xr::EnvironmentBlendMode::ALPHA_BLEND => Some(BlendMode::AlphaBlend),
                    xr::EnvironmentBlendMode::ADDITIVE => Some(BlendMode::Additive),
                    _ => None,
                })
                .collect(),
            refresh_rate_hz: None,
            last: None,
        })
    }

    pub fn refresh_rate(&mut self, hz: f32) -> Result<()> {
        ensure!(hz.is_finite() && hz > 0., "invalid display refresh rate");
        self.refresh_rate_hz = Some(hz);
        self.last = None;
        Ok(())
    }

    pub fn publish(
        &mut self,
        desktop: &mut Desktop,
        fov: [f32; 2],
        period_ns: i64,
        controllers: bool,
        host: bool,
    ) -> Result<()> {
        ensure!(period_ns > 0, "invalid OpenXR predicted display period");
        // A runtime may alternate adjacent integer periods for a fractional rate.
        let cadence = if self.refresh_rate_hz.is_some() {
            0
        } else {
            period_ns / 100_000
        };
        let measured = (fov.map(|v| (v * 100.).round() as i32), cadence, controllers);
        if self.last == Some(measured) {
            return Ok(());
        }
        let mut inputs = Vec::new();
        if controllers {
            inputs.push(Input::Controller);
        }
        if self.hands {
            inputs.push(Input::Hand);
        }
        if self.gaze {
            inputs.push(Input::EyeGaze);
        }
        if host {
            inputs.push(Input::HostKeyboardPointer);
        }
        let degrees = |x| FieldOfView::degrees(f64::from(x)).map_err(anyhow::Error::msg);
        let profile = DeviceCapabilityProfile {
            form_factor: FormFactor::WirelessStreamHmd,
            tracking_dof: self.tracking,
            horizontal: degrees(fov[0])?,
            vertical: degrees(fov[1])?,
            supported_blend_modes: self.blends.to_vec(),
            input_capabilities: inputs,
        };
        let mut wire = serde_json::to_value(profile)?;
        wire["passthrough_owner"] = "remote_client".into();
        if let Some(hz) = self.refresh_rate_hz {
            wire["refresh_rate_hz"] = hz.into();
        }
        wire["predicted_display_period_ns"] = period_ns.into();
        desktop.publish_device_profile(wire);
        self.last = Some(measured);
        Ok(())
    }
}
