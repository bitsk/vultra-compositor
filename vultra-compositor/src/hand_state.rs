use openxr as xr;

/// One xrSyncActions sample. Poses remain absent when the runtime marks them
/// invalid; controls are independent of positional tracking.
#[derive(Clone, Copy, Default)]
pub struct HandState {
    pub controls_active: bool,
    pub channel_active: [bool; 4],
    pub grip: Option<xr::Posef>,
    pub grip_flags: u64,
    pub aim_flags: u64,
    pub aim: Option<xr::Posef>,
    pub select: bool,
    pub trigger: f32,
    pub squeeze: f32,
    pub menu: bool,
    pub secondary: bool,
    pub thumb_click: bool,
    pub stick: [f32; 2],
}

impl HandState {
    pub fn aim_ray(&self) -> Option<([f32; 3], [f32; 3])> {
        pose_ray(self.aim?)
    }
}

pub fn pose_ray(pose: xr::Posef) -> Option<([f32; 3], [f32; 3])> {
    let q = pose.orientation;
    let p = pose.position;
    let mut direction = [
        -2. * (q.x * q.z + q.w * q.y),
        -2. * (q.y * q.z - q.w * q.x),
        -1. + 2. * (q.x * q.x + q.y * q.y),
    ];
    let length = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !length.is_finite() || length < 0.0001 {
        return None;
    }
    for v in &mut direction {
        *v /= length;
    }
    Some(([p.x, p.y, p.z], direction))
}
