use hyperspace_scene::spatial;
pub mod environment;
pub mod gpu_timing;
pub mod hand_state;
pub mod home_hold;
pub mod renderer;
pub mod timeline;

pub fn ui_profile() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("XR_UI_PROFILE").is_some_and(|v| v == "1"))
}
