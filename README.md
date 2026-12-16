# vultra-compositor

Hard-realtime single-pass optical distortion ray-cast compositor and multi-form-factor presentation runtime for openKylin XR 1.0 (Project Lumen / 曜镜 · Vultra).

Split out from legacy `xr-shell` (`lumen/main@2685a8a`) with zero Cairo/Pango C library linkage.

## Workspace Members

- `vultra-gpu`: shared Vulkan device, memory, buffer and validation helpers.
- `vultra-compositor`: DMA-BUF surface pool, panel/panorama textures and OpenXR projection renderer.
- `vultra-backend-direct`: single-pass RGB optical ray-cast KMS/XCB scanout renderer (with QSP1 passthrough & OpenXR depth/alpha mixing).
- `vultra-backend-wivrn`: rectilinear stereo AR24 DMA-BUF zero-copy export backend for WiVRn + Quest 3 / PICO.
- `vultra-backend-ar-dp`: USB-C DP `NON_DESKTOP` DRM Lease & additive crystal (`aether.jingtou`) optical AR glasses backend.
- Root package (`vultra-runtime`): produces `xr-shell`, `xr-shell-direct`, and `xr-shellctl` binaries.

## Direct Aether themes

Install `xr-environment-aether` and start `xr-shell-direct` with
`--aether-environments /usr/share/xr/environments` to use the three packaged
panoramas. Each texture is checked against its manifest SHA-256. The Aether
compiler validates optical materials against the decoded texture before startup.
Use the system panel or send `SetAetherPreset` with `xr-shellctl` on the scene
socket to switch themes. The QSP1 camera configuration enables Lingtou.

## Optical desktop on XREAL Air 2 and RayNeo Air 3

Use the host build of `libvultra-direct.so` with the Xreal Air and RayNeo
HID drivers. Run `xr-shell-ar` from the logged-in desktop. This starts
`xr-shell-direct --target ar-window`, the Dock and the system panel on a private
socket. F12 recenters horizontal gaze, Escape navigates back and F10 closes the session. Tracking
is orientation only. The optics use nominal angles, without individual lens calibration.

Select the transport on the glasses before starting. At 1920×1080 the bridge
duplicates a single centered view. At 3840×1080 each eye gets its own 1920×1080
viewport. The X11 or Xwayland output must be active at native size. If several
outputs match, set `XRT_COMPOSITOR_XCB_DISPLAY` to the RandR output index.
The desktop uses additive Jingtou with a black background in both modes.

`xr-shell-ar --lease CONNECTOR` explicitly selects `--target ar-dp`. It requires
an offered Wayland DRM lease, a non-desktop connector, and matching progressive
SBS timing. Missing grants and mode mismatches end startup. A fullscreen
window does not validate exclusive scanout.

## Continuous WiVRn host encoding

Enable the `vaapi` crate feature on `vultra-backend-wivrn`. Building needs
pkg-config, GStreamer 1.24 or later development files for app, video, allocators
and VA, plus libva. At runtime the Intel render node must support VA VPP and the
requested low-power encoder. The pipeline takes tiled AR24 DMA-BUFs from two
reusable Vulkan slots and sends Annex B H.264 or HEVC access units to the supplied
Rust writer. The producer waits for the acquire fence and VA conversion completion.
Drain the backend before closing the output.

The Intel regression requires the Khronos validation layer and FFmpeg for pixel
verification. Run it with the Intel ICD and a writable shared NVMe build root.

```sh
cargo test --offline --locked -p vultra-backend-wivrn --features vaapi --test host_vulkan continuous_va_stereo -- --ignored --exact --nocapture
```

NV12 carries the composited color image. Remote passthrough additionally requires
alpha and view metadata negotiated by the streaming runtime.

## Direct scanout and release verification

On a KMS target, `xr-shell-direct --atw` enables the experimental scanout
scheduler. It late-latches real tracked eyes and samples the most recent
completed, optically distorted panel. Expensive updates can render in bands
using one fixed set of poses and layer leases. A new panel becomes available
after its last band completes. The reading window samples its original pixels
where its coverage permits. `--openxr-clients` starts the display owner's IPC
service for applications sharing its private runtime directory.

The Debian build fingerprints the Direct compiler, shader inputs and variant
table before Cargo runs. It independently recompiles every Direct SPIR-V
module and checks its bytes in the shipped ELF. For a standalone ARM64 build
in the configured offline cross environment, use the same verification:

```sh
export VULTRA_DIRECT_SHADER_INPUTS="$(python3 vultra-backend-direct/verify-shaders.py --fingerprint)"
cargo build --offline --locked --release --target aarch64-unknown-linux-gnu --bin xr-shell-direct
python3 vultra-backend-direct/verify-shaders.py \
  "${CARGO_TARGET_DIR:?}/aarch64-unknown-linux-gnu/release/xr-shell-direct" \
  --report direct-shaders.json
```

`DIRECT_ATW` reports source and scan frame identity, tracker sample and
physical VBlank counters. `DIRECT_ATW_BAND` reports generation completeness.
Capture runs can set `VULTRA_ATW_CAPTURE_DIR` to an existing private directory
and place `scene`, `warp` or `warp 0.5` in its `request` file. The angular
threshold is in degrees of measured relative rotation. After retirement, the
capture contains the native pre-present panel and its pose metadata. Keep
captures private and use separate runs for timing.
