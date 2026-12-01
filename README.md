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
