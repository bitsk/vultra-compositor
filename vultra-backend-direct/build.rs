// SPDX-License-Identifier: GPL-3.0-or-later
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
    let compiler = env::var_os("GLSLANG_VALIDATOR").unwrap_or_else(|| "glslangValidator".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for (source, output, flags) in [
        ("mesh.vert", "mesh.spv", &["-DSKY_ONLY"][..]),
        ("mesh.vert", "camera-mesh.spv", &["-DHAS_CAMERA"][..]),
        ("mesh.vert", "panorama-mesh.spv", &["-DHAS_PANORAMA"][..]),
        ("mesh.vert", "layer-mesh.spv", &["-DLAYER_DRAW"][..]),
        (
            "mesh.vert",
            "planar-mesh.spv",
            &["-DLAYER_DRAW", "-DPLANAR_DRAW"][..],
        ),
        (
            "mesh.vert",
            "projection-mesh.spv",
            &["-DLAYER_DRAW", "-DPROJECTION_DRAW"][..],
        ),
        ("sky.frag", "sky.spv", &[][..]),
        ("sky.frag", "panorama-sky.spv", &["-DHAS_PANORAMA"][..]),
        ("sky.frag", "camera-sky.spv", &["-DHAS_CAMERA"][..]),
        (
            "mesh.vert",
            "sky-mesh-backdrop.spv",
            &["-DWINDOW_BACKDROP", "-DPLANAR_DRAW", "-DLAYER_DRAW"][..],
        ),
        (
            "layer.frag",
            "sky-window-backdrop.spv",
            &["-DWINDOW_BACKDROP", "-DPLANAR_DRAW", "-DTEXTURE_INPUT"][..],
        ),
        (
            "mesh.vert",
            "panorama-mesh-backdrop.spv",
            &[
                "-DWINDOW_BACKDROP",
                "-DPLANAR_DRAW",
                "-DLAYER_DRAW",
                "-DHAS_PANORAMA",
            ][..],
        ),
        (
            "layer.frag",
            "panorama-window-backdrop.spv",
            &[
                "-DWINDOW_BACKDROP",
                "-DPLANAR_DRAW",
                "-DTEXTURE_INPUT",
                "-DHAS_PANORAMA",
            ][..],
        ),
        (
            "mesh.vert",
            "camera-mesh-backdrop.spv",
            &[
                "-DWINDOW_BACKDROP",
                "-DPLANAR_DRAW",
                "-DLAYER_DRAW",
                "-DHAS_CAMERA",
            ][..],
        ),
        (
            "layer.frag",
            "camera-window-backdrop.spv",
            &[
                "-DWINDOW_BACKDROP",
                "-DPLANAR_DRAW",
                "-DTEXTURE_INPUT",
                "-DHAS_CAMERA",
            ][..],
        ),
        ("layer.frag", "window.spv", &["-DTEXTURE_INPUT"][..]),
        ("layer.frag", "flat-window.spv", &["-DTEXTURE_INPUT", "-DFLAT_WINDOW"][..]),
        (
            "mesh.vert",
            "planar-band-mesh.spv",
            &["-DLAYER_DRAW", "-DPLANAR_DRAW", "-DDEPTH_BAND"][..],
        ),
        (
            "layer.frag",
            "fused-planar.spv",
            &[
                "-DFUSED_PROJECTION",
                "-DPLANAR_DRAW",
                "-DHAS_DEPTH",
                "-DTEXTURE_INPUT",
            ][..],
        ),
        (
            "layer.frag",
            "projection-with-sky.spv",
            &[
                "-DFUSED_PROJECTION",
                "-DWINDOW_BACKDROP",
                "-DPLANAR_DRAW",
                "-DHAS_DEPTH",
                "-DTEXTURE_INPUT",
            ][..],
        ),
        ("atw.vert", "atw-mesh.spv", &[][..]),
        ("atw.frag", "atw-colour.spv", &[][..]),
        ("atw_background.frag", "atw-background.spv", &[][..]),
        ("atw_focus.frag", "atw-focus-colour.spv", &[][..]),
        ("atw.vert", "atw-focus-only.spv", &["-DFOCUS_OVERLAY","-DFOCUS_ONLY"][..]),
        ("atw.vert", "atw-focus-mesh.spv", &["-DFOCUS_OVERLAY"][..]),
        ("opaque_core.frag", "opaque-core.spv", &[][..]),
        (
            "mesh.vert",
            "opaque-core-mesh.spv",
            &["-DOPAQUE_CORE", "-DPLANAR_DRAW", "-DLAYER_DRAW"][..],
        ),
        ("layer.frag", "glass.spv", &["-DPLAIN_GLASS"][..]),
        ("companion.frag", "body-only.spv", &[][..]),
        ("companion.frag", "body-halo.spv", &["-DBODY_HALO"][..]),
        (
            "layer.frag",
            "planar-window.spv",
            &["-DTEXTURE_INPUT", "-DPLANAR_DRAW"][..],
        ),
        (
            "layer.frag",
            "rank-window.spv",
            &["-DTEXTURE_INPUT", "-DCHECK_RANK"][..],
        ),
        ("layer.frag", "rank-glass.spv", &["-DCHECK_RANK"][..]),
        (
            "layer.frag",
            "planar-band.spv",
            &[
                "-DTEXTURE_INPUT",
                "-DPLANAR_DRAW",
                "-DDEPTH_BAND",
                "-DHAS_DEPTH",
            ][..],
        ),
        (
            "layer.frag",
            "depth-window.spv",
            &["-DTEXTURE_INPUT", "-DCHECK_RANK", "-DHAS_DEPTH"][..],
        ),
        (
            "layer.frag",
            "depth-glass.spv",
            &["-DCHECK_RANK", "-DHAS_DEPTH"][..],
        ),
        (
            "layer.frag",
            "band-window.spv",
            &["-DTEXTURE_INPUT", "-DHAS_DEPTH", "-DDEPTH_BAND"][..],
        ),
        (
            "layer.frag",
            "band-glass.spv",
            &["-DHAS_DEPTH", "-DDEPTH_BAND"][..],
        ),
        (
            "layer.frag",
            "projection.spv",
            &["-DTEXTURE_INPUT", "-DPROJECTION_DRAW"][..],
        ),
        (
            "layer.frag",
            "rank-projection.spv",
            &[
                "-DTEXTURE_INPUT",
                "-DCHECK_RANK",
                "-DHAS_DEPTH",
                "-DPROJECTION_DRAW",
            ][..],
        ),
    ] {
        println!("cargo:rerun-if-changed=shaders/{source}");
        let mut command = Command::new(&compiler);
        command.args(["-V", "--target-env", "vulkan1.1"]);
        command.args(flags);
        let status = command
            .arg("-o")
            .arg(out.join(output))
            .arg(PathBuf::from("shaders").join(source))
            .status()
            .expect("run glslangValidator");
        assert!(status.success(), "failed to compile {output}");
    }
}
