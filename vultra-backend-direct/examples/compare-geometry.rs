// SPDX-License-Identifier: GPL-3.0-or-later
//! Compare the conformance fragment readback to the WM's actual Frame::project.
use anyhow::{Result, ensure};
use hyperspace_scene::spatial::Frame;
use std::{env, fs};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        (4..=5).contains(&args.len()),
        "usage: compare-geometry mesh-prefix panel.rgba curve_m [red|green|blue]"
    );
    let channel = args.get(4).map(String::as_str).unwrap_or("green");
    let pair = match channel {
        "red" => 2,
        "green" => 4,
        "blue" => 6,
        other => anyhow::bail!("unknown optical channel {other}"),
    };
    const CELLS: usize = 164;
    const STRIP: usize = 2 * (CELLS + 1) + 2;
    let vertices = fs::read(format!("{}.vertices", args[1]))?;
    let vertices: Vec<[f32; 8]> = vertices
        .chunks_exact(32)
        .map(|v| {
            std::array::from_fn(|i| {
                f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().expect("mesh float"))
            })
        })
        .collect();
    let raw = fs::read(format!("{}.indices", args[1]))?;
    let indices: Vec<_> = raw
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().expect("mesh index")) as usize)
        .collect();
    let panel = fs::read(&args[2])?;
    ensure!(
        panel.len() == 2 * 1920 * 1832 * 4
            && indices.len() == 2 * CELLS * STRIP
            && vertices.len() == 2 * 165 * 165,
        "geometry readback fixture extent differs from calibrated stereo mesh"
    );
    let mut frame = Frame::new([0., 0., -1.], [1.8, 1.0125], [1600., 900.], [0.; 3]);
    frame.curve = args[3].parse()?;
    for eye in 0..2 {
        let strips = &indices[eye * CELLS * STRIP..(eye + 1) * CELLS * STRIP];
        let axis: Vec<_> = (0..=CELLS)
            .map(|i| vertices[strips[1 + 2 * i]][0])
            .collect();
        let origin = [[-0.0317, 0.0317][eye], 0., 0.];
        let [tx, ty] = [0.0609 / 0.0578449, 0.068 / 0.0578449];
        let mut max_error = 0f32;
        let (mut hits, mut coverage_mismatches) = (0u64, 0u64);
        for row in 0..1832 {
            // The native right-rotation maps upright mesh (u,v) to panel (-v,u).
            let u = 2. * (row as f32 + 0.5) / 1832. - 1.;
            let col = axis.partition_point(|&pos| pos <= u) - 1;
            for x in 0..1920 {
                let v = 1. - 2. * (x as f32 + 0.5) / 1920.;
                let r = axis.partition_point(|&pos| pos <= v) - 1;
                let offset = r * STRIP + 1 + 2 * col;
                let [tl, bl, tr, br] = std::array::from_fn(|i| vertices[strips[offset + i]]);
                let a = (u - tl[0]) / (tr[0] - tl[0]);
                let b = (v - tl[1]) / (bl[1] - tl[1]);
                let uv: [f32; 2] = std::array::from_fn(|c| {
                    let c = c + pair;
                    if a + b <= 1. {
                        tl[c] * (1. - a - b) + tr[c] * a + bl[c] * b
                    } else {
                        br[c] * (a + b - 1.) + tr[c] * (1. - b) + bl[c] * (1. - a)
                    }
                });
                let dir = [(2. * uv[0] - 1.) * tx, (1. - 2. * uv[1]) * ty, -1.];
                let projected = frame.project(origin, dir);
                let pick = projected.filter(|(xy, _)| {
                    uv.iter().all(|n| (0.0..=1.).contains(n)) && frame.inside(*xy)
                });
                let i = ((eye * 1832 + row) * 1920 + x) * 4;
                let pixel = &panel[i..i + 4];
                let hit = pixel != [255; 4];
                if hit != pick.is_some() {
                    // Raster subpixel snapping may change coverage at the exact silhouette.
                    let geometry_edge = projected
                        .map(|(p, _)| {
                            [p[0], 1600. - p[0], p[1], 900. - p[1]]
                                .into_iter()
                                .map(f32::abs)
                                .fold(f32::INFINITY, f32::min)
                        })
                        .unwrap_or(f32::INFINITY);
                    let optics_edge = [uv[0], 1. - uv[0], uv[1], 1. - uv[1]]
                        .into_iter()
                        .map(f32::abs)
                        .fold(f32::INFINITY, f32::min)
                        * 1832.;
                    ensure!(
                        geometry_edge.min(optics_edge) < 0.5,
                        "coverage differs away from a silhouette at eye={eye} ({x},{row})"
                    );
                    coverage_mismatches += 1;
                    continue;
                }
                if let Some((expected, _)) = pick {
                    let read = |i| u16::from_le_bytes([pixel[i], pixel[i + 1]]) as f32 / 65534.;
                    let error = (read(0) * 1600. - expected[0]).hypot(read(2) * 900. - expected[1]);
                    hits += 1;
                    max_error = max_error.max(error);
                }
            }
        }
        println!(
            "{{\"eye\":{eye},\"channel\":\"{channel}\",\"curve_m\":{},\"compared_pixels\":{hits},\"coverage_mismatches\":{coverage_mismatches},\"max_source_pixel_error\":{max_error}}}",
            frame.curve
        );
        ensure!(
            hits > 0 && max_error < 0.5,
            "GPU ray / CPU pick exceeds subpixel contract"
        );
    }
    Ok(())
}
