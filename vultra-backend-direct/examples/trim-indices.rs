// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Result, ensure};
use ash::vk;
use hyperspace_scene::spatial::Frame;
use std::{collections::HashMap, env, fs};
use vultra_backend_direct::{Eye, OpticalGrid, OpticalIndices, Surface};

fn mix_eye(i: usize, half: u32) -> Eye {
    Eye {
        rotation: [0., 0., 0., 1.],
        origin: [if i == 0 { -0.0317 } else { 0.0317 }, 0., 0.],
        fov: [
            -0.0609 / 0.0578449,
            0.0609 / 0.0578449,
            0.068 / 0.0578449,
            -0.068 / 0.0578449,
        ],
        panel_rotation: [0., 1., -1., 0.],
        viewport: vk::Rect2D {
            offset: vk::Offset2D {
                x: 0,
                y: 1832 * i as i32,
            },
            extent: vk::Extent2D {
                width: 1920,
                height: 1832,
            },
        },
        first_index: i as u32 * half,
        index_count: half,
    }
}

fn export_scissors(prefix: &str, grids: &[OpticalGrid; 2], half: u32) -> Result<()> {
    for (name, position, size, yaw) in [
        ("center", [0., 0., -1.], [0.72, 0.405], 0.),
        ("left-edge", [-1., 0.18, -1.], [0.76, 0.43], 15.),
        ("near-crossing", [-0.015, -0.05, -0.10], [0.40, 0.20], 55.),
    ] {
        let frame = Frame::new(position, size, [1600., 900.], [0., yaw, 0.]);
        let shape: Vec<_> = [
            frame.position.into_iter().chain([frame.curve]),
            frame.right.into_iter().chain([frame.size[0]]),
            frame.down.into_iter().chain([frame.size[1]]),
        ]
        .into_iter()
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect();
        fs::write(format!("{prefix}-{name}.shape"), shape)?;
        for (selection, crop) in [("full", false), ("cropped", true)] {
            let mut commands = Vec::new();
            for (i, grid) in grids.iter().enumerate() {
                let eye = mix_eye(i, half);
                let rect = if crop {
                    grid.surface_mesh(&eye, frame)
                } else {
                    let (first, count) = grid.full_range();
                    Some((eye.viewport, first, count))
                };
                if let Some((a, first, count)) = rect {
                    commands.extend([
                        i as u32,
                        a.offset.x as u32,
                        a.offset.y as u32,
                        a.extent.width,
                        a.extent.height,
                        first,
                        count,
                    ]);
                }
            }
            fs::write(
                format!("{prefix}-{name}-{selection}.draws"),
                commands
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}

fn export_single_windows(prefix: &str, grids: &[OpticalGrid; 2], half: u32) -> Result<()> {
    let uniforms = vultra_backend_direct::AetherPreset::Qingkong.uniform();
    for (name, position, size, angles) in [
        (
            "files",
            [-0.22008213, 1.4, -1.7],
            [2.5290322, 1.4225806],
            [-37.64119, 5.3130183, 0.],
        ),
        (
            "files-eye-height",
            [-0.22008213, 0., -1.7],
            [2.5290322, 1.4225806],
            [-37.64119, 5.3130183, 0.],
        ),
        ("near", [-0.015, -0.05, -0.10], [0.4, 0.2], [0., 55., 0.]),
    ] {
        let frame = Frame::new(position, size, [1600., 900.], angles);
        let shape: Vec<_> = [
            frame.position.into_iter().chain([frame.curve]),
            frame.right.into_iter().chain([size[0]]),
            frame.down.into_iter().chain([size[1]]),
        ]
        .into_iter()
        .flatten()
        .chain(uniforms.sky.into_iter().flatten())
        .chain(uniforms.glass)
        .chain(uniforms.foreground)
        .chain(uniforms.accent)
        .chain(uniforms.optics)
        .flat_map(f32::to_le_bytes)
        .collect();
        fs::write(format!("{prefix}-{name}.sky-shape"), shape)?;
        let surface = Surface {
            footer_plane: None,
            frame,
            texture: None,
            island: None,
            corner_radius_px: 0.,
            glass_edge: false,
            effect: Default::default(),
            tint: [1.; 4],
            coverage: Default::default(),
        };
        for variant in ["full", "tiles"] {
            let mut commands = Vec::new();
            for (i, grid) in grids.iter().enumerate() {
                let eye = mix_eye(i, half);
                let mut draw = |a: vk::Rect2D, first, count, win: u32| {
                    commands.extend([
                        i as u32,
                        a.offset.x as u32,
                        a.offset.y as u32,
                        a.extent.width,
                        a.extent.height,
                        first,
                        count,
                        win,
                    ])
                };
                if variant == "full" {
                    let (first, n) = grid.full_range();
                    draw(eye.viewport, first, n, 1);
                } else {
                    for r in grid.regions(&eye, &[surface], false, None)? {
                        draw(
                            r.scissor,
                            r.first,
                            r.count,
                            u32::from(!r.surfaces.is_empty()),
                        );
                    }
                }
            }
            fs::write(
                format!("{prefix}-{name}-{variant}.sky-draws"),
                commands
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}

fn export_tiles(
    prefix: &str,
    vertices: &[[f32; 8]],
    source: &[u32],
    trimmed: &OpticalIndices,
) -> Result<()> {
    let half = u32::try_from(source.len() / 2)?;
    let rotation = [0., 1., -1., 0.];
    let (grids, packed) = OpticalGrid::calibrate(
        vertices,
        source,
        [(0, half, rotation), (half, half, rotation)],
    )?;
    export_scissors(prefix, &grids, half)?;
    export_single_windows(prefix, &grids, half)?;
    let fixture: Vec<_> = (0..8)
        .flat_map(|y| {
            (0..12).map(move |x| Surface {
                footer_plane: None,
                frame: Frame::new(
                    [(x as f32 - 5.5) * 0.15, (y as f32 - 3.5) * 0.21, -1.],
                    [0.14, 0.2],
                    [128., 128.],
                    [0.; 3],
                ),
                island: None,
                texture: None,
                tint: [1.; 4],
                coverage: Default::default(),
                corner_radius_px: 0.,
                glass_edge: false,
                effect: Default::default(),
            })
        })
        .collect();
    let mut commands = Vec::new();
    let mut old_count = 0usize;
    let mut new_count = 0u64;
    for (i, grid) in grids.iter().enumerate() {
        let eye = mix_eye(i, half);
        let tri_key = |tri: &[u32]| {
            let mut key = [tri[0], tri[1], tri[2]];
            key.sort_unstable();
            (key[0] != key[1] && key[1] != key[2]).then_some(key)
        };
        let (start, n) = trimmed.ranges[i];
        let strip = &trimmed.indices[start as usize..(start + n) as usize];
        let offsets: HashMap<_, _> = strip
            .windows(3)
            .enumerate()
            .filter_map(|(k, tri)| tri_key(tri).map(|key| (key, k)))
            .collect();
        for r in grid.regions(&eye, &fixture, false, None)? {
            let mut first = usize::MAX;
            let mut end = 0;
            for k in packed[r.first as usize..(r.first + r.count) as usize]
                .windows(3)
                .filter_map(tri_key)
            {
                let offset = offsets[&k];
                first = first.min(offset);
                end = end.max(offset + 3);
            }
            old_count += end - first;
            new_count += u64::from(r.count);
            let a = r.scissor;
            commands.extend([
                i as u32,
                a.offset.x as u32,
                a.offset.y as u32,
                a.extent.width,
                a.extent.height,
                r.first,
                r.count,
            ]);
        }
    }
    ensure!(
        new_count < old_count as u64,
        "tile geometry did not remove redundant indices"
    );
    println!(
        "draws={} old_span_indices={old_count} packed_draw_indices={new_count} resident_index_bytes={}",
        commands.len() / 7,
        packed.len() * 4
    );
    for (suffix, words) in [("indices", packed), ("draws", commands)] {
        fs::write(
            format!("{prefix}.{suffix}"),
            words
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() == 3 || (args.len() == 4 && args[3] == "--tiles"),
        "usage: trim-indices source-mesh-prefix output-mesh-prefix [--tiles]"
    );
    let read = |ext: &str| fs::read(format!("{}.{ext}", args[1]));
    let vertices = read("vertices")?;
    let data: Vec<[f32; 8]> = vertices
        .chunks_exact(32)
        .map(|v| {
            std::array::from_fn(|i| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let indices: Vec<_> = read("indices")?
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    // The calibrated stereo export uses equal-length consecutive driver strips.
    let half = u32::try_from(indices.len() / 2)?;
    let result = OpticalIndices::trim(&data, &indices, [(0, half), (half, half)])?;
    fs::write(format!("{}.vertices", args[2]), vertices)?;
    if args.len() == 4 {
        return export_tiles(&args[2], &data, &indices, &result);
    }
    fs::write(
        format!("{}.indices", args[2]),
        result
            .indices
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    fs::write(
        format!("{}.ranges", args[2]),
        result
            .ranges
            .iter()
            .flat_map(|(a, b)| [*a, *b])
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    println!(
        "driver_indices={} output_indices={} omitted_triangles={:?} ranges={:?}",
        indices.len(),
        result.indices.len(),
        result.skipped_triangles,
        result.ranges
    );
    Ok(())
}
