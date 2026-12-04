// SPDX-License-Identifier: GPL-3.0-or-later
use crate::{scene::Scene, *};
use ash::vk;
use hyperspace_scene::spatial::Frame;

fn eyes() -> [Eye; 2] {
    std::array::from_fn(|i| Eye {
        rotation: [0., 0., 0., 1.],
        origin: [[-0.032, 0.032][i], 0., 0.],
        fov: [-1., 1., 1., -1.],
        panel_rotation: [0., 1., -1., 0.],
        viewport: vk::Rect2D::default(),
        first_index: 0,
        index_count: 0,
    })
}
fn island(curve: f32) -> Vec<Surface> {
    let mut parent = Frame::new([0., 0., -5.], [1.6, 0.8], [1600., 800.], [5., 10., 2.]);
    parent.curve = curve;
    (0..2)
        .flat_map(|row| {
            (0..8).map(move |col| Surface {
                footer_plane: None,
                frame: parent.curved_rect([col as f32 * 200., row as f32 * 400., 200., 400.], 0.),
                texture: None,
                island: Some(IslandPatch::new(7, true)),
                coverage: hyperspace_scene::coverage::AlphaCoverage::default(),
                corner_radius_px: 0.,
                glass_edge: false,
                effect: Default::default(),
                tint: [1.; 4],
            })
        })
        .collect()
}
#[test]
fn companion_fusion_uses_the_concentric_enclosing_halo() {
    let surface = |radius, progress| Surface {
        footer_plane: None,
        effect: SurfaceEffect::Mesh { radius, root: 0, progress, opacity: 0.8 },
        ..island(0.)[0]
    };
    let body = surface(0.07, None);
    let halo = surface(0.09, Some(0.5));
    let mut displaced = body;
    displaced.frame.position[0] += 0.01;
    use crate::companion::enclosing_halo;
    assert_eq!(enclosing_halo(&[body, halo]), Some((1, 0)));
    assert_eq!(enclosing_halo(&[halo, body]), Some((0, 1)));
    assert_eq!(enclosing_halo(&[halo, displaced]), None);
    assert_eq!(enclosing_halo(&[halo, surface(0.1, None)]), None);
    assert_eq!(enclosing_halo(&[body, body]), None);
    assert_eq!(enclosing_halo(&[body, halo, body]), None);
}

#[test]
fn adjacent_static_patches_fit_without_dropping_a_panel() {
    for r in [0., 2.] {
        let s = island(r);
        let (visible, stats) = Scene::visible(&eyes(), &s);
        let (_, textures) = Scene::pack(
            &visible,
            [[0., 0., 1., 1.]; MAX_SURFACES],
            &AetherPreset::Qingkong.uniform(),
            None,
        )
        .unwrap();
        assert_eq!(stats.joined_static_patches, 15);
        assert_eq!(stats.visible, 1);
        assert!(textures.is_empty());
    }
}
#[test]
fn dynamic_or_seamed_geometry_keeps_its_own_surface() {
    for r in [0., 2.] {
        let s = island(r);
        let a = s[0];
        let b = s[1];
        let mut detached = b;
        detached.frame.position[2] += 0.001;
        for b in [
            Surface { island: None, ..b },
            Surface {
                island: Some(IslandPatch::new(8, true)),
                ..b
            },
            Surface {
                glass_edge: true,
                ..b
            },
            Surface {
                corner_radius_px: 2.,
                ..b
            },
            Surface {
                tint: [0.8; 4],
                ..b
            },
            detached,
        ] {
            assert!(super::static_islands::join(a, b).is_none());
        }
        let dynamic: Vec<_> = s.iter().map(|s| Surface { island: None, ..*s }).collect();
        assert!(
            Scene::pack(
                &dynamic,
                [[0., 0., 1., 1.]; MAX_SURFACES],
                &AetherPreset::Qingkong.uniform(),
                None
            )
            .is_err()
        );
    }
}
#[test]
fn coincident_colour_sources_keep_front_coverage_and_distinct_underlay() {
    use ash::vk::Handle;
    use hyperspace_scene::coverage::AlphaCoverage;

    let mut front = island(0.)[0];
    front.frame = Frame::new([0., 0., -1.], [1., 1.], [64., 64.], [0.; 3]);
    front.texture = Some(Texture {
        chroma: None,
        view: vk::ImageView::from_raw(1),
        sampler: vk::Sampler::from_raw(3),
    });
    front.island = None;
    let mut pixels = vec![255; 64 * 64 * 4];
    for y in 24..40 {
        pixels[(y * 64 + 24) * 4..(y * 64 + 40) * 4].fill(0);
    }
    front.coverage.update([64, 64], &pixels, &[[0, 0, 64, 64]]);
    let back = Surface {
        footer_plane: None,
        texture: Some(Texture {
            chroma: None,
            view: vk::ImageView::from_raw(2),
            sampler: vk::Sampler::from_raw(3),
        }),
        coverage: AlphaCoverage::default(),
        ..front
    };
    let tinted = Surface {
        tint: [0.5; 4],
        ..front
    };
    let with_rim = Surface {
        glass_edge: true,
        ..front
    };
    let (visible, stats) =
        Scene::visible(&eyes(), &[front, back, front, tinted, with_rim, with_rim]);
    assert_eq!(stats.visible, 6);
    assert_eq!(visible.len(), 6);
    assert_eq!(visible[0].coverage.empty, [0x18000000, 0x18]);
    assert!(visible[0].texture == front.texture && visible[1].texture == back.texture);
    assert!(visible[2].texture == front.texture && visible[2].coverage == front.coverage);
    assert_eq!(visible[3].tint, tinted.tint);
    assert!(visible[4].glass_edge && visible[5].glass_edge);
}

#[test]
fn visibility_is_stereo_conservative() {
    let mut s = island(2.)[0];
    s.frame.position = [20., 0., -5.];
    let (_, stats) = Scene::visible(&eyes(), &[s]);
    assert_eq!(stats.outside_both_eyes, 1);
    s.frame.position = [0., 0., -5.];
    let (_, stats) = Scene::visible(&eyes(), &[s]);
    assert_eq!(stats.visible, 1);
}

#[test]
fn optical_tiles_partition_odd_viewports_without_losing_a_ray_hit() {
    // A visibly displaced red and blue calibration makes a green-only bin
    // discard otherwise valid hits in the adjacent tile.
    let vertices = [
        [-1., -1., -0.1, 0., 0., 0., 0.1, 0.],
        [-1., 1., -0.1, 1., 0., 1., 0.1, 1.],
        [1., -1., 0.9, 0., 1., 0., 1.1, 0.],
        [1., 1., 0.9, 1., 1., 1., 1.1, 1.],
    ];
    let mut packed = Vec::new();
    let grid = OpticalGrid::new(
        &vertices,
        &[0, 1, 2, 3],
        0,
        4,
        [0., 1., -1., 0.],
        &mut packed,
    )
    .unwrap();
    let mut eye = eyes()[0];
    eye.origin = [0.; 3];
    eye.viewport = vk::Rect2D {
        offset: vk::Offset2D { x: 7, y: 9 },
        extent: vk::Extent2D {
            width: 65,
            height: 63,
        },
    };
    let mut surfaces = vec![];
    for y in 0..4 {
        for x in 0..4 {
            let mut s = island(0.)[0];
            s.frame = Frame::new(
                [-0.75 + x as f32 / 2., 0.75 - y as f32 / 2., -1.],
                [0.33, 0.33],
                [64., 64.],
                [0.; 3],
            );
            s.frame.curve = if x % 2 == 0 { 1. } else { 0. };
            s.island = None;
            surfaces.push(s);
        }
    }
    let regions = grid.regions(&eye, &surfaces, true, None).unwrap();
    assert!(regions.len() > 1);
    let mut ownership = vec![0u8; 65 * 63];
    for r in regions {
        assert!(r.surfaces.len() <= MAX_SURFACES);
        let left = (r.scissor.offset.x - 7) as usize;
        let top = (r.scissor.offset.y - 9) as usize;
        for y in top..top + r.scissor.extent.height as usize {
            for x in left..left + r.scissor.extent.width as usize {
                ownership[y * 65 + x] += 1;
                for offset in [-0.1, 0., 0.1] {
                    let dir = [
                        2. * ((y as f32 + 0.5) / 63. + offset) - 1.,
                        2. * (x as f32 + 0.5) / 65. - 1.,
                        -1.,
                    ];
                    for s in &surfaces {
                        if s.frame
                            .project(eye.origin, dir)
                            .is_some_and(|(p, _)| s.frame.inside(p))
                        {
                            let index = r
                                .surfaces
                                .iter()
                                .position(|other| other.frame == s.frame)
                                .expect("tile culled a visible pixel");
                            let [left, top, right, bottom] = r.bounds[index];
                            let [l, r, u, d] = eye.fov;
                            let gx = (dir[0] - l) / (r - l);
                            let gy = (dir[1] - u) / (d - u);
                            assert!(
                                (left..=right).contains(&gx) && (top..=bottom).contains(&gy),
                                "per-eye surface box culled a visible pixel"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(ownership.into_iter().all(|n| n == 1));
    let mut overlapping = vec![surfaces[5]; MAX_SURFACES + 1];
    for (i, s) in overlapping.iter_mut().enumerate() {
        s.frame.position[2] -= i as f32 * 0.001;
    }
    assert!(grid.regions(&eye, &overlapping, true, None).is_err());
    let ordered = grid.regions(&eye, &overlapping, false, None).unwrap();
    assert!(ordered.iter().all(|region| region.ordered));
    assert_eq!(
        ordered
            .iter()
            .map(|region| region.surfaces.len())
            .sum::<usize>(),
        overlapping.len()
    );
    let depths = ordered
        .iter()
        .flat_map(|region| {
            region
                .surfaces
                .iter()
                .rev()
                .map(|surface| surface.frame.position[2])
        })
        .collect::<Vec<_>>();
    assert!(depths.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn moving_members_and_stationary_union_share_the_same_optical_frame() {
    for curve in [0., 2.] {
        let stationary = island(curve);
        let (union, _) = Scene::visible(&eyes(), &stationary);
        let mut moving = stationary;
        moving[8].island = Some(IslandPatch::new(7, false));
        let (members, stats) = Scene::visible(&eyes(), &moving);
        assert_eq!(stats.joined_static_patches, 0);
        assert_eq!(members.len(), 16);
        for (i, member) in members.iter().enumerate() {
            let u = (i % 8) as f32 / 8.;
            let v = (i / 8) as f32 / 2.;
            assert_eq!(member.frame, union[0].frame);
            assert_eq!(member.island.unwrap().uv, [u, v, u + 0.125, v + 0.5]);
        }
    }
}

// Produces production Scene blocks for the panel readback test. The harness
// binds the two real sampled images at the descriptor indices returned by pack.
#[test]
#[ignore = "requires LUMEN_ISLAND_FIXTURES output directory for calibrated panel readback"]
fn export_island_readback_scenes() -> anyhow::Result<()> {
    use ash::vk::Handle;
    use std::path::PathBuf;
    let out = PathBuf::from(
        std::env::var_os("LUMEN_ISLAND_FIXTURES")
            .ok_or_else(|| anyhow::anyhow!("set the island fixture output directory"))?,
    );
    let mut theme = AetherPreset::Qingkong.uniform();
    theme.glass = [0.8, 0.25, 0.45, 0.68];
    for (kind, curve) in [("plane", 0.), ("cylinder", 3.)] {
        for (location, x) in [("center", 0.), ("edge", 3.5)] {
            let frame =
                |cx, z, w, h| Frame::new([cx, 0., z], [w, h], [w * 128., h * 128.], [0.; 3]);
            let mut parent = frame(x, -5., 2., 1.);
            parent.curve = curve;
            let bare = Surface {
                footer_plane: None,
                frame: parent,
                texture: None,
                island: None,
                corner_radius_px: 0.,
                glass_edge: false,
                effect: Default::default(),
                tint: [1.; 4],
                coverage: Default::default(),
            };
            let window = |frame, descriptor| Surface {
                footer_plane: None,
                frame,
                texture: Some(Texture {
                    chroma: None,
                    view: vk::ImageView::from_raw(descriptor),
                    sampler: vk::Sampler::from_raw(1),
                }),
                ..bare
            };
            let front = Surface {
                corner_radius_px: 8.,
                glass_edge: true,
                ..window(frame(x - 0.15, -4., 1.2, 0.42), 1)
            };
            let back = window(frame(x, -6., 8., 4.), 2);
            for (joint, rects) in [
                ("horizontal", [[0., 0., 128., 128.], [128., 0., 128., 128.]]),
                ("vertical", [[0., 0., 256., 64.], [0., 64., 256., 64.]]),
            ] {
                for (state, frozen) in [("split", false), ("merged", true)] {
                    let [a, b] = rects.map(|rect| Surface {
                        frame: parent.curved_rect(rect, 0.),
                        island: Some(IslandPatch::new(7, frozen)),
                        ..bare
                    });
                    let (surfaces, stats) = Scene::visible(&eyes(), &[front, a, b, back]);
                    assert_eq!(stats.visible, if frozen { 3 } else { 4 });
                    let separate = if frozen {
                        vec![
                            front,
                            Surface {
                                island: None,
                                ..surfaces[1]
                            },
                            back,
                        ]
                    } else {
                        vec![
                            front,
                            Surface { island: None, ..a },
                            Surface { island: None, ..b },
                            back,
                        ]
                    };
                    for (suffix, geometry) in [("", surfaces), ("-source-frames", separate)] {
                        let (block, images) =
                            Scene::pack(&geometry, [[0., 0., 1., 1.]; MAX_SURFACES], &theme, None)?;
                        assert_eq!(images.len(), 2);
                        assert_eq!(images[0].view.as_raw(), 1);
                        assert_eq!(images[1].view.as_raw(), 2);
                        std::fs::write(
                            out.join(format!("{kind}-{location}-{joint}-{state}{suffix}.bin")),
                            unsafe { crate::bytes(std::slice::from_ref(&block)) },
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cropped_stereo_eye_has_one_writer_per_pixel_even_at_its_edges() {
    let rect = |x, y, width, height| ash::vk::Rect2D {
        offset: ash::vk::Offset2D { x, y },
        extent: ash::vk::Extent2D { width, height },
    };
    let eye = rect(3, 9, 7, 5);
    for x in 3..10 {
        for y in 9..14 {
            for w in 1..=(10 - x) as u32 {
                for h in 1..=(14 - y) as u32 {
                    let window = rect(x, y, w, h);
                    for along_x in [false, true] {
                        let mut hits = [[0; 7]; 5];
                        for scissor in std::iter::once(window)
                            .chain(crate::outside_window(eye, window, along_x))
                        {
                            for sy in
                                scissor.offset.y..scissor.offset.y + scissor.extent.height as i32
                            {
                                for sx in
                                    scissor.offset.x..scissor.offset.x + scissor.extent.width as i32
                                {
                                    hits[(sy - 9) as usize][(sx - 3) as usize] += 1;
                                }
                            }
                        }
                        assert_eq!(hits, [[1; 7]; 5]);
                    }
                }
            }
        }
    }
}

#[test]
fn cropped_native_rows_cover_every_raster_sample_for_each_panel_rotation() {
    use ash::vk::{Extent2D, Offset2D, Rect2D};
    let heights = [-1., -0.9, -0.4, 0.25, 0.8, 1.];
    let vertices: Vec<_> = heights
        .iter()
        .flat_map(|&y| [-1., 1.].map(|x| [x, y, 0., 0., 0., 0., 0., 0.]))
        .collect();
    let native: Vec<_> = (0..5)
        .flat_map(|r| [0, 0, 2, 1, 3, 3].map(|v| r * 2 + v))
        .collect();
    let mut packed = vec![0; 10];
    let rows = crate::optical_indices::pack_panel_strip(&vertices, &native, &mut packed).unwrap();
    let viewport = Rect2D {
        offset: Offset2D { x: 3, y: 9 },
        extent: Extent2D {
            width: 53,
            height: 61,
        },
    };
    for rot in [
        [1., 0., 0., 1.],
        [-1., 0., 0., -1.],
        [0., 1., -1., 0.],
        [0., -1., 1., 0.],
    ] {
        let eye = crate::Eye {
            rotation: [0., 0., 0., 1.],
            origin: [0.; 3],
            fov: [-1., 1., 1., -1.],
            panel_rotation: rot,
            viewport,
            first_index: 0,
            index_count: native.len() as u32,
        };
        let horizontal = rot[2] != 0.;
        let (length, sign) = if horizontal {
            (53, rot[2])
        } else {
            (61, rot[3])
        };
        for pixel in 0..length {
            let mut rect = viewport;
            if horizontal {
                rect.offset.x += pixel;
                rect.extent.width = 1;
            } else {
                rect.offset.y += pixel;
                rect.extent.height = 1;
            }
            let sample = sign * (2. * (pixel as f32 + 0.5) / length as f32 - 1.);
            let (first, count) = rows.scissor(&eye, rect);
            for (i, h) in heights.windows(2).enumerate() {
                if h[0] <= sample && sample <= h[1] {
                    let start = 10 + 6 * i as u32;
                    assert!(first <= start && start + 6 <= first + count);
                }
            }
            assert!(count < rows.full().1);
        }
    }
}

#[test]
fn stereo_culling_requires_filtered_occlusion_of_every_rgb_ray() {
    let vertices = [
        [-1.,-1.,-0.003,0.,0.,0.,0.003,0.],
        [-1.,1.,-0.003,1.,0.,1.,0.003,1.],
        [1.,-1.,0.997,0.,1.,0.,1.003,0.],
        [1.,1.,0.997,1.,1.,1.,1.003,1.],
    ];
    let grid=OpticalGrid::new(&vertices,&[0,1,2,3],0,4,[1.,0.,0.,1.],&mut vec![]).unwrap();
    for mut eye in eyes(){
        eye.viewport.extent=vk::Extent2D{width:1800,height:1800};
        let mut front=island(0.)[0];
        front.island=None;
        front.frame=Frame::new([0.,0.,-1.],[1.75,1.75],[1400.,1400.],[0.;3]);
        front.texture=Some(Texture{chroma:None,view:vk::ImageView::null(),sampler:vk::Sampler::null()});
        front.coverage.solid =[0x7e7e7e00,0x007e7e7e];
        front.coverage.texel_uv = 1./1400.;
        let mut back=front;
        back.frame=Frame::new([0.,0.,-2.],[0.25,0.25],[300.,300.],[0.;3]);
        let count=|front,back,enabled:bool|{
            let mut culled=0;
            let regions=grid.regions(&eye,&[front,back],false,enabled.then_some(&mut culled)).unwrap();
            (culled, regions.iter().map(|r|r.surfaces.len()).sum::<usize>())
        };
        assert_eq!(count(front,back,false),(0,2));
        assert_eq!(count(front,back,true),(1,1));
        let scissor=grid.surface_mesh(&eye,front.frame).unwrap().0;
        let solid=grid.solid_scissor(&eye,&front,scissor).unwrap();
        assert!(solid.extent.width>0 && solid.extent.height>0);
        let mut unknown=front;
        unknown.coverage.solid=[0;2];
        assert!(grid.solid_scissor(&eye,&unknown,scissor).is_none());
        let mut hole=front;
        hole.coverage.solid[1]&=!(1<<4);
        assert_eq!(count(hole,back,true),(0,2));
        let mut transparent=front;
        transparent.tint[3]=0.9;
        assert_eq!(count(transparent,back,true),(0,2));
        back.frame.position[2] = -1.;
        assert_eq!(count(front,back,true),(0,2));
    }
}

/// Export the actual calibrated source-order, scissor and native index choices
/// for the independent phase-3 Vulkan runner, using its exact GTK controls.
#[test]
#[ignore = "requires GTK_OPTICS_KIT containing private calibrated mesh and GTK fixtures"]
fn export_gtk_optical_occlusion() {
    use std::{fs, path::PathBuf};
    let dir = PathBuf::from(std::env::var_os("GTK_OPTICS_KIT").unwrap());
    let floats = |name: &str| {
        fs::read(dir.join(name))
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let vertices: Vec<[f32; 8]> = floats("calibration.vertices")
        .chunks_exact(8)
        .map(|v| v.try_into().unwrap())
        .collect();
    let indices: Vec<u32> = fs::read(dir.join("calibration.indices"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let half = indices.len() as u32 / 2;
    let rot = [0., 1., -1., 0.];
    let (grids, mut packed) =
        OpticalGrid::calibrate(&vertices, &indices, [(0, half, rot), (half, half, rot)]).unwrap();
    let texels = fs::read(dir.join("gtk.texels")).unwrap();
    let block = floats("overlap.block");
    let shapes = std::array::from_fn::<_, 2, _>(|i| {
        let s = &block[32 + i * 28..];
        let frame = Frame {
            position: s[..3].try_into().unwrap(),
            right: s[4..7].try_into().unwrap(),
            down: s[8..11].try_into().unwrap(),
            logical: [s[12], s[13]],
            size: [s[7], s[11]],
            curve: s[3],
        };
        let mut surface = island(0.)[0];
        surface.island = None;
        surface.frame = frame;
        surface.corner_radius_px = s[14];
        surface.glass_edge = true;
        surface.texture = Some(Texture {
            chroma: None,
            view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
        });
        let bytes = 420 * 300 * 4;
        let mut bgra = texels[i * bytes..(i + 1) * bytes].to_vec();
        for pixel in bgra.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        surface.coverage.encoding = hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied;
        surface
            .coverage
            .update([420, 300], &bgra, &[[0, 0, 420, 300]]);
        surface
    });
    let mut commands = Vec::new();
    for (e, grid) in grids.iter().enumerate() {
        let mut eye = eyes()[e];
        eye.origin = [if e == 0 { -0.0317 } else { 0.0317 }, 0., 0.];
        eye.fov = [
            -0.0609 / 0.0578449,
            0.0609 / 0.0578449,
            0.068 / 0.0578449,
            -0.068 / 0.0578449,
        ];
        eye.panel_rotation = rot;
        eye.viewport = vk::Rect2D {
            offset: vk::Offset2D {
                x: 0,
                y: e as i32 * 1832,
            },
            extent: vk::Extent2D {
                width: 1920,
                height: 1832,
            },
        };
        if std::env::var_os("GTK_OPTICS_CONSTANT").is_some() {
            let (mut packed_scene, _) = Scene::pack(
                &shapes,
                [[0., 0., 1., 1.]; MAX_SURFACES],
                &AetherPreset::Qingkong.uniform(),
                None,
            )
            .unwrap();
            let certified: u64 = shapes
                .iter()
                .enumerate()
                .map(|(i, s)| grid.certify_colour(&mut packed_scene, i, &eye, s))
                .sum();
            assert!(
                certified > 0,
                "no physical sample exercised the constant colour shader"
            );
            eprintln!("eye={e} certified_constant_pixels={certified}");
            fs::write(dir.join(format!("constant{e}.block")), unsafe {
                crate::bytes(std::slice::from_ref(&packed_scene))
            })
            .unwrap();
        }
        let start = e * half as usize;
        let rows = optical_indices::pack_panel_strip(
            &vertices,
            &indices[start..start + half as usize],
            &mut packed,
        )
        .unwrap();
        let mut draws = Vec::new();
        let mut covers = Vec::new();
        let mut stats = VisibilityStats::default();
        if std::env::var_os("GTK_OPTICS_SKY").is_some() {
            let (first, count) = rows.full();
            draws.push(OpticalDraw {
                desktop_rgba: false,
                pipeline: 0,
                core: None,
                set: 0,
                uniform: 0,
                params: [2, -1, 0, -1],
                scissor: eye.viewport,
                first,
                count,
            });
            stats.optical_draws += 1;
            stats.submitted_indices += u64::from(count);
            stats.sky_pixels[e] =
                u64::from(eye.viewport.extent.width) * u64::from(eye.viewport.extent.height);
        }
        for i in [1, 0] {
            let (scissor, first, count) = grid.surface_mesh(&eye, shapes[i].frame).unwrap();
            if let Some(r) = grid.solid_scissor(&eye, &shapes[i], scissor) {
                covers.push((draws.len(), r));
            }
            draws.push(OpticalDraw {
                desktop_rgba: false,
                pipeline: if std::env::var_os("GTK_OPTICS_PLANAR").is_some() {
                    10
                } else {
                    22
                },
                core: None,
                set: i + 1,
                uniform: 0,
                params: [i as i32, -1, 0, -1],
                scissor,
                first,
                count,
            });
            stats.optical_draws += 1;
            stats.ordered_draws += 1;
            stats.planar_windows += 1;
            stats.submitted_indices += u64::from(count);
            stats.surface_pixels[e] +=
                u64::from(scissor.extent.width) * u64::from(scissor.extent.height);
        }
        let proofs = optical_opaque::proofs(&draws, &covers);
        optical_occlusion::trim(&mut draws, &covers, &eye, e, Some(&rows), None, &mut stats);
        if std::env::var_os("GTK_OPTICS_CORE").is_some() {
            optical_opaque::specialize(&mut draws, &proofs, &eye, Some(&rows), None, &mut stats);
        }
        assert!(stats.culled_scissor_pixels > 32768);
        for d in draws {
            commands.extend_from_slice(&[
                e as u32,
                d.params[0] as u32 + if matches!(d.pipeline, 27 | 28) { 3 } else { 0 },
                d.scissor.offset.x as u32,
                d.scissor.offset.y as u32,
                d.scissor.extent.width,
                d.scissor.extent.height,
                d.first,
                d.count,
            ]);
        }
        eprintln!(
            "eye={e} removed_scissor_pixels={}",
            stats.culled_scissor_pixels
        );
    }
    for (name, values) in [("cropped.draws", commands), ("cropped.indices", packed)] {
        fs::write(
            dir.join(name),
            values
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    }
}


#[test]
fn producer_bands_reuse_geometry_and_resolve_only_their_own_descriptors() {
    use ash::vk::Handle;
    use std::rc::{Rc, Weak};

    let first_job = Rc::new(DrawPlan::default());
    let next_job = Rc::new(DrawPlan::default());
    let mut slots = [PlanBindings::default(), PlanBindings::default()];
    let draw = OpticalDraw {
        pipeline: 10, desktop_rgba: true, core: None, set: 1, uniform: 0,
        params: [0; 4], scissor: vk::Rect2D::default(), first: 0, count: 4,
    };
    let mut bindings_created = 0;
    for (band, (slot, job)) in [(0, &first_job), (1, &first_job), (0, &first_job),
                                (1, &next_job), (0, &next_job)].into_iter().enumerate() {
        let bindings = &mut slots[slot];
        if !bindings.retains(job) {
            bindings_created += 1;
            let set = vk::DescriptorSet::from_raw(10 + band as u64);
            bindings.sets = vec![vk::DescriptorSet::null(), set];
            bindings.offsets = vec![256 * slot as u32];
            bindings.producer = Rc::downgrade(job);
        }
        let (set, offset) = bindings.descriptor(&draw);
        assert_eq!(set.as_raw(), [10, 11, 10, 13, 14][band]);
        assert_eq!(offset, 256 * slot as u32);
    }
    assert_eq!(bindings_created, 4);
    // A native draw resets this slot's pool, even if a producer is pending.
    slots[0].producer = Weak::new();
    assert!(!slots[0].retains(&next_job));
    assert!(slots[1].retains(&next_job));
    drop(next_job);
    assert!(slots[1].producer.upgrade().is_none());
    assert!(!slots[1].retains(&first_job));
}
