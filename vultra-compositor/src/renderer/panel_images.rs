use super::{
    Atlas, Buffer, Gpu, colour_layers, colour_range, disjoint_regions, generate_mips, image_barrier,
};
use anyhow::{Context, Result};
use ash::vk;
use hyperspace_scene::{Panel, PanelPixels, coverage::AlphaCoverage};
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::Arc,
};

struct Tile {
    image: Atlas,
    pixels: Arc<PanelPixels>,
    coverage: AlphaCoverage,
}

#[derive(Default)]
struct InFlight {
    uploads: Vec<Buffer>,
    retired: Vec<Tile>,
}

pub struct PanelImages {
    gpu: Rc<Gpu>,
    tiles: BTreeMap<String, Tile>,
    slots: [InFlight; 2],
    pub bytes_uploaded: u64,
    pub copy_regions: u64,
}

impl PanelImages {
    pub fn new(gpu: Rc<Gpu>) -> Self {
        Self {
            gpu,
            tiles: Default::default(),
            slots: Default::default(),
            bytes_uploaded: 0,
            copy_regions: 0,
        }
    }

    /// Call after the display target has retired this slot's fence.
    pub fn retire(&mut self, slot: usize) {
        self.slots[slot].uploads.clear();
        self.slots[slot].retired.clear();
    }

    pub fn sample(&self, id: &str) -> Result<(vk::ImageView, AlphaCoverage)> {
        let tile = self
            .tiles
            .get(id)
            .context("raster panel has no uploaded texture")?;
        Ok((tile.image.view, tile.coverage))
    }

    /// Record uploads before the display pass on the same graphics queue.
    pub fn update(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        panels: &[Panel],
        uses_tile: impl Fn(&str) -> bool,
    ) -> Result<()> {
        let flight = &mut self.slots[slot];
        let live: BTreeSet<_> = panels
            .iter()
            .filter(|p| uses_tile(&p.id))
            .map(|p| p.id.as_str())
            .collect();
        flight.retired.extend(
            self.tiles
                .extract_if(.., |id, _| !live.contains(id.as_str()))
                .map(|(_, tile)| tile),
        );
        for p in panels.iter().filter(|p| uses_tile(&p.id)) {
            if self
                .tiles
                .get(&p.id)
                .is_some_and(|t| t.image.width != p.width || t.image.height != p.height)
                && let Some(tile) = self.tiles.remove(&p.id)
            {
                flight.retired.push(tile);
            }
            let tile = match self.tiles.entry(p.id.to_owned()) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => e.insert(Tile {
                    image: Atlas::new(
                        Rc::clone(&self.gpu),
                        p.width,
                        p.height,
                        vk::Format::R8G8B8A8_UNORM,
                    )?,
                    pixels: Arc::clone(&p.bgra),
                    coverage: AlphaCoverage {
                        encoding: hyperspace_scene::coverage::SampleEncoding::SrgbPremultiplied,
                        ..Default::default()
                    },
                }),
            };
            if tile.image.initialized && Arc::ptr_eq(&tile.pixels, &p.bgra) {
                continue;
            }
            let full = [[0, 0, p.width, p.height]];
            let dirty = if tile.image.initialized {
                p.damage.as_deref().unwrap_or(&full)
            } else {
                &full
            };
            tile.pixels = Arc::clone(&p.bgra);
            let dirty = disjoint_regions(dirty);
            if dirty.is_empty() {
                continue;
            }
            let size = dirty
                .iter()
                .map(|[l, t, r, b]| u64::from(r - l) * u64::from(b - t) * 4)
                .sum();
            let upload = Buffer::host(
                Rc::clone(&self.gpu),
                size,
                vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            let mut cursor = 0;
            let mut copies = Vec::with_capacity(dirty.len());
            let pixels = p.bgra.read();
            tile.coverage.update([p.width, p.height], &pixels, &dirty);
            for &[x, y, right, bottom] in &dirty {
                let offset = cursor as u64;
                if x == 0 && right == p.width {
                    let range = (y * p.width * 4) as usize..(bottom * p.width * 4) as usize;
                    upload.write_at(cursor, &pixels[range.clone()])?;
                    cursor += range.len();
                } else {
                    for row in y..bottom {
                        let i = (row as usize * p.width as usize + x as usize) * 4;
                        let len = (right - x) as usize * 4;
                        upload.write_at(cursor, &pixels[i..i + len])?;
                        cursor += len;
                    }
                }
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(colour_layers())
                        .image_offset(vk::Offset3D {
                            x: x as i32,
                            y: y as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: right - x,
                            height: bottom - y,
                            depth: 1,
                        }),
                );
            }
            let image = &mut tile.image;
            let (layout, access, stage) = if image.initialized {
                (
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
            } else {
                (
                    vk::ImageLayout::UNDEFINED,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                )
            };
            unsafe {
                self.gpu.device.cmd_pipeline_barrier(
                    cmd,
                    stage,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[image_barrier(
                        image.image,
                        layout,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        access,
                        vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .subresource_range(colour_range().level_count(image.levels))],
                );
                self.gpu.device.cmd_copy_buffer_to_image(
                    cmd,
                    upload.handle,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                generate_mips(
                    &self.gpu,
                    cmd,
                    image.image,
                    p.width,
                    p.height,
                    image.levels,
                    if image.initialized {
                        Some(&dirty)
                    } else {
                        None
                    },
                );
            }
            image.initialized = true;
            self.bytes_uploaded += size;
            self.copy_regions += copies.len() as u64;
            flight.uploads.push(upload);
        }
        Ok(())
    }
}
