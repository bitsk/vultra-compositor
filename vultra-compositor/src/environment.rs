// SPDX-License-Identifier: GPL-3.0-or-later
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufReader, Cursor},
    path::{Component, Path, PathBuf},
};

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    schema_version: u32,
    id: String,
    kind: String,
    texture: Texture,
    space: Space,
}
#[derive(Deserialize)]
struct Texture {
    file: String,
    sha256: String,
    width: u32,
    height: u32,
    colour_space: String,
    projection: String,
    uv_origin: String,
    front_uv: [f32; 2],
    right_uv: [f32; 2],
    sampler_u: String,
    sampler_v: String,
    astc_4x4: Option<AstcAsset>,
}

#[derive(Deserialize)]
pub(crate) struct AstcAsset {
    file: PathBuf,
    sha256: String,
    rgb_min: [u8; 3],
    rgb_max: [u8; 3],
}

impl AstcAsset {
    pub(crate) fn read(&self, width: u32, height: u32) -> Result<Vec<u8>> {
        let data = fs::read(&self.file).context("read ASTC panorama")?;
        ensure!(
            format!("{:x}", Sha256::digest(&data)) == self.sha256,
            "ASTC panorama digest mismatch"
        );
        unpack_astc_mips(&data, width, height)
    }
}

// The shipping KTX1 profile contains a single little-endian 2D sRGB ASTC 4x4
// image and a complete chain. Remove the per-level sizes so Vulkan buffer
// offsets stay aligned to the 16-byte compression block.
fn unpack_astc_mips(ktx: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut data = ktx
        .strip_prefix(b"\xabKTX 11\xbb\r\n\x1a\n")
        .context("invalid panorama KTX1 signature")?;
    let word = |data: &mut &[u8]| -> Result<u32> {
        let (head, rest) = data
            .split_at_checked(4)
            .context("truncated panorama KTX1")?;
        *data = rest;
        Ok(u32::from_le_bytes(head.try_into()?))
    };
    let levels = u32::BITS - width.max(height).leading_zeros();
    for expected in [
        0x04030201, 0, 1, 0, 0x93D0, 0x1908, width, height, 0, 0, 1, levels, 0,
    ] {
        ensure!(
            word(&mut data)? == expected,
            "unexpected panorama format, dimensions or mip chain"
        );
    }
    let mut blocks = Vec::with_capacity(data.len());
    for level in 0..levels {
        let size = astc_level_bytes((width >> level).max(1), (height >> level).max(1));
        ensure!(word(&mut data)? == size, "invalid ASTC mip length");
        let (mip, rest) = data
            .split_at_checked(size as usize)
            .context("truncated ASTC mip data")?;
        blocks.extend_from_slice(mip);
        data = rest;
    }
    ensure!(data.is_empty(), "unexpected trailing ASTC data");
    Ok(blocks)
}

pub(crate) fn astc_level_bytes(width: u32, height: u32) -> u32 {
    width.div_ceil(4) * height.div_ceil(4) * 16
}
#[derive(Deserialize)]
struct Space {
    handedness: String,
    up: String,
    front: String,
    right: String,
    yaw_offset_radians: f32,
    ignore_view_translation: bool,
    lock_to_view_rotation: bool,
    stereo_depth: String,
}

pub struct Environment {
    pub id: String,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub(crate) astc: Option<AstcAsset>,
    pub yaw: f32,
}

pub fn verify_aether(root: &Path, preset: &str, panorama: Option<&Environment>) -> Result<()> {
    use ag_xrui_schema::theme::{PackagedSkyField, PackagedTheme};
    let dir = root.join(preset);
    let theme: PackagedTheme = serde_json::from_slice(&fs::read(dir.join("theme.json"))?)?;
    ensure!(theme.id.as_str().strip_prefix("aether.") == Some(preset), "Aether identity mismatch");
    match (&theme.sky_field, panorama) {
        (PackagedSkyField::Equirectangular(texture), Some(env)) => ensure!(
            env.id == preset && texture.sha256 == env.sha256 && texture.width == env.width
                && texture.height == env.height, "Aether panorama differs from the environment manifest"),
        (PackagedSkyField::Passthrough, None) if preset == "lingtou" => (),
        _ => anyhow::bail!("unexpected Aether sky field"),
    }
    ensure!(theme.cover.file == "cover.png" && format!("{:x}", Sha256::digest(fs::read(dir.join("cover.png"))?)) == theme.cover.sha256,
            "Aether cover checksum mismatch");
    Ok(())
}

impl Environment {
    pub fn load(path: &Path) -> Result<Self> {
        let m: Manifest = serde_json::from_slice(
            &fs::read(path)
                .with_context(|| format!("read environment manifest {}", path.display()))?,
        )?;
        ensure!(
            m.schema == "org.openkylin.xr.environment" && m.schema_version == 1,
            "unsupported environment schema"
        );
        let t = m.texture;
        ensure!(
            m.kind == "infinite_panorama"
                && t.projection == "equirectangular"
                && t.colour_space == "srgb"
                && t.uv_origin == "top_left"
                && t.front_uv == [0.5, 0.5]
                && t.right_uv == [0.75, 0.5]
                && t.sampler_u == "repeat"
                && t.sampler_v == "clamp_to_edge",
            "unsupported panorama projection or colour space"
        );
        let s = m.space;
        ensure!(
            s.handedness == "right"
                && s.up == "+Y"
                && s.front == "-Z"
                && s.right == "+X"
                && s.ignore_view_translation
                && !s.lock_to_view_rotation
                && s.stereo_depth == "infinite"
                && s.yaw_offset_radians.is_finite(),
            "unsupported environment space"
        );
        ensure!(
            Path::new(&t.file)
                .components()
                .all(|x| matches!(x, Component::Normal(_))),
            "texture must be relative to the manifest"
        );
        let texture_path = path.parent().context("manifest parent")?.join(&t.file);
        let bytes = fs::read(&texture_path)
            .with_context(|| format!("read panorama {}", texture_path.display()))?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == t.sha256,
            "panorama SHA-256 mismatch for {}",
            texture_path.display()
        );
        ensure!(
            t.width > 0
                && t.width <= 16384
                && t.height > 0
                && t.height <= 8192
                && t.width == 2 * t.height,
            "invalid panorama dimensions"
        );
        let mut decoder = png::Decoder::new(BufReader::new(Cursor::new(bytes)));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        ensure!(
            reader.info().width == t.width && reader.info().height == t.height,
            "PNG and manifest dimensions disagree"
        );
        let mut decoded = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut decoded)?;
        let data = &decoded[..info.buffer_size()];
        let rgba = match info.color_type {
            png::ColorType::Rgba => data.to_vec(),
            png::ColorType::Rgb => data
                .chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
            _ => anyhow::bail!("environment PNG must be RGB or RGBA"),
        };
        let mut astc = t.astc_4x4;
        if let Some(asset) = &mut astc {
            ensure!(
                asset.file.components().count() == 1
                    && matches!(asset.file.components().next(), Some(Component::Normal(_)))
                    && asset
                        .rgb_min
                        .iter()
                        .zip(asset.rgb_max)
                        .all(|(lo, hi)| *lo <= hi),
                "invalid ASTC asset descriptor"
            );
            asset.file = texture_path.with_file_name(&asset.file);
        }
        Ok(Self {
            astc,
            id: m.id,
            sha256: t.sha256,
            width: t.width,
            height: t.height,
            rgba,
            yaw: s.yaw_offset_radians,
        })
    }

    /// The min and max of each RGB channel bound every linear-filtered sample.
    pub fn linear_envelope(&self) -> [[f32; 3]; 2] {
        // Both the PNG fallback and the decoded compressed mip chain must
        // satisfy the material's contrast contract.
        let mut extrema = self
            .astc
            .as_ref()
            .map_or([[u8::MAX; 3], [u8::MIN; 3]], |asset| {
                [asset.rgb_min, asset.rgb_max]
            });
        for pixel in self.rgba.chunks_exact(4) {
            for (index, value) in pixel[..3].iter().copied().enumerate() {
                extrema[0][index] = extrema[0][index].min(value);
                extrema[1][index] = extrema[1][index].max(value);
            }
        }
        extrema.map(|rgb| {
            rgb.map(|value| {
                let code = f32::from(value) / 255.;
                if code <= 0.04045 {
                    code / 12.92
                } else {
                    ((code + 0.055) / 1.055).powf(2.4)
                }
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ktx_mips_copy_complete_compressed_blocks_at_every_size() {
        let mut ktx = b"\xabKTX 11\xbb\r\n\x1a\n".to_vec();
        for word in [0x04030201u32, 0, 1, 0, 0x93D0, 0x1908, 8, 4, 0, 0, 1, 4, 0] {
            ktx.extend_from_slice(&word.to_le_bytes());
        }
        let mut expected = Vec::new();
        for (level, size) in [32u32, 16, 16, 16].into_iter().enumerate() {
            ktx.extend_from_slice(&size.to_le_bytes());
            let data = vec![level as u8; size as usize];
            ktx.extend_from_slice(&data);
            expected.extend_from_slice(&data);
        }
        assert_eq!(unpack_astc_mips(&ktx, 8, 4).unwrap(), expected);
        assert!(unpack_astc_mips(&ktx, 4, 2).is_err());
        assert!(unpack_astc_mips(&ktx[..ktx.len() - 1], 8, 4).is_err());
        ktx[28] = 0; // A linear ASTC format must never enter the sRGB sampler.
        assert!(unpack_astc_mips(&ktx, 8, 4).is_err());
    }
}
