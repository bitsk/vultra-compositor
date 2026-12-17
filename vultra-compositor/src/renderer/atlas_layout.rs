// SPDX-License-Identifier: GPL-3.0-or-later
use std::cmp::Reverse;

type Extent = (u32, u32);
type Layout = (Extent, Vec<(u32, u32)>);

/// Sizes include both filter gutters and mip alignment. Sorting the packing
/// indices leaves panel IDs, input order and translucent draw order intact.
pub(super) fn pack(sizes: &[Extent], limit: u32, existing: Option<Extent>) -> Option<Layout> {
    let mut order: Vec<_> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| Reverse((sizes[i].1, sizes[i].0)));
    let widest = sizes.iter().map(|s| s.0).max().unwrap_or(32);
    if widest > limit {
        return None;
    }
    let place = |width, height_limit| {
        let (mut x, mut y, mut row) = (0, 0, 0);
        let mut positions = vec![(0, 0); sizes.len()];
        for &i in &order {
            let (w, h) = sizes[i];
            if w > width {
                return None;
            }
            if w > width - x {
                x = 0;
                y += row;
                row = 0;
            }
            if h > height_limit - y {
                return None;
            }
            positions[i] = (x + 16, y + 16);
            x += w;
            row = row.max(h);
        }
        Some(((width, (y + row).max(32)), positions))
    };

    if let Some(extent) = existing
        && let Some((_, positions)) = place(extent.0, extent.1)
    {
        return Some((extent, positions));
    }

    let mut width = widest.max(32);
    let mut best = None;
    loop {
        if let Some(layout) = place(width, limit) {
            let (w, h) = layout.0;
            let cost = (u64::from(w) * u64::from(h), w.max(h));
            if best.as_ref().is_none_or(|(prior, _)| cost < *prior) {
                best = Some((cost, layout));
            }
        }
        if width == limit {
            break;
        }
        width = (width + 1).next_power_of_two().min(limit);
    }
    best.map(|(_, layout)| layout)
}

#[test]
fn workstation_page_packs_320_panels_with_disjoint_mip_gutters() {
    // Alternating tall and short tiles in scene order wastes most of each
    // original shelf. A one-tile-wide strip of these panels exceeds 8192.
    let sizes: Vec<_> = (0..320)
        .map(|i| [(544, 64), (288, 288), (176, 416), (128, 96)][i % 4])
        .collect();
    let (extent, positions) = pack(&sizes, 8192, None).expect("fits workstation GPU");
    assert_eq!(positions.len(), sizes.len());
    assert!(extent.0 <= 8192 && extent.1 <= 8192);
    for (i, (&(x, y), &(w, h))) in positions.iter().zip(&sizes).enumerate() {
        let (l, t) = (x - 16, y - 16);
        assert_eq!((l % 16, t % 16), (0, 0));
        assert!(l + w <= extent.0 && t + h <= extent.1);
        for (&(px, py), &(pw, ph)) in positions[..i].iter().zip(&sizes) {
            assert!(l + w <= px - 16 || px - 16 + pw <= l || t + h <= py - 16 || py - 16 + ph <= t);
        }
    }
    assert_eq!(pack(&sizes, 8192, Some(extent)), Some((extent, positions)));
    assert!(pack(&[(8224, 64)], 16384, None).is_some());
    assert!(pack(&[(8224, 64)], 8192, None).is_none());
}
