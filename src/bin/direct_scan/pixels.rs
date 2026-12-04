// SPDX-License-Identifier: GPL-3.0-or-later
use super::*;

pub(super) struct Pixels {
    id: String,
    width: u32,
    height: u32,
    bytes: Option<PixelUpdate>,
    damage: Option<Vec<[u32; 4]>>,
}
enum PixelUpdate {
    Owned(Arc<Vec<u8>>),
    Surface(Vec<u8>),
}

impl Pixels {
    pub(super) fn changed(&self) -> bool {
        self.bytes.is_some()
    }
    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn snapshot(panel: &Panel, previous: Option<&Panel>) -> Self {
        let previous = previous.filter(|p| (p.width, p.height) == (panel.width, panel.height));
        let same = previous.is_some_and(|p| Arc::ptr_eq(&p.bgra, &panel.bgra));
        let full = [0, 0, panel.width, panel.height];
        let mut damage = panel.damage.clone();
        let bytes = if same {
            None
        } else {
            Some(match &*panel.bgra {
                PanelPixels::Owned(bytes) => PixelUpdate::Owned(Arc::clone(bytes)),
                PanelPixels::Surface(surface) => {
                    if damage.as_deref() == Some(std::slice::from_ref(&full))
                        || !previous.is_some_and(|p| matches!(&*p.bgra, PanelPixels::Surface(_)))
                    {
                        damage = None;
                    }
                    let rects = damage.as_deref().unwrap_or(std::slice::from_ref(&full));
                    let size = rects
                        .iter()
                        .map(|[l, t, r, b]| ((r - l) * (b - t) * 4) as usize)
                        .sum();
                    let mut packed = Vec::with_capacity(size);
                    let pixels = surface.borrow();
                    for &[l, t, r, b] in rects {
                        if l == 0 && r == panel.width {
                            packed.extend_from_slice(
                                &pixels[(t * r * 4) as usize..(b * r * 4) as usize],
                            );
                            continue;
                        }
                        for y in t..b {
                            let i = ((y * panel.width + l) * 4) as usize;
                            packed.extend_from_slice(&pixels[i..i + ((r - l) * 4) as usize]);
                        }
                    }
                    PixelUpdate::Surface(packed)
                }
            })
        };
        Self {
            id: panel.id.clone(),
            width: panel.width,
            height: panel.height,
            bytes,
            damage,
        }
    }

    pub(super) fn apply(self, previous: Option<Arc<PanelPixels>>) -> Result<Panel> {
        let pixels = match self.bytes {
            None => previous.context("missing unchanged scan panel")?,
            Some(PixelUpdate::Owned(bytes)) => Arc::new(PanelPixels::Owned(bytes)),
            Some(PixelUpdate::Surface(packed)) => {
                let backing = if let Some(rects) = &self.damage {
                    let previous = previous.context("missing scan surface for damage")?;
                    let PanelPixels::Surface(backing) = &*previous else {
                        anyhow::bail!("scan damage requires an initialized surface");
                    };
                    let mut pixels = backing.borrow_mut();
                    let mut rows = packed.as_slice();
                    for &[l, t, r, b] in rects {
                        let len = ((r - l) * 4) as usize;
                        for y in t..b {
                            let i = ((y * self.width + l) * 4) as usize;
                            let (row, tail) = rows.split_at(len);
                            pixels[i..i + len].copy_from_slice(row);
                            rows = tail;
                        }
                    }
                    drop(pixels);
                    Rc::clone(backing)
                } else {
                    Rc::new(std::cell::RefCell::new(packed))
                };
                Arc::new(PanelPixels::Surface(backing))
            }
        };
        Ok(Panel {
            id: self.id,
            width: self.width,
            height: self.height,
            bgra: pixels,
            damage: self.damage,
        })
    }
}

#[cfg(test)]
mod pixel_tests {
    use super::*;

    #[test]
    fn immutable_bytes_are_shared_and_shm_snapshots_are_independent() -> Result<()> {
        let mut panel = Panel {
            id: "client".into(),
            width: 6,
            height: 4,
            bgra: Arc::new(PanelPixels::owned(vec![23; 96])),
            damage: None,
        };
        let first = Pixels::snapshot(&panel, None).apply(None)?;
        let (PanelPixels::Owned(a), PanelPixels::Owned(b)) = (&*panel.bgra, &*first.bgra) else {
            panic!()
        };
        assert!(Arc::ptr_eq(a, b));
        let backing = Rc::new(std::cell::RefCell::new(vec![1; 96]));
        panel.bgra = Arc::new(PanelPixels::Surface(Rc::clone(&backing)));
        let scan = Pixels::snapshot(&panel, None).apply(None)?;
        let old = panel.clone();
        panel.bgra = Arc::new(PanelPixels::Surface(Rc::clone(&backing)));
        panel.damage = Some(vec![[0, 0, 1, 2], [4, 3, 6, 4]]);
        for i in [0, 24, 88, 92] {
            backing.borrow_mut()[i..i + 4].fill(91);
        }
        let update = Pixels::snapshot(&panel, Some(&old));
        assert!(matches!(&update.bytes, Some(PixelUpdate::Surface(bytes)) if bytes.len()==16));
        backing.borrow_mut()[24] = 35;
        let patched = update.apply(Some(scan.bgra))?;
        assert_eq!(patched.bgra.read()[24], 91);
        assert_eq!(patched.bgra.read()[28], 1);
        assert_eq!(patched.bgra.read()[95], 91);
        assert!(Pixels::snapshot(&panel, Some(&panel)).bytes.is_none());
        Ok(())
    }
}
