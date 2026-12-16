// SPDX-License-Identifier: GPL-3.0-or-later
//! Bound the scene producer's share of the display queue. The GPU query
//! covers both the submitted strip and scan. Only compare completed scans of
//! the corresponding kind, and keep the producer geometry fixed within a job.
pub(super) const CELLS: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct Strip {
    pub start: u32,
    pub end: u32,
    pub extent: u32,
}

#[derive(Default)]
pub(super) struct BandBudget {
    submissions: [Option<(i64, Option<Strip>)>; 8],
    densities: [i64; CELLS],
    projected_work: [i64; CELLS],
    last_completion: Option<i64>,
    warp_ns: i64,
}

impl BandBudget {
    pub fn submitted(&mut self, frame: i64, strip: Option<Strip>) {
        let index = frame.rem_euclid(self.submissions.len() as i64) as usize;
        self.submissions[index] = Some((frame, strip));
    }

    pub fn completed(&mut self, frame: i64, gpu_ns: i64) {
        if gpu_ns <= 0 || self.last_completion.is_some_and(|seen| frame <= seen) {
            return;
        }
        self.last_completion = Some(frame);
        let index = frame.rem_euclid(self.submissions.len() as i64) as usize;
        let Some((tag, strip)) = self.submissions[index] else {
            return;
        };
        if tag != frame {
            return;
        }
        if let Some(strip) = strip {
            self.observe_strip(strip, gpu_ns - self.warp_ns);
        } else {
            self.warp_ns = (self.warp_ns * 3 + gpu_ns) / 4;
        }
    }

    pub fn measured(&mut self, strip: Strip, producer: i64, warp: i64) {
        self.observe_strip(strip, producer);
        self.warp_ns = (self.warp_ns * 3 + warp) / 4;
    }

    fn observe_strip(&mut self, strip: Strip, producer_ns: i64) {
        let width = i64::from(strip.end - strip.start);
        let sample = producer_ns.max(1).saturating_mul(i64::from(strip.extent)) / width;
        let first = strip.start as usize * CELLS / strip.extent as usize;
        let last = ((strip.end - 1) as usize * CELLS / strip.extent as usize).min(CELLS - 1);
        for density in &mut self.densities[first..=last] {
            *density = if *density == 0 {
                sample
            } else {
                (*density * 3 + sample) / 4
            };
        }
    }

    /// Move the measured density with the new immutable scene. Otherwise
    /// a strip that used to contain only sky can suddenly cover three windows.
    pub fn observe_scene(&mut self, work: [i64; CELLS], native_ns: i64) {
        let total = work.iter().sum::<i64>().max(1);
        for (i, next) in work.into_iter().enumerate() {
            let previous = self.projected_work[i];
            self.densities[i] = if previous > 0 && self.densities[i] > 0 {
                self.densities[i].saturating_mul(next) / previous
            } else {
                native_ns.max(1).saturating_mul(next) / total * CELLS as i64
            }
            .clamp(1, 2_000_000_000);
            self.projected_work[i] = next;
        }
    }

    /// Equalize the measured producer work, keeping integer strips disjoint
    /// and completely covering the calibrated panel, including both ends.
    pub fn boundaries(&self, count: u32, extent: u32, ffr: bool) -> Vec<u32> {
        // The Direct density map uses full, half and quarter resolution.
        // A cut inside a coarse fragment can carry colour across the lens
        // margin when adjacent strips are rendered on separate scans.
        let step = if ffr { 4 } else { 1 };
        let cells = extent.div_ceil(step);
        let count = count.min(cells);
        let fallback = self
            .densities
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .min()
            .unwrap_or(1);
        let weights = self.densities.map(|d| if d == 0 { fallback } else { d });
        let total: i64 = weights.iter().sum();
        let mut edges = vec![0];
        let (mut cell, mut prefix) = (0, 0);
        for band in 1..count {
            let target = total as f64 * f64::from(band) / f64::from(count);
            while cell + 1 < CELLS && ((prefix + weights[cell]) as f64) < target {
                prefix += weights[cell];
                cell += 1;
            }
            let pos = cell as f64 + (target - prefix as f64) / weights[cell] as f64;
            let edge = (f64::from(extent) * pos / (CELLS as f64 * f64::from(step))).round() as u32;
            let next = edges[edges.len() - 1] / step + 1;
            edges.push(edge.clamp(next, cells - (count - band)) * step);
        }
        edges.push(extent);
        edges
    }

    pub fn band_count(&self, period: i64, native_ns: i64, external: bool) -> u32 {
        let period = period.max(1);
        let warp = if self.warp_ns > 0 {
            self.warp_ns
        } else {
            period / 3
        };
        let available = (period * 3 / 4 - warp).max(period / 5).max(1);
        // Densities are normalized to a full panel. Integrate across space:
        // applying the most expensive central strip to both empty edges
        // lengthens two successive history generations during a fast turn.
        let estimate = self
            .densities
            .iter()
            .map(|&sample| if sample == 0 { native_ns } else { sample })
            .sum::<i64>()
            / CELLS as i64;
        let estimate = if external {
            // External submissions can burst independently of the desktop.
            estimate.max(self.densities.iter().copied().max().unwrap_or(0))
        } else {
            estimate
        };
        let count = (estimate + available - 1) / available;
        if external {
            count.clamp(14, (240_000_000 / period).clamp(14, 48)) as u32
        } else {
            // Two overlapping generations and one retirement slot fit the
            // 45-degree envelope at 150 deg/s.
            count.clamp(2, ((300_000_000 / period - 1) / 2).clamp(2, 24)) as u32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_work_tracks_only_its_completed_strip() {
        let mut budget = BandBudget::default();
        let period = 11_111_111;
        for frame in 1..33 {
            budget.submitted(frame, None);
            budget.completed(frame, 4_000_000);
        }
        assert_eq!(budget.band_count(period, 40_000_000, true), 14);
        let desktop = budget.band_count(period, 40_000_000, false);
        assert!((5..=12).contains(&desktop));
        budget.submitted(
            33,
            Some(Strip {
                start: 160,
                end: 176,
                extent: 256,
            }),
        );
        budget.completed(33, 16_000_000);
        let busy = budget.band_count(period, 40_000_000, true);
        assert_eq!(busy, 21);
        budget.completed(33, 1);
        budget.completed(2, 100_000_000);
        assert_eq!(budget.band_count(period, 40_000_000, true), busy);
        let edges = budget.boundaries(busy, 1920, false);
        assert_eq!(edges.first(), Some(&0));
        assert_eq!(edges.last(), Some(&1920));
        assert!(edges.windows(2).all(|a| a[0] < a[1]));
        budget.densities.fill(40_000_000);
        budget.densities[12..20].fill(400_000_000);
        let hot = budget.boundaries(busy, 1920, true);
        let mid = (busy / 2) as usize;
        assert!(hot[mid + 1] - hot[mid] < hot[1] - hot[0]);
        assert!(hot.iter().all(|edge| edge % 4 == 0));
    }

    #[test]
    fn foveated_bands_never_split_a_coarse_fragment() {
        let budget = BandBudget::default();
        // The last fragment can end at an unaligned physical edge.
        assert_eq!(budget.boundaries(8, 11, true), [0, 4, 8, 11]);
        assert_eq!(budget.boundaries(2, 2414, false), [0, 1207, 2414]);
        assert_eq!(budget.boundaries(2, 2414, true), [0, 1208, 2414]);
        for count in 2..=48 {
            let edges = budget.boundaries(count, 1920, true);
            assert_eq!(edges.len(), count as usize + 1);
            assert_eq!(edges.first(), Some(&0));
            assert_eq!(edges.last(), Some(&1920));
            assert!(edges.windows(2).all(|w| w[0] % 4 == 0 && w[0] < w[1]));
        }
    }
}
