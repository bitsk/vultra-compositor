// SPDX-License-Identifier: GPL-3.0-or-later
//! Bound the projection producer's share of the display queue. The GPU query
//! covers both the submitted strip and scan. Only compare completed scans of
//! the corresponding kind, and keep the producer geometry fixed within a job.
const CELLS: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct Strip {
    pub start: u32,
    pub end: u32,
    pub extent: u32,
}

#[derive(Default)]
pub(super) struct ProjectionBudget {
    submissions: [Option<(i64, Option<Strip>)>; 8],
    densities: [i64; CELLS],
    last_completion: Option<i64>,
    warp_ns: i64,
    producer_ns: i64,
}

impl ProjectionBudget {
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
            let width = i64::from(strip.end - strip.start);
            let sample = (gpu_ns - self.warp_ns)
                .max(1)
                .saturating_mul(i64::from(strip.extent))
                / width;
            self.producer_ns = sample.max(self.producer_ns * 31 / 32);
            let first = strip.start as usize * CELLS / strip.extent as usize;
            let last = ((strip.end - 1) as usize * CELLS / strip.extent as usize).min(CELLS - 1);
            for density in &mut self.densities[first..=last] {
                *density = if *density == 0 {
                    sample
                } else {
                    (*density * 3 + sample) / 4
                };
            }
        } else {
            self.warp_ns = (self.warp_ns * 3 + gpu_ns) / 4;
        }
    }

    /// Equalize the measured producer work, keeping integer strips disjoint
    /// and completely covering the calibrated panel, including both ends.
    pub fn boundaries(&self, count: u32, extent: u32) -> Vec<u32> {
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
            let edge = (f64::from(extent) * pos / CELLS as f64).round() as u32;
            edges.push(edge.clamp(edges[edges.len() - 1] + 1, extent - (count - band)));
        }
        edges.push(extent);
        edges
    }

    pub fn band_count(&self, period: i64) -> u32 {
        let period = period.max(1);
        // Leave time for external client submissions and display queue jitter.
        let available = (period * 3 / 4 - self.warp_ns).max(period / 5).max(1);
        let estimate = self.producer_ns.saturating_add(available - 1) / available;
        // The oldest visible source spans production of two generations.
        // Reserve the rest of its 600 ms lifetime for fences and missed scans.
        let limit = (240_000_000 / period).clamp(4, 48);
        estimate.clamp(14.min(limit), limit) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_work_tracks_only_its_completed_strip() {
        let mut budget = ProjectionBudget::default();
        let period = 11_111_111;
        for frame in 1..33 {
            budget.submitted(frame, None);
            budget.completed(frame, 4_000_000);
        }
        assert_eq!(budget.band_count(period), 14);
        budget.submitted(
            33,
            Some(Strip {
                start: 160,
                end: 176,
                extent: 256,
            }),
        );
        budget.completed(33, 16_000_000);
        let busy = budget.band_count(period);
        assert_eq!(busy, 21);
        budget.completed(33, 1);
        budget.completed(2, 100_000_000);
        assert_eq!(budget.band_count(period), busy);
        let edges = budget.boundaries(busy, 1920);
        assert_eq!(edges.first(), Some(&0));
        assert_eq!(edges.last(), Some(&1920));
        assert!(edges.windows(2).all(|a| a[0] < a[1]));
        budget.densities[12..20].fill(10 * budget.producer_ns);
        let hot = budget.boundaries(busy, 1920);
        assert!(hot[11] - hot[10] < hot[1] - hot[0]);
    }
}
