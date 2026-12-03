// SPDX-License-Identifier: GPL-3.0-or-later

/// A released button arms a single long press. Time comes from the input
/// producer, so repeated reads of one packet cannot advance the hold.
#[derive(Default, Clone, Copy)]
pub struct HomeHold {
    armed: bool,
    since: Option<u64>,
    last: Option<u64>,
}

impl HomeHold {
    pub fn short_release(&self, sample: Option<(u64, bool)>, max_gap_ns: u64) -> bool {
        let (Some(start), Some(last), Some((at, false))) = (self.since, self.last, sample) else { return false };
        at >= last && at - last < max_gap_ns && at - start < 500_000_000
    }

    pub fn held(&self) -> bool {
        self.since.is_some()
    }

    pub fn sample(&mut self, sample: Option<(u64, bool)>, max_gap_ns: u64) -> bool {
        let Some((at, down)) = sample else {
            *self = Self::default();
            return false;
        };
        if self
            .last
            .is_some_and(|last| at < last || at - last >= max_gap_ns)
        {
            *self = Self::default();
        }
        self.last = Some(at);
        if !down {
            self.armed = true;
            self.since = None;
            return false;
        }
        if !self.armed {
            return false;
        }
        let start = *self.since.get_or_insert(at);
        if at - start < 1_000_000_000 {
            return false;
        }
        self.armed = false;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::HomeHold;
    const GAP: u64 = 100_000_000;

    #[test]
    fn fresh_release_then_one_second_of_observations_fires_once() {
        let mut h = HomeHold::default();
        for tick in 0..25 {
            assert!(!h.sample(Some((tick * GAP / 2, true)), GAP));
        }
        assert!(!h.sample(Some((25 * GAP / 2, false)), GAP));
        for tick in 26..55 {
            assert_eq!(h.sample(Some((tick * GAP / 2, true)), GAP), tick == 46);
        }
        assert!(!h.sample(None, GAP));
        assert!(!h.sample(Some((56 * GAP / 2, true)), GAP));
    }

    #[test]
    fn stale_held_packets_and_short_taps_cannot_reset_the_view() {
        let mut h = HomeHold::default();
        for tick in 0..10 {
            assert!(!h.sample(Some((tick * GAP / 2, tick % 2 == 1)), GAP));
        }
        for _ in 0..200 {
            assert!(!h.sample(Some((9 * GAP / 2, true)), GAP));
        }
        for tick in 40..65 {
            assert!(!h.sample(Some((tick * GAP / 2, true)), GAP));
        }
    }
}
