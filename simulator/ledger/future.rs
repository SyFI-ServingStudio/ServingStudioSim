//! What the decoding requests of a rank will hold until the last one leaves.

use crate::kv_accounting::KvAccounting;

/// One decoding request, on the rank's count of decode steps.
#[derive(Clone, Copy, Debug)]
struct Stay {
    /// The step that emits its last token.
    leaves: u64,
    /// Its context tokens minus the step count; the same at every step.
    offset: i64,
    /// Units everyone still there holds at that step.
    total: u64,
}

impl Stay {
    fn held_at(&self, step: u64, accounting: &KvAccounting) -> u64 {
        let context = self.offset + step as i64;
        accounting.held_while_running(context as u64, 1)
    }
}

/// The decoding requests, if each emits all its output and leaves. Nobody
/// shrinks, so what they hold together only turns down when one leaves: the
/// totals at those moments contain the peak.
#[derive(Clone, Debug, Default)]
pub(crate) struct Future {
    step: u64,
    /// The first to leave last.
    stays: Vec<Stay>,
    peak: u64,
}

impl Future {
    /// The largest total at a moment when one leaves.
    pub(crate) fn peak(&self) -> u64 {
        self.peak
    }

    pub(crate) fn join(&mut self, context: u32, output_left: u32, accounting: &KvAccounting) {
        let mut new = self.stay(context, output_left);
        if output_left == 0 {
            return;
        }
        new.total = new.held_at(new.leaves, accounting);
        for stay in &mut self.stays {
            if stay.leaves >= new.leaves {
                new.total += stay.held_at(new.leaves, accounting);
            }
            if stay.leaves <= new.leaves {
                stay.total += new.held_at(stay.leaves, accounting);
            }
        }
        let place = self.stays.partition_point(|stay| stay.leaves > new.leaves);
        self.stays.insert(place, new);
        self.find_peak();
    }

    /// One gives up before its last token.
    pub(crate) fn drop_out(&mut self, context: u32, output_left: u32, accounting: &KvAccounting) {
        let gone = self.stay(context, output_left);
        let same = |stay: &Stay| (stay.leaves, stay.offset) == (gone.leaves, gone.offset);
        let place = self.stays.iter().position(same).expect("it decodes");
        self.stays.remove(place);
        for stay in &mut self.stays[place..] {
            stay.total -= gone.held_at(stay.leaves, accounting);
        }
        // Those that leave at the same step may lie on both sides.
        for stay in self.stays[..place].iter_mut().rev() {
            if stay.leaves > gone.leaves {
                break;
            }
            stay.total -= gone.held_at(stay.leaves, accounting);
        }
        self.find_peak();
    }

    /// Everyone emitted a token; who emitted the last one leaves.
    pub(crate) fn advance(&mut self) {
        self.step += 1;
        let before = self.stays.len();
        while self.stays.last().is_some_and(|s| s.leaves <= self.step) {
            self.stays.pop();
        }
        if self.stays.len() < before {
            self.find_peak();
        }
    }

    fn stay(&self, context: u32, output_left: u32) -> Stay {
        Stay {
            leaves: self.step + u64::from(output_left),
            offset: i64::from(context) - self.step as i64,
            total: 0,
        }
    }

    fn find_peak(&mut self) {
        self.peak = self.stays.iter().map(|stay| stay.total).max().unwrap_or(0);
    }
}

#[cfg(test)]
mod tests {
    use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision};

    use super::*;
    use crate::kv_accounting::KvAccountingOptions;

    #[test]
    fn the_peak_is_the_largest_total_of_any_later_step() {
        let bytes = KvPrecision::FP8_E4M3;
        let plain = KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 3, bytes.clone()));
        let blocks = plain
            .clone()
            .with_part(KvCachePart::sliding_window("window", 7, 40, bytes))
            .with_engine(EngineOverhead {
                block_tokens: Some(64),
                fixed_device_bytes: 0,
            });
        let mut seed = 1_u64;
        let mut below = |limit: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % limit
        };
        for layout in [plain, blocks] {
            let options = KvAccountingOptions::default();
            let accounting = KvAccounting::resolve(&layout, options, 1 << 30).unwrap();
            let mut future = Future::default();
            // Context and output left.
            let mut there: Vec<(u32, u32)> = Vec::new();
            for _ in 0..3_000 {
                match below(4) {
                    0 | 1 => {
                        let new = (1 + below(500) as u32, below(60) as u32);
                        future.join(new.0, new.1, &accounting);
                        there.extend((new.1 > 0).then_some(new));
                    }
                    2 if !there.is_empty() => {
                        let gone = there.swap_remove(below(there.len()));
                        future.drop_out(gone.0, gone.1, &accounting);
                    }
                    _ => {
                        future.advance();
                        there = (there.iter().filter(|r| r.1 > 1))
                            .map(|r| (r.0 + 1, r.1 - 1))
                            .collect();
                    }
                }
                let total = |steps: u32| {
                    let left = there.iter().filter(|r| r.1 >= steps);
                    left.map(|r| accounting.held_while_running(u64::from(r.0 + steps), 1))
                        .sum::<u64>()
                };
                assert_eq!(future.peak(), (1..=60).map(total).max().unwrap());
            }
        }
    }
}
