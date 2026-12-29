use ledger::kv_accounting::KvAccounting;
use ledger::{Rank, RankView, Reserve};

/// SGLang's rule: a new request sets aside its prompt and a bounded part of
/// its output, and the running ones are expected to grow by a share of theirs.
/// The share falls while decoding goes well and is measured anew after a
/// retraction.
#[derive(Clone, Debug)]
pub struct BoundedFuture {
    /// Output tokens counted per request at most.
    pub max_future_tokens: u32,
    pub first_share: f64,
    pub least_share: f64,
    /// Decode steps from the first share down to the least.
    pub decay_steps: u32,
    /// Tokens per request added to what was emitted, after a retraction.
    pub retract_tokens: u32,
    /// The current share of each rank.
    share: Vec<f64>,
}

impl BoundedFuture {
    pub fn new(
        ranks: usize,
        max_future_tokens: u32,
        first_share: f64,
        least_share: f64,
        decay_steps: u32,
        retract_tokens: u32,
    ) -> Self {
        Self {
            max_future_tokens,
            first_share,
            least_share,
            decay_steps,
            retract_tokens,
            share: vec![first_share; ranks],
        }
    }

    /// The share after what this step has done on `rank` so far.
    fn share_after(&self, rank: &RankView) -> f64 {
        let share = self.share[rank.index()];
        if rank.retracted() > 0 {
            let (mut emitted, mut targets) = (0, 0);
            for request in rank.running() {
                emitted += u64::from(request.emitted) + u64::from(self.retract_tokens);
                targets += u64::from(request.emitted) + u64::from(request.output_left);
            }
            (emitted as f64 / (targets + 1) as f64).min(1.0)
        } else if rank.decode_rows() > 0 {
            let decay = (self.first_share - self.least_share) / f64::from(self.decay_steps);
            (share - decay).max(self.least_share)
        } else if rank.is_empty() {
            self.first_share
        } else {
            share
        }
    }
}

impl Reserve for BoundedFuture {
    fn start_units(&self, accounting: &KvAccounting, prompt_end: u32, output_left: u32) -> u64 {
        let future = output_left.min(self.max_future_tokens) + 1;
        accounting.footprint(u64::from(prompt_end), u64::from(future))
    }

    fn kept_for_running(&self, _rank: &RankView) -> u64 {
        0
    }

    fn may_start(&self, rank: &RankView, units: u64) -> bool {
        let share = self.share_after(rank);
        let expected: f64 = rank
            .running()
            .map(|request| {
                let tokens = request.output_left.min(self.max_future_tokens);
                let units = rank
                    .accounting()
                    .growth_over(u64::from(request.context), u64::from(tokens));
                units as f64 * share
            })
            .sum();
        let held = rank.resident_units() + rank.promised_units() + units;
        // Strict, as SGLang's `rem_total_tokens` test is.
        held as f64 + expected.max(rank.growth_units() as f64) < rank.capacity_units() as f64
    }

    fn decided(&mut self, index: Rank, rank: &RankView) {
        self.share[index] = self.share_after(rank);
    }
}
