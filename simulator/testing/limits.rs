//! What one step of a deployment can hold, so that golden batches are steps its worker can form.

use contract::{ArchGroupInput, SpeculativeUnifiedModel};

use crate::test_support::group;

/// The limits of one attention-DP rank's share of a step, as the worker's admission applies them. `None` does not limit.
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub max_batch_tokens: Option<u32>,
    pub max_requests: Option<u32>,
    /// Prompt and output of the longest request.
    pub max_model_len: u32,
    /// The rows a decode runs.
    pub rows_per_decode: u32,
    /// The rows of the budget the drafter takes for every request.
    pub drafting_slots: u32,
}

impl StepLimits {
    /// Of a model that verifies `draft_tokens` drafted tokens, on a worker with this budget and request cap.
    pub fn speculative(model: &dyn SpeculativeUnifiedModel, draft_tokens: u32, max_batch_tokens: Option<u32>, max_requests: Option<u32>) -> Self {
        Self {
            max_batch_tokens,
            max_requests,
            max_model_len: model.max_model_len(),
            rows_per_decode: draft_tokens + 1,
            drafting_slots: model.drafting_slots_per_request(),
        }
    }

    /// As much of a rank's work as fits. Decodes come first, as in the worker; the prompt chunks share the tokens they leave, in proportion.
    pub fn fit(&self, wanted: &ArchGroupInput) -> ArchGroupInput {
        let (budget, requests) = (self.max_batch_tokens.unwrap_or(u32::MAX), self.max_requests.unwrap_or(u32::MAX));
        let decode_cost = self.rows_per_decode + self.drafting_slots;
        let decodes = wanted.decode_tokens.min(requests).min(budget / decode_cost);
        let chunks = wanted.prefill_chunk_pairs.iter().take((requests - decodes) as usize);
        let left = (budget - decodes * decode_cost).saturating_sub(chunks.len() as u32 * self.drafting_slots);
        let tokens: u32 = chunks.clone().map(|&(_, tokens)| tokens).sum();
        let share = |chunk: u32| if tokens <= left { chunk } else { (u64::from(chunk) * u64::from(left) / u64::from(tokens)) as u32 };
        let chunks: Vec<_> = chunks.map(|&(prefix, chunk)| (prefix.min(self.max_model_len / 2), chunk)).map(|(prefix, chunk)| (prefix, share(chunk).min(self.max_model_len - 1 - prefix))).filter(|&(_, chunk)| chunk > 0).collect();
        let contexts: Vec<_> = wanted.decode_kv_lens[..decodes as usize].iter().map(|&context| context.min(self.max_model_len - 1)).collect();
        group(&chunks, &contexts)
    }

    /// The limit a rank's work exceeds, if any.
    pub fn exceeded(&self, work: &ArchGroupInput) -> Option<String> {
        let requests = work.request_count();
        let tokens = work.prefill_tokens + work.decode_tokens * self.rows_per_decode + requests * self.drafting_slots;
        let context = work.prefill_chunk_pairs.iter().map(|&(prefix, chunk)| prefix + chunk).chain(work.decode_kv_lens.iter().copied()).max().unwrap_or(0);
        let over = |name: &str, what: &str, value: u32, limit: Option<u32>| {
            limit.filter(|&limit| value > limit).map(|limit| format!("{value} {what}, over {name} {limit}"))
        };
        over("max_batch_tokens", "tokens", tokens, self.max_batch_tokens)
            .or_else(|| over("max_requests", "requests", requests, self.max_requests))
            // A request needs room for one more token.
            .or_else(|| over("max_model_len", "tokens of context and one more", context + 1, Some(self.max_model_len)))
    }

    /// A golden batch is a step the deployment can run.
    pub fn assert_admit(&self, batch: &str, ranks: &[ArchGroupInput]) {
        for (rank, work) in ranks.iter().enumerate() {
            if let Some(exceeded) = self.exceeded(work) {
                panic!("batch {batch}, rank {rank}: {exceeded}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: StepLimits = StepLimits { max_batch_tokens: Some(128), max_requests: Some(10), max_model_len: 8192, rows_per_decode: 8, drafting_slots: 1 };

    fn assert_same(left: &ArchGroupInput, right: &ArchGroupInput) {
        assert_eq!(format!("{left:?}"), format!("{right:?}"));
    }

    #[test]
    fn work_within_the_limits_stays_as_it_is() {
        let work = group(&[(4000, 60), (0, 20)], &[100, 8191]);
        assert_same(&LIMITS.fit(&work), &work);
        assert_eq!(LIMITS.exceeded(&work), None);
        let unlimited = StepLimits { max_batch_tokens: None, max_requests: None, ..LIMITS };
        let large = group(&[(3000, 5000)], &[5000; 1000]);
        assert_same(&unlimited.fit(&large), &large);
    }

    /// Two decodes leave 128 - 2 x 9 - 2 slots = 108 tokens to the chunks.
    #[test]
    fn decodes_come_first_and_chunks_share_the_rest() {
        assert_same(&LIMITS.fit(&group(&[(3000, 700), (0, 300)], &[50, 60])), &group(&[(3000, 75), (0, 32)], &[50, 60]));
        assert_same(&LIMITS.fit(&group(&[(0, 700)], &[50; 100])), &group(&[], &[50; 10]));
        let one = StepLimits { max_requests: Some(1), ..LIMITS };
        assert_same(&one.fit(&group(&[(0, 700), (0, 300)], &[])), &group(&[(0, 127)], &[]));
        for work in [group(&[(7000, 700), (0, 300)], &[9000; 6]), group(&[(0, 1), (0, 9000)], &[1; 9]), group(&[(0, 5); 40], &[])] {
            assert_eq!(LIMITS.exceeded(&LIMITS.fit(&work)), None, "{work:?}");
        }
    }

    #[test]
    fn a_chunk_stops_at_the_longest_context() {
        let short = StepLimits { max_batch_tokens: None, max_model_len: 512, ..LIMITS };
        assert_same(&short.fit(&group(&[(0, 1500), (3000, 500)], &[900])), &group(&[(0, 511), (256, 255)], &[511]));
    }

    #[test]
    fn work_past_a_limit_names_it() {
        for (work, message) in [
            (group(&[(0, 128)], &[]), "129 tokens, over max_batch_tokens 128"),
            (group(&[(0, 1); 11], &[]), "11 requests, over max_requests 10"),
            (group(&[], &[8192]), "8193 tokens of context and one more, over max_model_len 8192"),
        ] {
            let exceeded = LIMITS.exceeded(&work).unwrap();
            assert_eq!(exceeded, message);
        }
    }

    #[test]
    #[should_panic(expected = "batch large, rank 1: 201 tokens, over max_batch_tokens 128")]
    fn a_batch_past_a_limit_fails() {
        LIMITS.assert_admit("large", &[group(&[], &[5]), group(&[(0, 200)], &[])]);
    }
}
