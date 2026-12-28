//! What a PD hand-off moves from a pipeline-parallel prefill to a decode rank.
//!
//! Each pipeline stage caches only its own layers, so a decode rank pulls one
//! slice from every stage ([`GpuCluster::submit_kv_pull`] with
//! `KvSource::Slices`). A slice is the model's own bytes of that stage's
//! layout for the request's context ([`KvCachePart::one_copy_bytes_at`]):
//! every per-token and compressed part up to the context, each sliding window
//! up to its window, and one copy of each per-request state. Engine padding,
//! block rounding and extra state copies are what each side allocates, not
//! what crosses the wire, so neither side's are moved.
//!
//! The sender sizes the pull, not the receiver: the two sides' layouts can
//! differ in what each keeps beside the transferred state. A speculative
//! decode keeps its recurrent state once per verify position and a wider
//! short-conv window, and its drafter's own KV, none of which the prefill
//! computes; the decode allocates all of it in its own footprint (its
//! `KvAccounting`), but only the prefill's one state per layer moves.
//! [`check_handoff_layouts`] states the contract a pairing must meet: every
//! part that grows with the context has the same bytes on both sides (the
//! stages summed), and every per-request state the prefill sends is one the
//! decode keeps.
//!
//! [`GpuCluster::submit_kv_pull`]: crate::worker::GpuCluster::submit_kv_pull
//! [`KvCachePart::one_copy_bytes_at`]: crate::contract::kv_layout::KvCachePart::one_copy_bytes_at

use std::rc::Rc;

use anyhow::{bail, ensure};

use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvGrowth};

/// Each stage's slice of a handed-off context, in stage order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageHandoffBytes {
    stages: Vec<Vec<KvCachePart>>,
}

impl StageHandoffBytes {
    /// From each stage's own cache layout, in stage order.
    pub fn of_stages<'a>(stages: impl IntoIterator<Item = &'a KvCacheLayout>) -> Self {
        Self {
            stages: stages
                .into_iter()
                .map(|layout| layout.parts.clone())
                .collect(),
        }
    }

    pub fn depth(&self) -> usize {
        self.stages.len()
    }

    /// The bytes each stage sends for a context of `context_tokens`.
    pub fn bytes_at(&self, context_tokens: u64) -> Rc<[u64]> {
        self.stages
            .iter()
            .map(|parts| {
                parts
                    .iter()
                    .map(|part| part.one_copy_bytes_at(context_tokens))
                    .sum()
            })
            .collect()
    }

    /// The bytes each stage sends for a context of `context_tokens` of which
    /// the receiver already holds the first `resident_tokens`: each part's
    /// growth past the resident tokens, plus its per-request bytes (a part's
    /// bytes at zero context). With nothing resident, [`Self::bytes_at`].
    /// Exact for per-token parts; a sliding-window part sends what its window
    /// grew by, not the window's turnover.
    pub fn delta_bytes_at(&self, context_tokens: u64, resident_tokens: u64) -> Rc<[u64]> {
        let resident = resident_tokens.min(context_tokens);
        if resident == 0 {
            return self.bytes_at(context_tokens);
        }
        self.stages
            .iter()
            .map(|parts| {
                parts
                    .iter()
                    .map(|part| {
                        part.one_copy_bytes_at(context_tokens)
                            .saturating_sub(part.one_copy_bytes_at(resident))
                            + part.one_copy_bytes_at(0)
                    })
                    .sum()
            })
            .collect()
    }
}

/// How a prefill pipeline's handed-off state compares with the decode rank
/// that receives it, for the build log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffLayoutCheck {
    /// Bytes per context token once every window is full, both sides.
    pub per_token_bytes: u64,
    /// The per-request state one request sends (the stages summed).
    pub sent_state_bytes: u64,
    /// The per-request state the receiver keeps for it (one copy of each part,
    /// before engine padding), the parts it builds itself included.
    pub received_state_bytes: u64,
    /// Receiver parts nothing is sent for (state the decode builds itself).
    pub receiver_only_parts: Vec<&'static str>,
}

/// Check that a decode rank with `receiver`'s layout can take a context from
/// a pipeline whose stages have `stages`' layouts: each part that grows with
/// the context (per token, compressed, sliding window) has the same growth and
/// the same one-copy bytes per entry on the receiver as over the stages
/// together, and every per-request part a stage sends exists on the receiver.
pub fn check_handoff_layouts(
    stages: &[KvCacheLayout],
    receiver: &KvCacheLayout,
) -> anyhow::Result<HandoffLayoutCheck> {
    ensure!(
        !stages.is_empty(),
        "a prefill pipeline has at least one stage"
    );
    // One entry per part name: its growth and the stages' bytes summed.
    let mut sent: Vec<(&'static str, KvGrowth, u64)> = Vec::new();
    for part in stages.iter().flat_map(|layout| &layout.parts) {
        let bytes = part.one_copy_bytes_per_entry();
        match sent.iter_mut().find(|(name, ..)| *name == part.name) {
            Some((name, growth, total)) => {
                ensure!(
                    *growth == part.growth,
                    "KV part {name} grows as {growth:?} on one stage and {:?} on another",
                    part.growth
                );
                *total += bytes;
            }
            None => sent.push((part.name, part.growth, bytes)),
        }
    }
    let mut sent_state_bytes = 0;
    for &(name, growth, bytes) in &sent {
        let Some(received) = receiver.parts.iter().find(|part| part.name == name) else {
            bail!("the prefill sends KV part {name}, which the decode layout does not keep");
        };
        ensure!(
            received.growth == growth,
            "KV part {name} grows as {growth:?} on the prefill and {:?} on the decode",
            received.growth
        );
        match growth {
            KvGrowth::PerRequest => sent_state_bytes += bytes,
            _ => ensure!(
                received.one_copy_bytes_per_entry() == bytes,
                "KV part {name}: {bytes} B per entry over the prefill's stages, {} B on the \
                 decode: the two sides do not cache the same model",
                received.one_copy_bytes_per_entry()
            ),
        }
    }
    let received_state_bytes = receiver
        .parts
        .iter()
        .filter(|part| part.growth == KvGrowth::PerRequest)
        .map(KvCachePart::one_copy_bytes_per_entry)
        .sum();
    let receiver_only_parts = receiver
        .parts
        .iter()
        .filter(|part| !sent.iter().any(|(name, ..)| *name == part.name))
        .map(|part| part.name)
        .collect::<Vec<_>>();
    for name in &receiver_only_parts {
        let part = receiver
            .parts
            .iter()
            .find(|part| part.name == *name)
            .unwrap();
        ensure!(
            part.growth == KvGrowth::PerRequest,
            "the decode layout's KV part {name} grows with the context, but the prefill \
             sends none of it"
        );
    }
    Ok(HandoffLayoutCheck {
        per_token_bytes: receiver.per_token_bytes(),
        sent_state_bytes,
        received_state_bytes,
        receiver_only_parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::kv_layout::KvPrecision;

    fn stage(mla: u64, kda: u64) -> KvCacheLayout {
        KvCacheLayout::new()
            .with_part(KvCachePart::per_token("mla", mla, KvPrecision::FP8_E4M3))
            .with_part(KvCachePart::compressed(
                "indexer",
                4,
                mla / 4,
                KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::per_request("kda", kda, KvPrecision::FP8_E4M3))
    }

    #[test]
    fn stage_slices_sum_to_the_whole_context() {
        // Two stages, one with two DSA layers' KV, one with one; both with a
        // recurrent state.
        let stages = [stage(1_024, 300), stage(512, 200)];
        let bytes = StageHandoffBytes::of_stages(&stages);
        // 100 tokens: per-token KV, 25 indexer rows, one state.
        assert_eq!(
            &*bytes.bytes_at(100),
            &[100 * 1_024 + 25 * 256 + 300, 100 * 512 + 25 * 128 + 200][..]
        );
        let whole = stage(1_536, 500);
        let total: u64 = bytes.bytes_at(100).iter().sum();
        assert_eq!(
            total,
            whole
                .parts
                .iter()
                .map(|p| p.one_copy_bytes_at(100))
                .sum::<u64>()
        );
    }

    #[test]
    fn a_delta_sends_the_growth_past_the_resident_tokens_and_the_state() {
        let stages = [stage(1_024, 300), stage(512, 200)];
        let bytes = StageHandoffBytes::of_stages(&stages);
        // Nothing resident: the whole context.
        assert_eq!(bytes.delta_bytes_at(100, 0), bytes.bytes_at(100));
        // 60 of 100 tokens resident: 40 tokens, 25 - 15 indexer rows, one state.
        assert_eq!(
            &*bytes.delta_bytes_at(100, 60),
            &[40 * 1_024 + 10 * 256 + 300, 40 * 512 + 10 * 128 + 200][..]
        );
        // All resident (or more): the state alone.
        assert_eq!(&*bytes.delta_bytes_at(100, 100), &[300, 200][..]);
        assert_eq!(&*bytes.delta_bytes_at(100, 150), &[300, 200][..]);
    }

    #[test]
    fn a_decode_layout_must_cache_the_same_per_token_bytes() {
        let stages = [stage(1_024, 300), stage(512, 200)];
        // The decode keeps eight state copies and a drafter's state.
        let decode = stage(1_536, 4_000).with_part(KvCachePart::per_request(
            "draft",
            64,
            KvPrecision::FP8_E4M3,
        ));
        let check = check_handoff_layouts(&stages, &decode).unwrap();
        assert_eq!(check.sent_state_bytes, 500);
        assert_eq!(check.received_state_bytes, 4_064);
        assert_eq!(check.receiver_only_parts, vec!["draft"]);
        assert_eq!(check.per_token_bytes, 1_536 + 384 / 4);

        assert!(check_handoff_layouts(&stages, &stage(1_024, 500)).is_err());
        let per_token_draft =
            stage(1_536, 500).with_part(KvCachePart::per_token("draft", 8, KvPrecision::FP8_E4M3));
        assert!(check_handoff_layouts(&stages, &per_token_draft).is_err());
        let no_state = KvCacheLayout::new()
            .with_part(KvCachePart::per_token("mla", 1_536, KvPrecision::FP8_E4M3))
            .with_part(KvCachePart::compressed(
                "indexer",
                4,
                384,
                KvPrecision::FP8_E4M3,
            ));
        assert!(check_handoff_layouts(&stages, &no_state).is_err());
    }
}
