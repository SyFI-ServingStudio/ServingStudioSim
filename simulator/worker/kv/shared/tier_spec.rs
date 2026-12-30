//! What a host tier is: its size, bandwidth and writes, and the bytes one GPU
//! stores in it.

use serde::Serialize;

use contract::kv_layout::{KvCacheLayout, KvGrowth};

use super::eviction_order::PrefixCachePolicy;
#[cfg(doc)]
use super::state_retention::StateRetention;

/// What a tier is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TierWrites {
    /// Every finished context, as it finishes (write-through).
    #[default]
    EveryContext,
    /// Only what the tier above evicts or cannot hold (a victim tier).
    Evictions,
    /// A victim tier whose read moves the entry into HBM and releases it, so
    /// it holds only what HBM lacks.
    EvictionsExclusive,
}

impl TierWrites {
    /// Whether the tier is the victim tier of the one above it.
    pub fn is_victim(self) -> bool {
        self != Self::EveryContext
    }
}

/// One tier's size and read bandwidth per GPU, what it is written and which
/// entry it gives up first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierSpec {
    pub name: &'static str,
    pub capacity_gb: f64,
    pub read_gb_per_s: f64,
    pub writes: TierWrites,
    /// Which entry leaves first when the tier needs room.
    pub policy: PrefixCachePolicy,
}

/// The host DRAM tier's name: its channel is the host-to-GPU copy, which
/// moves a state decoded.
pub const DRAM_TIER: &str = "dram";

/// How tiers move recurrent states, beside the retention that picks them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierStateOptions {
    /// Tiers store a state over this ratio, rounded up; `1`: as HBM holds it.
    pub compression_ratio: f64,
    /// Each anchor stays in the tier it first lands in; needs
    /// [`StateRetention::Anchors`].
    pub anchors_in_place: bool,
    /// A PD write-back landing keeps the session's shorter tier copies (they
    /// are prefixes of the landed round), so a victim tier later replaces
    /// its entry with only the tokens it lacks instead of writing the whole
    /// context again. `false`: the landing drops them
    /// ([`super::tier_chain::TierChain::invalidate_older`]).
    pub keep_prefix_copies: bool,
}

impl Default for TierStateOptions {
    fn default() -> Self {
        Self {
            compression_ratio: 1.0,
            anchors_in_place: false,
            keep_prefix_copies: false,
        }
    }
}

impl TierStateOptions {
    /// A state of `bytes` as the tiers store it.
    pub fn stored_state_bytes(self, bytes: u64) -> u64 {
        if self.compression_ratio == 1.0 {
            bytes
        } else {
            (bytes as f64 / self.compression_ratio).ceil() as u64
        }
    }
}

/// One GPU's bytes a tier stores per context token and per recurrent state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TierBytes {
    pub per_token: u64,
    pub state: u64,
}

impl TierBytes {
    /// One state in tier tokens, rounded up.
    pub fn state_tokens(self) -> u64 {
        self.tokens_of(self.state)
    }

    /// `bytes` in tier tokens, rounded up.
    pub(super) fn tokens_of(self, bytes: u64) -> u64 {
        bytes.div_ceil(self.per_token.max(1))
    }

    /// A one-GPU layout's bytes: its shared-pool per-token parts, and the
    /// model's own bytes (no padding) of its prefix-reusable per-request pool
    /// parts. A part outside the shared pool is never tiered.
    pub fn of_layout(layout: &KvCacheLayout) -> Self {
        Self {
            per_token: layout.per_token_bytes(),
            state: layout
                .pool_parts()
                .filter(|part| part.prefix_reusable && part.growth == KvGrowth::PerRequest)
                .map(|part| part.bytes_per_entry)
                .sum(),
        }
    }

    /// [`Self::of_layout`] with each part's replicas stored once.
    pub fn of_layout_once(layout: &KvCacheLayout) -> Self {
        let mut once = layout.clone();
        for part in &mut once.parts {
            part.bytes_per_entry = part.one_copy_bytes_per_entry();
        }
        Self::of_layout(&once)
    }

    /// What one of the `ranks` GPUs a partition's bytes are spread over
    /// stores, each rounded up: an attention DP rank's TP group.
    pub fn per_gpu(self, ranks: u16) -> Self {
        let ranks = u64::from(ranks.max(1));
        Self {
            per_token: self.per_token.div_ceil(ranks),
            state: self.state.div_ceil(ranks),
        }
    }

    /// What one GPU of a pipeline stores and reads, from each stage's layout
    /// in order ([`Self::of_layout`] folded by [`Self::of_stages`]).
    pub fn of_pipeline<'a>(
        stages: impl IntoIterator<Item = &'a KvCacheLayout>,
        balanced: bool,
    ) -> Self {
        let stages: Vec<TierBytes> = stages.into_iter().map(Self::of_layout).collect();
        Self::of_stages(&stages, balanced)
    }

    /// What one GPU of a pipeline reads, given each stage's bytes: the first
    /// stage with the most bytes per token, or with `balanced` the stages'
    /// means, each rounded up.
    pub fn of_stages(stages: &[TierBytes], balanced: bool) -> Self {
        if balanced {
            let depth = stages.len().max(1) as u64;
            return Self {
                per_token: stages
                    .iter()
                    .map(|s| s.per_token)
                    .sum::<u64>()
                    .div_ceil(depth),
                state: stages.iter().map(|s| s.state).sum::<u64>().div_ceil(depth),
            };
        }
        stages
            .iter()
            .fold(None::<TierBytes>, |best, &stage| match best {
                Some(best) if best.per_token >= stage.per_token => Some(best),
                _ => Some(stage),
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replicas stored once leave each rank an equal share; a part the ranks
    /// already split, and a one-GPU layout, are unchanged.
    #[test]
    fn tier_bytes_stored_once_drop_the_replicas_only() {
        use contract::kv_layout::{KvCachePart, KvPrecision};
        let part = |bytes| KvCachePart::per_token("kv", bytes, KvPrecision::FP8_E4M3);
        let per_gpu = |layout: &KvCacheLayout, ranks| {
            (
                TierBytes::of_layout(layout).per_gpu(ranks).per_token,
                TierBytes::of_layout_once(layout).per_gpu(ranks).per_token,
            )
        };
        let layout = |part| KvCacheLayout::new().with_part(part);
        assert_eq!(per_gpu(&layout(part(800).replicated(8)), 8), (800, 100));
        assert_eq!(per_gpu(&layout(part(800).sharded(8)), 8), (100, 100));
        assert_eq!(per_gpu(&layout(part(800)), 1), (800, 800));
    }

    #[test]
    fn tier_bytes_follow_the_most_loaded_stage_unless_balanced() {
        // PP8 of GLM-5.3-Flash: 11 DSA layers of 545 B, at most 2 per stage.
        let stages: Vec<TierBytes> = [1, 2, 2, 1, 1, 2, 1, 1]
            .into_iter()
            .map(|layers| TierBytes {
                per_token: layers * 545,
                state: 0,
            })
            .collect();
        assert_eq!(TierBytes::of_stages(&stages, false).per_token, 1_090);
        assert_eq!(
            TierBytes::of_stages(&stages, true).per_token,
            750,
            "5995 B over 8 stages, rounded up"
        );
    }

    #[test]
    fn a_layout_stores_its_per_token_parts_and_its_reusable_states_unpadded() {
        use contract::kv_layout::KvCachePart;
        let layout = KvCacheLayout::new()
            .with_part(KvCachePart::per_token(
                "mla",
                512,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::compressed(
                "indexer",
                4,
                132,
                contract::kv_layout::KvPrecision::FP8_E4M3,
            ))
            .with_part(
                KvCachePart::per_request("kda", 1_000, contract::kv_layout::KvPrecision::FP8_E4M3)
                    .padded_to(4_096),
            )
            .with_part(
                KvCachePart::per_request("tail", 64, contract::kv_layout::KvPrecision::FP8_E4M3)
                    .not_prefix_reusable(),
            );
        assert_eq!(
            TierBytes::of_layout(&layout),
            TierBytes {
                per_token: 545,
                state: 1_000
            }
        );
    }

    #[test]
    fn a_pipeline_folds_its_stage_layouts() {
        use contract::kv_layout::KvCachePart;
        // A 1-DSA stage with a 30 B state, then a 2-DSA one with 20 B.
        let stages = [(1, 30), (2, 20)].map(|(layers, state)| {
            KvCacheLayout::new()
                .with_part(KvCachePart::per_token(
                    "mla",
                    layers * 545,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ))
                .with_part(KvCachePart::per_request(
                    "kda",
                    state,
                    contract::kv_layout::KvPrecision::FP8_E4M3,
                ))
        });
        assert_eq!(
            TierBytes::of_pipeline(&stages, false),
            TierBytes {
                per_token: 1_090,
                state: 20
            }
        );
        assert_eq!(
            TierBytes::of_pipeline(&stages, true),
            TierBytes {
                per_token: 818,
                state: 25
            },
            "1635 B and 50 B over 2 stages, rounded up"
        );
    }

    #[test]
    fn tiers_read_one_state_per_context_on_the_same_gpu_as_the_kv() {
        let stages = [(545, 30), (1_090, 20), (1_090, 50), (0, 7)]
            .map(|(per_token, state)| TierBytes { per_token, state });
        assert_eq!(
            TierBytes::of_stages(&stages, false).state,
            20,
            "the first stage with the most KV bytes per token"
        );
        assert_eq!(
            TierBytes::of_stages(&stages, true).state,
            27,
            "107 B over 4 stages, rounded up"
        );
        assert_eq!(TierBytes::of_stages(&[], false), TierBytes::default());
        assert_eq!(
            TierBytes {
                per_token: 1_635,
                state: 39_081_984
            }
            .state_tokens(),
            23_904
        );
    }
}
