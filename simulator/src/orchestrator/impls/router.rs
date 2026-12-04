//! A cache-aware request router in front of N independent serving instances
//! (`placement: cache-aware`), as the real deployments put vllm-router /
//! sglang-router (`--policy cache_aware`) in front of several engines.
//!
//! The rule is vllm-router 0.1.15's `CacheAwarePolicy::select_worker`
//! (`src/policies/cache_aware.rs`), with its default thresholds
//! (`py_src/vllm_router/router_args.py`: `cache_threshold` 0.3,
//! `balance_abs_threshold` 64, `balance_rel_threshold` 1.5); sglang-router's
//! `cache_aware` is the same algorithm. Per request:
//!
//! 1. **Imbalanced** — `max_load - min_load > balance_abs_threshold` and
//!    `max_load > balance_rel_threshold * min_load`, a load being the requests
//!    routed to an instance and not yet complete: the least-loaded instance.
//! 2. Otherwise the instance whose **routed-history tree** matches the longest
//!    prefix of the request's input, when the match covers more than
//!    `cache_threshold` of the input; else the least-loaded instance.
//!
//! The router never asks an engine what it caches: its tree is the text it has
//! routed, whatever the engine since evicted. A trace carries token counts,
//! not text, so the tree is kept per session: the instance the session's last
//! request went to and that request's input length (its declared prefix plus
//! its fresh prompt). A new request of the session matches
//! `min(its declared prefix, that input length)` tokens there. Not modelled:
//! prefixes shared across sessions (a common system prompt), the router's
//! tree eviction (`max_tree_size`; the AgentX jobs set 200M characters), and
//! characters versus tokens (the match rate is a ratio, so the unit cancels
//! when characters per token is constant).

use std::collections::HashMap;

use crate::common::{IdMap, RequestId, SessionInput};

/// The thresholds of [`CacheAwareRouter`]; [`Default`] is vllm-router's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheAwareConfig {
    /// Minimum prefix match rate to follow the cache.
    pub cache_threshold: f64,
    /// Load gap (requests) beyond which, together with the ratio, the
    /// instances count as imbalanced.
    pub balance_abs_threshold: u32,
    /// Load ratio beyond which, together with the gap, the instances count
    /// as imbalanced.
    pub balance_rel_threshold: f64,
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.3,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
        }
    }
}

/// The router's state: each instance's outstanding requests and each
/// session's routed history.
#[derive(Debug)]
pub struct CacheAwareRouter {
    config: CacheAwareConfig,
    /// Requests routed to each instance and not yet complete.
    load: Vec<u32>,
    /// Each outstanding request's instance.
    routed: IdMap<RequestId, usize>,
    /// Each session's last instance and that request's input tokens.
    tree: HashMap<u32, (usize, u64)>,
}

impl CacheAwareRouter {
    pub fn new(instances: usize, config: CacheAwareConfig) -> Self {
        assert!(instances > 0, "a router needs at least one instance");
        Self {
            config,
            load: vec![0; instances],
            routed: IdMap::default(),
            tree: HashMap::new(),
        }
    }

    /// The instance for `request`, whose fresh prompt is `prompt_tokens` on
    /// top of `session`'s declared prefix; counts it as outstanding there
    /// until [`Self::complete`].
    pub fn route(
        &mut self,
        request: RequestId,
        prompt_tokens: u64,
        session: SessionInput,
    ) -> usize {
        let instance = self.select(prompt_tokens, session);
        let input = u64::from(session.declared_prefix_tokens()) + prompt_tokens;
        if let Some(session_id) = session.session_id() {
            self.tree.insert(session_id, (instance, input));
        }
        self.load[instance] += 1;
        let previous = self.routed.insert(request, instance);
        debug_assert!(previous.is_none(), "request {request:?} routed twice");
        instance
    }

    /// `request` completed: it no longer loads its instance. A request the
    /// router never routed is ignored.
    pub fn complete(&mut self, request: RequestId) {
        if let Some(instance) = self.routed.remove(&request) {
            self.load[instance] -= 1;
        }
    }

    /// The instance a request routed and not yet completed went to.
    pub fn instance_of(&self, request: RequestId) -> Option<usize> {
        self.routed.get(&request).copied()
    }

    fn select(&self, prompt_tokens: u64, session: SessionInput) -> usize {
        let min_load = *self.load.iter().min().expect("at least one instance");
        let max_load = *self.load.iter().max().expect("at least one instance");
        let imbalanced = max_load.saturating_sub(min_load) > self.config.balance_abs_threshold
            && f64::from(max_load) > f64::from(min_load) * self.config.balance_rel_threshold;
        if !imbalanced {
            let declared = u64::from(session.declared_prefix_tokens());
            let input = declared + prompt_tokens;
            let hit = session
                .session_id()
                .and_then(|session_id| self.tree.get(&session_id))
                .map(|&(instance, routed)| (instance, declared.min(routed)));
            if let Some((instance, matched)) = hit {
                if input > 0 && matched as f64 / input as f64 > self.config.cache_threshold {
                    return instance;
                }
            }
        }
        self.least_loaded()
    }

    /// The least-loaded instance, the lowest index on a tie (vllm-router's
    /// `min_by_key` over the healthy workers in order).
    fn least_loaded(&self) -> usize {
        self.load
            .iter()
            .enumerate()
            .min_by_key(|&(index, &load)| (load, index))
            .map(|(index, _)| index)
            .expect("at least one instance")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Time;

    fn round(session_id: u32, declared_prefix_tokens: u32) -> SessionInput {
        SessionInput::Session {
            session_id,
            session_start_time: Time::ZERO,
            declared_prefix_tokens,
            prefix_source: None,
        }
    }

    #[test]
    fn a_session_follows_its_routed_history_when_the_match_is_high() {
        let mut router = CacheAwareRouter::new(3, CacheAwareConfig::default());
        // First round: no history, least loaded = 0.
        assert_eq!(router.route(RequestId(0), 1000, round(7, 0)), 0);
        router.complete(RequestId(0));
        // A different session lands on 0 (all idle, lowest index); session 7's
        // next round, 1000 of 1300 tokens matched, follows its history to 0
        // although 1 and 2 are idle.
        assert_eq!(router.route(RequestId(1), 10, round(8, 0)), 0);
        assert_eq!(router.route(RequestId(2), 100, round(7, 1200)), 0);
    }

    #[test]
    fn a_low_match_goes_to_the_least_loaded_instance() {
        let mut router = CacheAwareRouter::new(2, CacheAwareConfig::default());
        assert_eq!(router.route(RequestId(0), 100, round(7, 0)), 0);
        // Match min(100, 100) = 100 of 100 + 900 = 0.1 <= 0.3: least loaded (1).
        assert_eq!(router.route(RequestId(1), 900, round(7, 100)), 1);
    }

    #[test]
    fn imbalance_overrides_the_cache() {
        let config = CacheAwareConfig {
            balance_abs_threshold: 2,
            ..CacheAwareConfig::default()
        };
        let mut router = CacheAwareRouter::new(2, config);
        assert_eq!(router.route(RequestId(0), 100, round(1, 0)), 0);
        // Pile two history-following rounds of session 1 onto instance 0.
        for id in 1..3 {
            assert_eq!(router.route(RequestId(id), 10, round(1, 100)), 0);
        }
        // Loads 3 vs 0: gap 3 > 2 and 3 > 1.5 x 0, so the cache is ignored.
        assert_eq!(router.route(RequestId(9), 10, round(1, 100)), 1);
        // Completions restore balance; the session's history now points at 1.
        for id in 0..3 {
            router.complete(RequestId(id));
        }
        assert_eq!(router.route(RequestId(10), 10, round(1, 100)), 1);
    }

    #[test]
    fn standalone_requests_balance_load() {
        let mut router = CacheAwareRouter::new(2, CacheAwareConfig::default());
        assert_eq!(router.route(RequestId(0), 10, SessionInput::Standalone), 0);
        assert_eq!(router.route(RequestId(1), 10, SessionInput::Standalone), 1);
        assert_eq!(router.instance_of(RequestId(1)), Some(1));
        router.complete(RequestId(1));
        assert_eq!(router.instance_of(RequestId(1)), None);
    }
}
