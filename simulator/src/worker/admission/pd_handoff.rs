//! Completion rule for a pipeline head that is the prefill side of a PD
//! deployment: a sibling of [`ExternalDecode`](super::external_decode), whose
//! decode also runs elsewhere but hands its context back at once.
//!
//! Here the decode side pulls the context first. A request whose prompt left
//! the last stage with its first token, and has outputs left, is handed off:
//! its context stays held on the pipeline (counted in capacity, no longer a
//! running request, `HandoffKv::hold`) and a `PrefillDone` carries what the
//! decode needs: the context tokens and each stage's slice of them
//! ([`StageHandoffBytes`]). When the decode side's pull lands it releases the
//! hold (`PipelineHeadMsg::ReleaseKv`), and the pipeline keeps the prompt's
//! context as the session's retained prefix ([`PdRelease::Retain`]: HBM, then
//! the host tiers as a finished round) or frees it ([`PdRelease::Drop`]). A
//! request with one output token completes here.
//!
//! The release is the seam for the decode's write-back (not modeled): a
//! decode that returns its output KV and its round-end state would extend the
//! retained context at release, as `PrefixKv::hand_back_context` does for an
//! external decode, instead of keeping only the prompt's.

use std::rc::Rc;

use crate::common::{RequestId, Time};
use crate::worker::config::PdRelease;
use crate::worker::kv::{HandoffKv, StageHandoffBytes};
use crate::worker::shared::advance_scope::PartitionId;

/// One request handed off to a PD decode pool, until the shell emits it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillHandoff {
    pub request: RequestId,
    pub kv_tokens: u64,
    /// Each stage's slice of the context, in stage order.
    pub stage_bytes: Rc<[u64]>,
}

#[derive(Debug)]
pub(crate) struct PdHandoff {
    release: PdRelease,
    stage_bytes: StageHandoffBytes,
    /// Handed off in the microbatch being completed, not yet emitted.
    handed_off: Vec<PrefillHandoff>,
}

impl PdHandoff {
    pub(crate) fn new(release: PdRelease, stage_bytes: StageHandoffBytes) -> Self {
        Self {
            release,
            stage_bytes,
            handed_off: Vec::new(),
        }
    }

    /// Hold `request`'s `kv_tokens` of context for the decode side's pull.
    pub(crate) fn hand_off<K: HandoffKv>(
        &mut self,
        kv_store: &mut K,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
    ) {
        kv_store.hold(partition, request, kv_tokens);
        self.handed_off.push(PrefillHandoff {
            request,
            kv_tokens,
            stage_bytes: self.stage_bytes.bytes_at(kv_tokens),
        });
    }

    /// The hand-offs since the last call, in completion order.
    pub(crate) fn take_handed_off(&mut self) -> std::vec::Drain<'_, PrefillHandoff> {
        self.handed_off.drain(..)
    }

    /// The decode side pulled `request`'s context: release its hold.
    pub(crate) fn release<K: HandoffKv>(&self, kv_store: &mut K, request: RequestId, at: Time) {
        match self.release {
            PdRelease::Retain => kv_store.complete_handoff(request, at),
            PdRelease::Drop => kv_store.drop_handoff(request, at),
        }
    }
}
