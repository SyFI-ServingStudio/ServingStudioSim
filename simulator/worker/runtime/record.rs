//! What happened, written to the shared request records that logs read. The
//! worker's own decisions never read them back.

use common::{Time, UnifiedStage};
use ledger::{Progress, StepPlan};

use crate::worker::shared::context::WorkerContext;

/// The retractions and starts of a plan about to be committed.
pub(super) fn record_plan(context: &WorkerContext, plan: &StepPlan, now: Time) {
    let mut store = context.requests.borrow_mut();
    for &id in &plan.retract {
        let record = &mut store[id];
        record.record_retraction();
        context.stamp_stage(record, now, UnifiedStage::Pending as u16);
    }
    for chunk in &plan.prefill {
        let Some(start) = &chunk.start else { continue };
        store.mark_admitted(chunk.request);
        let record = &mut store[chunk.request];
        if record.telemetry.retraction_count > 0 {
            record.begin_reprocessed_prefill(start.cached);
        } else {
            record.record_prefix_cache_hit_tokens(start.cached);
        }
        context.stamp_stage(record, now, UnifiedStage::Prefill as u16);
    }
}

pub(super) fn record_progress(context: &WorkerContext, progress: &[Progress], now: Time) {
    let mut store = context.requests.borrow_mut();
    for step in progress {
        let record = &mut store[step.request];
        if step.prefilled > 0 {
            if step.restarted {
                record.record_reprocessed_prefill_tokens(step.prefilled);
            } else {
                record.progress.prefill_tokens_processed += step.prefilled;
            }
        }
        if !step.emitted {
            continue;
        }
        if step.prefilled > 0 && !step.restarted {
            record.record_first_token(now, context.log_tokens());
        } else {
            if step.prefilled > 0 {
                record.complete_reprocessed_prefill();
            }
            record.record_token(now, context.log_tokens());
        }
        debug_assert_eq!(record.is_complete(), step.finished);
        let stage = if step.finished {
            UnifiedStage::Done
        } else {
            UnifiedStage::Decode
        };
        context.stamp_stage(record, now, stage as u16);
    }
}
