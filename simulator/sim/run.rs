//! L7-β tick driver — the single deployment-independent sim loop. Drains
//! arrivals, drives the L6 `Flow`, emits request SLO rows plus aggregate
//! request-state snapshots, and applies termination policy. One sim thread owns
//! modeled state and clock; logger/cost writer threads sit outside that modeled
//! loop.
//!
//! The flow owns the request records: it inserts each arrival into the
//! `SharedRequests` it was built with, and the driver reads the same store back
//! for logging.

use std::time::Instant;

use serde::Serialize;

use common::{RequestId, RequestRecord, RequestStore, SharedRequests, Time};
use crate::log::{LoggerSession, RequestSloEntry, RequestStateEntry};
use crate::orchestrator::{Flow, OrchAction};

/// Sim-time between heartbeat log lines (matches ref/moesim-rs's 1 s).
const HEARTBEAT_INTERVAL_MS: f64 = 1000.0;

/// Sim-time between aggregate `request_state` rows. Segmented throughput diffs
/// consecutive rows, so this is its raw temporal resolution.
const REQUEST_STATE_SNAPSHOT_INTERVAL_MS: f64 = 10_000.0;

/// Sim-time between stuck-watchdog samples. The watchdog compares a liveness
/// snapshot (arrivals, completions, the admitted-id watermark, and the admitted
/// requests' summed token progress) with the previous sample, so the cadence
/// bounds how fast a true stall is detected, not hot-loop cost. One interval with
/// no progress is a deadlock.
const WATCHDOG_SAMPLE_MS: f64 = 100_000.0;

/// Iteration-count gate shared by every periodic step in the tick loop
/// (`request_state` snapshot, heartbeat, stuck watchdog). `fire()` returns true
/// on the first call and then on every `period`-th call thereafter, so a hot
/// loop runs an expensive step once every few iterations instead of every pass.
/// Firing on the first call gives the dense snapshot a t=0 baseline row.
struct EveryN {
    period: u64,
    /// Ticks remaining until the next fire. Starts at 0 so the first call fires
    /// (the t=0 baseline). A countdown decrement avoids the per-tick integer
    /// `div` that `count % period` compiled to — at 100 µs ticks that modulo ran
    /// hundreds of millions of times and dominated the loop's self-time.
    countdown: u64,
}

impl EveryN {
    fn new(period: u64) -> Self {
        debug_assert!(period > 0, "EveryN period must be > 0");
        Self {
            period,
            countdown: 0,
        }
    }

    fn fire(&mut self) -> bool {
        if self.countdown == 0 {
            self.countdown = self.period - 1;
            true
        } else {
            self.countdown -= 1;
            false
        }
    }
}

/// Why the run loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TerminationCause {
    /// Every request completed (and, under `run_to_end`, the trace was drained).
    DrainComplete,
    /// `--duration-ms` reached with work still outstanding (default, no run_to_end).
    DurationReached,
    /// No request arrived, was admitted, completed or processed a token for a
    /// whole `WATCHDOG_SAMPLE_MS`, and none will arrive by itself.
    Stuck,
}

/// Machine-readable end-of-run summary — the structured counterpart of the
/// end-of-run `tracing::info!` lines, serialized to `<log_dir>/summary.json` so
/// regression tests (and the future L7-β aggregator) read structured metrics
/// instead of scraping logs.
///
/// Every field except `wall_s` / `realtime_x` is **deterministic** given a fixed
/// trace + config + cost model (the modeled cluster's serving behavior in
/// *simulated* time). `wall_s` / `realtime_x` are the simulator's own speed
/// (host-load dependent) — useful for trend/bench, never for a tight assertion.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RunSummary {
    pub cause: TerminationCause,
    pub requests_total: u64,
    pub requests_finished: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub total_tokens: u64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub total_tok_s: f64,
    /// Total GPUs the run modeled — the run inventory size: the sum over every
    /// worker of its `gpus_per_worker` (i.e. replicas × the per-replica
    /// parallel-dim product).
    pub num_gpus: u64,
    /// `total_tok_s / num_gpus` — the headline per-accelerator serving rate.
    pub total_tok_s_per_gpu: f64,
    pub completed_req_s: f64,
    pub sim_ms: f64,
    pub wall_s: f64,
    pub realtime_x: f64,
}

impl RunSummary {
    /// Write `<log_dir>/summary.json` (pretty-printed). Caller owns the path.
    pub fn write_json(&self, log_dir: &std::path::Path) -> anyhow::Result<()> {
        std::fs::write(Self::path(log_dir), serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    /// Where a simulation's summary goes; there only once the run is complete.
    pub fn path(log_dir: &std::path::Path) -> std::path::PathBuf {
        log_dir.join("summary.json")
    }
}

/// Tick-loop knobs. `snapshot_dt` (the `request_state` cadence) is 10 s; `tick_dt` is the caller-chosen
/// tick step (`WorkloadSpec::tick_dt_us`, default 100 µs — see `new`).
#[derive(Clone, Copy, Debug)]
pub struct TickCfg {
    pub tick_dt: Time,
    pub duration: Time,
    pub run_to_end: bool,
    pub snapshot_dt: Time,
}

impl TickCfg {
    /// `tick_dt_us` is the fixed tick step in microseconds (from the workload
    /// config, default 100). Ref/moesim-rs's unified loop ticks at 1 µs; we tick
    /// coarser to run fewer iterations, trading a little TTFT/TPOT quantization
    /// for ~no throughput cost (per-tick work is O(events), not O(ticks)). Finer
    /// ticks also shrink the inter-slice gaps the analyzer trace shows (each
    /// slice end snaps to the tick grid). Clamp 0 → 1 µs: a zero step would make
    /// the derived periodic gates (`ticks()` below) divide by zero.
    pub fn new(duration_ms: f64, run_to_end: bool, tick_dt_us: u64) -> Self {
        let tick_dt = Time::from_us(tick_dt_us.max(1));
        Self {
            tick_dt,
            duration: Time::from_ms(duration_ms),
            run_to_end,
            snapshot_dt: Time::from_ms(REQUEST_STATE_SNAPSHOT_INTERVAL_MS),
        }
    }
}

/// Run the simulation to termination. `store` must be the same `SharedRequests`
/// injected into `flow` at construction (the flow inserts arrivals there; the
/// driver reads them back to log lifecycle state).
pub fn run_sim(
    flow: &mut dyn Flow,
    store: &SharedRequests,
    frontend: &mut super::frontend::TraceFrontend,
    logger: &mut LoggerSession,
    cfg: &TickCfg,
) -> anyhow::Result<RunSummary> {
    let wall_start = Instant::now();
    let mut clock = Time::ZERO;
    // `None` until the watchdog's first sample, which has nothing to compare to.
    let mut prev_progress = None;
    // In-flight is the frontend's ledger (its emitted cursor − completions fed
    // back below), not a per-tick store scan (that scan was ~90% of runtime on
    // large backlogs). The run loop is a pure consumer: it forwards each
    // completion to the frontend and reads `submitted`/`completed`/`in_flight`
    // back — it keeps no arrival/completion tally of its own.
    // Clock of the most recent periodic `request_state` census. `finalize` reads
    // it to avoid re-writing the same census when the run ends on a snapshot tick
    // (which would duplicate every `(request_id, logging_time)` row).
    let mut last_state_clock: Option<Time> = None;

    // Every periodic step shares one iteration-count gate. With a fixed
    // `tick_dt`, "every K ticks" and "every K·tick_dt of sim-time" are the same,
    // so the sim-time intervals (snapshot/heartbeat) become tick periods here.
    let ticks = |dt: Time| (dt.as_ns() / cfg.tick_dt.as_ns()).max(1);
    let mut snapshot = EveryN::new(ticks(cfg.snapshot_dt));
    let mut heartbeat = EveryN::new(ticks(Time::from_ms(HEARTBEAT_INTERVAL_MS)));
    let mut watchdog = EveryN::new(ticks(Time::from_ms(WATCHDOG_SAMPLE_MS)));

    let cause = loop {
        // 1. Drain arrivals due by now → Flow inserts into the shared store.
        //    The frontend owns the drain loop, so the whole tick is emptied here.
        frontend.drain_due(clock, |req| flow.on_arrival(req));

        // 2. Advance one tick; each completion writes its terminal `request_slo`
        //    row. `request_state` is a periodic table (2b), not written here.
        for action in flow.tick(clock) {
            let OrchAction::Complete { req } = action;
            frontend.record_completion(req, clock);
            let s = store.borrow();
            logger.record_request_slo(slo_entry(req, clock, &s[req]));
        }

        // 2b. Periodic `request_state` snapshot — one AGGREGATE row per tick over
        //     the *admitted* set (`iter_admitted`). The analyzer only ever needs
        //     `Σ completed_input_len` / `Σ completed_output_len` per tick (it
        //     diffs consecutive ticks for per-segment throughput), so the sum is
        //     computed here instead of emitting one row per request. Requests no
        //     worker has touched have zero processed tokens and are skipped —
        //     but even on a saturated run, where prefill admits ~the whole
        //     trace, this is one row, not ~150k.
        if snapshot.fire() {
            let s = store.borrow();
            logger.record_request_state(state_agg(&s, clock));
            last_state_clock = Some(clock);
        }

        // 2c. Periodic heartbeat. `fire()` runs first so the gate advances every
        //     tick regardless. `submitted`/`completed` are the frontend's ledger
        //     counts; `admitted` (requests that have started prefill = "touched")
        //     is the O(1) store counter, read only on a heartbeat tick (no
        //     scan). `processing` = admitted - completed (touched but not done).
        if heartbeat.fire() && tracing::enabled!(tracing::Level::INFO) {
            let admitted = store.borrow().num_admitted();
            let completed = frontend.num_completed();
            tracing::info!(
                "t={:.0}ms: completed={} submitted={} admitted={} processing={}",
                clock.as_ms(),
                completed,
                frontend.submitted(),
                admitted,
                admitted - completed,
            );
        }

        // 3. Termination — both checks are O(1): in-flight is the maintained
        //    arrival/completion delta, exhaustion is a trace cursor compare.
        let in_flight = frontend.in_flight();
        let exhausted = frontend.exhausted();
        if exhausted && in_flight == 0 {
            break TerminationCause::DrainComplete;
        }
        if !cfg.run_to_end && clock >= cfg.duration {
            break TerminationCause::DurationReached;
        }

        // 3b. Stuck watchdog. Progress means a request arrived, was admitted or
        //     completed, or an admitted one processed a prefill or output token
        //     since the last sample. A full sample window with none of these is a
        //     deadlock, unless a request will still arrive by itself; a long
        //     decode tail with nothing completing is not. A run held at its
        //     concurrency cap can stall long before its trace is exhausted. The
        //     store scan runs once per sample.
        if watchdog.fire() {
            let progress = Some(Liveness::of(frontend, &store.borrow()));
            if progress == prev_progress && !frontend.time_releases_more() {
                break TerminationCause::Stuck;
            }
            prev_progress = progress;
        }

        // 4. Advance clock.
        clock = clock + cfg.tick_dt;
    };

    finalize(store, logger, clock, last_state_clock)?;
    logger.close();

    // End-of-run summary: finished count, then prefill / decode / total token
    // counts each with their own throughput, then sim + wall time. Built into a
    // `RunSummary` (returned + serialized by the caller); the tracing lines below
    // render from it so the log and `summary.json` can't diverge.
    let wall_s = wall_start.elapsed().as_secs_f64();
    let safe_wall = wall_s.max(1e-9);
    let num_gpus = flow.cluster().borrow().num_gpus();
    let summary = {
        let s = store.borrow();
        let total = s.len() as u64;
        let completed = s
            .iter_arrived()
            .filter(|(_, record)| record.lifecycle.completed)
            .count() as u64;
        let prefill_tok: u64 = s
            .iter_arrived()
            .map(|(_, record)| record.progress.prefill_tokens_processed as u64)
            .sum();
        let decode_tok: u64 = s
            .iter_arrived()
            .map(|(_, record)| record.progress.output_tokens_emitted as u64)
            .sum();
        let all_tok = prefill_tok + decode_tok;
        // Throughput is the *modeled* serving rate: tokens / requests per second
        // of SIMULATED time (what the modeled cluster achieves), not per wall
        // second (that would just be the simulator's speed, captured separately
        // by the "x real-time" ratio below).
        let sim_s = (clock.as_ms() / 1000.0).max(1e-9);
        let total_tok_s = all_tok as f64 / sim_s;
        RunSummary {
            cause,
            requests_total: total,
            requests_finished: completed,
            prefill_tokens: prefill_tok,
            decode_tokens: decode_tok,
            total_tokens: all_tok,
            prefill_tok_s: prefill_tok as f64 / sim_s,
            decode_tok_s: decode_tok as f64 / sim_s,
            total_tok_s,
            num_gpus: num_gpus as u64,
            total_tok_s_per_gpu: total_tok_s / num_gpus.max(1) as f64,
            completed_req_s: completed as f64 / sim_s,
            sim_ms: clock.as_ms(),
            wall_s,
            realtime_x: sim_s / safe_wall,
        }
    };
    tracing::info!("sim complete: cause={:?}", summary.cause);
    tracing::info!(
        "  requests: finished {}/{}",
        summary.requests_finished,
        summary.requests_total
    );
    tracing::info!(
        "  prefill:  {} tokens ({:.0} tok/s)",
        summary.prefill_tokens,
        summary.prefill_tok_s
    );
    tracing::info!(
        "  decode:   {} tokens ({:.0} tok/s)",
        summary.decode_tokens,
        summary.decode_tok_s
    );
    tracing::info!(
        "  total:    {} tokens ({:.0} tok/s, {:.0} tok/s/gpu over {} gpus)",
        summary.total_tokens,
        summary.total_tok_s,
        summary.total_tok_s_per_gpu,
        summary.num_gpus,
    );
    // Modeled completion rate (req per sim-second); then sim vs wall time and
    // the speedup = how many seconds of modeled time we cover per real second.
    tracing::info!(
        "  time:     sim {:.1}ms, wall {:.2}s ({:.1} req/s, {:.1}x real-time)",
        summary.sim_ms,
        summary.wall_s,
        summary.completed_req_s,
        summary.realtime_x,
    );
    Ok(summary)
}

/// What the stuck watchdog compares between samples. Token progress is summed
/// over every admitted request, so it only changes when work is done; it is
/// compared for change rather than growth because a retraction may roll a
/// request's prefill progress back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Liveness {
    submitted: u64,
    completed: u64,
    admitted: u64,
    tokens: u64,
}

impl Liveness {
    fn of(frontend: &super::frontend::TraceFrontend, store: &RequestStore) -> Self {
        Self {
            submitted: frontend.submitted(),
            completed: frontend.num_completed(),
            admitted: store.num_admitted(),
            tokens: store
                .iter_admitted()
                .map(|(_, record)| {
                    u64::from(record.progress.prefill_tokens_processed)
                        + u64::from(record.progress.output_tokens_emitted)
                })
                .sum(),
        }
    }
}

/// The two tables flush asymmetrically because they have different shapes:
/// - `request_state` is a *snapshot* table (one aggregate row per tick), so a
///   final census over the admitted set captures the cumulative token totals at
///   sim-end. Never-admitted requests have no processed tokens and stay outside
///   this throughput/accounting stream.
/// - `request_slo` is *terminal-per-request*: completed requests already wrote
///   their row at their completion tick. Every still-incomplete arrived request
///   gets a partial row here, including the never-admitted pending tail whose
///   queue-stage history is required for backpressure analysis.
///
/// The `request_state` census is skipped when the periodic snapshot (2b) already
/// wrote one at this exact `clock` (`last_state_clock == Some(clock)`, i.e. the
/// run ended on a snapshot tick) — re-writing it would duplicate that tick's
/// aggregate row. `request_slo` is unaffected (the periodic snapshot never writes it).
fn finalize(
    store: &SharedRequests,
    logger: &mut LoggerSession,
    clock: Time,
    last_state_clock: Option<Time>,
) -> anyhow::Result<()> {
    let s = store.borrow();
    let census_already_written = last_state_clock == Some(clock);
    if !census_already_written {
        logger.record_request_state(state_agg(&s, clock));
    }
    for (id, rec) in s.iter_arrived() {
        if !rec.lifecycle.completed {
            logger.record_request_slo(slo_entry(id, clock, rec));
        }
    }
    Ok(())
}

/// Aggregate the admitted set into one `request_state` row: cumulative prefill /
/// decode tokens (the analyzer diffs these between ticks for per-segment
/// throughput) plus admitted/completed counts (diagnostics). O(admitted) via
/// the store's compact admitted-id index — the only per-tick scan the snapshot
/// needs now that rows are not per-request.
fn state_agg(store: &RequestStore, now: Time) -> RequestStateEntry {
    let mut prefill_tokens_cum = 0u64;
    let mut decode_tokens_cum = 0u64;
    let mut n_admitted = 0u64;
    let mut n_completed = 0u64;
    for (_id, rec) in store.iter_admitted() {
        prefill_tokens_cum += rec.progress.prefill_tokens_processed as u64;
        decode_tokens_cum += rec.progress.output_tokens_emitted as u64;
        n_admitted += 1;
        if rec.lifecycle.completed {
            n_completed += 1;
        }
    }
    RequestStateEntry {
        logging_time_ms: now.as_ms(),
        prefill_tokens_cum,
        decode_tokens_cum,
        n_admitted,
        n_completed,
    }
}

fn slo_entry(id: RequestId, now: Time, rec: &RequestRecord) -> RequestSloEntry {
    // Per-token array only when it was logged (empty otherwise) — feeds the
    // `slo-detailed` ITL. The `slo-general` scalars below are computed from the
    // always-tracked first/last token times + count, so they survive the array
    // being off.
    let times_ms: Vec<f32> = rec
        .telemetry
        .output_times
        .iter()
        .map(|t| t.as_ms() as f32)
        .collect();
    let first_ms = rec.telemetry.first_output_time.map(|time| time.as_ms());
    let last_ms = rec.telemetry.last_output_time.map(|time| time.as_ms());
    // The client's clock: from the send time when a front end held the request.
    let sent_ms = rec.request.core.sent_or_arrival_time().as_ms();
    let ttft_ms = first_ms.map(|first_time| (first_time - sent_ms) as f32);
    let finish_decode_time_ms = last_ms.map(|l| l as f32);
    // Mean inter-token gap = total decode span / number of gaps (tokens − 1).
    let tpot_mean_ms = match (first_ms, last_ms) {
        (Some(first_time), Some(last_time)) if rec.progress.output_tokens_emitted > 1 => Some(
            ((last_time - first_time) / (rec.progress.output_tokens_emitted - 1) as f64) as f32,
        ),
        _ => None,
    };
    // Stage-transition timeline → four parallel arrays. `rec.lifecycle.stage_log` is empty
    // when `io.log_stage_transitions` is off (`record_stage` never appended), so
    // this is a no-op unpack in that case.
    let n_stages = rec.lifecycle.stage_log.len();
    let mut stage_times_ms = Vec::with_capacity(n_stages);
    let mut stage_codes = Vec::with_capacity(n_stages);
    let mut stage_pool_ids = Vec::with_capacity(n_stages);
    let mut stage_worker_ids = Vec::with_capacity(n_stages);
    for ev in &rec.lifecycle.stage_log {
        stage_times_ms.push(ev.time.as_ms() as f32);
        stage_codes.push(ev.code);
        stage_pool_ids.push(ev.pool.0);
        stage_worker_ids.push(ev.worker.0);
    }
    RequestSloEntry {
        request_id: id.0,
        logging_time_ms: now.as_ms(),
        completed: rec.lifecycle.completed,
        arrival_time_ms: sent_ms,
        declared_ttft_slo_ms: rec
            .request
            .core
            .slo
            .ttft_slo
            .map(|time| time.as_ms() as f32),
        declared_tpot_slo_ms: rec
            .request
            .core
            .slo
            .tpot_slo
            .map(|time| time.as_ms() as f32),
        declared_e2e_slo_ms: rec.request.core.slo.e2e_slo.map(|time| time.as_ms() as f32),
        output_token_times_ms: times_ms,
        ttft_ms,
        num_output_tokens: rec.progress.output_tokens_emitted,
        speculative_progress: rec.telemetry.speculative.as_deref().cloned(),
        tpot_mean_ms,
        finish_decode_time_ms,
        prefill_processed: rec.progress.prefill_tokens_processed,
        stage_times_ms,
        stage_codes,
        stage_pool_ids,
        stage_worker_ids,
        declared_prefix_tokens: rec.request.definition.session.declared_prefix_tokens(),
        prefix_cache_hit_tokens: rec.telemetry.prefix_cache_hit_tokens,
        fresh_prompt_tokens: rec.request.definition.prompt_tokens,
        target_output_tokens: rec.request.definition.target_output_tokens,
        retraction_count: rec.telemetry.retraction_count,
        reprocessed_prefill_output_tokens_before: rec
            .telemetry
            .reprocessed_prefills
            .iter()
            .map(|episode| episode.output_tokens_before)
            .collect(),
        reprocessed_prefill_prefix_hit_tokens: rec
            .telemetry
            .reprocessed_prefills
            .iter()
            .map(|episode| episode.prefix_cache_hit_tokens)
            .collect(),
        reprocessed_prefill_processed_tokens: rec
            .telemetry
            .reprocessed_prefills
            .iter()
            .map(|episode| episode.prefill_tokens_processed)
            .collect(),
        reprocessed_prefill_completed: rec
            .telemetry
            .reprocessed_prefills
            .iter()
            .map(|episode| episode.completed)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::{PoolId, RequestStore, SessionInput, SloContract, UnifiedStage, WorkerId};
    use crate::orchestrator::{
        DpPlacementPolicy, SimpleDpConfig, SimpleDpFlow, SimpleDpPoolConfig, UnifiedWorkerFactory,
    };
    use crate::sim::frontend::{ArrivalSchedule, CapacityLimit, InputFileSchema};
    use crate::sim::frontend::{ServerFrontEnd, TraceFrontend};
    use crate::test_helpers::{text_request, FakeModel};
    use crate::worker::{build_whole_prompt_worker, WorkerConfig};
    use std::cell::RefCell;
    use std::io::Write;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::Arc;

    #[test]
    fn ttft_and_arrival_count_from_the_send_time_behind_a_front_end() {
        // Sent at 0, out of the front end at 600 ms, first token at 700 ms.
        let mut request = text_request(RequestId(0), 10, 2, Time::from_ms(600.0));
        request.core.sent_time = Some(Time::ZERO);
        let mut record = RequestRecord::from_request(request);
        record.record_first_token(Time::from_ms(700.0), false);

        let row = slo_entry(RequestId(0), Time::from_ms(700.0), &record);
        assert_eq!(row.ttft_ms, Some(700.0));
        assert_eq!(row.arrival_time_ms, 0.0);
    }

    #[test]
    fn without_a_send_time_ttft_counts_from_arrival() {
        let mut record =
            RequestRecord::from_request(text_request(RequestId(0), 10, 2, Time::from_ms(600.0)));
        record.record_first_token(Time::from_ms(700.0), false);

        let row = slo_entry(RequestId(0), Time::from_ms(700.0), &record);
        assert_eq!(row.ttft_ms, Some(100.0));
        assert_eq!(row.arrival_time_ms, 600.0);
    }

    fn write_trace_with_output_len(dir: &std::path::Path, n: u32, output_len: u32) -> PathBuf {
        let path = dir.join("trace.csv");
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "id,input_len,output_len,arrival_time").unwrap();
        for id in 0..n {
            writeln!(f, "{id},8,{output_len},0.0").unwrap();
        }
        path
    }

    fn write_trace(dir: &std::path::Path, n: u32) -> PathBuf {
        write_trace_with_output_len(dir, n, 3)
    }

    #[test]
    fn every_n_fires_on_first_then_each_nth_call() {
        let mut e = EveryN::new(3);
        let fires: Vec<bool> = (0..7).map(|_| e.fire()).collect();
        // Fires on call 0 (t=0 baseline), then every 3rd call.
        assert_eq!(fires, vec![true, false, false, true, false, false, true]);
    }

    #[test]
    fn tick_cfg_samples_request_state_every_ten_seconds() {
        let cfg = TickCfg::new(60_000.0, false, 100);

        assert_eq!(cfg.snapshot_dt, Time::from_ms(10_000.0));
    }

    #[test]
    fn a_decode_tail_longer_than_a_watchdog_sample_is_not_stuck() {
        // One request decoding 300 tokens at 500 ms per iteration: 150 s after
        // the trace is exhausted with no completion or admission, longer than one
        // 100 s watchdog sample. Its emitted tokens are the progress.
        let dir = tempfile::tempdir().unwrap();
        let trace = write_trace_with_output_len(dir.path(), 1, 300);
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(500.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "main",
            build_whole_prompt_worker::<FakeModel>,
        );
        let cfg = SimpleDpConfig {
            dp_pool: SimpleDpPoolConfig {
                pool: PoolId(0),
                num_workers: 1,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
        };
        let mut flow = SimpleDpFlow::new(cfg, factory);
        let mut frontend = TraceFrontend::load(
            &[trace],
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::trace_timed(1.0).unwrap(),
            CapacityLimit::unlimited(),
        )
        .unwrap();
        let mut logger = LoggerSession::open(dir.path(), true, false);

        let summary = run_sim(
            &mut flow,
            &store,
            &mut frontend,
            &mut logger,
            &TickCfg::new(1000.0, true, 1000),
        )
        .unwrap();
        assert_eq!(summary.cause, TerminationCause::DrainComplete);
        assert_eq!(summary.decode_tokens, 300);
        assert!(summary.sim_ms > WATCHDOG_SAMPLE_MS);
    }

    /// Completes each arrival, but nothing before `opens`: 5 ms as a worker that
    /// waits to fill a batch or for a tier read, never as a deadlock.
    struct LateFlow {
        opens: Time,
        store: SharedRequests,
        waiting: Vec<RequestId>,
        cluster: crate::worker::SharedGpuCluster,
    }

    impl Flow for LateFlow {
        fn on_arrival(&mut self, req: common::Request) {
            self.waiting.push(req.core.id);
            self.store.borrow_mut().insert(req);
        }

        fn tick(&mut self, now: Time) -> Vec<OrchAction> {
            assert!(now < Time::from_ms(1e6), "the stall is never detected");
            if now < self.opens {
                return Vec::new();
            }
            self.waiting
                .drain(..)
                .map(|req| OrchAction::Complete { req })
                .collect()
        }

        fn cluster(&self) -> &crate::worker::SharedGpuCluster {
            &self.cluster
        }
    }

    /// How a run of `requests` rows, all due at 0 and `cap` at a time, ends on a
    /// [`LateFlow`].
    fn ends_as(
        requests: u32,
        cap: CapacityLimit,
        opens: Time,
        front_end: Option<ServerFrontEnd>,
    ) -> TerminationCause {
        let dir = tempfile::tempdir().unwrap();
        let trace = write_trace(dir.path(), requests);
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let mut flow = LateFlow {
            opens,
            store: Rc::clone(&store),
            waiting: Vec::new(),
            cluster: Rc::new(RefCell::new(crate::worker::GpuCluster::new(
                crate::worker::CostSource::analytic(1.0),
            ))),
        };
        let mut frontend = TraceFrontend::load(
            &[trace],
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::trace_timed(1.0).unwrap(),
            cap,
        )
        .unwrap()
        .with_server_front_end(front_end)
        .unwrap();
        let mut logger = LoggerSession::open(dir.path(), false, false);
        let cfg = TickCfg::new(1000.0, true, 10_000);
        run_sim(&mut flow, &store, &mut frontend, &mut logger, &cfg)
            .unwrap()
            .cause
    }

    /// Catches a watchdog whose first sample already counts as a stall: the
    /// trace can be exhausted before any request has started.
    #[test]
    fn a_trace_exhausted_before_any_request_starts_is_not_stuck() {
        assert_eq!(
            ends_as(1, CapacityLimit::unlimited(), Time::from_ms(5.0), None),
            TerminationCause::DrainComplete
        );
    }

    #[test]
    fn cpu_work_outlasting_the_watchdog_is_not_a_stall() {
        let slow = ServerFrontEnd::parse(Some(1), 3.0 * WATCHDOG_SAMPLE_MS, 0.0).unwrap();
        assert_eq!(
            ends_as(1, CapacityLimit::unlimited(), Time::ZERO, slow),
            TerminationCause::DrainComplete
        );
    }

    /// Catches a watchdog that waits for the trace to be exhausted: a run held
    /// at its concurrency cap never gets there once it stalls.
    #[test]
    fn a_stall_at_the_concurrency_cap_is_stuck() {
        let never = Time::from_ms(1e9);
        let cap = CapacityLimit::parse(Some(1)).unwrap();
        assert_eq!(ends_as(2, cap, never, None), TerminationCause::Stuck);
        assert_eq!(
            ends_as(2, CapacityLimit::unlimited(), never, None),
            TerminationCause::Stuck
        );
    }

    #[test]
    fn end_to_end_completes_and_writes_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let trace = write_trace(dir.path(), 4);

        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            // This test asserts the per-token array length, so opt into it.
            WorkerConfig {
                log_output_token_times: true,
                ..WorkerConfig::default()
            },
            None,
            "test-gpu".to_string(),
            "main",
            build_whole_prompt_worker::<FakeModel>,
        );
        let cfg = SimpleDpConfig {
            dp_pool: SimpleDpPoolConfig {
                pool: PoolId(0),
                num_workers: 2,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
        };
        let mut flow = SimpleDpFlow::new(cfg, factory);
        let mut frontend = TraceFrontend::load(
            &[trace],
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::trace_timed(1.0).unwrap(),
            CapacityLimit::unlimited(),
        )
        .unwrap();
        let mut logger = LoggerSession::open(dir.path(), true, false);

        let summary = run_sim(
            &mut flow,
            &store,
            &mut frontend,
            &mut logger,
            &TickCfg::new(5000.0, true, 100),
        )
        .unwrap();
        assert_eq!(summary.cause, TerminationCause::DrainComplete);
        assert_eq!(summary.requests_finished, 4);
        assert_eq!(summary.decode_tokens, 12); // 4 requests × 3 output tokens
        assert!(summary.total_tok_s > 0.0);
        // 2 workers × 1 GPU each (UnifiedWorkerFactory above), so per-gpu = half.
        assert_eq!(summary.num_gpus, 2);
        assert_eq!(summary.total_tok_s_per_gpu, summary.total_tok_s / 2.0);

        // Every request finished: 3 output tokens each.
        let s = store.borrow();
        for id in 0..4u32 {
            let r = &s[RequestId(id)];
            assert!(r.lifecycle.completed, "req {id} should complete");
            assert_eq!(r.progress.output_tokens_emitted, 3);
            assert_eq!(r.telemetry.output_times.len(), 3);
        }
        drop(s);

        // Both per-request parquet files exist with rows.
        let raw = dir.path().join("raw");
        let slo = raw.join("request_slo.parquet");
        let state = raw.join("request_state.parquet");
        assert!(slo.exists(), "request_slo.parquet missing");
        assert!(state.exists(), "request_state.parquet missing");
        assert_eq!(parquet_rows(&slo), 4, "one slo row per completed request");
    }

    #[test]
    fn single_token_request_writes_one_completed_slo_row() {
        let dir = tempfile::tempdir().unwrap();
        let trace = write_trace_with_output_len(dir.path(), 1, 1);
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        let factory = UnifiedWorkerFactory::new(
            Arc::new(FakeModel::for_ms(1.0)),
            Rc::clone(&store),
            WorkerConfig::default(),
            None,
            "test-gpu".to_string(),
            "main",
            build_whole_prompt_worker::<FakeModel>,
        );
        let cfg = SimpleDpConfig {
            dp_pool: SimpleDpPoolConfig {
                pool: PoolId(0),
                num_workers: 1,
                placement: DpPlacementPolicy::RoundRobin,
                sticky_sessions: false,
            },
        };
        let mut flow = SimpleDpFlow::new(cfg, factory);
        let mut frontend = TraceFrontend::load(
            &[trace],
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::trace_timed(1.0).unwrap(),
            CapacityLimit::unlimited(),
        )
        .unwrap();
        let mut logger = LoggerSession::open(dir.path(), false, false);

        let summary = run_sim(
            &mut flow,
            &store,
            &mut frontend,
            &mut logger,
            &TickCfg::new(5000.0, true, 100),
        )
        .unwrap();

        assert_eq!(summary.requests_finished, 1);
        assert!(store.borrow()[RequestId(0)].lifecycle.completed);
        assert_eq!(
            parquet_rows(&dir.path().join("raw/request_slo.parquet")),
            1,
            "completion and sim-end flush must not duplicate the SLO row",
        );
    }

    #[test]
    fn finalize_preserves_never_admitted_request_stage_log() {
        use arrow_array::{Array, Float32Array, ListArray, UInt16Array, UInt32Array};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let dir = tempfile::tempdir().unwrap();
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        {
            let mut s = store.borrow_mut();
            let mut request = text_request(RequestId(0), 8, 2, Time::ZERO);
            request.definition.session = SessionInput::Session {
                session_id: 7,
                session_start_time: Time::ZERO,
                declared_prefix_tokens: 100,
                prefix_source: None,
            };
            request.core.slo = SloContract {
                ttft_slo: Some(Time::from_ms(300.0)),
                tpot_slo: None,
                e2e_slo: Some(Time::from_ms(1200.0)),
            };
            s.insert(request);
            s[RequestId(0)].record_stage(
                Time::ZERO,
                UnifiedStage::Pending as u16,
                PoolId(0),
                WorkerId(0),
                true,
            );
        }
        assert_eq!(store.borrow().num_admitted(), 0);

        let mut logger = LoggerSession::open(dir.path(), false, true);
        finalize(&store, &mut logger, Time::from_ms(10.0), None).unwrap();
        logger.close();

        let slo_path = dir.path().join("raw/request_slo.parquet");
        let batch =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(slo_path).unwrap())
                .unwrap()
                .build()
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
        assert_eq!(batch.num_rows(), 1);
        let request_ids = batch
            .column_by_name("request_id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(request_ids.value(0), 0);
        let declared_prefix_tokens = batch
            .column_by_name("declared_prefix_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(declared_prefix_tokens.value(0), 100);
        let fresh_prompt_tokens = batch
            .column_by_name("fresh_prompt_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(fresh_prompt_tokens.value(0), 8);
        let declared_ttft_slo = batch
            .column_by_name("declared_ttft_slo_ms")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let declared_tpot_slo = batch
            .column_by_name("declared_tpot_slo_ms")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let declared_e2e_slo = batch
            .column_by_name("declared_e2e_slo_ms")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(declared_ttft_slo.value(0), 300.0);
        assert!(declared_tpot_slo.is_null(0));
        assert_eq!(declared_e2e_slo.value(0), 1200.0);
        let prefix_cache_hit_tokens = batch
            .column_by_name("prefix_cache_hit_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert!(
            prefix_cache_hit_tokens.is_null(0),
            "a request that never reached admission has no cache observation"
        );
        let stage_codes = batch
            .column_by_name("stage_codes")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let codes = stage_codes.value(0);
        let codes = codes.as_any().downcast_ref::<UInt16Array>().unwrap();
        assert_eq!(codes.values(), &[UnifiedStage::Pending as u16]);
    }

    fn parquet_rows(path: &std::path::Path) -> usize {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .map(|b| b.unwrap().num_rows())
            .sum()
    }
}
