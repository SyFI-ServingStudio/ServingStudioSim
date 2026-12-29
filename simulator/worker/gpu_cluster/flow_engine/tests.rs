use super::*;

const LATENCY: u64 = 30_000;

fn ns(t: u64) -> Time {
    Time::from_ns(t)
}

/// One link each side: the flow alone fills both ports.
fn pair(at: u64, send: u32, recv: u32, work: u64) -> FlowSpec {
    FlowSpec {
        at: ns(at),
        latency: ns(LATENCY),
        work: ns(work),
        ports: vec![(send, ns(work)), (recv, ns(work))],
    }
}

/// Landing time of each spec, in submission order.
fn run(specs: &[FlowSpec]) -> Vec<u64> {
    let mut engine = FlowEngine::new();
    let ids: Vec<FlowId> = specs
        .iter()
        .map(|spec| engine.submit(spec.clone()))
        .collect();
    let mut landed = vec![0; specs.len()];
    while let Some(flow) = engine.step(ns(u64::MAX - 1)) {
        let i = ids.iter().position(|&id| id == flow.id).unwrap();
        landed[i] = flow.landed.as_ns();
    }
    landed
}

/// xorshift64: deterministic pseudo-random draws.
struct Draw(u64);

impl Draw {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn a_flow_on_idle_ports_takes_its_uncontended_time() {
    assert_eq!(
        run(&[pair(17, 0, 1, 16_500_001)]),
        [17 + 16_500_001 + LATENCY]
    );
    // Flows apart in ports or in time never touch each other.
    let specs = [
        pair(0, 0, 10, 1_000_003),
        pair(5, 1, 11, 2_000_001),
        pair(1_000_003, 0, 10, 777),
    ];
    assert_eq!(
        run(&specs),
        [
            1_000_003 + LATENCY,
            5 + 2_000_001 + LATENCY,
            1_000_780 + LATENCY
        ]
    );
}

#[test]
fn equal_flows_on_one_link_all_land_after_their_summed_work() {
    for n in [2u64, 3, 7, 32] {
        let work = 1_000_000;
        let specs: Vec<FlowSpec> = (0..n).map(|i| pair(0, 0, 10 + i as u32, work)).collect();
        assert_eq!(run(&specs), vec![n * work + LATENCY; n as usize]);
    }
}

#[test]
fn unequal_flows_on_one_link_follow_processor_sharing() {
    // Sorted works w1 ≤ w2 ≤ …: flow k ends when every flow has sent
    // min(w, wk), i.e. at Σ_j min(w_j, w_k).
    let works = [1_000_000u64, 2_500_000, 4_000_000, 9_000_000];
    let specs: Vec<FlowSpec> = works
        .iter()
        .enumerate()
        .map(|(i, &work)| pair(0, i as u32, 100, work))
        .collect();
    for (landed, &work) in run(&specs).into_iter().zip(&works) {
        let expected: u64 = works.iter().map(|&w| w.min(work)).sum::<u64>() + LATENCY;
        assert!(landed.abs_diff(expected) <= 2, "{landed} vs {expected}");
    }
}

#[test]
fn a_flow_held_elsewhere_leaves_its_share_to_others() {
    // Flows 0 to 2 share sender 0 and get a third each; flow 3 shares only
    // receiver 10 with flow 0 and gets the other two thirds of it.
    let mut engine = FlowEngine::new();
    let ids: Vec<FlowId> = [(0, 10), (0, 11), (0, 12), (1, 10)]
        .iter()
        .map(|&(s, r)| engine.submit(pair(0, s, r, 6_000_000)))
        .collect();
    assert!(engine.step(Time::ZERO).is_none());
    let speeds: Vec<f64> = ids.iter().map(|id| engine.flow(id.0).speed).collect();
    for (speed, expected) in speeds
        .iter()
        .zip([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0])
    {
        assert!((speed - expected).abs() < 1e-12, "{speeds:?}");
    }
}

#[test]
fn a_fast_side_uses_only_its_part_of_the_port() {
    // An 8-link sender feeding 1-link receivers: each flow uses 1/8 of it, so
    // eight run at full speed and sixteen at half.
    let flow = |recv: u32| FlowSpec {
        at: Time::ZERO,
        latency: Time::ZERO,
        work: ns(8_000_000),
        ports: vec![(0, ns(1_000_000)), (recv, ns(8_000_000))],
    };
    let eight: Vec<FlowSpec> = (1..9).map(flow).collect();
    assert_eq!(run(&eight), [8_000_000; 8]);
    let sixteen: Vec<FlowSpec> = (1..17).map(flow).collect();
    assert_eq!(run(&sixteen), [16_000_000; 16]);
}

/// A seeded stream of flows over few ports, with partial loads.
fn random_flows(seed: u64, count: usize, partial: bool) -> Vec<FlowSpec> {
    let mut draw = Draw(seed);
    (0..count)
        .map(|_| {
            let work = 1 + draw.below(5_000_000);
            let side = match partial {
                true => 1 + draw.below(work),
                false => work,
            };
            let (send, recv) = (draw.below(6) as u32, 6 + draw.below(4) as u32);
            let ports = match draw.below(2) {
                0 => vec![(send, ns(work)), (recv, ns(side))],
                _ => vec![(send, ns(side)), (recv, ns(work))],
            };
            FlowSpec {
                at: ns(draw.below(40_000_000)),
                latency: ns(draw.below(50_000)),
                work: ns(work),
                ports,
            }
        })
        .collect()
}

/// Between events: capacity holds at every port, and every flow is at full
/// speed or has a saturated port where no other flow is faster (the max-min
/// criterion). Over the run each flow does exactly its work.
#[test]
fn random_flows_conserve_work_and_capacity_and_share_max_min_fairly() {
    for (seed, partial) in [(1u64, false), (2, true), (3, true), (4, false), (5, true)] {
        let specs = random_flows(seed, 400, partial);
        let mut engine = FlowEngine::new();
        let ids: Vec<FlowId> = specs.iter().map(|s| engine.submit(s.clone())).collect();
        let mut done = vec![0.0f64; specs.len()];
        let mut live: Vec<Option<usize>> = (0..specs.len()).map(Some).collect();
        let mut landed = 0;
        let mut contended = 0;
        while landed < specs.len() {
            let from = engine.now;
            let speeds: Vec<(usize, f64)> = engine
                .active
                .iter()
                .map(|&slot| (live[slot as usize].unwrap(), engine.flow(slot).speed))
                .collect();
            for (p, port) in engine.ports.iter().enumerate() {
                let used: f64 = port
                    .active
                    .iter()
                    .map(|&slot| {
                        let flow = engine.flow(slot);
                        let usage = flow.usage.iter().find(|u| u.0 == p as u32).unwrap().1;
                        flow.speed * usage
                    })
                    .sum();
                assert!(used <= 1.0 + 1e-9, "port {p} carries {used}");
            }
            for &slot in &engine.active {
                let flow = engine.flow(slot);
                if flow.speed == 1.0 {
                    continue;
                }
                contended += 1;
                assert!(flow.speed > 0.0, "starved");
                assert!(flow.usage.iter().any(|&(p, _)| {
                    let on = &engine.ports[p as usize].active;
                    let used: f64 = on
                        .iter()
                        .map(|&o| {
                            let o = engine.flow(o);
                            o.speed * o.usage.iter().find(|u| u.0 == p).unwrap().1
                        })
                        .sum();
                    used > 1.0 - 1e-9
                        && on
                            .iter()
                            .all(|&o| engine.flow(o).speed <= flow.speed + 1e-9)
                }));
            }
            let until = engine.next;
            let landing = engine.step(until);
            for (i, speed) in speeds {
                done[i] += speed * (engine.now - from).as_ns() as f64;
            }
            if let Some(flow) = landing {
                let i = live[flow.id.index()].take().unwrap();
                assert_eq!(ids[i], flow.id);
                assert_eq!(flow.landed, flow.work_end + specs[i].latency);
                assert!(flow.landed >= specs[i].at + specs[i].solo());
                landed += 1;
            }
        }
        assert!(contended > 100, "the streams must contend");
        for (spec, done) in specs.iter().zip(&done) {
            let work = spec.work.as_ns() as f64;
            // One rounding of at most 1 ns at each change of speed.
            assert!((done - work).abs() < 50.0, "did {done} of {work}");
        }
    }
}

#[test]
fn a_large_flow_keeps_its_share_under_a_stream_of_small_ones() {
    // One small flow at a time, back to back, on the large flow's receiver:
    // the large one always holds at least half the link.
    let mut specs = vec![pair(0, 0, 100, 10_000_000)];
    specs.extend((0..200u64).map(|i| pair(i * 200_000, 1 + (i % 2) as u32, 100, 100_000)));
    let landed = run(&specs)[0];
    assert!(landed <= 2 * 10_000_000 + LATENCY, "landed at {landed}");
}

#[test]
fn simultaneous_starts_do_not_depend_on_submission_order() {
    for (partial, tolerance) in [(false, 0), (true, 1)] {
        let mut specs = random_flows(11, 60, partial);
        for spec in &mut specs {
            spec.at = ns(5);
        }
        let forward = run(&specs);
        specs.reverse();
        let mut backward = run(&specs);
        backward.reverse();
        for (a, b) in forward.iter().zip(&backward) {
            assert!(a.abs_diff(*b) <= tolerance, "{a} vs {b}");
        }
    }
}

#[test]
fn a_start_in_the_past_counts_only_while_its_ports_were_idle() {
    let mut engine = FlowEngine::new();
    assert!(engine.step(ns(100_000)).is_none());
    // Idle since before: as if submitted in time, even when already over.
    engine.submit(pair(60_000, 0, 10, 1_000));
    assert_eq!(engine.step(ns(100_000)).map(|f| f.landed), Some(ns(91_000)));
    // Port 0 was busy to 61,000: starts then.
    engine.submit(pair(60_500, 0, 11, 1_000));
    assert_eq!(engine.step(ns(100_000)).map(|f| f.landed), Some(ns(92_000)));
    // A port in use: from the engine's clock, sharing.
    engine.submit(pair(90_000, 2, 12, 20_000));
    assert!(engine.step(ns(100_000)).is_none());
    engine.submit(pair(95_000, 2, 13, 5_000));
    // Alone 10,000 of 20,000 done by 100,000; both at half speed until the
    // second's 5,000 are through at 110,000, the first's last 5,000 at 115,000.
    let landed = |engine: &mut FlowEngine| engine.step(ns(1_000_000)).unwrap().landed;
    assert_eq!(landed(&mut engine), ns(110_000 + LATENCY));
    assert_eq!(landed(&mut engine), ns(115_000 + LATENCY));
}

#[test]
fn the_earliest_landing_never_passes_the_landing() {
    for seed in 21..26 {
        let specs = random_flows(seed, 200, true);
        let mut engine = FlowEngine::new();
        let mut bounds = vec![Time::ZERO; specs.len()];
        let ids: Vec<FlowId> = specs.iter().map(|s| engine.submit(s.clone())).collect();
        let mut live = vec![true; specs.len()];
        for tick in 0..400u64 {
            while let Some(flow) = engine.step(ns(tick * 1_000_000)) {
                let i = flow.id.index();
                live[i] = false;
                assert!(bounds[i] <= flow.landed, "{:?} > {flow:?}", bounds[i]);
            }
            for (i, &id) in ids.iter().enumerate().filter(|&(i, _)| live[i]) {
                bounds[i] = bounds[i].max(engine.earliest_landing(id));
            }
        }
        assert!(live.iter().all(|live| !live));
    }
}

#[test]
fn a_flow_without_work_lands_after_its_latency_and_uses_no_port() {
    let empty = FlowSpec {
        at: ns(10),
        latency: ns(500),
        work: Time::ZERO,
        ports: vec![(0, Time::ZERO), (1, Time::ZERO)],
    };
    let landed = run(&[pair(0, 0, 1, 1_000_000), empty]);
    assert_eq!(landed, [1_000_000 + LATENCY, 510]);
}

/// A PD decode on the engine: an early hand-off's last chunk leaves the
/// prefill's link at the first token, not at the decode's next formation, and
/// shares that link with the transfer already on it.
#[test]
fn an_early_hand_offs_remainder_starts_at_the_first_token_and_shares_its_link() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use common::{
        AcceptanceProfile, DecodingStrategy, PdStage, PoolId, RequestId, WorkerId,
    };
    use crate::test_helpers::{prefilled_store, FakeSpeculativeModel};
    use crate::worker::iter_worker::IterWorker;
    use crate::worker::types::{PdDecodeMsg, WorkerConfig};
    use crate::worker::workers::iter::build_pd_speculative_decode_worker;
    use crate::worker::{CostSource, GpuCluster, KvSource};

    let (request, prefill, ms) = (RequestId(0), WorkerId(9), Time::from_ms);
    // 100 bytes per ms on each link.
    let cluster = Rc::new(RefCell::new(GpuCluster::new(CostSource::analytic(1e-4))));
    let store = prefilled_store(&[(0, 200, 5)]);
    {
        let record = &mut store.borrow_mut()[request];
        record.request.definition.decoding = DecodingStrategy::Speculative {
            accept_rate: AcceptanceProfile::Uniform(1.0),
        };
        record.telemetry.first_output_time = None;
    }
    let mut decode = build_pd_speculative_decode_worker(
        WorkerId(0),
        "decode",
        Arc::new(FakeSpeculativeModel {
            ms: 1.0,
            dp_groups: 1,
            draft_tokens: 3,
        }),
        Rc::clone(&store),
        WorkerConfig {
            attn_kv_bytes: 1_000,
            max_batch_tokens: Some(256),
            speculative_draft_tokens: 3,
            speculative_acceptance_seed: Some(3),
            ..WorkerConfig::default()
        },
        None,
        PoolId(1),
        "test-gpu",
        Rc::clone(&cluster),
    );
    let (sender, elsewhere) = {
        let mut cluster = cluster.borrow_mut();
        (
            cluster.register_comm_group(1_000, 1, "prefill", prefill.0),
            cluster.register_comm_group(1_001, 1, "other", 10),
        )
    };
    let held = |bytes| KvSource::Slices(vec![(sender, bytes)].into());
    let mut events = Vec::new();

    // All but the last 50 bytes, pulled alone over [0, 1.5) ms.
    decode.enqueue(PdDecodeMsg::EarlyHandoff {
        req: request,
        source: Some(held(150)),
        tokens: 200,
        prefill_worker: prefill,
        reservable: true,
    });
    decode.tick(ms(0.0), &mut events);
    // Another 100 bytes on the prefill's link from 2 ms; alone it lands at 3 ms.
    let other = cluster
        .borrow_mut()
        .submit_transfer(ms(2.0), sender, elsewhere, 100, "other", "");
    // The prefill ends at 2.3 ms. The decode forms its next step at 4 ms only.
    store.borrow_mut()[request].telemetry.first_output_time = Some(ms(2.3));
    decode.enqueue(PdDecodeMsg::Handoff {
        req: request,
        source: held(200),
        tokens: 200,
        prefill_worker: prefill,
    });
    {
        let cluster = cluster.borrow();
        let rest = cluster.flows.iter().flatten().find(|f| f.tag == "final");
        let rest = rest.expect("the remainder is on its way before the decode's next step");
        assert_eq!((rest.submitted, rest.solo), (ms(2.3), ms(0.5)));
    }
    // From 2.3 ms the two share the link: 50 bytes each by 3.3 ms, then the
    // other's last 20 alone.
    assert_eq!(cluster.borrow_mut().landed(other, ms(3.9)), Some(ms(3.5)));
    decode.tick(ms(4.0), &mut events);
    let store = store.borrow();
    let entered = |stage: PdStage| {
        let mut log = store[request].lifecycle.stage_log.iter();
        log.find(|event| event.code == stage as u16)
            .map(|event| event.time)
    };
    assert_eq!(entered(PdStage::PendingDecode), Some(ms(3.3)));
    assert_eq!(entered(PdStage::Decode), Some(ms(4.0)));
}
