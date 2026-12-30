//! Independent text requests through the serving CPU queue.

use super::*;

/// 1 µs per prompt token, no fixed cost: a request's front-end time in ms is
/// its whole prompt in thousands of tokens.
fn front_end(workers: u32) -> Option<ServerFrontEnd> {
    ServerFrontEnd::parse(Some(workers), 0.0, 1.0).unwrap()
}

/// A 5,000-token prompt sent at 0 ms, then a 10-token one at 1 ms.
fn big_then_small(dir: &std::path::Path) -> PathBuf {
    write_csv(
        dir,
        "fe.csv",
        "id,input_len,output_len,arrival_time\n\
         0,5000,2,0.0\n\
         1,10,2,1.0\n",
    )
}

#[test]
fn one_front_end_worker_holds_a_short_request_behind_a_long_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut fe = load_text(&[big_then_small(dir.path())], 1.0)
        .unwrap()
        .with_server_front_end(front_end(1))
        .unwrap();

    // Nothing reaches the engine before the long prompt is tokenized.
    assert_eq!(drain_pairs(&mut fe, 4.9), vec![]);
    assert_eq!(drain_pairs(&mut fe, 5.0), vec![(RequestId(0), 5.0)]);
    // The short one started only when the worker freed: 5 + 0.01 ms.
    assert_eq!(drain_pairs(&mut fe, 5.01), vec![(RequestId(1), 5.01)]);
    assert!(fe.exhausted());
}

#[test]
fn a_request_keeps_its_send_time_through_the_front_end() {
    let dir = tempfile::tempdir().unwrap();
    let mut fe = load_text(&[big_then_small(dir.path())], 1.0)
        .unwrap()
        .with_server_front_end(front_end(1))
        .unwrap();
    let mut sent = Vec::new();
    fe.drain_due(Time::from_ms(5.01), |request| {
        sent.push((
            request.core.id,
            request.core.arrival_time.as_ms(),
            request.core.sent_time.map(Time::as_ms),
        ))
    });
    assert_eq!(
        sent,
        vec![
            (RequestId(0), 5.0, Some(0.0)),
            (RequestId(1), 5.01, Some(1.0))
        ]
    );

    // Without a front end nothing is stamped: arrival is the send.
    let mut plain = load_text(&[big_then_small(dir.path())], 1.0).unwrap();
    plain.drain_due(Time::from_ms(0.0), |request| {
        assert_eq!(request.core.sent_time, None)
    });
}

#[test]
fn a_second_front_end_worker_lets_the_short_request_pass() {
    let dir = tempfile::tempdir().unwrap();
    let mut fe = load_text(&[big_then_small(dir.path())], 1.0)
        .unwrap()
        .with_server_front_end(front_end(2))
        .unwrap();

    assert_eq!(drain_pairs(&mut fe, 1.01), vec![(RequestId(1), 1.01)]);
    assert_eq!(drain_pairs(&mut fe, 5.0), vec![(RequestId(0), 5.0)]);
    assert!(fe.exhausted());
}

#[test]
fn the_front_end_tokenizes_the_cached_prefix_too() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_csv(
        dir.path(),
        "prefix.csv",
        "id,input_len,output_len,arrival_time,prefix_len\n0,10,2,0.0,990\n",
    );
    let mut fe = load_text(&[path], 1.0)
        .unwrap()
        .with_server_front_end(front_end(1))
        .unwrap();

    assert_eq!(drain_pairs(&mut fe, 0.99), vec![]);
    assert_eq!(drain_pairs(&mut fe, 1.0), vec![(RequestId(0), 1.0)]);
}

#[test]
fn a_client_permit_covers_tokenization_and_engine_work() {
    let dir = tempfile::tempdir().unwrap();
    let path = big_then_small(dir.path());
    let mut fe = TraceFrontend::load(
        &[path],
        &InputFileSchema::text_generation_independent(),
        open_loop(1.0),
        capped(1),
    )
    .unwrap()
    .with_server_front_end(front_end(2))
    .unwrap();

    // The second CPU is idle, but request 0 owns the sole client permit.
    assert!(drain_pairs(&mut fe, 1.5).is_empty());
    assert!(fe.time_releases_more(), "the CPU still has work");
    assert_eq!(drain_pairs(&mut fe, 5.0), [(RequestId(0), 5.0)]);
    assert!(!fe.time_releases_more(), "the engine holds the permit");
    fe.record_completion(RequestId(0), Time::from_ms(7.0));
    assert!(drain_pairs(&mut fe, 7.0).is_empty());
    let mut arrivals = Vec::new();
    fe.drain_due(Time::from_ms(7.01), |r| {
        arrivals.push((r.core.id, r.core.sent_time, r.core.arrival_time))
    });
    assert_eq!(
        arrivals,
        [(RequestId(1), Some(Time::from_ms(7.0)), Time::from_ms(7.01))]
    );
}

#[test]
fn zero_cost_with_one_permit_matches_direct_saturated_replay() {
    let dir = tempfile::tempdir().unwrap();
    let path = big_then_small(dir.path());
    let replay = |spec| {
        let mut fe = TraceFrontend::load(
            std::slice::from_ref(&path),
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::saturated(),
            capped(1),
        )
        .unwrap()
        .with_server_front_end(spec)
        .unwrap();
        let mut rows = Vec::new();
        fe.drain_due(Time::ZERO, |r| rows.push(r.core));
        assert_eq!(rows.len(), 1);
        fe.record_completion(RequestId(0), Time::from_ms(10.0));
        fe.drain_due(Time::from_ms(10.0), |r| rows.push(r.core));
        assert_eq!(rows[1].arrival_time, Time::from_ms(10.0));
        rows
    };
    assert_eq!(
        replay(None),
        replay(ServerFrontEnd::parse(Some(2), 0.0, 0.0).unwrap())
    );
}

#[test]
fn the_cpu_fifo_keeps_permits_and_the_send_time_of_each_released_batch() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_csv(
        dir.path(),
        "cap.csv",
        "id,input_len,output_len,arrival_time\n0,1000,2,0\n1,1000,2,20\n2,1000,2,40\n3,1000,2,60\n",
    );
    let mut fe = TraceFrontend::load(
        &[path],
        &InputFileSchema::text_generation_independent(),
        ArrivalSchedule::saturated(),
        capped(2),
    )
    .unwrap()
    .with_server_front_end(front_end(1))
    .unwrap();
    // A single FIFO worker serializes the two requests sent together.
    let mut arrivals = Vec::new();
    for now in [0.0, 2.0, 4.0] {
        fe.drain_due(Time::from_ms(now), |r| {
            arrivals.push((
                r.core.sent_time.unwrap().as_ms(),
                r.core.arrival_time.as_ms(),
            ))
        });
    }
    assert_eq!(arrivals, [(0.0, 1.0), (0.0, 2.0)]);
    for id in [0, 1] {
        fe.record_completion(RequestId(id), Time::from_ms(6.0));
    }
    assert!(drain_pairs(&mut fe, 6.0).is_empty());
    fe.drain_due(Time::from_ms(8.0), |r| {
        arrivals.push((
            r.core.sent_time.unwrap().as_ms(),
            r.core.arrival_time.as_ms(),
        ))
    });
    assert_eq!(&arrivals[2..], [(6.0, 7.0), (6.0, 8.0)]);
}

#[test]
fn cached_and_parsed_traces_agree_on_send_and_cpu_completion_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_csv(
        dir.path(),
        "cached.csv",
        "id,input_len,output_len,arrival_time,prefix_len\n0,10,2,0,4990\n1,10,2,2,0\n",
    );
    let policy = cache::Policy::On {
        dir: Some(dir.path().join("cache")),
        rebuild: false,
    };
    for mapped in [false, true] {
        let mut fe = super::super::load_text(
            std::slice::from_ref(&path),
            &InputFileSchema::text_generation_independent(),
            open_loop(2.0),
            uncapped(),
            &policy,
            TraceRepeat::ONCE,
        )
        .unwrap()
        .with_server_front_end(ServerFrontEnd::parse(Some(2), 0.5, 1.0).unwrap())
        .unwrap();
        assert_eq!(fe.cached.is_some(), mapped);
        let mut arrivals = Vec::new();
        fe.drain_due(Time::from_ms(10.0), |r| {
            arrivals.push((
                r.core.id,
                r.core.sent_time.unwrap().as_ms(),
                r.core.arrival_time.as_ms(),
            ))
        });
        assert_eq!(
            arrivals,
            [(RequestId(1), 1.0, 1.51), (RequestId(0), 0.0, 5.5)]
        );
    }
}

#[test]
fn no_front_end_leaves_releases_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let mut fe = load_text(&[big_then_small(dir.path())], 1.0)
        .unwrap()
        .with_server_front_end(None)
        .unwrap();

    assert_eq!(drain_pairs(&mut fe, 0.0), vec![(RequestId(0), 0.0)]);
    assert_eq!(drain_pairs(&mut fe, 1.0), vec![(RequestId(1), 1.0)]);
}

#[test]
fn front_end_settings_are_validated() {
    assert_eq!(ServerFrontEnd::parse(None, 0.0, 0.0).unwrap(), None);
    for (workers, fixed, per_token) in [
        (Some(0), 0.0, 1.0),
        (None, 1.0, 0.0),
        (None, 0.0, 2.3),
        (Some(1), -1.0, 0.0),
        (Some(1), 0.0, f64::NAN),
    ] {
        assert!(
            ServerFrontEnd::parse(workers, fixed, per_token).is_err(),
            "{workers:?} {fixed} {per_token}"
        );
    }
}

#[test]
fn a_front_end_is_refused_for_chained_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_csv(
        dir.path(),
        "sessions.csv",
        &format!("{SESSION_HEADER}0,8,2,0.0,7,0,0.0\n"),
    );
    let error = TraceFrontend::load(
        &[path],
        &declare("text_generation", &["session"]),
        open_loop(1.0),
        uncapped(),
    )
    .unwrap()
    .with_server_front_end(front_end(1))
    .unwrap_err()
    .to_string();
    assert!(error.contains("without sessions"), "{error}");
}

#[test]
fn a_saturated_cpu_queue_reads_only_one_head_per_worker() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_csv(
        dir.path(),
        "lookahead.csv",
        "id,input_len,output_len,arrival_time\n0,3000,2,0\n1,1000,2,0\n2,2000,2,0\n3,2000,2,0\n",
    );
    let mut fe = TraceFrontend::load(
        &[path],
        &InputFileSchema::text_generation_independent(),
        ArrivalSchedule::saturated(),
        uncapped(),
    )
    .unwrap()
    .with_server_front_end(front_end(2))
    .unwrap();
    assert!(drain_pairs(&mut fe, 0.0).is_empty());
    assert_eq!(fe.front_end.as_ref().unwrap().len(), 2);
    assert_eq!(drain_pairs(&mut fe, 1.0), [(RequestId(1), 1.0)]);
    assert_eq!(fe.front_end.as_ref().unwrap().len(), 2);
    // The second CPU finishes row 2 at the same time the first finishes
    // row 0. The tie goes to the earlier row.
    let mut rows = Vec::new();
    fe.drain_due(Time::from_ms(3.0), |r| {
        rows.push((r.core.id, r.core.sent_time, r.core.arrival_time))
    });
    assert_eq!(
        rows,
        [
            (RequestId(0), Some(Time::ZERO), Time::from_ms(3.0)),
            (RequestId(2), Some(Time::ZERO), Time::from_ms(3.0)),
        ]
    );
}
