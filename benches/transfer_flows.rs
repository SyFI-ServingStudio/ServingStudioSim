//! Cost of a landing in the cluster's transfer model by transfers in flight:
//! `n` transfers of random size start together between 200 sender and 64
//! receiver links (an EP64 decode fed by 25 prefill nodes) and drain, so `n / 2`
//! are in flight on average, almost all connected through shared links. The time
//! is for the whole drain; `thrpt` is landings per second.
//!
//! `cargo bench --bench transfer_flows`

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use simulator::common::Time;
use simulator::worker::{CostSource, GpuCluster, TransferId};

const SENDERS: u64 = 200;
const RECEIVERS: u64 = 64;

fn started(transfers: usize) -> (GpuCluster, Vec<TransferId>) {
    let mut cluster = GpuCluster::new(CostSource::analytic(48.7));
    for link in 0..(SENDERS + RECEIVERS) as u16 {
        cluster.register_comm_group(link, 1, "nic", link);
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let ids = (0..transfers)
        .map(|_| {
            let send = below(SENDERS) as u16;
            let recv = (SENDERS + below(RECEIVERS)) as u16;
            let bytes = 100_000_000 + below(1_500_000_000);
            cluster.submit_transfer(Time::ZERO, send, recv, bytes, "bench", "")
        })
        .collect();
    (cluster, ids)
}

fn drain(c: &mut Criterion) {
    let mut group = c.benchmark_group("transfer_drain");
    group.sample_size(10);
    for transfers in [32usize, 100, 400, 2000, 4000] {
        group.throughput(Throughput::Elements(transfers as u64));
        group.bench_function(BenchmarkId::from_parameter(transfers), |b| {
            b.iter_batched(
                || started(transfers),
                |(mut cluster, ids)| cluster.landed(ids[0], Time::from_s(1e6)),
                BatchSize::LargeInput,
            )
        });
    }
    group.finish();
}

criterion_group!(benches, drain);
criterion_main!(benches);
