//! Run given KV pulls through the cluster's transfer model alone and write when
//! each lands: no serving, one GPU per group, one flat bandwidth per link, no
//! latency.
//!
//! `cargo run --release --example transfer_cases -- <GB/s per link> <in.csv> <out.csv>`
//!
//! In: a header, then `pull,t_s,<n senders>,<n receivers>,leg_bytes`, the legs
//! of a pull starting together, leg `i` from sender `i` to receiver `i`. Out:
//! `pull,done_s`, the landing of its last leg.

use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use simulator::common::Time;
use simulator::worker::{CostSource, GpuCluster, TransferId};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gbps, input, output] = args.as_slice() else {
        anyhow::bail!("usage: transfer_cases <GB/s per link> <in.csv> <out.csv>");
    };
    let mut cluster = GpuCluster::new(CostSource::analytic(gbps.parse()?));
    let mut groups: HashMap<(bool, u16), u16> = HashMap::new();
    let mut pulls: Vec<(String, Vec<TransferId>)> = Vec::new();
    let started = Instant::now();
    for line in std::fs::read_to_string(input)?.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let legs = (fields.len() - 3) / 2;
        let at = Time::from_s(fields[1].parse()?);
        let bytes: u64 = fields[fields.len() - 1].parse()?;
        let mut transfers = Vec::with_capacity(legs);
        for leg in 0..legs {
            let mut group = |receives: bool, field: &str| -> anyhow::Result<u16> {
                let nic: u16 = field.parse()?;
                Ok(*groups
                    .entry((receives, nic))
                    .or_insert_with(|| cluster.register_comm_group(nic, 1, "nic", nic)))
            };
            let send = group(false, fields[2 + leg])?;
            let recv = group(true, fields[2 + legs + leg])?;
            transfers.push(cluster.submit_transfer(at, send, recv, bytes, "case", ""));
        }
        pulls.push((fields[0].to_string(), transfers));
    }
    let end = Time::from_s(1e6);
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    writeln!(out, "pull,done_s")?;
    for (pull, transfers) in &pulls {
        let done = transfers
            .iter()
            .map(|&id| cluster.landed(id, end).expect("landed by the end"))
            .max()
            .unwrap_or_default();
        writeln!(out, "{pull},{:.9}", done.as_s())?;
    }
    println!("{} pulls in {:.2?}", pulls.len(), started.elapsed());
    Ok(())
}
