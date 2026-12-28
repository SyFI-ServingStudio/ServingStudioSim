//! Measured expert routing of the official stack.

use crate::timing::bridge::DType;
use crate::timing::kernels::OfficialMoeDemandPoint;
use crate::timing::routing::RequestBlockPopularity;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize, PartialEq, Eq)]
pub struct RouterGeometry {
    pub layers: usize,
    pub dense_layers: usize,
    pub experts: u32,
    pub top_k: u32,
    pub verify_rows: u32,
}

#[derive(Deserialize)]
pub(crate) struct Family {
    stack: String,
    weight_format: String,
    tail: bool,
    points: Vec<OfficialMoeDemandPoint>,
}

#[derive(Deserialize)]
pub(crate) struct Population {
    stack: String,
    bias_scale: Option<f64>,
    single_request: bool,
    #[serde(flatten)]
    counts: RequestBlockPopularity,
}

#[derive(Deserialize)]
pub(crate) struct Bank {
    schema_version: u32,
    geometry: RouterGeometry,
    #[serde(default)]
    families: Vec<Family>,
    #[serde(default)]
    populations: Vec<Population>,
}

/// The kind's support grid and each batch size's per-layer distinct experts.
pub struct OfficialFfnRouting {
    families: Vec<Family>,
    /// `[batch - 1][layer]`: the union of `batch` request blocks.
    demand: Vec<Vec<u32>>,
}

impl OfficialFfnRouting {
    pub fn load(
        path: Option<&Path>,
        stack: &str,
        bias: Option<f64>,
        max_batch: u32,
        geometry: RouterGeometry,
    ) -> Result<Self> {
        // Fixed measurement coordinates belong to the backend. The embedded data
        // contains no expert frequencies or workload-dependent routing probabilities.
        let profile_grid = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/profiling/kernels/official_target_moe_grid.json"
        ));
        let grid = parse_bank(&profile_grid[..], &geometry)
            .context("read the official_target_moe backend measurement coordinates")?;
        let bank = path
            .map(|p| -> Result<Bank> {
                let file = std::fs::File::open(p)
                    .with_context(|| format!("open MoE workload input {}", p.display()))?;
                parse_bank(std::io::BufReader::new(file), &geometry)
                    .with_context(|| format!("read MoE workload input {}", p.display()))
            })
            .transpose()?;
        let demand = Self::resolve_demand(bank.as_ref(), stack, bias, max_batch, &geometry)?;
        Ok(Self {
            families: grid.families,
            demand,
        })
    }

    pub(crate) fn resolve_demand(
        bank: Option<&Bank>,
        stack: &str,
        bias: Option<f64>,
        max_batch: u32,
        geometry: &RouterGeometry,
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(
            geometry.dense_layers < geometry.layers
                && geometry.verify_rows > 0
                && geometry.top_k > 0
                && geometry.top_k <= geometry.experts,
            "invalid router geometry"
        );
        let mut demand = Vec::new();
        if let Some(bank) = bank {
            let populations: Vec<_> = bank
                .populations
                .iter()
                .filter(|p| p.stack == stack && p.bias_scale == bias)
                .collect();
            for single in [true, false]
                .into_iter()
                .take(if max_batch == 1 { 1 } else { 2 })
            {
                let selected: Vec<_> = populations
                    .iter()
                    .filter(|p| p.single_request == single)
                    .collect();
                ensure!(
                    selected.len() == 1,
                    "expected one request-block population for {stack}, bias={bias:?}, \
                     single={single}, found {}",
                    selected.len()
                );
                validate_population(&selected[0].counts, geometry)?;
            }
            for batch in 1..=max_batch {
                let pop = populations
                    .iter()
                    .find(|p| p.single_request == (batch == 1))
                    .expect("validated request-block population");
                let layers = (0..geometry.layers)
                    .map(|layer| {
                        pop.counts
                            .expected_distinct(layer, batch)
                            .map(|d| d.round() as u32)
                    })
                    .collect::<Result<_>>()?;
                demand.push(layers);
            }
        } else {
            ensure!(
                bias.unwrap_or(0.0) == 0.0,
                "nonzero router bias requires request_block_popularity_file"
            );
            // Within one row the top-k selections are distinct. Across rows an
            // unprofiled workload treats these sets as independent and uniform.
            let miss_one = 1.0 - f64::from(geometry.top_k) / f64::from(geometry.experts);
            for batch in 1..=max_batch {
                let rows = f64::from(geometry.verify_rows) * f64::from(batch);
                let count =
                    (f64::from(geometry.experts) * (1.0 - miss_one.powf(rows))).round() as u32;
                let mut layers = vec![count; geometry.layers];
                layers[..geometry.dense_layers].fill(geometry.top_k);
                demand.push(layers);
            }
        }
        Ok(demand)
    }

    /// Every target layer's distinct experts for a step of `batch_size`
    /// requests; the eight rank graphs share them.
    pub fn demand(&self, batch_size: usize) -> &[u32] {
        &self.demand[batch_size - 1]
    }

    pub(crate) fn grid(
        &self,
        stack: &str,
        weight_format: DType,
        tail: bool,
    ) -> Result<Vec<OfficialMoeDemandPoint>> {
        self.families
            .iter()
            .find(|f| {
                f.stack == stack && f.weight_format == weight_format.as_str() && f.tail == tail
            })
            .map(|f| f.points.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing independent MoE controls for {stack}, {weight_format:?}, tail={tail}"
                )
            })
    }
}

pub(crate) fn parse_bank(reader: impl std::io::Read, geometry: &RouterGeometry) -> Result<Bank> {
    let bank: Bank = serde_json::from_reader(reader)?;
    ensure!(
        bank.schema_version == 1,
        "unsupported request-block routing schema {}",
        bank.schema_version
    );
    ensure!(
        bank.geometry == *geometry,
        "router geometry {:?} differs from workload/profile geometry {:?}",
        geometry,
        bank.geometry
    );
    Ok(bank)
}

pub(crate) fn validate_population(
    counts: &RequestBlockPopularity,
    geometry: &RouterGeometry,
) -> Result<()> {
    ensure!(
        counts.request_blocks > 0 && counts.layers.len() == geometry.layers,
        "empty or incompatible request-block population"
    );
    for (layer, bins) in counts.layers.iter().enumerate() {
        ensure!(
            !bins.is_empty() && bins.windows(2).all(|p| p[0][0] < p[1][0]),
            "invalid expert histogram at layer {layer}"
        );
        let mut experts = 0u64;
        let mut touches = 0u64;
        for &[blocks, n] in bins {
            ensure!(
                blocks > 0 && blocks <= counts.request_blocks && n > 0,
                "invalid block count at layer {layer}"
            );
            experts += u64::from(n);
            touches += u64::from(blocks) * u64::from(n);
        }
        let minimum = u64::from(geometry.top_k) * u64::from(counts.request_blocks);
        ensure!(
            experts <= u64::from(geometry.experts)
                && touches >= minimum
                && touches <= minimum * u64::from(geometry.verify_rows),
            "expert count or top-k demand is impossible at layer {layer}"
        );
        ensure!(
            layer >= geometry.dense_layers
                || bins.as_slice() == [[counts.request_blocks, geometry.top_k]],
            "dense-as-MoE must select the same top-k experts in every block"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    use crate::unison::model::minimax_m4::official::routing::{
        parse_bank, OfficialFfnRouting, RouterGeometry,
    };
    use anyhow::Result;
    use serde_json::json;

    fn geometry() -> RouterGeometry {
        RouterGeometry {
            layers: 2,
            dense_layers: 1,
            experts: 16,
            top_k: 2,
            verify_rows: 4,
        }
    }

    fn population() -> serde_json::Value {
        let sample = |single| {
            json!({"stack":"tp7_batch","bias_scale":0.0,"single_request":single,
            "request_blocks":2,"layers":[[[2,2]], [[1,8]]]})
        };
        json!({"schema_version":1,"families":[], "geometry":{
            "layers":2,"dense_layers":1,"experts":16,"top_k":2,"verify_rows":4},
            "populations":[sample(true),sample(false)]})
    }

    fn read(doc: &serde_json::Value, bias: f64) -> Result<Vec<Vec<u32>>> {
        let file = tempfile::NamedTempFile::new().unwrap();
        serde_json::to_writer(&file, doc).unwrap();
        OfficialFfnRouting::resolve_demand(
            Some(&parse_bank(std::fs::File::open(file.path())?, &geometry())?),
            "tp7_batch",
            Some(bias),
            3,
            &geometry(),
        )
    }

    #[test]
    fn explicit_workload_supplies_each_layer_and_population() {
        let doc = population();
        let d = read(&doc, 0.0).unwrap();
        assert_eq!(d, [vec![2, 4], vec![2, 6], vec![2, 7]]);
        assert!(read(&doc, 1.0).is_err());
        for key in ["layers", "dense_layers", "experts", "top_k", "verify_rows"] {
            let mut mismatched = doc.clone();
            mismatched["geometry"][key] = json!(0);
            assert!(read(&mismatched, 0.0).is_err(), "{key}");
        }
        let mut invalid = doc;
        invalid["populations"][0]["layers"][1] = json!([[1, 17]]);
        assert!(read(&invalid, 0.0).is_err());
    }

    #[test]
    fn unprofiled_workload_uses_uniform_rows_without_a_population() {
        let g = RouterGeometry {
            layers: 68,
            dense_layers: 4,
            experts: 384,
            top_k: 4,
            verify_rows: 8,
        };
        let d = OfficialFfnRouting::load(None, "tp7_batch", Some(0.0), 2, g).unwrap();
        assert_eq!(d.demand(1)[0], 4);
        assert_eq!(d.demand(1)[4], 31);
        assert_eq!(d.demand(2)[4], 59);
    }
}
