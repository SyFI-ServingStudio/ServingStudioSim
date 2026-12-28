//! Workload demand and L1 measurement coordinates have distinct sources. A
//! request-block file supplies one inclusion histogram per target layer (the
//! workload's routing); the kind's measured support grid only bounds the cache.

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
