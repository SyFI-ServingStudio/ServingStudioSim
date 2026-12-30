use serde_json::{Map, Value};

use crate::arch_selector::config::IterArchSel;

/// The selector a run parses from `arch`, for tests that do not depend on the batches a deployment serves: params left out take their
/// schema default, a required `routing` the synthetic even one, and required CUDA-graph lists `[]` (eager).
pub(crate) fn test_selector(arch: &Value) -> IterArchSel {
    let schema = crate::commands::list_params::list_params();
    let own = &schema["providers"]["arch"]["iter_wise"][arch["type"].as_str().unwrap()]["params"];
    let mut full = Map::new();
    for param in [&schema["arch_common"], own].into_iter().filter_map(Value::as_array).flatten() {
        let name = param["name"].as_str().unwrap();
        let value = match param.get("default") {
            Some(default) => default.clone(),
            None if name == "routing" => "uniform".into(),
            None if name.contains("cudagraph_capture") => Value::Array(Vec::new()),
            None => continue,
        };
        full.insert(name.into(), value);
    }
    full.extend(arch.as_object().unwrap().clone());
    serde_json::from_value(Value::Object(full)).unwrap_or_else(|error| panic!("{arch}: {error}"))
}
