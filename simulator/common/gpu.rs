//! GPU facts from the repository's GPU catalog, `gpu/spec.json`, the same
//! table the Python profiler reads (`profiling.gpu_catalog`).

use std::collections::HashMap;
use std::sync::OnceLock;

/// The CUDA compute capability `(major, minor)` of a GPU, looked up by its
/// catalog name or any alias (e.g. "NVIDIA B200"), trimmed and ignoring ASCII
/// case, first catalog entry first, as `profiling.gpu_catalog.resolve_gpu_spec`
/// and the Analyzer's `hardware::resolve_gpu` match. `None` for a GPU the catalog does not list or a non-NVIDIA part.
pub fn compute_capability(gpu_name: &str) -> Option<(u32, u32)> {
    static BY_NAME: OnceLock<HashMap<String, (u32, u32)>> = OnceLock::new();
    BY_NAME.get_or_init(load).get(&key(gpu_name)).copied()
}

/// The GPU's streaming-multiprocessor count, by catalog name or alias as
/// [`compute_capability`]. `None` when the catalog does not record it. A
/// kernel that launches one CTA per row runs in waves of this many rows.
pub fn sm_count(gpu_name: &str) -> Option<u32> {
    static BY_NAME: OnceLock<HashMap<String, u32>> = OnceLock::new();
    BY_NAME
        .get_or_init(|| {
            let mut by_name = HashMap::new();
            for gpu in catalog() {
                if let Some(count) = gpu.sm_count {
                    for name in std::iter::once(gpu.name).chain(gpu.aliases) {
                        by_name.entry(key(&name)).or_insert(count);
                    }
                }
            }
            by_name
        })
        .get(&key(gpu_name))
        .copied()
}

/// GPUs in one NVLink domain (`nvl_domain_size`: 8 for a B200 NVL8 node, 72
/// for a GB200 NVL72 rack), by catalog name or alias as [`compute_capability`].
/// `None` when the catalog does not record it.
pub fn nvl_domain_size(gpu_name: &str) -> Option<u32> {
    static BY_NAME: OnceLock<HashMap<String, u32>> = OnceLock::new();
    BY_NAME
        .get_or_init(|| {
            let mut by_name = HashMap::new();
            for gpu in catalog() {
                if let Some(size) = gpu.nvl_domain_size {
                    for name in std::iter::once(gpu.name).chain(gpu.aliases) {
                        by_name.entry(key(&name)).or_insert(size);
                    }
                }
            }
            by_name
        })
        .get(&key(gpu_name))
        .copied()
}

/// Whether `gpu_name` has a machine to measure rows on. One without keeps the rows it has: its kernels are fitted on the grid points
/// measured there (`kernel::kernels::engine`), and its decode top-k on the scores it was timed with. Take a GPU off the list, and both
/// go, once its missing rows are measured.
pub fn has_machine(gpu_name: &str) -> bool {
    const WITHOUT: [&str; 1] = ["NVIDIA GB200"];
    !WITHOUT.iter().any(|name| key(name) == key(gpu_name))
}

/// The form a GPU name is matched in.
fn key(name: &str) -> String {
    name.trim().to_ascii_lowercase()
}

#[derive(serde::Deserialize)]
struct Gpu {
    name: String,
    #[serde(default)]
    aliases: Vec<String>,
    compute_capability: Option<String>,
    sm_count: Option<u32>,
    #[serde(default)]
    nvl_domain_size: Option<u32>,
}

fn catalog() -> Vec<Gpu> {
    #[derive(serde::Deserialize)]
    struct Catalog {
        gpus: Vec<Gpu>,
    }
    let catalog: Catalog = serde_json::from_str(include_str!("../../gpu/spec.json"))
        .expect("gpu/spec.json is a GPU catalog");
    catalog.gpus
}

fn load() -> HashMap<String, (u32, u32)> {
    let mut by_name = HashMap::new();
    for gpu in catalog() {
        let Some(text) = gpu.compute_capability else {
            continue;
        };
        let capability = text
            .split_once('.')
            .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)))
            .unwrap_or_else(|| {
                panic!(
                    "{}: compute_capability {text:?} is not major.minor",
                    gpu.name
                )
            });
        for name in std::iter::once(gpu.name).chain(gpu.aliases) {
            by_name.entry(key(&name)).or_insert(capability);
        }
    }
    by_name
}

#[cfg(test)]
mod tests {
    use super::{compute_capability, sm_count};

    #[test]
    fn sm_count_resolves_where_the_catalog_records_it() {
        assert_eq!(sm_count("NVIDIA B200"), Some(148));
        assert_eq!(sm_count("nvidia h200"), Some(132));
        assert_eq!(sm_count("RTX-PRO-6000-Blackwell-Server-96GB"), Some(188));
        assert_eq!(sm_count("A100-SXM4-80GB"), None);
        assert_eq!(sm_count("No Such GPU"), None);
    }

    #[test]
    fn names_and_aliases_resolve_to_the_catalog_capability() {
        assert_eq!(compute_capability("NVIDIA H200"), Some((9, 0)));
        assert_eq!(compute_capability("B200-SXM-180GB"), Some((10, 0)));
        assert_eq!(compute_capability("NVIDIA B300"), Some((10, 3)));
        assert_eq!(
            compute_capability("NVIDIA RTX PRO 6000 Blackwell Server Edition"),
            Some((12, 0))
        );
        assert_eq!(compute_capability("  nvidia h200 "), Some((9, 0)));
        assert_eq!(compute_capability("AMD MI300X"), None);
        assert_eq!(compute_capability("No Such GPU"), None);
    }
}
