//! What a run says about itself as a whole: its KV cache, its weights, and its metadata. The per-event streams are in `log/`.

mod kv_cache;
mod run_meta;
mod weights;

pub use kv_cache::{kv_cache_document, kv_cache_text, write_kv_cache};
pub use run_meta::write_run_meta;
pub use weights::{weights_document, weights_text};
