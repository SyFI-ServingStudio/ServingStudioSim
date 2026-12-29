//! Whole-iteration worker family.
//!
//! `ChunkedPrefillWorker` and the speculative workers are whole flows of their
//! own; the others compose `IterBatchWorker`, whose shell owns cadence. Each
//! recipe lives in a separate `build_*_worker.rs` file.

mod build_barebone_worker;
mod build_chunked_prefill_worker;
mod build_hp_worker;
mod build_pd_prefill_worker;
mod build_pd_speculative_decode_worker;
mod build_speculative_worker;
mod chunked_prefill_worker;
mod iter_batch_worker;
mod speculative_worker;

pub(crate) use build_barebone_worker::build_barebone_worker;
pub(crate) use build_chunked_prefill_worker::build_chunked_prefill_worker;
pub(crate) use build_hp_worker::build_hp_worker;
pub(crate) use build_pd_prefill_worker::build_pd_prefill_worker;
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use build_pd_speculative_decode_worker::build_pd_speculative_decode_worker;
pub(crate) use build_speculative_worker::build_speculative_worker;
pub use chunked_prefill_worker::ChunkedPrefillWorker;
pub use iter_batch_worker::{BareboneWorker, HpUnifiedWorker, PdPrefillWorker};
pub use speculative_worker::{PdSpeculativeDecodeWorker, SpeculativeWorker};
