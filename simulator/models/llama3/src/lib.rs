//! Dense Llama 3, serving and training. Serving goes `arch.type` → the file of that name in [`archs`] → the builder it calls:
//! - [`dense_tp`]: the forward, and its tensor-parallel deployment;
//! - [`dense`]: the same forward on one GPU, and with data-parallel attention groups.
//!
//! [`dense_tp_train`] holds the training step's programs; no `arch.type` selects it.

pub mod archs;
pub mod config;
pub mod dense;
pub mod dense_tp;
pub mod dense_tp_train;
