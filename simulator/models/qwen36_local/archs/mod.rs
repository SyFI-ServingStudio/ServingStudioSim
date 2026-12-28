//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.

mod qwen36_local;

pub use qwen36_local::Qwen36Local;
