//! CLI parameter schema — the single source of truth shared between the
//! Rust binary (clap structs) and the Python launcher (via `simulator
//! list-params` JSON). See `doc/detailed_design/L7.md`.

pub mod dump;

pub use dump::list_params;
pub use engine::schema::{DefaultValue, ParamDef, ParamType};
