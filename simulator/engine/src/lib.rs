//! What every model is built on: the common types, the priced kernels (`timing`), the ops, the model contracts and the Unison
//! language with its compiler. It knows no model and no deployment, so an edit in a model does not rebuild it.

// The in-tree derive macros emit `::engine::...` paths; this makes them resolve inside this crate too.
extern crate self as engine;

pub mod common;
pub mod contract;
pub mod model;
pub mod op;
pub mod schema;
pub mod timing;
pub mod unison;
