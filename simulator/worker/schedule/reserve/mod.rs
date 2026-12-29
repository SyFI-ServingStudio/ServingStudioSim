//! How much memory a request must find free before it starts.

mod bounded_future;
mod whole_output;

pub use bounded_future::BoundedFuture;
pub use whole_output::WholeOutput;
