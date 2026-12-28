//! The building blocks the serving programs share, recorded from one rank's view for the tensor-parallel size and kernel path they are given.

pub(crate) mod decoder;
pub mod dsa;
pub mod ffn;
pub(crate) mod kda;
