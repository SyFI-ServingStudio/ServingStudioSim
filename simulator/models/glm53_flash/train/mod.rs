//! GLM-5.3-Flash training (FSDP + CP + EP), as one rank sees it. Entry point and deployment in `model.rs`, sublayers in `kda.rs`, `dsa.rs`
//! and `ffn.rs`, FSDP shards in `sharding.rs`.

mod dsa;
mod ffn;
mod kda;
mod model;
#[cfg(test)]
mod profile_fill;
mod sharding;
#[cfg(test)]
mod tests;

pub use model::{build, context_parallel_micro_batch, repository_model_cfg, Glm53FlashTrainDeployment, LayerCommunication, ModelStash,
    UnisonGlm53FlashTrainModel};
