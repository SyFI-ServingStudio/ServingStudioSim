//! GLM-5.3-Flash 训练（FSDP + CP + EP，第一版），每 rank 的视角。入口和部署在 `model.rs`，子层在 `kda.rs`、`dsa.rs`、
//! `ffn.rs`，FSDP 分片在 `sharding.rs`。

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
