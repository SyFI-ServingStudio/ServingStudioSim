//! The models, by name. Each family is a crate in `simulator/models`; what families share is in `engine::model`.

#[cfg(test)]
mod coupling_tests;

pub use engine::model::{dflash2_draft, dspark_draft, expert_exchange, iterwise, pipeline, query_shard, routing};
pub use model_deepseek_v4 as deepseek_v4;
pub use model_deepseek_v41 as deepseek_v41;
pub use model_ergo as ergo;
pub use model_glm52 as glm52;
pub use model_glm53_flash as glm53_flash;
pub use model_inkling as inkling;
pub use model_kimi_k31 as kimi_k31;
pub use model_llama3 as llama3;
pub use model_mimo_v2 as mimo_v2;
pub use model_minimax_m4 as minimax_m4;
pub use model_qwen35 as qwen35;
pub use model_qwen36_local as qwen36_local;
pub use model_qwen3_moe as qwen3_moe;
pub use model_qwen4_exp as qwen4_exp;
#[cfg(test)]
pub(crate) use model_testing::{golden, test_support};
