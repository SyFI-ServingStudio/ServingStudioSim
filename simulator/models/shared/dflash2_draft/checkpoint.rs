//! The DFlash2 draft checkpoints the draft programs accept.
//!
//! A DFlash2 draft is a small block-diffusion model whose shapes come from its
//! own `config.json`, not from the target's. The programs reject any config
//! that is not one of these checkpoints, so a typo cannot silently price a draft
//! nobody ships; adding a checkpoint is adding an entry here.

/// One draft checkpoint's dimensions, each named after its `config.json` key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dflash2Checkpoint {
    pub name: &'static str,
    /// `hidden_size`.
    pub hidden_dim: u32,
    /// `intermediate_size`.
    pub intermediate_dim: u32,
    /// `num_attention_heads`.
    pub num_qo_heads: u32,
    /// `num_key_value_heads`.
    pub num_kv_heads: u32,
    /// `head_dim`.
    pub head_dim: u32,
    /// `num_hidden_layers`.
    pub num_draft_layers: u32,
    /// `len(dflash_config.target_layer_ids)`: target hidden states `fc` reads.
    pub num_aux_layers: u32,
    /// `vocab_size`.
    pub vocab_size: u32,
    /// `dflash_config.conv_kernel_size`: the convolution reaches back one position.
    pub conv_taps: u32,
    /// `dflash_config.conv_group_size`.
    pub conv_group_size: u32,
    /// `dflash_config.selector_rank`.
    pub selector_rank: u32,
    /// `dflash_config.selector_top_k`.
    pub selector_top_k: u32,
    /// `dflash_config.block_size`: one bonus position plus `block_size - 1` drafts.
    pub block_size: u32,
    /// `sliding_window`, which every draft layer uses.
    pub sliding_window: u32,
}

impl Dflash2Checkpoint {
    /// Drafted tokens per pass: the block less the position it conditions on.
    pub const fn draft_tokens(&self) -> u32 {
        self.block_size - 1
    }

    /// Refuses a draft depth the block has no room for.
    pub fn ensure_drafts(&self, draft_tokens: u32) -> anyhow::Result<()> {
        anyhow::ensure!(
            (1..=self.draft_tokens()).contains(&draft_tokens),
            "the {} draft has block_size {} and drafts 1..={} tokens, not {draft_tokens}",
            self.name,
            self.block_size,
            self.draft_tokens()
        );
        Ok(())
    }
}

/// The GLM-5.3 proposer (`target_layer_ids` `[5, 19, 33, 47, 61, 75]`).
pub const GLM53_DFLASH2: Dflash2Checkpoint = Dflash2Checkpoint {
    name: "GLM-5.3 DFlash2",
    hidden_dim: 6144,
    intermediate_dim: 12288,
    num_qo_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    num_draft_layers: 6,
    num_aux_layers: 6,
    vocab_size: 154880,
    conv_taps: 2,
    conv_group_size: 16,
    selector_rank: 256,
    selector_top_k: 16,
    block_size: 8,
    sliding_window: 2048,
};

/// `incoai/GLM-5.3-Flash-DFlash2` (`target_layer_ids` `[5, 14, 24, 33, 42]` of
/// the target's 45 layers).
pub const GLM53_FLASH_DFLASH2: Dflash2Checkpoint = Dflash2Checkpoint {
    name: "GLM-5.3-Flash DFlash2",
    hidden_dim: 4096,
    intermediate_dim: 12288,
    num_qo_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    num_draft_layers: 5,
    num_aux_layers: 5,
    vocab_size: 154880,
    conv_taps: 2,
    conv_group_size: 16,
    selector_rank: 256,
    selector_top_k: 16,
    block_size: 8,
    sliding_window: 2048,
};

/// `Inferact/GLM-5.4-DFlash2` (`aux_hidden_state_layer_ids` `[82, 88, 94, 100, 106]`, counted in the target's 106 layer visits).
pub const GLM54_DFLASH2: Dflash2Checkpoint = Dflash2Checkpoint {
    name: "GLM-5.4 DFlash2",
    hidden_dim: 6144,
    intermediate_dim: 12288,
    num_qo_heads: 96,
    num_kv_heads: 12,
    head_dim: 64,
    num_draft_layers: 5,
    num_aux_layers: 5,
    vocab_size: 154880,
    conv_taps: 2,
    conv_group_size: 16,
    selector_rank: 256,
    selector_top_k: 16,
    block_size: 8,
    sliding_window: 2048,
};
