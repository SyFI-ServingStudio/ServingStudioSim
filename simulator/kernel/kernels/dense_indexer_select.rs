//! What the dense-matrix index selections of decode and prefill share: the selection a
//! layer runs and the limits of the engine's indexer.

/// Which keys an index layer selects from, and what it leaves for later layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseIndexSelection {
    /// Top-k over every visible key.
    AllKeys,
    /// The same, and each row's best blocks for later layers.
    PublishBlocks,
    /// Top-k inside the published blocks only.
    WithinBlocks,
}

impl DenseIndexSelection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllKeys => "all_keys",
            Self::PublishBlocks => "publish_blocks",
            Self::WithinBlocks => "within_blocks",
        }
    }
}

/// The packed index key holds this many elements (`dense_indexer_select_sglang.py`, `validate`).
const HEAD_DIM: u32 = 128;

/// Limits of the engine's indexer that decode and prefill share.
pub(crate) fn validate(head_dim: u32, compress_ratio: u32, max_context_len: u32) -> anyhow::Result<()> {
    anyhow::ensure!(head_dim == HEAD_DIM, "the packed index key holds {HEAD_DIM} elements, not {head_dim}");
    anyhow::ensure!(
        matches!(compress_ratio, 1 | 2),
        "the engine's index layers compress 1 or 2 tokens per key, not {compress_ratio}"
    );
    anyhow::ensure!(max_context_len > 0, "max_context_len must be positive");
    Ok(())
}
