//! What the TP and DP programs take to draft with GLM-5.3's DFlash2 checkpoint.

use engine::model::dflash2_draft::Dflash2DraftChain;
use engine::timing::BuildError;

/// DFlash2 speculation (the GLM-5.3 draft checkpoint).
#[derive(Clone)]
pub struct Dflash2Deployment {
    pub draft_tokens: u32,
    /// Longest context each draft layer reads.
    pub sliding_window: u32,
    pub chain: Dflash2DraftChain,
}

/// draft_tokens may exceed the checkpoint's block length.
pub fn check_dflash2(name: &str, dflash2: &Dflash2Deployment) -> Result<(), BuildError> {
    let reason = if dflash2.draft_tokens == 0 || dflash2.sliding_window == 0 {
        "DFlash2 needs draft_tokens and sliding_window above 0".to_string()
    } else {
        match dflash2.chain.validate() {
            Err(reason) => reason.to_string(),
            Ok(()) => return Ok(()),
        }
    };
    Err(BuildError::InvalidProgram { program: name.to_string(), reason })
}
