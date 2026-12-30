//! The memory a kernel needs beyond its operands ([`BuiltOp::workspace`](super::BuiltOp::workspace)).
//!
//! Each op declares its own, per backend, next to its other methods, from the engine's source. Only the listing
//! ([`crate::compile::listing`]) reads the declarations; pricing never does.

use crate::batch::IterationBatch;

/// How long a workspace is needed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorkspaceKind {
    /// Only while the call runs: the same bytes may serve any other call before and after.
    DuringLaunch,
    /// Its content may be lost between calls, but not its address: a CUDA graph or the engine holds the pointer.
    FixedAddress,
    /// Its content is kept across calls.
    Persistent,
}

impl WorkspaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkspaceKind::DuringLaunch => "during_launch",
            WorkspaceKind::FixedAddress => "fixed_address",
            WorkspaceKind::Persistent => "persistent",
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Workspace {
    pub name: &'static str,
    pub bytes: u64,
    pub kind: WorkspaceKind,
    /// Calls with one key use one buffer, as large as the largest of them asks for. None for a call's own.
    pub share_key: Option<&'static str>,
    /// The kernel reads it before writing it and expects zeros: whoever provides the buffer clears it before every launch.
    pub zero_on_entry: bool,
}

impl Workspace {
    pub fn during_launch(name: &'static str, bytes: u64) -> Self {
        Workspace { name, bytes, kind: WorkspaceKind::DuringLaunch, share_key: None, zero_on_entry: false }
    }
    /// One buffer for every call that names it.
    pub fn shared(name: &'static str, bytes: u64, kind: WorkspaceKind) -> Self {
        Workspace { name, bytes, kind, share_key: Some(name), zero_on_entry: false }
    }
    pub fn zeroed(self) -> Self {
        Workspace { zero_on_entry: true, ..self }
    }
}

/// What a workspace depends on that neither the recording nor the batch says.
#[derive(Clone, Copy, Default, Debug)]
pub struct WorkspaceParams {
    /// Tokens per tile of the fused MoE kernel, which FlashInfer's autotuner picks per shape.
    pub moe_tile_tokens: Option<u32>,
}

/// One launched slot of an op.
pub struct WorkspaceQuery<'a> {
    pub batch: &'a IterationBatch,
    pub slot: usize,
    pub backend: &'a str,
    pub params: WorkspaceParams,
}
