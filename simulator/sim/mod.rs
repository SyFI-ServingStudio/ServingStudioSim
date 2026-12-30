//! `sim` (L7-β/γ) — the deployment-independent sim core: the trace frontend
//! (L7-γ arrival queue) and the single tick driver (L7-β `run_sim`). See
//! doc/detailed_design/L7.md.

pub mod frontend;
pub mod report;
pub mod run;

pub use frontend::{
    trace_formats, ArrivalMode, ArrivalSchedule, CapacityLimit, IdleCaps, InputFileFormat,
    InputFileSchema, LoadedTrace, ReleaseMetadata, RequestFamily, ScheduledRequest,
    SchedulingDeclaration, ServerFrontEnd, SessionReleaseMetadata, SourceIdentities, TraceFrontend,
    TraceRepeat, TraceTag,
};
pub use run::{run_sim, RunSummary, TerminationCause, TickCfg};
