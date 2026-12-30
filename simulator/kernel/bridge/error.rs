use thiserror::Error;

use crate::bridge::{ArgsPayload, DType, KernelKind};

#[derive(Debug, Error)]
pub enum PerfApiError {
    /// Raised when `get_times` finds at least one `MissingEntry` in the
    /// Python response. Only the **first** missing spec in the batch is
    /// surfaced — sim runtime treats any miss as a hard error, so a single
    /// representative spec is enough. Callers debugging large miss batches
    /// should re-run with `enable_jit_profiling` or read the profile DB to
    /// see the full miss set rather than depending on this variant's `spec`.
    #[error("missing profile entry for {kind}:{backend} spec {spec:?}")]
    MissingEntry {
        kind: KernelKind,
        backend: String,
        spec: ArgsPayload,
    },

    #[error("Python perf_api error: {0}")]
    Python(String),

    #[error("metric type mismatch: {0}")]
    TypeMismatch(String),

    #[error("invalid bridge request: {0}")]
    InvalidRequest(String),
}

/// Build-time errors raised while populating `*Kernel` caches.
///
/// Note: this enum intentionally does **not** implement `From<PerfApiError>`.
/// `?`-propagating a `PerfApiError` here would either lose the `&'static str`
/// backend invariant on `MissingEntry` (Python hands back a runtime `String`)
/// or silently bury a `MissingEntry` inside `BridgeError`, defeating the
/// typed-error path that `Kernel::build` relies on. All bridge callsites must
/// route through `BuildError::from_perf_api(kind, backend, err)` so the
/// source-literal backend is captured at the point of the call.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error("missing profile entry for {kind}:{backend} spec {spec:?}")]
    MissingEntry {
        kind: KernelKind,
        backend: &'static str,
        spec: ArgsPayload,
    },

    #[error(transparent)]
    BridgeError(PerfApiError),

    /// The kernel config breaks a rule of its kind (`KernelSpec::validate_config`).
    #[error("invalid {kind} config of {name}: {reason}")]
    InvalidConfig { name: String, kind: KernelKind, reason: String },

    #[error("cache fit failed for {kind}: {reason}")]
    FitFailed { kind: KernelKind, reason: String },

    /// A Unison program, or the model that records it, is invalid: a region crosses layers, the deployment's backend table names
    /// a call the recording lacks, the model does not support the deployment. `program` names the program or the model.
    #[error("invalid program {program}: {reason}")]
    InvalidProgram { program: String, reason: String },

    /// The deployment's `BackendDefaults` has no entry for this kernel by call name, by kind + compute dtype, or by kind.
    #[error(
        "no default backends for call {call} ({kind}, compute dtype {compute_dtype:?}); \
         add a call, kind_with_dtype or kind entry to the deployment's BackendDefaults"
    )]
    MissingBackendDefaults {
        call: String,
        kind: KernelKind,
        compute_dtype: Option<DType>,
    },

    /// A config's grid cells map to different profile.db args under two of its
    /// backends in a column other than `backend`. A kernel-config record holds
    /// one set of args per cell, so this would record the wrong rows.
    #[error(
        "{kind} enumerates different profile.db args for backends {first} and {other}; \
         a kernel-config record needs args that differ only in `backend`"
    )]
    BackendDependentArgs {
        kind: KernelKind,
        first: &'static str,
        other: &'static str,
    },

    /// A position's candidate backends disagree on a property that sets the
    /// leaves around the kernel, so no one leaf structure fits them all and
    /// best-of-N cannot choose between them.
    #[error(
        "{role} ({kind}): backends {backends:?} disagree on whether {property}; \
         list backends that agree"
    )]
    MixedBackendProperty {
        kind: KernelKind,
        role: String,
        backends: Vec<&'static str>,
        property: &'static str,
    },

    /// A candidate backend computes another numeric format than the config
    /// asks for (its profiler registration's `BackendSupport` does not admit
    /// the config's dtypes): its rows would price the wrong kernel.
    #[error(
        "{role} ({kind}): backends {backends:?} do not compute {compute} (kv {kv}); \
         list backends registered for this format"
    )]
    BackendFormatMismatch {
        kind: KernelKind,
        role: String,
        backends: Vec<&'static str>,
        compute: String,
        kv: String,
    },

    /// None of a position's candidate backends can run a launch shape the
    /// position issues.
    #[error("{role} ({kind}): none of backends {backends:?} can run {launch}")]
    NoBackendForLaunch {
        kind: KernelKind,
        role: String,
        backends: Vec<&'static str>,
        launch: &'static str,
    },
}

impl BuildError {
    pub fn from_perf_api(kind: KernelKind, backend: &'static str, error: PerfApiError) -> Self {
        match error {
            PerfApiError::MissingEntry { spec, .. } => Self::MissingEntry {
                kind,
                backend,
                spec,
            },
            other => Self::BridgeError(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bridge::{ArgsPayload, BuildError, PerfApiError};

    #[test]
    fn build_error_preserves_missing_entry_shape() {
        let mut spec = ArgsPayload::new();
        spec.insert("m", 128);

        let error = BuildError::from_perf_api(
            "single_gemm",
            "torch",
            PerfApiError::MissingEntry {
                kind: "single_gemm",
                backend: "torch".to_string(),
                spec: spec.clone(),
            },
        );

        assert!(matches!(
            error,
            BuildError::MissingEntry {
                kind: "single_gemm",
                backend: "torch",
                spec: returned_spec,
            } if returned_spec == spec
        ));
    }

    #[test]
    fn from_perf_api_wraps_non_missing_variants_in_bridge_error() {
        let error = BuildError::from_perf_api(
            "single_gemm",
            "torch",
            PerfApiError::InvalidRequest("boom".into()),
        );
        assert!(matches!(
            error,
            BuildError::BridgeError(PerfApiError::InvalidRequest(_)),
        ));
    }
}
