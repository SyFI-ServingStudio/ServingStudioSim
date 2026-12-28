//! Default candidate backends of each L1 kernel in a deployment: its modeling decision, which fills `backends` in the kernel configs.
//!
//! Three kinds of entry, the most specific first:
//! - [`BackendDefaults::call`]: by call name without the layer number (such as `"dsa.q_absorb"`); covers every kernel in the call;
//! - [`BackendDefaults::kind_with_dtype`]: by L1 kind and the config's `compute_dtype()`;
//! - [`BackendDefaults::kind`]: by L1 kind.
//!
//! No match is an error; there is no implicit default. A preset's `backends:` file overrides these by full slot name, in
//! `Kernel::build`. The kind is given as a `Spec` type parameter (`Spec::KIND`), so a misspelled kind does not compile.

use crate::timing::bridge::{BuildError, DType, KernelKind};
use crate::timing::kernels::engine::KernelSpec;

#[derive(Clone, Debug, Default)]
pub struct BackendDefaults {
    /// (call name, candidate backends).
    by_call: Vec<(String, Vec<&'static str>)>,
    /// (L1 kind, compute dtype, candidate backends).
    by_kind_and_dtype: Vec<(KernelKind, DType, Vec<&'static str>)>,
    /// (L1 kind, candidate backends).
    by_kind: Vec<(KernelKind, Vec<&'static str>)>,
}

impl BackendDefaults {
    pub fn new() -> Self {
        Self::default()
    }

    /// Entry for an L1 kind. Each kind may appear once.
    pub fn kind<Spec: KernelSpec>(mut self, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "the default backends of {} are empty", Spec::KIND);
        assert!(self.by_kind.iter().all(|(kind, _)| *kind != Spec::KIND), "{} has two kind entries", Spec::KIND);
        self.by_kind.push((Spec::KIND, backends.to_vec()));
        self
    }

    /// Entry for an L1 kind and the config's compute dtype. Each (kind, dtype) pair may appear once.
    pub fn kind_with_dtype<Spec: KernelSpec>(mut self, dtype: DType, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "the default backends of {}/{} are empty", Spec::KIND, dtype.as_str());
        assert!(self.by_kind_and_dtype.iter().all(|(kind, entry_dtype, _)| (*kind, *entry_dtype) != (Spec::KIND, dtype)),
            "{}/{} has two entries", Spec::KIND, dtype.as_str());
        self.by_kind_and_dtype.push((Spec::KIND, dtype, backends.to_vec()));
        self
    }

    /// Entry for a call name (`RecordedCall::local_name`, without the layer number). Each name may appear once.
    /// It also covers the calls of this name inside a `dsl::call_prefix`. Compiling a program fails when the name matches no call in the recording, which catches typos.
    pub fn call(mut self, call_name: &str, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "the default backends of call {call_name} are empty");
        assert!(self.by_call.iter().all(|(name, _)| name != call_name), "call {call_name} has two entries");
        self.by_call.push((call_name.to_string(), backends.to_vec()));
        self
    }

    /// Default candidate backends for one `Spec` kernel in the call `call_name`: call name → kind + compute_dtype → kind.
    pub fn backends_for<Spec: KernelSpec>(&self, call_name: &str, compute_dtype: Option<DType>) -> Result<Vec<&'static str>, BuildError> {
        self.backends_of_kind(Spec::KIND, call_name, compute_dtype)
    }

    fn backends_of_kind(&self, kernel: KernelKind, call_name: &str, compute_dtype: Option<DType>) -> Result<Vec<&'static str>, BuildError> {
        if let Some((_, backends)) = self.by_call.iter().find(|(name, _)| name == call_name) {
            return Ok(backends.clone());
        }
        if let Some(dtype) = compute_dtype {
            if let Some((_, _, backends)) = self.by_kind_and_dtype.iter().find(|(kind, entry_dtype, _)| *kind == kernel && *entry_dtype == dtype) {
                return Ok(backends.clone());
            }
        }
        if let Some((_, backends)) = self.by_kind.iter().find(|(kind, _)| *kind == kernel) {
            return Ok(backends.clone());
        }
        Err(BuildError::MissingBackendDefaults { call: call_name.to_string(), kind: kernel, compute_dtype })
    }

    /// Every call name in the table; compilation checks them against the recorded calls.
    pub fn call_names(&self) -> impl Iterator<Item = &str> {
        self.by_call.iter().map(|(name, _)| name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::BackendDefaults;
    use crate::timing::bridge::{BuildError, DType};
    use crate::timing::kernels::{RmsNormSpec, SingleGemmSpec};

    #[test]
    fn call_entry_wins_over_kind_entries() {
        let defaults = BackendDefaults::new()
            .kind::<SingleGemmSpec>(&["torch"])
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
            .call("lm_head", &["cublas"]);
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("lm_head", Some(DType::Bf16)).unwrap(), vec!["cublas"]);
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("qkv_proj", Some(DType::Bf16)).unwrap(), vec!["torch_linear"]);
    }

    #[test]
    fn kind_with_dtype_wins_over_kind() {
        let defaults = BackendDefaults::new()
            .kind::<SingleGemmSpec>(&["torch"])
            .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"]);
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("proj", Some(DType::Fp8E4m3)).unwrap(), vec!["deepgemm"]);
        // A different dtype, or a kernel without a compute dtype, falls back to the kind entry.
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("proj", Some(DType::Bf16)).unwrap(), vec!["torch"]);
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("proj", None).unwrap(), vec!["torch"]);
    }

    #[test]
    fn missing_entry_is_an_error() {
        let defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch"]);
        let error = defaults.backends_for::<RmsNormSpec>("input_norm", Some(DType::Bf16)).unwrap_err();
        assert!(matches!(&error, BuildError::MissingBackendDefaults { call, kind: "rms_norm", .. } if call == "input_norm"), "{error}");
        // A kind+dtype entry for another dtype and no kind entry: an error.
        let error = defaults.backends_for::<SingleGemmSpec>("proj", Some(DType::Fp8E4m3)).unwrap_err();
        assert!(matches!(error, BuildError::MissingBackendDefaults { kind: "single_gemm", compute_dtype: Some(DType::Fp8E4m3), .. }), "{error}");
    }
}
