//! 一个部署下每个 L1 kernel 的默认候选 backend：部署的建模决策，构建 kernel 时按它填 config 的 `backends`。
//!
//! 三级条目，越具体越优先：
//! - [`BackendDefaults::call`]：按不带层号的调用名（例如 `"dsa.q_absorb"`）；一个调用里有几个 kernel 时对每个都生效；
//! - [`BackendDefaults::kind_with_dtype`]：按 L1 kind 加 config 的 `compute_dtype()`；
//! - [`BackendDefaults::kind`]：按 L1 kind。
//!
//! 查找顺序：调用名 → kind + dtype → kind，都没有时报错（不用隐式默认）。preset 的 `backends:` 文件按完整 slot 名
//! 覆盖，在这之上，由 `Kernel::build` 处理。kind 用 `Spec` 类型参数写（取 `Spec::KIND`），写错 kind 编译不过。

use crate::timing::bridge::{BuildError, DType, KernelKind};
use crate::timing::kernels::engine::KernelSpec;

#[derive(Clone, Debug, Default)]
pub struct BackendDefaults {
    /// (调用名, 候选 backend)。
    by_call: Vec<(String, Vec<&'static str>)>,
    /// (L1 kind, compute dtype, 候选 backend)。
    by_kind_and_dtype: Vec<(KernelKind, DType, Vec<&'static str>)>,
    /// (L1 kind, 候选 backend)。
    by_kind: Vec<(KernelKind, Vec<&'static str>)>,
}

impl BackendDefaults {
    pub fn new() -> Self {
        Self::default()
    }

    /// 按 L1 kind 的条目。同一个 kind 只能写一次。
    pub fn kind<Spec: KernelSpec>(mut self, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "{} 的默认 backend 不能为空", Spec::KIND);
        assert!(self.by_kind.iter().all(|(kind, _)| *kind != Spec::KIND), "{} 的 kind 条目写了两次", Spec::KIND);
        self.by_kind.push((Spec::KIND, backends.to_vec()));
        self
    }

    /// 按 L1 kind 和 config 的 compute dtype 的条目。同一对 (kind, dtype) 只能写一次。
    pub fn kind_with_dtype<Spec: KernelSpec>(mut self, dtype: DType, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "{}/{} 的默认 backend 不能为空", Spec::KIND, dtype.as_str());
        assert!(self.by_kind_and_dtype.iter().all(|(kind, entry_dtype, _)| (*kind, *entry_dtype) != (Spec::KIND, dtype)),
            "{}/{} 的条目写了两次", Spec::KIND, dtype.as_str());
        self.by_kind_and_dtype.push((Spec::KIND, dtype, backends.to_vec()));
        self
    }

    /// 按调用名（`RecordedCall.name`，不带层号）的条目。同一个调用名只能写一次。
    /// 编译程序时检查：调用名没有匹配到录制里的任何调用就报错（防拼错）。
    pub fn call(mut self, call_name: &str, backends: &[&'static str]) -> Self {
        assert!(!backends.is_empty(), "调用 {call_name} 的默认 backend 不能为空");
        assert!(self.by_call.iter().all(|(name, _)| name != call_name), "调用 {call_name} 的条目写了两次");
        self.by_call.push((call_name.to_string(), backends.to_vec()));
        self
    }

    /// 调用 `call_name` 里一个 `Spec` kernel 的默认候选 backend：调用名 → kind + compute_dtype → kind。
    pub fn backends_for<Spec: KernelSpec>(&self, call_name: &str, compute_dtype: Option<DType>) -> Result<Vec<&'static str>, BuildError> {
        if let Some((_, backends)) = self.by_call.iter().find(|(name, _)| name == call_name) {
            return Ok(backends.clone());
        }
        if let Some(dtype) = compute_dtype {
            if let Some((_, _, backends)) = self.by_kind_and_dtype.iter().find(|(kind, entry_dtype, _)| *kind == Spec::KIND && *entry_dtype == dtype) {
                return Ok(backends.clone());
            }
        }
        if let Some((_, backends)) = self.by_kind.iter().find(|(kind, _)| *kind == Spec::KIND) {
            return Ok(backends.clone());
        }
        Err(BuildError::MissingBackendDefaults { call: call_name.to_string(), kind: Spec::KIND, compute_dtype })
    }

    /// 表里所有的调用名条目。编译时拿它对照录制的调用。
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
        // dtype 不匹配、或 kernel 没有 compute dtype 时落到 kind 条目。
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("proj", Some(DType::Bf16)).unwrap(), vec!["torch"]);
        assert_eq!(defaults.backends_for::<SingleGemmSpec>("proj", None).unwrap(), vec!["torch"]);
    }

    #[test]
    fn missing_entry_is_an_error() {
        let defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch"]);
        let error = defaults.backends_for::<RmsNormSpec>("input_norm", Some(DType::Bf16)).unwrap_err();
        assert!(matches!(&error, BuildError::MissingBackendDefaults { call, kind: "rms_norm", .. } if call == "input_norm"), "{error}");
        // 有 kind+dtype 条目但 dtype 不同，也没有 kind 条目：报错。
        let error = defaults.backends_for::<SingleGemmSpec>("proj", Some(DType::Fp8E4m3)).unwrap_err();
        assert!(matches!(error, BuildError::MissingBackendDefaults { kind: "single_gemm", compute_dtype: Some(DType::Fp8E4m3), .. }), "{error}");
    }
}
