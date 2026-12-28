//! 部署：检查一次迭代的输入，构造 forward 用的各份批次。规则和原 arch 的 `normalize_speculative_input`、`Pass`，以及 GDN、PLE 两个
//! worklet 的 `Work` 相同。
//!
//! 一个 verify 请求正常带 draft 数 + 1 行。上下文快到 max_model_len 时调度器把它裁短，裁短的请求在各层归类不同：
//! - QSA 只有等宽的 decode 发射，裁短的走 prefill 那条路；
//! - GDN 和 PLE 的卷积：还带着 draft 的仍是 verify 请求（按满宽发射），只剩一行的是普通 decode；
//! - GDN 把普通 decode 当成一个 token 的 prefill。

use crate::arch::contract::SpeculativeArchInput;
use crate::unison::batch::{fits_capture, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// GDN 看到的批次：prefill 列表含只剩一行的 decode。
pub const GDN: &str = "gdn";
/// MTP 第一遍之后的各遍：每个请求一行。
pub const ENDPOINTS: &str = "endpoints";

// 整个迭代的批次和 ENDPOINTS 批次里的行数。
/// 图外（eager）的 kernel 发射的行数：整图重放时是补齐后的行数，否则是真实行数。
pub const EAGER_ROWS: RowCountSource = RowCountSource::Named("eager_rows");
/// QSA 的 decode 发射覆盖的请求数：整图重放时补齐的行也凑成整个请求。
pub const LAUNCHED_DECODES: RowCountSource = RowCountSource::Named("launched_decodes");
/// 残差流摊平后的行数：每路一行。
pub const STREAM_ROWS: RowCountSource = RowCountSource::Named("stream_rows");

// 只在整个迭代的批次里。
/// 目标模型要算 logits 的行：每个 prefill 请求一行，加全部 verify 行。
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// 算 n-gram 行号时查找的请求数。
pub const NGRAM_REQUESTS: RowCountSource = RowCountSource::Named("ngram_requests");

/// PLE 短卷积的一类请求：L1 的 mode、行数和条件的名字。
pub struct ShortConvClass {
    pub mode: &'static str,
    requests: &'static str,
    tokens_per_request: &'static str,
    present: &'static str,
}

impl ShortConvClass {
    pub fn requests(&self) -> RowCountSource {
        RowCountSource::Named(self.requests)
    }
    pub fn tokens_per_request(&self) -> RowCountSource {
        RowCountSource::Named(self.tokens_per_request)
    }
    pub fn is_present(&self) -> BatchPredicate {
        BatchPredicate::flag(self.present)
    }
}

pub const SHORT_CONV_CLASSES: [ShortConvClass; 3] = [
    ShortConvClass { mode: "decode", requests: "ple_decode_requests", tokens_per_request: "ple_decode_tokens", present: "ple_has_decode" },
    ShortConvClass { mode: "spec", requests: "ple_verify_requests", tokens_per_request: "ple_verify_tokens", present: "ple_has_verify" },
    ShortConvClass { mode: "prefill", requests: "ple_prefill_requests", tokens_per_request: "ple_prefill_tokens", present: "ple_has_prefill" },
];

// GDN 批次里的行数和条件。
pub const VERIFY_REQUESTS: RowCountSource = RowCountSource::Named("verify_requests");
/// 走分开的 conv + 递推的 verify 请求数；走融合 kernel 时是 0。
pub const UNFUSED_VERIFY_REQUESTS: RowCountSource = RowCountSource::Named("unfused_verify_requests");
pub const VERIFY_ROWS: RowCountSource = RowCountSource::Named("verify_rows");
pub const PREFILL_REQUESTS: RowCountSource = RowCountSource::Named("prefill_requests");
/// 打包序列的边界数：请求数 + 1。
pub const PREFILL_BOUNDARIES: RowCountSource = RowCountSource::Named("prefill_boundaries");
pub const PREFILL_ROWS: RowCountSource = RowCountSource::Named("prefill_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    EAGER_ROWS, LAUNCHED_DECODES, STREAM_ROWS, LOGITS_ROWS, NGRAM_REQUESTS, VERIFY_REQUESTS, UNFUSED_VERIFY_REQUESTS, VERIFY_ROWS,
    PREFILL_REQUESTS, PREFILL_BOUNDARIES, PREFILL_ROWS,
];

const FUSED_VERIFY: &str = "fused_verify";
const UNFUSED_VERIFY: &str = "unfused_verify";
const HAS_PREFILL_ROWS: &str = "has_prefill_rows";
const VERIFY_BESIDE_PREFILL: &str = "verify_beside_prefill";
const ONLY_UNFUSED_VERIFY: &str = "only_unfused_verify";
const GREEDY_TARGET: &str = "greedy_target";

/// 只有 verify 请求，而且融合的递推 + norm kernel 支持这个形状。
pub fn fused_verify() -> BatchPredicate {
    BatchPredicate::flag(FUSED_VERIFY)
}

/// 有 verify 请求走分开的 conv + 递推。
pub fn unfused_verify() -> BatchPredicate {
    BatchPredicate::flag(UNFUSED_VERIFY)
}

pub fn has_prefill_rows() -> BatchPredicate {
    BatchPredicate::flag(HAS_PREFILL_ROWS)
}

pub fn verify_beside_prefill() -> BatchPredicate {
    BatchPredicate::flag(VERIFY_BESIDE_PREFILL)
}

pub fn only_unfused_verify() -> BatchPredicate {
    BatchPredicate::flag(ONLY_UNFUSED_VERIFY)
}

/// 目标模型的 logits 取 argmax。vLLM 的拒绝采样直接读完整的 logits，所以这个部署里从不成立；原 arch 同样留着这个 slot。
pub fn greedy_target() -> BatchPredicate {
    BatchPredicate::flag(GREEDY_TARGET)
}

/// 部署和模型里影响批次的几个数。
pub struct BatchRules {
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// 升序、无重复；空是不用 CUDA graph。
    pub capture_sizes: Vec<u32>,
    pub stream_count: u32,
    pub fused_verify_supported: bool,
}

/// 一遍 forward 里的请求，按 QSA 的归类。
struct Requests {
    prefill_chunk_pairs: Vec<(u32, u32)>,
    /// 满宽的 decode 请求的上下文，每个 query_len 行。
    decode_kv_lens: Vec<u32>,
    query_len: u32,
}

/// verify 请求按 GDN 和 PLE 的归类。
struct VerifyClasses {
    requests: u32,
    rows: u32,
    /// 裁到只剩一行、不带 draft 的。
    single_row: u32,
}

impl BatchRules {
    fn verify_width(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// 检查输入并构造这一次迭代的批次。
    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let (draft_tokens, max_model_len) = (self.draft_tokens, self.max_model_len);
        if input.draft_tokens != draft_tokens {
            return Err(format!("input draft_tokens {} must match model draft_tokens {draft_tokens}", input.draft_tokens));
        }
        let [group] = input.groups.as_slice() else {
            return Err(format!("expected exactly one attention group, got {}", input.groups.len()));
        };
        let mut contexts = Vec::with_capacity(group.prefill_chunk_pairs.len() + group.decode_requests.len());
        let mut prefill_tokens = 0_u32;
        for (request, &(prefix_tokens, appended_tokens)) in group.prefill_chunk_pairs.iter().enumerate() {
            if appended_tokens == 0 {
                return Err(format!("prefill request {request} append must be nonzero"));
            }
            let context = prefix_tokens.checked_add(appended_tokens).ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
            if context > max_model_len {
                return Err(format!("prefill request {request} context {context} exceeds max_model_len {max_model_len}"));
            }
            prefill_tokens = prefill_tokens.checked_add(appended_tokens).ok_or("prefill token sum overflows u32")?;
            contexts.push(context);
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!("prefill_tokens {} must equal append sum {prefill_tokens}", group.prefill_tokens));
        }

        let mut decode_tokens = 0_u32;
        let mut decode_kv_lens = Vec::with_capacity(group.decode_requests.len());
        let mut clipped = Vec::new();
        for (request, decode) in group.decode_requests.iter().enumerate() {
            let is_clipped = decode.check_verify_row(draft_tokens, max_model_len).map_err(|reason| format!("decode request {request}: {reason}"))?;
            decode_tokens = decode_tokens.checked_add(decode.query_len).ok_or("decode token sum overflows u32")?;
            contexts.push(decode.kv_len);
            if is_clipped {
                clipped.push((decode.kv_len - decode.query_len, decode.query_len));
            } else {
                decode_kv_lens.push(decode.kv_len);
            }
        }
        if group.decode_tokens != decode_tokens {
            return Err(format!("decode_tokens {} must equal query_len sum {decode_tokens}", group.decode_tokens));
        }
        let total = prefill_tokens.checked_add(decode_tokens).ok_or("batch token sum overflows u32")?;
        if group.batch_tokens != total {
            return Err(format!("batch_tokens {} must equal prefill+decode {total}", group.batch_tokens));
        }
        if total == 0 {
            return Err("an iteration must carry at least one token".into());
        }

        let full_width = decode_kv_lens.len() as u32;
        let with_draft = clipped.iter().filter(|&&(_, rows)| rows > 1);
        let verify = VerifyClasses {
            requests: full_width + with_draft.clone().count() as u32,
            rows: full_width * self.verify_width() + with_draft.map(|&(_, rows)| rows).sum::<u32>(),
            single_row: clipped.iter().filter(|&&(_, rows)| rows == 1).count() as u32,
        };
        let request_count = contexts.len() as u32;
        // 第 i 遍在第 i 个 draft 位置上跑；各遍折成一份，用平均推进的位置数（向上取整）。
        let mean_advance = draft_tokens.div_ceil(2);
        let endpoint_contexts = contexts.into_iter().map(|context| context.saturating_add(mean_advance).min(max_model_len)).collect();
        let endpoints = self.pass(Requests { prefill_chunk_pairs: Vec::new(), decode_kv_lens: endpoint_contexts, query_len: 1 }, request_count);

        let mut prefill_chunk_pairs = group.prefill_chunk_pairs.clone();
        prefill_chunk_pairs.extend(clipped);
        let batch = self.pass(Requests { prefill_chunk_pairs, decode_kv_lens, query_len: self.verify_width() }, request_count);
        let gdn = self.gdn_batch(&batch, &group.prefill_chunk_pairs, &verify);
        let prefill_requests = group.prefill_chunk_pairs.len() as u32;
        Ok(self.with_short_convolutions(batch, prefill_requests, prefill_tokens, &verify)
            .with_row_count("logits_rows", prefill_requests + decode_tokens)
            .with_flag(GREEDY_TARGET, false)
            .with_named_batch(GDN, gdn)
            .with_named_batch(ENDPOINTS, endpoints))
    }

    /// 一遍 forward 的批次：补齐到捕获尺寸；全是满宽 decode、补齐后仍是整数个请求时整图重放，图外的 kernel 也按补齐后的行数发射。
    fn pass(&self, requests: Requests, request_count: u32) -> IterationBatch {
        let Requests { prefill_chunk_pairs, decode_kv_lens, query_len } = requests;
        let decode_count = decode_kv_lens.len() as u32;
        let decode_requests = decode_kv_lens.into_iter().map(|kv_len| DecodeRequest { kv_len, query_len, committed_rows: query_len }).collect();
        let mut batch = IterationBatch { request_count, prefill_chunk_pairs, decode_requests, ..Default::default() };
        batch.token_count = batch.prefill_token_count() + batch.decode_row_count();
        let mut batch = batch.with_graph_padding(&self.capture_sizes);
        let (tokens, padded) = (batch.token_count, batch.padded_token_count);
        let full_graph = batch.is_pure_decode() && fits_capture(&self.capture_sizes, padded) && padded.is_multiple_of(query_len);
        batch.replays_full_graph = full_graph;
        batch
            .with_row_count("eager_rows", if full_graph { padded } else { tokens })
            .with_row_count("launched_decodes", if full_graph { padded / query_len } else { decode_count })
            .with_row_count("stream_rows", self.stream_count * padded)
    }

    /// 没有某一类请求时，那次发射写零，行数记成 (1, 1)。
    fn with_short_convolutions(&self, batch: IterationBatch, prefill_requests: u32, prefill_tokens: u32, verify: &VerifyClasses) -> IterationBatch {
        // 全部 prefill 一次发射，按平均长度计价。
        let mean_prefill_length = ((f64::from(prefill_tokens) / f64::from(prefill_requests.max(1))).round() as u32).max(1);
        let launches = [(verify.single_row, 1), (verify.requests, self.verify_width()), (prefill_requests, mean_prefill_length)];
        let searched_requests = launches.iter().map(|&(requests, _)| requests).sum::<u32>();
        let eager_rows = batch.resolve_row_count(EAGER_ROWS);
        let batch = batch.with_row_count("ngram_requests", searched_requests.clamp(1, eager_rows.max(1)));
        SHORT_CONV_CLASSES.iter().zip(launches).fold(batch, |batch, (class, (requests, tokens_per_request))| {
            let present = requests > 0;
            let (requests, tokens_per_request) = if present { (requests, tokens_per_request) } else { (1, 1) };
            batch.with_row_count(class.requests, requests).with_row_count(class.tokens_per_request, tokens_per_request).with_flag(class.present, present)
        })
    }

    /// 只剩一行的 decode 接在 prefill 后面，各算一个 token 的 prefill。
    fn gdn_batch(&self, pass: &IterationBatch, scheduled_prefills: &[(u32, u32)], verify: &VerifyClasses) -> IterationBatch {
        let single_rows = std::iter::repeat_n((self.max_model_len - 2, 1), verify.single_row as usize);
        let prefill_chunk_pairs: Vec<(u32, u32)> = scheduled_prefills.iter().copied().chain(single_rows).collect();
        let prefill_requests = prefill_chunk_pairs.len() as u32;
        let (has_verify, has_prefill) = (verify.requests > 0, prefill_requests > 0);
        let fused = has_verify && !has_prefill && self.fused_verify_supported;
        let unfused = has_verify && !fused;
        let batch = IterationBatch {
            token_count: pass.token_count,
            padded_token_count: pass.padded_token_count,
            request_count: pass.request_count,
            prefill_chunk_pairs,
            ..Default::default()
        };
        let prefill_rows = batch.prefill_token_count();
        batch
            .with_row_count("verify_requests", verify.requests)
            .with_row_count("unfused_verify_requests", if unfused { verify.requests } else { 0 })
            .with_row_count("verify_rows", verify.rows)
            .with_row_count("prefill_requests", prefill_requests)
            .with_row_count("prefill_boundaries", prefill_requests + 1)
            .with_row_count("prefill_rows", prefill_rows)
            .with_flag(FUSED_VERIFY, fused)
            .with_flag(UNFUSED_VERIFY, unfused)
            .with_flag(HAS_PREFILL_ROWS, has_prefill)
            .with_flag(VERIFY_BESIDE_PREFILL, has_verify && has_prefill)
            .with_flag(ONLY_UNFUSED_VERIFY, unfused && !has_prefill)
    }
}
