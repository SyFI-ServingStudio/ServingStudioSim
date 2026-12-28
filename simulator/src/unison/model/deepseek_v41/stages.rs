//! How a pipeline splits the layers: the deployment parameters, what each stage holds, and what the engines accept.

use crate::contract::kv_layout::KvCacheLayout;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::BuildError;
use crate::unison::model::deepseek_v41::config::{
    stage_kv_cache_layout, BoundedReplay, DeepseekV41AttentionEntry, DeepseekV41CudaGraphs,
    DeepseekV41ModelCfg,
};
use crate::unison::model::deepseek_v41::data_parallel::DeepInferEngine;
use crate::unison::model::deepseek_v41::{config as deepseek_v41_config, data_parallel};
use crate::unison::model::pipeline::pp_indices;

pub(crate) const ARCH_KIND: &str = "deepseek_v41_vllm_pp";

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[derive(Clone, Debug)]
pub struct DeepseekV41VllmPpParallel {
    /// Pipeline stages, one GPU each.
    pub pp_size: u16,
    /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, in stage order.
    /// Empty: vLLM's default `get_pp_indices` split.
    pub layer_partition: Vec<u32>,
    pub gpu_name: String,
    /// Resolved `--max-model-len` ([`tp_arch::resolve_max_model_len`]).
    pub max_model_len: u32,
    /// vLLM's decoder SWA bounded replay ([`BoundedReplay`], on by default).
    pub decoder_swa_bounded_replay: bool,
    /// `--max-num-batched-tokens` (the chunk size).
    pub max_num_batched_tokens: u32,
    /// `--cudagraph-capture-sizes` (PIECEWISE token sizes; empty = eager).
    pub cudagraph_capture_sizes: Vec<u32>,
    /// Per stage, the decoder layer ranges it holds, overriding
    /// `layer_partition`. A stage may hold several ranges (a folded split:
    /// GPU0 `[0,10) + [20,30)`, GPU1 `[10,20) + [30,40)`); the layers before
    /// the replay cut and those after it must each run in stage order. A split
    /// whose back layers sit on a stage before the cut's front reaches it runs
    /// only with a deferred back pass ([`UnifiedArchInput::back_pass`]).
    pub stage_layers: Vec<Vec<(u32, u32)>>,
    /// How the cut layer's input reaches it ([`CutHandoff`]).
    pub cut_handoff: CutHandoff,
    /// `Some`: the DeepInfer engine's kernels on every stage (DeepGEMM mega
    /// MoE over the GPU's own 384 experts, DeepGEMM MXFP8 linears, YoCo keep
    /// rows), as for the DP arch ([`DeepInferEngine`]).
    pub deepinfer: Option<DeepInferEngine>,
}

/// Where the replay cut layer's `write_kv` runs and what carries the rows
/// that continue past the cut to the stage holding it.
/// - `V1`: every row's hidden state (4 hc streams + pre-mix) crosses;
///   `write_kv` runs on the cut layer's stage.
/// - `V2`: the continuing rows' full state crosses, every other row only its
///   collapsed hidden (bf16); `write_kv` on the cut layer's stage.
/// - `V3`: only the continuing rows' state crosses; `write_kv` runs on the
///   stage holding the layer before the cut and the cut source's new KV
///   entries (and the cut layer's SWA records the continuing rows read)
///   cross instead.
///
/// On a folded split `V1`/`V2` would run `write_kv` on the next microbatch
/// through the cut stage; it is costed on the same microbatch's front rows
/// (same work, shifted by one microbatch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CutHandoff {
    #[default]
    V1,
    V2,
    V3,
}

/// The KV source whose compressed cache `layer` reads: the latest source at
/// or below it, for a compressed layer (fork `attention.py`
/// `kv_source_layer_id`).
pub(crate) fn kv_source_of(model: &DeepseekV41ModelCfg, layer: u32) -> Option<u32> {
    if model.compress_ratios[layer as usize] == 0 {
        return None;
    }
    model
        .kv_source_layer_ids
        .iter()
        .copied()
        .filter(|&source| source <= layer)
        .max()
}

/// An index source that scores against another layer's index K cache.
pub(crate) fn is_index_non_owner(model: &DeepseekV41ModelCfg, layer: u32) -> bool {
    model.index_source_layer_ids.contains(&layer) && !model.kv_source_layer_ids.contains(&layer)
}

/// Each stage's `[start, end)` layer range: `layer_partition` when given,
/// else vLLM's `get_pp_indices`.
pub fn stage_ranges(
    num_layers: u32,
    parallel: &DeepseekV41VllmPpParallel,
) -> Result<Vec<(u32, u32)>, BuildError> {
    if parallel.pp_size < 2 || u32::from(parallel.pp_size) > num_layers {
        return Err(fit_failed(format!(
            "pp_size {} must be in 2..={num_layers}; one stage is not a pipeline",
            parallel.pp_size
        )));
    }
    let partition = &parallel.layer_partition;
    if partition.is_empty() {
        return Ok(pp_indices(num_layers, parallel.pp_size));
    }
    if partition.len() != usize::from(parallel.pp_size)
        || partition.contains(&0)
        || partition.iter().sum::<u32>() != num_layers
    {
        return Err(fit_failed(format!(
            "layer_partition {partition:?} must give {} positive layer counts summing to \
             {num_layers}",
            parallel.pp_size
        )));
    }
    let mut start = 0;
    Ok(partition
        .iter()
        .map(|&layers| {
            let range = (start, start + layers);
            start += layers;
            range
        })
        .collect())
}

/// `stage_layers` as a preset spells it: `start-end` ranges (end exclusive)
/// joined by `,`, stages joined by `;`. Empty: none.
pub fn parse_stage_layers(text: &str) -> anyhow::Result<Vec<Vec<(u32, u32)>>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(';')
        .map(|stage| {
            stage
                .split(',')
                .map(|range| {
                    let (start, end) = range.trim().split_once('-').ok_or_else(|| {
                        anyhow::anyhow!("stage_layers range {range:?} is not start-end")
                    })?;
                    Ok((start.trim().parse()?, end.trim().parse()?))
                })
                .collect()
        })
        .collect()
}

/// Each stage's layer ranges: `stage_layers` when given (validated), else
/// one contiguous range from [`stage_ranges`].
pub fn stage_layer_lists(
    num_layers: u32,
    parallel: &DeepseekV41VllmPpParallel,
) -> Result<Vec<Vec<(u32, u32)>>, BuildError> {
    if parallel.stage_layers.is_empty() {
        return Ok(stage_ranges(num_layers, parallel)?
            .into_iter()
            .map(|range| vec![range])
            .collect());
    }
    let lists = &parallel.stage_layers;
    if lists.len() != usize::from(parallel.pp_size) || parallel.pp_size < 2 {
        return Err(fit_failed(format!(
            "stage_layers {lists:?} must list pp_size {} >= 2 stages",
            parallel.pp_size
        )));
    }
    let mut seen = vec![false; num_layers as usize];
    for list in lists {
        if list.is_empty() || list.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(fit_failed(format!(
                "stage_layers {list:?}: a stage needs ascending, disjoint ranges"
            )));
        }
        for &(start, end) in list {
            if start >= end || end > num_layers {
                return Err(fit_failed(format!("stage_layers range {start}..{end}")));
            }
            for layer in start..end {
                if std::mem::replace(&mut seen[layer as usize], true) {
                    return Err(fit_failed(format!("layer {layer} is on two stages")));
                }
            }
        }
    }
    if seen.iter().any(|&held| !held) {
        return Err(fit_failed(format!(
            "stage_layers {lists:?} must cover layers 0..{num_layers}"
        )));
    }
    Ok(lists.clone())
}

/// The stage of every layer.
pub(crate) fn layer_places(num_layers: u32, lists: &[Vec<(u32, u32)>]) -> Vec<u16> {
    let mut place = vec![0_u16; num_layers as usize];
    for (stage, list) in lists.iter().enumerate() {
        for &(start, end) in list {
            for layer in start..end {
                place[layer as usize] = stage as u16;
            }
        }
    }
    place
}

/// A stage's ranges split at `cut` (front first, then late, each ascending).
pub(crate) fn stage_segments(list: &[(u32, u32)], cut: Option<u32>) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for &(start, end) in list {
        match cut {
            Some(cut) if start < cut && cut < end => {
                out.push((start, cut));
                out.push((cut, end));
            }
            _ => out.push((start, end)),
        }
    }
    out
}

/// [`fork_accepts`] over per-stage layer ranges.
pub fn fork_accepts_lists(
    model: &DeepseekV41ModelCfg,
    lists: &[Vec<(u32, u32)>],
    replay: bool,
) -> bool {
    let place = layer_places(model.num_layers, lists);
    let groups_intact = (0..model.num_layers).all(|layer| {
        kv_source_of(model, layer).map_or(true, |s| place[s as usize] == place[layer as usize])
    });
    let replay_ok = !replay
        || BoundedReplay::from_model(model).map_or(true, |rule| {
            (rule.cut_layer..model.num_layers)
                .all(|layer| place[layer as usize] == place[rule.cut_layer as usize])
        });
    groups_intact && replay_ok
}

/// The KV sources a stage holding `layers` reads but does not hold, with
/// whether it reads each one's index K cache: the copies it keeps.
pub(crate) fn copied_sources(model: &DeepseekV41ModelCfg, layers: &[u32]) -> Vec<(u32, bool)> {
    let mut copies: Vec<(u32, bool)> = Vec::new();
    for &layer in layers {
        let Some(source) = kv_source_of(model, layer).filter(|s| !layers.contains(s)) else {
            continue;
        };
        let indexed = is_index_non_owner(model, layer);
        match copies.iter_mut().find(|(s, _)| *s == source) {
            Some(copy) => copy.1 |= indexed,
            None => copies.push((source, indexed)),
        }
    }
    copies
}

/// The stage that writes a KV source's entries.
pub(crate) fn kv_writer(place: &[u16], cut: Option<u32>, handoff: CutHandoff, source: u32) -> u16 {
    match cut {
        Some(cut) if source == cut && handoff == CutHandoff::V3 => place[cut as usize - 1],
        _ => place[source as usize],
    }
}

/// Whether the last stage returns the cut layer's input to the first (a folded split). Only a return to the first stage is
/// modeled, for the cut and for the KV sources read before their writer.
pub(crate) fn returns_the_cut(
    model: &DeepseekV41ModelCfg,
    place: &[u16],
    cut: Option<u32>,
    handoff: CutHandoff,
) -> Result<bool, BuildError> {
    let returns = match cut {
        Some(cut) => {
            let (from, to) = (place[cut as usize - 1], place[cut as usize]);
            match to {
                _ if to >= from => false,
                0 => true,
                _ => {
                    return Err(fit_failed(format!(
                        "the cut layer {cut} sits on stage {to}, before layer {} on stage \
                         {from}: only a return to the first stage is modeled",
                        cut - 1
                    )))
                }
            }
        }
        None => false,
    };
    let misplaced = model.kv_source_layer_ids.iter().rev().find(|&&source| {
        let writer = kv_writer(place, cut, handoff, source);
        (0..model.num_layers)
            .filter(|&l| kv_source_of(model, l) == Some(source))
            .any(|l| place[l as usize] < writer && place[l as usize] != 0)
    });
    match misplaced {
        Some(source) => Err(fit_failed(format!(
            "KV source {source} is read on a stage after the first but before its writer"
        ))),
        None => Ok(returns),
    }
}

/// What the engine fixes about one stage.
pub(crate) struct StageRules {
    /// The stage's layer ranges, split at the replay cut.
    pub(crate) layers: Vec<(u32, u32)>,
    /// On every stage with a layer at or past the cut, and on the one that writes the cut's KV.
    pub(crate) replay_rule: Option<BoundedReplay>,
    pub(crate) kv_cache_layout: KvCacheLayout,
    /// Upstream KV sources whose caches this stage keeps a copy of.
    pub(crate) copied_sources: Vec<(u32, bool)>,
}

/// What the engine fixes about a pipeline, besides its kernels.
pub(crate) struct PipelineRules {
    pub(crate) stages: Vec<StageRules>,
    /// The stage of each layer.
    pub(crate) place: Vec<u16>,
    pub(crate) replay: Option<BoundedReplay>,
    /// The split's back layers run before its front reaches the cut: every stage costs only a deferred back pass.
    pub(crate) deferred_only: bool,
    pub(crate) graphs: DeepseekV41CudaGraphs,
    /// The sliding window (rows a request keeps past the cut).
    pub(crate) window: u32,
    /// Whether the pinned vLLM fork runs this split ([`fork_accepts`]).
    pub(crate) fork_accepts: bool,
    /// The whole model's cache, one copy over the stages.
    pub(crate) kv_cache_layout: KvCacheLayout,
    /// Every KV source once, in the stage layouts' family.
    pub(crate) unique_kv_cache_layout: KvCacheLayout,
}

/// The checks a split needs, and its rules.
pub(crate) fn pipeline_rules(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmPpParallel,
    demand: &ExpertDemand,
) -> Result<PipelineRules, BuildError> {
    if !(1..=model.max_position_embeddings).contains(&parallel.max_model_len) {
        return Err(fit_failed(format!(
            "max_model_len must be 1..={} (max_position_embeddings), got {}",
            model.max_position_embeddings, parallel.max_model_len
        )));
    }
    if demand.num_experts() != model.num_experts as usize {
        return Err(fit_failed(format!(
            "expert demand covers {} experts, expected {}",
            demand.num_experts(),
            model.num_experts
        )));
    }
    let first = model.layer_kind(0);
    if first.engram || first.attention.entry != DeepseekV41AttentionEntry::Layer0Pre {
        return Err(fit_failed("layer 0 must be the plain layer-0 entry"));
    }
    let lists = stage_layer_lists(model.num_layers, parallel)?;
    // DeepInfer's YoCo truncation is the bounded-replay cut keeping
    // `yoco_keep_tokens` rows per request (as in the DP arch).
    let replay_on = match &parallel.deepinfer {
        Some(engine) => engine.yoco_keep_tokens.is_some(),
        None => parallel.decoder_swa_bounded_replay,
    };
    let rule = if replay_on {
        let mut rule = BoundedReplay::from_model(model)?;
        if let Some(keep) = parallel
            .deepinfer
            .and_then(|engine| engine.yoco_keep_tokens)
        {
            if keep < rule.window {
                return Err(fit_failed(format!(
                    "yoco_keep_tokens {keep} must cover the sliding window {}",
                    rule.window
                )));
            }
            rule.window = keep;
        }
        Some(rule)
    } else {
        None
    };
    if parallel
        .deepinfer
        .is_some_and(|engine| engine.num_redundant_experts > 0)
    {
        return Err(fit_failed(
            "a PP stage holds every expert (EP1): no redundant expert slots",
        ));
    }
    if parallel.deepinfer.is_some() {
        // The mega MoE prices each layer from its own routes.
        for layer in 0..model.num_layers {
            demand
                .layer(layer as usize)
                .map_err(|err| fit_failed(format!("mega MoE demand: {err:#}")))?;
        }
    }
    let graphs = DeepseekV41CudaGraphs::new(
        &parallel.cudagraph_capture_sizes,
        deepseek_v41_config::MAX_NUM_SEQS,
        &[1],
    );
    let multi_range = lists.iter().any(|list| list.len() > 1);
    if multi_range && rule.is_none() {
        return Err(fit_failed(
            "a stage with several layer ranges needs bounded replay (the back pass)",
        ));
    }
    let place = layer_places(model.num_layers, &lists);
    let cut = rule.map(|rule| rule.cut_layer);
    // Front layers, and late layers, each run in stage order.
    for (name, layers) in [
        (
            "front",
            (0..cut.unwrap_or(model.num_layers)).collect::<Vec<_>>(),
        ),
        (
            "late",
            (cut.unwrap_or(model.num_layers)..model.num_layers).collect(),
        ),
    ] {
        if layers
            .windows(2)
            .any(|w| place[w[0] as usize] > place[w[1] as usize])
        {
            return Err(fit_failed(format!(
                "the {name} layers must run in stage order: {lists:?}"
            )));
        }
    }
    let deferred_only = returns_the_cut(model, &place, cut, parallel.cut_handoff)?;
    let cut_stage = cut.map(|cut| kv_writer(&place, Some(cut), parallel.cut_handoff, cut));
    let last = lists.len() - 1;
    let mut stages = Vec::with_capacity(lists.len());
    for (index, list) in lists.iter().enumerate() {
        let layers = stage_segments(list, cut);
        let holds_late = cut.is_some_and(|cut| layers.iter().any(|&(_, end)| end > cut));
        let held: Vec<u32> = list.iter().flat_map(|&(start, end)| start..end).collect();
        let copies = copied_sources(model, &held);
        stages.push(StageRules {
            layers,
            replay_rule: rule.filter(|_| holds_late || cut_stage == Some(index as u16)),
            kv_cache_layout: match &parallel.deepinfer {
                Some(engine) => {
                    let own: Vec<u32> = model
                        .kv_source_layer_ids
                        .iter()
                        .copied()
                        .filter(|source| held.contains(source))
                        .collect();
                    let copied: Vec<u32> = copies.iter().map(|&(source, _)| source).collect();
                    // DeepInfer's MTP layers keep their sliding windows on
                    // the stage holding the last body layer.
                    let mtp = match index == last {
                        true => u64::from(deepseek_v41_config::MTP_LAYERS),
                        false => 0,
                    };
                    data_parallel::deepinfer_kv_cache_layout(
                        model,
                        &own,
                        &copied,
                        held.len() as u64,
                        mtp,
                        engine,
                    )
                }
                None => stage_kv_cache_layout(model, &held, &copies),
            },
            copied_sources: copies,
        });
    }
    let kv_cache_layout =
        deepseek_v41_config::kv_cache_layout(model, 1, 0).sharded(u32::from(parallel.pp_size));
    let unique_kv_cache_layout = match &parallel.deepinfer {
        Some(engine) => data_parallel::deepinfer_kv_cache_layout(
            model,
            &model.kv_source_layer_ids,
            &[],
            0,
            0,
            engine,
        ),
        None => stage_kv_cache_layout(model, &(0..model.num_layers).collect::<Vec<_>>(), &[]),
    };
    Ok(PipelineRules {
        stages,
        place,
        replay: rule,
        deferred_only,
        graphs,
        window: rule.map_or(model.sliding_window, |rule| rule.window),
        fork_accepts: fork_accepts_lists(model, &lists, rule.is_some()),
        kv_cache_layout,
        unique_kv_cache_layout,
    })
}
