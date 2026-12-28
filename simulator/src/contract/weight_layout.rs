//! What one replica of a model keeps as weights, layer by layer and part by
//! part.
//!
//! The weights counterpart of [`kv_layout`](crate::contract::kv_layout): an arch builds a
//! [`WeightLayout`] from the same model config and parallel layout its cost
//! tree is compiled from, so the bytes are the ones the arch prices, at the
//! precision it serves each matrix in. `simulator weights` and
//! `launcher <preset> --weight-report-json` print it.
//!
//! Every [`WeightComponent`] holds **one copy** of its tensors and says how that
//! copy sits on the ranks of one replica ([`WeightPlacement`]), as a KV part
//! does: `.sharded(n)` cuts it over `n` ranks (TP-split projections, experts
//! split by EP), `.replicated(m)` keeps `m` whole copies (DP attention, a
//! router every rank computes). `shards × replicas` is the rank count the
//! component spans: the replica's GPUs, or one pipeline stage's.
//!
//! A component also says how much of it one token reads ([`Activity`]), so the
//! report can give active parameters per token and the inputs of per-step
//! weight reads against the decode batch: every dense matrix is read once per
//! step, a routed expert only when some token of the step picks it, an
//! embedding row per token.

use std::collections::BTreeMap;

use serde::Serialize;

pub use crate::contract::kv_layout::ModelRole;

/// How one weight tensor is stored, scales included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormat {
    Bf16,
    Fp16,
    Fp32,
    /// FP8 E4M3 with one FP32 scale per 128x128 block (`weight_scale_inv`).
    Fp8Block128,
    /// FP8 E4M3 with one FP32 scale per output channel.
    Fp8PerChannel,
    /// FP8 E4M3 with one FP32 scale for the tensor.
    Fp8PerTensor,
    /// ModelOpt NVFP4: E2M1 pairs, one FP8 E4M3 scale per 16 input elements,
    /// and two FP32 scalars (`weight_scale_2`, `input_scale`).
    Nvfp4,
    /// OCP MXFP8: E4M3, one E8M0 scale per 32 input elements.
    Mxfp8,
    /// OCP MXFP4: E2M1 pairs, one E8M0 scale per 32 input elements.
    Mxfp4,
}

impl WeightFormat {
    /// Bytes of one `rows × cols` matrix (`rows` = output features, `cols` =
    /// input features, the dimension block scales run along).
    pub fn bytes(self, rows: u64, cols: u64) -> u64 {
        let elements = rows * cols;
        match self {
            Self::Bf16 | Self::Fp16 => 2 * elements,
            Self::Fp32 => 4 * elements,
            Self::Fp8Block128 => elements + rows.div_ceil(128) * cols.div_ceil(128) * 4,
            Self::Fp8PerChannel => elements + rows * 4,
            Self::Fp8PerTensor => elements + 4,
            Self::Nvfp4 => elements.div_ceil(2) + rows * cols.div_ceil(16) + 2 * 4,
            Self::Mxfp8 => elements + rows * cols.div_ceil(32),
            Self::Mxfp4 => elements.div_ceil(2) + rows * cols.div_ceil(32),
        }
    }

    /// The 16-bit format of a model's master dtype.
    pub fn of_master(dtype: crate::timing::bridge::DType) -> Self {
        use crate::timing::bridge::DType;
        match dtype {
            DType::Fp16 => Self::Fp16,
            DType::Fp32 => Self::Fp32,
            _ => Self::Bf16,
        }
    }
}

/// One named tensor, `count` times (one per expert for an expert bank).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightTensor {
    pub name: &'static str,
    /// Output features.
    pub rows: u64,
    /// Input features; 1 for a vector (a norm's scale, a bias).
    pub cols: u64,
    pub count: u64,
    pub format: WeightFormat,
}

impl WeightTensor {
    pub fn matrix(name: &'static str, rows: u64, cols: u64, format: WeightFormat) -> Self {
        Self {
            name,
            rows,
            cols,
            count: 1,
            format,
        }
    }

    pub fn vector(name: &'static str, len: u64, format: WeightFormat) -> Self {
        Self::matrix(name, len, 1, format)
    }

    pub fn times(mut self, count: u64) -> Self {
        self.count *= count;
        self
    }

    pub fn params(&self) -> u64 {
        self.rows * self.cols * self.count
    }

    pub fn bytes(&self) -> u64 {
        self.format.bytes(self.rows, self.cols) * self.count
    }
}

#[derive(Serialize)]
struct WeightTensorJson {
    name: &'static str,
    shape: [u64; 2],
    count: u64,
    format: WeightFormat,
    params: u64,
    bytes: u64,
}

/// What part of the model a component is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightRole {
    /// Attention or linear-attention projections (Q/K/V/O, MLA down/up
    /// projections, KDA/GDN projections, gates and short convolutions).
    Attention,
    /// A sparse-attention indexer's projections.
    Indexer,
    RoutedExperts,
    SharedExperts,
    Router,
    DenseMlp,
    /// RMSNorm/LayerNorm scales.
    Norms,
    /// Hyper-connection (mHC) mixing weights.
    ResidualMix,
    Embedding,
    LmHead,
    /// Anything else the arch keeps (a draft's fusion projection).
    Other,
}

/// How much of a component one token reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Activity {
    /// Every parameter, every token.
    Dense,
    /// One table row per token (an embedding lookup).
    Lookup,
    /// `top_k` of the component's `experts` equal experts per token. Each
    /// expert is cut into `slices` pieces on as many ranks (MoE TP), the
    /// placement's other shards splitting the experts themselves (EP). The
    /// ranks hold `slots` expert copies in all: `experts`, plus the redundant
    /// (EPLB) ones.
    TopK {
        experts: u64,
        top_k: u64,
        slices: u32,
        slots: u64,
    },
}

/// How one copy of a component sits on the ranks it spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct WeightPlacement {
    pub shards: u32,
    pub replicas: u32,
    /// First rank of the subgroup the copies sit on; `None` spans every GPU
    /// of the replica (or of one pipeline stage).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_rank: Option<u32>,
}

impl WeightPlacement {
    pub const ONE: Self = Self {
        shards: 1,
        replicas: 1,
        first_rank: None,
    };

    pub fn sharded(shards: u32) -> Self {
        Self::split(shards, 1)
    }

    pub fn replicated(replicas: u32) -> Self {
        Self::split(1, replicas)
    }

    /// `shards` slices, each kept `replicas` times.
    pub fn split(shards: u32, replicas: u32) -> Self {
        Self {
            shards,
            replicas,
            ..Self::ONE
        }
    }

    /// Put the copies on a subgroup of the GPUs, from rank `first` on.
    pub fn starting_at_rank(mut self, first: u32) -> Self {
        self.first_rank = Some(first);
        self
    }

    fn covers(&self, rank: u32) -> bool {
        self.first_rank
            .is_none_or(|first| (first..first + self.ranks()).contains(&rank))
    }

    pub fn ranks(&self) -> u32 {
        self.shards * self.replicas
    }
}

/// One component: a set of tensors with one role, placement and activity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightComponent {
    pub role: WeightRole,
    pub tensors: Vec<WeightTensor>,
    pub placement: WeightPlacement,
    pub activity: Activity,
    /// Pipeline stage holding it; 0 without pipeline parallelism.
    pub stage: u32,
}

impl WeightComponent {
    pub fn new(role: WeightRole, tensors: Vec<WeightTensor>) -> Self {
        Self {
            role,
            tensors,
            placement: WeightPlacement::ONE,
            activity: Activity::Dense,
            stage: 0,
        }
    }

    /// A bank of `experts` equal experts of which each token picks `top_k`;
    /// `per_expert` are one expert's tensors.
    pub fn experts(
        role: WeightRole,
        experts: u64,
        top_k: u64,
        per_expert: Vec<WeightTensor>,
    ) -> Self {
        Self {
            activity: Activity::TopK {
                experts,
                top_k,
                slices: 1,
                slots: experts,
            },
            ..Self::new(
                role,
                per_expert.into_iter().map(|t| t.times(experts)).collect(),
            )
        }
    }

    pub fn placed(mut self, placement: WeightPlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Cut each expert of a bank over `slices` ranks of its placement.
    pub fn sliced(mut self, slices: u32) -> Self {
        if let Activity::TopK { slices: s, .. } = &mut self.activity {
            *s = slices;
        }
        self
    }

    /// Keep `redundant` extra expert copies (EPLB) on the ranks. The model's
    /// params and bytes stay one copy of each expert; the per-GPU numbers
    /// count the extra slots.
    pub fn with_redundant(mut self, redundant: u64) -> Self {
        if let Activity::TopK { experts, slots, .. } = &mut self.activity {
            *slots = *experts + redundant;
        }
        self
    }

    /// Expert slots one GPU holds (a slice of each under MoE TP), and the bytes of
    /// its piece of one expert. `None` unless an expert bank.
    pub fn experts_per_gpu(&self) -> Option<(u64, f64)> {
        let Activity::TopK {
            experts,
            slices,
            slots,
            ..
        } = self.activity
        else {
            return None;
        };
        let by_expert = u64::from((self.placement.shards / slices).max(1));
        Some((
            slots.div_ceil(by_expert),
            (self.bytes() / experts) as f64 / f64::from(slices),
        ))
    }

    pub fn lookup(mut self) -> Self {
        self.activity = Activity::Lookup;
        self
    }

    pub fn params(&self) -> u64 {
        self.tensors.iter().map(WeightTensor::params).sum()
    }

    /// One copy's bytes.
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(WeightTensor::bytes).sum()
    }

    /// One GPU's bytes: one copy (and an expert bank's redundant slots) cut
    /// into `shards` slices.
    pub fn per_gpu_bytes(&self) -> f64 {
        let copies = match self.activity {
            Activity::TopK { experts, slots, .. } => slots as f64 / experts as f64,
            Activity::Dense | Activity::Lookup => 1.0,
        };
        self.bytes() as f64 * copies / f64::from(self.placement.shards)
    }

    pub fn active_params_per_token(&self) -> u64 {
        match self.activity {
            Activity::Dense | Activity::Lookup => self.params(),
            Activity::TopK { experts, top_k, .. } => self.params() / experts * top_k,
        }
    }
}

#[derive(Serialize)]
struct WeightComponentJson {
    role: WeightRole,
    params: u64,
    /// One copy.
    bytes: u64,
    /// One GPU's share of the ranks the component spans.
    per_gpu_bytes: f64,
    placement: WeightPlacement,
    activity: Activity,
    active_params_per_token: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    experts: Option<ExpertsJson>,
    #[serde(skip_serializing_if = "is_zero")]
    stage: u32,
    tensors: Vec<WeightTensorJson>,
}

/// An expert bank's per-expert numbers, for reads against the batch.
#[derive(Serialize)]
struct ExpertsJson {
    count: u64,
    top_k: u64,
    params_per_expert: u64,
    bytes_per_expert: u64,
    /// Expert copies over all ranks, redundant (EPLB) ones included.
    slots: u64,
    /// Expert slots resident on one GPU, whole or as a slice.
    per_gpu: u64,
    /// Bytes of one GPU's piece of one expert.
    bytes_per_expert_per_gpu: f64,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl From<&WeightComponent> for WeightComponentJson {
    fn from(c: &WeightComponent) -> Self {
        Self {
            role: c.role,
            params: c.params(),
            bytes: c.bytes(),
            per_gpu_bytes: c.per_gpu_bytes(),
            placement: c.placement,
            activity: c.activity,
            active_params_per_token: c.active_params_per_token(),
            experts: match c.activity {
                Activity::TopK {
                    experts,
                    top_k,
                    slots,
                    ..
                } => {
                    let (per_gpu, bytes_per_expert_per_gpu) =
                        c.experts_per_gpu().expect("an expert bank");
                    Some(ExpertsJson {
                        count: experts,
                        top_k,
                        params_per_expert: c.params() / experts,
                        bytes_per_expert: c.bytes() / experts,
                        slots,
                        per_gpu,
                        bytes_per_expert_per_gpu,
                    })
                }
                _ => None,
            },
            stage: c.stage,
            tensors: c
                .tensors
                .iter()
                .map(|t| WeightTensorJson {
                    name: t.name,
                    shape: [t.rows, t.cols],
                    count: t.count,
                    format: t.format,
                    params: t.params(),
                    bytes: t.bytes(),
                })
                .collect(),
        }
    }
}

/// A layer's attention, as a reader compares layers: the mechanism and the
/// shape fields it has.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AttentionDesc {
    /// `gqa`, `mla`, `dsa` (MLA with a sparse indexer), `kda`, `gdn`, `swa`, ...
    pub kind: &'static str,
    pub q_heads: u32,
    pub kv_heads: u32,
    /// Query/key head width (MLA: nope + rope).
    pub qk_head_dim: u32,
    pub v_head_dim: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qk_nope_head_dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qk_rope_head_dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_lora_rank: Option<u32>,
    /// MLA latent width.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_lora_rank: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// Tokens (or index entries) each query attends to under sparse attention.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sparse_top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexer: Option<IndexerDesc>,
    /// Element type of what the layer caches per token or per request.
    pub kv_dtype: String,
    /// Further mechanism parameters (a recurrent state's dtype, a conv width).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<&'static str, String>,
}

/// A sparse-attention indexer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IndexerDesc {
    pub heads: u32,
    pub head_dim: u32,
    pub top_k: u32,
    /// Tokens pooled into one index entry, when the indexer pools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool: Option<u32>,
}

/// One decoder layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerWeights {
    pub index: u32,
    /// Short label of the layer's shape, such as `kda+moe`; layers of one kind
    /// share their components' roles.
    pub kind: String,
    pub attention: AttentionDesc,
    pub components: Vec<WeightComponent>,
}

impl LayerWeights {
    pub fn params(&self) -> u64 {
        self.components.iter().map(WeightComponent::params).sum()
    }

    pub fn bytes(&self) -> u64 {
        self.components.iter().map(WeightComponent::bytes).sum()
    }

    /// Put every component on pipeline stage `stage`.
    pub fn on_stage(mut self, stage: u32) -> Self {
        for c in &mut self.components {
            c.stage = stage;
        }
        self
    }
}

/// One model's weights: its decoder layers in order, and what sits outside
/// them (embedding, final norm, LM head, an MTP or fusion head).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelWeights {
    pub role: ModelRole,
    pub layers: Vec<LayerWeights>,
    pub outside: Vec<WeightComponent>,
    /// Roles of target components this model reads instead of keeping its
    /// own (a draft that uses the target's embedding and LM head).
    pub shares_target: Vec<WeightRole>,
}

impl ModelWeights {
    pub fn target(layers: Vec<LayerWeights>, outside: Vec<WeightComponent>) -> Self {
        Self {
            role: ModelRole::Target,
            layers,
            outside,
            shares_target: Vec::new(),
        }
    }

    pub fn components(&self) -> impl Iterator<Item = &WeightComponent> + Clone {
        self.layers
            .iter()
            .flat_map(|l| l.components.iter())
            .chain(&self.outside)
    }
}

/// Every weight one replica keeps: the served model and, under speculative
/// decoding, its draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightLayout {
    /// GPUs one replica spans.
    pub gpus_per_replica: u32,
    /// Pipeline stages; each spans `gpus_per_replica / stages` GPUs.
    pub stages: u32,
    pub models: Vec<ModelWeights>,
}

impl WeightLayout {
    pub fn new(gpus_per_replica: u32, target: ModelWeights) -> Self {
        Self {
            gpus_per_replica,
            stages: 1,
            models: vec![target],
        }
    }

    pub fn with_stages(mut self, stages: u32) -> Self {
        self.stages = stages;
        self
    }

    pub fn with_draft(mut self, mut draft: ModelWeights) -> Self {
        draft.role = ModelRole::Draft;
        self.models.push(draft);
        self
    }

    /// Reject a component whose placement does not span one stage's GPUs, or
    /// that sits on a stage past the last.
    pub fn check_placement(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.stages > 0 && self.gpus_per_replica % self.stages == 0,
            "{} GPUs do not split into {} pipeline stages",
            self.gpus_per_replica,
            self.stages
        );
        let stage_gpus = self.gpus_per_replica / self.stages;
        for model in &self.models {
            for c in model.components() {
                anyhow::ensure!(
                    match c.placement.first_rank {
                        None => c.placement.ranks() == stage_gpus,
                        Some(first) => first + c.placement.ranks() <= stage_gpus,
                    } && c.stage < self.stages,
                    "{:?} weights placed {}x{} from rank {} on stage {}, but a stage spans \
                     {stage_gpus} GPUs of {} stages",
                    c.role,
                    c.placement.shards,
                    c.placement.replicas,
                    c.placement.first_rank.unwrap_or(0),
                    c.stage,
                    self.stages
                );
            }
        }
        Ok(())
    }
}

/// The report of one layout: the layout itself as JSON plus what a reader
/// derives from it — totals, active parameters per token, each layer's
/// difference from the majority layer, per-GPU bytes and the inputs of
/// per-step weight reads against the decode batch.
#[derive(Serialize)]
pub struct WeightReport {
    pub gpus_per_replica: u32,
    pub stages: u32,
    pub models: Vec<ModelReport>,
}

#[derive(Serialize)]
pub struct ModelReport {
    role: ModelRole,
    summary: ModelSummary,
    by_role: Vec<RoleTotal>,
    layers: Vec<LayerReport>,
    outside: Vec<WeightComponentJson>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    shares_target: Vec<WeightRole>,
    decode_reads: DecodeReads,
}

#[derive(Serialize)]
struct ModelSummary {
    layers: usize,
    params: u64,
    bytes: u64,
    /// Every component a token reads, the embedding table included (the
    /// usual "active parameters" convention).
    active_params_per_token: u64,
    /// The same without the embedding table, of which a token reads one row.
    active_params_per_token_excluding_embedding: u64,
    /// The bytes on each GPU, per pipeline stage; on the fullest one when
    /// some weights sit on a subgroup of the GPUs.
    per_gpu_bytes_by_stage: Vec<f64>,
    /// The kind most layers have.
    majority_kind: String,
}

#[derive(Serialize)]
struct RoleTotal {
    role: WeightRole,
    params: u64,
    bytes: u64,
    active_params_per_token: u64,
}

#[derive(Serialize)]
struct LayerReport {
    index: u32,
    kind: String,
    attention: AttentionDesc,
    params: u64,
    bytes: u64,
    active_params_per_token: u64,
    /// What sets this layer apart from the first layer of the majority kind;
    /// empty when nothing does.
    differs_from_majority: Vec<String>,
    components: Vec<WeightComponentJson>,
}

/// Per-step weight reads on one GPU against the decode batch `B`, summed over
/// pipeline stages (each stage's GPU reads its own layers once per step):
///
/// `reads(B) = dense_bytes_per_gpu + B × lookup_row_bytes
///            + Σ_banks layers × bytes_per_expert_per_gpu × experts_per_gpu
///                × (1 − (1 − top_k / expert_slots)^B)`
///
/// under uniform routing, where the last factor is the chance a resident
/// expert slot is picked by at least one of `B × 1` tokens (`expert_slots` is
/// `experts` without redundant copies).
#[derive(Serialize)]
struct DecodeReads {
    formula: &'static str,
    /// Matrices every step reads whole, per GPU (the fullest one).
    dense_bytes_per_gpu: f64,
    /// Bytes of one embedding row per token.
    lookup_row_bytes: u64,
    /// One entry per distinct expert bank shape.
    expert_banks: Vec<ExpertBank>,
}

#[derive(Serialize, PartialEq)]
struct ExpertBank {
    layers: u32,
    experts: u64,
    expert_slots: u64,
    top_k: u64,
    experts_per_gpu: u64,
    bytes_per_expert_per_gpu: f64,
    role: WeightRole,
}

const READS_FORMULA: &str = "dense_bytes_per_gpu + B * lookup_row_bytes + sum over expert_banks \
     of layers * experts_per_gpu * bytes_per_expert_per_gpu * (1 - (1 - top_k / expert_slots)^B)";

impl WeightLayout {
    pub fn report(&self) -> WeightReport {
        WeightReport {
            gpus_per_replica: self.gpus_per_replica,
            stages: self.stages,
            models: self.models.iter().map(|m| self.model_report(m)).collect(),
        }
    }

    fn model_report(&self, model: &ModelWeights) -> ModelReport {
        let majority = majority_kind(&model.layers);
        let reference = model.layers.iter().find(|l| l.kind == majority);
        let per_gpu_by_stage = (0..self.stages)
            .map(|stage| fullest_rank_bytes(model.components().filter(|c| c.stage == stage)))
            .collect();
        let mut by_role: BTreeMap<WeightRole, RoleTotal> = BTreeMap::new();
        for c in model.components() {
            let total = by_role.entry(c.role).or_insert(RoleTotal {
                role: c.role,
                params: 0,
                bytes: 0,
                active_params_per_token: 0,
            });
            total.params += c.params();
            total.bytes += c.bytes();
            total.active_params_per_token += c.active_params_per_token();
        }
        let active: u64 = model
            .components()
            .map(WeightComponent::active_params_per_token)
            .sum();
        let embedding: u64 = model
            .components()
            .filter(|c| c.activity == Activity::Lookup)
            .map(WeightComponent::params)
            .sum();
        ModelReport {
            role: model.role,
            summary: ModelSummary {
                layers: model.layers.len(),
                params: model.components().map(WeightComponent::params).sum(),
                bytes: model.components().map(WeightComponent::bytes).sum(),
                active_params_per_token: active,
                active_params_per_token_excluding_embedding: active - embedding,
                per_gpu_bytes_by_stage: per_gpu_by_stage,
                majority_kind: majority.clone(),
            },
            by_role: by_role.into_values().collect(),
            layers: model
                .layers
                .iter()
                .map(|layer| LayerReport {
                    index: layer.index,
                    kind: layer.kind.clone(),
                    attention: layer.attention.clone(),
                    params: layer.params(),
                    bytes: layer.bytes(),
                    active_params_per_token: layer
                        .components
                        .iter()
                        .map(WeightComponent::active_params_per_token)
                        .sum(),
                    differs_from_majority: reference
                        .map(|r| differences(layer, r))
                        .unwrap_or_default(),
                    components: layer.components.iter().map(Into::into).collect(),
                })
                .collect(),
            outside: model.outside.iter().map(Into::into).collect(),
            shares_target: model.shares_target.clone(),
            decode_reads: decode_reads(model),
        }
    }
}

fn majority_kind(layers: &[LayerWeights]) -> String {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for layer in layers {
        match counts.iter_mut().find(|(kind, _)| *kind == layer.kind) {
            Some((_, n)) => *n += 1,
            None => counts.push((&layer.kind, 1)),
        }
    }
    // First-seen order breaks ties.
    counts
        .iter()
        .fold(None::<(&str, usize)>, |best, &(kind, n)| match best {
            Some((_, m)) if m >= n => best,
            _ => Some((kind, n)),
        })
        .map(|(kind, _)| kind.to_string())
        .unwrap_or_default()
}

/// What sets `layer` apart from `reference`: its attention fields, the roles
/// it holds and, role by role, its parameter count.
fn differences(layer: &LayerWeights, reference: &LayerWeights) -> Vec<String> {
    let mut out = Vec::new();
    let a = serde_json::to_value(&layer.attention).expect("attention serializes");
    let b = serde_json::to_value(&reference.attention).expect("attention serializes");
    if layer.attention.kind != reference.attention.kind {
        // A different mechanism: its kind says it; the fields follow from it.
        out.push(format!(
            "attention {} (majority {})",
            layer.attention.kind, reference.attention.kind
        ));
    } else if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
        let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
        for key in keys {
            let (x, y) = (a.get(key), b.get(key));
            if x != y {
                out.push(format!(
                    "attention.{key}: {} (majority {})",
                    show(x),
                    show(y)
                ));
            }
        }
    }
    let roles = |l: &LayerWeights| -> BTreeMap<WeightRole, u64> {
        let mut m = BTreeMap::new();
        for c in &l.components {
            *m.entry(c.role).or_insert(0) += c.params();
        }
        m
    };
    let (mine, theirs) = (roles(layer), roles(reference));
    for (role, params) in &mine {
        match theirs.get(role) {
            None => out.push(format!("has {} ({params} params)", role_name(*role))),
            Some(other) if other != params => out.push(format!(
                "{} {params} params (majority {other})",
                role_name(*role)
            )),
            _ => {}
        }
    }
    for role in theirs.keys().filter(|r| !mine.contains_key(r)) {
        out.push(format!("no {}", role_name(*role)));
    }
    out
}

fn show(value: Option<&serde_json::Value>) -> String {
    match value {
        None => "none".to_string(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    }
}

fn role_name(role: WeightRole) -> String {
    serde_json::to_value(role)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// The bytes `components` put on one GPU: on the fullest rank when a placement
/// covers only a subgroup of the ranks.
fn fullest_rank_bytes<'a>(components: impl Iterator<Item = &'a WeightComponent> + Clone) -> f64 {
    // What a rank holds changes only where a subgroup starts or ends.
    let mut ranks = vec![0];
    for p in components.clone().map(|c| c.placement) {
        if let Some(first) = p.first_rank {
            ranks.extend([first, first + p.ranks()]);
        }
    }
    ranks.sort_unstable();
    ranks.dedup();
    ranks
        .into_iter()
        .map(|rank| {
            components
                .clone()
                .filter(|c| c.placement.covers(rank))
                .fold(0.0, |sum, c| sum + c.per_gpu_bytes())
        })
        .fold(0.0, f64::max)
}

fn decode_reads(model: &ModelWeights) -> DecodeReads {
    let mut lookup_row_bytes = 0;
    let mut banks: Vec<ExpertBank> = Vec::new();
    for c in model.components() {
        match c.activity {
            Activity::Dense => {}
            Activity::Lookup => {
                // One row of the table: its bytes over its rows.
                lookup_row_bytes += c
                    .tensors
                    .iter()
                    .map(|t| t.bytes() / (t.rows * t.count).max(1))
                    .sum::<u64>();
            }
            Activity::TopK {
                experts,
                top_k,
                slots,
                ..
            } => {
                let (experts_per_gpu, bytes_per_expert_per_gpu) =
                    c.experts_per_gpu().expect("an expert bank");
                let bank = ExpertBank {
                    layers: 1,
                    experts,
                    expert_slots: slots,
                    top_k,
                    experts_per_gpu,
                    bytes_per_expert_per_gpu,
                    role: c.role,
                };
                match banks.iter_mut().find(|b| {
                    b.experts == bank.experts
                        && b.expert_slots == bank.expert_slots
                        && b.top_k == bank.top_k
                        && b.experts_per_gpu == bank.experts_per_gpu
                        && b.bytes_per_expert_per_gpu == bank.bytes_per_expert_per_gpu
                        && b.role == bank.role
                }) {
                    Some(b) => b.layers += 1,
                    None => banks.push(bank),
                }
            }
        }
    }
    DecodeReads {
        formula: READS_FORMULA,
        dense_bytes_per_gpu: fullest_rank_bytes(
            model.components().filter(|c| c.activity == Activity::Dense),
        ),
        lookup_row_bytes,
        expert_banks: banks,
    }
}

/// GQA projections (`q_heads`, `kv_heads` of `head_dim`, model width
/// `hidden`) cut over `tp` ranks and kept by `dp` groups. KV heads fewer than
/// the TP ranks are repeated (vLLM's `num_kv_head_replicas`), so they become a
/// component of their own placed `kv_heads × (tp / kv_heads · dp)`.
pub fn gqa_attention(
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    format: WeightFormat,
    tp: u32,
    dp: u32,
) -> Vec<WeightComponent> {
    let q_o = |qkv_rows: u64| {
        vec![
            WeightTensor::matrix("qkv_proj", qkv_rows, hidden, format),
            WeightTensor::matrix("o_proj", hidden, q_heads * head_dim, format),
        ]
    };
    if kv_heads >= u64::from(tp) {
        return vec![WeightComponent::new(
            WeightRole::Attention,
            q_o((q_heads + 2 * kv_heads) * head_dim),
        )
        .placed(WeightPlacement::split(tp, dp))];
    }
    let kv_shards = kv_heads as u32;
    vec![
        WeightComponent::new(WeightRole::Attention, q_o(q_heads * head_dim))
            .placed(WeightPlacement::split(tp, dp)),
        WeightComponent::new(
            WeightRole::Attention,
            vec![WeightTensor::matrix(
                "kv_proj",
                2 * kv_heads * head_dim,
                hidden,
                format,
            )],
        )
        .placed(WeightPlacement::split(kv_shards, tp / kv_shards * dp)),
    ]
}

#[cfg(test)]
mod tests {
    use crate::contract::weight_layout::*;

    #[test]
    fn block_scaled_formats_count_their_scales() {
        // 4096 x 4096: 128x128 FP8 blocks carry 32x32 FP32 scales.
        assert_eq!(
            WeightFormat::Fp8Block128.bytes(4096, 4096),
            4096 * 4096 + 32 * 32 * 4
        );
        // NVFP4: half a byte per value, one FP8 scale per 16, two FP32 scalars.
        assert_eq!(
            WeightFormat::Nvfp4.bytes(2048, 4096),
            2048 * 4096 / 2 + 2048 * 256 + 8
        );
        assert_eq!(WeightFormat::Mxfp4.bytes(64, 64), 64 * 32 + 64 * 2);
        assert_eq!(WeightFormat::Bf16.bytes(10, 1), 20);
    }

    fn layer(index: u32, kind: &str, attn: &'static str, ffn: WeightComponent) -> LayerWeights {
        LayerWeights {
            index,
            kind: kind.to_string(),
            attention: AttentionDesc {
                kind: attn,
                q_heads: 8,
                kv_heads: 2,
                qk_head_dim: 64,
                v_head_dim: 64,
                kv_dtype: "bf16".into(),
                ..Default::default()
            },
            components: vec![
                WeightComponent::new(
                    WeightRole::Attention,
                    vec![WeightTensor::matrix("qkv", 768, 512, WeightFormat::Bf16)],
                )
                .placed(WeightPlacement::sharded(2)),
                ffn,
            ],
        }
    }

    fn experts() -> WeightComponent {
        WeightComponent::experts(
            WeightRole::RoutedExperts,
            8,
            2,
            vec![WeightTensor::matrix("w13", 256, 512, WeightFormat::Nvfp4)],
        )
        .placed(WeightPlacement::sharded(2))
    }

    fn dense_mlp() -> WeightComponent {
        WeightComponent::new(
            WeightRole::DenseMlp,
            vec![WeightTensor::matrix("w13", 1024, 512, WeightFormat::Bf16)],
        )
        .placed(WeightPlacement::sharded(2))
    }

    /// A small hybrid: layer 0 dense, layers 1-2 MoE (one of them with a
    /// different attention), an embedding table outside.
    fn layout() -> WeightLayout {
        let embedding = WeightComponent::new(
            WeightRole::Embedding,
            vec![WeightTensor::matrix("embed", 100, 512, WeightFormat::Bf16)],
        )
        .lookup()
        .placed(WeightPlacement::replicated(2));
        WeightLayout::new(
            2,
            ModelWeights::target(
                vec![
                    layer(0, "gqa+dense", "gqa", dense_mlp()),
                    layer(1, "gqa+moe", "gqa", experts()),
                    layer(2, "swa+moe", "swa", experts()),
                    layer(3, "gqa+moe", "gqa", experts()),
                ],
                vec![embedding],
            ),
        )
    }

    #[test]
    fn active_params_count_top_k_experts_and_the_whole_table() {
        let layout = layout();
        layout.check_placement().unwrap();
        let report = serde_json::to_value(layout.report()).unwrap();
        let model = &report["models"][0];
        let expert_params = 256 * 512;
        let attn = 768 * 512;
        let embed = 100 * 512;
        assert_eq!(
            model["summary"]["active_params_per_token"],
            4 * attn + 1024 * 512 + 3 * 2 * expert_params + embed
        );
        assert_eq!(
            model["summary"]["active_params_per_token_excluding_embedding"],
            4 * attn + 1024 * 512 + 3 * 2 * expert_params
        );
        assert_eq!(
            model["summary"]["params"],
            4 * attn + 1024 * 512 + 3 * 8 * expert_params + embed
        );
    }

    #[test]
    fn each_layer_names_what_sets_it_apart_from_the_majority() {
        let report = serde_json::to_value(layout().report()).unwrap();
        let model = &report["models"][0];
        assert_eq!(model["summary"]["majority_kind"], "gqa+moe");
        let differs = |i: usize| model["layers"][i]["differs_from_majority"].clone();
        assert_eq!(differs(1), serde_json::json!([]));
        assert_eq!(
            differs(2),
            serde_json::json!(["attention swa (majority gqa)"])
        );
        assert_eq!(
            differs(0),
            serde_json::json!(["has dense_mlp (524288 params)", "no routed_experts"])
        );
    }

    #[test]
    fn decode_reads_give_each_gpu_its_dense_bytes_and_resident_experts() {
        let report = serde_json::to_value(layout().report()).unwrap();
        let reads = &report["models"][0]["decode_reads"];
        let attn_per_gpu = (768 * 512 * 2) as f64 / 2.0;
        let mlp_per_gpu = (1024 * 512 * 2) as f64 / 2.0;
        assert_eq!(
            reads["dense_bytes_per_gpu"].as_f64().unwrap(),
            4.0 * attn_per_gpu + mlp_per_gpu
        );
        assert_eq!(reads["lookup_row_bytes"], 512 * 2);
        let bank = &reads["expert_banks"][0];
        assert_eq!(bank["layers"], 3);
        assert_eq!(bank["experts_per_gpu"], 4);
        assert_eq!(
            bank["bytes_per_expert_per_gpu"].as_f64().unwrap(),
            WeightFormat::Nvfp4.bytes(256, 512) as f64
        );
    }

    #[test]
    fn a_placement_off_the_replica_width_is_rejected() {
        let mut layout = layout();
        layout.models[0].outside[0].placement = WeightPlacement::ONE;
        assert!(layout.check_placement().is_err());
    }

    /// Weights on a subgroup count on its ranks only: a GPU's bytes are the
    /// fullest rank's, not the sum of every subgroup's share.
    #[test]
    fn a_rank_subgroup_counts_on_its_own_ranks() {
        let part = |rows, placement| {
            WeightComponent::new(
                WeightRole::Attention,
                vec![WeightTensor::matrix("m", rows, 100, WeightFormat::Bf16)],
            )
            .placed(placement)
        };
        let of = |components| WeightLayout::new(4, ModelWeights::target(vec![], components));
        let layout = of(vec![
            part(4, WeightPlacement::replicated(4)),
            part(10, WeightPlacement::ONE.starting_at_rank(0)),
            part(60, WeightPlacement::sharded(3).starting_at_rank(1)),
        ]);
        layout.check_placement().unwrap();
        let report = serde_json::to_value(layout.report()).unwrap();
        let model = &report["models"][0];
        assert_eq!(
            model["summary"]["per_gpu_bytes_by_stage"],
            serde_json::json!([800.0 + 4000.0])
        );
        assert_eq!(model["decode_reads"]["dense_bytes_per_gpu"], 4800.0);
        assert_eq!(model["outside"][2]["placement"]["first_rank"], 1);
        assert!(model["outside"][0]["placement"].get("first_rank").is_none());

        let past_the_end = of(vec![part(
            60,
            WeightPlacement::sharded(3).starting_at_rank(2),
        )]);
        assert!(past_the_end.check_placement().is_err());
    }
}
