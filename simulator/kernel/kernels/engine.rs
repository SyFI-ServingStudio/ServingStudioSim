//! Generic L1 kernel engine: per-kernel files implement `KernelSpec` once and
//! `Kernel<S>` provides build/eval + the `Probe` blanket impl.
//!
//! Engine knows nothing about specific kernel kinds: it only sees the sweep
//! grid, the cache kind, the bridge args, and the cache-coordinate projection
//! of the runtime input. Comm / compute / distribution-sensitive kernels are
//! all the same shape here — variations live in each per-kernel `KernelSpec`.

use std::any::{Any, TypeId};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock};

use crate::bridge::{ArgsPayload, ConfigGrid, KernelKind, KernelMetrics, PerfApiBridge};
use crate::cache::interp::{CoverageFlags, LeafMetrics};
use crate::cache::{BackendCache, CacheKind, OutlierKind, PeakRates};
use crate::lookup_warn::{self, FireContext, LookupSite, SiteInfo};
use crate::result::CacheProbe;
use crate::sweep::{SweepCoords, SweepGrid};
use crate::{BuildError, Coords, DType, Probe};

thread_local! {
    static ANSWERS_MISSES: Cell<bool> = const { Cell::new(false) };
}

/// Runs `run` with the structure-only kernels of this thread answering a
/// [`LeafMetrics::MISS`] when evaluated; outside it they panic, unless they were
/// built with [`PerfApiBridge::answering_misses`].
pub fn answering_misses<Out>(run: impl FnOnce() -> Out) -> Out {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ANSWERS_MISSES.set(self.0);
        }
    }
    let _restore = Restore(ANSWERS_MISSES.replace(true));
    run()
}

/// Per-kernel `*KernelConfig` contract: identity (`Hash + Eq`) + the required
/// `backends: Vec<&'static str>` field exposed via `backends()`. The proc-macro
/// `#[derive(KernelConfig)]` in `timing-kernel-derive` generates this impl by
/// reading `&self.backends` directly; structs without a `backends` field fail
/// to derive at the generated access site.
pub trait KernelConfig:
    std::hash::Hash + Eq + Clone + std::fmt::Debug + serde::Serialize + Send + Sync + 'static
{
    fn backends(&self) -> &[&'static str];
    /// Replace the candidate backend set. The `#[derive(KernelConfig)]` macro
    /// generates `self.backends = backends`. Called at `Kernel::build` when a
    /// per-role user override is active on the bridge, so the override lands in
    /// the config's identity (`Hash`/`describe_config`) before caches are fit.
    fn set_backends(&mut self, backends: Vec<&'static str>);
    /// Used in build-error messages, e.g. `"SingleGemmKernelConfig.backends"`.
    /// Auto-derived as `"{StructName}.backends"`.
    const BACKENDS_FIELD: &'static str;

    /// The field tagged `#[compute_dtype]`, if any. Derived.
    const COMPUTE_DTYPE_FIELD: Option<&'static str> = None;
    /// The `Option<DType>` field tagged `#[compute_dtype_override]`, if any:
    /// when set it is the compute dtype instead of `COMPUTE_DTYPE_FIELD`'s
    /// value. Derived.
    const COMPUTE_DTYPE_OVERRIDE_FIELD: Option<&'static str> = None;
    /// The field tagged `#[kv_dtype]`, if any. Derived.
    const KV_DTYPE_FIELD: Option<&'static str> = None;

    /// The GPU whose profiled rows this config caches. Part of the config
    /// identity (`Hash + Eq`), so distinct GPUs are distinct kernels / caches;
    /// passed to the bridge at `build` (`get_times` / `count_missing`) as the DB
    /// `gpu_name` key.
    fn gpu_name(&self) -> &str;

    /// The compute/activation dtype (a GEMM's `dtype`, attention's `q_dtype`), or
    /// `None` for a dtype-agnostic kernel (size-keyed comm, byte-keyed
    /// elementwise). `#[derive(KernelConfig)]` overrides the default from the
    /// field tagged `#[compute_dtype]`, or from the `#[compute_dtype_override]`
    /// field when that one is set. Emitted as a typed field in the enumerate
    /// record so the launcher's capability gate reads it directly — never
    /// re-parses `describe_config`.
    fn compute_dtype(&self) -> Option<DType> {
        None
    }

    /// The KV-cache dtype (attention only; from the field tagged `#[kv_dtype]`),
    /// or `None` elsewhere. Independent of `compute_dtype`: a bf16 query with an
    /// fp8 KV cache is a valid attention config.
    fn kv_dtype(&self) -> Option<DType> {
        None
    }

    /// The single structured kernel-config representation used by manifests,
    /// introspection and presentation. `Dim` values retain formula provenance.
    fn describe_config(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("KernelConfig must serialize to JSON")
    }

    /// The config's identity in its kernel-config record: every
    /// field except `gpu_name` and `backends`, which profile.db rows key in
    /// their own columns, with each `Dim` reduced to its value. Two configs
    /// that fold to the same shape share one identity however their dims were
    /// derived.
    fn identity(&self) -> serde_json::Value {
        identity_of(&|| self.describe_config())
    }
}

fn identity_of(describe_config: &dyn Fn() -> serde_json::Value) -> serde_json::Value {
    let mut identity = crate::dims::values_only(describe_config);
    let fields = identity
        .as_object_mut()
        .expect("KernelConfig must serialize as a struct");
    fields.remove("gpu_name");
    fields.remove("backends");
    identity
}

/// One impl per kernel kind. Declares the per-kernel types (Config / Input),
/// the `KIND` identifier, the three required dispatch fns (sweep_grid /
/// cache_kind / enumerate), and an optional config-aware cache projection.
/// Everything else lives in `Kernel<S>`; the `backends` invariant lives on
/// `KernelConfig`.
///
/// `KIND` is the single source of truth for this kernel's name: it doubles as
/// the error tag and as the Python facade stem. The bridge derives Python fn
/// names via `format!("get_{kind}_times")` / `format!("count_missing_{kind}")`,
/// matching `profiling/facade.py:_GENERATED_FACADES`. Adding a new kernel only
/// requires declaring this constant in `kernels/<name>.rs` — no central enum.
///
/// `enumerate` returns `Vec<ArgsPayload>` directly: the wire format is what
/// the bridge consumes, so a typed `Args` struct would be a pure intermediate.
/// Python's `KernelArgs` dataclass (and `coerce_args`) owns the schema check.
pub trait KernelSpec: 'static {
    type Config: KernelConfig;
    type Input: SweepCoords;

    const KIND: KernelKind;

    /// What an input past the measured range costs, and what says so. No default: every kernel states it.
    const PAST_GRID: PastGrid<Self::Config, Self::Input>;

    /// Profiler facade / `profile.db` table the specs are profiled against
    /// (`get_{profile_kind}_times`). Defaults to `KIND`. Override when a cache
    /// *variant* (same physical kernel, different cache axes) reuses an existing
    /// kernel's profiled rows: the variant carries its own `KIND` for the
    /// registry/identity but profiles through the base kind's facade + table.
    fn profile_kind() -> KernelKind {
        Self::KIND
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid;
    /// Default cache layout for this backend. Cache-shape differences driven
    /// by Config (e.g. fp8 vs fp16) live in separate Spec types; a dispatch
    /// branch inside one algorithm that adds a cache coordinate uses
    /// [`KernelSpec::cache_kind_for_config`] instead.
    fn cache_kind(backend: &'static str) -> CacheKind;

    /// The cache layout of one config. Most specs share [`KernelSpec::cache_kind`];
    /// a backend whose launch takes an input-dependent scheduling branch for
    /// some configs adds a coordinate for it and fits that config's cache with
    /// one more dimension.
    fn cache_kind_for_config(_config: &Self::Config, backend: &'static str) -> CacheKind {
        Self::cache_kind(backend)
    }

    /// The names of one config's cache coordinates, aligned with
    /// [`KernelSpec::cache_coords`]; differs from the Input's only when that
    /// config adds a coordinate.
    fn cache_coord_field_names(_config: &Self::Config) -> &'static [&'static str] {
        Self::Input::coord_field_names()
    }

    /// Project a physical runtime input into this spec's cache coordinates.
    /// Most kernels cache directly in [`SweepCoords::coords`] space; specs that
    /// need config-aware axes can override this hook without changing their
    /// public Input schema or the generic cache implementations.
    fn cache_coords(_config: &Self::Config, input: &Self::Input) -> Coords {
        input.coords()
    }

    /// Grid cells (row-major, aligned with `enumerate`) that are physically
    /// infeasible. Their profiled sample is forced non-finite at build so a
    /// multilinear cache drops them and renormalizes over feasible corners,
    /// instead of caching a fabricated value for a shape that can't occur.
    /// Default: all feasible (empty mask). Used by re-axis variants whose
    /// rectangular cache grid covers a non-rectangular feasible region (e.g. the
    /// `(A,B)` attn variant's `A < B/2` corner).
    fn infeasible_mask(_config: &Self::Config, _grid: &SweepGrid) -> Vec<bool> {
        Vec::new()
    }

    /// One interior plane of the grid, `(axis, coordinate)`, a backend may lack
    /// in profile.db: a point added to a shipped axis, which existing configs
    /// were not profiled at. A backend missing any row of the plane is fitted
    /// without it, i.e. on the grid that shipped before the point was added,
    /// with a `WARN` at build; it neither fails nor profiles the rows. They
    /// join the profiling work list only under [`OPTIONAL_GRID_ENV`]. Default:
    /// every cell is required.
    fn optional_plane(_config: &Self::Config) -> Option<(usize, f64)> {
        None
    }

    /// A finer grid of `backend` in coordinates of its own, for a backend whose
    /// time the shipped coordinates describe badly. It is used when profile.db
    /// holds every row of it; a backend missing any keeps the shipped grid and
    /// its prices, with a `WARN` at build. Its rows join the profiling work list
    /// only under [`OPTIONAL_GRID_ENV`]. Default: none.
    fn refined_grid(_config: &Self::Config, _backend: &'static str) -> Option<RefinedGrid> {
        None
    }

    /// The coordinates of [`Self::refined_grid`] for shipped cache coordinates.
    fn refined_coords(_config: &Self::Config, shipped: &Coords) -> Coords {
        *shipped
    }

    /// Whether `backend`'s code can run the grid cell `spec` (one `enumerate`
    /// row): a shape bound of one backend's production kernel that the others
    /// lack (a 16-bit row count, a minimum context). Default: every backend
    /// runs every cell.
    ///
    /// A cell `backend` cannot run is never sent to the profiler for it. For an
    /// input on the far side of such a cell the backend extrapolates from the
    /// cells it runs (flagged `EXTRAPOLATED`, a `reach` lookup warning), and
    /// best-of-N prefers a backend that reaches the input. Past the grid's own
    /// edge, where the backend is unmeasured rather than unable, it answers as
    /// [`Self::PAST_GRID`] says. A backend that runs no cell answers
    /// `NO_COVERAGE`.
    fn backend_runs(_config: &Self::Config, _backend: &'static str, _spec: &ArgsPayload) -> bool {
        true
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload>;

    /// Reject a config whose external inputs cannot be read, before anything
    /// builds on them.
    ///
    /// `enumerate` has no error channel -- it fills a grid, and a kernel with
    /// nothing to say about a cell has no way to say so -- which is right for
    /// the arithmetic every kernel does there, but not for a config that names
    /// a file. An arch builder proves such a file readable when it constructs
    /// the config; a config deserialized straight from JSON never went through
    /// one, so this runs at that boundary, and before any price grid is built.
    ///
    /// Default: nothing to check.
    fn validate_config(_config: &Self::Config) -> anyhow::Result<()> {
        Ok(())
    }
}

/// The SM count (`gpu/spec.json`) of the GPU a config names, for a kernel whose
/// launch follows it. An error where the catalog records none: such a kernel has
/// no launch shape there, and another GPU's count would price the wrong one.
pub(crate) fn sm_count(gpu_name: &str) -> anyhow::Result<u32> {
    common::gpu::sm_count(gpu_name).ok_or_else(|| {
        anyhow::anyhow!(
            "gpu/spec.json records no sm_count for {gpu_name:?}, which this kernel's launch depends on"
        )
    })
}

/// One backend's [`KernelSpec::refined_grid`].
pub struct RefinedGrid {
    pub grid: SweepGrid,
    /// Names of the grid's axes, for lookup warnings.
    pub axis_names: &'static [&'static str],
    pub cache_kind: CacheKind,
    /// The row of each cell, row-major; `None` for a cell that names no shape.
    pub specs: Vec<Option<ArgsPayload>>,
}

/// Set to `1` to count, export and profile the rows of
/// [`KernelSpec::optional_plane`] and [`KernelSpec::refined_grid`] like any
/// other missing row.
pub const OPTIONAL_GRID_ENV: &str = "SERVINGSTUDIO_OPTIONAL_GRID";

/// A kernel's rule for inputs past its measured range ([`KernelSpec::PAST_GRID`]).
pub enum PastGrid<C: 'static, I: 'static> {
    /// Every such input follows the table's trend ([`BackendCache::eval_past_grid`]).
    Trend(Basis),
    /// The kernel is known to behave otherwise for some inputs; the function's comment says how it is known.
    ByInput(fn(&C, &I, &'static str) -> OffGrid<I>),
}

impl<C, I> PastGrid<C, I> {
    fn answer(&self, config: &C, input: &I, backend: &'static str) -> OffGrid<I> {
        match self {
            PastGrid::Trend(_) => OffGrid::Trend,
            PastGrid::ByInput(rule) => rule(config, input, backend),
        }
    }
}

/// How far the trend can be trusted for a kernel. Not an opinion: `past_grid_tests` works it out from profile.db, by leaving out the
/// measured points within 4x of each end of each axis and predicting the end from the rest, and fails when the kernel says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Basis {
    /// On every axis nine of ten predictions are within 1.5x of the measurement.
    HeldOut,
    /// On some axis they are not (`tests/golden/arch/past_grid.json` has the errors). Measure further before relying on it.
    Rough,
    /// The measured tables are too short to try, or there are none.
    Untested,
}

/// A backend's answer for one input past its profiled grid.
pub enum OffGrid<I> {
    /// Follow the table's trend: [`BackendCache::eval_past_grid`].
    Trend,
    /// The nearest grid point's metrics. A spec picks it where its kernel's
    /// time measured flat past that edge (launch-bound small shapes).
    Edge,
    /// Hold the nearest grid point's achieved bandwidth, given the input's
    /// logical bytes. The bytes must be counted the way the profiler counts
    /// them for that backend, since the grid point's bandwidth comes from the
    /// profiler's own counts. A spec picks it when its kernel's bandwidth
    /// measured flat across its largest shapes.
    Bandwidth(f64),
    /// The input runs as these independent launches, one after another: the
    /// answer is the sum of theirs.
    Launches(Vec<I>),
}

impl<I> OffGrid<I> {
    /// The same answer with only the number of launches.
    fn without_inputs(self) -> OffGrid<()> {
        match self {
            OffGrid::Trend => OffGrid::Trend,
            OffGrid::Edge => OffGrid::Edge,
            OffGrid::Bandwidth(bytes) => OffGrid::Bandwidth(bytes),
            OffGrid::Launches(launches) => OffGrid::Launches(vec![(); launches.len()]),
        }
    }
}

/// What the trend of `S` rests on; `None` when `S` has a rule of its own.
const fn basis<S: KernelSpec>() -> Option<Basis> {
    match S::PAST_GRID {
        PastGrid::Trend(basis) => Some(basis),
        PastGrid::ByInput(_) => None,
    }
}

/// A [`KernelSpec`] with one config, its types erased. Builds, cold lookup paths
/// and `kernel-query` run on it, so their code is compiled once and not once per
/// kernel. [`Kernel::eval`] does not use it.
trait ConfiguredSpec {
    fn kind(&self) -> KernelKind;
    fn validate(&self) -> anyhow::Result<()>;
    fn profile_kind(&self) -> KernelKind;
    fn backends_field(&self) -> &'static str;
    fn backends(&self) -> &[&'static str];
    fn gpu_name(&self) -> &str;
    fn compute_dtype(&self) -> Option<DType>;
    fn kv_dtype(&self) -> Option<DType>;
    fn describe_config(&self) -> serde_json::Value;
    fn identity(&self) -> serde_json::Value;
    fn sweep_grid(&self) -> SweepGrid;
    fn infeasible_mask(&self, grid: &SweepGrid) -> Vec<bool>;
    fn optional_plane(&self) -> Option<(usize, f64)>;
    fn refined_grid(&self, backend: &'static str) -> Option<RefinedGrid>;
    fn refined_coords(&self, shipped: &Coords) -> Coords;
    fn cache_kind(&self, backend: &'static str) -> CacheKind;
    fn cache_coord_field_names(&self) -> &'static [&'static str];
    fn input_coord_field_names(&self) -> &'static [&'static str];
    fn backend_runs(&self, backend: &'static str, spec: &ArgsPayload) -> bool;
    fn enumerate(&self, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload>;
    fn spec_type(&self) -> TypeId;
    fn config_hash(&self) -> u64;
    fn is_config(&self, other: &dyn Any) -> bool;
    fn boxed_config(&self) -> Box<dyn Any + Send>;
}

struct Configured<'a, S: KernelSpec>(&'a S::Config);

impl<S: KernelSpec> ConfiguredSpec for Configured<'_, S> {
    fn kind(&self) -> KernelKind {
        S::KIND
    }
    fn validate(&self) -> anyhow::Result<()> {
        S::validate_config(self.0)
    }
    fn profile_kind(&self) -> KernelKind {
        S::profile_kind()
    }
    fn backends_field(&self) -> &'static str {
        S::Config::BACKENDS_FIELD
    }
    fn backends(&self) -> &[&'static str] {
        self.0.backends()
    }
    fn gpu_name(&self) -> &str {
        self.0.gpu_name()
    }
    fn compute_dtype(&self) -> Option<DType> {
        self.0.compute_dtype()
    }
    fn kv_dtype(&self) -> Option<DType> {
        self.0.kv_dtype()
    }
    fn describe_config(&self) -> serde_json::Value {
        self.0.describe_config()
    }
    fn identity(&self) -> serde_json::Value {
        self.0.identity()
    }
    fn sweep_grid(&self) -> SweepGrid {
        S::sweep_grid(self.0)
    }
    fn infeasible_mask(&self, grid: &SweepGrid) -> Vec<bool> {
        S::infeasible_mask(self.0, grid)
    }
    fn optional_plane(&self) -> Option<(usize, f64)> {
        S::optional_plane(self.0)
    }
    fn refined_grid(&self, backend: &'static str) -> Option<RefinedGrid> {
        S::refined_grid(self.0, backend)
    }
    fn refined_coords(&self, shipped: &Coords) -> Coords {
        S::refined_coords(self.0, shipped)
    }
    fn cache_kind(&self, backend: &'static str) -> CacheKind {
        S::cache_kind_for_config(self.0, backend)
    }
    fn cache_coord_field_names(&self) -> &'static [&'static str] {
        S::cache_coord_field_names(self.0)
    }
    fn input_coord_field_names(&self) -> &'static [&'static str] {
        S::Input::coord_field_names()
    }
    fn backend_runs(&self, backend: &'static str, spec: &ArgsPayload) -> bool {
        S::backend_runs(self.0, backend, spec)
    }
    fn enumerate(&self, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        S::enumerate(self.0, grid, backend)
    }
    fn spec_type(&self) -> TypeId {
        TypeId::of::<S>()
    }
    fn config_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.0.hash(&mut hasher);
        hasher.finish()
    }
    fn is_config(&self, other: &dyn Any) -> bool {
        other.downcast_ref::<S::Config>() == Some(self.0)
    }
    fn boxed_config(&self) -> Box<dyn Any + Send> {
        Box::new(self.0.clone())
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static KERNEL_EVALS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many times this thread has priced a kernel ([`Kernel::eval`]). Debug builds check with it that an op prices a kernel exactly when
/// it says it launches one; a price of zero cannot tell, as a launch may cost nothing.
#[cfg(debug_assertions)]
pub fn kernel_evals() -> u64 {
    KERNEL_EVALS.with(std::cell::Cell::get)
}

/// Generic kernel struct. Per-kernel files export
/// `pub type FooKernel = Kernel<FooSpec>;`.
pub struct Kernel<S: KernelSpec> {
    pub config: S::Config,
    caches: KernelCaches,
    /// Role name the kernel was built under; read by lookup warnings only.
    name: String,
    /// Lookup-warning state, created on the first lookup that leaves measured
    /// data ([`crate::lookup_warn`]).
    lookup: OnceLock<Arc<LookupSite>>,
    _spec: PhantomData<fn() -> S>,
}

/// The fitted caches of one kernel, in the order of its config's backends.
struct KernelCaches {
    backend_caches: Vec<BackendCache>,
    /// Per backend, the axis names and cache kind of its
    /// [`KernelSpec::refined_grid`] when its cache is fitted on it. Empty:
    /// every cache is on the shipped grid.
    refined: Vec<Option<(&'static [&'static str], CacheKind)>>,
    /// Without a cache: answer a miss when evaluated, instead of panicking.
    answers_misses: bool,
}

impl<S: KernelSpec> Kernel<S> {
    pub fn build(
        name: String,
        mut config: S::Config,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        // User-configurable backends: if a per-role override is active on the
        // bridge (set by the deployment layer for the pool currently building),
        // replace this kernel's const-default candidate set by its dotted role
        // `name`. Interned against the bridge, so the config still owns only
        // `&'static str`. Overriding before `ensure_has_backends` means an empty
        // override is rejected here too, and before caches fit means the override
        // is reflected in `describe_config` / the cost manifest.
        if let Some(backends) = bridge.backend_override_for(&name) {
            config.set_backends(backends);
        }
        let caches =
            KernelCaches::fit(&name, &Configured::<S>(&config), bridge)?;
        Ok(Self {
            config,
            caches,
            name,
            lookup: OnceLock::new(),
            _spec: PhantomData,
        })
    }

    /// All-four-metrics best-of-N for the CostTree eval path: return the
    /// [`LeafMetrics`] from the backend with the smallest non-negative wallclock,
    /// preserving that backend's coverage bits. A covered answer always beats a
    /// [`CoverageFlags::NO_COVERAGE`] one.
    ///
    /// Each backend answers an input past its grid as its spec's
    /// [`KernelSpec::PAST_GRID`] says.
    pub fn eval(&self, input: &S::Input) -> LeafMetrics {
        #[cfg(debug_assertions)]
        KERNEL_EVALS.with(|count| count.set(count.get() + 1));
        let coords = S::cache_coords(&self.config, input);
        let leaf =
            self.caches.best_of(|index, backend_cache| {
                let coords = self.coords_of(index, &coords);
                self.eval_backend(index, backend_cache, input, &coords)
            });
        // Hot path: one compare. Only a lookup that left measured data takes
        // the cold warning path.
        if !leaf.coverage.is_empty() {
            self.note_lookup(input, &coords, &leaf);
        }
        leaf
    }

    /// Shipped cache coordinates in the coordinates backend `index` is fitted in.
    fn coords_of(&self, index: usize, shipped: &Coords) -> Coords {
        match self.caches.refined_fit(index) {
            None => *shipped,
            Some(_) => S::refined_coords(&self.config, shipped),
        }
    }

    #[cold]
    #[inline(never)]
    fn note_lookup(&self, input: &S::Input, coords: &Coords, leaf: &LeafMetrics) {
        self.caches.note_lookup(
            &self.lookup,
            &self.name,
            &Configured::<S>(&self.config),
            coords,
            leaf,
            &|backend| S::PAST_GRID.answer(&self.config, input, backend).without_inputs(),
            basis::<S>(),
        );
    }

    /// This kernel's lookup-warning site, once a lookup has left measured data.
    pub fn lookup_site(&self) -> Option<&Arc<LookupSite>> {
        self.lookup.get()
    }

    /// One backend's answer and whether the input lies beyond the cells its
    /// code can run ([`KernelSpec::backend_runs`]). There it answers from the
    /// cells it runs ([`BackendCache::runnable`]), flagged `EXTRAPOLATED`;
    /// only a backend that runs no cell answers a `MISS`.
    fn eval_backend(
        &self,
        index: usize,
        backend_cache: &BackendCache,
        input: &S::Input,
        coords: &Coords,
    ) -> (LeafMetrics, bool) {
        if backend_cache.reaches(coords) {
            return (self.eval_reached(index, backend_cache, input, coords), false);
        }
        let Some((runnable, raised)) = backend_cache.runnable(coords) else {
            return (LeafMetrics::MISS, true);
        };
        let mut leaf = self.eval_reached(index, runnable, input, &Coords::from_slice(&raised));
        leaf.coverage |= CoverageFlags::EXTRAPOLATED;
        (leaf, true)
    }

    fn eval_reached(
        &self,
        index: usize,
        backend_cache: &BackendCache,
        input: &S::Input,
        coords: &Coords,
    ) -> LeafMetrics {
        if backend_cache.contains(coords) {
            return backend_cache.eval(coords);
        }
        match S::PAST_GRID.answer(&self.config, input, self.config.backends()[index]) {
            OffGrid::Trend => backend_cache.eval(coords),
            OffGrid::Edge => backend_cache.eval_at_edge(coords),
            OffGrid::Bandwidth(bytes) => backend_cache.eval_at_edge_bandwidth(coords, bytes),
            OffGrid::Launches(launches) => {
                let mut total = LeafMetrics::ZERO;
                for launch in &launches {
                    let launch_coords =
                        self.coords_of(index, &S::cache_coords(&self.config, launch));
                    total.add(self.eval_backend(index, backend_cache, launch, &launch_coords).0);
                }
                total
            }
        }
    }

    /// Best achievable compute / BW rates over this kernel's fitted grid.
    pub fn peak_rates(&self) -> PeakRates {
        self.caches.peak_rates()
    }
}

impl KernelCaches {
    fn none(answers_misses: bool) -> Self {
        Self {
            backend_caches: Vec::new(),
            refined: Vec::new(),
            answers_misses,
        }
    }

    fn fit(
        name: &str,
        spec: &dyn ConfiguredSpec,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        ensure_has_backends(spec.kind(), spec.backends_field(), spec.backends())?;
        // The `cost_log` slot_backend index is a position-local `u8` with
        // [`LeafMetrics::NO_BACKEND`] (255) reserved for "no backend", so a
        // position may carry at most 255 candidates (indices 0..=254).
        assert!(
            spec.backends().len() <= LeafMetrics::NO_BACKEND as usize,
            "kernel {name} ({}) declares {} candidate backends; the cost_log \
             slot_backend index supports at most {}",
            spec.kind(),
            spec.backends().len(),
            LeafMetrics::NO_BACKEND,
        );

        // Before any grid, which may divide by a field the rules require to be positive.
        let valid = || spec.validate().map_err(|error| BuildError::InvalidConfig { name: name.to_string(), kind: spec.kind(), reason: error.to_string() });

        // Kernel-config records: record the config and the grid it asks for,
        // whatever the mode. Recording enumerates the grid itself, so it does not
        // depend on which of the paths below runs.
        if bridge.records_configs() {
            valid()?;
            bridge.record_config(
                name,
                spec.kind(),
                spec.profile_kind(),
                spec.gpu_name(),
                spec.identity(),
                || config_grid(spec),
            )?;
        }

        // Enumerate mode (`emit-backends`): record this kernel's structural facts
        // and return an empty kernel WITHOUT any profile.db lookup. GPU-free and
        // profiling-free — the cost-tree structure is all that's built. Returns
        // before the sweep grid / dry-run / cache-fit paths below.
        if bridge.is_enumerate() {
            bridge.record_enum(
                name.to_string(),
                spec.kind(),
                spec.gpu_name(),
                spec.compute_dtype(),
                spec.kv_dtype(),
                spec.describe_config(),
                spec.backends(),
            );
            return Ok(Self::none(bridge.answers_misses()));
        }

        // A structure-only build above asks for no grid, so it may have a geometry nobody can profile.
        valid()?;

        // A backend of another numeric format than the config's would price the
        // wrong kernel without any missing row to say so: check every candidate
        // against its profiler registration before any lookup.
        let (compute_dtype, kv_dtype) = (spec.compute_dtype(), spec.kv_dtype());
        if compute_dtype.is_some() {
            let admits = bridge
                .backends_compute(spec.profile_kind(), spec.backends(), compute_dtype, kv_dtype)
                .map_err(BuildError::BridgeError)?;
            ensure_backends_compute(
                spec.kind(),
                name,
                spec.backends(),
                compute_dtype,
                kv_dtype,
                &admits,
            )?;
        }

        let plan = GridPlan::of(spec);
        let backends = spec.backends();

        // Physically-infeasible grid cells (row-major). We never send these to
        // the profiler — `profiled` strips them from a spec list before
        // profiling, so the profiler is only ever asked about shapes that exist.
        // `on_plane` picks the optional plane's cells or all the others.
        let profiled = |backend: &'static str, on_plane: bool| -> Vec<ArgsPayload> {
            let specs = plan.specs(spec, backend);
            assert!(
                plan.infeasible.is_empty() || plan.infeasible.len() == specs.len(),
                "infeasible_mask must align row-major with the sweep grid"
            );
            specs
                .iter()
                .enumerate()
                .filter(|&(i, _)| !plan.infeasible.get(i).copied().unwrap_or(false))
                .filter(|&(i, _)| plan.on_optional_plane(i) == on_plane)
                .map(|(_, spec)| spec.clone())
                .filter(|args| spec.backend_runs(backend, args))
                .collect()
        };

        // Dry-run mode: don't fit caches — just tally how many specs are missing
        // from profile.db (the JIT work a real build would do) and report one line
        // for this kernel. The returned `Kernel` has empty caches; dry-run exits
        // before the tick loop so it's never looked up.
        if bridge.is_dry_run() {
            let mut missing = 0;
            let mut total = 0;
            for &backend in backends {
                let mut specs = profiled(backend, false);
                if std::env::var(OPTIONAL_GRID_ENV).is_ok_and(|v| v == "1") {
                    specs.extend(profiled(backend, true));
                    let refined = spec.refined_grid(backend);
                    specs.extend(refined.into_iter().flat_map(|r| r.specs).flatten());
                }
                let specs =
                    bridge.unique_dry_run_specs(spec.profile_kind(), spec.gpu_name(), specs);
                total += specs.len();
                missing += bridge
                    .count_missing(specs, spec.profile_kind(), backend, spec.gpu_name())
                    .map_err(|err| BuildError::from_perf_api(spec.kind(), backend, err))?;
            }
            bridge.record_missing(name.to_string(), spec.kind(), missing, total);
            return Ok(Self::none(bridge.answers_misses()));
        }

        let mut backend_caches = Vec::with_capacity(backends.len());
        let mut refined_fits = Vec::with_capacity(backends.len());
        for &backend in backends {
            let refined = match spec.refined_grid(backend) {
                Some(refined) => {
                    let rows: Vec<ArgsPayload> = refined.specs.iter().flatten().cloned().collect();
                    let missing = bridge
                        .count_missing(rows, spec.profile_kind(), backend, spec.gpu_name())
                        .map_err(|err| BuildError::from_perf_api(spec.kind(), backend, err))?;
                    if missing > 0 && plan.first_refined_warning(backend) {
                        tracing::warn!(
                            "[build]   kernel {name} ({}) backend={backend} gpu={}: {missing} rows \
                             of the {} grid are not in profile.db; fitted on the {} grid",
                            spec.kind(),
                            spec.gpu_name(),
                            refined.axis_names.join(" x "),
                            spec.cache_coord_field_names().join(" x "),
                        );
                    }
                    (missing == 0).then_some(refined)
                }
                None => None,
            };
            refined_fits.push(refined.as_ref().map(|r| (r.axis_names, r.cache_kind)));
            let cache_kind = refined
                .as_ref()
                .map_or_else(|| spec.cache_kind(backend), |r| r.cache_kind);
            let mut specs = plan.specs(spec, backend).to_vec();
            let mut infeasible = plan.infeasible.clone();
            let mut sweep_grid = &plan.grid;
            if let Some(refined) = &refined {
                infeasible = refined.specs.iter().map(Option::is_none).collect();
                specs = refined
                    .specs
                    .iter()
                    .map(|spec| spec.clone().unwrap_or_else(ArgsPayload::new))
                    .collect();
                sweep_grid = &refined.grid;
            } else if let Some(optional) = &plan.optional {
                let missing = bridge
                    .count_missing(
                        profiled(backend, true),
                        spec.profile_kind(),
                        backend,
                        spec.gpu_name(),
                    )
                    .map_err(|err| BuildError::from_perf_api(spec.kind(), backend, err))?;
                if missing > 0 && optional.first_warning(backend) {
                    tracing::warn!(
                        "[build]   kernel {name} ({}) backend={backend} gpu={}: {missing} rows at \
                         {}={:.4} are not in profile.db; fitted without that grid plane",
                        spec.kind(),
                        spec.gpu_name(),
                        spec.input_coord_field_names()
                            .get(optional.axis)
                            .copied()
                            .unwrap_or("axis"),
                        optional.value,
                    );
                }
                if missing > 0 {
                    specs = optional.without(specs);
                    infeasible = optional.without(infeasible);
                    sweep_grid = &optional.grid;
                }
            }
            // Cells this backend's code cannot run (`backend_runs`), on top of
            // the cells no backend can: neither is profiled.
            let runs: Vec<bool> = specs
                .iter()
                .map(|args| spec.backend_runs(backend, args))
                .collect();
            let limited = runs.iter().any(|&ok| !ok);
            let skipped: Vec<bool> = if limited {
                runs.iter()
                    .enumerate()
                    .map(|(i, &ok)| !ok || infeasible.get(i).copied().unwrap_or(false))
                    .collect()
            } else {
                infeasible
            };
            let kept: Vec<ArgsPayload> = if skipped.is_empty() {
                specs
            } else {
                specs
                    .into_iter()
                    .zip(&skipped)
                    .filter_map(|(spec, &drop)| (!drop).then_some(spec))
                    .collect()
            };
            let profiled = bridge
                .get_times(kept, spec.profile_kind(), spec.gpu_name())
                .map_err(|err| BuildError::from_perf_api(spec.kind(), backend, err))?;
            let unusable = profiled.iter().filter(|sample| !sample.is_finite()).count();
            if unusable > 0 {
                tracing::warn!(
                    "[build]   kernel {name} ({}) backend={backend} gpu={}: {unusable} of its profile.db rows \
                     are not finite; fitted without them",
                    spec.kind(),
                    spec.gpu_name(),
                );
            }
            // Reassemble the row-major sample grid: a non-finite placeholder at
            // each skipped cell (so `Cache2DLinear` drops + renormalizes),
            // profiled samples filling the others in order.
            let samples: Vec<KernelMetrics> = if skipped.is_empty() {
                profiled
            } else {
                let mut profiled = profiled.into_iter();
                skipped
                    .iter()
                    .map(|&drop| {
                        if drop {
                            KernelMetrics::non_finite()
                        } else {
                            profiled
                                .next()
                                .expect("feasible sample count must match the unmasked cells")
                        }
                    })
                    .collect()
            };
            let (mut cache, mut warnings) = BackendCache::fit(cache_kind,
                sweep_grid,
                &samples,
            );
            if refined.is_some() && skipped.iter().any(|&drop| drop) {
                cache.fill_gaps(cache_kind, sweep_grid, &samples);
            }
            if limited {
                warnings.extend(cache.limit_reach(cache_kind,
                    sweep_grid,
                    &runs,
                    &samples,
                ));
            }
            for warning in warnings.iter().filter(|warning| warning.kind != OutlierKind::NonFinite) {
                tracing::debug!("[build]   kernel {name} ({}) backend={backend}: {}", spec.kind(), warning.detail);
            }
            backend_caches.push(cache);
            // Per-backend progress: one line per profile.db query (the slow unit).
            tracing::info!(
                "[build]   kernel {name} ({}) backend={backend} done ({} samples)",
                spec.kind(),
                samples.len()
            );
        }
        let caches = Self {
            backend_caches,
            refined: refined_fits,
            answers_misses: false,
        };
        Ok(caches)
    }

    /// Axis names and cache kind of backend `index`'s refined grid, if its
    /// cache is fitted on one.
    #[inline]
    fn refined_fit(&self, index: usize) -> Option<(&'static [&'static str], CacheKind)> {
        self.refined.get(index).copied().flatten()
    }

    /// Shipped cache coordinates in the coordinates backend `index` is fitted in.
    fn coords_of(&self, index: usize, spec: &dyn ConfiguredSpec, shipped: &Coords) -> Coords {
        match self.refined_fit(index) {
            None => *shipped,
            Some(_) => spec.refined_coords(shipped),
        }
    }

    /// Count a lookup that left measured data; warn the first time its key
    /// fires ([`crate::lookup_warn`]).
    fn note_lookup(
        &self,
        lookup: &OnceLock<Arc<LookupSite>>,
        name: &str,
        spec: &dyn ConfiguredSpec,
        coords: &Coords,
        leaf: &LeafMetrics,
        off_grid: &dyn Fn(&'static str) -> OffGrid<()>,
        basis: Option<Basis>,
    ) {
        let Some(first_cache) = self.backend_caches.first() else {
            return;
        };
        let site = lookup.get_or_init(|| {
            let key = format!(
                "{}|{}|{}|{:016x}",
                spec.kind(),
                name,
                spec.gpu_name(),
                spec.config_hash()
            );
            lookup_warn::site(key, || {
                let bounds = first_cache.bounds().to_vec();
                let names = self
                    .refined_fit(0)
                    .map_or_else(|| spec.cache_coord_field_names(), |fit| fit.0);
                SiteInfo {
                    kernel: spec.kind(),
                    profile_kind: spec.profile_kind(),
                    role: name.to_string(),
                    gpu: spec.gpu_name().to_string(),
                    axis_names: (0..bounds.len())
                        .map(|i| match names.get(i) {
                            Some(name) if names.len() == bounds.len() => name.to_string(),
                            _ => format!("axis{i}"),
                        })
                        .collect(),
                    bounds,
                }
            })
        });
        let index = if leaf.backend_index == LeafMetrics::NO_BACKEND {
            0
        } else {
            usize::from(leaf.backend_index)
        };
        let cache = &self.backend_caches[index];
        // The site counts in the first backend's coordinates, like its bounds.
        let site_coords = self.coords_of(0, spec, coords);
        let coords = &self.coords_of(index, spec, coords);
        let beyond_reach = !cache.reaches(coords);
        site.note(&site_coords, leaf.coverage, beyond_reach, || {
            let backend = spec.backends()[index];
            let (policy, edge_ms) = if let Some((runnable, _)) =
                cache.runnable(coords).filter(|_| beyond_reach)
            {
                let runs = runnable
                    .bounds()
                    .iter()
                    .map(|&(lo, hi)| format!("[{lo}, {hi}]"))
                    .collect::<Vec<_>>()
                    .join(" x ");
                (
                    format!(
                        "reach: the backend's code cannot run this input's grid cells, so it is \
                         refitted over the cells it runs ({runs}), low edge held, off-grid rule above"
                    ),
                    None,
                )
            } else if cache.contains(coords) {
                ("in-grid lookup".to_string(), None)
            } else {
                let policy = match off_grid(backend) {
                    OffGrid::Trend => match basis {
                        Some(basis) => format!("the table's start plus its last point's work rate ({basis:?})"),
                        None => "the table's start plus its last point's work rate".to_string(),
                    },
                    OffGrid::Edge => "OffGrid::Edge, the nearest grid point".to_string(),
                    OffGrid::Bandwidth(_) => {
                        "OffGrid::Bandwidth, the input's bytes at the nearest grid point's \
                         bandwidth"
                            .to_string()
                    }
                    OffGrid::Launches(launches) => format!(
                        "OffGrid::Launches, {} sequential launches priced from the cache",
                        launches.len()
                    ),
                };
                let edge = cache.eval_at_edge(coords);
                let edge_ms =
                    (!edge.coverage.contains(CoverageFlags::NO_COVERAGE)).then_some(edge.m.time_ms);
                (policy, edge_ms)
            };
            FireContext {
                backend,
                policy,
                got_ms: leaf.m.time_ms,
                edge_ms,
            }
        });
    }

    fn eval_coords(
        &self,
        spec: &dyn ConfiguredSpec,
        coords: &[f64],
    ) -> anyhow::Result<LeafMetrics> {
        let expected_dims = spec.sweep_grid().axes().len();
        anyhow::ensure!(
            coords.len() == expected_dims,
            "query point has {} cache coordinates for {}D {} grid",
            coords.len(),
            expected_dims,
            spec.kind(),
        );
        anyhow::ensure!(
            coords.iter().all(|coordinate| coordinate.is_finite()),
            "query point for {} contains a non-finite cache coordinate",
            spec.kind(),
        );
        Ok(self.eval_cache_coords(spec, &Coords::from_slice(coords)))
    }

    fn eval_cache_coords(&self, spec: &dyn ConfiguredSpec, coords: &Coords) -> LeafMetrics {
        self.best_of(|index, backend_cache| {
            let coords = &self.coords_of(index, spec, coords);
            if backend_cache.reaches(coords) {
                return (backend_cache.eval(coords), false);
            }
            match backend_cache.runnable(coords) {
                Some((runnable, raised)) => {
                    let mut leaf = runnable.eval(&raised);
                    leaf.coverage |= CoverageFlags::EXTRAPOLATED;
                    (leaf, true)
                }
                None => (LeafMetrics::MISS, true),
            }
        })
    }

    /// `eval` answers one backend's metrics and whether the input lies beyond
    /// the cells that backend can run.
    fn best_of(&self, eval: impl Fn(usize, &BackendCache) -> (LeafMetrics, bool)) -> LeafMetrics {
        match self.backend_caches.as_slice() {
            // An enumerate-mode (structure-only) kernel has no cache. Unless its
            // builder or its caller asked for misses, evaluating it is a bug.
            [] if self.answers_misses || ANSWERS_MISSES.get() => LeafMetrics::MISS,
            [] => panic!("kernel config validation must create at least one backend cache"),
            [backend_cache] => {
                // Single candidate: it is trivially the selected one. Stamp its
                // position-local index (0) so the `cost_log` slot_backend column
                // carries a real choice, not the [`LeafMetrics::NO_BACKEND`]
                // sentinel a bare cache eval returns.
                let mut only = eval(0, backend_cache).0;
                only.backend_index = 0;
                only
            }
            [first_cache, rest @ ..] => {
                // A backend with no coverage at this input answers a 0-time
                // `MISS`; it must never undercut a backend that measured it. A
                // backend beyond the cells its code runs yields to one that
                // reaches the input. Then rank by wallclock.
                let rank = |(leaf, beyond): &(LeafMetrics, bool)| {
                    (
                        leaf.coverage.contains(CoverageFlags::NO_COVERAGE),
                        *beyond,
                        leaf.m.time_ms.max(0.0),
                    )
                };
                let mut best = eval(0, first_cache);
                let mut best_rank = rank(&best);
                let mut best_index = 0u8;
                for (offset, backend_cache) in rest.iter().enumerate() {
                    let candidate = eval(offset + 1, backend_cache);
                    let candidate_rank = rank(&candidate);
                    if candidate_rank < best_rank {
                        best = candidate;
                        best_rank = candidate_rank;
                        best_index = (offset + 1) as u8;
                    }
                }
                // Position-local index into this kernel's ordered candidate list
                // (== manifest `LeafDesc.backends` order, == cache fit order).
                let mut best = best.0;
                best.backend_index = best_index;
                best
            }
        }
    }

    /// Best achievable compute / BW rates over this kernel's fitted grid, across
    /// all its backend caches (best-of-N applies to peaks too). The per-config
    /// "best batching" ceiling the optimality analyzer reads via `kernel-query
    /// peak`. Empty (all zero) in enumerate / dry-run mode, which builds no caches.
    fn peak_rates(&self) -> PeakRates {
        self.backend_caches
            .iter()
            .map(BackendCache::peak_rates)
            .fold(PeakRates::default(), PeakRates::merge)
    }
}

impl<S: KernelSpec> CacheProbe for Kernel<S>
where
    S::Input: serde::de::DeserializeOwned,
{
    fn kind(&self) -> &'static str {
        S::KIND
    }

    fn describe_config(&self) -> serde_json::Value {
        KernelConfig::describe_config(&self.config)
    }

    fn grid_axes(&self) -> Vec<Vec<f64>> {
        grid_axes(&Configured::<S>(&self.config))
    }

    fn eval_json(&self, input: &serde_json::Value) -> anyhow::Result<LeafMetrics> {
        // Deserialize straight into the kernel's own Input struct, then call the
        // kernel's existing best-of-N `eval` — the real config-aware
        // `cache_coords()` projection runs unchanged. No reimplementation, no
        // slice gymnastics.
        let input: S::Input = from_json(input.clone(), "query point", S::KIND, "Input")?;
        Ok(self.eval(&input))
    }

    fn eval_coords(&self, coords: &[f64]) -> anyhow::Result<LeafMetrics> {
        self.caches.eval_coords(&Configured::<S>(&self.config), coords)
    }

    fn peak_rates(&self) -> PeakRates {
        Kernel::peak_rates(self)
    }

    fn held_out(&self) -> Vec<crate::cache::HeldOut> {
        self.caches.backend_caches.iter().flat_map(BackendCache::held_out).collect()
    }
}

impl<S: KernelSpec> Probe for Kernel<S> {
    type Input = S::Input;
    fn eval(&self, input: &Self::Input) -> LeafMetrics {
        Self::eval(self, input)
    }
    /// The KIND tag + one-line config summary the CostTree compile captures into
    /// the leaf's manifest entry (the old `Describe` leaf line). One blanket impl
    /// covers every kernel since all are `Kernel<S>`.
    fn kind(&self) -> &'static str {
        S::KIND
    }
    fn describe_config(&self) -> serde_json::Value {
        self.config.describe_config()
    }
}

// ─── kernel-query registry (cache-fidelity introspection) ───────────────────

/// One entry per kernel kind, collected at link time by `inventory` so the
/// `kernel-query` subcommand maps a runtime `kind` string to the right
/// `Kernel<S>` builder WITHOUT a central match. Each kernel registers itself via
/// [`register_kernel!`] (which also emits its `pub type FooKernel = Kernel<FooSpec>`
/// alias), so adding a kernel touches only that kernel's own file.
pub struct KernelQueryEntry {
    pub kind: &'static str,
    /// What the kernel says its trend past the grid rests on; `None` when it has a rule of its own ([`KernelSpec::PAST_GRID`]).
    pub basis: Option<Basis>,
    /// The DB kind whose rows the kernel reads (`KernelSpec::profile_kind`).
    pub profile_kind: fn() -> KernelKind,
    /// `KernelConfig` fields (serde names): what fixes one kernel instance.
    pub config_fields: fn() -> &'static [&'static str],
    /// `Input` fields (serde names): the physical query, which is what the
    /// profile.db rows sweep.
    pub input_fields: fn() -> &'static [&'static str],
    /// The cache coordinates an `Input` projects onto (`SweepCoords`).
    pub coord_fields: fn() -> &'static [&'static str],
    pub compute_dtype_field: Option<&'static str>,
    pub compute_dtype_override_field: Option<&'static str>,
    pub kv_dtype_field: Option<&'static str>,
    /// `rows` path: the profile.db rows one config measures and the rows each
    /// runtime input reads ([`rows_from_json`]). No bridge, DB or GPU.
    pub rows: fn(
        serde_json::Value,
        Option<&str>,
        &[serde_json::Value],
    ) -> anyhow::Result<serde_json::Value>,
    /// The DB args of one launch at exactly this runtime input ([`args_at_input`]):
    /// what a real execution of the input runs, on the sweep grid or off it.
    pub args_at_input:
        fn(serde_json::Value, &str, &serde_json::Value) -> anyhow::Result<serde_json::Value>,
    /// `eval` path: deserialize config, build the kernel (profiles missing grid
    /// rows), box it for interpolation. Needs the bridge.
    pub build: fn(serde_json::Value, &PerfApiBridge) -> anyhow::Result<Box<dyn CacheProbe>>,
    /// `grid` path: deserialize config and report
    /// `(describe_config, grid_axes, input_field_names)` from `sweep_grid` plus
    /// the Input's physical field names — no bridge, no profiling, no GPU.
    pub describe: fn(
        serde_json::Value,
    )
        -> anyhow::Result<(serde_json::Value, Vec<Vec<f64>>, &'static [&'static str])>,
    /// `identity` path: deserialize a config (a manifest slot's
    /// `kernel_config`) and give [`KernelConfig::identity`].
    pub identity: fn(serde_json::Value) -> anyhow::Result<serde_json::Value>,
}

inventory::collect!(KernelQueryEntry);

impl KernelQueryEntry {
    /// Registry entry for kernel `S`: its `KIND` + monomorphized config-driven
    /// builders for both query ops. Bounds match the blanket `CacheProbe` impl
    /// (config/input must deserialize from a request).
    pub(crate) const fn of<S>() -> Self
    where
        S: KernelSpec,
        S::Config: serde::de::DeserializeOwned,
        S::Input: serde::de::DeserializeOwned,
    {
        KernelQueryEntry {
            kind: S::KIND,
            basis: basis::<S>(),
            profile_kind: S::profile_kind,
            config_fields: serde_field_names::<S::Config>,
            input_fields: serde_field_names::<S::Input>,
            coord_fields: <S::Input as SweepCoords>::coord_field_names,
            compute_dtype_field: <S::Config as KernelConfig>::COMPUTE_DTYPE_FIELD,
            compute_dtype_override_field: <S::Config as KernelConfig>::COMPUTE_DTYPE_OVERRIDE_FIELD,
            kv_dtype_field: <S::Config as KernelConfig>::KV_DTYPE_FIELD,
            rows: rows_from_json::<S>,
            args_at_input: args_at_input::<S>,
            build: build_probe_from_json::<S>,
            describe: describe_from_json::<S>,
            identity: identity_from_json::<S>,
        }
    }
}

/// `enumerate` over a grid whose only cell is where `input` lands: the args of
/// the launch itself, not of the rows the cache interpolates between. On a grid
/// point this is that point's row. No bridge, DB or GPU.
fn args_at_input<S>(
    config: serde_json::Value,
    backend: &str,
    input: &serde_json::Value,
) -> anyhow::Result<serde_json::Value>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
    S::Input: serde::de::DeserializeOwned,
{
    let config = valid_config::<S>(config)?;
    let input: S::Input = from_json(input.clone(), "input", S::KIND, "Input")?;
    let spec = Configured::<S>(&config);
    let backend = candidate(&spec, backend)?;
    args_of_cell(&spec, &S::cache_coords(&config, &input), backend)
}

fn args_of_cell(
    spec: &dyn ConfiguredSpec,
    coords: &Coords,
    backend: &'static str,
) -> anyhow::Result<serde_json::Value> {
    let cell = SweepGrid::new(coords.as_slice().iter().map(|&x| vec![x]).collect());
    let args = spec.enumerate(&cell, backend);
    anyhow::ensure!(
        args.len() == 1,
        "{} enumerate returned {} rows for one cell",
        spec.kind(),
        args.len()
    );
    Ok(serde_json::to_value(args[0].fields())?)
}

/// The config's own `&'static str` of candidate backend `name`.
fn candidate(spec: &dyn ConfiguredSpec, name: &str) -> anyhow::Result<&'static str> {
    spec.backends()
        .iter()
        .copied()
        .find(|b| *b == name)
        .ok_or_else(|| anyhow::anyhow!("{} config has no backend {name}", spec.kind()))
}

/// `value` as a `T`; an error names it `what` of kernel `kind`, `expected` as `T`.
fn from_json<T: serde::de::DeserializeOwned>(
    value: serde_json::Value,
    what: &str,
    kind: KernelKind,
    expected: &str,
) -> anyhow::Result<T> {
    match serde_json::from_value(value) {
        Ok(value) => Ok(value),
        Err(e) => anyhow::bail!("{what} does not match {kind} {expected}: {e}"),
    }
}

fn parse_config<S>(config: serde_json::Value) -> anyhow::Result<S::Config>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
{
    from_json(config, "config", S::KIND, "KernelConfig")
}

#[inline(never)]
fn valid_config<S>(config: serde_json::Value) -> anyhow::Result<S::Config>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
{
    let config = parse_config::<S>(config)?;
    S::validate_config(&config)?;
    Ok(config)
}

/// The profile.db rows one kernel instance measures, and which of them each
/// runtime input reads. The `rows`-path fn pointer; pure metadata (no bridge,
/// DB or GPU).
///
/// Two transforms, both the kernel's own code:
/// - config → rows: `enumerate` over `sweep_grid`, one row of DB args per grid
///   cell, row-major. A column whose value changes across the cells is swept;
///   one that never changes is fixed by the config.
/// - input → rows: `cache_coords` places a runtime input in the grid. The rows
///   it reads are the grid cells around it: on an axis value that value, between
///   two values both, beyond the grid the nearest edge (`extrapolated`). Cells
///   without a row (`feasible: false`) are left out. An input the backend runs
///   as several `launches` ([`OffGrid::Launches`]) reads the cells of each. How
///   the cache weighs the cells depends on the cache kind and is not reported.
///   A backend that runs only part of the grid ([`KernelSpec::backend_runs`])
///   answers from that part, as in [`Kernel::eval`].
///
/// `profilable`: the backend runs the input as given, in one launch. It is false
/// for an input priced as several smaller ones (100 requests on a backend that
/// takes 64) and for one outside the range the config names (a context longer
/// than its `max_model_len`): neither can be replayed with the input's args.
///
/// The grid is the shipped one. A backend with a [`KernelSpec::refined_grid`]
/// is fitted on that instead once its rows are measured, which takes the DB to
/// know.
///
/// `backend` defaults to the config's first backend.
fn rows_from_json<S>(
    config: serde_json::Value,
    backend: Option<&str>,
    inputs: &[serde_json::Value],
) -> anyhow::Result<serde_json::Value>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
    S::Input: serde::de::DeserializeOwned,
{
    let config = valid_config::<S>(config)?;
    rows_of_config(&Configured::<S>(&config), backend, inputs, &|input, backend, in_grid| {
        let input: S::Input = from_json(input.clone(), "input", S::KIND, "Input")?;
        let coords = S::cache_coords(&config, &input);
        let launches = match S::PAST_GRID.answer(&config, &input, backend) {
            OffGrid::Launches(pieces) if !in_grid(&coords) => pieces.iter().map(|piece| S::cache_coords(&config, piece)).collect(),
            _ => vec![coords],
        };
        Ok((coords, launches))
    })
}

/// An input's coordinates and those of the launches `backend` runs it as.
type LaunchCoords<'a> = dyn Fn(&serde_json::Value, &'static str, &dyn Fn(&Coords) -> bool) -> anyhow::Result<(Coords, Vec<Coords>)> + 'a;

fn rows_of_config(
    spec: &dyn ConfiguredSpec,
    backend: Option<&str>,
    inputs: &[serde_json::Value],
    launch_coords: &LaunchCoords,
) -> anyhow::Result<serde_json::Value> {
    use serde_json::{json, Map, Value};

    let backend = match backend {
        Some(name) => candidate(spec, name)?,
        None => *spec
            .backends()
            .first()
            .ok_or_else(|| anyhow::anyhow!("{} config lists no backend", spec.kind()))?,
    };
    let grid = spec.sweep_grid();
    let axes = grid.axes();
    let cells = grid.expand(|coords| coords.to_vec());
    let args = spec.enumerate(&grid, backend);
    anyhow::ensure!(
        args.len() == cells.len(),
        "{} enumerate returned {} rows for {} grid cells",
        spec.kind(),
        args.len(),
        cells.len()
    );
    let infeasible = spec.infeasible_mask(&grid);
    let runs: Vec<bool> = args.iter().map(|row| spec.backend_runs(backend, row)).collect();
    let feasible: Vec<bool> = runs
        .iter()
        .enumerate()
        .map(|(i, &runs)| runs && !infeasible.get(i).copied().unwrap_or(false))
        .collect();
    // As `BackendCache::limit_reach`: the box of the cells the backend runs, when that is not the whole grid. A side of the box at the
    // grid's own edge is no limit.
    let runnable_box: Option<Vec<(f64, f64)>> = (runs.contains(&false) && runs.contains(&true)).then(|| {
        let running = || cells.iter().zip(&runs).filter(|(_, &runs)| runs).map(|(cell, _)| cell);
        (0..axes.len())
            .map(|d| running().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), cell| (lo.min(cell[d]), hi.max(cell[d]))))
            .collect()
    });
    let within_reach = |coords: &Coords| {
        runnable_box.as_ref().is_none_or(|span| {
            axes.iter().zip(span).zip(coords.as_slice()).all(|((axis, &(lo, hi)), &x)| {
                (x >= lo || axis.iter().all(|&point| point >= lo)) && (x <= hi || axis.iter().all(|&point| point <= hi))
            })
        })
    };

    let mut swept = Vec::new();
    let mut fixed = Map::new();
    for (column, first) in args[0].fields() {
        if args
            .iter()
            .all(|row| row.fields().get(column) == Some(first))
        {
            fixed.insert(column.clone(), first.clone());
        } else {
            swept.push(column.clone());
        }
    }

    let rows: Vec<Value> = cells
        .iter()
        .zip(&args)
        .enumerate()
        .map(|(i, (coords, row))| {
            json!({
                "coords": coords,
                "args": row.fields(),
                "feasible": feasible[i],
            })
        })
        .collect();

    // The cells around one launch, and whether it lies beyond an edge of the grid (or of the box, when the backend cannot reach it).
    let cells_around = |coords: &Coords| -> (Vec<usize>, bool) {
        let mut beyond = false;
        let limits = runnable_box.as_ref().filter(|_| !within_reach(coords));
        let mut indices = vec![0usize];
        for (d, (axis, &x)) in axes.iter().zip(coords.as_slice()).enumerate() {
            let (lo, hi) = limits.map_or((f64::NEG_INFINITY, f64::INFINITY), |span| span[d]);
            let x = x.max(lo);
            // An axis is not always ascending (`Axis::chain` keeps segment
            // order; the caches sort), so take neighbours by value.
            let nearest = |keep: &dyn Fn(f64) -> bool| {
                (0..axis.len())
                    .filter(|&i| (lo..=hi).contains(&axis[i]) && keep(axis[i]))
                    .min_by(|&i, &j| (axis[i] - x).abs().total_cmp(&(axis[j] - x).abs()))
            };
            let picks = match (nearest(&|v| v <= x), nearest(&|v| v >= x)) {
                (Some(lower), Some(upper)) if lower == upper => vec![lower],
                (Some(lower), Some(upper)) => vec![lower, upper],
                (edge, other) => {
                    beyond = true;
                    vec![edge.or(other).expect("an axis has a point")]
                }
            };
            let stride: usize = axes[d + 1..].iter().map(Vec::len).product();
            indices = indices.iter().flat_map(|base| picks.iter().map(move |p| base + p * stride)).collect();
        }
        (indices, beyond)
    };
    let mut reads = Vec::with_capacity(inputs.len());
    for input in inputs {
        let (coords, launches) = launch_coords(input, backend, &|coords| !cells_around(coords).1)?;
        let mut extrapolated = !within_reach(&coords);
        let cell = SweepGrid::new(coords.as_slice().iter().map(|&x| vec![x]).collect());
        let profilable = launches.len() == 1 && !spec.infeasible_mask(&cell).contains(&true) && spec.enumerate(&cell, backend).iter().all(|args| spec.backend_runs(backend, args));
        let mut indices = Vec::new();
        for launch in &launches {
            let (around, beyond) = cells_around(launch);
            extrapolated |= beyond || !within_reach(launch);
            indices.extend(around.into_iter().filter(|&cell| feasible[cell]));
        }
        indices.sort_unstable();
        indices.dedup();
        reads.push(json!({
            "input": input,
            "coords": coords.as_slice(),
            "launches": launches.len(),
            "extrapolated": extrapolated,
            "profilable": profilable,
            "rows": indices,
        }));
    }

    Ok(json!({
        "kind": spec.kind(),
        "profile_kind": spec.profile_kind(),
        "backend": backend,
        "cache_coords": spec.cache_coord_field_names(),
        "grid_axes": axes,
        "swept": swept,
        "fixed": fixed,
        "rows": rows,
        "inputs": reads,
    }))
}

/// The field names serde passes to `deserialize_struct` for `T`: a derived
/// struct's fields, in order, with any `rename` applied. Read by a deserializer
/// that records them and then refuses the value, so no `T` is built. Empty for
/// a type that does not deserialize as a struct (e.g. one with a flattened
/// field, which deserializes as a map).
fn serde_field_names<T: serde::de::DeserializeOwned>() -> &'static [&'static str] {
    use serde::de::{self, Visitor};

    struct Probe<'a>(&'a mut &'static [&'static str]);

    impl<'de> de::Deserializer<'de> for Probe<'_> {
        type Error = de::value::Error;

        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
            Err(de::Error::custom("field-name probe"))
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            _name: &'static str,
            fields: &'static [&'static str],
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            *self.0 = fields;
            Err(de::Error::custom("field-name probe"))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
    }

    let mut fields: &'static [&'static str] = &[];
    let _ = T::deserialize(Probe(&mut fields));
    fields
}

/// Deserialize `config` into `S::Config`, build that one kernel, box it as a
/// `dyn CacheProbe`. The `eval`-path fn pointer each `KernelQueryEntry` stores.
fn build_probe_from_json<S>(
    config: serde_json::Value,
    bridge: &PerfApiBridge,
) -> anyhow::Result<Box<dyn CacheProbe>>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
    S::Input: serde::de::DeserializeOwned,
{
    let config = valid_config::<S>(config)?;
    let kernel = Kernel::<S>::build(S::KIND.to_string(), config, bridge)?;
    Ok(Box::new(kernel))
}

/// Deserialize `config` into `S::Config` and report its one-line summary, the
/// fitted cache axes from `sweep_grid`, and the Input's physical query-field
/// names. The `grid`-path fn pointer — pure metadata, so it needs neither the
/// bridge nor a built cache.
fn describe_from_json<S>(
    config: serde_json::Value,
) -> anyhow::Result<(serde_json::Value, Vec<Vec<f64>>, &'static [&'static str])>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
{
    let config = valid_config::<S>(config)?;
    let spec = Configured::<S>(&config);
    let grid_axes = grid_axes(&spec);
    Ok((spec.describe_config(), grid_axes, spec.cache_coord_field_names()))
}

fn grid_axes(spec: &dyn ConfiguredSpec) -> Vec<Vec<f64>> {
    spec.sweep_grid().axes().to_vec()
}

/// [`KernelConfig::identity`] of a serialized `S::Config`.
fn identity_from_json<S>(config: serde_json::Value) -> anyhow::Result<serde_json::Value>
where
    S: KernelSpec,
    S::Config: serde::de::DeserializeOwned,
{
    let config = parse_config::<S>(config)?;
    Ok(config.identity())
}

/// [`KernelConfig::identity`] of a config of kernel `kind`, given as JSON (a
/// manifest slot's `kernel_config`).
pub fn config_identity(
    kind: &str,
    config: serde_json::Value,
) -> anyhow::Result<serde_json::Value> {
    let entry = inventory::iter::<KernelQueryEntry>
        .into_iter()
        .find(|e| e.kind == kind)
        .ok_or_else(|| anyhow::anyhow!("no kernel kind {kind:?}"))?;
    (entry.identity)(config)
}

/// Declare a kernel's public `Kernel<S>` type alias AND register it for
/// `kernel-query`, in one line — so adding a kernel never touches the dispatch.
/// Replaces the bare `pub type FooKernel = Kernel<FooSpec>;`.
macro_rules! register_kernel {
    ($alias:ident, $spec:ty) => {
        pub type $alias = $crate::kernels::engine::Kernel<$spec>;
        ::inventory::submit! {
            $crate::kernels::engine::KernelQueryEntry::of::<$spec>()
        }
    };
}
pub(crate) use register_kernel;

// ─── internal helpers ───────────────────────────────────────────────────────

/// What a spec's `sweep_grid`, `infeasible_mask` and `enumerate` return for one
/// config, computed once per process.
///
/// All three are functions of the config (and, for `enumerate`, the backend)
/// alone, yet one process builds the same config many times: every layer is its
/// own kernel, and `timing-predict` walks the whole model twice (the collect
/// pass, then the real build). Some specs search per cell for the batch a grid
/// point stands for; `compressed_sparse_mla_rope_cast` alone was most of a
/// DeepSeek V4.1 predict. Kept per spec type, since two specs may share a config
/// type and still enumerate differently.
struct GridPlan {
    grid: SweepGrid,
    infeasible: Vec<bool>,
    optional: Option<OptionalPlane>,
    /// Backends whose missing refined-grid rows were already reported.
    refined_warned: Mutex<HashSet<&'static str>>,
    specs: Mutex<HashMap<&'static str, Arc<Vec<ArgsPayload>>>>,
}

/// A config's [`KernelSpec::optional_plane`] and the grid without it.
pub(crate) struct OptionalPlane {
    axis: usize,
    value: f64,
    pub(crate) grid: SweepGrid,
    /// Per cell of the full grid (row-major), whether it lies on the plane.
    cells: Vec<bool>,
    /// Backends whose missing rows were already reported for this config.
    warned: Mutex<HashSet<&'static str>>,
}

impl OptionalPlane {
    pub(crate) fn new(full: &SweepGrid, axis: usize, value: f64) -> Self {
        let mut axes = full.axes().to_vec();
        axes[axis].retain(|&x| x != value);
        assert!(
            axes[axis].len() + 1 == full.axes()[axis].len(),
            "the optional plane is one point of its axis"
        );
        Self {
            axis,
            value,
            grid: SweepGrid::new(axes),
            cells: full.expand(|coords| coords[axis] == value),
            warned: Mutex::default(),
        }
    }

    /// Whether this is the config's first report for `backend`: many layers
    /// build one config, and one warning is enough.
    fn first_warning(&self, backend: &'static str) -> bool {
        self.warned.lock().expect("optional plane").insert(backend)
    }

    /// The per-cell list `values` of the full grid, without the plane's cells
    /// (an empty list, "nothing masked", stays empty).
    pub(crate) fn without<T>(&self, values: Vec<T>) -> Vec<T> {
        values
            .into_iter()
            .zip(&self.cells)
            .filter_map(|(value, &on_plane)| (!on_plane).then_some(value))
            .collect()
    }
}

/// The plans of the configs that share a spec type and a config hash, each
/// beside its config.
type GridPlans = HashMap<(TypeId, u64), Vec<(Box<dyn Any + Send>, Arc<GridPlan>)>>;
static GRID_PLANS: OnceLock<Mutex<GridPlans>> = OnceLock::new();

impl GridPlan {
    /// `spec`'s plan, computed on first use. The lock is not held while a
    /// plan is computed; two threads that race on one config compute the same
    /// plan and the first insert wins.
    fn of(spec: &dyn ConfiguredSpec) -> Arc<Self> {
        let key = (spec.spec_type(), spec.config_hash());
        let find = |plans: &GridPlans| {
            let (_, plan) = plans.get(&key)?.iter().find(|(config, _)| spec.is_config(&**config))?;
            Some(plan.clone())
        };
        let plans = GRID_PLANS.get_or_init(Default::default);
        if let Some(plan) = find(&plans.lock().expect("grid plans")) {
            return plan;
        }
        let grid = spec.sweep_grid();
        let infeasible = spec.infeasible_mask(&grid);
        let optional = spec
            .optional_plane()
            .map(|(axis, value)| OptionalPlane::new(&grid, axis, value));
        let plan = Arc::new(Self {
            grid,
            infeasible,
            optional,
            refined_warned: Mutex::default(),
            specs: Mutex::default(),
        });
        let mut plans = plans.lock().expect("grid plans");
        if let Some(first) = find(&plans) {
            return first;
        }
        plans.entry(key).or_default().push((spec.boxed_config(), plan.clone()));
        plan
    }

    /// Whether this is the config's first refined-grid report for `backend`.
    fn first_refined_warning(&self, backend: &'static str) -> bool {
        self.refined_warned.lock().expect("refined grid").insert(backend)
    }

    fn on_optional_plane(&self, cell: usize) -> bool {
        self.optional.as_ref().is_some_and(|plane| plane.cells[cell])
    }

    /// `spec`'s `enumerate` of this plan's grid for `backend`, computed on first use.
    fn specs(&self, spec: &dyn ConfiguredSpec, backend: &'static str) -> Arc<Vec<ArgsPayload>> {
        if let Some(specs) = self.specs.lock().expect("grid plan specs").get(backend) {
            return specs.clone();
        }
        let specs = Arc::new(spec.enumerate(&self.grid, backend));
        self.specs
            .lock()
            .expect("grid plan specs")
            .entry(backend)
            .or_insert(specs)
            .clone()
    }
}

/// The grid `spec`'s config asks profile.db for: cache axes, the args of each cell
/// (without `backend`) and the infeasible cells. Enumerates every backend so a
/// kernel whose args depend on the backend fails here instead of recording
/// rows that only one backend reads.
fn config_grid(spec: &dyn ConfiguredSpec) -> Result<ConfigGrid, BuildError> {
    let plan = GridPlan::of(spec);
    let cells_for = |backend: &'static str| -> Vec<BTreeMap<String, serde_json::Value>> {
        plan.specs(spec, backend)
            .iter()
            .map(|payload| {
                let mut args = payload.fields().clone();
                args.remove("backend");
                args
            })
            .collect()
    };
    let (&first, rest) = spec
        .backends()
        .split_first()
        .expect("ensure_has_backends ran before recording");
    let cells = cells_for(first);
    for &other in rest {
        if cells_for(other) != cells {
            return Err(BuildError::BackendDependentArgs {
                kind: spec.kind(),
                first,
                other,
            });
        }
    }
    let infeasible = plan
        .infeasible
        .iter()
        .enumerate()
        .filter_map(|(i, &drop)| drop.then_some(i))
        .collect();
    Ok(ConfigGrid {
        cache_coords: spec.cache_coord_field_names(),
        axes: plan.grid.axes().to_vec(),
        cells,
        infeasible,
    })
}

/// Fail when any candidate backend's registration does not admit the config's
/// dtypes (`admits[i]` for `backends()[i]`, from the bridge).
fn ensure_backends_compute(
    kind: KernelKind,
    role: &str,
    backends: &[&'static str],
    compute_dtype: Option<DType>,
    kv_dtype: Option<DType>,
    admits: &[bool],
) -> Result<(), BuildError> {
    let wrong: Vec<&'static str> = backends
        .iter()
        .zip(admits)
        .filter_map(|(&backend, &ok)| (!ok).then_some(backend))
        .collect();
    if wrong.is_empty() {
        return Ok(());
    }
    let name = |d: Option<DType>| d.map_or("any", |d| d.as_str()).to_string();
    Err(BuildError::BackendFormatMismatch {
        kind,
        role: role.to_string(),
        backends: wrong,
        compute: name(compute_dtype),
        kv: name(kv_dtype),
    })
}

fn ensure_has_backends(
    kernel_kind: KernelKind,
    field_name: &'static str,
    backends: &[&'static str],
) -> Result<(), BuildError> {
    if backends.is_empty() {
        return Err(BuildError::FitFailed {
            kind: kernel_kind,
            reason: format!("{field_name} must not be empty"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::{Basis, PastGrid,
        ensure_backends_compute, ensure_has_backends, Configured, Kernel, KernelCaches, KernelConfig, KernelSpec,
    };
    use crate::bridge::{ArgsPayload, KernelKind, KernelMetrics};
    use crate::cache::interp::{CoverageFlags, LeafMetrics};
    use crate::cache::{BackendCache, CacheKind, Extrapolation};
    use crate::{BuildError, Coords, SweepCoords, SweepGrid};

    #[derive(Clone, Debug, Hash, PartialEq, Eq, serde::Serialize)]
    struct DefaultCoordsConfig {
        backends: Vec<&'static str>,
        gpu_name: String,
    }

    impl KernelConfig for DefaultCoordsConfig {
        fn backends(&self) -> &[&'static str] {
            &self.backends
        }

        fn set_backends(&mut self, backends: Vec<&'static str>) {
            self.backends = backends;
        }

        const BACKENDS_FIELD: &'static str = "DefaultCoordsConfig.backends";

        fn gpu_name(&self) -> &str {
            &self.gpu_name
        }
    }

    struct DefaultCoordsInput;

    impl SweepCoords for DefaultCoordsInput {
        fn coords(&self) -> Coords {
            Coords::new([3.0, 5.0])
        }

        fn coord_field_names() -> &'static [&'static str] {
            &["x", "y"]
        }
    }

    struct DefaultCoordsSpec;

    impl KernelSpec for DefaultCoordsSpec {
        type Config = DefaultCoordsConfig;
        type Input = DefaultCoordsInput;

        const KIND: KernelKind = "default_coords_test";
        const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

        fn sweep_grid(_config: &Self::Config) -> SweepGrid {
            SweepGrid::new(vec![vec![1.0], vec![1.0]])
        }

        fn cache_kind(_backend: &'static str) -> CacheKind {
            CacheKind::Cache2DLinear(Extrapolation::Sum)
        }

        fn enumerate(
            _config: &Self::Config,
            _grid: &SweepGrid,
            _backend: &'static str,
        ) -> Vec<ArgsPayload> {
            Vec::new()
        }
    }

    /// A 2x2 grid whose cell (1, 1) is infeasible; `by_backend` makes one args
    /// column follow the backend.
    struct GridSpec;

    impl KernelSpec for GridSpec {
        type Config = DefaultCoordsConfig;
        type Input = DefaultCoordsInput;

        const KIND: KernelKind = "grid_test";
        const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

        fn sweep_grid(_config: &Self::Config) -> SweepGrid {
            SweepGrid::new(vec![vec![1.0, 2.0], vec![10.0, 20.0]])
        }

        fn cache_kind(_backend: &'static str) -> CacheKind {
            CacheKind::Cache2DLinear(Extrapolation::Sum)
        }

        fn infeasible_mask(_config: &Self::Config, _grid: &SweepGrid) -> Vec<bool> {
            vec![false, false, false, true]
        }

        fn enumerate(
            config: &Self::Config,
            grid: &SweepGrid,
            backend: &'static str,
        ) -> Vec<ArgsPayload> {
            grid.expand(|coords| {
                let payload = ArgsPayload::new()
                    .with("backend", backend)
                    .with("x", coords[0] as u32)
                    .with("y", coords[1] as u32);
                if config.gpu_name == "by_backend" {
                    payload.with("tile", backend)
                } else {
                    payload
                }
            })
        }
    }

    /// Catches a fallback grid whose cells no longer line up with its samples.
    #[test]
    fn dropping_an_optional_plane_leaves_the_other_cells_in_grid_order() {
        let full = SweepGrid::new(vec![vec![1.0, 2.0], vec![0.0, 0.5, 1.0], vec![7.0, 8.0]]);
        let plane = super::OptionalPlane::new(&full, 1, 0.5);
        assert_eq!(plane.grid.axes()[1], [0.0, 1.0]);
        assert_eq!(
            plane.without(full.expand(|c| c.to_vec())),
            plane.grid.expand(|c| c.to_vec())
        );
        assert!(plane.without(Vec::<bool>::new()).is_empty());
        assert!(plane.first_warning("a") && plane.first_warning("b"));
        assert!(!plane.first_warning("a"));
    }

    #[test]
    fn config_grid_records_args_without_backend_and_infeasible_cells() {
        let config = DefaultCoordsConfig {
            backends: vec!["a", "b"],
            gpu_name: "test-gpu".to_string(),
        };
        let grid = super::config_grid(&super::Configured::<GridSpec>(&config)).expect("grid");
        assert_eq!(grid.cache_coords, &["x", "y"]);
        assert_eq!(grid.axes, vec![vec![1.0, 2.0], vec![10.0, 20.0]]);
        let cells: Vec<_> = grid
            .cells
            .iter()
            .map(|cell| serde_json::to_value(cell).unwrap())
            .collect();
        assert_eq!(
            cells,
            vec![
                serde_json::json!({"x": 1, "y": 10}),
                serde_json::json!({"x": 1, "y": 20}),
                serde_json::json!({"x": 2, "y": 10}),
                serde_json::json!({"x": 2, "y": 20}),
            ]
        );
        assert_eq!(grid.infeasible, vec![3]);
    }

    #[test]
    fn config_grid_rejects_args_that_follow_the_backend() {
        let config = DefaultCoordsConfig {
            backends: vec!["a", "b"],
            gpu_name: "by_backend".to_string(),
        };
        assert!(matches!(
            super::config_grid(&super::Configured::<GridSpec>(&config)),
            Err(BuildError::BackendDependentArgs {
                kind: "grid_test",
                first: "a",
                other: "b",
            })
        ));
    }

    #[test]
    fn identity_leaves_out_gpu_and_backends() {
        let config = DefaultCoordsConfig {
            backends: vec!["a"],
            gpu_name: "test-gpu".to_string(),
        };
        assert_eq!(config.identity(), serde_json::json!({}));
    }

    /// A config of one numeric format names exactly the backends whose
    /// registration does not admit it.
    #[test]
    fn ensure_backends_compute_rejects_a_backend_of_another_format() {
        #[derive(Clone, Debug, Hash, PartialEq, Eq, serde::Serialize)]
        struct Fp4Config {
            backends: Vec<&'static str>,
        }
        impl KernelConfig for Fp4Config {
            fn backends(&self) -> &[&'static str] {
                &self.backends
            }
            fn set_backends(&mut self, backends: Vec<&'static str>) {
                self.backends = backends;
            }
            const BACKENDS_FIELD: &'static str = "Fp4Config.backends";
            fn gpu_name(&self) -> &str {
                "test-gpu"
            }
            fn compute_dtype(&self) -> Option<crate::DType> {
                Some(crate::DType::Nvfp4E2m1)
            }
        }
        let config = Fp4Config {
            backends: vec!["deepgemm_nvfp4_sm100", "deepgemm_sm100"],
        };
        assert!(ensure_backends_compute("mega_moe", "moe", config.backends(), None, None, &[true, true]).is_ok());
        match ensure_backends_compute("mega_moe", "moe", config.backends(), config.compute_dtype(), config.kv_dtype(), &[true, false]) {
            Err(BuildError::BackendFormatMismatch { backends, compute, kv, .. }) => {
                assert_eq!(backends, vec!["deepgemm_sm100"]);
                assert_eq!((compute.as_str(), kv.as_str()), ("nvfp4_e2m1", "any"));
            }
            other => panic!("expected BackendFormatMismatch, got {other:?}"),
        }
    }

    #[test]
    fn ensure_has_backends_rejects_empty_backend_lists() {
        assert!(matches!(
            ensure_has_backends("single_gemm", "backends", &[]),
            Err(BuildError::FitFailed { .. })
        ));
    }

    #[test]
    fn default_cache_coords_preserve_input_sweep_coords() {
        let config = DefaultCoordsConfig {
            backends: vec!["test"],
            gpu_name: "test-gpu".to_string(),
        };

        assert_eq!(
            &*DefaultCoordsSpec::cache_coords(&config, &DefaultCoordsInput),
            &[3.0, 5.0]
        );
    }

    fn metrics(time_ms: f64) -> KernelMetrics {
        KernelMetrics {
            exposed_time_ms: None,
            time_ms,
            tflops: Some(1.0),
            memory_bandwidth_gbps: Some(1.0),
            algbw_gbps: None,
            busbw_gbps: None,
            energy_j: time_ms,
        }
    }

    /// One backend per sample time; NaN drops every cell, so that backend
    /// answers `MISS` everywhere.
    fn kernel_with_backends(times: &[f64]) -> Kernel<DefaultCoordsSpec> {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 2.0]]);
        let backend_caches = times
            .iter()
            .map(|&time_ms| {
                BackendCache::fit(CacheKind::Cache2DLinear(Extrapolation::Sum),
                    &grid,
                    &vec![metrics(time_ms); 4],
                )
                .0
            })
            .collect();
        Kernel {
            config: DefaultCoordsConfig {
                backends: vec!["test"; times.len()],
                gpu_name: "test-gpu".to_string(),
            },
            caches: KernelCaches {
                backend_caches,
                refined: Vec::new(),
                answers_misses: false,
            },
            name: "test.role".to_string(),
            lookup: std::sync::OnceLock::new(),
            _spec: PhantomData,
        }
    }

    fn eval_at(kernel: &Kernel<DefaultCoordsSpec>, coords: &Coords) -> LeafMetrics {
        kernel.caches.eval_cache_coords(&Configured::<DefaultCoordsSpec>(&kernel.config), coords)
    }

    #[test]
    fn best_of_never_selects_a_backend_without_coverage() {
        let coords = Coords::new([1.5, 1.5]);
        let eval = |times: &[f64]| eval_at(&kernel_with_backends(times), &coords);
        for (times, covered_index) in [(vec![f64::NAN, 2.0], 1), (vec![2.0, f64::NAN], 0)] {
            let leaf = eval(&times);
            assert_eq!(leaf.backend_index, covered_index);
            assert_eq!(leaf.coverage, CoverageFlags::EMPTY);
            assert_eq!(leaf.m.time_ms, 2.0);
        }

        let leaf = eval(&[3.0, 2.0]);
        assert_eq!((leaf.backend_index, leaf.m.time_ms), (1, 2.0));

        let leaf = eval(&[f64::NAN, f64::NAN]);
        assert!(leaf.coverage.contains(CoverageFlags::NO_COVERAGE));
        assert_eq!(leaf.m.time_ms, 0.0);
    }

    /// A backend fitted on its refined grid is read in that grid's coordinates,
    /// one on the shipped grid in the shipped ones; both see the same input.
    #[test]
    fn each_backend_is_read_in_the_coordinates_it_is_fitted_in() {
        let mut kernel = kernel_with_backends(&[2.0, 3.0]);
        let coords = Coords::new([1.5, 1.5]);
        assert_eq!(&*kernel.coords_of(0, &coords), &[1.5, 1.5]);
        assert!(kernel.caches.refined_fit(0).is_none());
        kernel.caches.refined = vec![Some((&["a", "b"], CacheKind::Cache1DLinear)), None];
        assert_eq!(kernel.caches.refined_fit(0).unwrap().0, ["a", "b"]);
        assert!(kernel.caches.refined_fit(1).is_none());
    }

    /// A lookup past the grid gets a warning site whose entry names the axis
    /// and the farthest coordinate; repeat lookups only count.
    #[test]
    fn an_off_grid_lookup_is_counted_on_its_site() {
        let kernel = kernel_with_backends(&[2.0]);
        assert!(kernel.lookup_site().is_none());
        for _ in 0..3 {
            let leaf = kernel.eval(&DefaultCoordsInput);
            assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED));
        }
        let entries = kernel.lookup_site().expect("an off-grid lookup makes a site").entries();
        let above: Vec<_> = entries.iter().filter_map(|e| e.side.as_ref().map(|s| (s.axis.as_str(), e.count))).collect();
        assert_eq!(above, [("x", 3), ("y", 3)]);
    }

    /// A backend whose code cannot run the `y = 1` cells, fitted over the
    /// grid `x` 1..2 x `y` {1, 4, 8} with time `x * y` where it runs.
    fn limited_backend(scale: f64) -> BackendCache {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 4.0, 8.0]]);
        let runs = [false, true, true, false, true, true];
        let samples: Vec<KernelMetrics> = [(1.0, 1.0), (1.0, 4.0), (1.0, 8.0), (2.0, 1.0), (2.0, 4.0), (2.0, 8.0)]
            .into_iter()
            .zip(runs)
            .map(|((x, y), ok)| if ok { metrics(scale * x * y) } else { KernelMetrics::non_finite() })
            .collect();
        let kind = CacheKind::Cache2DLinear(Extrapolation::Product);
        let (mut cache, _) = BackendCache::fit(kind, &grid, &samples);
        cache
            .limit_reach(kind, &grid, &runs, &samples);
        cache
    }

    fn kernel_of(backend_caches: Vec<BackendCache>) -> Kernel<DefaultCoordsSpec> {
        Kernel {
            config: DefaultCoordsConfig {
                backends: vec!["test"; backend_caches.len()],
                gpu_name: "test-gpu".to_string(),
            },
            caches: KernelCaches {
                backend_caches,
                refined: Vec::new(),
                answers_misses: false,
            },
            name: "test.limited".to_string(),
            lookup: std::sync::OnceLock::new(),
            _spec: PhantomData,
        }
    }

    /// Regression (d35c7966): a backend limited on one axis was cut off on
    /// every axis, so it answered a 0-ms `MISS` for an `x` past the grid. Past
    /// the grid's own edge it follows the spec's off-grid rule instead.
    #[test]
    fn a_limited_backend_extrapolates_past_the_grid_edge_it_can_run() {
        // Input (3, 5): x past the grid's 1..2, y inside the runnable 4..8.
        let leaf = kernel_of(vec![limited_backend(1.0)]).eval(&DefaultCoordsInput);
        assert!(!leaf.coverage.contains(CoverageFlags::NO_COVERAGE), "{:?}", leaf.coverage);
        assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED));
        assert!((leaf.m.time_ms - 15.0).abs() < 1e-3, "x * y = 15: {}", leaf.m.time_ms);
    }

    /// Below the cells a backend runs (its cut side), it holds the nearest
    /// runnable cell rather than answering 0 ms, flagged `EXTRAPOLATED`.
    #[test]
    fn a_limited_backend_holds_its_runnable_edge_beyond_a_cut_side() {
        let kernel = kernel_of(vec![limited_backend(1.0)]);
        let leaf = eval_at(&kernel, &Coords::new([2.0, 2.0]));
        assert!(!leaf.coverage.contains(CoverageFlags::NO_COVERAGE));
        assert!(leaf.coverage.contains(CoverageFlags::EXTRAPOLATED));
        assert_eq!(leaf.m.time_ms, 8.0, "the (2, 4) cell");
    }

    /// Beyond a backend's cut side, best-of-N takes a backend that reaches the
    /// input even when the extrapolated answer would be cheaper.
    #[test]
    fn best_of_prefers_a_backend_that_reaches_the_input() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 4.0, 8.0]]);
        let (reaching, _) = BackendCache::fit(CacheKind::Cache2DLinear(Extrapolation::Product),
            &grid,
            &vec![metrics(100.0); 6],
        );
        let kernel = kernel_of(vec![limited_backend(1.0), reaching]);
        let leaf = eval_at(&kernel, &Coords::new([2.0, 2.0]));
        assert_eq!((leaf.backend_index, leaf.m.time_ms), (1, 100.0));
        // Where the limited backend reaches the input, the faster one wins.
        let leaf = eval_at(&kernel, &Coords::new([2.0, 4.0]));
        assert_eq!((leaf.backend_index, leaf.m.time_ms), (0, 8.0));
    }
}
