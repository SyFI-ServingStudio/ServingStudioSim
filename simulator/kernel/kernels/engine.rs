//! Generic L1 kernel engine: per-kernel files implement `KernelSpec` once and
//! `Kernel<S>` provides build/eval + the `Probe` blanket impl.
//!
//! Engine knows nothing about specific kernel kinds: it only sees the sweep
//! grid, the cache kind, the bridge args, and the cache-coordinate projection
//! of the runtime input. Comm / compute / distribution-sensitive kernels are
//! all the same shape here — variations live in each per-kernel `KernelSpec`.

use std::any::{Any, TypeId};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock};

use crate::bridge::{ArgsPayload, ConfigGrid, KernelKind, KernelMetrics, PerfApiBridge};
use crate::cache::interp::{CoverageFlags, LeafMetrics};
use crate::cache::{BackendCache, CacheKind, OutlierKind, OutlierWarning, PeakRates};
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

    /// What one launch of `input` costs on one backend, from that backend's
    /// table: `point` reads the table at one place in the kind's cache
    /// coordinates. By default the launch is one point, `coords`
    /// ([`KernelSpec::cache_coords`] of `input`). A kernel whose launch does
    /// unlike work side by side, which no single point stands for, reads a
    /// point per piece and combines them here as its scheduler does; the engine
    /// adds the coverage of every point read. Past the grid,
    /// [`KernelSpec::PAST_GRID`] is asked about the whole `input`.
    fn price(
        _config: &Self::Config,
        _input: &Self::Input,
        coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        point(coords)
    }

    /// Grid cells (row-major, aligned with `enumerate`) that are physically
    /// infeasible. Their profiled sample is forced non-finite at build so a
    /// multilinear cache leaves them out (one corner of four: the plane of the other
    /// three) instead of caching a fabricated value for a shape that can't occur.
    /// Default: all feasible (empty mask). Used where the rectangular grid covers
    /// a non-rectangular feasible region (`num_queries <= num_keys`).
    fn infeasible_mask(_config: &Self::Config, _grid: &SweepGrid) -> Vec<bool> {
        Vec::new()
    }

    /// `backend`'s own grid, in coordinates of its own, for a backend whose time
    /// does not follow the kind's coordinates: one that runs another path than
    /// the other backends. Every row of it is required, as of any grid. `None`
    /// (the default): the backend uses [`Self::sweep_grid`].
    fn backend_grid(_config: &Self::Config, _backend: &'static str) -> Option<BackendGrid> {
        None
    }

    /// The coordinates on [`Self::backend_grid`] of the kind's cache coordinates.
    fn backend_coords(_config: &Self::Config, kind_coords: &Coords) -> Coords {
        *kind_coords
    }

    /// Whether `backend`'s code can run the grid cell `spec` (one `enumerate`
    /// row): a shape bound of one backend's production kernel that the others
    /// lack (a 16-bit row count, a minimum context). Default: every backend
    /// runs every cell.
    ///
    /// A cell `backend` cannot run is never sent to the profiler for it, and an
    /// input it cannot run has no price: this is asked about the input's own
    /// launch too, and the backend answers `NO_COVERAGE`, which aborts a run
    /// unless another backend covers the input. An input it can run that lies
    /// past its last runnable cell (100,000 rows under a limit of 131,071, with
    /// points at 65,536 and 131,072) is extrapolated from the cells it runs
    /// (flagged `EXTRAPOLATED`, a `reach` lookup warning), and best-of-N prefers
    /// a backend that reaches it. A step the engine splits into launches the
    /// kernel can run is [`OffGrid::Launches`], and each launch is asked about on
    /// its own. Past the grid's own edge, where the backend is unmeasured rather
    /// than unable, it answers as [`Self::PAST_GRID`] says.
    fn backend_runs(_config: &Self::Config, _backend: &'static str, _spec: &ArgsPayload) -> bool {
        true
    }

    /// The limit [`Self::backend_runs`] checks for `backend`, in words, for the error that names it.
    fn backend_limit(_config: &Self::Config, _backend: &'static str) -> Option<String> {
        None
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload>;

    /// Refuse a config this kind cannot price: one the real kernel does not
    /// run, one that contradicts itself, one outside the values its rows were
    /// measured at, or one whose external inputs cannot be read. The message
    /// says which; a comment names the source (`simulator/kernel/README.md`,
    /// "Limits").
    ///
    /// Every check on the config belongs here, not in `sweep_grid` or
    /// `enumerate`: they have no error channel. This runs before either, both
    /// for a config an arch builds and for one deserialized from JSON, so they
    /// may rely on what it admits.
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

/// One backend's [`KernelSpec::backend_grid`].
pub struct BackendGrid {
    pub grid: SweepGrid,
    /// Names of the grid's axes, for lookup warnings.
    pub axis_names: &'static [&'static str],
    pub cache_kind: CacheKind,
    /// The row of each cell, row-major; `None` for a cell that names no shape.
    pub specs: Vec<Option<ArgsPayload>>,
    /// Cells left unmeasured though they name a shape: a
    /// [`KernelSpec::infeasible_mask`], empty when every shape can be measured.
    pub infeasible: Vec<bool>,
}

impl BackendGrid {
    /// A grid whose cells are `rows`, every one of them a shape.
    pub fn new(
        grid: SweepGrid,
        axis_names: &'static [&'static str],
        cache_kind: CacheKind,
        infeasible: Vec<bool>,
        rows: Vec<ArgsPayload>,
    ) -> Self {
        let specs = rows.into_iter().map(Some).collect();
        Self { grid, axis_names, cache_kind, specs, infeasible }
    }

    /// Per cell, whether nothing is measured there.
    fn unmeasured(&self) -> Vec<bool> {
        let infeasible = |cell| self.infeasible.get(cell) == Some(&true);
        self.specs.iter().enumerate().map(|(cell, row)| row.is_none() || infeasible(cell)).collect()
    }
}

/// A kernel's rule for inputs past its measured range ([`KernelSpec::PAST_GRID`]).
pub enum PastGrid<C: 'static, I: 'static> {
    /// Every such input follows the table's trend ([`BackendCache::eval_past_grid`]).
    Trend(Basis),
    /// Fit each metric over [x_max / 4, x_max] for one-dimensional overshoots.
    /// Below the grid, on other grids or without a usable fit, keep the ordinary trend.
    UpperBand(Basis),
    /// The kernel is known to behave otherwise for some inputs; the function's comment says how it is known.
    /// It is given the kind's grid ([`KernelSpec::sweep_grid`]) as built with the kernel, so that no price builds it again.
    ByInput(fn(&C, &SweepGrid, &I, &'static str) -> OffGrid<I>),
}

impl<C, I> PastGrid<C, I> {
    fn answer(&self, config: &C, grid: &SweepGrid, input: &I, backend: &'static str) -> OffGrid<I> {
        match self {
            PastGrid::Trend(_) | PastGrid::UpperBand(_) => OffGrid::Trend,
            PastGrid::ByInput(rule) => rule(config, grid, input, backend),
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
        PastGrid::Trend(basis) | PastGrid::UpperBand(basis) => Some(basis),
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
    fn backend_grid(&self, backend: &'static str) -> Option<BackendGrid>;
    fn backend_coords(&self, kind_coords: &Coords) -> Coords;
    fn cache_kind(&self, backend: &'static str) -> CacheKind;
    fn fit_backend(&self, kind: CacheKind, grid: &SweepGrid, samples: &[KernelMetrics]) -> (BackendCache, Vec<OutlierWarning>);
    fn cache_coord_field_names(&self) -> &'static [&'static str];
    fn backend_runs(&self, backend: &'static str, spec: &ArgsPayload) -> bool;
    fn backend_limit(&self, backend: &'static str) -> Option<String>;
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
    fn backend_grid(&self, backend: &'static str) -> Option<BackendGrid> {
        S::backend_grid(self.0, backend)
    }
    fn backend_coords(&self, kind_coords: &Coords) -> Coords {
        S::backend_coords(self.0, kind_coords)
    }
    fn fit_backend(&self, kind: CacheKind, grid: &SweepGrid, samples: &[KernelMetrics]) -> (BackendCache, Vec<OutlierWarning>) {
        let (mut cache, warnings) = BackendCache::fit(kind, grid, samples);
        if matches!(S::PAST_GRID, PastGrid::UpperBand(_)) {
            cache.fit_upper_band(grid, samples);
        }
        (cache, warnings)
    }
    fn cache_kind(&self, backend: &'static str) -> CacheKind {
        S::cache_kind_for_config(self.0, backend)
    }
    fn cache_coord_field_names(&self) -> &'static [&'static str] {
        S::cache_coord_field_names(self.0)
    }
    fn backend_runs(&self, backend: &'static str, spec: &ArgsPayload) -> bool {
        S::backend_runs(self.0, backend, spec)
    }
    fn backend_limit(&self, backend: &'static str) -> Option<String> {
        S::backend_limit(self.0, backend)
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
    /// The kind's grid ([`KernelSpec::sweep_grid`]). `None` without a cache.
    grid: Option<Arc<SweepGrid>>,
    backend_caches: Vec<BackendCache>,
    /// Per backend, the axis names and cache kind of its
    /// [`KernelSpec::backend_grid`] when its cache is fitted on it. Empty:
    /// every cache is on the kind's grid.
    own: Vec<Option<(&'static [&'static str], CacheKind)>>,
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
                let mut beyond_backend = false;
                let leaf = price_of_points::<S>(&self.config, input, &coords, &mut |point| {
                    let (leaf, beyond) = self.eval_backend(index, backend_cache, input, point);
                    beyond_backend |= beyond;
                    leaf
                });
                (leaf, beyond_backend)
            });
        // Hot path: one compare. Only a lookup that left measured data takes
        // the cold warning path.
        if !leaf.coverage.is_empty() {
            self.note_lookup(input, &coords, &leaf);
        }
        leaf
    }

    /// Shipped cache coordinates in the coordinates backend `index` is fitted in.
    fn coords_of(&self, index: usize, kind_coords: &Coords) -> Coords {
        match self.caches.own_fit(index) {
            None => *kind_coords,
            Some(_) => S::backend_coords(&self.config, kind_coords),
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
            &|backend| S::PAST_GRID.answer(&self.config, self.caches.grid(), input, backend).without_inputs(),
            basis::<S>(),
        );
    }

    /// This kernel's lookup-warning site, once a lookup has left measured data.
    pub fn lookup_site(&self) -> Option<&Arc<LookupSite>> {
        self.lookup.get()
    }

    /// One backend's answer at the kind's cache coordinates `kind_coords`, and
    /// whether the input lies beyond the cells its code can run
    /// ([`KernelSpec::backend_runs`]). There an input the code can run is
    /// answered from the cells it runs ([`BackendCache::runnable`]), flagged
    /// `EXTRAPOLATED`; one it cannot run is a `MISS`.
    fn eval_backend(
        &self,
        index: usize,
        backend_cache: &BackendCache,
        input: &S::Input,
        kind_coords: &Coords,
    ) -> (LeafMetrics, bool) {
        let coords = &self.coords_of(index, kind_coords);
        if backend_cache.reaches(coords) {
            return (self.eval_reached(index, backend_cache, input, coords), false);
        }
        let backend = self.config.backends()[index];
        let split = matches!(
            S::PAST_GRID.answer(&self.config, self.caches.grid(), input, backend),
            OffGrid::Launches(_)
        );
        if !split && !runs_input(&Configured::<S>(&self.config), backend, kind_coords) {
            return (LeafMetrics::MISS, true);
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
        match S::PAST_GRID.answer(&self.config, self.caches.grid(), input, self.config.backends()[index]) {
            OffGrid::Trend => backend_cache.eval(coords),
            OffGrid::Edge => backend_cache.eval_at_edge(coords),
            OffGrid::Bandwidth(bytes) => backend_cache.eval_at_edge_bandwidth(coords, bytes),
            OffGrid::Launches(launches) => {
                let mut total = LeafMetrics::ZERO;
                for launch in &launches {
                    let launch_coords = S::cache_coords(&self.config, launch);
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

/// [`KernelSpec::price`], with the coverage of every point it read: a price that
/// weighs or subtracts times alone would lose a point's miss and count it as 0 ms.
pub(super) fn price_of_points<S: KernelSpec>(
    config: &S::Config,
    input: &S::Input,
    coords: &Coords,
    point: &mut impl FnMut(&Coords) -> LeafMetrics,
) -> LeafMetrics {
    let mut coverage = CoverageFlags::EMPTY;
    let mut leaf = S::price(config, input, coords, &mut |at| {
        let leaf = point(at);
        coverage |= leaf.coverage;
        leaf
    });
    leaf.coverage |= coverage;
    leaf
}

impl KernelCaches {
    fn none(answers_misses: bool) -> Self {
        Self {
            grid: None,
            backend_caches: Vec::new(),
            own: Vec::new(),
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

        // Dry-run mode: don't fit caches — just tally how many specs are missing
        // from profile.db (the JIT work a real build would do) and report one line
        // for this kernel. The returned `Kernel` has empty caches; dry-run exits
        // before the tick loop so it's never looked up.
        if bridge.is_dry_run() {
            let mut missing = 0;
            let mut total = 0;
            for &backend in backends {
                let specs = BackendCells::of(spec, &plan, backend, bridge)?.asked();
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
        let mut own_fits = Vec::with_capacity(backends.len());
        for &backend in backends {
            let own = spec.backend_grid(backend);
            own_fits.push(own.as_ref().map(|r| (r.axis_names, r.cache_kind)));
            let cache_kind = own
                .as_ref()
                .map_or_else(|| spec.cache_kind(backend), |r| r.cache_kind);
            let cells = BackendCells::of(spec, &plan, backend, bridge)?;
            let sweep_grid = &cells.grid;
            let profiled = bridge
                .get_times(cells.asked(), spec.profile_kind(), spec.gpu_name())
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
            // each skipped cell (which the cache leaves out),
            // profiled samples filling the others in order.
            let mut profiled = profiled.into_iter();
            let samples: Vec<KernelMetrics> = (0..cells.specs.len())
                .map(|cell| {
                    if cells.is_asked(cell) {
                        profiled.next().expect("one sample per asked cell")
                    } else {
                        KernelMetrics::non_finite()
                    }
                })
                .collect();
            let (mut cache, mut warnings) = spec.fit_backend(cache_kind, sweep_grid, &samples);
            if own.is_some() && (0..samples.len()).any(|cell| !cells.is_asked(cell)) {
                cache.fill_gaps(cache_kind, sweep_grid, &samples);
            }
            if cells.runs.contains(&false) {
                warnings.extend(cache.limit_reach(cache_kind, sweep_grid, &cells.runs, &samples));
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
            grid: Some(plan.grid.clone()),
            backend_caches,
            own: own_fits,
            answers_misses: false,
        };
        Ok(caches)
    }

    fn grid(&self) -> &SweepGrid {
        self.grid.as_ref().expect("a kernel with caches has the grid they were fitted on")
    }

    /// Axis names and cache kind of backend `index`'s own grid, if its
    /// cache is fitted on one.
    #[inline]
    fn own_fit(&self, index: usize) -> Option<(&'static [&'static str], CacheKind)> {
        self.own.get(index).copied().flatten()
    }

    /// Shipped cache coordinates in the coordinates backend `index` is fitted in.
    fn coords_of(&self, index: usize, spec: &dyn ConfiguredSpec, kind_coords: &Coords) -> Coords {
        match self.own_fit(index) {
            None => *kind_coords,
            Some(_) => spec.backend_coords(kind_coords),
        }
    }

    /// Count a lookup that left measured data; warn the first time its key
    /// fires ([`crate::lookup_warn`]).
    fn note_lookup(
        &self,
        lookup: &OnceLock<Arc<LookupSite>>,
        name: &str,
        spec: &dyn ConfiguredSpec,
        kind_coords: &Coords,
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
                    .own_fit(0)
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
        let site_coords = self.coords_of(0, spec, kind_coords);
        let coords = &self.coords_of(index, spec, kind_coords);
        let beyond_reach = !cache.reaches(coords);
        site.note(&site_coords, leaf.coverage, beyond_reach, || {
            let backend = spec.backends()[index];
            // An input with a price has a backend that runs it.
            let priced = !leaf.coverage.contains(CoverageFlags::NO_COVERAGE);
            let runs = priced || spec.backends().iter().any(|backend| runs_input(spec, backend, kind_coords));
            let (policy, edge_ms) = if !runs {
                (self.runnable_ranges(spec), None)
            } else if !priced {
                ("none: no backend has a row it can price this input from".to_string(), None)
            } else if let Some((runnable, _)) =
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
                ("inside the grid, but not read from the cells around the input".to_string(), None)
            } else {
                let policy = match off_grid(backend) {
                    OffGrid::Trend if cache.uses_upper_band(coords) => {
                        let policy = "least-squares slope over the upper band [x_max / 4, x_max]";
                        basis.map_or_else(|| policy.to_string(), |basis| format!("{policy} ({basis:?})"))
                    }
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
                runs,
                policy,
                got_ms: leaf.m.time_ms,
                edge_ms,
            }
        });
    }

    /// The grid points each candidate backend runs, for the error at an input none of them runs.
    fn runnable_ranges(&self, spec: &dyn ConfiguredSpec) -> String {
        let range = |(cache, name): (&BackendCache, &&'static str)| {
            let bounds = cache.runnable_bounds().iter().map(|(lo, hi)| format!("[{lo}, {hi}]")).collect::<Vec<_>>();
            let limit = spec.backend_limit(name).map(|limit| format!("at most {limit}; ")).unwrap_or_default();
            format!("{name}: {limit}grid points it runs {}", if bounds.is_empty() { "none".to_string() } else { bounds.join(" x ") })
        };
        self.backend_caches.iter().zip(spec.backends()).map(range).collect::<Vec<_>>().join("; ")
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
            let kind_coords = coords;
            let coords = &self.coords_of(index, spec, kind_coords);
            if backend_cache.reaches(coords) {
                return (backend_cache.eval(coords), false);
            }
            if !runs_input(spec, spec.backends()[index], kind_coords) {
                return (LeafMetrics::MISS, true);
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
        let upper_band = matches!(S::PAST_GRID, PastGrid::UpperBand(_));
        self.caches.backend_caches.iter().flat_map(|cache| cache.held_out(upper_band)).collect()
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

/// Whether `backend`'s code can run the launch at the kind's cache coordinates
/// `coords`, on a grid point or between them.
fn runs_input(spec: &dyn ConfiguredSpec, backend: &'static str, coords: &Coords) -> bool {
    let cell = SweepGrid::new(coords.as_slice().iter().map(|&x| vec![x]).collect());
    spec.enumerate(&cell, backend)
        .iter()
        .all(|args| spec.backend_runs(backend, args))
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
/// `profilable`: the backend runs the input as given, in one launch that one row
/// describes. It is false for an input priced as several smaller ones (100
/// requests on a backend that takes 64), for one whose launch is priced from
/// several points ([`KernelSpec::price`]) and for one outside the range the
/// config names (a context longer than its `max_model_len`): none can be
/// replayed with the input's args.
///
/// The grid is the kind's. A backend with a [`KernelSpec::backend_grid`]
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
    let grid = S::sweep_grid(&config);
    rows_of_config(&Configured::<S>(&config), backend, inputs, &|input, backend, in_grid| {
        let input: S::Input = from_json(input.clone(), "input", S::KIND, "Input")?;
        let coords = S::cache_coords(&config, &input);
        let launches = match S::PAST_GRID.answer(&config, &grid, &input, backend) {
            OffGrid::Launches(pieces) if !in_grid(&coords) => pieces.iter().map(|piece| vec![S::cache_coords(&config, piece)]).collect(),
            _ => {
                let mut points: Vec<Coords> = Vec::new();
                S::price(&config, &input, &coords, &mut |point| {
                    if !points.iter().any(|seen| seen.as_slice() == point.as_slice()) {
                        points.push(*point);
                    }
                    LeafMetrics::ZERO
                });
                vec![points]
            }
        };
        Ok((coords, launches))
    })
}

/// An input's coordinates and, for each launch `backend` runs it as, the points its price reads.
type LaunchCoords<'a> = dyn Fn(&serde_json::Value, &'static str, &dyn Fn(&Coords) -> bool) -> anyhow::Result<(Coords, Vec<Vec<Coords>>)> + 'a;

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
        let profilable = launches.len() == 1 && launches[0].len() == 1 && !spec.infeasible_mask(&cell).contains(&true) && spec.enumerate(&cell, backend).iter().all(|args| spec.backend_runs(backend, args));
        let mut indices = Vec::new();
        for point in launches.iter().flatten() {
            let (around, beyond) = cells_around(point);
            extrapolated |= beyond || !within_reach(point);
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
/// point stands for; `compressed_sparse_mla_rope_cast` alone was most of
/// one model's predict. Kept per spec type, since two specs may share a config
/// type and still enumerate differently.
struct GridPlan {
    grid: Arc<SweepGrid>,
    infeasible: Vec<bool>,
    specs: Mutex<HashMap<&'static str, Arc<Vec<ArgsPayload>>>>,
}

/// The grid one backend is fitted on, row-major.
struct BackendCells {
    grid: SweepGrid,
    specs: Vec<ArgsPayload>,
    /// The backend's code runs the cell ([`KernelSpec::backend_runs`]). A cell that names no shape says nothing about the backend.
    runs: Vec<bool>,
    /// No backend is measured there: the shape does not fit a GPU, or the cell names none.
    infeasible: Vec<bool>,
}

impl BackendCells {
    /// On a GPU without a machine ([`common::gpu::has_machine`]), only the grid points measured there.
    fn of(spec: &dyn ConfiguredSpec, plan: &GridPlan, backend: &'static str, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let (grid, specs, infeasible) = match spec.backend_grid(backend) {
            Some(own) => {
                let unmeasured = own.unmeasured();
                (own.grid, own.specs.into_iter().map(|args| args.unwrap_or_else(ArgsPayload::new)).collect(), unmeasured)
            }
            None => {
                let specs = plan.specs(spec, backend).to_vec();
                let infeasible = if plan.infeasible.is_empty() { vec![false; specs.len()] } else { plan.infeasible.clone() };
                (SweepGrid::clone(&plan.grid), specs, infeasible)
            }
        };
        assert_eq!(infeasible.len(), specs.len(), "infeasible_mask must align row-major with the sweep grid");
        let runs = specs.iter().map(|args| args.fields().is_empty() || spec.backend_runs(backend, args)).collect();
        let cells = Self { grid, specs, runs, infeasible };
        if common::gpu::has_machine(spec.gpu_name()) {
            return Ok(cells);
        }
        let present = bridge
            .rows_present(cells.asked(), spec.profile_kind(), backend, spec.gpu_name())
            .map_err(|err| BuildError::from_perf_api(spec.kind(), backend, err))?;
        Ok(cells.measured_lines(&present))
    }

    /// Whether profile.db is asked for the cell: a skipped one is never sent to the profiler.
    fn is_asked(&self, cell: usize) -> bool {
        self.runs[cell] && !self.infeasible[cell]
    }

    fn asked(&self) -> Vec<ArgsPayload> {
        (0..self.specs.len()).filter(|&cell| self.is_asked(cell)).map(|cell| self.specs[cell].clone()).collect()
    }

    /// Without the axis points at which no cell has a row; `present` says which of the asked cells have one. A single missing cell
    /// stays, and is an error as on any GPU, and so does every cell of a kernel without rows. That no row is lost is held by
    /// `tests/test_rows_without_a_machine.py`.
    fn measured_lines(self, present: &[bool]) -> Self {
        if !present.contains(&true) {
            return self;
        }
        let axes = self.grid.axes();
        let index = |cell: usize, axis: usize| cell / axes[axis + 1..].iter().map(Vec::len).product::<usize>() % axes[axis].len();
        // Per axis point: the asked cells there, and those with a row.
        let mut counts: Vec<Vec<(usize, usize)>> = axes.iter().map(|axis| vec![(0, 0); axis.len()]).collect();
        for (cell, &present) in (0..self.specs.len()).filter(|&cell| self.is_asked(cell)).zip(present) {
            for (axis, counts) in counts.iter_mut().enumerate() {
                let (asked, found) = &mut counts[index(cell, axis)];
                *asked += 1;
                *found += usize::from(present);
            }
        }
        let keeps = |axis: usize, point: usize| matches!(counts[axis][point], (0, _) | (_, 1..));
        let kept: Vec<bool> = (0..self.specs.len()).map(|cell| (0..axes.len()).all(|axis| keeps(axis, index(cell, axis)))).collect();
        let grid = SweepGrid::new(axes.iter().enumerate().map(|(axis, points)| {
            points.iter().enumerate().filter(|&(point, _)| keeps(axis, point)).map(|(_, &x)| x).collect()
        }).collect());
        fn only<T>(values: Vec<T>, kept: &[bool]) -> Vec<T> {
            values.into_iter().zip(kept).filter_map(|(value, &keep)| keep.then_some(value)).collect()
        }
        // One point left of an axis says nothing about the axis: the missing rows stay an error.
        if grid.axes().iter().zip(axes).any(|(left, points)| left.len() == 1 && points.len() > 1) {
            return self;
        }
        let dropped: Vec<Vec<f64>> = axes.iter().zip(grid.axes()).map(|(points, left)| {
            points.iter().copied().filter(|x| !left.contains(x)).collect()
        }).collect();
        if dropped.iter().any(|points| !points.is_empty()) {
            tracing::info!("no machine to measure on, fitted without the axis points {dropped:?} of {:?}", self.specs.first());
        }
        Self { grid, specs: only(self.specs, &kept), runs: only(self.runs, &kept), infeasible: only(self.infeasible, &kept) }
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
        let plan = Arc::new(Self {
            grid: Arc::new(grid),
            infeasible,
            specs: Mutex::default(),
        });
        let mut plans = plans.lock().expect("grid plans");
        if let Some(first) = find(&plans) {
            return first;
        }
        plans.entry(key).or_default().push((spec.boxed_config(), plan.clone()));
        plan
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

    use super::{Basis, PastGrid, BackendCells,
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
            grid: &SweepGrid,
            _backend: &'static str,
        ) -> Vec<ArgsPayload> {
            grid.expand(|coords| ArgsPayload::new().with("y", coords[1] as u32))
        }

        fn backend_runs(_config: &Self::Config, _backend: &'static str, spec: &ArgsPayload) -> bool {
            spec.uint("y") >= 2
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

    #[derive(serde::Deserialize, crate::SweepCoords)]
    struct RowCount {
        rows: u32,
    }

    struct Line<const BAND: bool>;

    impl<const BAND: bool> KernelSpec for Line<BAND> {
        type Config = DefaultCoordsConfig;
        type Input = RowCount;
        const KIND: KernelKind = "upper_band_test";
        const PAST_GRID: PastGrid<Self::Config, Self::Input> = if BAND {
            PastGrid::UpperBand(Basis::Untested)
        } else {
            PastGrid::Trend(Basis::Untested)
        };

        fn sweep_grid(_: &Self::Config) -> SweepGrid {
            SweepGrid::new(vec![(1..=8).map(f64::from).collect()])
        }

        fn cache_kind(_: &'static str) -> CacheKind {
            CacheKind::Cache1DLinear
        }

        fn enumerate(_: &Self::Config, grid: &SweepGrid, _: &'static str) -> Vec<ArgsPayload> {
            grid.expand(|at| ArgsPayload::new().with("rows", at[0] as u32))
        }
    }

    /// Use the production fit and lookup paths with a noisy final measurement.
    fn line<const BAND: bool>() -> Kernel<Line<BAND>> {
        use super::ConfiguredSpec;
        let config = DefaultCoordsConfig { backends: vec!["test"], gpu_name: "test-gpu".into() };
        let spec = Configured::<Line<BAND>>(&config);
        let grid = spec.sweep_grid();
        let samples = [1., 2., 3., 4., 5., 6., 7., 9.].map(metrics);
        let (cache, _) = spec.fit_backend(spec.cache_kind("test"), &grid, &samples);
        Kernel {
            config,
            caches: KernelCaches {
                grid: Some(std::sync::Arc::new(grid)),
                backend_caches: vec![cache],
                own: Vec::new(),
                answers_misses: false,
            },
            name: "test.line".into(),
            lookup: std::sync::OnceLock::new(),
            _spec: PhantomData,
        }
    }

    #[test]
    fn upper_band_is_opt_in_for_kernel_and_coordinate_queries() {
        use crate::CacheProbe;
        let (trend, fit) = (line::<false>(), line::<true>());
        for rows in [0, 4, 8] {
            let point = RowCount { rows };
            assert_eq!(fit.eval(&point).m.time_ms, trend.eval(&point).m.time_ms);
        }
        let far = RowCount { rows: 16 };
        // Trend clamps the inferred start to zero, so doubling the size doubles 9 ms.
        assert_eq!(trend.eval(&far).m.time_ms, 18.0);
        // The seven points 2..=8 give slope 31/28. The line starts at (8, 9).
        let expected = 9.0 + 8.0 * 31.0 / 28.0;
        let leaf = fit.eval(&far);
        assert!((leaf.m.time_ms - expected).abs() < 1e-5);
        assert_eq!(leaf.coverage, CoverageFlags::EXTRAPOLATED);
        assert_eq!(leaf.backend_index, 0);
        assert_eq!(fit.eval_coords(&[16.0]).unwrap().m.time_ms, leaf.m.time_ms);
        assert_eq!(fit.eval_coords(&[7.5]).unwrap().m.time_ms, 8.0);
        assert!((fit.eval_coords(&[8.001]).unwrap().m.time_ms - 9.0).abs() < 0.002);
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
                grid: Some(std::sync::Arc::new(SweepGrid::new(vec![vec![0.0]]))),
                backend_caches,
                own: Vec::new(),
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

    /// A backend fitted on its own grid is read in that grid's coordinates,
    /// one on the kind's grid in the kind's; both see the same input.
    #[test]
    fn each_backend_is_read_in_the_coordinates_it_is_fitted_in() {
        let mut kernel = kernel_with_backends(&[2.0, 3.0]);
        let coords = Coords::new([1.5, 1.5]);
        assert_eq!(&*kernel.coords_of(0, &coords), &[1.5, 1.5]);
        assert!(kernel.caches.own_fit(0).is_none());
        kernel.caches.own = vec![Some((&["a", "b"], CacheKind::Cache1DLinear)), None];
        assert_eq!(kernel.caches.own_fit(0).unwrap().0, ["a", "b"]);
        assert!(kernel.caches.own_fit(1).is_none());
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
                grid: Some(std::sync::Arc::new(SweepGrid::new(vec![vec![0.0]]))),
                backend_caches,
                own: Vec::new(),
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

    /// An input the code cannot run has no price: a real engine would fail or
    /// compute garbage there, so the nearest cell it runs says nothing about it.
    #[test]
    fn an_input_the_backend_cannot_run_has_no_price() {
        let kernel = kernel_of(vec![limited_backend(1.0)]);
        let leaf = eval_at(&kernel, &Coords::new([2.0, 1.0]));
        assert!(leaf.coverage.contains(CoverageFlags::NO_COVERAGE), "{:?}", leaf.coverage);
        let ranges = kernel.caches.runnable_ranges(&Configured::<DefaultCoordsSpec>(&kernel.config));
        assert_eq!(ranges, "test: grid points it runs [1, 2] x [4, 8]", "the error names the limit");
    }

    /// Another listed backend that runs the input answers it, however slow.
    #[test]
    fn an_input_one_backend_cannot_run_goes_to_another() {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![1.0, 4.0, 8.0]]);
        let (other, _) = BackendCache::fit(CacheKind::Cache2DLinear(Extrapolation::Product), &grid, &vec![metrics(100.0); 6]);
        let leaf = eval_at(&kernel_of(vec![limited_backend(1.0), other]), &Coords::new([2.0, 1.0]));
        assert_eq!((leaf.backend_index, leaf.m.time_ms, leaf.coverage), (1, 100.0, CoverageFlags::EMPTY));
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

    /// Two batch sizes by three contexts, every cell run and feasible except the (2, 30) one.
    fn cells() -> BackendCells {
        let grid = SweepGrid::new(vec![vec![1.0, 2.0], vec![10.0, 20.0, 30.0]]);
        let specs = grid.expand_2d(|a, b| ArgsPayload::new().with("a", a as u32).with("b", b as u32));
        BackendCells { grid, specs, runs: vec![true; 6], infeasible: vec![false, false, false, false, false, true] }
    }

    /// Asked in order: (1, 10), (1, 20), (1, 30), (2, 10), (2, 20).
    #[test]
    fn without_a_machine_an_axis_point_with_no_row_is_left_out() {
        let left = cells().measured_lines(&[true, false, true, true, false]);
        assert_eq!(left.grid.axes(), [vec![1.0, 2.0], vec![10.0, 30.0]]);
        assert_eq!(left.infeasible, [false, false, false, true]);
        assert_eq!(left.asked().len(), 3);
    }

    /// A lone missing cell, a kernel without rows and an axis left with one point are asked for as they were, and so are an error.
    #[test]
    fn without_a_machine_other_missing_rows_are_still_asked_for() {
        for present in [[true, false, true, true, true], [false; 5], [true, false, false, true, false]] {
            let left = cells().measured_lines(&present);
            assert_eq!(left.grid, cells().grid, "{present:?}");
            assert_eq!(left.asked().len(), 5, "{present:?}");
        }
    }
}
