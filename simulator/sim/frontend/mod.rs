//! L7-γ typed trace frontend.
//!
//! A [`TraceFrontend<Definition>`] owns exactly one request family. Runtime
//! dispatch exists only in [`LoadedTrace`], the startup boundary that converts
//! a config string into a concrete frontend. The production tick loop accepts
//! only `TraceFrontend<TextGenerationDefinition>`, so unsupported request
//! families cannot leak into the current text-only L5 workers.

mod arrival;
mod cache;
mod cross_prefix;
mod dependency;
mod graph;
mod pinned_prefix;
mod release;
mod repeat;
mod schema;
mod server;

use std::path::PathBuf;

use anyhow::{bail, Result};

use common::{
    AcceptanceProfile, AudioTextGenerationDefinition, DecodingStrategy, ImageGenerationDefinition,
    ImageTextGenerationDefinition, ImageToVideoDefinition, OmniGenerationDefinition, Request,
    RequestDefinition, RequestId, SpeechGenerationDefinition, TextGenerationDefinition, Time,
    VideoGenerationDefinition, VideoTextGenerationDefinition,
};
use graph::{ReleaseGraph, Releases};
use release::{ReplayScheduler, SessionDependency};
use schema::TraceDefinition;

pub use arrival::{
    ReleaseMetadata, ScheduledRequest, SchedulingDeclaration, SessionReleaseMetadata,
};
pub use release::{ArrivalMode, ArrivalSchedule, CapacityLimit, IdleCaps};
pub use repeat::TraceRepeat;
pub use schema::{InputFileFormat, InputFileSchema, RequestFamily, SourceIdentities, TraceTag};
pub use server::ServerFrontEnd;

/// A trace's rows decoded on demand (the mapped trace cache).
trait LazyRows<Definition: RequestDefinition>: std::fmt::Debug {
    fn len(&self) -> usize;
    fn row(&self, index: usize) -> ScheduledRequest<Definition>;
}

impl LazyRows<TextGenerationDefinition> for cache::CachedTrace {
    fn len(&self) -> usize {
        cache::CachedTrace::len(self)
    }

    fn row(&self, index: usize) -> ScheduledRequest<TextGenerationDefinition> {
        cache::CachedTrace::row(self, index)
    }
}

/// A trace's rows: parsed in memory, or decoded from the mapped trace cache
/// row by row as replay releases them.
#[derive(Debug)]
enum Rows<Definition: RequestDefinition> {
    Parsed(std::sync::Arc<Vec<ScheduledRequest<Definition>>>),
    Cached(std::sync::Arc<dyn LazyRows<Definition>>),
}

impl<Definition: RequestDefinition> Rows<Definition> {
    fn len(&self) -> usize {
        match self {
            Self::Parsed(rows) => rows.len(),
            Self::Cached(cached) => cached.len(),
        }
    }

    /// Row `index`, borrowed when parsed.
    fn get(&self, index: usize) -> std::borrow::Cow<'_, ScheduledRequest<Definition>> {
        match self {
            Self::Parsed(rows) => std::borrow::Cow::Borrowed(&rows[index]),
            Self::Cached(cached) => std::borrow::Cow::Owned(cached.row(index)),
        }
    }

    /// The parsed rows; tests only build parsed frontends.
    #[cfg(test)]
    fn parsed(&self) -> &[ScheduledRequest<Definition>] {
        match self {
            Self::Parsed(rows) => rows,
            Self::Cached(_) => panic!("a cached trace has no parsed rows"),
        }
    }
}

/// Typed immutable requests plus a definition-blind replay scheduler.
#[derive(Debug)]
pub struct TraceFrontend<Definition: RequestDefinition = TextGenerationDefinition> {
    scheduled_requests: Rows<Definition>,
    /// The mapping behind cached rows, for the text-only checks that read
    /// records without decoding them.
    cached: Option<std::sync::Arc<cache::CachedTrace>>,
    /// Every row's release facts: owned when parsed, decoded from the mapping
    /// on each read when cached (no per-row copy).
    releases: graph::Releases,
    emitted: usize,
    completed: u64,
    replay_scheduler: ReplayScheduler,
    front_end: Option<server::FrontEndQueue>,
    /// Source-to-dense identifier mapping, kept so a run can be reported in the
    /// trace's own names rather than in this simulator's storage ordinals.
    source_identities: SourceIdentities,
}

impl<Definition: RequestDefinition> TraceFrontend<Definition> {
    pub fn source_identities(&self) -> &SourceIdentities {
        &self.source_identities
    }

    /// Every request's dense id and definition, in row order. The id's
    /// source name is [`SourceIdentities::request_source_id`].
    fn for_each_request(&self, mut visit: impl FnMut(RequestId, &Definition)) {
        for index in 0..self.scheduled_requests.len() {
            let request = self.scheduled_requests.get(index);
            visit(request.release.request_id, &request.definition);
        }
    }
}

impl TraceFrontend<TextGenerationDefinition> {
    /// Charge chat templating and tokenization after client send and before L6.
    pub fn with_server_front_end(mut self, front_end: Option<ServerFrontEnd>) -> Result<Self> {
        if let Some(spec) = front_end {
            self.replay_scheduler.check_front_end()?;
            if spec.has_cost() {
                self.front_end = Some(server::FrontEndQueue::new(spec, &self));
            }
        }
        Ok(self)
    }

    /// What a check of the whole trace reads of every text request, in row
    /// order: dense id, declared prefix, prompt and output tokens, and the
    /// length of a by-position accept-rate vector. A cached trace answers
    /// from its records without decoding whole rows.
    pub fn for_each_shape(&self, mut visit: impl FnMut(RequestId, u32, u32, u32, Option<usize>)) {
        if let Some(cached) = &self.cached {
            for index in 0..cached.len() {
                let (prefix, prompt, output, by_position) = cached.shape(index);
                visit(RequestId(index as u32), prefix, prompt, output, by_position);
            }
            return;
        }
        self.for_each_request(|id, definition| {
            let by_position = match &definition.decoding {
                DecodingStrategy::Speculative {
                    accept_rate: AcceptanceProfile::ByPosition(rates),
                } => Some(rates.len()),
                _ => None,
            };
            visit(
                id,
                definition.session.declared_prefix_tokens(),
                definition.prompt_tokens,
                definition.target_output_tokens,
                by_position,
            );
        });
    }
}

/// One row of the normalized plan, in the source's own identifiers.
///
/// This is the artifact a differential test compares against TraceLab's export.
/// It is deliberately stated in source ids and resolved causal links rather than
/// in dense storage ordinals: dense ids are this simulator's private choice,
/// while the plan is the thing both systems must agree on.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PlanRow {
    pub request_id: String,
    /// The row's session and its round in it; `None` for a row of a trace
    /// without sessions, which stands alone (and has no predecessor).
    pub session_id: Option<String>,
    pub round_idx: Option<usize>,
    pub session_arrival_time_ms: String,
    pub predecessor_request_id: Option<String>,
    pub prefix_len: u32,
    pub input_len: u32,
    pub output_len: u32,
    pub tool_wait_after_ms: String,
}

impl TraceFrontend<TextGenerationDefinition> {
    /// Project the loaded trace into its normalized plan, preserving row order.
    ///
    /// Round indices and predecessors are recovered from session membership in
    /// row order rather than read back from a column, so the plan reflects the
    /// chain this simulator will actually execute.
    pub fn plan_rows(&self) -> Vec<PlanRow> {
        let mut rounds_seen: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::new();
        let mut previous_request_by_session: std::collections::HashMap<u32, String> =
            std::collections::HashMap::new();
        let mut rows = Vec::with_capacity(self.scheduled_requests.len());
        for index in 0..self.scheduled_requests.len() {
            let request = self.scheduled_requests.get(index);
            let release = &request.release;
            let source_request_id = self.source_identities.request_source_id(release.request_id);
            let (session_id, round_idx, predecessor_request_id) = match release.session {
                Some(session) => {
                    let id = session.session_id;
                    let round = *rounds_seen
                        .entry(id)
                        .and_modify(|count| *count += 1)
                        .or_insert(0);
                    let source_session_id = self.source_identities.session_source_id(id);
                    let predecessor =
                        previous_request_by_session.insert(id, source_request_id.clone());
                    (Some(source_session_id), Some(round), predecessor)
                }
                None => (None, None, None),
            };
            rows.push(PlanRow {
                request_id: source_request_id,
                session_id,
                round_idx,
                session_arrival_time_ms: format!("{:.6}", release.trace_arrival_time_ms),
                predecessor_request_id,
                prefix_len: request.definition.session.declared_prefix_tokens(),
                input_len: request.definition.prompt_tokens,
                output_len: request.definition.target_output_tokens,
                tool_wait_after_ms: format!(
                    "{:.6}",
                    release
                        .session
                        .map(|session| session.tool_wait_after.as_ms())
                        .unwrap_or(0.0)
                ),
            });
        }
        rows
    }
}

impl TraceFrontend<TextGenerationDefinition> {
    /// Public typed loader for the production text family.
    pub fn load(
        files: &[PathBuf],
        input_file_schema: &InputFileSchema,
        arrival: ArrivalSchedule,
        capacity: CapacityLimit,
    ) -> Result<Self> {
        load_typed(
            files,
            input_file_schema,
            arrival,
            capacity,
            TraceRepeat::ONCE,
        )
    }
}

impl<Definition: RequestDefinition> TraceFrontend<Definition> {
    pub fn expected_count(&self) -> usize {
        self.scheduled_requests.len()
    }

    pub fn exhausted(&self) -> bool {
        self.emitted >= self.scheduled_requests.len()
    }

    pub fn drain_due(&mut self, now: Time, mut emit: impl FnMut(Request<Definition>)) {
        loop {
            let in_flight = self.in_flight();
            let (index, arrival_time, sent_time) = if let Some(queue) = &mut self.front_end {
                self.replay_scheduler
                    .send_to_front_end(&self.releases, in_flight, now, queue);
                let Some(event) = queue.pop_due(now) else {
                    break;
                };
                (event.index, event.done, Some(event.sent))
            } else {
                let Some((index, time)) =
                    self.replay_scheduler
                        .next_ready(&self.releases, in_flight, now)
                else {
                    break;
                };
                (index, time, None)
            };
            self.emitted += 1;
            let mut request = self.scheduled_requests.get(index).realize_at(arrival_time);
            request.core.sent_time = sent_time;
            emit(request);
        }
    }

    /// Whether a request will still arrive although none completes. Asked after
    /// [`Self::drain_due`].
    pub fn time_releases_more(&mut self) -> bool {
        self.front_end.as_ref().is_some_and(|queue| queue.len() > 0)
            || self.replay_scheduler.time_releases_more(&self.releases)
    }

    pub fn record_completion(&mut self, request: RequestId, now: Time) {
        self.completed += 1;
        let in_flight = self.in_flight();
        self.replay_scheduler
            .on_completion(&self.releases, request, now, in_flight);
    }

    pub fn in_flight(&self) -> u64 {
        self.emitted as u64 - self.completed
    }

    pub fn submitted(&self) -> u64 {
        self.emitted as u64
    }

    pub fn num_completed(&self) -> u64 {
        self.completed
    }
}

/// Startup-only dispatch. Each variant already contains a homogeneous,
/// statically typed trace; this enum never crosses into Flow or workers.
#[derive(Debug)]
pub enum LoadedTrace {
    TextGeneration(TraceFrontend<TextGenerationDefinition>),
    ImageToText(TraceFrontend<ImageTextGenerationDefinition>),
    VideoToText(TraceFrontend<VideoTextGenerationDefinition>),
    AudioToText(TraceFrontend<AudioTextGenerationDefinition>),
    TextToImage(TraceFrontend<ImageGenerationDefinition>),
    TextToVideo(TraceFrontend<VideoGenerationDefinition>),
    TextToSpeech(TraceFrontend<SpeechGenerationDefinition>),
    ImageToVideo(TraceFrontend<ImageToVideoDefinition>),
    OmniGeneration(TraceFrontend<OmniGenerationDefinition>),
}

impl LoadedTrace {
    pub fn load(
        files: &[PathBuf],
        input_file_schema: &InputFileSchema,
        arrival: ArrivalSchedule,
        capacity: CapacityLimit,
    ) -> Result<Self> {
        Self::load_repeated(
            files,
            input_file_schema,
            arrival,
            capacity,
            TraceRepeat::ONCE,
        )
    }

    /// [`Self::load`], then replay the trace per `repeat` (see [`TraceRepeat`]).
    pub fn load_repeated(
        files: &[PathBuf],
        input_file_schema: &InputFileSchema,
        arrival: ArrivalSchedule,
        capacity: CapacityLimit,
        repeat: TraceRepeat,
    ) -> Result<Self> {
        Ok(match input_file_schema.request_family() {
            RequestFamily::TextGeneration => Self::TextGeneration(load_text(
                files,
                input_file_schema,
                arrival,
                capacity,
                &cache::Policy::from_env(),
                repeat,
            )?),
            RequestFamily::ImageToText => Self::ImageToText(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::VideoToText => Self::VideoToText(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::AudioToText => Self::AudioToText(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::TextToImage => Self::TextToImage(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::TextToVideo => Self::TextToVideo(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::TextToSpeech => Self::TextToSpeech(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::ImageToVideo => Self::ImageToVideo(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
            RequestFamily::OmniGeneration => Self::OmniGeneration(load_typed(
                files,
                input_file_schema,
                arrival,
                capacity,
                repeat,
            )?),
        })
    }

    /// Narrow startup dispatch to the only request family current L5 workers
    /// implement. The returned type is the proof consumed by `run_sim`.
    pub fn into_current_text_frontend(self) -> Result<TraceFrontend> {
        Ok(match self {
            Self::TextGeneration(frontend) => frontend,
            Self::ImageToText(_) => return unsupported_family("image_to_text"),
            Self::VideoToText(_) => return unsupported_family("video_to_text"),
            Self::AudioToText(_) => return unsupported_family("audio_to_text"),
            Self::TextToImage(_) => return unsupported_family("text_to_image"),
            Self::TextToVideo(_) => return unsupported_family("text_to_video"),
            Self::TextToSpeech(_) => return unsupported_family("text_to_speech"),
            Self::ImageToVideo(_) => return unsupported_family("image_to_video"),
            Self::OmniGeneration(_) => return unsupported_family("omni_generation"),
        })
    }
}

/// The input file formats a run reads, each with its columns and the tags it
/// can add, and every tag's columns: what `simulator trace-formats` prints.
///
/// Only the formats of the family [`LoadedTrace::into_current_text_frontend`]
/// admits; which tags a format takes is req-frontend's [`InputFileSchema::new`].
pub fn trace_formats() -> serde_json::Value {
    let tags: Vec<TraceTag> = TraceTag::CHOICES
        .iter()
        .map(|name| TraceTag::parse(name).expect("every advertised tag parses"))
        .collect();
    let formats: Vec<serde_json::Value> = InputFileFormat::CHOICES
        .iter()
        .map(|name| InputFileFormat::parse(name).expect("every advertised format parses"))
        .filter(|format| format.request_family() == RequestFamily::TextGeneration)
        .map(|format| {
            let takes: Vec<&str> = tags
                .iter()
                .filter(|tag| InputFileSchema::new(format, vec![**tag]).is_ok())
                .map(|tag| tag.name())
                .collect();
            serde_json::json!({
                "name": format.name(),
                "columns": format.columns(),
                "sessions": format.has_session_topology(),
                "tags": takes,
            })
        })
        .collect();
    let tags: Vec<serde_json::Value> = tags
        .iter()
        .map(|tag| serde_json::json!({ "name": tag.name(), "columns": tag.columns() }))
        .collect();
    serde_json::json!({ "formats": formats, "tags": tags })
}

fn unsupported_family<Definition>(kind: &str) -> Result<Definition> {
    bail!(
        "input file format for {kind:?} parsed as its own request family, but current \
         deployments are text_generation-only; add the matching encoder/media \
         worker family before executing this trace"
    )
}

fn load_typed<Definition: TraceDefinition>(
    files: &[PathBuf],
    input_file_schema: &InputFileSchema,
    arrival: ArrivalSchedule,
    capacity: CapacityLimit,
    repeat: TraceRepeat,
) -> Result<TraceFrontend<Definition>> {
    let (scheduled_requests, source_identities) = parse_rows(files, input_file_schema)?;
    let (scheduled_requests, source_identities) =
        repeat::apply(repeat, scheduled_requests, source_identities)?;
    if !repeat.is_once() {
        validate_arrival_order(&scheduled_requests)?;
    }
    let graph = release_graph(&scheduled_requests, &source_identities)?;
    assemble_parsed(
        scheduled_requests,
        ReleaseGraph::owned(graph),
        source_identities,
        input_file_schema,
        arrival,
        capacity,
    )
}

/// Encode the parsed rows' release topology ([`graph`]), the `dependency`
/// tag's edges resolved: run-independent, so a cached trace stores it.
fn release_graph<Definition: RequestDefinition>(
    rows: &[ScheduledRequest<Definition>],
    identities: &SourceIdentities,
) -> Result<Vec<u8>> {
    let releases = rows
        .iter()
        .map(|request| request.release)
        .collect::<Vec<_>>();
    graph::build(
        &releases,
        identities.declared_dependencies(),
        identities.request_source_ids(),
    )
}

/// Parse and validate every row of `files`: the run-independent part of a
/// load, which the trace cache stores.
fn parse_rows<Definition: TraceDefinition>(
    files: &[PathBuf],
    input_file_schema: &InputFileSchema,
) -> Result<(Vec<ScheduledRequest<Definition>>, schema::SourceIdentities)> {
    if files.is_empty() {
        bail!("no trace files given (--trace-files)");
    }
    let mut scheduled_requests = Vec::new();
    let mut session_start_times = std::collections::HashMap::new();
    let mut source_identities = schema::SourceIdentities::default();
    for file in files {
        schema::load_file(
            file,
            input_file_schema,
            &mut session_start_times,
            &mut source_identities,
            &mut scheduled_requests,
        )?;
    }
    if scheduled_requests.is_empty() {
        bail!("trace files contained no rows");
    }
    source_identities.finish_loading()?;
    validate_arrival_order(&scheduled_requests)?;
    Ok((scheduled_requests, source_identities))
}

/// Set up replay of parsed rows over their release topology.
fn assemble_parsed<Definition: RequestDefinition>(
    rows: Vec<ScheduledRequest<Definition>>,
    graph: ReleaseGraph,
    source_identities: schema::SourceIdentities,
    input_file_schema: &InputFileSchema,
    arrival: ArrivalSchedule,
    capacity: CapacityLimit,
) -> Result<TraceFrontend<Definition>> {
    let releases = Releases::Owned(rows.iter().map(|request| request.release).collect());
    assemble(
        Rows::Parsed(rows.into()),
        None,
        releases,
        graph,
        source_identities,
        input_file_schema,
        arrival,
        capacity,
    )
}

/// Set up replay: the run-dependent part. Everything per row (`rows`,
/// `releases`, `graph`) is either the parse's own or read from the mapped
/// cache, so a cached load allocates nothing per row.
#[allow(clippy::too_many_arguments)]
fn assemble<Definition: RequestDefinition>(
    scheduled_requests: Rows<Definition>,
    cached: Option<std::sync::Arc<cache::CachedTrace>>,
    releases: Releases,
    graph: ReleaseGraph,
    source_identities: schema::SourceIdentities,
    input_file_schema: &InputFileSchema,
    arrival: ArrivalSchedule,
    capacity: CapacityLimit,
) -> Result<TraceFrontend<Definition>> {
    let replay_scheduler = ReplayScheduler::new(
        arrival,
        capacity,
        SessionDependency::of(input_file_schema),
        graph,
    )?;
    Ok(TraceFrontend {
        scheduled_requests,
        cached,
        releases,
        emitted: 0,
        completed: 0,
        replay_scheduler,
        front_end: None,
        source_identities,
    })
}

/// Write the trace cache of `files` read under `input_file_schema` (unless a
/// matching one exists and not `rebuild`); returns its path. Fails when
/// `VIBESIM_TRACE_CACHE=off` or the cache cannot be written.
pub fn build_trace_cache(
    files: &[PathBuf],
    input_file_schema: &InputFileSchema,
    rebuild: bool,
) -> Result<PathBuf> {
    let cache::Policy::On { dir, .. } = cache::Policy::from_env() else {
        bail!("the trace cache is turned off (VIBESIM_TRACE_CACHE)");
    };
    if input_file_schema.request_family() != RequestFamily::TextGeneration {
        bail!("only text-generation traces are cached");
    }
    if files.is_empty() {
        bail!("no trace files given (--trace-files)");
    }
    let key = cache::key(files, input_file_schema)?;
    let path = cache::path_for(files, &key, dir.as_deref());
    let policy = cache::Policy::On { dir, rebuild };
    load_text(
        files,
        input_file_schema,
        ArrivalSchedule::saturated(),
        CapacityLimit::parse(None)?,
        &policy,
        TraceRepeat::ONCE,
    )?;
    if !path.is_file() {
        bail!(
            "trace cache {} was not written (see the warning above)",
            path.display()
        );
    }
    Ok(path)
}

/// Delete every cache of the first trace file in the cache directory, of any
/// key (older layouts and versions included); returns what was removed.
pub fn clear_trace_cache(
    files: &[PathBuf],
    input_file_schema: &InputFileSchema,
) -> Result<Vec<PathBuf>> {
    let dir = match cache::Policy::from_env() {
        cache::Policy::On { dir, .. } => dir,
        cache::Policy::Off => None,
    };
    if files.is_empty() {
        bail!("no trace files given (--trace-files)");
    }
    let key = cache::key(files, input_file_schema)?;
    cache::clear(&cache::path_for(files, &key, dir.as_deref()))
}

/// The production text load: from the trace cache when one matches, else a
/// parse that then writes it (see [`cache`]). A repeated trace is parsed:
/// the cache maps the trace as written, and a repeat builds new rows.
fn load_text(
    files: &[PathBuf],
    input_file_schema: &InputFileSchema,
    arrival: ArrivalSchedule,
    capacity: CapacityLimit,
    policy: &cache::Policy,
    repeat: TraceRepeat,
) -> Result<TraceFrontend<TextGenerationDefinition>> {
    let cache::Policy::On { dir, rebuild } = policy else {
        return load_typed(files, input_file_schema, arrival, capacity, repeat);
    };
    if !repeat.is_once() {
        return load_typed(files, input_file_schema, arrival, capacity, repeat);
    }
    if files.is_empty() {
        bail!("no trace files given (--trace-files)");
    }
    let started = std::time::Instant::now();
    let key = cache::key(files, input_file_schema)?;
    let path = cache::path_for(files, &key, dir.as_deref());
    let opened = if *rebuild {
        Ok(None)
    } else {
        cache::CachedTrace::open(&path, &key)
    };
    match opened {
        Ok(Some(cached)) => {
            tracing::info!(
                "trace: {} rows from cache {} in {:.2}s",
                cached.len(),
                path.display(),
                started.elapsed().as_secs_f64()
            );
            let identities = schema::SourceIdentities::from_cache(std::sync::Arc::clone(&cached));
            let rows: std::sync::Arc<dyn LazyRows<TextGenerationDefinition>> = cached.clone();
            let graph = cache::CachedTrace::release_graph(&cached);
            return assemble(
                Rows::Cached(rows),
                Some(std::sync::Arc::clone(&cached)),
                Releases::Cached(cached),
                graph,
                identities,
                input_file_schema,
                arrival,
                capacity,
            );
        }
        Ok(None) => {}
        Err(error) => tracing::warn!(
            "trace cache {} unreadable, rebuilding: {error:#}",
            path.display()
        ),
    }
    let (rows, identities) = parse_rows::<TextGenerationDefinition>(files, input_file_schema)?;
    let graph = release_graph(&rows, &identities)?;
    let parsed = started.elapsed().as_secs_f64();
    match cache::write(&path, &key, &rows, &identities, &graph) {
        Ok(()) => tracing::info!(
            "trace: {} rows parsed in {parsed:.2}s, cache written to {} in {:.2}s",
            rows.len(),
            path.display(),
            started.elapsed().as_secs_f64() - parsed
        ),
        Err(error) => tracing::warn!(
            "trace: {} rows parsed in {parsed:.2}s; {error:#}",
            rows.len()
        ),
    }
    assemble_parsed(
        rows,
        ReleaseGraph::owned(graph),
        identities,
        input_file_schema,
        arrival,
        capacity,
    )
}

/// Arrival times must be non-decreasing across rows.
///
/// This is a property of the concatenated *list*, not of any one schema, so it
/// lives here rather than in [`schema`]: ids are the `RequestStore` index and
/// the order is what open-loop replay walks, whatever kind the rows are.
fn validate_arrival_order<Definition: RequestDefinition>(
    scheduled_requests: &[ScheduledRequest<Definition>],
) -> Result<()> {
    for (index, scheduled_request) in scheduled_requests.iter().enumerate() {
        if index > 0
            && scheduled_request.release.trace_arrival_time_ms
                < scheduled_requests[index - 1].release.trace_arrival_time_ms
        {
            bail!(
                "trace row {index} arrival_time={} < previous {}",
                scheduled_request.release.trace_arrival_time_ms,
                scheduled_requests[index - 1].release.trace_arrival_time_ms
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    mod server_front_end;

    use super::*;
    use common::{
        AcceptanceProfile, AudioExtent, DecodingStrategy, ImageExtent, OmniInputSegment,
        OmniOutputSpec, RequestId, SessionInput, SloContract, VideoExtent,
    };
    use std::io::Write;
    use std::path::Path;

    fn write_csv(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        path
    }

    fn write_omni_csv(
        directory: &Path,
        name: &str,
        input: &[OmniInputSegment],
        output: &[OmniOutputSpec],
    ) -> PathBuf {
        let path = directory.join(name);
        let mut writer = csv::Writer::from_path(&path).unwrap();
        writer
            .write_record(["id", "arrival_time", "input_segments", "output_segments"])
            .unwrap();
        let input_json = serde_json::to_string(input).unwrap();
        let output_json = serde_json::to_string(output).unwrap();
        writer
            .write_record(["0", "0.0", input_json.as_str(), output_json.as_str()])
            .unwrap();
        writer.flush().unwrap();
        path
    }

    /// Write the canonical TraceLab execution trace used by the v2 tests.
    ///
    /// Session `b` arrives first and has two rounds; session `a` arrives later.
    /// The identifiers are opaque strings whose lexicographic order disagrees
    /// with their arrival order, so a loader that sorted by id would be caught.
    fn write_execution_v2(dir: &std::path::Path) -> PathBuf {
        let path = dir.join("session-execution-v2.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms\n\
             session_b_round_000000,b,0,0.000000,0,512,64,100.000000\n\
             session_b_round_000001,b,1,0.000000,576,0,64,0.000000\n\
             session_a_round_000000,a,0,250.000000,0,400,48,0.000000\n",
        )
        .unwrap();
        path
    }

    fn declare_execution_v2() -> InputFileSchema {
        InputFileSchema::new(
            InputFileFormat::TextGenerationSessionExecutionV2,
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn execution_v2_maps_opaque_ids_to_dense_ids_in_row_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_execution_v2(dir.path());

        let frontend =
            TraceFrontend::load(&[path], &declare_execution_v2(), open_loop(1.0), uncapped())
                .unwrap();

        // Row order, not identifier order: `b` arrives first and gets dense 0.
        assert_eq!(
            frontend.source_identities().session_source_ids(),
            &["b".to_string(), "a".to_string()]
        );
        assert_eq!(
            frontend.source_identities().request_source_ids(),
            &[
                "session_b_round_000000".to_string(),
                "session_b_round_000001".to_string(),
                "session_a_round_000000".to_string(),
            ]
        );
    }

    /// A trace without sessions plans each row on its own: no session, no
    /// round, no predecessor.
    #[test]
    fn a_row_without_a_session_plans_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "plain.csv",
            "id,input_len,output_len,arrival_time\na,8,2,0.0\nb,16,4,5.0\n",
        );
        let plan = load_text(&[path], 1.0).unwrap().plan_rows();
        assert_eq!(plan.len(), 2);
        for row in &plan {
            assert_eq!((row.session_id.as_deref(), row.round_idx), (None, None));
            assert_eq!(row.predecessor_request_id, None);
        }
        assert_eq!((plan[1].request_id.as_str(), plan[1].input_len), ("b", 16));
    }

    #[test]
    fn execution_v2_feeds_prefix_and_fresh_input_straight_into_the_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_execution_v2(dir.path());

        let frontend =
            TraceFrontend::load(&[path], &declare_execution_v2(), open_loop(1.0), uncapped())
                .unwrap();
        let plan = frontend.plan_rows();

        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].prefix_len, 0);
        assert_eq!(plan[0].input_len, 512);
        assert_eq!(plan[0].tool_wait_after_ms, "100.000000");
        // A round that appends nothing still re-sends its whole conversation.
        assert_eq!(plan[1].prefix_len, 576);
        assert_eq!(plan[1].input_len, 0);
        assert_eq!(
            plan[1].predecessor_request_id.as_deref(),
            Some("session_b_round_000000")
        );
        assert_eq!(plan[2].session_id.as_deref(), Some("a"));
        assert_eq!(plan[2].session_arrival_time_ms, "250.000000");
        assert_eq!(plan[2].predecessor_request_id, None);
    }

    #[test]
    fn execution_v2_rejects_a_prefix_on_a_first_round() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms\n\
             session_a_round_000000,a,0,0.000000,128,512,64,0.000000\n",
        )
        .unwrap();

        let error =
            TraceFrontend::load(&[path], &declare_execution_v2(), open_loop(1.0), uncapped())
                .unwrap_err();
        let error = format!("{error:#}");

        assert!(error.contains("no previous context"), "{error}");
    }

    /// A canonical trace may carry the orthogonal tags, and they must land.
    ///
    /// The canonical format spells its own session columns, which is why it
    /// implies that tag — but a tag it knows nothing about is the file's own
    /// declaration, and a v2 path that read the column and dropped it would let
    /// a trace set service bounds that the replay client it is compared against
    /// honoured and the simulator did not.
    #[test]
    fn execution_v2_carries_the_orthogonal_tags_it_declares() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tagged.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,ttft_slo_ms,tpot_slo_ms,e2e_slo_ms,priority\n\
             session_a_round_000000,a,0,0.000000,0,512,64,0.000000,500,20,2000,3\n\
             session_a_round_000001,a,1,0.000000,576,0,64,0.000000,,,,0\n",
        )
        .unwrap();
        let declaration = InputFileSchema::new(
            InputFileFormat::TextGenerationSessionExecutionV2,
            vec![TraceTag::Slo, TraceTag::Priority],
        )
        .unwrap();

        let frontend = TraceFrontend::load(
            std::slice::from_ref(&path),
            &declaration,
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();

        let scheduled = &frontend.scheduled_requests.parsed();
        assert_eq!(scheduled[0].slo.ttft_slo, Some(Time::from_ms(500.0)));
        assert_eq!(scheduled[0].slo.tpot_slo, Some(Time::from_ms(20.0)));
        assert_eq!(scheduled[0].slo.e2e_slo, Some(Time::from_ms(2000.0)));
        assert_eq!(scheduled[0].scheduling.priority, 3);
        // Blank cells declare no metric bounds; they are not zero-valued SLOs.
        assert_eq!(scheduled[1].slo, SloContract::default());

        // And the same file without the declaration is refused rather than
        // parsed with two columns nobody reads.
        let error =
            TraceFrontend::load(&[path], &declare_execution_v2(), open_loop(1.0), uncapped())
                .unwrap_err()
                .to_string();
        assert!(error.contains("ttft_slo_ms"), "{error}");
    }

    #[test]
    fn native_traces_still_reject_a_round_index_column() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("native.csv");
        std::fs::write(
            &path,
            "id,input_len,output_len,arrival_time,round_idx\n0,4,4,0.0,0\n",
        )
        .unwrap();

        let error = load_text(&[path], 1.0).unwrap_err().to_string();

        assert!(error.contains("round_idx"), "{error}");
    }

    fn declare(kind: &str, tags: &[&str]) -> InputFileSchema {
        let input_file_format = match kind {
            "text_generation" => InputFileFormat::TextGenerationIndependent,
            "image_to_text" => InputFileFormat::ImageToTextIndependent,
            "video_to_text" => InputFileFormat::VideoToTextIndependent,
            "audio_to_text" => InputFileFormat::AudioToTextIndependent,
            "text_to_image" => InputFileFormat::TextToImageIndependent,
            "text_to_video" => InputFileFormat::TextToVideoIndependent,
            "text_to_speech" => InputFileFormat::TextToSpeechIndependent,
            "image_to_video" => InputFileFormat::ImageToVideoIndependent,
            "omni_generation" => InputFileFormat::OmniGenerationIndependent,
            other => panic!("unsupported test family {other}"),
        };
        let tags = tags
            .iter()
            .map(|tag| TraceTag::parse(tag).unwrap())
            .collect();
        InputFileSchema::new(input_file_format, tags).unwrap()
    }

    fn open_loop(rate: f64) -> ArrivalSchedule {
        ArrivalSchedule::trace_timed(rate).unwrap()
    }

    /// No cap — the shape most tests want, where only arrival paces the run.
    fn uncapped() -> CapacityLimit {
        CapacityLimit::unlimited()
    }

    fn capped(max_active_units: usize) -> CapacityLimit {
        CapacityLimit::parse(Some(max_active_units)).unwrap()
    }

    /// Load a plain text trace open-loop — the shape most tests want.
    fn load_text(paths: &[PathBuf], rate: f64) -> Result<TraceFrontend> {
        let arrival = ArrivalSchedule::trace_timed(rate)?;
        TraceFrontend::load(
            paths,
            &InputFileSchema::text_generation_independent(),
            arrival,
            uncapped(),
        )
    }

    fn drain_at(fe: &mut TraceFrontend, now_ms: f64) -> Vec<RequestId> {
        let mut ids = Vec::new();
        fe.drain_due(Time::from_ms(now_ms), |request| ids.push(request.core.id));
        ids
    }

    /// Drain returning `(id, arrival_ms)` so closed-loop tests can assert the
    /// admission-clock stamping, not just ordering.
    fn drain_pairs(fe: &mut TraceFrontend, now_ms: f64) -> Vec<(RequestId, f64)> {
        let mut out = Vec::new();
        fe.drain_due(Time::from_ms(now_ms), |request| {
            out.push((request.core.id, request.core.arrival_time.as_ms()))
        });
        out
    }

    fn drain_session_facts(
        frontend: &mut TraceFrontend,
        now_ms: f64,
    ) -> Vec<(RequestId, f64, Option<f64>)> {
        let mut released = Vec::new();
        frontend.drain_due(Time::from_ms(now_ms), |request| {
            released.push((
                request.core.id,
                request.core.arrival_time.as_ms(),
                request
                    .definition
                    .session
                    .session_start_time()
                    .map(Time::as_ms),
            ));
        });
        released
    }

    // ---- open / closed loop replay -----------------------------------------

    #[test]
    fn drains_due_in_arrival_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "t.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             1,16,4,5.0\n\
             2,4,1,5.0\n",
        );
        // rate=1 → effective arrival == CSV arrival (ms).
        let mut fe = load_text(&[path], 1.0).unwrap();
        assert_eq!(fe.expected_count(), 3);

        // At t=0 only req 0 is due; a second drain at t=0 yields nothing.
        assert_eq!(
            drain_session_facts(&mut fe, 0.0),
            vec![(RequestId(0), 0.0, None)]
        );
        assert_eq!(drain_at(&mut fe, 0.0), vec![]);

        // At t=5 both remaining drain in one call, in row order.
        assert_eq!(drain_at(&mut fe, 5.0), vec![RequestId(1), RequestId(2)]);
        assert!(fe.exhausted());
    }

    #[test]
    fn request_rate_compresses_arrivals() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "rate.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             1,8,2,10.0\n",
        );
        // rate=2 halves the rate-1 timeline: req 1 at 10.0/2 = 5.0ms.
        let mut fe = load_text(&[path], 2.0).unwrap();
        assert_eq!(drain_at(&mut fe, 4.9), vec![RequestId(0)]); // req 1 not due yet
        assert_eq!(drain_at(&mut fe, 5.0), vec![RequestId(1)]);
    }

    #[test]
    fn rejects_nonpositive_rate() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "r.csv",
            "id,input_len,output_len,arrival_time\n0,8,2,0.0\n",
        );
        assert!(load_text(&[path], 0.0).is_err());
    }

    #[test]
    fn maps_opaque_source_ids_to_dense_request_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "bad.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             5,8,2,1.0\n",
        );
        let frontend = load_text(&[path], 1.0).unwrap();
        assert_eq!(
            frontend.source_identities().request_source_ids(),
            &["0".to_string(), "5".to_string()]
        );
    }

    #[test]
    fn rejects_decreasing_arrival() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "bad2.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,5.0\n\
             1,8,2,1.0\n",
        );
        assert!(load_text(&[path], 1.0).is_err());
    }

    #[test]
    fn closed_loop_caps_in_flight_and_stamps_admission_clock() {
        let dir = tempfile::tempdir().unwrap();
        // Spread-out CSV arrival times — all IGNORED in closed-loop.
        let path = write_csv(
            dir.path(),
            "cl.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             1,8,2,100.0\n\
             2,8,2,200.0\n\
             3,8,2,300.0\n",
        );
        // cap=2: at t=10 only two admit despite all four being past their CSV
        // arrival, and both are stamped with the admission clock (10ms).
        let mut fe = TraceFrontend::load(
            &[path],
            &InputFileSchema::text_generation_independent(),
            ArrivalSchedule::saturated(),
            capped(2),
        )
        .unwrap();
        assert_eq!(
            drain_pairs(&mut fe, 10.0),
            vec![(RequestId(0), 10.0), (RequestId(1), 10.0)]
        );
        assert_eq!(fe.in_flight(), 2);
        assert_eq!(fe.submitted(), 2);

        // Full: a second drain admits nothing until a slot frees.
        assert_eq!(drain_pairs(&mut fe, 20.0), vec![]);

        // One completes → exactly one slot opens; the next admits at 30ms.
        fe.record_completion(RequestId(0), Time::from_ms(20.0));
        assert_eq!(fe.in_flight(), 1);
        assert_eq!(drain_pairs(&mut fe, 30.0), vec![(RequestId(2), 30.0)]);
        assert_eq!(fe.in_flight(), 2);

        // Complete the rest; the tail request drains and the ledger zeroes out.
        fe.record_completion(RequestId(1), Time::from_ms(35.0));
        fe.record_completion(RequestId(2), Time::from_ms(38.0));
        assert_eq!(drain_pairs(&mut fe, 40.0), vec![(RequestId(3), 40.0)]);
        assert!(fe.exhausted());
        fe.record_completion(RequestId(3), Time::from_ms(50.0));
        assert_eq!(fe.in_flight(), 0);
        assert_eq!(fe.num_completed(), 4);
    }

    #[test]
    fn rejects_zero_max_concurrency() {
        let err = CapacityLimit::parse(Some(0)).unwrap_err();
        assert!(err.to_string().contains("max_concurrency"), "{err}");
    }

    // ---- session chaining ---------------------------------------------------

    const SESSION_HEADER: &str =
        "id,input_len,output_len,arrival_time,session_id,prefix_kv,tool_wait_after_ms\n";

    /// The point of chaining: a later round waits for its predecessor, so it can
    /// be released AFTER a head that sits later in the trace — the out-of-order
    /// emission the pre-sized `RequestStore` exists for.
    #[test]
    fn session_rounds_wait_for_their_predecessor() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "chain.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,7,0,0.0\n\
                 1,8,2,0.0,9,0,0.0\n\
                 2,8,2,0.0,7,64,0.0\n"
            ),
        );
        let mut fe = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();

        // Both session heads go at t=0; row 2 is session 7's second round and
        // stays back even though its own trace arrival has passed.
        assert_eq!(drain_at(&mut fe, 0.0), vec![RequestId(0), RequestId(1)]);
        assert!(!fe.exhausted());
        assert_eq!(drain_at(&mut fe, 100.0), vec![]);

        // Session 7's first round finishes → its successor becomes releasable.
        fe.record_completion(RequestId(0), Time::from_ms(120.0));
        assert_eq!(drain_at(&mut fe, 120.0), vec![RequestId(2)]);
        assert!(fe.exhausted());
    }

    /// The successor is stamped with its release time, not its trace time: the
    /// trace's own timestamp records how fast the *recording* machine served the
    /// previous round, which is the thing being simulated.
    #[test]
    fn tool_wait_delays_the_successor_and_restamps_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "wait.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,3,0,250.0\n\
                 1,8,2,0.0,3,64,0.0\n"
            ),
        );
        let mut fe = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        assert_eq!(
            drain_session_facts(&mut fe, 0.0),
            vec![(RequestId(0), 0.0, Some(0.0))]
        );

        // Round 0 completes at 100ms, but declares a 250ms tool wait after it.
        fe.record_completion(RequestId(0), Time::from_ms(100.0));
        assert_eq!(drain_at(&mut fe, 349.0), vec![]);
        assert_eq!(
            drain_session_facts(&mut fe, 350.0),
            // Arrival is the successor's release clock; session start stays at round 0.
            vec![(RequestId(1), 350.0, Some(0.0))]
        );
    }

    /// Pacing and causality compose: the global cap still applies while each
    /// session waits for its own predecessor and tool wait. A not-yet-due
    /// successor does not prevent an independent session head from using a
    /// free closed-loop slot.
    #[test]
    fn a_session_holds_its_slot_across_tool_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "closed-chain.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,100.0,7,0,5.0\n\
                 1,8,2,200.0,9,0,0.0\n\
                 2,8,2,300.0,7,64,0.0\n\
                 3,8,2,400.0,,,\n\
                 4,8,2,500.0,9,64,0.0\n"
            ),
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            ArrivalSchedule::saturated(),
            capped(2),
        )
        .unwrap();

        // Saturated arrival ignores every trace timestamp and fills both slots.
        assert_eq!(
            drain_pairs(&mut frontend, 0.0),
            vec![(RequestId(0), 0.0), (RequestId(1), 0.0)]
        );

        // Session 7's round completes at t=10 and it enters a 5 ms tool wait.
        // It has no request in flight, but the conversation is not over, so it
        // keeps its slot: the standalone row must NOT slip in. This is the whole
        // point of counting sessions rather than requests — the measured runner
        // holds its permit for the lifetime of the session task.
        frontend.record_completion(RequestId(0), Time::from_ms(10.0));
        assert_eq!(drain_pairs(&mut frontend, 10.0), vec![]);
        assert_eq!(frontend.in_flight(), 1);

        // At t=15 the wait elapses and the same session continues, still on the
        // slot it never gave up.
        assert_eq!(drain_pairs(&mut frontend, 15.0), vec![(RequestId(2), 15.0)]);

        // Only when a whole session ends does a new unit start.
        frontend.record_completion(RequestId(2), Time::from_ms(20.0));
        assert_eq!(drain_pairs(&mut frontend, 20.0), vec![(RequestId(3), 20.0)]);

        frontend.record_completion(RequestId(1), Time::from_ms(25.0));
        assert_eq!(drain_pairs(&mut frontend, 25.0), vec![(RequestId(4), 25.0)]);
        assert!(frontend.exhausted());
    }

    /// The `dependency` tag: a spawned child session starts its wait after its
    /// spawner completes, a join round waits for its own tool wait *and* the
    /// child's last round, a cross-stream `depends_on` holds a round that is
    /// otherwise due, and the session tree (root + child) holds one capacity
    /// slot until both have finished.
    #[test]
    fn dependency_edges_spawn_join_and_hold_the_tree_slot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tree.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_r_round_000000,r,0,0.000000,0,8,2,1.000000,,,\n\
             session_r_round_000001,r,1,0.000000,10,8,2,0.000000,,,session_c_round_000001\n\
             session_c_round_000000,c,0,0.000000,0,8,2,0.000000,session_r_round_000000,4.0,\n\
             session_c_round_000001,c,1,0.000000,10,8,2,0.000000,,,\n\
             session_d_round_000000,d,0,0.000000,0,8,2,0.000000,session_r_round_000000,,\n\
             session_d_round_000001,d,1,0.000000,10,8,2,0.000000,,,session_c_round_000000\n\
             session_x_round_000000,x,0,0.000000,0,8,2,0.000000,,,\n",
        )
        .unwrap();
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare_execution_v2_with(&["dependency"]),
            ArrivalSchedule::saturated(),
            capped(1),
        )
        .unwrap();
        // Rows: r0=0 r1=1 c0=2 c1=3 d0=4 d1=5 x0=6. Only the root enters; x
        // waits for the whole tree.
        assert_eq!(drain_pairs(&mut frontend, 0.0), vec![(RequestId(0), 0.0)]);
        // r0 completes at 10: d (no wait) starts now, c after 4 ms; r1 is due
        // at 11 (tool wait 1) but joins on c1.
        frontend.record_completion(RequestId(0), Time::from_ms(10.0));
        assert_eq!(drain_pairs(&mut frontend, 10.0), vec![(RequestId(4), 10.0)]);
        // d1 waits for c0 (cross-stream depends_on), not just for d0.
        frontend.record_completion(RequestId(4), Time::from_ms(12.0));
        assert_eq!(drain_pairs(&mut frontend, 12.0), vec![]);
        assert_eq!(drain_pairs(&mut frontend, 14.0), vec![(RequestId(2), 14.0)]);
        frontend.record_completion(RequestId(2), Time::from_ms(16.0));
        assert_eq!(
            drain_pairs(&mut frontend, 16.0),
            vec![(RequestId(3), 16.0), (RequestId(5), 16.0)]
        );
        // r1 is past its tool wait but still waits for c1, the last round of c.
        frontend.record_completion(RequestId(5), Time::from_ms(17.0));
        assert_eq!(drain_pairs(&mut frontend, 17.0), vec![]);
        frontend.record_completion(RequestId(3), Time::from_ms(20.0));
        assert_eq!(drain_pairs(&mut frontend, 20.0), vec![(RequestId(1), 20.0)]);
        // The root's last round completes; c and d are done, so the tree's
        // slot frees and x enters.
        frontend.record_completion(RequestId(1), Time::from_ms(30.0));
        assert_eq!(drain_pairs(&mut frontend, 30.0), vec![(RequestId(6), 30.0)]);
        assert!(frontend.exhausted());
    }

    /// A background child (never joined) keeps its tree's slot after the root
    /// finishes: the lane recycles only when the whole tree has drained.
    #[test]
    fn a_background_child_keeps_the_tree_slot_after_the_root_ends() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("background.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_r_round_000000,r,0,0.000000,0,8,2,0.000000,,,\n\
             session_c_round_000000,c,0,0.000000,0,8,2,0.000000,session_r_round_000000,,\n\
             session_x_round_000000,x,0,0.000000,0,8,2,0.000000,,,\n",
        )
        .unwrap();
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare_execution_v2_with(&["dependency"]),
            ArrivalSchedule::saturated(),
            capped(1),
        )
        .unwrap();
        assert_eq!(drain_pairs(&mut frontend, 0.0), vec![(RequestId(0), 0.0)]);
        frontend.record_completion(RequestId(0), Time::from_ms(5.0));
        assert_eq!(drain_pairs(&mut frontend, 5.0), vec![(RequestId(1), 5.0)]);
        frontend.record_completion(RequestId(1), Time::from_ms(9.0));
        assert_eq!(drain_pairs(&mut frontend, 9.0), vec![(RequestId(2), 9.0)]);
    }

    #[test]
    fn dependency_tag_rejects_an_edge_to_an_unknown_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_r_round_000000,r,0,0.000000,0,8,2,0.000000,,,\n\
             session_r_round_000001,r,1,0.000000,10,8,2,0.000000,,,session_q_round_000000\n",
        )
        .unwrap();
        let error = TraceFrontend::load(
            &[path],
            &declare_execution_v2_with(&["dependency"]),
            ArrivalSchedule::saturated(),
            uncapped(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not a request of this trace"),
            "{error}"
        );
    }

    /// The cross-stream columns: a file without them loads as before (the
    /// canonical v2 rows), blank cells are no shared prefix, and a head
    /// naming an earlier request of another session declares that prefix and
    /// computes only the rest.
    #[test]
    fn execution_v2_cross_stream_prefix_columns() {
        let dir = tempfile::tempdir().unwrap();
        let header = "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms";
        let rows = "session_b_round_000000,b,0,0.000000,0,512,64,100.000000\n\
                    session_b_round_000001,b,1,0.000000,576,0,64,0.000000\n\
                    session_a_round_000000,a,0,250.000000,0,400,48,0.000000\n";
        let load = |name: &str, body: String| {
            let path = write_csv(dir.path(), name, &body);
            TraceFrontend::load(&[path], &declare_execution_v2(), open_loop(1.0), uncapped())
        };
        let definitions = |frontend: &TraceFrontend| -> Vec<(u32, SessionInput)> {
            frontend
                .scheduled_requests
                .parsed()
                .iter()
                .map(|r| (r.definition.prompt_tokens, r.definition.session))
                .collect()
        };
        let plain = load("plain.csv", format!("{header}\n{rows}")).unwrap();
        let blank_rows = rows.replace("\n", ",,\n");
        let blank = load(
            "blank.csv",
            format!("{header},prefix_from,prefix_from_len\n{blank_rows}"),
        )
        .unwrap();
        assert_eq!(
            definitions(&plain),
            definitions(&blank),
            "blank cells change nothing"
        );
        assert!(definitions(&plain)
            .iter()
            .all(|(_, s)| s.prefix_source().is_none()));

        let shared = format!(
            "{header},prefix_from,prefix_from_len\n\
             session_b_round_000000,b,0,0.000000,0,512,64,100.000000,,\n\
             session_b_round_000001,b,1,0.000000,576,0,64,0.000000,,\n\
             session_a_round_000000,a,0,250.000000,0,400,48,0.000000,session_b_round_000000,300\n"
        );
        let frontend = load("shared.csv", shared).unwrap();
        let defs = definitions(&frontend);
        assert_eq!(defs[..2], definitions(&plain)[..2]);
        assert_eq!(
            defs[2],
            (
                100,
                SessionInput::Session {
                    session_id: 1,
                    session_start_time: Time::from_ms(250.0),
                    declared_prefix_tokens: 300,
                    prefix_source: Some(common::PrefixSource {
                        session_id: 0,
                        own_prefix_tokens: 0,
                    }),
                }
            )
        );

        // A source later in the file (file order is not replay order): the
        // same dense ids as without the columns.
        let forward = format!(
            "{header},prefix_from,prefix_from_len\n\
             session_b_round_000000,b,0,0.000000,0,512,64,100.000000,session_a_round_000000,100\n\
             session_b_round_000001,b,1,0.000000,576,0,64,0.000000,,\n\
             session_a_round_000000,a,0,250.000000,0,400,48,0.000000,,\n"
        );
        let frontend = load("forward.csv", forward).unwrap();
        let defs = definitions(&frontend);
        assert_eq!(defs[0].0, 412);
        assert_eq!(defs[0].1.prefix_source(), Some(1));
        assert_eq!(defs[0].1.session_id(), Some(0));
        assert_eq!(defs[1..], definitions(&plain)[1..]);

        let reject = |name: &str, last: &str, needle: &str| {
            let body = format!(
                "{header},prefix_from,prefix_from_len\n\
                 session_b_round_000000,b,0,0.000000,0,512,64,100.000000,,\n{last}\n"
            );
            let error = load(name, body).unwrap_err();
            assert!(format!("{error:#}").contains(needle), "{name}: {error:#}");
        };
        reject(
            "later_round.csv",
            "session_b_round_000001,b,1,0.000000,576,0,64,0.000000,session_b_round_000000,10",
            "adds nothing to the prefix_len",
        );
        reject(
            "too_long.csv",
            "session_a_round_000000,a,0,250.000000,0,400,48,0.000000,session_b_round_000000,401",
            "exceeds the round's prompt",
        );
        reject(
            "unknown.csv",
            "session_a_round_000000,a,0,250.000000,0,400,48,0.000000,session_z_round_000000,10",
            "is not a row of this file",
        );
        reject(
            "no_source.csv",
            "session_a_round_000000,a,0,250.000000,0,400,48,0.000000,,10",
            "without a prefix_from",
        );
        // A prefix break: a later round sharing 600 of its 576 + 100 prompt
        // tokens with another session, 576 with its own previous context.
        let brk = format!(
            "{header},prefix_from,prefix_from_len\n\
             session_b_round_000000,b,0,0.000000,0,512,64,100.000000,,\n\
             session_b_round_000001,b,1,0.000000,576,100,64,0.000000,session_a_round_000000,600\n\
             session_a_round_000000,a,0,250.000000,0,700,48,0.000000,,\n"
        );
        let defs = definitions(&load("break.csv", brk).unwrap());
        assert_eq!(
            defs[1],
            (
                76,
                SessionInput::Session {
                    session_id: 0,
                    session_start_time: Time::ZERO,
                    declared_prefix_tokens: 600,
                    prefix_source: Some(common::PrefixSource {
                        session_id: 1,
                        own_prefix_tokens: 576,
                    }),
                }
            )
        );
        let one_column = format!("{header},prefix_from\n{}", rows.replace("\n", ",\n"));
        assert!(load("one_column.csv", one_column).is_err());
    }

    fn declare_execution_v2_with(tags: &[&str]) -> InputFileSchema {
        InputFileSchema::new(
            InputFileFormat::TextGenerationSessionExecutionV2,
            tags.iter()
                .map(|tag| TraceTag::parse(tag).unwrap())
                .collect(),
        )
        .unwrap()
    }

    /// The exit evidence named in the alignment plan: with a cap of two,
    /// sessions A and B hold both slots across their tool waits, and session C
    /// cannot start until one of them terminates entirely.
    #[test]
    fn a_third_session_waits_for_a_whole_session_to_terminate() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "three-sessions.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,1,0,50.0\n\
                 1,8,2,0.0,2,0,50.0\n\
                 2,8,2,0.0,3,0,0.0\n\
                 3,8,2,0.0,1,64,0.0\n\
                 4,8,2,0.0,2,64,0.0\n"
            ),
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            capped(2),
        )
        .unwrap();

        // Sessions 1 and 2 take the two slots. Session 3's head is eligible by
        // arrival — every row arrives at 0 — but there is no capacity for it.
        assert_eq!(
            drain_pairs(&mut frontend, 0.0),
            vec![(RequestId(0), 0.0), (RequestId(1), 0.0)]
        );

        // Both finish their first round and sit in a 50 ms tool wait. Nothing is
        // in flight at all, yet session 3 still cannot start.
        frontend.record_completion(RequestId(0), Time::from_ms(10.0));
        frontend.record_completion(RequestId(1), Time::from_ms(10.0));
        assert_eq!(frontend.in_flight(), 0);
        assert_eq!(drain_pairs(&mut frontend, 10.0), vec![]);

        // Their second rounds resume on the slots they held throughout.
        assert_eq!(
            drain_pairs(&mut frontend, 60.0),
            vec![(RequestId(3), 60.0), (RequestId(4), 60.0)]
        );
        assert_eq!(drain_pairs(&mut frontend, 60.0), vec![]);

        // Session 1 ends. Its slot — not merely its in-flight request — frees,
        // and session 3 finally starts.
        frontend.record_completion(RequestId(3), Time::from_ms(70.0));
        assert_eq!(drain_pairs(&mut frontend, 70.0), vec![(RequestId(2), 70.0)]);
        assert!(frontend.exhausted());
    }

    /// The combination the old single axis could not express: replay the trace's
    /// timeline *and* cap how many conversations run at once.
    #[test]
    fn trace_timed_arrival_composes_with_a_capacity_cap() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "timed-capped.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,1,0,0.0\n\
                 1,8,2,100.0,2,0,0.0\n\
                 2,8,2,200.0,3,0,0.0\n"
            ),
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            capped(1),
        )
        .unwrap();

        // Arrival still gates: session 2 has not arrived at t=0.
        assert_eq!(drain_pairs(&mut frontend, 0.0), vec![(RequestId(0), 0.0)]);
        // Capacity also gates: session 2 has arrived by t=100 but session 1 is
        // still running. It is stamped with the instant the slot opened, not its
        // trace arrival — the measured runner starts its clock at the permit.
        assert_eq!(drain_pairs(&mut frontend, 100.0), vec![]);
        frontend.record_completion(RequestId(0), Time::from_ms(150.0));
        assert_eq!(
            drain_pairs(&mut frontend, 150.0),
            vec![(RequestId(1), 150.0)]
        );
        // A head the cap never touched keeps its own arrival, so tick
        // granularity stays out of arrival times.
        frontend.record_completion(RequestId(1), Time::from_ms(160.0));
        assert_eq!(
            drain_pairs(&mut frontend, 250.0),
            vec![(RequestId(2), 200.0)]
        );
    }

    /// Catches a watchdog told that a waiting run is stalled, or the reverse: a
    /// row before its arrival and a round in its tool wait come by themselves; a
    /// row the cap holds, and a round whose predecessor runs, do not.
    #[test]
    fn only_arrivals_and_tool_waits_release_by_themselves() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "self-release.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,1,0,50.0\n\
                 1,8,2,0.0,1,0,0.0\n\
                 2,8,2,100.0,2,0,0.0\n"
            ),
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            capped(1),
        )
        .unwrap();
        drain_pairs(&mut frontend, 0.0);
        assert!(frontend.time_releases_more(), "session 2 has yet to arrive");
        drain_pairs(&mut frontend, 100.0);
        assert!(!frontend.time_releases_more(), "the cap holds session 2");
        frontend.record_completion(RequestId(0), Time::from_ms(110.0));
        drain_pairs(&mut frontend, 110.0);
        assert!(
            frontend.time_releases_more(),
            "session 1 is in its tool wait"
        );
        drain_pairs(&mut frontend, 200.0);
        assert!(!frontend.time_releases_more());
    }

    #[test]
    fn trace_timed_capacity_stamps_every_slot_opened_in_one_drain() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "timed-capped-multiple-slots.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             1,8,2,0.0\n\
             2,8,2,0.0\n\
             3,8,2,0.0\n",
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &InputFileSchema::text_generation_independent(),
            open_loop(1.0),
            capped(2),
        )
        .unwrap();

        assert_eq!(
            drain_pairs(&mut frontend, 0.0),
            vec![(RequestId(0), 0.0), (RequestId(1), 0.0)]
        );
        assert_eq!(drain_pairs(&mut frontend, 10.0), vec![]);

        frontend.record_completion(RequestId(0), Time::from_ms(20.0));
        frontend.record_completion(RequestId(1), Time::from_ms(20.0));
        assert_eq!(
            drain_pairs(&mut frontend, 20.0),
            vec![(RequestId(2), 20.0), (RequestId(3), 20.0)]
        );
    }

    /// A trace that declares sessions but whose rows all opt out is *data* with
    /// no conversations, not a misconfiguration: every row is a head, so
    /// chaining degenerates to open-loop replay exactly.
    #[test]
    fn chained_dependency_with_no_session_rows_matches_open_loop() {
        let dir = tempfile::tempdir().unwrap();
        let chained = write_csv(
            dir.path(),
            "a.csv",
            &format!(
                "{SESSION_HEADER}\
                 0,8,2,0.0,,,\n\
                 1,16,4,5.0,,,\n\
                 2,4,1,5.0,,,\n"
            ),
        );
        let open = write_csv(
            dir.path(),
            "b.csv",
            "id,input_len,output_len,arrival_time\n\
             0,8,2,0.0\n\
             1,16,4,5.0\n\
             2,4,1,5.0\n",
        );

        let mut chained = TraceFrontend::load(
            &[chained],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        let mut open = load_text(&[open], 1.0).unwrap();
        for now in [0.0, 5.0] {
            assert_eq!(drain_at(&mut chained, now), drain_at(&mut open, now));
        }
        assert!(chained.exhausted() && open.exhausted());
    }

    /// The trace decides: rounds chain exactly when it declares sessions.
    #[test]
    fn a_trace_chains_its_rounds_exactly_when_it_has_sessions() {
        let independent = InputFileSchema::text_generation_independent();
        let tagged = InputFileSchema::new(
            InputFileFormat::TextGenerationIndependent,
            vec![TraceTag::Session],
        )
        .unwrap();
        let rounds =
            InputFileSchema::new(InputFileFormat::TextGenerationSessionExecutionV2, vec![])
                .unwrap();
        assert_eq!(
            SessionDependency::of(&independent),
            SessionDependency::Independent
        );
        assert_eq!(SessionDependency::of(&tagged), SessionDependency::Chained);
        assert_eq!(SessionDependency::of(&rounds), SessionDependency::Chained);
    }

    // ---- declared replay axes ----------------------------------------------

    /// The retired names must not silently mean something new: `open_loop`
    /// forbade a cap and `closed_loop` discarded the timeline, so mapping them
    /// onto the new axes by guesswork would change a run's meaning without
    /// changing its config.
    #[test]
    fn retired_pacing_names_are_rejected_with_their_replacement() {
        for retired in ["open_loop", "closed_loop"] {
            let err = ArrivalSchedule::parse(retired, 1.0)
                .unwrap_err()
                .to_string();
            assert!(err.contains("arrival_mode"), "{err}");
            assert!(err.contains("separate axes"), "{err}");
        }
    }

    #[test]
    fn every_advertised_replay_axis_value_parses() {
        for name in ArrivalSchedule::CONFIG_CHOICES {
            ArrivalSchedule::parse(name, 1.0).unwrap();
        }
        // A cap is optional under either arrival mode, and composes with both.
        assert_eq!(
            CapacityLimit::parse(None).unwrap(),
            CapacityLimit::unlimited()
        );
        assert!(CapacityLimit::parse(Some(4)).is_ok());
        assert!(ArrivalSchedule::parse("teleport", 1.0).is_err());
        assert!(ArrivalSchedule::parse("session_chain", 1.0).is_err());
    }

    // ---- declared schema ----------------------------------------------------

    /// The four-column header under a plain text declaration parses to a tagless
    /// text arrival — the baseline every other case builds on.
    #[test]
    fn text_declaration_yields_a_tagless_text_arrival() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "legacy.csv",
            "id,input_len,output_len,arrival_time\n0,8,2,0.0\n",
        );
        let fe = load_text(&[path], 1.0).unwrap();
        let scheduled_request = &fe.scheduled_requests.parsed()[0];
        assert_eq!(scheduled_request.release.request_id, RequestId(0));
        assert_eq!(scheduled_request.definition.prompt_tokens, 8);
        assert_eq!(scheduled_request.definition.target_output_tokens, 2);
        assert_eq!(
            scheduled_request.definition.session,
            SessionInput::Standalone
        );
        assert_eq!(
            scheduled_request.definition.decoding,
            DecodingStrategy::Standard
        );
        assert_eq!(
            scheduled_request.scheduling,
            SchedulingDeclaration::default()
        );
        assert_eq!(scheduled_request.slo, SloContract::default());
    }

    /// Tags are declared as a set and stack: three disciplines, one file.
    #[test]
    fn declared_tags_stack_independently() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "stacked.csv",
            "id,input_len,output_len,arrival_time,session_id,prefix_kv,tool_wait_after_ms,\
             ttft_slo_ms,tpot_slo_ms,e2e_slo_ms,priority,accept_rate\n\
             0,8,2,4.0,7,512,250.0,300.0,25.0,1200.0,3,0.75\n",
        );
        let fe = TraceFrontend::load(
            &[path],
            &declare(
                "text_generation",
                &["session", "slo", "priority", "speculative"],
            ),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        let scheduled_request = &fe.scheduled_requests.parsed()[0];
        assert_eq!(
            scheduled_request.release.session,
            Some(SessionReleaseMetadata {
                session_id: 0,
                tool_wait_after: Time::from_ms(250.0),
            })
        );
        assert_eq!(
            scheduled_request.definition.session,
            SessionInput::Session {
                session_id: 0,
                session_start_time: Time::from_ms(4.0),
                declared_prefix_tokens: 512,
                prefix_source: None,
            }
        );
        assert_eq!(
            scheduled_request.scheduling,
            SchedulingDeclaration { priority: 3 }
        );
        assert_eq!(
            scheduled_request.slo,
            SloContract {
                ttft_slo: Some(Time::from_ms(300.0)),
                tpot_slo: Some(Time::from_ms(25.0)),
                e2e_slo: Some(Time::from_ms(1200.0)),
            }
        );
        assert_eq!(
            scheduled_request.definition.decoding,
            DecodingStrategy::Speculative {
                accept_rate: AcceptanceProfile::Uniform(0.75)
            }
        );
        let realized_request = scheduled_request.realize_at(Time::from_ms(10.0));
        assert_eq!(realized_request.core.slo, scheduled_request.slo);
        assert_eq!(
            realized_request.definition.session.session_start_time(),
            Some(Time::from_ms(4.0)),
            "replay release time must not rewrite the trace-declared session start"
        );
    }

    // ---- optional pinned prefix ---------------------------------------------

    /// `prefix_len` pins a resident prefix in front of the fresh `input_len`;
    /// zero or blank leaves the request exactly as the four-column file would.
    #[test]
    fn prefix_len_column_pins_a_prefix_and_zero_or_blank_is_standalone() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "pinned.csv",
            "id,input_len,output_len,arrival_time,prefix_len
             a,4096,1,0.0,32768
             b,4096,1,0.0,0
             c,4096,1,0.0,
",
        );
        let fe = load_text(&[path], 1.0).unwrap();
        let sessions: Vec<_> = fe
            .scheduled_requests
            .parsed()
            .iter()
            .map(|scheduled| {
                assert_eq!(scheduled.definition.prompt_tokens, 4096);
                scheduled.definition.session
            })
            .collect();
        assert_eq!(
            sessions,
            [
                SessionInput::PinnedPrefix {
                    prefix_tokens: 32768
                },
                SessionInput::Standalone,
                SessionInput::Standalone,
            ]
        );
        assert_eq!(fe.scheduled_requests.parsed()[0].release.session, None);
        assert_eq!(
            fe.plan_rows()
                .iter()
                .map(|row| row.prefix_len)
                .collect::<Vec<_>>(),
            [32768, 0, 0]
        );
    }

    /// The column can sit anywhere and combines with declared tags; every other
    /// header rule (undeclared or missing columns) still applies.
    #[test]
    fn prefix_len_column_keeps_the_declared_header_contract() {
        let dir = tempfile::tempdir().unwrap();
        let tagged = write_csv(
            dir.path(),
            "tagged.csv",
            "prefix_len,id,input_len,output_len,arrival_time,priority
             16,0,8,2,0.0,3
",
        );
        let fe = TraceFrontend::load(
            &[tagged],
            &declare("text_generation", &["priority"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        assert_eq!(
            fe.scheduled_requests.parsed()[0].definition.session,
            SessionInput::PinnedPrefix { prefix_tokens: 16 }
        );
        assert_eq!(
            fe.scheduled_requests.parsed()[0].scheduling,
            SchedulingDeclaration { priority: 3 }
        );

        let undeclared = write_csv(
            dir.path(),
            "undeclared.csv",
            "id,input_len,output_len,arrival_time,prefix_len,priority
0,8,2,0.0,16,3
",
        );
        let error = load_text(&[undeclared], 1.0).unwrap_err().to_string();
        assert!(error.contains("priority"), "{error}");

        let missing = write_csv(
            dir.path(),
            "missing.csv",
            "id,input_len,arrival_time,prefix_len
0,8,0.0,16
",
        );
        let error = load_text(&[missing], 1.0).unwrap_err().to_string();
        assert!(error.contains("output_len"), "{error}");
    }

    #[test]
    fn prefix_len_column_rejects_bad_values_and_session_rows() {
        let dir = tempfile::tempdir().unwrap();
        for (name, body, expected) in [
            (
                "negative.csv",
                "id,input_len,output_len,arrival_time,prefix_len
0,8,2,0.0,-1
",
                "line 2: prefix_len",
            ),
            (
                "zero_input.csv",
                "id,input_len,output_len,arrival_time,prefix_len
0,0,2,0.0,16
",
                "input_len must be greater than zero",
            ),
            (
                "overflow.csv",
                "id,input_len,output_len,arrival_time,prefix_len
0,8,2,0.0,4294967295
",
                "exceeds the u32",
            ),
        ] {
            let path = write_csv(dir.path(), name, body);
            let error = format!("{:#}", load_text(&[path], 1.0).unwrap_err());
            assert!(error.contains(expected), "{name}: {error}");
        }

        let session = write_csv(
            dir.path(),
            "session.csv",
            "id,input_len,output_len,arrival_time,session_id,prefix_kv,tool_wait_after_ms,prefix_len
             0,8,2,0.0,s,0,0,16
",
        );
        let error = TraceFrontend::load(
            &[session],
            &declare("text_generation", &["session"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("prefix_kv"), "{error}");
    }

    #[test]
    fn startup_narrowing_rejects_non_text_families() {
        let dir = tempfile::tempdir().unwrap();
        let image_path = write_csv(
            dir.path(),
            "image.csv",
            "id,input_len,output_len,arrival_time,encoded_tokens,media_width,media_height\n\
             0,8,2,0.0,256,512,512\n",
        );
        let loaded = LoadedTrace::load(
            &[image_path],
            &declare("image_to_text", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        assert!(loaded
            .into_current_text_frontend()
            .unwrap_err()
            .to_string()
            .contains("text_generation-only"));
    }

    /// A declared tag is still per-row optional: a blank `session_id` means this
    /// one request belongs to no conversation, and blank SLO cells mean that
    /// request declares no metric-specific service bound.
    #[test]
    fn blank_cell_opts_one_row_out_of_a_declared_tag() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "sparse.csv",
            "id,input_len,output_len,arrival_time,session_id,prefix_kv,tool_wait_after_ms,\
             ttft_slo_ms,tpot_slo_ms,e2e_slo_ms,priority\n\
             0,8,2,0.0,,,,,,,\n\
             1,8,2,1.0,4,64,0.0,,,900.0,1\n",
        );
        let fe = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["session", "slo", "priority"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap();
        assert!(fe.scheduled_requests.parsed()[0].release.session.is_none());
        assert_eq!(
            fe.scheduled_requests.parsed()[0].slo,
            SloContract::default()
        );
        assert_eq!(fe.scheduled_requests.parsed()[0].scheduling.priority, 0);
        assert_eq!(
            fe.scheduled_requests.parsed()[1]
                .release
                .session
                .unwrap()
                .session_id,
            0
        );
    }

    #[test]
    fn metric_specific_slo_must_be_positive_when_declared() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "invalid-slo.csv",
            "id,input_len,output_len,arrival_time,ttft_slo_ms,tpot_slo_ms,e2e_slo_ms\n\
             0,8,2,0.0,0,,\n",
        );

        let error = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["slo"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("ttft_slo_ms"), "{error}");
        assert!(error.contains("greater than zero"), "{error}");
    }

    /// Encoded media stays explicit in its typed definition instead of being
    /// collapsed into a plain-text prompt.
    #[test]
    fn image_to_text_keeps_encoded_tokens_explicit() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "vlm.csv",
            "id,input_len,output_len,arrival_time,media_width,media_height,encoded_tokens\n\
             0,40,16,0.0,1024,1024,1024\n\
             1,40,16,1.0,512,512,256\n",
        );
        let LoadedTrace::ImageToText(mut frontend) = LoadedTrace::load(
            &[path],
            &declare("image_to_text", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap() else {
            panic!("expected image-to-text frontend");
        };
        assert_eq!(
            frontend.scheduled_requests.parsed()[0].definition.extent,
            ImageExtent {
                width: 1024,
                height: 1024,
            }
        );
        let mut prompt_parts = Vec::new();
        frontend.drain_due(Time::from_ms(1.0), |request| {
            prompt_parts.push((
                request.definition.text_prompt_tokens,
                request.definition.encoded_input_tokens,
            ));
        });
        assert_eq!(prompt_parts, vec![(40, 1024), (40, 256)]);
    }

    /// Speech-to-text: same direction, a different extent, chosen by the
    /// declaration alone.
    #[test]
    fn audio_to_text_resolves_duration_and_rate_to_samples() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "asr.csv",
            "id,input_len,output_len,arrival_time,media_duration_s,media_sample_rate_hz,\
             encoded_tokens\n\
             0,8,32,0.0,12.5,16000,625\n",
        );
        let LoadedTrace::AudioToText(frontend) = LoadedTrace::load(
            &[path],
            &declare("audio_to_text", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap() else {
            panic!("expected audio-to-text frontend");
        };
        assert_eq!(
            frontend.scheduled_requests.parsed()[0].definition.extent,
            AudioExtent { samples: 200_000 }
        );
        assert_eq!(
            frontend.scheduled_requests.parsed()[0]
                .definition
                .encoded_input_tokens,
            625
        );
    }

    /// Generated media carries a step count instead of a token count, and its
    /// duration × fps resolves to the frame count temporal attention scales on.
    /// Nothing of it leaks into the prompt.
    #[test]
    fn text_to_video_resolves_frames_and_stays_out_of_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "t2v.csv",
            "id,input_len,arrival_time,media_width,media_height,media_duration_s,\
             media_fps,denoise_steps\n\
             0,64,0.0,1280,720,5.0,24,50\n",
        );
        let LoadedTrace::TextToVideo(mut frontend) = LoadedTrace::load(
            &[path],
            &declare("text_to_video", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap() else {
            panic!("expected text-to-video frontend");
        };
        assert_eq!(
            frontend.scheduled_requests.parsed()[0].definition.extent,
            VideoExtent {
                width: 1280,
                height: 720,
                frames: 120,
            }
        );
        let mut generated_requests = Vec::new();
        frontend.drain_due(Time::from_ms(0.0), |request| {
            generated_requests.push((
                request.definition.text_prompt_tokens,
                request.definition.target_generation_steps,
            ));
        });
        assert_eq!(generated_requests, vec![(64, 50)]);
    }

    /// Image-to-video keeps the encoded image on the input side and the
    /// diffusion work/shape on the output side of one concrete family.
    #[test]
    fn image_to_video_parses_both_directional_extents() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_csv(
            directory.path(),
            "i2v.csv",
            "id,input_len,arrival_time,denoise_steps,encoded_tokens,input_media_width,\
             input_media_height,media_width,media_height,media_duration_s,media_fps\n\
             0,32,0.0,48,256,1024,768,1280,720,5.0,24\n",
        );
        let LoadedTrace::ImageToVideo(frontend) = LoadedTrace::load(
            &[path],
            &declare("image_to_video", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap() else {
            panic!("expected image-to-video frontend");
        };
        let definition = &frontend.scheduled_requests.parsed()[0].definition;
        assert_eq!(
            definition.input_extent,
            ImageExtent {
                width: 1024,
                height: 768,
            }
        );
        assert_eq!(definition.encoded_input_tokens, 256);
        assert_eq!(
            definition.output_extent,
            VideoExtent {
                width: 1280,
                height: 720,
                frames: 120,
            }
        );
        assert_eq!(definition.target_generation_steps, 48);
    }

    /// One omni request may repeat and mix modalities on both sides. The
    /// concrete segment vectors preserve that ordered model contract.
    #[test]
    fn omni_generation_parses_mixed_input_and_output_segments() {
        let directory = tempfile::tempdir().unwrap();
        let input = vec![
            OmniInputSegment::Text { tokens: 12 },
            OmniInputSegment::Image {
                extent: ImageExtent {
                    width: 640,
                    height: 480,
                },
                encoded_tokens: 256,
            },
            OmniInputSegment::Audio {
                extent: AudioExtent { samples: 16_000 },
                encoded_tokens: 50,
            },
            OmniInputSegment::Video {
                extent: VideoExtent {
                    width: 320,
                    height: 180,
                    frames: 24,
                },
                encoded_tokens: 128,
            },
        ];
        let output = vec![
            OmniOutputSpec::Text { target_tokens: 8 },
            OmniOutputSpec::Image {
                extent: ImageExtent {
                    width: 512,
                    height: 512,
                },
                target_tokens: 64,
            },
            OmniOutputSpec::Audio {
                extent: AudioExtent { samples: 24_000 },
                target_tokens: 75,
            },
            OmniOutputSpec::Video {
                extent: VideoExtent {
                    width: 640,
                    height: 360,
                    frames: 48,
                },
                target_tokens: 96,
            },
        ];
        let path = write_omni_csv(directory.path(), "omni.csv", &input, &output);

        let LoadedTrace::OmniGeneration(frontend) = LoadedTrace::load(
            &[path],
            &declare("omni_generation", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap() else {
            panic!("expected omni-generation frontend");
        };
        let definition = &frontend.scheduled_requests.parsed()[0].definition;
        assert_eq!(definition.input, input);
        assert_eq!(definition.output, output);
        assert_eq!(
            definition.initial_progress().output_tokens_emitted,
            vec![0, 0, 0, 0]
        );
    }

    #[test]
    fn omni_generation_rejects_empty_segment_plans() {
        let directory = tempfile::tempdir().unwrap();
        let output = vec![OmniOutputSpec::Text { target_tokens: 1 }];
        let path = write_omni_csv(directory.path(), "empty-input.csv", &[], &output);
        let error = LoadedTrace::load(
            &[path],
            &declare("omni_generation", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("input_segments"));
    }

    /// Multiple files concatenate — all under the one declaration the run made.
    #[test]
    fn files_concatenate_under_one_declaration() {
        let dir = tempfile::tempdir().unwrap();
        let first = write_csv(
            dir.path(),
            "a.csv",
            "id,input_len,output_len,arrival_time\n0,8,2,0.0\n",
        );
        let second = write_csv(
            dir.path(),
            "b.csv",
            "id,input_len,output_len,arrival_time\n1,64,1,1.0\n",
        );
        let fe = load_text(&[first, second], 1.0).unwrap();
        assert_eq!(fe.expected_count(), 2);
        assert_eq!(
            fe.scheduled_requests.parsed()[1].definition.prompt_tokens,
            64
        );
    }

    // ---- header verification (hard fail) ------------------------------------

    /// A file that carries more than the run declared is an error, not a file
    /// with spare columns: far more often a stale trace or a typo'd declaration.
    #[test]
    fn rejects_column_the_declaration_does_not_cover() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "extra.csv",
            "id,input_len,output_len,arrival_time,session_id,prefix_kv,tool_wait_after_ms\n\
             0,8,2,0.0,1,0,0.0\n",
        );
        // Session columns present but the run declared no session tag.
        let err = load_text(&[path], 1.0).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unexpected"), "{message}");
        assert!(message.contains("session_id"), "{message}");
    }

    /// The mirror case: the run declares a discipline the file cannot feed.
    #[test]
    fn rejects_declared_tag_with_no_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "missing.csv",
            "id,input_len,output_len,arrival_time\n0,8,2,0.0\n",
        );
        let err = TraceFrontend::load(
            &[path],
            &declare("text_generation", &["slo"]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("missing"), "{message}");
        assert!(message.contains("ttft_slo_ms"), "{message}");
    }

    /// Declaring the wrong media kind fails on the columns, so a video trace can
    /// never be silently read as stills.
    #[test]
    fn rejects_wrong_media_kind() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "clip.csv",
            "id,input_len,output_len,arrival_time,media_width,media_height,media_duration_s,\
             media_fps,denoise_steps\n\
             0,64,1,0.0,1280,720,5.0,24,50\n",
        );
        let err = LoadedTrace::load(
            &[path],
            &declare("text_to_image", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unexpected"), "{message}");
        assert!(message.contains("media_fps"), "{message}");
    }

    #[test]
    fn rejects_multi_round() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "mr.csv",
            "id,input_len,output_len,arrival_time,round_idx,tool_wait_after_ms,prefix_len\n\
             0,100,20,0.0,0,0.0,0\n",
        );
        let err = load_text(&[path], 1.0).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unexpected"), "{message}");
        assert!(message.contains("round_idx"), "{message}");
    }

    /// A clip must have at least one frame; `duration × fps` rounding to zero is
    /// a malformed row, not an empty job.
    #[test]
    fn rejects_media_resolving_to_zero_units() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "empty_clip.csv",
            "id,input_len,arrival_time,media_width,media_height,media_duration_s,\
             media_fps,denoise_steps\n\
             0,64,0.0,1280,720,0.0,24,50\n",
        );
        let err = LoadedTrace::load(
            &[path],
            &declare("text_to_video", &[]),
            open_loop(1.0),
            uncapped(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("greater than zero"));
    }

    // ---- declaration parsing ------------------------------------------------

    #[test]
    fn trace_formats_lists_the_text_formats_with_their_columns_and_tags() {
        let described = trace_formats();
        let formats = described["formats"].as_array().unwrap();
        let names: Vec<&str> = formats
            .iter()
            .map(|f| f["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "text-generation-independent",
                "text-generation-session-execution-v2"
            ]
        );
        assert_eq!(
            formats[0]["columns"],
            serde_json::json!(["id", "arrival_time", "input_len", "output_len"])
        );
        // A session-execution file declares its own sessions: no `session` tag.
        assert_eq!(
            formats[1]["tags"],
            serde_json::json!(["slo", "priority", "speculative", "dependency"])
        );
        let speculative = described["tags"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tag| tag["name"] == "speculative")
            .unwrap();
        assert_eq!(speculative["columns"], serde_json::json!(["accept_rate"]));
    }

    #[test]
    fn rejects_unknown_declaration_names() {
        assert!(InputFileFormat::parse("hologram-output").is_err());
        assert!(TraceTag::parse("vibes").is_err());
    }

    #[test]
    fn rejects_repeated_tag() {
        let tags = vec![TraceTag::Session, TraceTag::Session];
        let err =
            InputFileSchema::new(InputFileFormat::TextGenerationIndependent, tags).unwrap_err();
        assert!(err.to_string().contains("more than once"));
    }

    /// Every advertised choice must actually parse — the launcher hands these
    /// exact strings to config validation.
    #[test]
    fn every_advertised_choice_parses() {
        for input_file_format in InputFileFormat::CHOICES {
            InputFileFormat::parse(input_file_format).unwrap();
        }
        for tag in TraceTag::CHOICES {
            TraceTag::parse(tag).unwrap();
        }
    }

    /// Run a frontend closed-loop on a 1 ms grid up to `until_ms`, every
    /// request completing `service_ms` after its release; returns each release
    /// as `(id, release ms)`.
    fn replay(
        frontend: &mut TraceFrontend,
        service_ms: u64,
        until_ms: u64,
    ) -> Vec<(RequestId, f64)> {
        let mut log = Vec::new();
        let mut running: Vec<(u64, RequestId)> = Vec::new();
        for t in 0..=until_ms {
            running.sort();
            while running.first().is_some_and(|&(done, _)| done == t) {
                let (_, id) = running.remove(0);
                frontend.record_completion(id, Time::from_ms(t as f64));
            }
            for (id, at) in drain_pairs(frontend, t as f64) {
                log.push((id, at));
                running.push((t + service_ms, id));
            }
        }
        log
    }

    fn with_caps(tree: Option<Time>, system: Option<Time>) -> ArrivalSchedule {
        ArrivalSchedule::saturated().with_idle_caps(IdleCaps { tree, system })
    }

    /// AIPerf's tree idle cap: a tree with nothing in flight idles at most the
    /// cap, but a long wait taken while another session of the same tree is
    /// still running is replayed as recorded.
    #[test]
    fn the_tree_idle_cap_shortens_only_waits_the_whole_tree_spends_idle() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "idle.csv",
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_r_round_000000,r,0,0.000000,0,8,2,1000.000000,,,\n\
             session_r_round_000001,r,1,0.000000,10,8,2,1000.000000,,,\n\
             session_r_round_000002,r,2,0.000000,10,8,2,0.000000,,,\n\
             session_c_round_000000,c,0,0.000000,0,8,2,0.000000,session_r_round_000001,0.0,\n",
        );
        let mut frontend = TraceFrontend::load(
            &[path],
            &declare_execution_v2_with(&["dependency"]),
            with_caps(Some(Time::from_ms(5.0)), None),
            uncapped(),
        )
        .unwrap();
        // Rows: r0=0 r1=1 r2=2 c0=3.
        assert_eq!(drain_pairs(&mut frontend, 0.0), vec![(RequestId(0), 0.0)]);
        // r0 done at 10; the tree is idle, so r1 (1000 ms wait) fires at 15.
        frontend.record_completion(RequestId(0), Time::from_ms(10.0));
        assert_eq!(drain_pairs(&mut frontend, 14.0), vec![]);
        assert_eq!(drain_pairs(&mut frontend, 15.0), vec![(RequestId(1), 15.0)]);
        // r1 done at 20 spawns c (no wait); r2's 1000 ms wait runs while c is
        // in flight, so it is not capped.
        frontend.record_completion(RequestId(1), Time::from_ms(20.0));
        assert_eq!(drain_pairs(&mut frontend, 20.0), vec![(RequestId(3), 20.0)]);
        // c finishes at 600: now the tree is idle with r2 due at 1020, so it
        // moves to 605.
        frontend.record_completion(RequestId(3), Time::from_ms(600.0));
        assert_eq!(drain_pairs(&mut frontend, 604.0), vec![]);
        assert_eq!(
            drain_pairs(&mut frontend, 605.0),
            vec![(RequestId(2), 605.0)]
        );
    }

    /// AIPerf's system idle cap moves every pending wait only when nothing at
    /// all is in flight; without caps the same trace replays recorded waits.
    #[test]
    fn the_system_idle_cap_applies_only_when_nothing_is_in_flight() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "system.csv",
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_a_round_000000,a,0,0.000000,0,8,2,100.000000,,,\n\
             session_a_round_000001,a,1,0.000000,10,8,2,0.000000,,,\n\
             session_b_round_000000,b,0,0.000000,0,8,2,200.000000,,,\n\
             session_b_round_000001,b,1,0.000000,10,8,2,0.000000,,,\n",
        );
        let load = |system: Option<Time>| {
            TraceFrontend::load(
                std::slice::from_ref(&path),
                &declare_execution_v2_with(&["dependency"]),
                with_caps(None, system),
                uncapped(),
            )
            .unwrap()
        };
        let run = |mut frontend: TraceFrontend| {
            assert_eq!(
                drain_pairs(&mut frontend, 0.0),
                vec![(RequestId(0), 0.0), (RequestId(2), 0.0)]
            );
            // a idles from 10 while b is still in flight: no shift yet.
            frontend.record_completion(RequestId(0), Time::from_ms(10.0));
            assert_eq!(drain_pairs(&mut frontend, 20.0), vec![]);
            // b done at 20: nothing in flight; a1 due 110, b1 due 220.
            frontend.record_completion(RequestId(2), Time::from_ms(20.0));
            let mut released = Vec::new();
            for t in (20..=230).map(f64::from) {
                released.extend(drain_pairs(&mut frontend, t));
            }
            released
        };
        // Uncapped: recorded waits.
        assert_eq!(
            run(load(None)),
            vec![(RequestId(1), 110.0), (RequestId(3), 220.0)]
        );
        // System cap 3 ms: earliest (110) moves to 23, the rest by the same 87.
        let released = run(load(Some(Time::from_ms(3.0))));
        assert_eq!(released[0], (RequestId(1), 23.0));
        // a1 is in flight from 23, so b1 keeps its shifted due of 133.
        assert_eq!(released[1], (RequestId(3), 133.0));
    }

    /// Without the `dependency` tag each session is its own tree, so the tree
    /// cap clips each tool wait at the cap: the run equals one of the same
    /// trace with every wait pre-clipped, with or without a system cap.
    #[test]
    fn an_untagged_session_is_its_own_tree_so_the_tree_cap_clips_each_wait() {
        let dir = tempfile::tempdir().unwrap();
        let header = "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms";
        let trace = |waits: [f64; 5]| {
            format!(
                "{header}\n\
                 session_a_round_000000,a,0,0.000000,0,8,2,{}\n\
                 session_a_round_000001,a,1,0.000000,10,8,2,{}\n\
                 session_a_round_000002,a,2,0.000000,20,8,2,0.000000\n\
                 session_b_round_000000,b,0,0.000000,0,8,2,{}\n\
                 session_b_round_000001,b,1,0.000000,10,8,2,0.000000\n\
                 session_c_round_000000,c,0,0.000000,0,8,2,{}\n\
                 session_c_round_000001,c,1,0.000000,10,8,2,{}\n",
                waits[0], waits[1], waits[2], waits[3], waits[4]
            )
        };
        let raw = write_csv(
            dir.path(),
            "raw.csv",
            &trace([1000.0, 3.0, 2000.0, 4.0, 0.0]),
        );
        let clipped = write_csv(dir.path(), "clipped.csv", &trace([5.0, 3.0, 5.0, 4.0, 0.0]));
        for system in [None, Some(Time::from_ms(7.0))] {
            let load = |path: &PathBuf, tree: Option<Time>| {
                TraceFrontend::load(
                    std::slice::from_ref(path),
                    &declare_execution_v2(),
                    with_caps(tree, system),
                    capped(2),
                )
                .unwrap()
            };
            let capped_run = replay(&mut load(&raw, Some(Time::from_ms(5.0))), 2, 100);
            let clipped_run = replay(&mut load(&clipped, None), 2, 100);
            assert_eq!(capped_run.len(), 7, "{capped_run:?}");
            assert_eq!(capped_run, clipped_run, "system cap {system:?}");
            assert_ne!(replay(&mut load(&raw, None), 2, 100), clipped_run);
        }
    }

    /// The idle caps act on the waits between chained rounds; a trace without
    /// sessions has none, so a cap there is an error instead of a no-op.
    #[test]
    fn idle_caps_on_a_trace_without_sessions_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "plain.csv",
            "id,input_len,output_len,arrival_time\n0,4,4,0.0\n",
        );
        for (tree, system) in [
            (Some(Time::from_s(300.0)), None),
            (None, Some(Time::from_s(10.0))),
        ] {
            let error = TraceFrontend::load(
                std::slice::from_ref(&path),
                &InputFileSchema::text_generation_independent(),
                with_caps(tree, system),
                uncapped(),
            )
            .unwrap_err();
            assert!(error.to_string().contains("no sessions"), "{error}");
        }
        assert!(IdleCaps::from_seconds(Some(-1.0), None).is_err());
        assert!(IdleCaps::from_seconds(None, Some(f64::NAN)).is_err());
        assert!(IdleCaps::from_seconds(Some(f64::INFINITY), None).is_err());
        assert_eq!(
            IdleCaps::from_seconds(Some(300.0), None).unwrap().tree,
            Some(Time::from_ms(300_000.0))
        );
        assert_eq!(
            IdleCaps::from_seconds(None, None).unwrap(),
            IdleCaps::default()
        );
    }

    const DEPENDENCY_HEADER: &str = "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on,prefix_from,prefix_from_len";

    /// A tree `r` (root r with a spawned child c that r's second round joins,
    /// c reading r0's context as a cross-stream prefix) and a lone session x,
    /// each row's ids suffixed with `suffix`, arrivals shifted by `shift`.
    fn dependency_rows(suffix: &str, shift: f64) -> String {
        let at = |ms: f64| format!("{:.6}", ms + shift);
        format!(
            "session_r{suffix}_round_000000,r{suffix},0,{},0,8,2,10.000000,,,,,\n\
             session_r{suffix}_round_000001,r{suffix},1,{},10,8,2,0.000000,,,session_c{suffix}_round_000000,,\n\
             session_c{suffix}_round_000000,c{suffix},0,{},0,8,2,0.000000,session_r{suffix}_round_000000,1.0,,session_r{suffix}_round_000000,8\n\
             session_x{suffix}_round_000000,x{suffix},0,{},0,8,2,0.000000,,,,,\n",
            at(0.0),
            at(0.0),
            at(0.0),
            at(5.0)
        )
    }

    fn load_repeated(
        path: &Path,
        schema: &InputFileSchema,
        capacity: CapacityLimit,
        repeat: TraceRepeat,
    ) -> TraceFrontend {
        load_typed(
            &[path.to_path_buf()],
            schema,
            ArrivalSchedule::saturated(),
            capacity,
            repeat,
        )
        .unwrap()
    }

    /// `trace_repeat` builds what loading the expanded file builds: every
    /// copy's ids suffixed, spawn / join / prefix_from edges inside the copy,
    /// each copy's arrivals one period (last arrival + mean tree gap) later.
    #[test]
    fn trace_repeat_equals_the_expanded_file() {
        let dir = tempfile::tempdir().unwrap();
        let source = write_csv(
            dir.path(),
            "source.csv",
            &format!("{DEPENDENCY_HEADER}\n{}", dependency_rows("", 0.0)),
        );
        // Two trees arriving at 0 and 5: period = 5 + 5 = 10.
        let expanded = write_csv(
            dir.path(),
            "expanded.csv",
            &format!(
                "{DEPENDENCY_HEADER}\n{}{}{}",
                dependency_rows("", 0.0),
                dependency_rows("#1", 10.0),
                dependency_rows("#2", 20.0)
            ),
        );
        let schema = declare_execution_v2_with(&["dependency"]);
        let mut repeated = load_repeated(
            &source,
            &schema,
            capped(2),
            TraceRepeat::new(3, None).unwrap(),
        );
        let mut file = load_repeated(&expanded, &schema, capped(2), TraceRepeat::ONCE);
        assert_eq!(
            repeated.scheduled_requests.parsed(),
            file.scheduled_requests.parsed()
        );
        assert_eq!(
            repeated.source_identities.request_source_ids(),
            file.source_identities.request_source_ids()
        );
        assert_eq!(
            repeated.source_identities.session_source_ids(),
            file.source_identities.session_source_ids()
        );
        assert_eq!(
            repeated.source_identities.declared_dependencies(),
            file.source_identities.declared_dependencies()
        );
        assert_eq!(repeated.plan_rows(), file.plan_rows());
        // The copies' edges are their own: the same replay, row for row.
        assert_eq!(replay(&mut repeated, 3, 200), replay(&mut file, 3, 200));
        // Copy 2's child reads copy 2's root.
        let child = &repeated.scheduled_requests.parsed()[10];
        assert_eq!(
            repeated
                .source_identities
                .request_source_id(child.release.request_id),
            "session_c#2_round_000000"
        );
        let SessionInput::Session { prefix_source, .. } = child.definition.session else {
            panic!("a session row");
        };
        assert_eq!(
            prefix_source.map(|source| repeated
                .source_identities
                .session_source_id(source.session_id)),
            Some("r#2".to_string())
        );
        let (_, dependency) = &repeated.source_identities.declared_dependencies()[5];
        assert_eq!(
            dependency.spawned_by.as_deref(),
            Some("session_r#2_round_000000")
        );
        // Once is the trace as written.
        assert_eq!(
            load_repeated(&source, &schema, capped(2), TraceRepeat::ONCE)
                .scheduled_requests
                .parsed(),
            &file.scheduled_requests.parsed()[..4]
        );
    }

    /// A repeated text trace is parsed even with the trace cache on: the cache
    /// maps the trace as written, and the repeat builds new rows.
    #[test]
    fn a_repeated_trace_bypasses_the_trace_cache() {
        let dir = tempfile::tempdir().unwrap();
        let source = write_csv(
            dir.path(),
            "source.csv",
            &format!("{DEPENDENCY_HEADER}\n{}", dependency_rows("", 0.0)),
        );
        let schema = declare_execution_v2_with(&["dependency"]);
        let repeat = TraceRepeat::new(2, Some(3)).unwrap();
        let policy = cache::Policy::On {
            dir: Some(dir.path().join("cache")),
            rebuild: false,
        };
        let load = || {
            super::load_text(
                std::slice::from_ref(&source),
                &schema,
                ArrivalSchedule::saturated(),
                uncapped(),
                &policy,
                repeat,
            )
            .unwrap()
        };
        let first = load();
        let second = load();
        assert!(second.cached.is_none());
        let parsed = load_repeated(&source, &schema, uncapped(), repeat);
        assert_eq!(first.plan_rows(), parsed.plan_rows());
        assert_eq!(second.plan_rows(), parsed.plan_rows());
        assert_eq!(parsed.plan_rows().len(), 8);
    }

    /// With a seed, the trees of all copies are permuted as CPython's
    /// `random.Random(seed).shuffle` permutes a list (`[4, 2, 1, 0, 5, 3]` for
    /// six items and seed 0), rows kept together, and each position takes the
    /// next arrival slot: sorted tree arrivals, repeated one period later.
    #[test]
    fn trace_shuffle_seed_permutes_trees_like_python_and_reassigns_arrivals() {
        let dir = tempfile::tempdir().unwrap();
        let header = "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms";
        let path = write_csv(
            dir.path(),
            "three.csv",
            &format!(
                "{header}\n\
                 session_s0_round_000000,s0,0,0.000000,0,8,2,1.000000\n\
                 session_s0_round_000001,s0,1,0.000000,10,8,2,0.000000\n\
                 session_s1_round_000000,s1,0,1.000000,0,8,2,0.000000\n\
                 session_s2_round_000000,s2,0,3.000000,0,8,2,0.000000\n"
            ),
        );
        let frontend = load_repeated(
            &path,
            &declare_execution_v2(),
            uncapped(),
            TraceRepeat::new(2, Some(0)).unwrap(),
        );
        assert_eq!(
            frontend.source_identities.session_source_ids(),
            ["s1#1", "s2", "s1", "s0", "s2#1", "s0#1"]
        );
        assert_eq!(
            frontend.source_identities.request_source_ids(),
            [
                "session_s1#1_round_000000",
                "session_s2_round_000000",
                "session_s1_round_000000",
                "session_s0_round_000000",
                "session_s0_round_000001",
                "session_s2#1_round_000000",
                "session_s0#1_round_000000",
                "session_s0#1_round_000001",
            ]
        );
        // Slots: sorted arrivals [0, 1, 3], period 3 + 3/2 = 4.5.
        let arrivals: Vec<f64> = (0..frontend.releases.len())
            .map(|row| frontend.releases.get(row).trace_arrival_time_ms)
            .collect();
        assert_eq!(arrivals, [0.0, 1.0, 3.0, 4.5, 4.5, 5.5, 7.5, 7.5]);
        let sessions: Vec<u32> = (0..frontend.releases.len())
            .map(|row| frontend.releases.get(row).session.unwrap().session_id)
            .collect();
        assert_eq!(sessions, [0, 1, 2, 3, 3, 4, 5, 5]);
    }

    /// `trace_repeat: 3, trace_shuffle_seed: 7` gives the trace
    /// `trace/pd_cluster/v31_for_sim.py --repeat 3 --seed 7` writes, up to
    /// naming (it names copy k of session s `k*N + s`; here `s#k`): the same
    /// tree order, the same arrivals by position, the same rows per tree.
    /// Reference: that script run on this four-session trace.
    #[test]
    fn trace_shuffle_seed_reproduces_v31_for_sim() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_csv(
            dir.path(),
            "tiny.csv",
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms\n\
             session_0_round_000000,0,0,0.000000,0,8,2,1.000000\n\
             session_0_round_000001,0,1,0.000000,10,8,2,0.000000\n\
             session_1_round_000000,1,0,2.000000,0,9,2,0.000000\n\
             session_2_round_000000,2,0,3.000000,0,7,2,4.000000\n\
             session_2_round_000001,2,1,3.000000,9,7,2,0.000000\n\
             session_3_round_000000,3,0,7.000000,0,6,2,0.000000\n",
        );
        let frontend = load_repeated(
            &path,
            &declare_execution_v2(),
            uncapped(),
            TraceRepeat::new(3, Some(7)).unwrap(),
        );
        // v31_for_sim.py's output: (request_id, session_id, arrival_time_ms).
        let python = [
            ("session_7_round_000000", 7, "0.000000"),
            ("session_11_round_000000", 11, "2.000000"),
            ("session_3_round_000000", 3, "3.000000"),
            ("session_10_round_000000", 10, "7.000000"),
            ("session_10_round_000001", 10, "7.000000"),
            ("session_8_round_000000", 8, "9.333333"),
            ("session_8_round_000001", 8, "9.333333"),
            ("session_4_round_000000", 4, "11.333333"),
            ("session_4_round_000001", 4, "11.333333"),
            ("session_9_round_000000", 9, "12.333333"),
            ("session_1_round_000000", 1, "16.333333"),
            ("session_0_round_000000", 0, "18.666667"),
            ("session_0_round_000001", 0, "18.666667"),
            ("session_6_round_000000", 6, "20.666667"),
            ("session_6_round_000001", 6, "20.666667"),
            ("session_2_round_000000", 2, "21.666667"),
            ("session_2_round_000001", 2, "21.666667"),
            ("session_5_round_000000", 5, "25.666667"),
        ];
        let plan = frontend.plan_rows();
        assert_eq!(plan.len(), python.len());
        for (row, (request, session, arrival)) in plan.iter().zip(python) {
            let (copy, source) = (session / 4, session % 4);
            let name = if copy == 0 {
                source.to_string()
            } else {
                format!("{source}#{copy}")
            };
            let round = request.rsplit('_').next().unwrap();
            assert_eq!(row.session_id.as_deref(), Some(name.as_str()));
            assert_eq!(row.request_id, format!("session_{name}_round_{round}"));
            assert_eq!(row.session_arrival_time_ms, arrival, "{row:?}");
        }
    }
}
