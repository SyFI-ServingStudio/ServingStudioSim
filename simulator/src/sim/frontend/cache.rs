//! Binary cache of a parsed text trace.
//!
//! Parsing a large session trace is most of a run's startup: the 1.5 GB v3.1
//! PD trace (9.9M rows) takes ~23 s and ~6 GB peak per process, every run, and
//! a sweep repeats it in every process at once. What that parse produces
//! depends only on the trace files and the declared input schema, never on the
//! run (arrival schedule, capacity and replay are applied on top at every
//! load), so it is written once to a compact binary
//! file and every later run maps it instead.
//!
//! **What is cached**: per row, everything [`ScheduledRequest`] holds (release,
//! SLO, priority, text definition, declared dependency) as one fixed-size
//! little-endian record; the source request and session ids as string tables;
//! the distinct accept-rate profiles; the declared dependency edges; and the
//! trace's resolved release topology ([`super::graph`]: session chains, spawn
//! and `depends_on` edges, tree roots). The file is memory-mapped read-only, so
//! concurrent runs share one copy in the page cache, a row is decoded into its
//! [`ScheduledRequest`] only when replay releases it, and replay reads release
//! facts and edges from the mapping: a cached load allocates nothing per row. Only this module reads or writes the layout; the frontend sees
//! [`CachedTrace`]'s accessors.
//!
//! **Staleness cannot be forgotten**: the key holds [`FORMAT_VERSION`] *and*
//! [`layout_fingerprint`], a hash of the source of every file that decides what
//! a row parses or decodes to (this module, the row types, the row adapter,
//! req-frontend's session/independent parsers and tags, the definition types).
//! Editing any of them changes the key, so an old file is never read. The key
//! also holds the input file format and tags and each trace file's name, size
//! and modification time.
//!
//! **Failure is never fatal**: a missing, stale, truncated or inconsistent file
//! (every record and table is checked when it is opened) is ignored and the
//! trace is parsed and the cache rewritten; a cache that cannot be written is
//! only warned about. Files are written under a temporary name and renamed into
//! place, so concurrent builders are safe.
//!
//! **Knobs**: `VIBESIM_TRACE_CACHE=off` disables it, `=rebuild` ignores and
//! rewrites existing files; `VIBESIM_TRACE_CACHE_DIR` moves it (default:
//! `.trace_cache/` next to the first trace file). `simulator build-trace-cache`
//! and `simulator clear-trace-cache` build or delete a config's cache.
//!
//! **Extending it** (a new field on a cached type, a new tag): add the field to
//! the record in [`write`] and [`CachedTrace::row`] (or a new table section),
//! add any newly involved source file to [`FINGERPRINT_SOURCES`], and extend the
//! fixtures in this module's tests, which compare a cached load with a parsed
//! one row by row and replay by replay. A family other than text generation
//! is not cached; it always parses.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;

use super::arrival::{
    DeclaredDependency, ReleaseMetadata, ScheduledRequest, SchedulingDeclaration,
    SessionReleaseMetadata,
};
use super::schema::{InputFileSchema, SourceIdentities};
use crate::common::{
    AcceptanceProfile, DecodingStrategy, RequestId, SessionInput, SloContract,
    TextGenerationDefinition, Time,
};

/// Version of the encoding below. Part of the key, beside
/// [`layout_fingerprint`], which changes by itself when the code does.
pub(super) const FORMAT_VERSION: u32 = 3;

/// Every source file that decides what a cached row holds or decodes to.
const FINGERPRINT_SOURCES: &[&str] = &[
    include_str!("cache.rs"),
    include_str!("arrival.rs"),
    include_str!("dependency.rs"),
    include_str!("graph.rs"),
    include_str!("schema.rs"),
    include_str!("pinned_prefix.rs"),
    include_str!("cross_prefix.rs"),
    include_str!("../../common/time.rs"),
    include_str!("../../common/request.rs"),
    include_str!("../../common/request_family/autoregressive.rs"),
    include_str!("../../common/request_family/text_generation.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/input_file_schema.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/format/text_generation/session.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/format/text_generation/independent.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/mod.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/session.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/slo.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/priority.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/speculative.rs"),
    include_str!("../../../../alignment/load_generator/req-frontend/src/schema/tag/dependency.rs"),
];

/// A hash of [`FINGERPRINT_SOURCES`]: any edit to the parse, the row types or
/// this encoding gives every trace a new key.
pub(super) fn layout_fingerprint() -> u64 {
    let mut hash = fnv1a(b"trace-cache");
    for source in FINGERPRINT_SOURCES {
        hash = (hash ^ fnv1a(source.as_bytes()))
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(17);
    }
    hash
}

const MAGIC: &[u8; 8] = b"VSTRACE\0";
const HEADER_BYTES: usize = 88;
const ROW_BYTES: usize = 96;
const NONE: u32 = u32::MAX;

/// Whether runs read and write the cache, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Policy {
    Off,
    /// `rebuild`: ignore an existing file and write it again.
    On {
        dir: Option<PathBuf>,
        rebuild: bool,
    },
}

impl Policy {
    /// `VIBESIM_TRACE_CACHE` (`off`/`0`/`false`/`no` disables, `rebuild`
    /// rewrites) and `VIBESIM_TRACE_CACHE_DIR`.
    pub(crate) fn from_env() -> Self {
        let mode = std::env::var("VIBESIM_TRACE_CACHE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if matches!(mode.as_str(), "off" | "0" | "false" | "no") {
            return Self::Off;
        }
        let dir = std::env::var_os("VIBESIM_TRACE_CACHE_DIR")
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from);
        Self::On {
            dir,
            rebuild: mode == "rebuild",
        }
    }
}

/// The cache key of `files` read under `schema`.
pub(super) fn key(files: &[PathBuf], schema: &InputFileSchema) -> Result<String> {
    let mut key = format!(
        "trace-cache v{FORMAT_VERSION}; layout {:016x}; format {}; tags",
        layout_fingerprint(),
        schema.input_file_format.name()
    );
    for tag in &schema.tags {
        let _ = write!(key, " {}", tag.name());
    }
    for file in files {
        let meta = std::fs::metadata(file)
            .with_context(|| format!("reading trace file metadata {}", file.display()))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |since| since.as_nanos());
        let name = file.file_name().map_or_else(
            || file.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        let _ = write!(key, "; file {name} size {} mtime_ns {mtime}", meta.len());
    }
    Ok(key)
}

/// Where the cache of `files` under `key` lives.
pub(super) fn path_for(files: &[PathBuf], key: &str, dir: Option<&Path>) -> PathBuf {
    let first = &files[0];
    let dir = dir.map_or_else(
        || {
            first
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(".trace_cache")
        },
        Path::to_path_buf,
    );
    let stem = first.file_stem().map_or_else(
        || "trace".into(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    dir.join(format!("{stem}.{:016x}.vstc", fnv1a(key.as_bytes())))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Delete `path` and every other cache of the same trace stem beside it.
pub(super) fn clear(path: &Path) -> Result<Vec<PathBuf>> {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return Ok(Vec::new());
    };
    // `<stem>.<16 hex>.vstc` (`path_for`); the stem may itself hold dots.
    let name = name.to_string_lossy();
    let stem = name
        .strip_suffix(".vstc")
        .and_then(|rest| rest.rsplit_once('.'))
        .map(|(stem, _)| stem.to_string())
        .unwrap_or_default();
    let mut removed = Vec::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(removed),
        Err(error) => return Err(error).with_context(|| format!("listing {}", dir.display())),
    };
    for entry in entries {
        let entry = entry?;
        let file = entry.file_name().to_string_lossy().into_owned();
        let ours = file
            .strip_suffix(".vstc")
            .and_then(|rest| rest.rsplit_once('.'))
            .is_some_and(|(file_stem, hash)| {
                file_stem == stem && hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
            });
        if ours {
            std::fs::remove_file(entry.path())
                .with_context(|| format!("removing {}", entry.path().display()))?;
            removed.push(entry.path());
        }
    }
    Ok(removed)
}

// ── writing ────────────────────────────────────────────────────────────────

/// Write the cache of a parsed trace to `path` (temporary file + rename).
pub(super) fn write(
    path: &Path,
    key: &str,
    rows: &[ScheduledRequest<TextGenerationDefinition>],
    ids: &SourceIdentities,
    graph: &[u8],
) -> Result<()> {
    let mut profiles = ProfileTable::default();
    let mut deps = Blob::default();
    let mut records = Vec::with_capacity(rows.len() * ROW_BYTES);
    let mut has_deps = false;
    for (index, row) in rows.iter().enumerate() {
        let request_id = row.release.request_id.0;
        ensure!(
            request_id as usize == index,
            "trace cache: row {index} has dense id {request_id}"
        );
        let mut flags = 0u32;
        let (release_session, tool_wait) = match row.release.session {
            Some(session) => {
                flags |= 1;
                (session.session_id, session.tool_wait_after.0)
            }
            None => (0, 0),
        };
        let (kind, prefix, def_session, session_start, prefix_source) = match row.definition.session
        {
            SessionInput::Standalone => (0, 0, 0, 0, None),
            SessionInput::PinnedPrefix { prefix_tokens } => (1, prefix_tokens, 0, 0, None),
            SessionInput::Session {
                session_id,
                session_start_time,
                declared_prefix_tokens,
                prefix_source,
            } => (
                2,
                declared_prefix_tokens,
                session_id,
                session_start_time.0,
                prefix_source,
            ),
        };
        flags |= kind << 1;
        if prefix_source.is_some() {
            flags |= 1 << 6;
        }
        let slo = [row.slo.ttft_slo, row.slo.tpot_slo, row.slo.e2e_slo];
        for (bit, value) in slo.iter().enumerate() {
            if value.is_some() {
                flags |= 1 << (3 + bit);
            }
        }
        let profile = match &row.definition.decoding {
            DecodingStrategy::Standard => NONE,
            DecodingStrategy::Speculative { accept_rate } => profiles.intern(accept_rate),
        };
        let dependency = match &row.dependency {
            None => NONE,
            Some(declared) => {
                has_deps = true;
                deps.push(&encode_dependency(declared))
            }
        };
        records.extend_from_slice(&row.release.trace_arrival_time_ms.to_bits().to_le_bytes());
        records.extend_from_slice(&tool_wait.to_le_bytes());
        records.extend_from_slice(&session_start.to_le_bytes());
        for value in slo {
            records.extend_from_slice(&value.map_or(0, |time| time.0).to_le_bytes());
        }
        for value in [
            release_session,
            row.definition.prompt_tokens,
            row.definition.target_output_tokens,
            prefix,
            def_session,
        ] {
            records.extend_from_slice(&value.to_le_bytes());
        }
        records.extend_from_slice(&row.scheduling.priority.to_le_bytes());
        for value in [profile, dependency, flags, request_id] {
            records.extend_from_slice(&value.to_le_bytes());
        }
        // 88..96: the cross-stream prefix source (flag bit 6), else zeros.
        let (source_session, source_own) =
            prefix_source.map_or((0, 0), |s| (s.session_id, s.own_prefix_tokens));
        records.extend_from_slice(&source_session.to_le_bytes());
        records.extend_from_slice(&source_own.to_le_bytes());
    }
    debug_assert_eq!(records.len(), rows.len() * ROW_BYTES);

    let mut out = Vec::with_capacity(records.len() + HEADER_BYTES + key.len() + 64);
    out.resize(HEADER_BYTES, 0);
    out.extend_from_slice(key.as_bytes());
    pad8(&mut out);
    let off_rows = out.len();
    out.extend_from_slice(&records);
    drop(records);
    pad8(&mut out);
    let off_requests = out.len();
    write_strings(
        &mut out,
        ids.request_source_ids().iter().map(String::as_str),
    );
    let off_sessions = out.len();
    write_strings(
        &mut out,
        ids.session_source_ids().iter().map(String::as_str),
    );
    let off_profiles = out.len();
    profiles.write(&mut out);
    let off_deps = out.len();
    deps.write(&mut out);
    let off_graph = out.len();
    out.extend_from_slice(graph);
    pad8(&mut out);
    let total = out.len();

    out[0..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&(key.len() as u32).to_le_bytes());
    let header = [
        rows.len() as u64,
        u64::from(has_deps),
        off_rows as u64,
        off_requests as u64,
        off_sessions as u64,
        off_profiles as u64,
        off_deps as u64,
        total as u64,
        off_graph as u64,
    ];
    for (slot, value) in header.iter().enumerate() {
        out[16 + 8 * slot..24 + 8 * slot].copy_from_slice(&value.to_le_bytes());
    }

    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating trace cache directory {}", dir.display()))?;
    let temporary = dir.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name()
            .map_or_else(Default::default, |n| n.to_string_lossy()),
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.subsec_nanos())
    ));
    let written = (|| -> Result<()> {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(&out)?;
        file.sync_all()?;
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written.with_context(|| format!("writing trace cache {}", path.display()))
}

fn pad8(out: &mut Vec<u8>) {
    while out.len() % 8 != 0 {
        out.push(0);
    }
}

/// `n u64, offsets u64 x (n + 1), bytes`, padded to 8.
fn write_strings<'a>(out: &mut Vec<u8>, strings: impl ExactSizeIterator<Item = &'a str> + Clone) {
    out.extend_from_slice(&(strings.len() as u64).to_le_bytes());
    let mut offset = 0u64;
    out.extend_from_slice(&offset.to_le_bytes());
    for string in strings.clone() {
        offset += string.len() as u64;
        out.extend_from_slice(&offset.to_le_bytes());
    }
    for string in strings {
        out.extend_from_slice(string.as_bytes());
    }
    pad8(out);
}

/// Distinct accept-rate profiles: kind (0 uniform, 1 by position) and rates.
#[derive(Default)]
struct ProfileTable {
    index: HashMap<(u8, Vec<u32>), u32>,
    kinds: Vec<u8>,
    offsets: Vec<u64>,
    rates: Vec<f32>,
}

impl ProfileTable {
    fn intern(&mut self, profile: &AcceptanceProfile) -> u32 {
        let (kind, rates) = match profile {
            AcceptanceProfile::Uniform(rate) => (0u8, std::slice::from_ref(rate)),
            AcceptanceProfile::ByPosition(rates) => (1u8, rates.as_slice()),
        };
        let bits = (kind, rates.iter().map(|rate| rate.to_bits()).collect());
        if let Some(&id) = self.index.get(&bits) {
            return id;
        }
        let id = self.kinds.len() as u32;
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.kinds.push(kind);
        self.rates.extend_from_slice(rates);
        self.offsets.push(self.rates.len() as u64);
        self.index.insert(bits, id);
        id
    }

    /// `n u64, kinds u8 x n (padded), offsets u64 x (n + 1), rates f32`.
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.kinds.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kinds);
        pad8(out);
        if self.offsets.is_empty() {
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        for offset in &self.offsets {
            out.extend_from_slice(&offset.to_le_bytes());
        }
        for rate in &self.rates {
            out.extend_from_slice(&rate.to_bits().to_le_bytes());
        }
        pad8(out);
    }
}

/// Variable-length entries: `n u64, offsets u64 x (n + 1), bytes`.
#[derive(Default)]
struct Blob {
    offsets: Vec<u64>,
    bytes: Vec<u8>,
}

impl Blob {
    fn push(&mut self, entry: &[u8]) -> u32 {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.bytes.extend_from_slice(entry);
        self.offsets.push(self.bytes.len() as u64);
        (self.offsets.len() - 2) as u32
    }

    fn write(&self, out: &mut Vec<u8>) {
        let n = self.offsets.len().saturating_sub(1);
        out.extend_from_slice(&(n as u64).to_le_bytes());
        if self.offsets.is_empty() {
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        for offset in &self.offsets {
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.extend_from_slice(&self.bytes);
        pad8(out);
    }
}

fn encode_dependency(declared: &DeclaredDependency) -> Vec<u8> {
    let mut out = Vec::new();
    let string = |out: &mut Vec<u8>, value: &str| {
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    };
    match &declared.spawned_by {
        Some(parent) => {
            out.push(1);
            string(&mut out, parent);
        }
        None => out.push(0),
    }
    out.extend_from_slice(&declared.spawn_wait.0.to_le_bytes());
    out.extend_from_slice(&(declared.depends_on.len() as u32).to_le_bytes());
    for id in &declared.depends_on {
        string(&mut out, id);
    }
    out
}

// ── reading ────────────────────────────────────────────────────────────────

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

/// A string table inside the mapped file.
#[derive(Clone, Copy, Debug)]
struct Strings {
    len: usize,
    offsets: usize,
    bytes: usize,
}

impl Strings {
    fn at(map: &[u8], start: usize) -> Result<(Self, usize)> {
        ensure!(
            start + 8 <= map.len(),
            "trace cache string table runs past the file"
        );
        let len = usize::try_from(u64_at(map, start))?;
        ensure!(
            len < map.len(),
            "trace cache string table runs past the file"
        );
        let offsets = start + 8;
        let bytes = offsets + 8 * (len + 1);
        ensure!(
            bytes <= map.len(),
            "trace cache string table runs past the file"
        );
        let end = bytes + usize::try_from(u64_at(map, offsets + 8 * len))?;
        ensure!(
            end <= map.len(),
            "trace cache string table runs past the file"
        );
        Ok((
            Self {
                len,
                offsets,
                bytes,
            },
            end,
        ))
    }

    fn get<'a>(&self, map: &'a [u8], index: usize) -> &'a str {
        let start = u64_at(map, self.offsets + 8 * index) as usize;
        let end = u64_at(map, self.offsets + 8 * (index + 1)) as usize;
        std::str::from_utf8(&map[self.bytes + start..self.bytes + end])
            .expect("trace cache strings are written from Rust strings")
    }
}

/// The mapped cache of one trace.
#[derive(Debug)]
pub(crate) struct CachedTrace {
    map: Mmap,
    rows: usize,
    off_rows: usize,
    requests: Strings,
    sessions: Strings,
    profile_count: usize,
    profile_kinds: usize,
    profile_offsets: usize,
    profile_rates: usize,
    dep_count: usize,
    dep_offsets: usize,
    dep_bytes: usize,
    has_deps: bool,
    /// The release topology section ([`super::graph`]): `off_graph..total`.
    off_graph: usize,
    graph_len: usize,
}

impl CachedTrace {
    /// Map `path` if it is a complete cache for `key`; `Ok(None)` when it is
    /// absent or stale.
    pub(super) fn open(path: &Path, key: &str) -> Result<Option<Arc<Self>>> {
        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("opening trace cache {}", path.display()))
            }
        };
        // SAFETY: the file is written once under a temporary name and renamed
        // into place, never modified after; a reader maps a complete file.
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mapping trace cache {}", path.display()))?;
        let bytes = &map[..];
        if bytes.len() < HEADER_BYTES || &bytes[0..8] != MAGIC || u32_at(bytes, 8) != FORMAT_VERSION
        {
            return Ok(None);
        }
        let key_len = u32_at(bytes, 12) as usize;
        if bytes.len() < HEADER_BYTES + key_len
            || &bytes[HEADER_BYTES..HEADER_BYTES + key_len] != key.as_bytes()
        {
            return Ok(None);
        }
        let header = |slot: usize| u64_at(bytes, 16 + 8 * slot) as usize;
        let (rows, has_deps, off_rows) = (header(0), header(1) != 0, header(2));
        let (off_requests, off_sessions, off_profiles, off_deps, total, off_graph) = (
            header(3),
            header(4),
            header(5),
            header(6),
            header(7),
            header(8),
        );
        if total != bytes.len() {
            return Ok(None);
        }
        let ordered = rows
            .checked_mul(ROW_BYTES)
            .and_then(|size| size.checked_add(off_rows))
            .is_some_and(|end| end <= off_requests)
            && off_requests < off_sessions
            && off_sessions < off_profiles
            && off_profiles < off_deps
            && off_deps + 8 <= off_graph
            && off_graph <= total;
        ensure!(
            ordered,
            "trace cache {}: sections out of order",
            path.display()
        );
        let (requests, _) = Strings::at(bytes, off_requests)?;
        let (sessions, _) = Strings::at(bytes, off_sessions)?;
        ensure!(
            requests.len == rows,
            "trace cache {}: id count",
            path.display()
        );
        let profile_count = header_len(bytes, off_profiles)?;
        ensure!(
            profile_count <= bytes.len(),
            "trace cache {}: profiles",
            path.display()
        );
        let profile_kinds = off_profiles + 8;
        let profile_offsets = (profile_kinds + profile_count).div_ceil(8) * 8;
        let profile_rates = profile_offsets + 8 * (profile_count + 1);
        ensure!(
            profile_rates <= off_deps,
            "trace cache {}: profiles",
            path.display()
        );
        let dep_count = header_len(bytes, off_deps)?;
        ensure!(
            dep_count <= bytes.len(),
            "trace cache {}: deps",
            path.display()
        );
        let dep_offsets = off_deps + 8;
        let dep_bytes = dep_offsets + 8 * (dep_count + 1);
        ensure!(
            dep_bytes <= bytes.len(),
            "trace cache {}: deps",
            path.display()
        );
        let trace = Self {
            rows,
            off_rows,
            requests,
            sessions,
            profile_count,
            profile_kinds,
            profile_offsets,
            profile_rates,
            dep_count,
            dep_offsets,
            dep_bytes,
            has_deps,
            off_graph,
            graph_len: total - off_graph,
            map,
        };
        if let Err(problem) = trace.validate() {
            tracing::warn!(
                "trace cache {} is inconsistent ({problem}); rebuilding",
                path.display()
            );
            return Ok(None);
        }
        Ok(Some(Arc::new(trace)))
    }

    pub(super) fn len(&self) -> usize {
        self.rows
    }

    /// The whole mapping.
    pub(super) fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// The trace's release topology, read from the mapping.
    pub(super) fn release_graph(this: &Arc<Self>) -> super::graph::ReleaseGraph {
        super::graph::ReleaseGraph::mapped(Arc::clone(this), this.off_graph, this.graph_len)
    }

    fn record(&self, index: usize) -> &[u8] {
        let start = self.off_rows + index * ROW_BYTES;
        &self.map[start..start + ROW_BYTES]
    }

    /// Row `index`'s release facts, without decoding the rest.
    pub(super) fn release(&self, index: usize) -> ReleaseMetadata {
        let r = self.record(index);
        let flags = u32_at(r, 80);
        ReleaseMetadata {
            request_id: RequestId(u32_at(r, 84)),
            trace_arrival_time_ms: f64::from_bits(u64_at(r, 0)),
            session: (flags & 1 != 0).then(|| SessionReleaseMetadata {
                session_id: u32_at(r, 48),
                tool_wait_after: Time(u64_at(r, 8)),
            }),
        }
    }

    /// Row `index` as the parse produced it.
    pub(super) fn row(&self, index: usize) -> ScheduledRequest<TextGenerationDefinition> {
        let r = self.record(index);
        let flags = u32_at(r, 80);
        let slo =
            |bit: u32, at: usize| (flags & (1 << (3 + bit)) != 0).then(|| Time(u64_at(r, at)));
        let prefix = u32_at(r, 60);
        let session = match (flags >> 1) & 3 {
            0 => SessionInput::Standalone,
            1 => SessionInput::PinnedPrefix {
                prefix_tokens: prefix,
            },
            _ => SessionInput::Session {
                session_id: u32_at(r, 64),
                session_start_time: Time(u64_at(r, 16)),
                declared_prefix_tokens: prefix,
                prefix_source: (flags & (1 << 6) != 0).then(|| crate::common::PrefixSource {
                    session_id: u32_at(r, 88),
                    own_prefix_tokens: u32_at(r, 92),
                }),
            },
        };
        let profile = u32_at(r, 72);
        let decoding = if profile == NONE {
            DecodingStrategy::Standard
        } else {
            DecodingStrategy::Speculative {
                accept_rate: self.profile(profile as usize),
            }
        };
        ScheduledRequest {
            release: self.release(index),
            slo: SloContract {
                ttft_slo: slo(0, 24),
                tpot_slo: slo(1, 32),
                e2e_slo: slo(2, 40),
            },
            scheduling: SchedulingDeclaration {
                priority: u32_at(r, 68) as i32,
            },
            definition: TextGenerationDefinition {
                prompt_tokens: u32_at(r, 52),
                target_output_tokens: u32_at(r, 56),
                session,
                decoding,
            },
            dependency: self.declared_dependency(index),
        }
    }

    /// Row `index`'s declared dependency edges, without decoding the rest.
    pub(super) fn declared_dependency(&self, index: usize) -> Option<Box<DeclaredDependency>> {
        let dependency = u32_at(self.record(index), 76);
        (dependency != NONE).then(|| Box::new(self.dependency(dependency as usize)))
    }

    /// What `check_trace` reads of row `index`: declared prefix, prompt and
    /// output tokens, and the length of a by-position accept-rate vector.
    pub(super) fn shape(&self, index: usize) -> (u32, u32, u32, Option<usize>) {
        let r = self.record(index);
        let flags = u32_at(r, 80);
        let prefix = if (flags >> 1) & 3 == 0 {
            0
        } else {
            u32_at(r, 60)
        };
        let profile = u32_at(r, 72);
        let by_position = (profile != NONE && self.map[self.profile_kinds + profile as usize] == 1)
            .then(|| self.profile_rates_of(profile as usize).1);
        (prefix, u32_at(r, 52), u32_at(r, 56), by_position)
    }

    fn profile_rates_of(&self, index: usize) -> (usize, usize) {
        debug_assert!(index < self.profile_count);
        let start = u64_at(&self.map, self.profile_offsets + 8 * index) as usize;
        let end = u64_at(&self.map, self.profile_offsets + 8 * (index + 1)) as usize;
        (start, end - start)
    }

    fn profile(&self, index: usize) -> AcceptanceProfile {
        let (start, len) = self.profile_rates_of(index);
        let rate = |i: usize| f32::from_bits(u32_at(&self.map, self.profile_rates + 4 * i));
        match self.map[self.profile_kinds + index] {
            0 => AcceptanceProfile::Uniform(rate(start)),
            _ => AcceptanceProfile::ByPosition((start..start + len).map(rate).collect()),
        }
    }

    fn dependency_bytes(&self, index: usize) -> &[u8] {
        let start = u64_at(&self.map, self.dep_offsets + 8 * index) as usize;
        let end = u64_at(&self.map, self.dep_offsets + 8 * (index + 1)) as usize;
        &self.map[self.dep_bytes + start..self.dep_bytes + end]
    }

    fn dependency(&self, index: usize) -> DeclaredDependency {
        decode_dependency(self.dependency_bytes(index))
            .expect("dependency entries are checked when the cache is opened")
    }

    /// Check every table and record, so decoding a row cannot fail later.
    fn validate(&self) -> std::result::Result<(), String> {
        let map = &self.map[..];
        for (name, table) in [("request", self.requests), ("session", self.sessions)] {
            let bytes_len = u64_at(map, table.offsets + 8 * table.len) as usize;
            let text = std::str::from_utf8(&map[table.bytes..table.bytes + bytes_len])
                .map_err(|error| format!("{name} ids are not UTF-8: {error}"))?;
            let mut previous = 0;
            for index in 0..=table.len {
                let offset = u64_at(map, table.offsets + 8 * index) as usize;
                if offset < previous || offset > bytes_len || !text.is_char_boundary(offset) {
                    return Err(format!("{name} id {index} has a bad offset"));
                }
                previous = offset;
            }
        }
        let rates = u64_at(map, self.profile_offsets + 8 * self.profile_count) as usize;
        if self.profile_rates + 4 * rates > map.len() {
            return Err("accept-rate profiles run past the file".into());
        }
        for index in 0..self.profile_count {
            let (start, end) = (
                u64_at(map, self.profile_offsets + 8 * index) as usize,
                u64_at(map, self.profile_offsets + 8 * (index + 1)) as usize,
            );
            let ok = match map[self.profile_kinds + index] {
                0 => end == start + 1,
                1 => end >= start,
                _ => false,
            };
            if !ok || end > rates {
                return Err(format!("accept-rate profile {index} is malformed"));
            }
        }
        let dep_len = u64_at(map, self.dep_offsets + 8 * self.dep_count) as usize;
        if self.dep_bytes + dep_len > map.len() {
            return Err("dependency entries run past the file".into());
        }
        for index in 0..self.dep_count {
            let (start, end) = (
                u64_at(map, self.dep_offsets + 8 * index) as usize,
                u64_at(map, self.dep_offsets + 8 * (index + 1)) as usize,
            );
            if start > end
                || end > dep_len
                || decode_dependency(self.dependency_bytes(index)).is_none()
            {
                return Err(format!("dependency entry {index} is malformed"));
            }
        }
        super::graph::check(
            &map[self.off_graph..self.off_graph + self.graph_len],
            self.rows,
        )?;
        for index in 0..self.rows {
            let r = self.record(index);
            let (profile, dependency, flags) = (u32_at(r, 72), u32_at(r, 76), u32_at(r, 80));
            let bad = (flags >> 1) & 3 == 3
                || flags >> 7 != 0
                || (flags & (1 << 6) != 0 && (flags >> 1) & 3 != 2)
                || u32_at(r, 84) as usize != index
                || (profile != NONE && profile as usize >= self.profile_count)
                || (dependency != NONE && dependency as usize >= self.dep_count)
                || (dependency != NONE && !self.has_deps);
            if bad {
                return Err(format!("row {index} is malformed"));
            }
        }
        Ok(())
    }

    pub(super) fn request_source_id(&self, index: usize) -> &str {
        self.requests.get(&self.map, index)
    }

    pub(super) fn session_count(&self) -> usize {
        self.sessions.len
    }

    pub(super) fn session_source_id(&self, index: usize) -> &str {
        self.sessions.get(&self.map, index)
    }
}

/// Decode one dependency entry; `None` if it is malformed.
fn decode_dependency(bytes: &[u8]) -> Option<DeclaredDependency> {
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Option<&[u8]> {
        let slice = bytes.get(*at..at.checked_add(n)?)?;
        *at += n;
        Some(slice)
    };
    let string = |at: &mut usize| -> Option<String> {
        let len = u32::from_le_bytes(take(at, 4)?.try_into().ok()?) as usize;
        Some(std::str::from_utf8(take(at, len)?).ok()?.to_string())
    };
    let spawned_by = match take(&mut at, 1)?[0] {
        0 => None,
        1 => Some(string(&mut at)?),
        _ => return None,
    };
    let spawn_wait = Time(u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?));
    let count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
    let depends_on = (0..count)
        .map(|_| string(&mut at))
        .collect::<Option<Vec<_>>>()?;
    (at == bytes.len()).then_some(DeclaredDependency {
        spawned_by,
        spawn_wait,
        depends_on,
    })
}

fn header_len(map: &[u8], at: usize) -> Result<usize> {
    if at + 8 > map.len() {
        bail!("trace cache section header runs past the file");
    }
    Ok(usize::try_from(u64_at(map, at))?)
}

#[cfg(test)]
mod tests {
    use super::super::{load_text, load_typed, ArrivalSchedule, CapacityLimit, TraceFrontend};
    use super::*;
    use crate::common::RequestId;
    use req_frontend::schema::{InputFileFormat, TraceTag};

    fn schema(format: InputFileFormat, tags: &[&str]) -> InputFileSchema {
        InputFileSchema::new(
            format,
            tags.iter()
                .map(|tag| TraceTag::parse(tag).unwrap())
                .collect(),
        )
        .unwrap()
    }

    /// A session trace with every tag but dependency: SLOs present and blank,
    /// priorities, scalar and by-position accept rates (one repeated).
    fn tagged_sessions(dir: &Path) -> (PathBuf, InputFileSchema) {
        let path = dir.join("tagged.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,ttft_slo_ms,tpot_slo_ms,e2e_slo_ms,priority,accept_rate\n\
             session_a_round_000000,a,0,0.000000,0,512,64,12.500000,500,20,2000,3,0.75\n\
             session_a_round_000001,a,1,0.000000,576,7,64,0.000000,,,,0,\"[0.5, 0.25]\"\n\
             session_b_round_000000,b,0,0.333333,0,300,9,0.000000,,15,,-2,\"[0.5, 0.25]\"\n\
             session_b_round_000001,b,1,0.333333,309,1,1,4.000000,100,,,7,0.9\n",
        )
        .unwrap();
        (
            path,
            schema(
                InputFileFormat::TextGenerationSessionExecutionV2,
                &["slo", "priority", "speculative"],
            ),
        )
    }

    fn dependency_tree(dir: &Path) -> (PathBuf, InputFileSchema) {
        let path = dir.join("tree.csv");
        std::fs::write(
            &path,
            "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,output_len,tool_wait_after_ms,spawned_by,spawn_wait_ms,depends_on\n\
             session_r_round_000000,r,0,0.000000,0,8,2,1.000000,,,\n\
             session_r_round_000001,r,1,0.000000,10,8,2,0.000000,,,session_c_round_000001\n\
             session_c_round_000000,c,0,0.000000,0,8,2,0.000000,session_r_round_000000,4.0,\n\
             session_c_round_000001,c,1,0.000000,10,8,2,0.000000,,,\n\
             session_d_round_000000,d,0,0.000000,0,8,2,0.000000,session_r_round_000000,,\n\
             session_d_round_000001,d,1,0.000000,10,8,2,0.000000,,,session_c_round_000000;session_r_round_000000\n\
             session_x_round_000000,x,0,0.000000,0,8,2,0.000000,,,\n",
        )
        .unwrap();
        (
            path,
            schema(
                InputFileFormat::TextGenerationSessionExecutionV2,
                &["dependency"],
            ),
        )
    }

    /// Independent rows: standalone, pinned prefix, and session-tagged.
    fn independent(dir: &Path) -> (PathBuf, InputFileSchema) {
        let path = dir.join("independent.csv");
        std::fs::write(
            &path,
            "id,arrival_time,input_len,output_len,session_id,prefix_kv,tool_wait_after_ms\n\
             one,0.0,100,10,,,\n\
             two,1.5,200,20,s1,0,2.5\n\
             three,2.0,50,5,s1,220,\n\
             four,2.0,70,7,,,\n",
        )
        .unwrap();
        (
            path,
            schema(InputFileFormat::TextGenerationIndependent, &["session"]),
        )
    }

    fn pinned(dir: &Path) -> (PathBuf, InputFileSchema) {
        let path = dir.join("pinned.csv");
        std::fs::write(
            &path,
            "id,arrival_time,input_len,output_len,prefix_len\n\
             p0,0.0,100,10,0\n\
             p1,1.0,100,10,4096\n",
        )
        .unwrap();
        (
            path,
            schema(InputFileFormat::TextGenerationIndependent, &[]),
        )
    }

    fn fixtures(dir: &Path) -> Vec<(PathBuf, InputFileSchema)> {
        vec![
            tagged_sessions(dir),
            dependency_tree(dir),
            independent(dir),
            pinned(dir),
        ]
    }

    /// Every row, release and source id decodes to what the parse produced.
    #[test]
    fn a_cached_trace_decodes_to_the_parsed_rows() {
        let dir = tempfile::tempdir().unwrap();
        for (path, schema) in fixtures(dir.path()) {
            let files = vec![path.clone()];
            let (rows, ids) =
                super::super::parse_rows::<TextGenerationDefinition>(&files, &schema).unwrap();
            let key = key(&files, &schema).unwrap();
            let cache = path_for(&files, &key, None);
            write(
                &cache,
                &key,
                &rows,
                &ids,
                &super::super::release_graph(&rows, &ids).unwrap(),
            )
            .unwrap();
            let cached = CachedTrace::open(&cache, &key)
                .unwrap()
                .expect("fresh cache");
            assert_eq!(cached.len(), rows.len(), "{}", path.display());
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(&cached.row(index), row, "{} row {index}", path.display());
                assert_eq!(cached.release(index), row.release);
                assert_eq!(
                    cached.request_source_id(index),
                    ids.request_source_ids()[index]
                );
            }
            assert_eq!(cached.session_count(), ids.session_source_ids().len());
            for (index, id) in ids.session_source_ids().iter().enumerate() {
                assert_eq!(cached.session_source_id(index), id);
            }
            assert_eq!(
                CachedTrace::release_graph(&cached).has_edges(),
                rows.iter().any(|row| row.dependency.is_some())
            );
        }
    }

    fn frontends(
        path: &Path,
        schema: &InputFileSchema,
        cache_dir: &Path,
        capacity: fn() -> CapacityLimit,
    ) -> [TraceFrontend; 3] {
        let files = vec![path.to_path_buf()];
        let policy = Policy::On {
            dir: Some(cache_dir.to_path_buf()),
            rebuild: false,
        };
        let parsed = load_typed(&files, schema, ArrivalSchedule::saturated(), capacity()).unwrap();
        // The first load parses and writes the cache; the second maps it.
        let writer = load_text(
            &files,
            schema,
            ArrivalSchedule::saturated(),
            capacity(),
            &policy,
        )
        .unwrap();
        let reader = load_text(
            &files,
            schema,
            ArrivalSchedule::saturated(),
            capacity(),
            &policy,
        )
        .unwrap();
        assert!(reader.cached.is_some(), "second load reads the cache");
        [parsed, writer, reader]
    }

    /// A cached frontend plans and releases exactly as a parsed one.
    #[test]
    fn a_cached_frontend_replays_like_a_parsed_one() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        for (path, schema) in fixtures(dir.path()) {
            let capacity = || CapacityLimit::parse(Some(2)).unwrap();
            let [mut parsed, mut writer, mut reader] =
                frontends(&path, &schema, &cache_dir, capacity);
            assert_eq!(reader.plan_rows(), parsed.plan_rows());
            assert_eq!(writer.plan_rows(), parsed.plan_rows());
            let mut shapes = [Vec::new(), Vec::new()];
            for (frontend, shapes) in [&parsed, &reader].into_iter().zip(&mut shapes) {
                frontend.for_each_shape(|id, prefix, prompt, output, by_position| {
                    shapes.push((id, prefix, prompt, output, by_position));
                });
            }
            assert_eq!(shapes[0], shapes[1]);
            // Drain to the end, completing every release a tick later.
            let mut logs = [Vec::new(), Vec::new(), Vec::new()];
            for (frontend, log) in [&mut parsed, &mut writer, &mut reader]
                .into_iter()
                .zip(&mut logs)
            {
                let mut now = 0.0;
                while !frontend.exhausted() && now < 10_000.0 {
                    let mut released = Vec::new();
                    frontend.drain_due(Time::from_ms(now), |request| released.push(request));
                    for request in released {
                        log.push(format!("{now} {request:?}"));
                        frontend.record_completion(request.core.id, Time::from_ms(now + 1.0));
                    }
                    now += 1.0;
                }
                assert!(frontend.exhausted(), "{}", path.display());
            }
            assert_eq!(logs[1], logs[0], "{}", path.display());
            assert_eq!(logs[2], logs[0], "{}", path.display());
        }
    }

    #[test]
    fn a_changed_trace_or_schema_misses_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let (path, schema_) = tagged_sessions(dir.path());
        let files = vec![path.clone()];
        let (rows, ids) =
            super::super::parse_rows::<TextGenerationDefinition>(&files, &schema_).unwrap();
        let key_ = key(&files, &schema_).unwrap();
        let cache = path_for(&files, &key_, None);
        write(
            &cache,
            &key_,
            &rows,
            &ids,
            &super::super::release_graph(&rows, &ids).unwrap(),
        )
        .unwrap();
        // Another schema keys another file.
        let other = schema(
            InputFileFormat::TextGenerationSessionExecutionV2,
            &["slo", "priority", "speculative", "dependency"],
        );
        assert_ne!(key(&files, &other).unwrap(), key_);
        // A stale key at the same path is rejected rather than read.
        assert!(CachedTrace::open(&cache, "another key").unwrap().is_none());
        // A rewritten trace changes size or mtime, and so the key.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let body = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, body.replace(",3,", ",4,")).unwrap();
        assert_ne!(key(&files, &schema_).unwrap(), key_);
        // A truncated file is rejected too.
        let bytes = std::fs::read(&cache).unwrap();
        std::fs::write(&cache, &bytes[..bytes.len() - 8]).unwrap();
        assert!(CachedTrace::open(&cache, &key_).unwrap().is_none());
    }

    /// The whole in-memory load from the cache equals the parse: every row,
    /// the releases, the source ids and the resolved dependency edges.
    #[test]
    fn a_cached_load_equals_the_parsed_load_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        for (path, schema) in fixtures(dir.path()) {
            let capacity = || CapacityLimit::parse(Some(2)).unwrap();
            let [parsed, _, reader] = frontends(&path, &schema, &cache_dir, capacity);
            let n = parsed.expected_count();
            assert_eq!(reader.expected_count(), n);
            for index in 0..n {
                assert_eq!(
                    *reader.scheduled_requests.get(index),
                    *parsed.scheduled_requests.get(index),
                    "{} row {index}",
                    path.display()
                );
                let id = RequestId(index as u32);
                assert_eq!(
                    reader.source_identities.request_source_id(id),
                    parsed.source_identities.request_source_id(id)
                );
            }
            for index in 0..n {
                assert_eq!(reader.releases.get(index), parsed.releases.get(index));
            }
            for session in 0..parsed.source_identities.session_source_ids().len() as u32 {
                assert_eq!(
                    reader.source_identities.session_source_id(session),
                    parsed.source_identities.session_source_id(session)
                );
            }
            // The release topology the cache maps is the one the parse builds.
            let cached = reader.cached.as_ref().unwrap();
            let graph = super::super::release_graph(
                parsed.scheduled_requests.parsed(),
                &parsed.source_identities,
            )
            .unwrap();
            assert_eq!(
                &cached.bytes()[cached.off_graph..cached.off_graph + cached.graph_len],
                &graph[..],
                "{}",
                path.display()
            );
        }
    }

    /// A cache that fails any check is ignored and rebuilt, never fatal.
    #[test]
    fn a_corrupt_cache_is_rebuilt_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let (path, schema) = dependency_tree(dir.path());
        let files = vec![path.clone()];
        let policy = Policy::On {
            dir: Some(cache_dir.clone()),
            rebuild: false,
        };
        let load = || {
            load_text(
                &files,
                &schema,
                ArrivalSchedule::saturated(),
                CapacityLimit::parse(None).unwrap(),
                &policy,
            )
            .unwrap()
        };
        let expected = load_typed(
            &files,
            &schema,
            ArrivalSchedule::saturated(),
            CapacityLimit::parse(None).unwrap(),
        )
        .unwrap()
        .plan_rows();
        load();
        let key_ = key(&files, &schema).unwrap();
        let cache = path_for(&files, &key_, Some(&cache_dir));
        let pristine = std::fs::read(&cache).unwrap();
        let off_rows = u64_at(&pristine, 32) as usize;
        let off_deps = u64_at(&pristine, 64) as usize;
        let corruptions: Vec<Box<dyn Fn(&mut Vec<u8>)>> = vec![
            // A record's session kind out of range.
            Box::new(move |bytes| bytes[off_rows + 80] = 0b110),
            // A record naming a profile that does not exist.
            Box::new(move |bytes| {
                bytes[off_rows + 72..off_rows + 76].copy_from_slice(&7u32.to_le_bytes())
            }),
            // Section offsets pointing anywhere.
            Box::new(|bytes| bytes[40..48].copy_from_slice(&u64::MAX.to_le_bytes())),
            Box::new(|bytes| bytes[56..64].copy_from_slice(&3u64.to_le_bytes())),
            // A dependency entry cut short.
            Box::new(move |bytes| {
                bytes[off_deps + 16..off_deps + 24].copy_from_slice(&1u64.to_le_bytes())
            }),
            // A string table's count larger than the file.
            Box::new(|bytes| {
                let at = u64_at(bytes, 40) as usize;
                bytes[at..at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
            }),
        ];
        for (case, corrupt) in corruptions.iter().enumerate() {
            let mut bytes = pristine.clone();
            corrupt(&mut bytes);
            std::fs::write(&cache, &bytes).unwrap();
            assert!(
                CachedTrace::open(&cache, &key_).map_or(true, |opened| opened.is_none()),
                "case {case} was accepted"
            );
            let frontend = load();
            assert!(
                frontend.cached.is_none(),
                "case {case} rebuilt from the parse"
            );
            assert_eq!(frontend.plan_rows(), expected, "case {case}");
            // ...and the rebuilt file is whole again.
            assert_eq!(std::fs::read(&cache).unwrap(), pristine, "case {case}");
        }
    }

    #[test]
    fn the_key_carries_the_layout_fingerprint_and_clear_removes_every_layout() {
        let dir = tempfile::tempdir().unwrap();
        let (path, schema) = tagged_sessions(dir.path());
        let files = vec![path];
        let key_ = key(&files, &schema).unwrap();
        assert!(key_.contains(&format!("layout {:016x}", layout_fingerprint())));
        let (rows, ids) =
            super::super::parse_rows::<TextGenerationDefinition>(&files, &schema).unwrap();
        let cache = path_for(&files, &key_, None);
        write(
            &cache,
            &key_,
            &rows,
            &ids,
            &super::super::release_graph(&rows, &ids).unwrap(),
        )
        .unwrap();
        // A cache left by an older layout of the same trace.
        let old = path_for(&files, "an older key", None);
        std::fs::copy(&cache, &old).unwrap();
        let unrelated = cache.with_file_name("other.0123456789abcdef.vstc");
        std::fs::copy(&cache, &unrelated).unwrap();
        let mut removed = clear(&cache).unwrap();
        removed.sort();
        let mut expected = vec![cache.clone(), old];
        expected.sort();
        assert_eq!(removed, expected);
        assert!(unrelated.exists());
    }

    #[test]
    fn the_cache_can_be_turned_off() {
        let dir = tempfile::tempdir().unwrap();
        let (path, schema) = tagged_sessions(dir.path());
        let files = vec![path];
        let frontend = load_text(
            &files,
            &schema,
            ArrivalSchedule::saturated(),
            CapacityLimit::parse(None).unwrap(),
            &Policy::Off,
        )
        .unwrap();
        assert!(frontend.cached.is_none());
        assert!(!dir.path().join(".trace_cache").exists());
    }
}
