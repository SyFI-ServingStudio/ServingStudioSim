# L7: Typed request families

A request family (text generation, text to image, ...) is a Rust type parameter, not an enum carried through the run. The frontend, `Flow`,
`RequestStore` and the workers of one run all share one `Definition` type. The only dispatch on a runtime kind is `LoadedTrace`, at startup.

The frontend parses nine families. Only text generation has workers: `LoadedTrace::into_current_text_frontend` refuses every other family before the
bridge or any model is built.

Code: `simulator/engine/src/common/request.rs`, `simulator/engine/src/common/request_family/`, `simulator/src/sim/frontend/`.

## A request

```text
Request<Definition>
├── core: RequestCore           # id, actual arrival, SLO bounds, scheduling priority
└── definition                  # the work asked for; immutable, owned by the family

ActiveRequest<Definition>
├── request                     # core + definition
├── progress                    # Definition::Progress
├── lifecycle                   # admitted, completed, stage
└── telemetry                   # output times, prefix hit, retractions
```

- `RequestDefinition` ties a family to its own `Progress` and completion rule, so "enough output tokens" cannot end a diffusion request.
- `RequestCore` holds only facts every family has. Token counts belong to `TextGenerationDefinition`.
- `RequestCore.arrival_time` is the time the replay released the request, not the time in the trace.
- A family names the media it takes with concrete types (`ImageExtent`, `VideoExtent`, `AudioExtent`).

A definition that can belong to a session carries a `SessionInput`:

| Variant | Meaning |
|---|---|
| `Standalone` | no session, no prefix |
| `Session` | session id, the session's first declared arrival, the declared prefix length, and optionally another session to read the prefix from |
| `PinnedPrefix` | no session; the first `prefix_tokens` tokens are resident by declaration (the `prefix_len` column) |

A declared session prefix is a requirement, not a hit. L5 decides how much of it is resident and recomputes the rest (`L5.md` §3.2). A pinned prefix
always hits.

## Families

| Trace kind | Definition | Completion unit |
|---|---|---|
| `text_generation` | `TextGenerationDefinition` | output token |
| `image_to_text` | `ImageToTextDefinition` | output token |
| `video_to_text` | `VideoToTextDefinition` | output token |
| `audio_to_text` | `AudioToTextDefinition` | output token |
| `text_to_image` | `TextToImageDefinition` | generation step |
| `text_to_video` | `TextToVideoDefinition` | generation step |
| `text_to_speech` | `TextToSpeechDefinition` | generation step |
| `image_to_video` | `ImageToVideoDefinition` | generation step |
| `omni_generation` | `OmniGenerationDefinition` | tokens of each output |

`OmniGenerationDefinition` holds ordered lists of `OmniInputSegment` and `OmniOutputSpec`, for a model that natively takes or makes mixed media in one
request. A model with one fixed direction uses its directional family.

## From trace to request

A config names an exact `input_file_format` and adds columns with `input_file_tags`. The format fixes the family; it is never guessed from column
names, and one file holds one family. `req-frontend` checks and parses the rows, and `frontend/schema.rs` turns each into a
`ScheduledRequest<Definition>`:

| Field | Holds |
|---|---|
| `definition` | the work |
| `slo` | TTFT, TPOT and E2E bounds, each optional; durations, not timestamps |
| `scheduling` | priority |
| `release` | `ReleaseMetadata`: id, trace arrival, session and its tool wait |

`ReplayScheduler` sees only release facts, so pacing cannot depend on the work a request asks for. It combines three independent choices: when a unit
becomes eligible (`ArrivalSchedule`), how many units may be active (`CapacityLimit`), and whether a round waits for the round before it
(`SessionDependency`, set by the trace). Their rules, with cross-session edges and idle caps: `simulator/src/sim/README.md`.

Where each tag goes, and who reads it:

| Tag | Stored in | Read by |
|---|---|---|
| `session` | `ReleaseMetadata` and `SessionInput` | replay, session-age admission, the KV prefix cache |
| `dependency` | the release graph | replay |
| `speculative` | `DecodingStrategy` of the text definition | the speculative worker |
| `slo` | `RequestCore.slo` | the `request_slo` log only; no admission policy |
| `priority` | `RequestCore.scheduling` | nothing |

In `request_slo`, a null SLO column means the trace declared no such bound, and a null prefix hit means admission never resolved a prefix; 0 is a real
miss.

## RequestStore

`RequestStore<Definition>` finds a request by its dense id in O(1). A slot is empty until the request is released, and slots are opened as ids are
released, so the store grows with the run and not with the trace. Two id lists, in arrival and in first-admission order, let periodic scans visit
only the requests that arrived or were admitted.

## Add a family

1. Define `Definition`, `Progress` and the completion rule in `simulator/engine/src/common/request_family/<direction>.rs`. Keep family fields out of
   `common/request.rs`.
2. Implement `TraceDefinition` for it in `simulator/src/sim/frontend/schema.rs`, and add its variant to `LoadedTrace`.
3. Write the L5 workers and the L6 `Flow<Definition>` for that type.
4. Narrow the `LoadedTrace` variant to that flow, as `into_current_text_frontend` does for text.

Pacing, session causality and admission policies are separate from the family: change `ReplayScheduler` or the admission policy, not the definitions.
