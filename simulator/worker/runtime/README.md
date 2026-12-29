# The ledger worker

`LocalWorker` serves whole requests on one replica. It will replace `workers/iter/` step by step; until then no preset selects it.

| Part | Decides or does | To add a policy |
|---|---|---|
| `../schedule/` | what a step computes | a function `fn(&mut Draft, &Rules)` in its own file |
| `../schedule/order/`, `budget.rs`, `victim.rs`, `reserve/` | which request first, how much of it, who gives way, how much memory a start needs | one more value of the same type |
| `../cache/` | which retained prefix is dropped first | one scoring function |
| `place.rs` | the rank of a new request | one more variant |
| `../../ledger/` | nothing: it checks what fits and keeps the books | never |
| `exec.rs`, `record.rs`, `local_worker.rs` | model input, request records, the step loop | never |

`build.rs` reads the config once and refuses every option it does not support yet, by name (`refuse_unsupported`). The worker writes no KV
or prefix-cache log yet.

## Where it differs from `workers/iter/` on purpose

1. A batch that ends at the instant a request arrives is settled first, so the request is placed by the load after it.
2. Decode rows count against the row budget. The old worker runs every decode and only shrinks the prompts' share.
3. When decodes lack memory, a retraction undoes the evictions tried before it. The old worker empties the prefix cache first.
4. The peak that running requests grow to is exact. The old worker samples it from 8 requests on and can miss it.
5. A retained prefix always yields to what this step's decodes add and to the resume points of running requests. The old worker applies
   this only when a request starts or, for bounded reservations, when a decode allocates.
6. With a whole-output reservation, no more requests run on a rank than a step has rows, as vLLM requires of its configuration. The old
   worker has no such limit.
7. An order that reads the prefix cache reads it when it decides. The old worker keeps the hit found on arrival and only lowers it.

`against_old.rs` runs random loads through both workers and compares every step; `speed.rs` times a step with long queues.
