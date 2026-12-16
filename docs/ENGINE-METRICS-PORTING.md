# Native TensorFold metric porting report

Date: 2026-12-15. Scope: evidence and implementation plan; no native engine changes or deployment were authorized in this task.

Sections 1–6 retain the initial investigation and its historical deployment
evidence. Section 7 records the canonical 1.4.2 consumer/card-dashboard update.
The native suite and two-Spark rollout are logged separately in
`<serving-stack-checkout>/REPORT.md`; the dashboard update changes no native
source, image, serving configuration or running container.

## Decision

Restore the previous cache/session snapshot telemetry, but integrate pool and scheduler measurements with the current canonical load ledger rather than resurrecting the retired rich `/health` schema wholesale. Most basic monitoring was a consumer-schema problem and is now repaired in EngineMetrics. Pool/session telemetry has real producer gaps.

A previous native implementation was found locally: the prior pr65-based engine fork contains the producer, publication hook, health serializer and Prometheus serializer. This is reusable code, not just an old dashboard fixture.

## Evidence and scope

| Item | Inspected value/source |
| --- | --- |
| Running API | `http://127.0.0.1:8100`, TensorFold `1.2.5`, execution backend `cuda`, model `DeepSeek-V4.1-Flash-TF` |
| Running image | `tensorfold-dsv41:1214-bob` |
| Upstream revision | `f212eeabde0fc2ac3234ca947a69cc7714abaca2` |
| Patched engine tree | `3dff1b16acee47e48410089373acb5ae9c7ee9b5` |
| Deployed-source reference, CURRENT below | `<ENGINE_CHECKOUT>/build/token-map-source/zig/src` |
| Prior-source reference, PRIOR below | `<PRIOR_ENGINE_CHECKOUT>/engine/zig/zig/src` |
| Prior recipe HEAD | `a903cb5fe3b4c91b2b17e2a1aaf5dc80a045ced0`; source evidence is the inspected local working tree, not an assertion that it is pristine |
| Current profile | `config/prod-nixlab1214.env`: 4 slots, context 262144, pool 524288 tokens, sessions enabled, RAM setting 256 MiB, disk budget 128 GiB, `TF_DSV41_PREFILL_PIECES=1` |

CURRENT is the deployed build checkout. This recipe's older `engine/zig` export must not be substituted for CURRENT when implementing the port.

Live HTTP probes, source inspection and a real generation request underpin this report. Other-engine comparisons come from the local EngineMetrics adapters, not fresh measurements of running vLLM/mlx-serve/oMLX servers. Proposed names below are design recommendations, not claims that those metrics already exist.

## 1. Available now: consume, do not reimplement

All Prometheus names in this report use the `tensorfold:` prefix unless explicitly stated otherwise.

| Capability | Current source | Status and semantic boundary |
| --- | --- | --- |
| Prompt/generated totals | `prompt_tokens_total`, `generation_tokens_total` | Live scrape verified; finished-request counters, not continuously committed scheduler work |
| Speculative acceptance/rounds | `mtp_drafted_total`, `mtp_accepted_total`, `decode_rounds_total` | Live verified; token acceptance is accepted/drafted; aliases must not be added again |
| Request counts | `requests_running`, `requests_waiting`; `lanes` | Live verified; lanes are capacity, not currently decoding streams |
| Current rates | `/health.live.decode_tokens_per_second`, `.prefill_tokens_per_second` | Live verified; CUDA decode is a fixed two-second rolling rate |
| Latency/TTFT/prefill/decode/TPOT | `request_latency_seconds`, `time_to_first_token_seconds`, `request_prefill_seconds`, `request_decode_seconds`, `request_time_per_output_token_seconds` histograms | Live verified; sum/count averages and buckets already exist. Bucket-delta percentiles are a consumer enhancement, not new engine instrumentation |
| Queue latency | `request_queue_seconds`; compatibility alias `request_queue_time_seconds` | Existing conditional instrumentation: `TENSORFOLD_PHASE_METRICS=1`; absent in the inspected live scrape. Do not call it a wholly new metric |
| Stream context fill | `kv_cache_usage_ratio{pool="..."}` | Live verified; stream token length/context window, not shared-pool occupancy |
| Device/process memory | `device_memory_bytes`, `device_memory_peak_bytes`, Linux `process_resident_*` | Live verified; device values are local to the serving rank. RSS is not the GB10 pair's complete physical footprint |
| Disconnect/preemption | `client_disconnections_total`; conditional `preemptions_total` | Disconnect counter live; preemption emission requires a producer value. Neither is a complete finish-reason breakdown |
| Identity/activity | `server_info`, `process_start_time_seconds`, `engine_parked`, `http_requests_active{route}`; `/v1/load` | Live verified; useful for reset detection and bounded API-route activity |
| Model/context/memory metadata | `/health`, `/v1/models`, `/v1/memory` | Live verified; current context is 262144 and lane count is 4 |

`/v1/metrics` aliases `/metrics`. `/memory` aliases `/v1/memory`. `/stats` and `/dashboard` return 404 on this deployment because `--dashboard` is not enabled. Enabling that flag is not a cache/session telemetry port.

References: CURRENT `server/metrics.zig` (`Metrics.note`, `noteQueue`, `tpotValue`, `render`), `server/status_routes.zig`, `server/load_metrics.zig`, `server/memory_routes.zig`, `core/lane_host_status.zig`.

### Interpretation fixes, not new metrics

- `requests_total{key,status}` counts HTTP replies, not model-generation completions. A latency histogram count measures instrumented completed requests, not every failure or rejected HTTP request.
- `request_decode_seconds` HELP currently reverses the rate description: seconds/tokens is time per token; tokens/seconds is a rate. Correct the HELP text when the native port is made.
- Response `tensorfold.tokens_per_second` and health live decode use different intervals. Do not expect equality with histogram-derived throughput.
- `request_time_per_output_token_seconds` is per-request TPOT: `(last-first)/(generated-1)`. It is not a histogram of individual token gaps (ITL).
- DeepSeek `serve_engine.zig:217-220` reports `memory.cache=0` unconditionally. This is not a session-cache occupancy measurement.
- Generic `prompt_cache_*`, `prompt_tokens_cached_total` and `prefix_cache_*` are conditional on generic prompt-cache capability. Their absence does not mean DeepSeek's separate paged-session cache is disabled.

## 2. Source-defined load metrics that are not published here

### A. Forwarding defect

CURRENT `core/lane_host.zig:166-177` already exposes `Engine.VTable.load = load.attach`. The following outer wrappers drop that optional callback:

- `families/deepseek_v41/vision_engine.zig:39-40`, both plain and holding vtables;
- `families/deepseek_v41/serve_engine.zig:351-354`, Recorder when token tracing is enabled.

The current model is vision-capable and is wrapped through `serve_engine.zig:201-207`. The observed `/v1/load` contains only server-owned identity/lane/HTTP activity fields; its optional request/work/capacity groups are absent.

**Port action:** forward attach and detach through both wrappers to the inner engine. The underlying host already implements publication. Do not add a competing ledger or claim the core host lacks support.

### B. Pool census is a separate missing integration

The existing serializer already defines:

- `kv_capacity_mode`, `lanes_free`;
- `kv_pool_capacity_tokens{pool="main"}`;
- `kv_pool_available_tokens`, `kv_pool_reclaimable_tokens`, `kv_pool_promised_tokens`;
- optional `kv_pool_run_available`.

Corresponding JSON lives under `/v1/load.capacity`, including `capacity.pools[]`.

**Port action:** connect DeepSeek's paged pool to the existing capacity/pool publication contract. Forwarding `.load` alone does not create that census.

### C. Round-planner work accounting is another separate gap

Existing names are `scheduler_tokens_total{mode="prefill_compute|prefill_cache|decode"}` and `prefill_busy_seconds_total`; JSON equivalents are `/v1/load.tokens` and `busy_us`.

CURRENT `core/lane_host_load.zig:167-169` deliberately omits work when `h.rounds != null`: mixed-stream rounds have no single ordinary prompt pass to attribute the work/time to. This profile enables the round planner.

**Port action:** publish actual computed/restored/committed tokens and shared-forward busy time at the round-planner boundary. Count batched engine time once, not once per request sharing the round. Do not claim that fixing forwarding also fixes work accounting.

References: CURRENT `core/load_ledger.zig` (`Producer.publish`, `publishPool`), `core/lane_host_load.zig` (`attach`, `publish`, `work`, `poolChanged`, `capacity`), `server/load_metrics.zig:30-49,73-110,114-128`.

## 3. Previous native telemetry available to port

### Reusable implementation and ownership pattern

PRIOR contains all four parts:

| Part | Prior source |
| --- | --- |
| Telemetry value types | `core/engine_api.zig`: `CacheStreams`, `SpillStatus`, `CacheStatus`, `CacheSource` |
| Family producer | `families/deepseek_v41/sessions_gpu.zig`: `cacheStatus()` |
| Publication | `core/lane_host.zig`: `cache_source`, `cache_status`, `publishCache()` |
| Real HTTP serialization | `server/status_routes.zig`: `cacheFields()`; `server/metrics.zig`: `cacheMetrics()` |

The old family producer reads CPU-side bookkeeping. The engine thread builds a value snapshot, adds stream-state counts, then publishes under the host mutex. HTTP reads the snapshot; it does not traverse mutable session collections or synchronize CUDA. Preserve this ownership model when adapting it to CURRENT.

### Pool, retained sessions and stream state

| Previous exported information | Current backing data | Port decision |
| --- | --- | --- |
| `pool_tokens` | `sessions.Pool.npages * page` | Use existing `kv_pool_capacity_tokens`, at page granularity |
| `pool_free_tokens`, derived `pool_used_tokens` | `Pool.freePages()` versus `Pool.available()` | These are different: physical free pages versus unreserved logical admission room, including split-KV residue constraints. Use `available()` for the canonical availability contract; keep physical free explicitly named if exported |
| `pool_kept_tokens` | Entry-only page ownership; current pool has `entryOnlyBytes()` | No interchangeable token accumulator was established. Add exact accounting if tokens are needed; do not divide heterogeneous state bytes by a guessed bytes/token |
| `kept_prompts` | `Store.ram_count`, separate disk-only records | Restore a RAM-entry gauge; do not count disk-only entries as RAM-resident prompts |
| `kept_bytes` | `Store.bounded_total` and separately `Pool.entryOnlyBytes()` | Export bounded snapshot bytes separately from session-held KV-page bytes. Do not use RAM entry count times a single assumed state size |
| `streams.decoding/prefilling/filling/paused` | Current admitted/job/stream lifecycle state | Publish counts on the engine thread. Preserve prior lifecycle semantics; running/waiting counts are not a complete replacement |
| `streams.max`, `context_length` | `Info.lanes`, `Info.context_window` | Already available; no new instrumentation required |
| `multi_prefill.chunks/pieces/rows` | Current round/piece planner | No concrete matching native HTTP export was found in the scoped sources. Define and count logical pieces/shared forwards/processed rows explicitly, rather than inventing them from request totals |

Current backing references: CURRENT `sessions/store.zig:72-83` and `resident()`, `sessions/store_ram.zig`, `sessions/pool.zig` (`freePages`, `available`, `entryOnlyBytes`), DeepSeek `sessions_gpu.zig` and its round/prefill adapter.

### NVMe/spill measurements

The previous serializer exported the following actual families, not just JSON fields. Standard-unit names can be reused; the budget and restore histogram names explicitly marked proposed are preferable to old GiB/percentile-only gauges.

| Previous measurement | Current backing or missing producer | Recommended contract |
| --- | --- | --- |
| `spill.gib` / `spill_gib` | `Disk.opts.budget` | **Proposed:** `spill_budget_bytes`; bytes, not a GiB-valued gauge |
| Entries and stored bytes | Live `Disk.recs`, `Rec.size`, `Rec.live` | Restore `spill_entries`, `spill_stored_bytes` as actual local file census |
| Budget fill | `Disk.used` sums `Rec.charge`, which can differ from physical `Rec.size` under split-rank accounting | **Proposed:** `spill_charged_bytes`; budget fill is charged/budget. Show physical file bytes and filesystem free space separately |
| Written operations/bytes | `Disk.stats.writes`, `bytes_written` | Restore `spill_written_total`, `spill_written_bytes_total` |
| Loaded operations/bytes | `Store.stats.hits_disk`, `Disk.stats.bytes_read` | Restore `spill_loaded_total`, `spill_loaded_bytes_total`; successful logical restores and physical I/O bytes are different quantities |
| Loaded tokens | No current successful-restore token accumulator found | Port the former accumulator; increment once per successful logical restore, not for each underlying delta/base file read; export `spill_loaded_tokens_total` |
| Restore p50/p95 | Old `Store.restoreLatency()`; current `restore_ns` is only a cumulative duration | **Proposed:** `spill_restore_seconds` histogram with sum/count/buckets; derive percentiles from buckets. Do not calculate percentiles from a duration sum |
| Write/CRC/load/unfit failures | Prior dedicated counters absent from current store stats | Restore `spill_write_failed_total`, `spill_crc_failed_total`, `spill_load_failed_total`, `spill_load_unfit_total` at their actual decision/failure sites |
| Filesystem free space | Prior `Disk.freeBytes()`; no current published producer | Restore `spill_disk_free_bytes`, sampled on tier/maintenance work, not during each HTTP scrape |

PRIOR `cacheMetrics()` also converted JSON restore milliseconds to Prometheus seconds. Preserve unit correctness during the port.

CURRENT references: `sessions/disk.zig:104-147,371-372,405-429`; `sessions/disk_charge.zig:1-12`; `sessions/store.zig:72-83,333-358`; `sessions/store_ram.zig:83`.

`Disk.stats.bad` aggregates invalid/foreign/bad-file handling. It is not a substitute for write failures, CRC-specific failures, restore errors or restore-unfit decisions. Keep those classifications separate.

The old live-record scan and filesystem sampling should not run on the decode hot path at every scheduler event. Maintain O(1) counters where state changes, or publish expensive census at an explicit bounded cadence. HTTP should only serialize the resulting snapshot.

## 4. Useful additions informed by other monitored engines

These comparisons describe the contracts consumed by EngineMetrics. They do not assert identical scheduling semantics across engines.

| Priority | Useful capability / comparison | Current TensorFold status | Recommended action |
| --- | --- | --- | --- |
| P0 | Real compute/cache/decode work rates, like mlx-serve live counters and vLLM prompt-source accounting | Existing load schema; forwarding blocked and planner accounting incomplete | Complete the producer integration above before deriving utilization or cache efficiency |
| P0 | KV and session pressure, like vLLM pool/prefix-cache and oMLX memory/cache panels | Pool schema exists; DeepSeek session snapshot missing | Restore the prior snapshot, use existing canonical pool names, and expose separate RAM/KV/NVMe budgets and residency |
| P1 | TTFT/E2E/TPOT p50/p90/p99, as in the vLLM panel | Histograms already exported | Consumer-only enhancement: preserve buckets and compute window percentiles. Existing bucket resolution limits precision |
| P1 | Queue latency and reasons, like vLLM wait/preemption panels | Queue histogram exists behind `TENSORFOLD_PHASE_METRICS`; reasons are not exported | Consume the conditional histogram first. **Proposed:** bounded wait-reason gauges/counters with explicitly exclusive reasons |
| P1 | In-flight prefill progress/ETA, like oMLX `processed/total/speed/eta` and mlx-serve expected/live prompt tokens | Partial native fill progress exists; optional `/stats` can expose `fill_prompt_tokens`, `fill_tokens_left`, `fill_run` or `fill_unknown` when supplied | Reuse existing progress before adding anything. Integrate accurate planner progress; derive ETA only for a defined workset with a measured rate. No request-id metric labels |
| P1 | True ITL, like vLLM `inter_token_latency_seconds` | TPOT exists; true ITL histogram does not | **Proposed:** `inter_token_latency_seconds`. Define observation at actual token delivery, including batching/burst semantics; do not rename TPOT |
| P1 | Generation outcomes/errors, like vLLM finish-reason and older TensorFold errors/rejections | HTTP status counts/disconnects exist; no complete generation outcome family | **Proposed:** `requests_finished_total{reason="stop|length|cancelled|error"}` plus bounded rejection/error classes, counted once at terminal transition |
| P1 | Speculative effectiveness beyond acceptance | Drafted/accepted/round totals exist; per-request speculative response fields exist | Show window tokens/round from existing counters. **Proposed:** bounded per-position verified/accepted counters and depth distribution if they help tune DSpark; distinguish MTP from lookup/copy draft sources |
| P1 | Memory-floor/admission headroom for this tight GB10 profile | Device-held/peak exists; not a measured floor/headroom census | **Proposed:** actual admission floor/headroom gauges and rejection classes from existing memory checks; never infer headroom from process RSS alone |
| P2 | Rank/transport health for TP=2 | Local memory and HTTP identity exist; no full rank telemetry surface | **Proposed:** static `rank_info`, rank-local memory, TP wait/timeout/error counters and coarse phase timings. Prefer an existing bounded phase source over timing every collective |
| P2 | Tool/compute traffic, like vLLM tool-call traffic | Tool/compute receipts and phase/request logs exist, but no stable aggregate metric family | **Proposed:** low-cardinality tool/compute outcome counters; distinguish emitted external calls from built-in executed calls and runner cells |
| P3 | Hardware utilization, like mlx-serve GPU-utilization display | No corresponding reliable native value established here | Use a real NVIDIA/node collector if required. Do not invent utilization or MFU from tokens/s, allocated bytes or theoretical FLOPs |

Comparator sources: EngineMetrics `engines/vllm.py` (`COUNTERS`, `HISTOGRAMS`, positional/finish/wait/prompt-source sampling), `engines/mlx_serve.py` (`MLX_KEYS`, prefill progress and serial-decode reasons), `engines/omlx.py` (`_slots`, activity prefill/generation state). Existing conditional request-phase/request-log instrumentation should be checked before proposing duplicate counters.

## 5. Implementation order and acceptance

1. **Restore attachment:** forward `.load` through vision and recorder wrappers. Prove attach/detach and request ledger transitions through the actual wrapped engine. Do not change inference behavior or disable vision/recording as a workaround.
2. **Publish pool census:** connect the existing canonical capacity/pool contract. Exercise admission, reservations, retained prefixes, eviction, cancellation and split-KV fragmentation; ensure available/reclaimable/promised are distinct and never double-counted.
3. **Port the old session snapshot:** preserve engine-thread ownership, add current store/disk fields, restore failures/loaded-token/latency accounting, and publish RAM/NVMe state without scrape-time I/O. Use actual current accounting rather than copying obsolete field accesses.
4. **Instrument round-planner work:** count computed/restored tokens and shared-forward busy time exactly once. Validate cold versus resumed prompts and concurrent prefills; no cached-token or batch-time double counting.
5. **Consume existing optional detail:** queue phases, latency buckets, fill progress, disconnects and tokens/round. Add genuinely new ITL/outcome/transport metrics only with defined intervals and consumers.

Required acceptance scenarios for an engine port:

- Cold prompt, RAM resume, NVMe resume and a history rewrite: distinguish cache hit, restored logical tokens, physical I/O and computed prompt tokens.
- Cancellation during queue/prefill/decode and forced restore/write failure in an isolated fixture: one terminal outcome and the correct bounded failure class, with no leaked reservations.
- Disk-budget eviction and filesystem pressure: charged budget use, actual file bytes and filesystem free space remain independent.
- Two ranks with split KV: logical token capacity is not naively summed across ranks; physical memory/I/O are explicitly rank-local. A head-only scrape must not claim to measure the worker.
- Short and long streaming output: first-token, per-request TPOT, true ITL and end-to-end timing are distinct; histogram `+Inf` equals count and buckets remain cumulative.
- New process/counter reset/unsupported metric: dashboards discard rate baselines and display unknown rather than fabricated zero.
- Vision and optional token recording enabled: telemetry survives wrappers without changing token output. Qualify on a separate candidate image before any serving rollout.

Metric labels must be bounded enums or static topology. Do not label by request/chat IDs, prompt hashes, arbitrary tool names, error messages, filesystem paths or API secrets. Expose unsupported groups as absent. Keep counter `_total`, duration `_seconds`, memory `_bytes` and ratio `[0,1]` conventions.

## 6. Completed dashboard remediation and exercised evidence

The authorized implementation changed only EngineMetrics, its local shortcut, its regression/render helpers and documentation. No engine source, image, model, profile or running rank was changed.

- Detection accepts health backend values only when they are registered engine names, otherwise detects `tensorfold:*`; native `cuda` no longer causes registry lookup failure.
- Sampling uses current native counters and `/health.live`, preserves labelled stream ratios, uses `/v1/memory` for context, and leaves missing measurements unknown.
- Shared-pool and session/multi-prefill detail are not substituted from unrelated values. The retired `--spill-cap` option and old health/spill panel have been removed.
- The shortcut forwards caller options after its defaults.
- Seven deterministic HTTP/rate regression tests passed.
- The actual shortcut was exercised with auto-detection, overridden interval/window, clear/reset/quit keys, and at 120x50 and 80x24 terminals. Smaller-terminal rows clip; no scrolling feature was added.
- A real no-thinking generation returned 28 prompt and 128 generated tokens. Repaired sampler deltas were exactly 28/128, 107 drafted, 106 accepted, 22 rounds and one timed completion. The actual TUI displayed BUSY and live rates during that request and exited cleanly.

This verifies the dashboard repair, not a native telemetry port, performance qualification or new engine deployment.

## 7. Canonical 1.4.2 dashboard repair

The paginated raw-metric view has been replaced by one card dashboard in
`engines/tensorfold.py`. The existing shared box, bar, two-column and sparkline
helpers are reused. Narrow terminals stack columns and scroll the same cards;
wide terminals show paired values. Tab/numbered/Left–Right page navigation and
the raw family-to-page renderer have been removed.

Implemented:

- **Live Throughput:** PP and TG use `/health.live` directly during a request.
  Completed-request counter jumps are never substituted for missing live rates.
  Server zero remains zero; unavailable/stale rates remain gaps. Completed PP/TG
  retain a separate rolling request-time window. Active stream counts, generated
  tokens, canonical nested prefill progress, stable-workset ETA, live scheduler
  work deltas and 120-second live-rate sparklines remain distinct.
- **Live Cache & SSD Spill:** logical pool used/available/reclaimable/promised,
  charged/budget fill, physical stored bytes/files, session RAM entries/bounded
  bytes/KV bytes, RAM/NVMe resumes, eviction/drop counts, write/restore operations,
  token/byte counts, pending/active I/O, restore/write histogram latencies,
  write/CRC/load/unfit failures, recovery outcomes and filesystem free space.
  Restore-token and write-byte rates have separate reset-safe sparklines.
- **Latency & Speculation:** lifetime histogram mean/p50/p90/p99 for TTFT, E2E,
  ITL, TPOT and queue time. Source/position acceptance uses matching
  accepted/verified populations, not proposals; unverified positions have no
  ratio. MTP accepted/drafted remains separate.
- **Work & Requests / Ranks, Resources & Vision:** logical totals, outcomes,
  errors/cancellations, prefill work/backlog, tool emission, device/RSS/floor/
  headroom, resource sample age, graph/Engram/TP summaries, startup phases,
  capabilities and independently authenticated worker/vision targets.
- `engines/tensorfold_data.py` supports explicit rank selection. Head logical
  totals default to rank 0; optional worker session/device/spill samples select
  rank 1; the Python vision exporter has no artificial rank label. These physical
  values are not summed across ranks. Missing metrics remain unknown.
- `engine_metrics.py` retains responsive asynchronous target polling and
  clear/reset/quit behavior; only vertical dashboard scrolling remains.

Verification:

- `python3 -m unittest discover -s tests -p 'test_*.py' -v`: **20 tests PASS**.
  Numerical/behavioral regressions cover live-rate independence and zero/missing
  precedence, rank-local accounting, canonical nested workset ETA, histogram
  populations, counter resets and independently authenticated targets.
  Obsolete presentation/page/source-wording assertions were deleted rather than
  re-pinned to new labels.
- Actual `engine_metrics.py` ran under curses in PTYs at **120×50** and **80×24**
  against a controlled local HTTP replay. It displayed decode **80 tok/s** while
  the completed generation counter stayed at **100**, prefill **1,800 tok/s**
  with workset progress, and idle **0 tok/s** despite a completed-counter jump
  from **100 to 300**. These are replay scenario values, not new GPU measurements.
- The actual TUI displayed head RAM/SSD data, restore/write sparklines, and
  separate authenticated rank-1 and vision summaries. `End`/`Home`, uptime reset,
  history clear and clean `q` exit passed in both sizes.
- Throwaway bounds/reachability checks exercised **120×50**, **80×24**,
  **160×60**, **40×10** and **20×5** without off-screen writes. Captured native
  `/metrics` and `/v1/load` data were also rendered; historical producer timestamps
  correctly mark those unmodified receipts stale.
- CLI `--help` and the existing `~/vllmdash.sh` entrypoint were inspected; the
  shortcut already uses this worktree and needs no change. Runtime remains
  stdlib-only; the PTY emulator was isolated in an ephemeral `uv` environment.
- **Live-engine limit:** `127.0.0.1:8100/health` was unreachable during this
  update; Docker listed the vision sidecar but no running head container.
  No serving pair was started, stopped or restarted, and no new live GPU
  generation was claimed. Earlier live-engine rate and SSD evidence above/in the
  recipe report remains historical.

