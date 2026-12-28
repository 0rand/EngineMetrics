# EngineMetrics

A zero-dependency curses TUI that shows **real-time inference-engine
metrics** for **vLLM**, **TensorFold**, **mlx-serve**, **oMLX**, **Splash** and
**NemoChonk** servers. Like `htop` for your LLM engine.

Native TensorFold monitoring uses `/health.live` for current rates, `/metrics`
for canonical request/work/session/spill telemetry, `/v1/load` for active prefill
progress, and `/v1/memory` for context sizing. Missing measurements display as
`N/A` or a rate gap; an observed zero stays zero.

TensorFold uses **one card dashboard, no pages**: Live Throughput, Live Cache &
SSD Spill, Latency & Speculation, Work & Requests, and Ranks, Resources & Vision.
Pool/SSD fill bars and 120-second throughput/restore/write sparklines expose
activity without a raw metric dump. Small terminals scroll the same dashboard;
stream context fill is never substituted for logical-pool occupancy.

## Layout

```
engine_metrics.py      entrypoint: argparse + curses loop + backend dispatch
engines/
  __init__.py          registry (ENGINES) + detect_backend()
  common.py            HTTP, parsing, formatting, rate math, draw helpers
  vllm.py              vLLM backend
  tensorfold.py        TensorFold backend (rendering + panels)
  tensorfold_data.py   TensorFold sampling: metric names, rank targets, provenance
  mlx_serve.py         mlx-serve backend
  omlx.py              oMLX backend
  splash.py            Splash backend
  nemochonk.py         NemoChonk backend (nemochonk-engine, 2x DGX Spark TP=2)
docs/
  ENGINE-METRICS-PORTING.md   porting contract: metric names, units, panel rules
  vllm-parity-plan.md         vLLM feature-parity plan
tests/
  render_test.py              headless single-frame render harness
  test_tensorfold.py          TensorFold sampling + derivation tests
  test_tensorfold_suite.py    targets, provenance, optional-exporter tests

```

## Why

vLLM ships a full Prometheus `/metrics` endpoint. **TensorFold does not (yet)** — it
exposes a partial `tensorfold:*` metric surface plus a rich JSON `/health`. **mlx-serve**
emits both `vllm:*` compat counters and its own `mlx_serve:*` natives. **oMLX**
(omlx-server) has no Prometheus at all — it exposes a JSON admin API with per-slot
in-flight telemetry. **Splash** exposes rich `splash:*` Prometheus metrics with live
decode/prefill rates, detailed memory accounts, KV cache state, and disk cache telemetry.
This dashboard works with **all five**, auto-detected, so you keep one monitoring tool
across engines. Where engines only expose cumulative counters, it delta-samples between
polls to derive live rates — no agent, no exporter, no dependencies.

## Supported backends

| Backend | Detection | What you get |
|---|---|---|
| **vLLM** | `vllm:*` keys in `/metrics` | Live PP/TG (engine-time + wall-clock, delta-sampled), 120s sparklines, batch shape (tokens/step), KV occupancy + pool tokens, prefix-cache hit rates (live + cumulative), MTP/spec acceptance with τ and per-position decay, ITL/TTFT/E2E/queue latency with p50/p90/p99 percentiles, preemption warnings, finish-reason accounting, scheduler fairness gauges, tool-call traffic profile, model card from `cache_config_info` |
| **TensorFold** | `tensorfold:*` keys in `/metrics`; execution backends such as `cuda` are not engine names | Server-live PP/TG, active prefill progress/ETA, completed-request windows, 120s sparklines, logical-pool bars, session RAM/KV and NVMe spill/recovery/I/O, latency p50/p90/p99, source/position speculation, request/work/error totals, rank-local resources and optional worker/vision exporters |
| **mlx-serve** | `mlx_serve:*` keys in `/metrics` (checked before `vllm:*` — mlx-serve emits both) | Live TG/PP (wall-clock, from `*_live` gauges that include in-flight slots), in-flight prefill progress bar, GPU util + memory footprint, model card (arch/quant/ctx/MTP/resident), 120s sparklines, prefix-cache hit rates, TTFT/latency averages, serial-decode reasons |
| **oMLX** | `engine_pool` in `/health` (fallback: `models_discovered` in `/api/status`) | Live TG from per-slot `tokens_per_second` (in-flight), native prefill progress bar with ETA (`processed`/`total`/`speed`), loaded-model cards (engine_type/ctx/size), memory pool + pressure levels, cache efficiency, engine cumulative TPS averages, device info (chip/GPU cores), custom-kernel availability |
| **Splash** | `splash_*` keys in `/metrics` | Live decode/prefill rates (engine gauges), scheduler state (decoding/prefilling/queued), detailed memory accounts (fixed/kv/states/hot_kv), KV cache pages/extents, disk cache usage + I/O, prefix-cache hit ratio, draft/MTP acceptance, latency percentiles (TTFT/ITL/decode gap), request totals |
| **NemoChonk** | `nemochonk_*` keys in `/metrics` (checked before `vllm:*` — the engine emits both) | Live TG/PP wall-clock with 120s sparklines, computed prefill separated from cache-restored tokens, paged KV pool (tokens + 256-token pages from `/health`), prefix-cache restored share and query hit rate, MTP=3 acceptance plus zero-cost copy-draft, slot occupancy, device/sm/ctx model card. No latency percentiles or τ-per-round: the engine publishes no histograms and no round counter, so those render `N/A` |

Auto-detection can be overridden with `--engine {vllm,tensorfold,mlx-serve,omlx,splash,nemochonk}`.

## Verified against

The TensorFold backend is developed and measured against a live
**DeepSeek-V4.1-Flash-1214** deployment on **2x NVIDIA DGX Spark (GB10)** at
`TP=2` over RoCE — a 552B MoE with a 1M context in 2x128 GB unified memory.
See [deepseek-v41f-1214-tensorfoldzig-2xSparks-MiaAI-Micachi](https://github.com/0rand/deepseek-v41f-1214-tensorfoldzig-2xSparks-MiaAI-Micachi)
for the serving recipe that this dashboard observes.

Measured on that stack, `tensorfold.sample()` populates **52 of 54** fields.
What it reads, live, from the running engine:

| panel value | source | observed |
|---|---|---|
| logical KV pool capacity | `kv_pool_capacity_tokens` | 2,097,152 tokens |
| KV pool available | `kv_pool_available_tokens` | 2,008,320 tokens |
| NVMe session-tier budget | `spill_budget_bytes` | 137,438,953,472 B (128 GiB) |
| NVMe session-tier used | `spill_stored_bytes` | 10,718,191,616 B |
| session RAM entries | `session_ram_entries` | 21 |
| live decode rate | `/health.live` | 106 tok/s (matches a 4-way bench aggregate) |
| device footprint | `device_bytes` | 109.4 GB |
| cumulative cached prompt tokens | `cached_tokens_total` | 1,680,832 |

Two fields stay `N/A` because the engine does not emit them —
`prompt_cache_bytes` and `prompt_cache_states`. They are reported as absent
rather than inferred, substituted or zero-filled: an observed zero means zero,
and a missing measurement means missing.

Engine generations differ in *where* this telemetry lives. Older native builds
expose a flat `/health` with `pool_*`, `kept_*`, `spill.*` and `graphs.*` keys;
newer ones expose a nested `/health` with `live`/`memory`/`status` but publish no
pool/session/spill series at all. The backend reads the canonical `tensorfold:*`
Prometheus families first and falls back per field, so the same build works
across both — but a thin engine cannot be made rich by the dashboard. See
`docs/ENGINE-METRICS-PORTING.md` for the porting contract.

The NemoChonk backend is developed and measured against a live
**NemoChonk-Flash-422B-A24B FITQ2 3.5 bpw (Derisked)** deployment on the same
**2x NVIDIA DGX Spark (GB10)** at `TP=2` over RoCE, served by
[MiaAI-Lab/nemochonk-engine](https://github.com/MiaAI-Lab/NemoChonk-Engine)
on a 2,000,128-token paged KV pool. Observed live:

| panel value | source | observed |
|---|---|---|
| decode rate | Δ`vllm:generation_tokens_total` / wall | 50.9 tok/s single stream |
| computed prefill | Δ(`prompt_tokens_total` − `prompt_tokens_cached_total`) | 284.3K tokens lifetime |
| cache-restored share | `nemochonk_prompt_tokens_cached_total` / `prompt_tokens_total` | 90.1 % (2.6M / 2.9M) |
| paged pool | `/health` `kv_used_tokens` / `kv_capacity_tokens` | 71.9K / 2.0M tokens |
| page census | `/health` `kv_used_pages` / `kv_total_pages` | 281 / 7,813 (256 tok/page) |
| MTP acceptance | `nemochonk_mtp_accepted_total` / `_drafted_total` | 68.2 % cum, 53.8 % live |
| copy-draft tokens | `nemochonk_copy_draft_accepted_total` | 15.0K |

`vllm:prompt_tokens_total` on this engine counts cache-restored tokens, so using
it directly as the prefill numerator overstates real compute ~10x on a warm box —
the backend charts computed and total prefill on separate rows rather than hiding
the difference. Latency percentiles and τ-per-round are permanently `N/A` unless
Mia adds histograms and a round counter; the scrape is rank 0 only, because rank 1
and the vision encoder expose no metrics endpoint.


## Install & run

Python 3.8+, stdlib only (curses, urllib, json, re). No pip installs.

```bash
python3 engine_metrics.py --host <HEAD_NODE_IP> --port 8100          # TensorFold
python3 engine_metrics.py --host localhost --port 8000            # oMLX / mlx-serve (auto-detected)
python3 engine_metrics.py --host localhost --port 8000 --engine omlx   # forced
```

| Flag | Default | |
|---|---|---|
| `--host` | `localhost` | Engine host |
| `--port` | `8100` | Engine port |
| `--engine` | `auto` | Force backend (`vllm` / `tensorfold` / `mlx-serve` / `omlx` / `splash` / `nemochonk`) instead of auto-detect |
| `--interval` | `2` | Refresh seconds |
| `--window` | `15` | Rate-averaging window (samples) |
| `--worker-metrics-url` | unset | Optional worker HTTP(S) exporter; never the binary TP/RPC port |
| `--vision-metrics-url` | unset | Optional vision HTTP(S) exporter; never the encoder RPC port |
| `--api-key-file` | unset | Head API bearer token file |
| `--metrics-key-file` | unset | Shared optional exporter bearer token file |
| `--worker-metrics-key-file` / `--vision-metrics-key-file` | unset | Per-exporter token override |

Keys: `q` quit · `r` reset uptime · `c` clear rate history/sparklines.
TensorFold: `↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`, `Home`/`End` scroll the cards.
No Tab, Left/Right or numbered pages.

```bash
python3 engine_metrics.py --engine tensorfold --host 127.0.0.1 --port 8100 --interval 1
# Optional exporters; provide a reachable URL (for example via an SSH tunnel).
python3 engine_metrics.py --engine tensorfold --host 127.0.0.1 --port 8100 \
  --worker-metrics-url http://127.0.0.1:18101/metrics \
  --vision-metrics-url http://127.0.0.1:18951/metrics \
  --metrics-key-file "$HOME/.local/state/dsv41-tensorfold/metrics-key"
```

## How the TensorFold numbers are derived

- **Live prefill/decode** read `/health.live.prefill_tokens_per_second` and
  `decode_tokens_per_second` directly. CUDA decode is a fixed two-second rolling
  rate; prefill reports the latest completed prefill piece while it is recent.
  Neither requires a finished request. Server zero remains zero even when
  completed counters jump. Missing/stale live rates show gaps, **never** a
  completed-counter fallback presented as live throughput.
- **Active prefill** uses `/v1/load.prefill_progress`. It prefers the scheduler's
  own piece offsets — `sched_done_tokens` / `sched_total_tokens`, exported by recipe
  patch 9006 — and falls back to the `fill_at`-derived `processed_tokens` /
  `total_tokens` when those are absent, so engines without the patch keep working.
  **Why the preference matters:** on CUDA the `fill_at` path is frozen — `fill_at`
  is advanced only by the steps prefill path, and the CUDA serve path never sets
  `opts.steps`, so `processed_tokens` reads 0 for the whole prompt and the bar
  never moves. The scheduler values advance. They are *scheduled* tokens, not
  *computed* tokens; the two track closely but are not identical.
  `fill_unknown` describes the `fill_at` path and does not suppress a
  scheduler-driven bar. ETA requires positive progress within the same process,
  revision and total; idle, unknown, reset or changing worksets have no ETA.
- **Completed PP/TG** uses rolling deltas of `tensorfold:prompt_tokens_total`
  over `request_prefill_seconds_sum`, and `generation_tokens_total` over
  `request_decode_seconds_sum`. These are tokens per summed request-second,
  not GPU compute utilization or cluster wall throughput. Prompt counts can
  include restored/cached tokens. No elapsed-time progress produces a gap.
- **Speculation** keeps MTP `accepted/drafted` separate from source/position
  `accepted/verified`. Unverified positions have no acceptance ratio.
  Compatibility aliases and follower logical counters are never added.
- **Latency** shows lifetime averages and p50/p90/p99 interpolated from matching
  histogram buckets. TTFT, E2E, queue, true inter-token gaps (ITL), and per-request
  average output-token time (TPOT) remain separate populations.
- **Stream fill** is the maximum labelled `kv_cache_usage_ratio` value.
  It measures stream tokens against the context window, not shared-pool use.
- **Shared pool**, when exported, reads `kv_pool_capacity_tokens`,
  `kv_pool_available_tokens`, `kv_pool_reclaimable_tokens` and
  `kv_pool_promised_tokens`. Distinct pool series are summed, not overwritten.
- **Prompt cache** reads conditional `prompt_cache_states/bytes` and
  `prompt_tokens_cached_total`. DeepSeek's paged-session store is separate;
  absent generic prompt-cache metrics do not mean session caching is disabled.
- **Session RAM / NVMe** uses `session_ram_entries`, `session_bounded_bytes`,
  `session_kv_bytes`, resumes by `tier`, evictions/drops, and canonical `spill_*`
  gauges/counters. SSD fill is **charged/budget**, not stored/budget; physical
  stored bytes, filesystem free space, successful restore tokens, physical read
  bytes, writes, pending/active I/O, recovery outcomes and failures stay distinct.
  Restore/write sparklines use successful restored tokens/s and written bytes/s.
  These counters are process-local: recovered files can exist with zero writes
  in the current process. Head and optional worker values stay rank-local.
- **Memory** reads device-held/peak gauges, falling back to `/health.memory`.
  These are rank-local allocations, not the pair's physical-memory footprint.
  Context sizing comes from `/health.context.window` or `/v1/memory`.
- **Missing/reset data**: unavailable counters stay `N/A`; undefined ratios and
  rate baselines show gaps. A counter reset, process-instance change or failed
  scrape discards the previous rate baseline.

`/v1/metrics` aliases `/metrics`. `/v1/load` exposes native load-ledger groups
only when the family publishes them. `/stats` and `/dashboard` require the
server's `--dashboard` flag; they are not needed by this monitor.

The legacy top-level `/health` stream/pool/spill protocol and `--spill-cap`
option have been removed. A configured disk capacity cannot establish stored
bytes, restore rates or cache hits; unsupported session/spill and multi-prefill
detail is shown as `N/A` rather than inferred.

Run the isolated monitoring regressions and the live render harness:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 tests/render_test.py tensorfold 127.0.0.1 8100
```

The local `vllmdash` wrapper forwards arguments after its defaults, so options
such as `vllmdash --interval 1 --window 10` override them.


## How the vLLM numbers are derived

vLLM ships a full Prometheus surface (~60 metric families). The dashboard
delta-samples the cumulative counters between polls — the same technique as the
TensorFold backend, no agent or exporter needed:

- **TG live (wall)** = Δ`vllm:generation_tokens_total` / Δwall-clock.
- **TG (engine)** = Δ`generation_tokens_total` / Δ`request_decode_time_seconds_sum`.
- **PP (wall / engine)** = Δ`prompt_tokens_total` over Δwall-clock or
  Δ`request_prefill_time_seconds_sum`; **PP computed** uses
  `request_prefill_kv_computed_tokens` (prefix-cache restores excluded).
- **Batch shape** = Δ`iteration_tokens_total_sum` / Δ`iteration_tokens_total_count`
  — average tokens per engine step.
- **Spec decode** = Δaccepted / Δdraft_tokens (rate), 1 + Δaccepted / Δdrafts (τ),
  Δdraft_tokens / Δdrafts (k); per-position decay from the
  `*_per_pos_total{position=N}` counter pairs. Cumulative fallbacks shown when
  the window has no drafts.
- **Latency** = histogram Δsum / Δcount for window averages (TTFT, ITL,
  time/token, E2E, queue); **percentiles** from `_bucket` deltas with linear
  interpolation inside the bucket.
- **Cache** = `kv_cache_usage_perc` gauge × `kv_cache_size_tokens` from
  `cache_config_info` labels (pool row); token/query hit rates from
  `prompt_tokens_cached_total` and `prefix_cache_{hits,queries}_total` deltas.
- **Honest gaps**: `—` when a window has no progress (idle engine, no finished
  requests) or when counters went backwards (engine restart). Never a fake 0.

## How the mlx-serve numbers are derived

mlx-serve emits `vllm:*` compat counters **plus** `mlx_serve:*` natives. The
dashboard uses the natives where they're strictly better:

- **TG live (wall)** = Δ`mlx_serve:generation_tokens_live` / Δwall-clock — a gauge
  that includes in-flight slots, so this is the true live decode rate you feel in
  the terminal (mlx-serve has no decode-seconds counter, so no engine-time TG).
- **PP (wall)** = Δ`mlx_serve:prefill_tokens_total` / Δwall-clock — counts only
  prefill tokens actually computed (prefix-cache restores excluded), the correct
  prefill tok/s numerator.
- **Prefill progress** = `mlx_serve:prefill_tokens_live` / `mlx_serve:prefill_tokens_expected`
  — a live bar for the in-flight prefill; `idle` when nothing is prefilling.
- **Model card** = first `loaded` entry in `/v1/models` (arch, quant, ctx, MTP,
  resident bytes). Shows red `NOT LOADED` when the idle-evictor has unloaded
  everything.
- **Prefix cache** — token hit rate = `mlx_serve:prefix_cache_tokens_total` /
  `vllm:prompt_tokens_total`; query hit rate = `vllm:prefix_cache_hits_total` /
  `vllm:prefix_cache_queries_total`.
- **Averages** = `vllm:*` histogram sum ÷ count (E2E, TTFT, prefill, decode).
- **Serial decode** = `mlx_serve:decode_serial_total{reason=...}` breakdown
  (top 3 non-zero reasons) — why batched decode fell back to serial.
- **GPU / footprint** = `mlx_serve:gpu_utilization_pct` and `mlx_serve:memory_mb`
  (phys_footprint), plus `mlx_active_bytes` / `mlx_cache_bytes` / `ngram_warm_bytes`.

## How the oMLX numbers are derived

oMLX (omlx-server v0.7+) has **no Prometheus endpoint** — it exposes a JSON admin
API. The key insight: `/api/status` totals are **finished-request counters** (zero
delta during an in-flight stream), but `/admin/api/activity` carries per-slot
in-flight telemetry:

- **TG live** = Σ `generating[].tokens_per_second` across all loaded models —
  engine-computed instantaneous rate per in-flight slot.
- **Prefill progress** = `prefilling[].processed / .total` with engine-computed
  `.speed` and `.eta` — a native progress bar, no delta-sampling needed.
- **Averages** = `avg_prefill_tps` / `avg_generation_tps` from `/api/status`
  (engine cumulative).
- **Memory** = `model_memory_used/max` pool bar + `memory_pressure` block
  (current/soft/hard, `pressure_level` colored ok/warn/critical).
- **Cache** = `cache_efficiency` and `total_cached_tokens`/`total_prompt_tokens`.
- **Models** = `/v1/models/status` (loaded, engine_type, context length, sizes).
- **Device** = `/admin/api/device-info` (chip, GPU cores, memory) and
  `custom_kernels` availability from `/api/status`.

## How the Splash numbers are derived

Splash exposes rich `splash:*` Prometheus metrics with live engine gauges and detailed
telemetry. Key metrics:

- **Decode TG (live)** = `splash_decode_tokens_per_second` — engine-computed instantaneous
  decode rate (gauge, not delta-sampled).
- **Prefill PP (live)** = `splash_prefill_tokens_per_second` — engine-computed instantaneous
  prefill rate (gauge).
- **Scheduler** = `splash_scheduler_decoding` / `prefilling` / `queued` / `waiting_resources` /
  `waiting_prefix` — live scheduler state gauges.
- **Memory** = `splash_memory_current_bytes` / `limit_bytes` / `headroom_bytes` / `peak_bytes`,
  plus `splash_memory_pressure{state=...}` (normal/warning/critical) and detailed accounts
  (`splash_memory_account_bytes{account=...,measure=...}` for fixed/kv/states/hot_kv/etc.).
- **KV cache** = `splash_kv_active_bytes` / `allocated_bytes` / `pages_active` /
  `pages_allocated` / `free_allocated_pages` / `extents_active`.
- **Disk cache** = `splash_disk_used_bytes` / `capacity_bytes` / `read_bytes_total` /
  `written_bytes_total` / `written_last_hour_bytes` / `written_last_day_bytes`, plus
  `splash_disk_writes_gated{state=...}` (no/budget/closed).
- **Prefix cache** = `splash_cache_token_hit_ratio` (0-1), `splash_cache_hits_total` /
  `cold_misses_total`, `splash_cache_reused_tokens_total` / `prompt_tokens_total`.
- **Draft/MTP** = `splash_draft_acceptance_ratio` (0-1), `splash_drafted_tokens_total` /
  `accepted_draft_tokens_total`.
- **Latency** = `splash_ttft_p50_milliseconds` / `p95`, `splash_itl_p50_milliseconds` / `p95`,
  `splash_decode_gap_p50_milliseconds` / `p99`.
- **Requests** = `splash_requests_submitted_total` / `completed_total` / `cancelled_total` /
  `failed_total` / `timed_out_total`.

## Notes

- Works over plain HTTP to any reachable engine endpoint (LAN or SSH-tunneled).
- Sparklines are session-local (last 120 s while the TUI runs), `·` marks gaps.
- Handles engine down/restart gracefully (auto re-detects backend, waits).
- Tested against: vLLM (OpenAI-compatible serving), TensorFold on 2× DGX Spark
  (GB10) serving GLM-5.3-Flash NVFP4 with native MTP3, mlx-serve on Apple M5 Max
  serving Qwen3.8-Flash-Next 4-bit with MTP, oMLX (omlx-server v0.7) on Apple
  M5 Max serving Qwen3.6-35B-A3B / Qwen2.5-7B, Splash on Apple M5 Max serving
  Qwen4-35B-A3B with native MTP.

## License

MIT
