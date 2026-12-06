# EngineMetrics

A zero-dependency curses TUI that shows **real-time inference-engine
metrics** for **vLLM**, **TensorFold**, **mlx-serve**, **oMLX** and **Splash** servers.
Like `htop` for your LLM engine.

```
╔══════════════════════════════════════════════════════════════════════╗
║                    TensorFold Performance Dashboard                  ║
║  Backend: tensorfold  Model: glm-5.3-flash  Host: 192.168.1.8:8100   ║
╚══════════════════════════════════════════════════════════════════════╝
  Status: OK (BUSY)
┌─ Live Throughput (delta-sampled) ──────────────────────────────────┐
│ Prefill PP (engine): 1,331 tok/s   avg 1,290                       │
│ Decode TG (engine):  62.7 tok/s   avg 58.4                         │
│ TG live (wall):      100.9 tok/s   avg 96.2                        │
│ Streams: decoding 1  prefilling 0  filling 0  paused 0  / max 4    │
│ PP 120s [1.33K]: [····▁▁▂▄█▆▅▄▃▂▁·]                                │
│ TG 120s [100.9]: [·····▄▅▆▇█▇▆▅▄▃·]                                │
└────────────────────────────────────────────────────────────────────┘
┌─ Live Cache ───────────────────────────────────────────────────────┐
│ Pool occupancy:  11.6%  [░░░░░░░░░░░░░░░░░░░░░░░░░░░]              │
│ Spill fill:  40.5%  [████████████░░░░░░░░░░]  51.8/128 GiB         │
│ RAM pool                          SSD spill tier (streaming)       │
│ Pool: 1.4M / 2.1M rows free 741K  Stored: 51.8 GiB (63 entries)    │
│ Kept prompts: 32 (3.0G)           Written: 5.8 GiB · 13 writes     │
│ Stream KV ratio: 0.0%             Loaded: 0.4 GiB · 41.3K tok      │
│ Context window: 1.0M              Restore p50/p95: 62.7 / 62.7 ms  │
│                                   Failures: 0 · Disk free: 1.69T   │
│ Restore 120s [8.5K]: [·····▄▅▆▇█▆▅▄▃·]                             │
└────────────────────────────────────────────────────────────────────┘
┌─ Averages (cumulative) ────────────────────────────────────────────┐
│ Avg Latency: 10.21s  (n=588)                                       │
│ Avg TTFT: 1.85s  (n=588)                                           │
│ MTP Acceptance: 48.9%  (70,755/144,736)                            │
│ Cache Hit (tokens): 75.4%  (1.4M/1.9M)                             │
└────────────────────────────────────────────────────────────────────┘
```

## Layout

```
engine_metrics.py      entrypoint: argparse + curses loop + backend dispatch
engines/
  __init__.py          registry (ENGINES) + detect_backend()
  common.py            HTTP, parsing, formatting, rate math, draw helpers
  vllm.py              vLLM backend
  tensorfold.py        TensorFold backend
  mlx_serve.py         mlx-serve backend
  omlx.py              oMLX backend
  splash.py            Splash backend
tests/render_test.py   headless single-frame render harness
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
| **TensorFold** | `backend: "tensorfold"` in `/health` | Live PP/TG (engine-time + wall-clock), 120s sparklines, stream states, shared-pool occupancy, kept prompts, MTP acceptance, TTFT/latency averages, cache-hit %, multi-prefill stats, SSD spill tier panel (stored/written/loaded/restored, fill bar via `--spill-cap`, restore p50/p95, failures, 120s restore sparkline) |
| **mlx-serve** | `mlx_serve:*` keys in `/metrics` (checked before `vllm:*` — mlx-serve emits both) | Live TG/PP (wall-clock, from `*_live` gauges that include in-flight slots), in-flight prefill progress bar, GPU util + memory footprint, model card (arch/quant/ctx/MTP/resident), 120s sparklines, prefix-cache hit rates, TTFT/latency averages, serial-decode reasons |
| **oMLX** | `engine_pool` in `/health` (fallback: `models_discovered` in `/api/status`) | Live TG from per-slot `tokens_per_second` (in-flight), native prefill progress bar with ETA (`processed`/`total`/`speed`), loaded-model cards (engine_type/ctx/size), memory pool + pressure levels, cache efficiency, engine cumulative TPS averages, device info (chip/GPU cores), custom-kernel availability |
| **Splash** | `splash_*` keys in `/metrics` | Live decode/prefill rates (engine gauges), scheduler state (decoding/prefilling/queued), detailed memory accounts (fixed/kv/states/hot_kv), KV cache pages/extents, disk cache usage + I/O, prefix-cache hit ratio, draft/MTP acceptance, latency percentiles (TTFT/ITL/decode gap), request totals |

Auto-detection can be overridden with `--engine {vllm,tensorfold,mlx-serve,omlx,splash}`.

## Install & run

Python 3.8+, stdlib only (curses, urllib, json, re). No pip installs.

```bash
python3 engine_metrics.py --host 192.168.1.8 --port 8100          # TensorFold
python3 engine_metrics.py --host localhost --port 8000            # oMLX / mlx-serve (auto-detected)
python3 engine_metrics.py --host localhost --port 8000 --engine omlx   # forced
```

| Flag | Default | |
|---|---|---|
| `--host` | `localhost` | Engine host |
| `--port` | `8100` | Engine port |
| `--engine` | `auto` | Force backend (`vllm` / `tensorfold` / `mlx-serve` / `omlx`) instead of auto-detect |
| `--interval` | `2` | Refresh seconds |
| `--window` | `15` | Rate-averaging window (samples) |
| `--spill-cap` | — | TensorFold spill-tier capacity in GiB; fallback for the `Spill fill` bar when `/health` has no `spill.gib` (the engine's configured `SPILL_GIB` is preferred) |

Keys: `q` quit · `r` reset uptime · `c` clear rate history/sparklines.

## How the TensorFold numbers are derived

TensorFold's counters are **cumulative** (finished requests), so the dashboard
delta-samples between polls:

- **PP (engine)** = Δ`prompt_tokens_total` / Δ`prefill_seconds_total` — engine-time
  prefill throughput of requests that *finished* in the window. Shows `—` when no
  request finished (honest gap, not a fake 0).
- **TG live (wall)** = Δ`completion_tokens_total` / Δwall-clock — the health
  completion counter **includes in-flight replies**, so this is the true live
  decode rate you feel in the terminal.
- **TG (engine)** = Δ`generation_tokens_total` / Δ`decode_seconds_total`.
- **Live cache** = (`pool_tokens` − `pool_free_tokens`) / `pool_tokens` — shared
  cache-pool occupancy — plus per-stream `kv_cache_usage_ratio` and `kept_prompts`.
- **MTP acceptance** = `accepted_total` / `drafted_total` — TensorFold counts
  drafted *tokens* (not rounds), so no vLLM-style ×k multiplier.
- **SSD spill tier** (patch 0088's disk cache, `/health` → `spill`; engines
  without it keep the old single-column panel): `Stored` is `stored_bytes`,
  `Written`/`Loaded` are cumulative `written_bytes`/`loaded_bytes` with
  `(+X/s)` wall-rate deltas between polls — hidden when the window had no
  progress (honest gap) and suppressed after an engine restart's negative
  delta. `Restored` tokens = `loaded_tokens`; `Restore p50/p95` are the
  engine's own restore-latency percentiles; failure counters and disk free
  round out the health picture. The `Spill fill` bar uses the engine's
  `/health` `spill.gib` (its configured `SPILL_GIB`); `--spill-cap GIB` is a
  fallback for older engines — never guessed. The
  `Restore 120s` sparkline samples restored tok/s exactly like the PP/TG ones.
- **Averages** = `request_latency_seconds` / `time_to_first_token_seconds`
  histogram sum ÷ count.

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
