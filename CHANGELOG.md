# Changelog

All notable changes to EngineMetrics are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project is not
versioned with SemVer — releases are tagged in git.

## Unreleased

### Added
- **NemoChonk backend (`engines/nemochonk.py`).** Monitors MiaAI-Lab's `nemochonk-engine`
  (NemoChonk-Flash-422B FITQ2 3.5 bpw, TP=2 on 2x DGX Spark). The engine emits `vllm:*`
  compat counters plus its own `nemochonk_*` natives, so detection is ordered before the
  `vllm` branch — otherwise the vLLM panel renders against a metric set it was not built
  for and reports MTP, cached tokens and the paged pool as zero or absent. Panels: live
  TG/PP wall-clock with 120 s sparklines, paged KV pool (tokens and 256-token pages from
  `/health`, which carries no Prometheus equivalent), prefix-cache restored share and
  query hit rate, MTP=3 acceptance with copy-draft as a separate zero-cost source, slot
  occupancy, and a device/sm/ctx card from `/health` + `/props`.
  `vllm:prompt_tokens_total` includes cache-restored tokens on this engine (90 % of prompt
  tokens on a warm box), so computed prefill is charted as
  `prompt_tokens_total - prompt_tokens_cached_total` with the total on its own row rather
  than silently inflating PP. Latency percentiles and τ-per-round render `N/A`: the engine
  publishes no histograms and no round counter. Scrape is rank 0 only — rank 1 and the
  vision encoder expose no metrics endpoint, and `vision: false` on rank 0 is expected.
- **SSD tier panel in the Sushi backend.** Shows the on-disk prefix-cache footprint, write
  MB/s with a 120 s sparkline, the cumulative total split by cache kind
  (`ssm`/`kv`/`spec`/`qsa`/`meta`), stored vs write-failed bytes, evicted bytes and ops, and
  prefix-cache tier hits (`hot`/`ssd`/`held`) with an ssd-hits/s rate. The tier size is
  measured from allocated filesystem blocks, not apparent file size — Sushi's pack files are
  sparse and `st_size` overstates real usage by roughly 3x. The bar is volume usage from
  `statfs`, because Sushi publishes no capacity gauge; the retired `--spill-cap` option is
  not reintroduced. Read bytes are **not** displayed because Sushi publishes no read-byte
  counter; the panel says so rather than substituting a number.
- **`.gitignore` for local runtime state** — `data/`, `runs/` and the personal
  `enginemetrics*.sh` wrappers are no longer committed by accident.
- **Sushi engine backend** (`engines/sushi.py`, engine key `sushi`). Sushi is an
  mlx-serve fork that renamed its native namespace from `mlx_serve:` to `sushi:`
  while still emitting the `vllm:*` compat counters, so auto-detection previously
  fell through to the vLLM backend and surfaced only a fraction of the surface.
  Detection now tests the `sushi:` prefix before `mlx_serve:` and `vllm:`. The
  backend reads `sushi:prefill_tokens_total` as the prefill numerator — using
  `vllm:prompt_tokens_total` overstates prefill by roughly the cache-restore
  share, which on a warm session is the large majority of prompt tokens — and
  surfaces GPU utilisation/clock, footprint, speculative-decoding acceptance per
  drafter mode, prefix-cache tier hits (`hot`/`ssd`/`held`) and expert-stream
  activity. Absent metrics render as `N/A` rather than a fabricated `0`.
  `engines/vllm.py` and `engines/mlx_serve.py` are unchanged.
- **TensorFold data layer split out** into `engines/tensorfold_data.py`: metric-name
  resolution, rank/worker targeting and asset provenance now live apart from the
  rendering code in `engines/tensorfold.py`, so engine-schema drift can be handled
  without touching panels.
- **Per-field fallback across TensorFold engine generations.** Older native builds
  publish a flat `/health` (`pool_*`, `kept_*`, `spill.*`, `graphs.*`); newer ones
  publish a nested `/health` (`live`, `memory`, `status`, `model`) with no pool,
  session or spill series. Canonical `tensorfold:*` Prometheus families are read
  first, with per-field fallback, so one build of the dashboard serves both.
- **Optional worker and vision exporters** via `--worker-metrics-url` and
  `--vision-metrics-url`, each with its own bearer key file
  (`--metrics-key-file`, `--worker-metrics-key-file`, `--vision-metrics-key-file`).
  No implicit probing of a rank or sidecar: if a URL is not supplied, the panel is
  reported as not configured rather than guessed.
- **Single-card TensorFold dashboard, no pages**: Live Throughput, Live Cache & SSD
  Spill, Latency & Speculation, Work & Requests, and Ranks, Resources & Vision, with
  pool/SSD fill bars and 120-second throughput/restore/write sparklines. Small
  terminals scroll the same dashboard.
- **Porting contract** in `docs/ENGINE-METRICS-PORTING.md`: metric names, units,
  panel rules, and the rule that unsupported groups are reported as absent.
- Test suites `tests/test_tensorfold.py` and `tests/test_tensorfold_suite.py`
  covering sampling, derivations, targets and optional-exporter configuration
  (20 tests total, stdlib `unittest`, no live server required).

### Removed
- The Sushi backend's cumulative-averages panel — lifetime means that barely move — in
  favour of the SSD tier panel.

### Changed
- Headless render harness `tests/render_test.py` slimmed to drive the shared
  rendering path rather than duplicating it.
- `--host`/`--port` and backend auto-detection hardened: `tensorfold:*` keys select
  the TensorFold backend, and an execution backend string such as `cuda` is no
  longer mistaken for an engine name.

### Fixed
- **Missing measurements are never fabricated.** Fields the engine does not expose
  render as `N/A` or a rate gap; an observed zero renders as zero. Previously some
  panels could substitute a related value (for example stream context fill for
  logical pool occupancy), which read as a real measurement.
- Rate math is delta-sampled, so a stalled or restarted engine no longer reports a
  cumulative average as a live rate.

## 0.2

- vLLM backend: full delta-sampled dashboard with mlx-serve/oMLX parity and
  p50/p90/p99 latency percentiles; SSD spill-tier panel with two-column Live Cache,
  fill bar and restore sparkline.

## 0.1

- Initial release: real-time vLLM and TensorFold performance dashboard TUI.
