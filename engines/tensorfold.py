"""TensorFold cards: server-live rates, logical head work and rank-local RAM/NVMe."""

from collections import deque
import curses
import textwrap
import time

from .common import (
    COLOR_DIM, COLOR_GOOD, COLOR_RED, COLOR_TITLE, COLOR_VALUE, COLOR_WARN,
    draw_bar_row, draw_box_end, draw_box_start, draw_row, draw_two_col_row,
    fetch_json, fetch_metrics_labeled, format_bytes, format_num, format_speed,
    format_uptime, prune_rate_hist, sparkline,
)
from .tensorfold_data import (
    PREFIX, Target, counter_rate as _counter_rate, feature_states, freshness,
    histograms, label_key, metric as _metric, number as _number, population, rates,
    same_instance,
)

COUNTERS = {
    "prompt_tokens_total": "prompt_tokens_total",
    "generation_tokens_total": "generation_tokens_total",
    "cached_tokens_total": "prompt_tokens_cached_total",
    "drafted_total": "mtp_drafted_total", "accepted_total": "mtp_accepted_total",
    "rounds_total": "decode_rounds_total",
    "prefill_seconds_total": "request_prefill_seconds_sum",
    "decode_seconds_total": "request_decode_seconds_sum",
    "latency_seconds_total": "request_latency_seconds_sum",
    "completed_requests": "request_latency_seconds_count",
    "ttft_seconds_total": "time_to_first_token_seconds_sum",
    "ttft_requests": "time_to_first_token_seconds_count",
}
SCALARS = (
    "requests_running", "requests_waiting", "lanes", "lanes_free",
    "generation_tokens_running", "prompt_cache_states", "prompt_cache_bytes",
    "kv_pool_capacity_tokens", "kv_pool_available_tokens", "kv_pool_reclaimable_tokens",
    "kv_pool_promised_tokens", "session_ram_entries", "session_bounded_bytes", "session_kv_bytes",
    "session_evictions_total", "session_drops_total", "session_covered_drops_total",
    "spill_budget_bytes", "spill_charged_bytes", "spill_stored_bytes", "spill_entries",
    "spill_written_total", "spill_written_bytes_total", "spill_loaded_total",
    "spill_loaded_tokens_total", "spill_loaded_bytes_total", "spill_restores_active",
    "spill_writes_pending", "spill_write_failed_total", "spill_crc_failed_total",
    "spill_load_failed_total", "spill_load_unfit_total", "spill_disk_free_bytes",
)


def sample(host, port, *, url=None, headers=None, diagnostics=True, timeout=1.5, rank=0):
    """One target only; optional exporters never probe the head or binary RPC port."""
    flat, raw, model = fetch_metrics_labeled(host, port, keep_buckets=True,
                                             url=url, headers=headers, timeout=timeout)
    health = memory = load = {}
    if diagnostics and not flat.get("_error"):
        health = fetch_json(host, port, "/health", timeout=timeout, headers=headers) or {}
        memory = fetch_json(host, port, "/v1/memory", timeout=timeout, headers=headers) or {}
        load = fetch_json(host, port, "/v1/load", timeout=timeout, headers=headers) or {}
    health = health if isinstance(health, dict) else {}
    memory = memory if isinstance(memory, dict) else {}
    load = load if isinstance(load, dict) else {}
    identity = next((labels for labels, value in raw.get(PREFIX + "server_info", []) if value == 1), {})
    starts = tuple((label_key(labels), value) for labels, value in raw.get(PREFIX + "process_start_time_seconds", []))
    s = {
        "t": time.time(), "_error": flat.get("_error"), "_series": raw, "_rank": rank,
        "_model": health.get("model") or identity.get("model") or model,
        "_backend": health.get("backend") or identity.get("backend"),
        "_instance": identity.get("instance") or load.get("instance") or starts or None,
        "_status": health.get("status", "unreported"), "_load": load,
    }
    for key, name in COUNTERS.items():
        s[key] = _metric(raw, name, rank)
    for key in SCALARS:
        s[key] = _metric(raw, key, rank)
    if s["lanes"] is None:
        s["lanes"] = _number(health.get("max_batch_size"))
    live = health.get("live") or {}
    live = live if isinstance(live, dict) else {}
    s["live_prefill"] = _number(live.get("prefill_tokens_per_second"))
    s["live_decode"] = _number(live.get("decode_tokens_per_second"))
    s["connections"] = _number(live.get("connections"))
    if s["requests_waiting"] is None:
        s["requests_waiting"] = _number(live.get("waiting"))
    context = health.get("context") or {}
    s["context_length"] = _number(context.get("window")) if isinstance(context, dict) else None
    if s["context_length"] is None:
        s["context_length"] = _number(memory.get("context_window"))
    device = health.get("memory") or {}
    device = device if isinstance(device, dict) else {}
    for key, canonical, legacy, fallback in (
        ("device_bytes", "device_held_bytes", "device_memory_bytes", "active"),
        ("device_peak_bytes", "device_peak_bytes", "device_memory_peak_bytes", "peak"),
    ):
        s[key] = _metric(raw, canonical, rank)
        if s[key] is None:
            s[key] = _metric(raw, legacy, rank)
        if s[key] is None:
            s[key] = _number(device.get(fallback))
    s["kv_ratios"] = [(dict(key), value) for key, value in population(s, "kv_cache_usage_ratio", rank).items()]
    s["kv_ratio_max"] = max((value for _, value in s["kv_ratios"]), default=None)
    return s


def _live_rate(cur, kind):
    # Never present a completed-request counter jump as an in-flight rate.
    return _number(cur.get("live_" + kind))


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _num(value):
    return format_num(value) if value is not None else "N/A"


def _bytes(value):
    return format_bytes(value) + "B" if value is not None else "N/A"


def _seconds(value):
    return f"{value:.3g}s" if value is not None else "N/A"


def _percent(value):
    return f"{100 * value:.1f}%" if value is not None else "N/A"


def _get(cur, name):
    return cur.get(name) if name in cur else _metric(cur.get("_series", {}), name, cur.get("_rank", 0))


def _pop(cur, name):
    return population(cur, name, cur.get("_rank", 0))


def _sum(values):
    return sum(values.values()) if values else None


def _label(values, name, value):
    selected = [v for key, v in values.items() if dict(key).get(name) == value]
    return sum(selected) if selected else None


def _counts(cur, family, label):
    values = _pop(cur, family)
    def scope(key):
        labels = dict(key)
        others = [str(value) for name, value in key if name not in ("rank", label)]
        return "/".join(others + [labels.get(label, "?")])
    return " ".join(f"{scope(key)} {_num(value)}" for key, value in sorted(values.items())) or "N/A"


def _hist_text(stats):
    if not stats:
        return "N/A"
    def ms(value):
        return f"{value * 1000:.3g}" if value is not None else "N/A"
    return (f"avg {ms(stats['mean'])} | 50/90/99 {ms(stats['p50'])}/{ms(stats['p90'])}/"
            f"{ms(stats['p99'])} ms")


def _acceptance(cur, accepted, verified, label):
    bottom = _pop(cur, verified)
    def scope(key):
        labels = dict(key)
        return labels.get("source", "?") + ":p" + labels[label] if label == "position" else labels.get(label, "?")
    # Unverified positions have no acceptance ratio; do not flood the card with N/A slots.
    return " ".join(f"{scope(key)} {_percent(value / bottom[key])}"
                    for key, value in sorted(_pop(cur, accepted).items()) if bottom.get(key)) or "N/A"


def prefill_progress(cur, prev):
    """Canonical workset gauges; ETA only when identity, revision and total stay fixed."""
    def fields(s):
        load = s.get("_load", {})
        progress = load.get("prefill_progress") or {}
        # Patch 9006 exposes the scheduler's own piece offsets as sched_done_tokens /
        # sched_total_tokens. Prefer them: on CUDA fill_at stays frozen because the CUDA
        # serve path never enables the steps path, so the fill_at-derived processed_tokens
        # reads 0 for the whole prompt and the bar never moves. Older engines without the
        # patch keep working through the fallback below.
        sched_total = progress.get("sched_total_tokens")
        sched_done = progress.get("sched_done_tokens")
        use_sched = sched_total is not None and sched_done is not None
        return {
            "total": _number(sched_total if use_sched
                             else progress.get("total_tokens", _get(s, "prefill_total_tokens"))),
            "processed": _number(sched_done if use_sched
                                 else progress.get("processed_tokens", _get(s, "prefill_processed_tokens"))),
            "remaining": None if use_sched else _number(progress.get("left_tokens")),
            "revision": _number(progress.get("workset_revision", _get(s, "prefill_workset_revision"))),
            # fill_unknown describes the fill_at path; it must not suppress a bar that is
            # being driven by the scheduler source.
            "unknown": load.get("fill_unknown") is True and not use_sched,
        }
    current = fields(cur)
    total, processed, remaining = (current[k] for k in ("total", "processed", "remaining"))
    if remaining is None and total is not None and processed is not None and total >= processed:
        current["remaining"] = remaining = total - processed
    if not same_instance(cur, prev) or current["unknown"]:
        return current, None
    before = fields(prev)
    old = before["processed"]
    if (before["unknown"] or any(value is None for value in (total, processed, remaining, current["revision"], old))
            or total <= 0 or current["revision"] != before["revision"] or total != before["total"]
            or processed > total or processed + remaining != total
            or cur["t"] <= prev["t"] or processed <= old):
        return current, None
    return current, remaining / ((processed - old) / (cur["t"] - prev["t"]))


def handle_key(key, state, height=24):
    """Scroll one dashboard on small terminals; there are no separate pages."""
    if key in (curses.KEY_DOWN, ord("j")):
        state["scroll"] = state.get("scroll", 0) + 1
    elif key in (curses.KEY_UP, ord("k")):
        state["scroll"] = max(0, state.get("scroll", 0) - 1)
    elif key in (curses.KEY_NPAGE, ord(" ")):
        state["scroll"] = state.get("scroll", 0) + max(1, height - 4)
    elif key == curses.KEY_PPAGE:
        state["scroll"] = max(0, state.get("scroll", 0) - max(1, height - 4))
    elif key == curses.KEY_HOME:
        state["scroll"] = 0
    elif key == curses.KEY_END:
        state["scroll"] = 10 ** 9
    else:
        return False
    return True


def draw(stdscr, cur, prev, history, start_time, host, port, interval, model_name,
         rate_hist=None, *, state=None, targets=None):
    state = state if state is not None else {}
    targets = targets if targets is not None else {"head": (cur, prev, 0)}
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    width = max(1, width - 1)  # Avoid the curses bottom-right cell.
    stale_after = max(10, interval * 3)
    status = freshness(cur, stale_after=stale_after)
    fresh = status not in ("down", "pending") and not status.startswith("stale")
    if not fresh:
        prev = None
    rows = []

    def clean(value):
        return "".join(c if c.isprintable() else " " for c in str(value))

    def row(label, value, color=COLOR_VALUE):
        # Wrap inside cards, never hide long values or let one column bleed into another.
        text = f"{clean(label)} {clean(value)}".strip()
        for part in textwrap.wrap(text, max(1, width - 3), break_on_hyphens=False) or [""]:
            rows.append((draw_row, (0, "", part, width), {"value_color": color}))

    def two(ll, lv, rl, rv):
        if width < 119:
            row(ll, lv)
            row(rl, rv)
            return
        left = textwrap.wrap(f"{clean(ll)} {clean(lv)}", max(1, width // 2 - 3), break_on_hyphens=False)
        right = textwrap.wrap(f"{clean(rl)} {clean(rv)}", max(1, width - width // 2 - 3), break_on_hyphens=False)
        for i in range(max(len(left), len(right))):
            rows.append((draw_two_col_row, (0, width, "", left[i] if i < len(left) else "",
                                           "", right[i] if i < len(right) else ""), {}))

    def box(title):
        rows.append((draw_box_start, (0, width, title), {}))

    def end():
        rows.append((draw_box_end, (0, width), {}))

    def bar(label, ratio, suffix):
        if ratio is None or width < 55:
            row(label, f"{_percent(ratio)} {suffix}")
        else:
            color = COLOR_GOOD if ratio < .7 else COLOR_WARN if ratio < .9 else COLOR_RED
            rows.append((draw_bar_row, (0, label, ratio * 100, width, color), {"suffix": clean(suffix)}))

    def chart(label, points, unit):
        if any(value is not None for value in points):
            maximum = max(value for value in points if value is not None)
            # Keep the latest samples when the 120s window is wider than the terminal.
            row(label, f"[{sparkline(points[-max(1, width - len(label) - 26):])}] max {unit(maximum)}")

    stats = {(name, key): value for (name, key), value in histograms(cur).items()
             if dict(key).get("rank", str(cur.get("_rank", 0))) == str(cur.get("_rank", 0))}
    def hist(name):
        values = [value for (family, _), value in stats.items() if family == name]
        # A summary must not silently choose one outcome/source population.
        return _hist_text(values[0]) if len(values) == 1 else "N/A (multiple populations)" if values else "N/A"

    box("Live Throughput | server rates, not completed-counter deltas")
    pp = _live_rate(cur, "prefill") if fresh else None
    tg = _live_rate(cur, "decode") if fresh else None
    row("PP live (server):", f"{format_speed(pp)} tok/s", COLOR_GOOD)
    row("TG live (server 2s):", f"{format_speed(tg)} tok/s", COLOR_GOOD)
    first = history[0] if fresh and len(history) >= 2 else None
    completed_pp = _counter_rate(cur, first, "prompt_tokens_total", "prefill_seconds_total")
    completed_tg = _counter_rate(cur, first, "generation_tokens_total", "decode_seconds_total")
    row("Completed PP / TG:", f"{format_speed(completed_pp)} / {format_speed(completed_tg)} tok/request-s (window)")
    streams = _pop(cur, "stream_states")
    row("Streams:", f"decode {_num(_label(streams, 'state', 'decode'))} prefill {_num(_label(streams, 'state', 'prefill'))} "
        f"paused {_num(_label(streams, 'state', 'paused'))} | running {_num(cur.get('requests_running'))} "
        f"waiting {_num(cur.get('requests_waiting'))} / {_num(cur.get('lanes'))} lanes | "
        f"generated {_num(cur.get('generation_tokens_running'))}")
    progress, eta = prefill_progress(cur, prev)
    total, processed = progress["total"], progress["processed"]
    if (not progress["unknown"] and total and processed is not None and processed <= total
            and processed + (progress["remaining"] or 0) == total):
        bar("Prefill:", processed / total, f"{_num(processed)}/{_num(total)} tok | left {_num(progress['remaining'])} | ETA {_seconds(eta)}")
    else:
        row("Prefill:", "unknown workset" if progress["unknown"] else "idle" if total == 0 else "N/A")
    work_rates = rates(cur, prev, "scheduler_tokens_total")
    row("Logical work Δ:", " ".join(f"{mode} {format_speed(_label(work_rates, 'mode', mode))}"
                                    for mode in ("prefill_compute", "prefill_cache", "decode")) + " tok/wall-s")
    for label, column in (("PP 120s:", 1), ("TG 120s:", 2)):
        chart(label, [point[column] for point in (rate_hist or [])], lambda v: format_speed(v) + " tok/s")
    end()

    box("Live Cache & SSD Spill | head rank 0")
    capacity, available = cur.get("kv_pool_capacity_tokens"), cur.get("kv_pool_available_tokens")
    occupied = capacity - available if capacity is not None and available is not None and available <= capacity else None
    bar("Pool used:", _ratio(occupied, capacity), f"{_num(occupied)}/{_num(capacity)} tokens")
    budget, charged = cur.get("spill_budget_bytes"), cur.get("spill_charged_bytes")
    bar("SSD charged:", _ratio(charged, budget), f"{_bytes(charged)}/{_bytes(budget)} budget")
    modes = _pop(cur, "kv_capacity_mode")
    mode = "/".join(dict(key).get("mode", "?") for key, value in modes.items() if value == 1) or "N/A"
    two("Pool:", f"avail {_num(available)} reclaim {_num(cur.get('kv_pool_reclaimable_tokens'))} "
        f"promised {_num(cur.get('kv_pool_promised_tokens'))} ({mode})",
        "SSD stored:", f"{_bytes(cur.get('spill_stored_bytes'))} / {_num(cur.get('spill_entries'))} files")
    two("Session RAM:", f"{_num(cur.get('session_ram_entries'))} entries | bounded {_bytes(cur.get('session_bounded_bytes'))} "
        f"KV {_bytes(cur.get('session_kv_bytes'))}",
        "Writes:", f"{_num(cur.get('spill_written_total'))} ops / {_bytes(cur.get('spill_written_bytes_total'))} "
        f"pending {_num(cur.get('spill_writes_pending'))}")
    resumes = _pop(cur, "session_resumes_total")
    two("Resumes:", f"RAM {_num(_label(resumes, 'tier', 'ram'))} NVMe {_num(_label(resumes, 'tier', 'nvme'))}",
        "Restores:", f"{_num(cur.get('spill_loaded_total'))} ops / {_num(cur.get('spill_loaded_tokens_total'))} tok "
        f"/ {_bytes(cur.get('spill_loaded_bytes_total'))} | active {_num(cur.get('spill_restores_active'))}")
    two("Evict / drop:", f"{_num(cur.get('session_evictions_total'))} / {_num(cur.get('session_drops_total'))} "
        f"covered {_num(cur.get('session_covered_drops_total'))}", "Restore latency:", hist("spill_restore_seconds"))
    two("Stream context:", f"max {_percent(cur.get('kv_ratio_max'))} (NOT pool) | ctx {_num(cur.get('context_length'))}",
        "Write latency:", hist("spill_write_seconds"))
    two("SSD failures:", " ".join(f"{label} {_num(cur.get(name))}" for label, name in (
        ("write", "spill_write_failed_total"), ("crc", "spill_crc_failed_total"),
        ("load", "spill_load_failed_total"), ("unfit", "spill_load_unfit_total"))),
        "Recovery:", _counts(cur, "spill_recovery_total", "outcome") + f" | free {_bytes(cur.get('spill_disk_free_bytes'))}")
    spill_hist = state.get("spill_hist", [])
    chart("Restore 120s:", [point[1] for point in spill_hist], lambda v: format_speed(v) + " tok/s")
    chart("Write 120s:", [point[2] for point in spill_hist], lambda v: _bytes(v) + "/s")
    end()

    box("Latency & Speculation | lifetime histograms (ms)")
    two("TTFT:", hist("time_to_first_token_seconds"), "MTP accepted/drafted:",
        f"{_percent(_ratio(cur.get('accepted_total'), cur.get('drafted_total')))} "
        f"({_num(cur.get('accepted_total'))}/{_num(cur.get('drafted_total'))})")
    two("E2E:", hist("request_latency_seconds"), "Accepted/verified:",
        _acceptance(cur, "spec_accepted_tokens_total", "spec_verified_tokens_total", "source"))
    two("ITL:", hist("inter_token_latency_seconds"), "Position acceptance:",
        _acceptance(cur, "spec_position_accepted_total", "spec_position_verified_total", "position"))
    two("TPOT:", hist("request_time_per_output_token_seconds"), "Spec rounds:",
        f"{_num(cur.get('rounds_total'))} | proposed {_num(_sum(_pop(cur, 'spec_proposed_tokens_total')))} "
        f"verified {_num(_sum(_pop(cur, 'spec_verified_tokens_total')))}")
    two("Queue:", hist("request_queue_seconds"), "Prefill / decode avg:",
        f"{_seconds(_ratio(cur.get('prefill_seconds_total'), _get(cur, 'request_prefill_seconds_count')))} / "
        f"{_seconds(_ratio(cur.get('decode_seconds_total'), _get(cur, 'request_decode_seconds_count')))}")
    end()

    box("Work & Requests | head logical totals")
    two("Requests:", f"started {_num(_get(cur, 'requests_started_total'))} requeued {_num(_get(cur, 'requests_requeued_total'))}",
        "Tokens:", f"prompt {_num(cur.get('prompt_tokens_total'))} generated {_num(cur.get('generation_tokens_total'))}")
    two("Finished:", _counts(cur, "requests_finished_total", "outcome"), "Cached:",
        f"{_num(cur.get('cached_tokens_total'))} tok | hit {_percent(_ratio(cur.get('cached_tokens_total'), cur.get('prompt_tokens_total')))}")
    two("Refuse / fail / cancel:", " / ".join(_num(_sum(_pop(cur, name))) for name in (
        "request_refusals_total", "request_failures_total", "request_cancellations_total")),
        "Disconnect / preempt:", f"{_num(_get(cur, 'client_disconnections_total'))} / {_num(_get(cur, 'preemptions_total'))}")
    two("Prefill work:", f"batches {_num(_get(cur, 'prefill_batches_total'))} pieces {_num(_get(cur, 'prefill_pieces_total'))} "
        f"rows {_num(_get(cur, 'prefill_rows_total'))} | busy {_seconds(_get(cur, 'prefill_busy_seconds_total'))}",
        "Backlog:", f"wait {_num(_get(cur, 'waiting_prompt_tokens'))} fill left {_num(_get(cur, 'filling_prompt_tokens_left'))}")
    two("Scheduler totals:", _counts(cur, "scheduler_tokens_total", "mode"), "Tools / yields:",
        f"{_num(_get(cur, 'tool_call_emissions_total'))} / {_num(_get(cur, 'background_yields_total'))}")
    for label, family in (
        ("Refusals by reason:", "request_refusals_total"),
        ("Failures by reason:", "request_failures_total"),
        ("Cancellations:", "request_cancellations_total"),
    ):
        active = {key: value for key, value in _pop(cur, family).items() if value > 0}
        if active:
            row(label, " ".join(f"{'/'.join(v for k, v in key if k != 'rank')} {_num(value)}"
                               for key, value in active.items()))
    end()

    box("Ranks, Resources & Vision | per target")
    two("Head device:", f"held {_bytes(cur.get('device_bytes'))} peak {_bytes(cur.get('device_peak_bytes'))}",
        "Host memory:", f"RSS {_bytes(_get(cur, 'process_rss_bytes'))} | floor {_bytes(_get(cur, 'memory_floor_bytes'))} "
        f"headroom {_bytes(_get(cur, 'memory_headroom_bytes'))}")
    two("Graphs:", f"windows {_num(_get(cur, 'graph_windows_total'))} rows {_num(_get(cur, 'graph_rows_total'))} "
        f"replays {_num(_get(cur, 'graph_replays_total'))} failed {_num(_get(cur, 'graph_failed'))}",
        "Engram / TP:", f"hit/miss {_num(_get(cur, 'engram_hits_total'))}/{_num(_get(cur, 'engram_misses_total'))} "
        f"| wait/error {_num(_get(cur, 'tp_waits_total'))}/{_num(_get(cur, 'tp_errors_total'))}")
    resource_time = _get(cur, "resource_sample_timestamp_seconds")
    two("Resource age:", _seconds(max(0, time.time() - resource_time)) if resource_time else "N/A",
        "Startup (seconds):", " ".join(f"{dict(key).get('phase', '?')} {_seconds(value)}"
                                      for key, value in _pop(cur, "startup_seconds").items()) or "N/A")
    worker = targets.get("worker", (None, None, 0))[0]
    if worker:
        worker_text = freshness(worker, stale_after=stale_after)
        if worker.get("_error"):
            worker_text += " | " + worker["_error"]
        else:
            worker_text += (f" | device {_bytes(worker.get('device_bytes'))} | RAM {_num(worker.get('session_ram_entries'))} "
                            f"| SSD {_bytes(worker.get('spill_stored_bytes'))} / {_num(worker.get('spill_entries'))} files "
                            f"| NVMe {_num(_label(_pop(worker, 'session_resumes_total'), 'tier', 'nvme'))}")
    else:
        worker_text = "pending" if "worker" in targets else "not configured (--worker-metrics-url)"
    row("Worker rank 1:", worker_text)
    row("Vision bridge:", f"active {_num(_get(cur, 'vision_bridge_active'))} requests {_num(_sum(_pop(cur, 'vision_bridge_requests_total')))} "
        f"images/frames/rows {_num(_get(cur, 'vision_bridge_images_total'))}/{_num(_get(cur, 'vision_bridge_frames_total'))}/"
        f"{_num(_get(cur, 'vision_bridge_rows_total'))} failures {_num(_get(cur, 'vision_bridge_failures_total'))} "
        f"prep/RPC {_seconds(_get(cur, 'vision_bridge_preparation_seconds_total'))}/{_seconds(_get(cur, 'vision_bridge_rpc_seconds_total'))}")
    vision = targets.get("vision", (None, None, 0))[0]
    if vision:
        vision_text = freshness(vision, stale_after=stale_after)
        if vision.get("_error"):
            vision_text += " | " + vision["_error"]
        else:
            vision_text += (f" | active {_num(_get(vision, 'vision_requests_active'))} "
                            f"| {_counts(vision, 'vision_encoder_requests_total', 'outcome')} "
                            f"| images/rows {_num(_get(vision, 'vision_images_total'))}/{_num(_get(vision, 'vision_rows_total'))}")
    else:
        vision_text = "pending" if "vision" in targets else "not configured (--vision-metrics-url)"
    row("Vision encoder:", vision_text)
    row("Features:", " ".join(f"{feature}={state_name}" for _, feature, state_name in
                              feature_states(cur, stale_after=stale_after)) or "N/A")
    end()

    def put(y, text, color):
        if 0 <= y < height:
            try:
                stdscr.addstr(y, 0, clean(text)[:width], curses.color_pair(color))
            except curses.error:
                pass
    put(0, f"TensorFold Performance Dashboard | {model_name or 'unknown'}", COLOR_TITLE)
    put(1, f"{host}:{port} | {cur.get('_backend') or 'unreported'} | uptime {format_uptime(time.time() - start_time)} "
        f"| refresh {interval}s", COLOR_DIM)
    busy = (cur.get("requests_running") or 0) > 0
    put(2, f"{'BUSY' if busy else 'IDLE'} | head {status} | {cur.get('_error') or cur.get('_status', 'unreported')}",
        COLOR_RED if status == "down" else COLOR_WARN if not fresh else COLOR_GOOD)
    visible = max(0, height - 4)
    scroll = min(max(0, state.get("scroll", 0)), max(0, len(rows) - visible))
    state["scroll"] = scroll
    for y, (fn, args, kwargs) in enumerate(rows[scroll:scroll + visible], 3):
        fn(stdscr, y, *args, **kwargs)
    put(height - 1, f"q quit | r uptime | c clear | ↑↓/PgUp/PgDn/Home/End scroll | {scroll + 1}-{min(scroll + visible, len(rows))}/{len(rows)}", COLOR_DIM)
    stdscr.refresh()


def _make_targets(args):
    targets = {"head": Target(lambda: sample(args.host, args.port), args.interval)}
    for name in ("worker", "vision"):
        url = getattr(args, name + "_metrics_url", None)
        if url:
            key = getattr(args, "_" + name + "_metrics_key", None)
            headers = {"Authorization": "Bearer " + key} if key else {}
            rank = 1 if name == "worker" else None
            targets[name] = Target(lambda url=url, headers=headers, rank=rank: sample(
                None, None, url=url, headers=headers, diagnostics=False, rank=rank), args.interval)
    return targets


def clear(state):
    for target in state.get("targets", {}).values():
        target.clear_baseline()
    state.get("spill_hist", deque()).clear()
    state["seen_head"] = None


def close(state):
    for target in state.get("targets", {}).values():
        target.close()


def tick(stdscr, args, state):
    if "targets" not in state:
        state["targets"] = _make_targets(args)
    for target in state["targets"].values():
        target.schedule()
    snapshots = {name: target.snapshot() for name, target in state["targets"].items()}
    cur, prev, sequence = snapshots["head"]
    if cur is None:
        cur = {"t": time.time(), "_error": "pending first scrape", "_series": {}}
    if state.get("seen_head") != sequence:
        spill_hist = state.setdefault("spill_hist", deque())
        if prev is None:
            state["history"].clear()
            state["rate_hist"].clear()
            spill_hist.clear()
        if not cur.get("_error"):
            state["history"].append(cur)
            state["model_name"] = cur.get("_model") or state.get("model_name")
            fresh = not freshness(cur, stale_after=max(10, args.interval * 3)).startswith("stale")
            state["rate_hist"].append((cur["t"], _live_rate(cur, "prefill") if fresh else None,
                                       _live_rate(cur, "decode") if fresh else None))
            spill_hist.append((cur["t"], _counter_rate(cur, prev, "spill_loaded_tokens_total") if fresh else None,
                               _counter_rate(cur, prev, "spill_written_bytes_total") if fresh else None))
            prune_rate_hist(state["rate_hist"], 120)
            prune_rate_hist(spill_hist, 120)
        state["seen_head"] = sequence
    draw(stdscr, cur, prev, state["history"], state["start_time"], args.host, args.port,
         args.interval, state.get("model_name"), state["rate_hist"], state=state, targets=snapshots)
    state["prev"] = cur if not cur.get("_error") else None
