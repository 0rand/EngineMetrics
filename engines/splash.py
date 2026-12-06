"""Splash engine backend: splash:* Prometheus metrics.

Splash exposes rich telemetry including live decode/prefill rates, detailed memory
accounts, KV cache state, disk cache, and scheduler metrics.
"""

import curses
import re
import time
from datetime import datetime

from .common import (
    COLOR_BORDER, COLOR_DIM, COLOR_GOOD, COLOR_GREEN, COLOR_RED, COLOR_TITLE,
    COLOR_VALUE, COLOR_WARN, draw_bar_row, draw_box_end, draw_box_start,
    draw_row, fetch_metrics, format_bytes, format_num, format_speed,
    format_uptime, get_value, http_get, prune_rate_hist, sparkline,
)

SPLASH_KEYS = [
    # System health
    "splash_ready",
    "splash_metal_healthy",
    # Performance (live gauges)
    "splash_decode_tokens_per_second",
    "splash_prefill_tokens_per_second",
    # Throughput counters
    "splash_decode_output_tokens_total",
    "splash_prefill_input_tokens_total",
    # Scheduler
    "splash_scheduler_decoding",
    "splash_scheduler_prefilling",
    "splash_scheduler_queued",
    "splash_scheduler_waiting_resources",
    "splash_scheduler_waiting_prefix",
    # Memory
    "splash_memory_current_bytes",
    "splash_memory_limit_bytes",
    "splash_memory_headroom_bytes",
    "splash_memory_peak_bytes",
    # KV cache
    "splash_kv_active_bytes",
    "splash_kv_allocated_bytes",
    "splash_kv_pages_active",
    "splash_kv_pages_allocated",
    "splash_kv_pages_cache",
    "splash_kv_free_allocated_pages",
    "splash_kv_extents_active",
    # Disk cache
    "splash_disk_capacity_bytes",
    "splash_disk_used_bytes",
    "splash_disk_read_bytes_total",
    "splash_disk_written_bytes_total",
    "splash_disk_written_last_hour_bytes",
    "splash_disk_written_last_day_bytes",
    # Cache
    "splash_cache_token_hit_ratio",
    "splash_cache_hits_total",
    "splash_cache_cold_misses_total",
    "splash_cache_reused_tokens_total",
    "splash_cache_prompt_tokens_total",
    "splash_cache_reused_disk_tokens_total",
    # Requests
    "splash_requests_submitted_total",
    "splash_requests_completed_total",
    "splash_requests_cancelled_total",
    "splash_requests_failed_total",
    "splash_requests_timed_out_total",
    # Draft/MTP
    "splash_draft_acceptance_ratio",
    "splash_drafted_tokens_total",
    "splash_accepted_draft_tokens_total",
    # Latency percentiles
    "splash_ttft_p50_milliseconds",
    "splash_ttft_p95_milliseconds",
    "splash_itl_p50_milliseconds",
    "splash_itl_p95_milliseconds",
    "splash_decode_gap_p50_milliseconds",
    "splash_decode_gap_p99_milliseconds",
    # State
    "splash_state_entries",
    "splash_state_in_use",
    "splash_state_bytes",
]


def sample(host, port):
    """One Splash sample: wall time + counters from /metrics."""
    metrics, _ = fetch_metrics(host, port)
    s = {"t": time.time(), "_error": metrics.get("_error")}
    for k in SPLASH_KEYS:
        s[k] = get_value(metrics, k)
    
    # Parse labeled metrics (memory_pressure, thermal_state, disk_writes_gated)
    s["memory_pressure"] = "unknown"
    s["thermal_state"] = "unknown"
    s["disk_writes_gated"] = "unknown"
    
    # Parse memory accounts (fixed, kv, states, etc.)
    s["memory_accounts"] = {}
    
    if not s["_error"]:
        try:
            text = http_get(f"http://{host}:{port}/metrics")
            # Memory pressure state
            for mm in re.finditer(r'^splash_memory_pressure\{state="([^"]+)"\}\s+([\d.eE+-]+)$', text, re.M):
                if float(mm.group(2)) > 0:
                    s["memory_pressure"] = mm.group(1)
                    break
            # Thermal state
            for mm in re.finditer(r'^splash_thermal_state\{state="([^"]+)"\}\s+([\d.eE+-]+)$', text, re.M):
                if float(mm.group(2)) > 0:
                    s["thermal_state"] = mm.group(1)
                    break
            # Disk writes gated state
            for mm in re.finditer(r'^splash_disk_writes_gated\{state="([^"]+)"\}\s+([\d.eE+-]+)$', text, re.M):
                if float(mm.group(2)) > 0:
                    s["disk_writes_gated"] = mm.group(1)
                    break
            # Memory accounts
            for mm in re.finditer(r'^splash_memory_account_bytes\{account="([^"]+)",measure="([^"]+)"\}\s+([\d.eE+-]+)$', text, re.M):
                account, measure, value = mm.group(1), mm.group(2), float(mm.group(3))
                if account not in s["memory_accounts"]:
                    s["memory_accounts"][account] = {}
                s["memory_accounts"][account][measure] = value
        except Exception:
            pass
    
    return s


def tick(stdscr, args, state):
    cur = sample(args.host, args.port)
    if not cur.get("_error"):
        state["history"].append(cur)
    draw(stdscr, cur, state["prev"], state["history"], state["start_time"],
         args.host, args.port, args.interval, state["rate_hist"])
    state["prev"] = cur if not cur.get("_error") else state["prev"]


def draw(stdscr, cur, prev, history, start_time, host, port, interval, rate_hist=None):
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    x = 0
    y = 0
    title = "Splash Performance Dashboard"
    try:
        stdscr.addstr(y, x, "╔" + "═" * (width - 2) + "╗", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
        tpad = max(0, (width - 2 - len(title)) // 2)
        line = "║" + " " * tpad + title + " " * max(0, width - 2 - tpad - len(title)) + "║"
        stdscr.addstr(y, x, line[:width], curses.color_pair(COLOR_TITLE) | curses.A_BOLD)
        y += 1
        info = f"  Backend: splash  Host: {host}:{port}  Uptime: {format_uptime(time.time() - start_time)}"
        stdscr.addstr(y, x, "║" + info[: width - 2].ljust(width - 2) + "║", curses.color_pair(COLOR_DIM))
        y += 1
        stdscr.addstr(y, x, "╚" + "═" * (width - 2) + "╝", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
    except curses.error:
        pass

    if cur.get("_error"):
        try:
            stdscr.addstr(y, x, f"  Status: DOWN  {cur['_error']}"[:width], curses.color_pair(COLOR_RED) | curses.A_BOLD)
        except curses.error:
            pass
        stdscr.refresh()
        return
    
    # Status line
    ready = cur["splash_ready"] > 0
    metal_healthy = cur["splash_metal_healthy"] > 0
    busy = cur["splash_scheduler_decoding"] > 0 or cur["splash_scheduler_prefilling"] > 0 or cur["splash_scheduler_queued"] > 0
    
    if not ready:
        status = "NOT READY"
        scolor = COLOR_RED
    elif not metal_healthy:
        status = "METAL UNHEALTHY"
        scolor = COLOR_RED
    elif busy:
        status = "BUSY"
        scolor = COLOR_WARN
    else:
        status = "IDLE"
        scolor = COLOR_GREEN
    
    try:
        stdscr.addstr(y, x, f"  Status: OK ({status})", curses.color_pair(scolor) | curses.A_BOLD)
    except curses.error:
        pass
    y += 1

    # ---- Live Throughput ----
    # Splash gauges hold last value when idle; gate on scheduler state to show 0
    decoding = cur["splash_scheduler_decoding"] > 0
    prefilling = cur["splash_scheduler_prefilling"] > 0
    tg_live = cur["splash_decode_tokens_per_second"] if decoding else 0.0
    pp_live = cur["splash_prefill_tokens_per_second"] if prefilling else 0.0
    
    if rate_hist is not None:
        rate_hist.append((cur["t"], pp_live, tg_live))
        prune_rate_hist(rate_hist, 120.0)
    
    draw_box_start(stdscr, y, x, width, "Live Throughput")
    y += 1
    tg_color = COLOR_GOOD if tg_live >= 30 else COLOR_WARN if tg_live > 0 else COLOR_DIM
    draw_row(stdscr, y, x, "Decode TG:", f"{format_speed(tg_live)} tok/s", width, value_color=tg_color)
    y += 1
    pp_color = COLOR_GOOD if pp_live >= 100 else COLOR_WARN if pp_live > 0 else COLOR_DIM
    draw_row(stdscr, y, x, "Prefill PP:", f"{format_speed(pp_live)} tok/s", width, value_color=pp_color)
    y += 1
    draw_row(stdscr, y, x, "Scheduler:",
             f"decoding {int(cur['splash_scheduler_decoding'])}  "
             f"prefilling {int(cur['splash_scheduler_prefilling'])}  "
             f"queued {int(cur['splash_scheduler_queued'])}  "
             f"waiting-res {int(cur['splash_scheduler_waiting_resources'])}  "
             f"waiting-prefix {int(cur['splash_scheduler_waiting_prefix'])}", width)
    y += 1
    draw_row(stdscr, y, x, "Tokens:",
             f"decode {format_num(cur['splash_decode_output_tokens_total'])}  "
             f"prefill {format_num(cur['splash_prefill_input_tokens_total'])}", width)
    y += 1
    if rate_hist is not None and len(rate_hist) >= 2:
        pp_pts = [r[1] for r in rate_hist]
        tg_pts = [r[2] for r in rate_hist]
        pp_max = max((v for v in pp_pts if v is not None), default=0.0)
        tg_max = max((v for v in tg_pts if v is not None), default=0.0)
        draw_row(stdscr, y, x, f"PP 120s [{format_speed(pp_max)}]:", f"[{sparkline(pp_pts)}]", width)
        y += 1
        draw_row(stdscr, y, x, f"TG 120s [{format_speed(tg_max)}]:", f"[{sparkline(tg_pts)}]", width)
        y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Memory ----
    mem_current = cur["splash_memory_current_bytes"]
    mem_limit = cur["splash_memory_limit_bytes"]
    mem_pct = mem_current / mem_limit * 100 if mem_limit else 0.0
    pressure = cur["memory_pressure"]
    pressure_color = COLOR_GREEN if pressure == "normal" else COLOR_RED if pressure == "critical" else COLOR_WARN
    
    draw_box_start(stdscr, y, x, width, "Memory")
    y += 1
    draw_bar_row(stdscr, y, x, "Usage:", mem_pct, width,
                 COLOR_GREEN if mem_pct < 70 else COLOR_WARN if mem_pct < 90 else COLOR_RED)
    y += 1
    draw_row(stdscr, y, x, "Pool:", f"{format_bytes(mem_current)}B / {format_bytes(mem_limit)}B  "
             f"(headroom {format_bytes(cur['splash_memory_headroom_bytes'])}B)", width)
    y += 1
    draw_row(stdscr, y, x, "Peak:", f"{format_bytes(cur['splash_memory_peak_bytes'])}B", width)
    y += 1
    draw_row(stdscr, y, x, "Pressure:", pressure, width, value_color=pressure_color)
    y += 1
    
    # Memory accounts breakdown
    accounts = cur.get("memory_accounts") or {}
    if accounts:
        account_strs = []
        for acc_name in ["fixed", "kv", "states", "hot_kv"]:
            acc = accounts.get(acc_name)
            if acc and acc.get("current", 0) > 0:
                account_strs.append(f"{acc_name} {format_bytes(acc['current'])}B")
        if account_strs:
            draw_row(stdscr, y, x, "Accounts:", "  ".join(account_strs), width)
            y += 1
    
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- KV Cache ----
    kv_active = cur["splash_kv_active_bytes"]
    kv_allocated = cur["splash_kv_allocated_bytes"]
    kv_pct = kv_active / kv_allocated * 100 if kv_allocated else 0.0
    
    draw_box_start(stdscr, y, x, width, "KV Cache")
    y += 1
    draw_bar_row(stdscr, y, x, "Active:", kv_pct, width,
                 COLOR_GREEN if kv_pct < 70 else COLOR_WARN if kv_pct < 90 else COLOR_RED)
    y += 1
    draw_row(stdscr, y, x, "Bytes:", f"{format_bytes(kv_active)}B / {format_bytes(kv_allocated)}B  "
             f"(reclaimable {format_bytes(cur['splash_kv_pages_cache'] * 32768)}B)", width)
    y += 1
    draw_row(stdscr, y, x, "Pages:",
             f"active {int(cur['splash_kv_pages_active'])} / "
             f"allocated {int(cur['splash_kv_pages_allocated'])} / "
             f"free {int(cur['splash_kv_free_allocated_pages'])}", width)
    y += 1
    draw_row(stdscr, y, x, "Extents:", f"active {int(cur['splash_kv_extents_active'])}", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Disk Cache ----
    disk_used = cur["splash_disk_used_bytes"]
    disk_capacity = cur["splash_disk_capacity_bytes"]
    disk_pct = disk_used / disk_capacity * 100 if disk_capacity else 0.0
    disk_gated = cur["disk_writes_gated"]
    disk_gated_color = COLOR_GREEN if disk_gated == "no" else COLOR_WARN if disk_gated == "budget" else COLOR_RED
    
    draw_box_start(stdscr, y, x, width, "Disk Cache")
    y += 1
    draw_bar_row(stdscr, y, x, "Usage:", disk_pct, width,
                 COLOR_GREEN if disk_pct < 70 else COLOR_WARN if disk_pct < 90 else COLOR_RED)
    y += 1
    draw_row(stdscr, y, x, "Space:", f"{format_bytes(disk_used)}B / {format_bytes(disk_capacity)}B", width)
    y += 1
    draw_row(stdscr, y, x, "I/O:",
             f"read {format_bytes(cur['splash_disk_read_bytes_total'])}B  "
             f"written {format_bytes(cur['splash_disk_written_bytes_total'])}B", width)
    y += 1
    draw_row(stdscr, y, x, "Last hour:", f"{format_bytes(cur['splash_disk_written_last_hour_bytes'])}B  "
             f"last day {format_bytes(cur['splash_disk_written_last_day_bytes'])}B", width)
    y += 1
    draw_row(stdscr, y, x, "Writes:", disk_gated, width, value_color=disk_gated_color)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Prefix Cache ----
    hit_ratio = cur["splash_cache_token_hit_ratio"] * 100
    hits = cur["splash_cache_hits_total"]
    misses = cur["splash_cache_cold_misses_total"]
    reused = cur["splash_cache_reused_tokens_total"]
    prompt = cur["splash_cache_prompt_tokens_total"]
    
    draw_box_start(stdscr, y, x, width, "Prefix Cache")
    y += 1
    hit_color = COLOR_GREEN if hit_ratio >= 70 else COLOR_WARN
    draw_row(stdscr, y, x, "Token hit rate:", f"{hit_ratio:.1f}%  ({format_num(reused)}/{format_num(prompt)} tokens)", width,
             value_color=hit_color)
    y += 1
    draw_row(stdscr, y, x, "Cache events:", f"{int(hits)} hits  {int(misses)} cold misses", width)
    y += 1
    draw_row(stdscr, y, x, "Disk reuse:", f"{format_num(cur['splash_cache_reused_disk_tokens_total'])} tokens", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Draft/MTP ----
    acceptance = cur["splash_draft_acceptance_ratio"] * 100
    drafted = cur["splash_drafted_tokens_total"]
    accepted = cur["splash_accepted_draft_tokens_total"]
    
    draw_box_start(stdscr, y, x, width, "Draft/MTP")
    y += 1
    acc_color = COLOR_GOOD if acceptance >= 40 else COLOR_WARN if acceptance >= 20 else COLOR_DIM
    draw_row(stdscr, y, x, "Acceptance:", f"{acceptance:.1f}%  ({format_num(accepted)}/{format_num(drafted)} tokens)", width,
             value_color=acc_color)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Latency ----
    ttft_p50 = cur["splash_ttft_p50_milliseconds"]
    ttft_p95 = cur["splash_ttft_p95_milliseconds"]
    itl_p50 = cur["splash_itl_p50_milliseconds"]
    itl_p95 = cur["splash_itl_p95_milliseconds"]
    
    draw_box_start(stdscr, y, x, width, "Latency (p50/p95)")
    y += 1
    draw_row(stdscr, y, x, "TTFT:", f"{ttft_p50:.1f}ms / {ttft_p95:.1f}ms", width)
    y += 1
    draw_row(stdscr, y, x, "ITL:", f"{itl_p50:.1f}ms / {itl_p95:.1f}ms", width)
    y += 1
    draw_row(stdscr, y, x, "Decode gap:",
             f"{cur['splash_decode_gap_p50_milliseconds']:.1f}ms / {cur['splash_decode_gap_p99_milliseconds']:.1f}ms", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Requests ----
    submitted = cur["splash_requests_submitted_total"]
    completed = cur["splash_requests_completed_total"]
    cancelled = cur["splash_requests_cancelled_total"]
    failed = cur["splash_requests_failed_total"]
    timed_out = cur["splash_requests_timed_out_total"]
    
    draw_box_start(stdscr, y, x, width, "Requests")
    y += 1
    draw_row(stdscr, y, x, "Totals:",
             f"{int(submitted)} submitted  {int(completed)} completed  {int(cancelled)} cancelled  "
             f"{int(failed)} failed  {int(timed_out)} timed out", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    try:
        stdscr.addstr(y, x, "─" * width, curses.color_pair(COLOR_BORDER))
        y += 1
        footer = (f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  q=quit  r=reset  c=clear rates  "
                  f"|  {interval}s refresh  |  window {len(history)} samples")
        stdscr.addstr(y, x, footer[:width], curses.color_pair(COLOR_DIM))
    except curses.error:
        pass
    stdscr.refresh()