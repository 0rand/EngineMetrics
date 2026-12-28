"""NemoChonk backend: MiaAI-Lab `nemochonk-engine` (NemoChonk-Flash-422B on 2x DGX Spark).

The engine emits a deliberate `vllm:*` compatibility surface plus its own `nemochonk_*`
natives (underscore, not a namespace colon) and a rich JSON `/health`. It publishes **no
histograms at all**, so every latency percentile is genuinely unknown here and renders as
`—`/`N/A` rather than a fabricated zero. This is a separate backend so the vLLM panel keeps
its own semantics for real vLLM servers.

Two semantic traps this backend exists to handle:

1. `vllm:prompt_tokens_total` counts *all* prompt tokens, including those restored from the
   hybrid prefix cache. On a warm box that is the large majority (1.51M of 1.79M in the
   first live capture), so the naive PP numerator overstates real prefill compute by
   several-fold. Computed prefill is `prompt_tokens_total - prompt_tokens_cached_total`,
   and both are charted so the difference is visible rather than hidden.
2. Speculative decoding is `nemochonk_mtp_*`, not `vllm:spec_decode_*`, and copy-draft
   acceptance is a separate zero-cost source. There is no round counter, so tau-per-round
   is not derivable — acceptance is reported as an accepted/drafted token ratio only.

Scrape scope is rank 0 (the API head). Rank 1 runs the engine without an HTTP listener and
the Pixtral vision encoder lives there by design, so `/health` reporting `vision: false` on
rank 0 is expected, not a fault. Worker/vision values cannot be measured from here.
"""

import curses
import time
from datetime import datetime

from .common import (
    COLOR_BORDER, COLOR_DIM, COLOR_GOOD, COLOR_GREEN, COLOR_RED, COLOR_TITLE,
    COLOR_VALUE, COLOR_WARN, draw_bar_row, draw_box_end, draw_box_start, draw_row,
    fetch_json, fetch_metrics, format_num, format_speed, format_uptime,
    prune_rate_hist, sparkline,
)

VLLM_KEYS = [
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:gpu_cache_usage_perc",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
]

NEMO_KEYS = [
    "nemochonk_up",
    "nemochonk_prompt_tokens_cached_total",
    "nemochonk_mtp_drafted_total",
    "nemochonk_mtp_accepted_total",
    "nemochonk_copy_draft_accepted_total",
    "nemochonk_max_model_len",
    "nemochonk_max_slots",
]

KEYS = VLLM_KEYS + NEMO_KEYS

# /health keys that carry no Prometheus equivalent (paged-pool census, hardware identity).
HEALTH_KEYS = [
    "active_sessions", "pending_requests", "max_slots", "max_seq_len",
    "kv_used_tokens", "kv_capacity_tokens", "kv_used_pages", "kv_total_pages",
    "kv_paged", "device", "sm", "vision", "status",
]

KV_PAGE_TOKENS = 256  # engine page granularity, from the launcher's pool math


def val(sample, key):
    """Metric value or None when the engine does not emit it — never a silent 0.0."""
    v = sample.get(key)
    return None if v is None else v


def num(sample, key):
    """For arithmetic where 0 is the honest identity element (sums, ratio denominators)."""
    v = sample.get(key)
    return 0.0 if v is None else v


def txt(sample, key, fmt="{:,.0f}"):
    v = sample.get(key)
    return "N/A" if v is None else fmt.format(v)


def _delta(cur, prev, key):
    """Counter delta; None on first sample or engine restart (value went down)."""
    if prev is None:
        return None
    c, p = cur.get(key), prev.get(key)
    if c is None or p is None:
        return None
    if c < p:
        return None
    return c - p


def _wall_rate(cur, prev, key):
    """Tokens per wall second from a cumulative counter; None on gap/restart."""
    if prev is None:
        return None
    dt = cur["t"] - prev["t"]
    if dt <= 0:
        return None
    c, p = cur.get(key), prev.get(key)
    if c is None or p is None or c < p:
        return None
    return (c - p) / dt


def _avg_wall_rate(history, key):
    """Window rate for a key that may be absent in some samples."""
    pts = [h for h in history if h.get(key) is not None]
    if len(pts) < 2:
        return None
    first, last = pts[0], pts[-1]
    dt = last["t"] - first["t"]
    if dt <= 0:
        return None
    return (last[key] - first[key]) / dt


def sample(host, port):
    """One NemoChonk sample: /metrics counters + /health census + /props model card."""
    metrics, model_name = fetch_metrics(host, port)
    s = {"t": time.time(), "_error": metrics.get("_error"), "_model": model_name}
    for k in KEYS:
        s[k] = metrics.get(k)

    # Computed prefill = prompt tokens actually processed, not restored from cache.
    prompt, cached = s.get("vllm:prompt_tokens_total"), s.get("nemochonk_prompt_tokens_cached_total")
    s["computed_prompt_tokens_total"] = (prompt - cached) if (prompt is not None and cached is not None) else None

    h = fetch_json(host, port, "/health") or {}
    if isinstance(h, dict):
        for k in HEALTH_KEYS:
            if k in h:
                s[k] = h[k]
    p = fetch_json(host, port, "/props") or {}
    if isinstance(p, dict):
        s["props"] = p
    return s


def fmt_pct(v):
    return f"{v:.1f}%" if v is not None else "—"


def fmt_cnt(v):
    return "—" if v is None else f"{v:,.0f}"


def tick(stdscr, args, state):
    cur = sample(args.host, args.port)
    if not state.get("model_name"):
        state["model_name"] = cur.get("_model")
    if not cur.get("_error"):
        state["history"].append(cur)
    rate_hist = state.setdefault("rate_hist", [])
    if not cur.get("_error"):
        prev = state.get("prev")
        rate_hist.append((cur["t"], _wall_rate(cur, prev, "computed_prompt_tokens_total"),
                          _wall_rate(cur, prev, "vllm:generation_tokens_total")))
        prune_rate_hist(rate_hist, 120.0)
    draw(stdscr, cur, state.get("prev"), state["history"], state["start_time"],
         args.host, args.port, args.interval, state.get("model_name"), rate_hist)
    if not cur.get("_error"):
        state["prev"] = cur


def draw(stdscr, cur, prev, history, start_time, host, port, interval, model_name, rate_hist=None):
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    x = 0
    y = 0
    title = "NemoChonk Performance Dashboard"
    device = cur.get("device") or "unknown"
    sm = cur.get("sm") or "?"
    try:
        stdscr.addstr(y, x, "╔" + "═" * (width - 2) + "╗", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
        tpad = max(0, (width - 2 - len(title)) // 2)
        line = "║" + " " * tpad + title + " " * max(0, width - 2 - tpad - len(title)) + "║"
        stdscr.addstr(y, x, line[:width], curses.color_pair(COLOR_TITLE) | curses.A_BOLD)
        y += 1
        info = (f"  Backend: nemochonk  Model: {model_name or 'unknown'}  Host: {host}:{port}"
                f"  {device} (sm {sm})  Uptime: {format_uptime(time.time() - start_time)}")
        stdscr.addstr(y, x, "║" + info[: width - 2].ljust(width - 2) + "║", curses.color_pair(COLOR_DIM))
        y += 1
        stdscr.addstr(y, x, "╚" + "═" * (width - 2) + "╝", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
    except curses.error:
        pass

    if cur.get("_error"):
        try:
            stdscr.addstr(y, x, f"  Status: DOWN  {cur['_error']}"[:width],
                          curses.color_pair(COLOR_RED) | curses.A_BOLD)
        except curses.error:
            pass
        stdscr.refresh()
        return

    active = int(cur.get("active_sessions") or cur.get("vllm:num_requests_running") or 0)
    pending = int(cur.get("pending_requests") or cur.get("vllm:num_requests_waiting") or 0)
    busy = active > 0
    scolor = COLOR_WARN if busy else COLOR_GREEN
    try:
        stdscr.addstr(y, x, f"  Status: OK ({'BUSY' if busy else 'IDLE'})  sessions {active}  queued {pending}"[:width],
                      curses.color_pair(scolor) | curses.A_BOLD)
    except curses.error:
        pass
    y += 1

    # ---- Live throughput (delta-sampled; engine-time rates are not published) ----
    tg_live = _wall_rate(cur, prev, "vllm:generation_tokens_total")
    pp_live = _wall_rate(cur, prev, "computed_prompt_tokens_total")
    pp_all_live = _wall_rate(cur, prev, "vllm:prompt_tokens_total")
    tg_avg = _avg_wall_rate(history, "vllm:generation_tokens_total")
    pp_avg = _avg_wall_rate(history, "computed_prompt_tokens_total")

    draw_box_start(stdscr, y, x, width, "Live Throughput (delta-sampled, wall clock)")
    y += 1
    tg_color = COLOR_GOOD if (tg_live or 0) >= 30 else COLOR_WARN if (tg_live or 0) > 0 else COLOR_DIM
    draw_row(stdscr, y, x, "TG decode (wall):",
             f"{format_speed(tg_live)} tok/s   avg {format_speed(tg_avg)}", width, value_color=tg_color)
    y += 1
    draw_row(stdscr, y, x, "PP prefill computed:",
             f"{format_speed(pp_live)} tok/s   avg {format_speed(pp_avg)}", width)
    y += 1
    draw_row(stdscr, y, x, "PP incl. cache-restored:",
             f"{format_speed(pp_all_live)} tok/s", width,
             label_color=COLOR_DIM, value_color=COLOR_DIM)
    y += 1
    slots = cur.get("nemochonk_max_slots") or cur.get("max_slots")
    draw_row(stdscr, y, x, "Slots:",
             f"{active} active / {fmt_cnt(slots)} capacity   queued {pending}"
             "   (engine-time tok/s not published)", width)
    y += 1
    if rate_hist and len(rate_hist) >= 2:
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

    # ---- Paged KV pool ----
    kv_used, kv_cap = cur.get("kv_used_tokens"), cur.get("kv_capacity_tokens")
    pages_used, pages_total = cur.get("kv_used_pages"), cur.get("kv_total_pages")
    ratio = cur.get("vllm:gpu_cache_usage_perc")
    pct = (ratio * 100.0) if ratio is not None else (
        (kv_used / kv_cap * 100.0) if (kv_used is not None and kv_cap) else None)
    kv_color = COLOR_GREEN if (pct or 0) < 70 else COLOR_WARN if (pct or 0) < 90 else COLOR_RED
    draw_box_start(stdscr, y, x, width, "Paged KV Pool (rank 0)")
    y += 1
    if pct is None:
        draw_row(stdscr, y, x, "KV usage:", "N/A", width, value_color=COLOR_DIM)
    else:
        draw_bar_row(stdscr, y, x, "KV usage:", pct, width, kv_color)
    y += 1
    pool_str = (f"{format_num(kv_used)} / {format_num(kv_cap)} tokens"
                if kv_used is not None and kv_cap else "N/A")
    draw_row(stdscr, y, x, "Pool:", pool_str, width)
    y += 1
    pages_str = (f"{fmt_cnt(pages_used)} / {fmt_cnt(pages_total)} pages"
                 f"  ({KV_PAGE_TOKENS} tok/page)"
                 if pages_used is not None and pages_total else "N/A")
    draw_row(stdscr, y, x, "Pages:", pages_str, width)
    y += 1
    ctx = cur.get("nemochonk_max_model_len") or cur.get("max_seq_len")
    draw_row(stdscr, y, x, "Per session:",
             f"ctx {txt(cur, 'nemochonk_max_model_len')}   paged {'on' if cur.get('kv_paged') else 'off'}"
             if ctx is not None else "N/A", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Prefix cache ----
    d_cached = _delta(cur, prev, "nemochonk_prompt_tokens_cached_total")
    d_prompt = _delta(cur, prev, "vllm:prompt_tokens_total")
    hit_live = (d_cached / d_prompt * 100.0
                if d_cached is not None and d_prompt and d_prompt > 0 else None)
    c_cached, c_prompt = cur.get("nemochonk_prompt_tokens_cached_total"), cur.get("vllm:prompt_tokens_total")
    hit_cum = (c_cached / c_prompt * 100.0
               if c_cached is not None and c_prompt else None)
    d_hits, d_queries = (_delta(cur, prev, "vllm:prefix_cache_hits_total"),
                         _delta(cur, prev, "vllm:prefix_cache_queries_total"))
    qhit_live = (d_hits / d_queries * 100.0
                 if d_hits is not None and d_queries and d_queries > 0 else None)
    c_hits, c_queries = cur.get("vllm:prefix_cache_hits_total"), cur.get("vllm:prefix_cache_queries_total")
    qhit_cum = (c_hits / c_queries * 100.0 if c_hits is not None and c_queries else None)

    draw_box_start(stdscr, y, x, width, "Prefix Cache (hybrid RAM/NVMe)")
    y += 1
    hit_color = COLOR_GREEN if (hit_cum or 0) >= 70 else COLOR_WARN
    draw_row(stdscr, y, x, "Restored share (tokens):",
             f"live {fmt_pct(hit_live)}   cum {fmt_pct(hit_cum)}"
             f"  ({format_num(c_cached)}/{format_num(c_prompt)})", width, value_color=hit_color)
    y += 1
    draw_row(stdscr, y, x, "Hit rate (queries):",
             f"live {fmt_pct(qhit_live)}   cum {fmt_pct(qhit_cum)}"
             f"  ({format_num(c_hits)}/{format_num(c_queries)})", width)
    y += 1
    draw_row(stdscr, y, x, "Computed prefill:",
             f"cum {format_num((c_prompt - c_cached) if (c_prompt is not None and c_cached is not None) else None)} tokens",
             width, label_color=COLOR_DIM, value_color=COLOR_DIM)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Speculative decoding ----
    d_acc, d_dtok = (_delta(cur, prev, "nemochonk_mtp_accepted_total"),
                     _delta(cur, prev, "nemochonk_mtp_drafted_total"))
    acc_live = d_acc / d_dtok * 100.0 if d_acc is not None and d_dtok and d_dtok > 0 else None
    c_acc, c_dtok = cur.get("nemochonk_mtp_accepted_total"), cur.get("nemochonk_mtp_drafted_total")
    acc_cum = c_acc / c_dtok * 100.0 if c_acc is not None and c_dtok else None
    d_copy = _delta(cur, prev, "nemochonk_copy_draft_accepted_total")
    c_copy = cur.get("nemochonk_copy_draft_accepted_total")

    draw_box_start(stdscr, y, x, width, "Speculative Decoding (MTP=3 + copy draft)")
    y += 1
    acc_color = COLOR_DIM if acc_cum is None else (
        COLOR_GREEN if acc_cum >= 70 else COLOR_WARN if acc_cum >= 50 else COLOR_RED)
    draw_row(stdscr, y, x, "MTP acceptance:",
             f"live {fmt_pct(acc_live)}   cum {fmt_pct(acc_cum)}"
             f"  ({format_num(c_acc)}/{format_num(c_dtok)} tokens)", width, value_color=acc_color)
    y += 1
    draw_row(stdscr, y, x, "Copy draft (zero-cost):",
             f"live +{fmt_cnt(d_copy)}   cum {format_num(c_copy)} tokens", width)
    y += 1
    draw_row(stdscr, y, x, "τ per round:", "N/A (no round counter published)", width,
             label_color=COLOR_DIM, value_color=COLOR_DIM)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Engine / scope (latency is folded in: the engine publishes no histograms) ----
    props = cur.get("props") or {}
    modalities = props.get("modalities") or {}
    card_bits = []
    if props.get("total_slots") is not None:
        card_bits.append(f"slots {props['total_slots']}")
    if (props.get("default_generation_settings") or {}).get("n_ctx") is not None:
        card_bits.append(f"n_ctx {props['default_generation_settings']['n_ctx']:,}")
    if modalities:
        card_bits.append(f"vision {'rpc-rank1' if cur.get('vision') is False else 'local'}")
        card_bits.append(f"audio {'on' if modalities.get('audio') else 'off'}")
    draw_box_start(stdscr, y, x, width, "Latency / Engine / Scope")
    y += 1
    draw_row(stdscr, y, x, "TTFT / ITL / TPOT / E2E:",
             "N/A — engine publishes no histograms", width,
             label_color=COLOR_DIM, value_color=COLOR_DIM)
    y += 1
    draw_row(stdscr, y, x, "Target:",
             f"rank 0 only — worker and vision encoder expose no metrics endpoint", width,
             label_color=COLOR_DIM, value_color=COLOR_WARN)
    y += 1
    draw_row(stdscr, y, x, "Card:", "  ".join(card_bits) if card_bits else "N/A", width,
             label_color=COLOR_DIM, value_color=COLOR_DIM)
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
