"""Sushi backend: the Sushi engine's own `sushi:*` namespace + its `vllm:*` compat surface.

Sushi is a fork of mlx-serve that renamed its native namespace from `mlx_serve:` to
`sushi:`. The metric *names* are otherwise the same, but this is deliberately a separate
backend so neither the vllm nor the mlx-serve component changes behaviour for anyone else.

Presence discipline: `common.get_value()` defaults absent metrics to 0.0, which renders a
fabricated zero (GPU util 0 %, memory 0 MB) for a field the engine simply does not emit.
Every read here goes through `val()`, which returns None when the metric is absent, and
`txt()` renders that as N/A. Rates return None until two samples exist, never 0.
"""

import curses
import os
import re
import shutil
import time
from collections import deque
from datetime import datetime

from .common import (
    COLOR_BORDER, COLOR_DIM, COLOR_GOOD, COLOR_GREEN, COLOR_RED, COLOR_TITLE,
    COLOR_VALUE, COLOR_WARN, draw_bar_row, draw_box_end, draw_box_start, draw_row,
    fetch_json, fetch_metrics, format_bytes, format_num, format_speed, format_uptime,
    http_get, prune_rate_hist, sparkline,
)

NS = "sushi:"

VLLM_KEYS = [
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:request_cancelled_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
]

SUSHI_KEYS = [
    NS + n for n in (
        "prefill_tokens_total",          # computed prefill only: the correct PP numerator
        "prefill_tokens_live",
        "prefill_tokens_expected",
        "prefix_cache_tokens_total",     # prompt tokens restored from cache, not computed
        "generation_tokens_live",        # gauge incl. in-flight slots: true wall decode rate
        "gpu_utilization_pct",
        "gpu_clock_mhz",
        "gpu_clock_max_mhz",
        "memory_mb",
        "mlx_active_bytes",
        "mlx_cache_bytes",
        "ngram_warm_bytes",
        "requests_prefilling",
        "requests_decoding",
        "batched_group_size",
        "token_cache_bytes",
        "token_cache_hits_total",
        "token_cache_misses_total",
        "prefix_cache_hot_bytes",
        "prefix_cache_evictions_total",
        "prefix_cache_write_bytes_total",
        "prefix_cache_write_failed_bytes_total",
        "request_failed_total",
        "request_rejected_total",
        "generation_tokens_unfinished_total",
        "spec_rounds_total",
        "spec_plain_rounds_total",
    )
]

KEYS = VLLM_KEYS + SUSHI_KEYS

# Labelled families worth their own breakdown.
LABELLED = {
    "tiers": NS + "prefix_cache_tier_hits_total",   # tier="hot"|"ssd"|"held"
    "drafted": NS + "spec_drafted_tokens_total",    # mode="mtp"|"dspark"|...
    "accepted": NS + "spec_accepted_tokens_total",
    "serial": NS + "decode_serial_total",           # reason="..."
    "evictions": NS + "prefix_cache_evictions_total",      # tier=
    "evicted_bytes": NS + "prefix_cache_evicted_bytes_total",  # tier=
    "write_bytes": NS + "prefix_cache_write_bytes_total",  # kind="kv"|"ssm"|"qsa"|"spec"|"ring"|"meta"
    "store_bytes": NS + "prefix_cache_store_bytes_total",  # kind=
    "prompt_hits": NS + "prompt_tok_cache_hits_total",     # kind="exact"|"prefix"
}

# Expert streaming is a real Sushi feature; it reads zero when the feature is off, so it
# is reported as "off" rather than as a stream that happens to be idle.
EXPERT_STREAM_KEYS = [
    NS + "expert_stream_cache_bytes",
    NS + "expert_stream_ssd_read_bytes_total",
    NS + "expert_stream_forwards_total",
]

_LINE_RE = re.compile(
    r'^([A-Za-z_:][\w:]*)\{[a-zA-Z_]+="([^"]+)"\}\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)')


def val(sample, key):
    """Metric value or None when the engine does not emit it — never a silent 0.0."""
    v = sample.get(key)
    return None if v is None else v


def num(sample, key):
    """For arithmetic where 0 is the honest identity element (sums, ratios' denominators)."""
    v = sample.get(key)
    return 0.0 if v is None else v


def txt(sample, key, fmt="{:,.0f}"):
    v = sample.get(key)
    return "N/A" if v is None else fmt.format(v)


def rate(cur, prev, key):
    """Tokens per wall second, or None until two samples carrying that metric exist.

    A decrease (engine restart / counter reset) also returns None rather than a negative
    rate, which would otherwise render as a large negative tok/s.
    """
    if prev is None:
        return None
    a, b = cur.get(key), prev.get(key)
    if a is None or b is None:
        return None
    dt = cur["t"] - prev["t"]
    if dt <= 0 or a < b:
        return None
    return (a - b) / dt


def avg_rate(history, key):
    pts = [s for s in history if s.get(key) is not None]
    if len(pts) < 2:
        return None
    span = pts[-1]["t"] - pts[0]["t"]
    if span <= 0 or pts[-1][key] < pts[0][key]:
        return None
    return (pts[-1][key] - pts[0][key]) / span


def _labelled(text):
    """{family: {label_value: number}} for the single-label families we care about."""
    out = {k: {} for k in LABELLED}
    for line in text.split("\n"):
        mm = _LINE_RE.match(line)
        if not mm:
            continue
        family, label, value = mm.groups()
        for key, name in LABELLED.items():
            if family == name:
                out[key][label] = float(value)
    return out


TIER_DIR = os.path.expanduser("~/.sushi/kv-cache")
TIER_TTL = 10.0          # seconds between filesystem sweeps
_tier_at: float = 0.0
_tier_bytes: "int | None" = None
_tier_files: "int | None" = None


def tier_footprint(path=TIER_DIR, ttl=TIER_TTL, now=None):
    """On-disk size of the prefix-cache tier, throttled and cached.

    Sums *allocated* blocks (st_blocks * 512), not st_size: Sushi's pack files are sparse, so
    apparent size overstates real usage by roughly 3x here (86.7 GiB apparent vs 31 GiB
    allocated). Allocated is what "how much SSD is this using" means and matches `du`.

    Sushi publishes no gauge for the current tier size and no capacity, so the filesystem is
    the only honest source. Returns (bytes, files), or (None, None) when the tier is not on
    this host — the dashboard may point at a remote engine, and guessing would be worse.
    """
    global _tier_at, _tier_bytes, _tier_files
    now = time.time() if now is None else now
    if now - _tier_at < ttl and _tier_bytes is not None:
        return _tier_bytes, _tier_files
    total = files = 0
    stack = [path]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            # st_blocks == 0 is a real answer (a sparse hole), not "unsupported":
                            # falling back to st_size here would re-inflate the number du reports.
                            total += entry.stat(follow_symlinks=False).st_blocks * 512
                            files += 1
                    except OSError:
                        continue
        except OSError:
            continue
    if files == 0 and not os.path.isdir(path):
        return None, None
    _tier_at, _tier_bytes, _tier_files = now, total, files
    return total, files


def sushi_model_info(host, port):
    mm = fetch_json(host, port, "/v1/models")
    if not isinstance(mm, dict) or not mm.get("data"):
        return None
    data = mm["data"]
    loaded = [m for m in data if m.get("loaded")] or data
    m = loaded[0]
    meta = m.get("meta") or {}
    return {
        "id": m.get("id"),
        "arch": meta.get("architecture"),
        "quant": meta.get("quantization"),
        "ctx": m.get("context_length") or meta.get("context_length") or 0,
        "mtp": bool(meta.get("mtp_loaded")),
        "resident": m.get("bytes_resident") or 0,
        "loaded": bool(m.get("loaded")),
    }


def sample(host, port):
    """One Sushi sample: counters from /metrics, labelled breakdowns, model card."""
    metrics, _ = fetch_metrics(host, port)
    s = {"t": time.time(), "_error": metrics.get("_error")}
    for k in KEYS + EXPERT_STREAM_KEYS:
        s[k] = metrics.get(k)
    s["labelled"] = {k: {} for k in LABELLED}
    if not s["_error"]:
        try:
            s["labelled"] = _labelled(http_get(f"http://{host}:{port}/metrics"))
        except Exception:
            pass
    s["tier_bytes"], s["tier_files"] = tier_footprint()
    # No capacity gauge exists, so the only honest denominator is the volume the tier lives
    # on. shutil.disk_usage is a single statfs call — cheap enough for every sample.
    s["vol_total"] = s["vol_free"] = None
    try:
        usage = shutil.disk_usage(TIER_DIR if os.path.isdir(TIER_DIR) else os.path.expanduser("~"))
        s["vol_total"], s["vol_free"] = usage.total, usage.free
    except OSError:
        pass
    s["model"] = sushi_model_info(host, port)
    return s


def tick(stdscr, args, state):
    cur = sample(args.host, args.port)
    prev = state["prev"]
    if not cur.get("_error"):
        state["history"].append(cur)

    ssd_hist = state.setdefault("ssd_hist", deque())
    if prev is not None and not cur.get("_error"):
        w_rate = rate_group(cur, prev, "write_bytes")
        hits = _label_delta(cur, prev, "tiers", "ssd")
        ssd_hist.append((cur["t"], None if w_rate is None else w_rate / 1e6, hits))
        prune_rate_hist(ssd_hist, 120.0)

    draw(stdscr, cur, prev, state["history"], state["start_time"],
         args.host, args.port, args.interval, state["rate_hist"], ssd_hist=ssd_hist)
    state["prev"] = cur if not cur.get("_error") else state["prev"]


def _label_delta(cur, prev, group, label):
    """Per-second rate of a labelled counter, or None when either sample lacks it."""
    a = (cur.get("labelled") or {}).get(group, {}).get(label)
    b = (prev.get("labelled") or {}).get(group, {}).get(label) if prev else None
    if a is None or b is None:
        return None
    dt = cur["t"] - prev["t"]
    return None if dt <= 0 or a < b else (a - b) / dt


def lab_sum(cur, group):
    """Total across all labels of a family.

    Needed because common.fetch_metrics keeps only the last label set per metric name, so
    the flat value for a labelled family is one arbitrary label, never the total.
    """
    d = (cur.get("labelled") or {}).get(group) or {}
    return sum(d.values()) if d else None


def rate_group(cur, prev, group):
    """Per-second rate of a whole labelled family summed across its labels."""
    a = lab_sum(cur, group)
    b = lab_sum(prev, group) if prev is not None else None
    if a is None or b is None:
        return None
    dt = cur["t"] - prev["t"]
    return None if dt <= 0 or a < b else (a - b) / dt


def lab_line(cur, group, unit=""):
    d = (cur.get("labelled") or {}).get(group) or {}
    if not d:
        return "N/A"
    return "  ".join(f"{k} {format_bytes(v)}{unit}" for k, v in
                     sorted(d.items(), key=lambda kv: -kv[1]) if v > 0) or "all zero"


def _pct(part, whole):
    return part / whole * 100 if whole else None


def draw(stdscr, cur, prev, history, start_time, host, port, interval, rate_hist=None,
         ssd_hist=None):
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    x = 0
    y = 0
    title = "Sushi Performance Dashboard"
    try:
        stdscr.addstr(y, x, "╔" + "═" * (width - 2) + "╗", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
        tpad = max(0, (width - 2 - len(title)) // 2)
        line = "║" + " " * tpad + title + " " * max(0, width - 2 - tpad - len(title)) + "║"
        stdscr.addstr(y, x, line[:width], curses.color_pair(COLOR_TITLE) | curses.A_BOLD)
        y += 1
        info = f"  Backend: sushi  Host: {host}:{port}  Uptime: {format_uptime(time.time() - start_time)}"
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
    y += 1

    running = num(cur, "vllm:num_requests_running")
    prefilling = num(cur, NS + "requests_prefilling")
    busy = running > 0 or prefilling > 0
    try:
        stdscr.addstr(y, x, f"  Status: OK ({'BUSY' if busy else 'IDLE'})",
                      curses.color_pair(COLOR_WARN if busy else COLOR_GREEN) | curses.A_BOLD)
    except curses.error:
        pass
    y += 1

    # ---- Model ----
    model = cur.get("model") or {}
    draw_box_start(stdscr, y, x, width, "Model")
    y += 1
    mstate = "loaded" if model.get("loaded", True) else "NOT LOADED"
    draw_row(stdscr, y, x, "", f"{model.get('id') or 'unknown'}  ({mstate})", width,
             value_color=COLOR_VALUE if model.get("loaded", True) else COLOR_RED)
    y += 1
    ctx = model.get("ctx") or 0
    detail = " · ".join(v for v in [
        model.get("arch"), model.get("quant"),
        f"ctx {format_num(ctx)}" if ctx else None,
        "MTP loaded" if model.get("mtp") else None,
        f"resident {format_bytes(model.get('resident') or 0)}B" if model.get("resident") else None,
    ] if v)
    draw_row(stdscr, y, x, "", detail or "—", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Live throughput ----
    tg = rate(cur, prev, NS + "generation_tokens_live")
    pp = rate(cur, prev, NS + "prefill_tokens_total")
    tg_avg, pp_avg = avg_rate(history, NS + "generation_tokens_live"), avg_rate(history, NS + "prefill_tokens_total")
    if rate_hist is not None:
        rate_hist.append((cur["t"], pp, tg))
        prune_rate_hist(rate_hist, 120.0)

    draw_box_start(stdscr, y, x, width, "Live Throughput (delta-sampled)")
    y += 1
    tg_color = COLOR_GOOD if (tg or 0) >= 30 else COLOR_WARN if (tg or 0) > 0 else COLOR_DIM
    draw_row(stdscr, y, x, "Decode TG (wall):",
             f"{format_speed(tg)} tok/s   avg {format_speed(tg_avg)}", width, value_color=tg_color)
    y += 1
    draw_row(stdscr, y, x, "Prefill PP (wall):",
             f"{format_speed(pp)} tok/s   avg {format_speed(pp_avg)}", width)
    y += 1
    exp, live = val(cur, NS + "prefill_tokens_expected"), val(cur, NS + "prefill_tokens_live")
    if exp and exp > 0:
        draw_bar_row(stdscr, y, x, "Prefill progress:", min(100.0, (live or 0) / exp * 100), width, COLOR_WARN)
        y += 1
        draw_row(stdscr, y, x, "", f"{live:,.0f} / {exp:,.0f} tokens computed this prefill", width)
        y += 1
    else:
        draw_row(stdscr, y, x, "Prefill progress:", "idle", width)
        y += 1
    draw_row(stdscr, y, x, "Slots:",
             f"running {int(running)}  waiting {int(num(cur, 'vllm:num_requests_waiting'))}  "
             f"prefilling {int(prefilling)}  decoding {txt(cur, NS + 'requests_decoding')}  "
             f"batch-group {txt(cur, NS + 'batched_group_size')}", width)
    y += 1
    if rate_hist and len(rate_hist) >= 2:
        pp_pts, tg_pts = [r[1] for r in rate_hist], [r[2] for r in rate_hist]
        draw_row(stdscr, y, x, f"PP 120s [{format_speed(max((v for v in pp_pts if v is not None), default=0.0))}]:",
                 f"[{sparkline(pp_pts)}]", width)
        y += 1
        draw_row(stdscr, y, x, f"TG 120s [{format_speed(max((v for v in tg_pts if v is not None), default=0.0))}]:",
                 f"[{sparkline(tg_pts)}]", width)
        y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- GPU & memory ----
    draw_box_start(stdscr, y, x, width, "GPU & Memory")
    y += 1
    util = val(cur, NS + "gpu_utilization_pct")
    ucolor = COLOR_WARN if (util or 0) >= 90 else COLOR_GOOD if (util or 0) > 0 else COLOR_DIM
    clock, cmax = val(cur, NS + "gpu_clock_mhz"), val(cur, NS + "gpu_clock_max_mhz")
    clock_s = "N/A" if clock is None else (f"{clock:.0f} MHz" + (f" / max {cmax:.0f}" if cmax else ""))
    draw_row(stdscr, y, x, "GPU:",
             ("N/A" if util is None else f"{util:.0f} %") + f"   clock {clock_s}", width, value_color=ucolor)
    y += 1
    mem = val(cur, NS + "memory_mb")
    draw_row(stdscr, y, x, "Footprint:", "N/A" if mem is None else f"{mem / 1024:.1f} GB", width)
    y += 1
    draw_row(stdscr, y, x, "MLX bytes:",
             f"active {format_bytes(num(cur, NS + 'mlx_active_bytes'))}B  "
             f"cache {format_bytes(num(cur, NS + 'mlx_cache_bytes'))}B  "
             f"ngram-warm {format_bytes(num(cur, NS + 'ngram_warm_bytes'))}B", width)
    y += 1
    stream_on = any(val(cur, k) for k in EXPERT_STREAM_KEYS)
    draw_row(stdscr, y, x, "Expert stream:",
             ("active  ssd-read " + format_bytes(num(cur, NS + "expert_stream_ssd_read_bytes_total"))
              + f"B  forwards {int(num(cur, NS + 'expert_stream_forwards_total'))}")
             if stream_on else "off (feature idle: all counters zero)", width,
             value_color=COLOR_WARN if stream_on else COLOR_DIM)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Speculative decoding ----
    lab = cur.get("labelled") or {}
    drafted, accepted = lab.get("drafted") or {}, lab.get("accepted") or {}
    tot_d = sum(drafted.values())
    tot_a = sum(accepted.values())
    draw_box_start(stdscr, y, x, width, "Speculative Decoding")
    y += 1
    acc = _pct(tot_a, tot_d)
    draw_row(stdscr, y, x, "Acceptance:",
             "N/A" if acc is None else f"{acc:.1f} %  ({format_num(tot_a)}/{format_num(tot_d)} tokens)",
             width, value_color=COLOR_GOOD if (acc or 0) >= 50 else COLOR_WARN)
    y += 1
    modes = sorted(set(drafted) | set(accepted), key=lambda m: -(drafted.get(m) or 0))
    for m in modes[:4]:
        d, a = drafted.get(m, 0.0), accepted.get(m, 0.0)
        if d <= 0 and a <= 0:
            continue
        pct = _pct(a, d)
        draw_row(stdscr, y, x, f"  {m}:",
                 f"drafted {format_num(d)}  accepted {format_num(a)}  "
                 + ("N/A" if pct is None else f"{pct:.1f} %"), width)
        y += 1
    draw_row(stdscr, y, x, "Rounds:",
             f"spec {txt(cur, NS + 'spec_rounds_total')}  plain {txt(cur, NS + 'spec_plain_rounds_total')}", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Prefix cache ----
    ptok = val(cur, "vllm:prompt_tokens_total")
    restored = val(cur, NS + "prefix_cache_tokens_total")
    computed = val(cur, NS + "prefill_tokens_total")
    tok_hit = _pct(restored, ptok) if (restored is not None and ptok) else None
    hits, queries = val(cur, "vllm:prefix_cache_hits_total"), val(cur, "vllm:prefix_cache_queries_total")
    q_hit = _pct(hits, queries) if (hits is not None and queries) else None

    draw_box_start(stdscr, y, x, width, "Prefix Cache")
    y += 1
    draw_row(stdscr, y, x, "Token hit rate:",
             "N/A" if tok_hit is None else f"{tok_hit:.1f} %  ({format_num(restored)}/{format_num(ptok)} restored)",
             width, value_color=COLOR_GREEN if (tok_hit or 0) >= 70 else COLOR_WARN)
    y += 1
    draw_row(stdscr, y, x, "Query hit rate:",
             "N/A" if q_hit is None else f"{q_hit:.1f} %  ({int(hits)}/{int(queries)})", width)
    y += 1
    if computed is not None and ptok is not None:
        draw_row(stdscr, y, x, "Computed vs restored:",
                 f"{format_num(computed)} computed of {format_num(ptok)} prompt tokens "
                 f"({format_num(ptok - computed)} served from cache)", width)
        y += 1
    tiers = lab.get("tiers") or {}
    if tiers:
        draw_row(stdscr, y, x, "Tier hits:",
                 "  ".join(f"{t} {int(v)}" for t, v in
                           sorted(tiers.items(), key=lambda kv: -kv[1])), width)
        y += 1
    draw_row(stdscr, y, x, "Hot bytes / evictions:",
             f"{format_bytes(num(cur, NS + 'prefix_cache_hot_bytes'))}B  /  "
             f"{txt(cur, NS + 'prefix_cache_evictions_total')}", width)
    y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- SSD tier (prefix cache on disk) ----
    # Sushi publishes write/store/evict byte counters per kind, tier hit counts, and nothing
    # about the tier's own size or capacity. So the footprint is measured from allocated
    # filesystem blocks and the only denominator available is the volume. The retired
    # --spill-cap option is deliberately NOT reintroduced. Read bytes are not published
    # either, so reads are shown as tier hit counts and the panel says so.
    tb, tf = cur.get("tier_bytes"), cur.get("tier_files")
    draw_box_start(stdscr, y, x, width, "SSD Tier (prefix cache)")
    y += 1
    if tb is None:
        draw_row(stdscr, y, x, "On disk:", "N/A (tier not on this host)", width,
                 value_color=COLOR_DIM)
        y += 1
    else:
        draw_row(stdscr, y, x, "On disk:", f"{tb / 2 ** 30:.1f} GiB in {tf} files", width)
        y += 1
    vt, vf = cur.get("vol_total"), cur.get("vol_free")
    if vt and vf is not None:
        used_pct = (vt - vf) / vt * 100
        draw_bar_row(stdscr, y, x, "Volume used:", used_pct, width,
                     COLOR_RED if used_pct >= 90 else COLOR_WARN if used_pct >= 80 else COLOR_GOOD)
        y += 1
        draw_row(stdscr, y, x, "", f"{vf / 2 ** 30:.0f} GiB free of {vt / 2 ** 30:.0f} GiB"
                                   f"  (tier is {tb / vt * 100:.1f}% of the volume)"
                 if tb is not None else f"{vf / 2 ** 30:.0f} GiB free of {vt / 2 ** 30:.0f} GiB", width)
        y += 1

    w_rate = rate_group(cur, prev, "write_bytes")
    w_total = lab_sum(cur, "write_bytes")
    draw_row(stdscr, y, x, "Writes:",
             f"{format_speed(None if w_rate is None else w_rate / 1e6)} MB/s   "
             f"total {format_bytes(w_total) if w_total is not None else 'N/A'}", width)
    y += 1
    draw_row(stdscr, y, x, "  by kind:", lab_line(cur, "write_bytes"), width)
    y += 1
    st_total = lab_sum(cur, "store_bytes")
    failed = val(cur, NS + "prefix_cache_write_failed_bytes_total")
    draw_row(stdscr, y, x, "Stored:",
             f"{format_bytes(st_total) if st_total is not None else 'N/A'}   "
             f"write-failed {'N/A' if failed is None else format_bytes(failed)}", width,
             value_color=COLOR_RED if (failed or 0) > 0 else COLOR_VALUE)
    y += 1
    ev_b = lab_sum(cur, "evicted_bytes")
    ev_n = lab_sum(cur, "evictions")
    draw_row(stdscr, y, x, "Evicted:",
             f"{format_bytes(ev_b) if ev_b is not None else 'N/A'} in "
             f"{int(ev_n) if ev_n is not None else 'N/A'} ops", width)
    y += 1
    tiers = (cur.get("labelled") or {}).get("tiers") or {}
    ssd_rate = _label_delta(cur, prev, "tiers", "ssd")
    draw_row(stdscr, y, x, "Tier hits:",
             ("  ".join(f"{t} {int(v)}" for t, v in sorted(tiers.items(), key=lambda kv: -kv[1])) or "N/A")
             + (f"   ssd {ssd_rate:.2f}/s" if ssd_rate is not None else ""), width)
    y += 1
    draw_row(stdscr, y, x, "Reads:",
             "byte counter not published — hit counts above are the only read signal", width,
             value_color=COLOR_DIM)
    y += 1
    if ssd_hist and len(ssd_hist) >= 2:
        w_pts = [p[1] for p in ssd_hist]
        h_pts = [p[2] for p in ssd_hist]
        draw_row(stdscr, y, x,
                 f"Write MB/s 120s [{format_speed(max((v for v in w_pts if v is not None), default=0.0))}]:",
                 f"[{sparkline(w_pts)}]", width)
        y += 1
        draw_row(stdscr, y, x,
                 f"SSD hits/s 120s [{format_speed(max((v for v in h_pts if v is not None), default=0.0))}]:",
                 f"[{sparkline(h_pts)}]", width)
        y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    # ---- Totals ----
    draw_box_start(stdscr, y, x, width, "Totals")
    y += 1
    draw_row(stdscr, y, x, "Requests:",
             f"{txt(cur, 'vllm:request_success_total')} ok, {txt(cur, 'vllm:request_cancelled_total')} cancelled, "
             f"{txt(cur, NS + 'request_failed_total')} failed, {txt(cur, NS + 'request_rejected_total')} rejected", width)
    y += 1
    draw_row(stdscr, y, x, "Prompt / Completion:",
             f"{txt(cur, 'vllm:prompt_tokens_total')} / {txt(cur, 'vllm:generation_tokens_total')}", width)
    y += 1
    serial = lab.get("serial") or {}
    tops = sorted(((k, v) for k, v in serial.items() if v > 0), key=lambda kv: -kv[1])[:3]
    draw_row(stdscr, y, x, "Serial decode:", "  ".join(f"{k} {int(v)}" for k, v in tops) or "none", width)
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
