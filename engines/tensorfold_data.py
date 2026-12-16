"""TensorFold label populations, reset-safe arithmetic and bounded asynchronous targets."""

import math
import threading
import time

from .common import http_error, percentile_from_buckets

PREFIX = "tensorfold:"


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return None


def label_key(labels):
    return tuple(sorted(labels.items()))


def series(sample, name):
    return sample.get("_series", {}).get(PREFIX + name, [])


def population(sample, name, rank=None):
    """Keep distinct label sets; optionally select a physical rank."""
    result = {}
    for labels, value in series(sample, name):
        if rank is not None and labels.get("rank", str(rank)) != str(rank):
            continue
        key = label_key(labels)
        if key in result or number(value) is None:
            return {}
        result[key] = value
    return result


def metric(raw_series, name, rank=0):
    """Head-owned logical totals by default; physical targets select their own rank."""
    values = population({"_series": raw_series}, name, rank)
    return sum(values.values()) if values else None


def same_instance(cur, prev):
    return (prev is not None and not cur.get("_error") and not prev.get("_error")
            and cur.get("_instance") == prev.get("_instance"))


def counter_rate(cur, prev, numerator, denominator="t"):
    if not same_instance(cur, prev):
        return None
    values = [cur.get(numerator), prev.get(numerator), cur.get(denominator), prev.get(denominator)]
    if any(number(value) is None for value in values):
        return None
    delta, elapsed = values[0] - values[1], values[2] - values[3]
    return delta / elapsed if delta >= 0 and elapsed > 0 else None


def deltas(cur, prev, name):
    if not same_instance(cur, prev) or cur["t"] <= prev["t"]:
        return {}
    before = population(prev, name)
    return {key: value - before[key] for key, value in population(cur, name).items()
            if key in before and value >= before[key]}


def rates(cur, prev, name):
    return {key: value / (cur["t"] - prev["t"])
            for key, value in deltas(cur, prev, name).items()}


def reset_detected(cur, prev):
    if prev is None:
        return False
    if cur.get("_instance") != prev.get("_instance"):
        return True
    for full_name in cur.get("_series", {}):
        if full_name.endswith(("_total", "_count", "_sum", "_bucket")):
            name = full_name[len(PREFIX):]
            old = population(prev, name)
            if any(key in old and value < old[key] for key, value in population(cur, name).items()):
                return True
    return False


def histograms(cur, prev=None, window=False):
    """Match every bucket/count/sum by ALL labels except le, including rank/outcome/source.

    Return lifetime or interval populations. Invalid/missing/reset populations are absent;
    an observed empty population has count=0 and undefined quantiles, never fabricated zero.
    """
    result = {}
    if window and not same_instance(cur, prev):
        return result
    for full_name in cur.get("_series", {}):
        if not full_name.endswith("_bucket"):
            continue
        base = full_name[len(PREFIX):-7]
        counts = deltas(cur, prev, base + "_count") if window else population(cur, base + "_count")
        sums = deltas(cur, prev, base + "_sum") if window else population(cur, base + "_sum")
        old_buckets = population(prev, base + "_bucket") if window else {}
        grouped = {}
        invalid = set()
        for labels, raw in series(cur, base + "_bucket"):
            labels = dict(labels)
            boundary = labels.pop("le", None)
            key = label_key(labels)
            try:
                upper = float(boundary)
            except (TypeError, ValueError):
                invalid.add(key)
                continue
            value = number(raw)
            if window:
                old = old_buckets.get(label_key(dict(labels, le=boundary)))
                value = value - old if value is not None and old is not None and value >= old else None
            buckets = grouped.setdefault(key, {})
            if value is None or math.isnan(upper) or upper < 0 or upper in buckets:
                invalid.add(key)
            else:
                buckets[upper] = value
        for key, buckets in grouped.items():
            count = counts.get(key)
            ordered = sorted(buckets.items())
            if (key in invalid or count is None or buckets.get(math.inf) != count
                    or any(a[1] > b[1] for a, b in zip(ordered, ordered[1:]))):
                continue
            total = sums.get(key)
            result[(base, key)] = {
                "count": count, "mean": total / count if total is not None and count else None,
                "p50": percentile_from_buckets(buckets, count, .5),
                "p90": percentile_from_buckets(buckets, count, .9),
                "p99": percentile_from_buckets(buckets, count, .99),
                "population": "window" if window else "lifetime",
            }
    return result


def freshness(sample, now=None, stale_after=10):
    if sample is None:
        return "pending"
    if sample.get("_error"):
        return "down"
    now = time.time() if now is None else now
    received = sample.get("_received", sample.get("t", now))
    if now - received > stale_after:
        return "stale (HTTP sample)"
    timestamps = [value for _, value in series(sample, "telemetry_snapshot_timestamp_seconds")]
    if timestamps and any(value <= 0 or now - value > stale_after for value in timestamps):
        return "stale (producer)"
    return "active" if timestamps else "freshness unreported"


def feature_states(sample, now=None, stale_after=10):
    stale = freshness(sample, now, stale_after).startswith("stale")
    result = []
    for labels, value in series(sample, "telemetry_feature_info"):
        if value == 1:
            state = labels.get("state", "unreported")
            if stale and state == "active":
                state = "stale"
            result.append((labels.get("rank", "-"), labels.get("feature", "unknown"), state))
    return result


class Target:
    """One daemon worker, one in-flight request, no queued polling and no overlap.

    The UI only schedules due work and copies immutable results. Network delays on a
    worker/vision target cannot hold up the head's worker or the terminal input loop.
    """

    def __init__(self, read, interval):
        self.read = read
        self.interval = interval
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._busy = False
        self._due = 0
        self._current = None
        self._previous = None
        self._sequence = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="metrics-poll")
        self._thread.start()

    def schedule(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._closed or self._busy or now < self._due:
                return False
            self._busy = True
            self._due = now + self.interval
            self._wake.set()
            return True

    def snapshot(self):
        with self._lock:
            return self._current, self._previous, self._sequence

    def clear_baseline(self):
        with self._lock:
            self._previous = None
            self._current = None

    def close(self):
        with self._lock:
            self._closed = True
        self._wake.set()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                if self._closed:
                    return
            try:
                sample = self.read()
            except Exception as error:
                sample = {"t": time.time(), "_error": http_error(error), "_series": {}}
            sample["_received"] = time.time()
            with self._lock:
                before = self._current
                self._previous = (before if before and not sample.get("_error")
                                  and not before.get("_error") and not reset_detected(sample, before) else None)
                self._current = sample
                self._sequence += 1
                self._busy = False
                # A slow scrape never generates a queued catch-up burst.
                self._due = max(self._due, time.monotonic() + self.interval)
