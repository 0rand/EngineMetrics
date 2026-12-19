"""Tests for the sushi backend.

Sushi is an mlx-serve fork that renamed its native namespace to `sushi:` while still
emitting the `vllm:*` compat counters. Two properties matter and are asserted here against
a fixture rather than a live server:

  1. detection returns "sushi", not "vllm" — Sushi emits both prefixes;
  2. a metric the engine does not emit yields None / "N/A", never a fabricated 0.0 —
     the defect that made the mlx-serve backend unsafe to point at Sushi.
"""

import contextlib
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines import ENGINES, detect_backend, sushi

SUSHI_TEXT = """\
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total 1000
vllm:generation_tokens_total 500
vllm:request_success_total 10
vllm:request_cancelled_total 1
vllm:num_requests_running 2
vllm:num_requests_waiting 0
vllm:prefix_cache_hits_total 8
vllm:prefix_cache_queries_total 10
vllm:e2e_request_latency_seconds_sum 30
vllm:e2e_request_latency_seconds_count 10
vllm:request_prefill_time_seconds_sum 5
vllm:request_prefill_time_seconds_count 10
vllm:request_decode_time_seconds_sum 20
vllm:request_decode_time_seconds_count 10
vllm:time_to_first_token_seconds_sum 1
vllm:time_to_first_token_seconds_count 10
sushi:prefill_tokens_total 200
sushi:prefix_cache_tokens_total 800
sushi:generation_tokens_live 512
sushi:prefill_tokens_live 20
sushi:prefill_tokens_expected 100
sushi:gpu_utilization_pct 95
sushi:gpu_clock_mhz 1532
sushi:gpu_clock_max_mhz 1600
sushi:memory_mb 72149
sushi:mlx_active_bytes 72105410568
sushi:mlx_cache_bytes 0
sushi:ngram_warm_bytes 0
sushi:requests_prefilling 1
sushi:requests_decoding 2
sushi:batched_group_size 4
sushi:token_cache_bytes 44200154
sushi:token_cache_hits_total 3
sushi:token_cache_misses_total 7
sushi:prefix_cache_hot_bytes 1024
sushi:prefix_cache_evictions_total 2
sushi:prefix_cache_write_bytes_total 4096
sushi:request_failed_total 0
sushi:request_rejected_total 0
sushi:generation_tokens_unfinished_total 3
sushi:spec_rounds_total 40
sushi:spec_plain_rounds_total 12
sushi:prefix_cache_tier_hits_total{tier="hot"} 0
sushi:prefix_cache_tier_hits_total{tier="ssd"} 242
sushi:prefix_cache_tier_hits_total{tier="held"} 1473
sushi:prefix_cache_write_bytes_total{kind="kv"} 1000
sushi:prefix_cache_write_bytes_total{kind="ssm"} 2000
sushi:prefix_cache_write_failed_bytes_total 40628
sushi:prefix_cache_store_bytes_total{kind="kv"} 900
sushi:prefix_cache_store_bytes_total{kind="ssm"} 1800
sushi:prefix_cache_evictions_total{tier="ssd"} 7
sushi:prefix_cache_evicted_bytes_total{tier="ssd"} 500
sushi:prompt_tok_cache_hits_total{kind="prefix"} 12
sushi:spec_drafted_tokens_total{mode="mtp"} 1000
sushi:spec_drafted_tokens_total{mode="dspark"} 0
sushi:spec_accepted_tokens_total{mode="mtp"} 600
sushi:spec_accepted_tokens_total{mode="dspark"} 0
sushi:decode_serial_total{reason="spec_active"} 5
sushi:decode_serial_total{reason="grammar"} 1
sushi:expert_stream_cache_bytes 0
sushi:expert_stream_ssd_read_bytes_total 0
sushi:expert_stream_forwards_total 0
"""

MODELS_JSON = {"data": [{"id": "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw",
                         "loaded": True, "context_length": 1048576,
                         "meta": {"architecture": "qwen4_exp", "mtp_loaded": True}}]}


def parse(text):
    """Unlabelled last-value map, matching what common.fetch_metrics returns."""
    out = {}
    for line in text.split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split(" ")
        if len(parts) >= 2:
            out[parts[0]] = float(parts[-1])
    return out


@contextlib.contextmanager
def fake_engine(text=SUSHI_TEXT, models=MODELS_JSON):
    """Serve `text` from /metrics to both detect_backend and sushi.sample, no network.

    curses.color_pair() is patched out because it raises without initscr(), and draw()
    swallows curses.error — unpatched, every row would silently render nothing.
    """
    metrics = parse(text)
    with mock.patch("engines.common.http_get", return_value=text), \
         mock.patch("engines.common.fetch_metrics", return_value=(metrics, None)), \
         mock.patch("engines.common.fetch_json", return_value=models), \
         mock.patch("engines.sushi.http_get", return_value=text), \
         mock.patch("engines.sushi.fetch_metrics", return_value=(metrics, None)), \
         mock.patch("engines.sushi.fetch_json", return_value=models), \
         mock.patch("curses.color_pair", return_value=0), \
         mock.patch("engines.common.curses.color_pair", return_value=0), \
         mock.patch("engines.sushi.tier_footprint", return_value=(30 * 2 ** 30, 104)), \
         mock.patch("engines.sushi.shutil.disk_usage",
                    return_value=type("U", (), {"total": 1000 * 2 ** 30, "used": 400 * 2 ** 30,
                                                "free": 600 * 2 ** 30})()):
        yield metrics


class FakeStdscr:
    """Minimal curses window stand-in: records addstr calls, tolerates any size."""

    def __init__(self, rows=60, cols=200):
        self.rows, self.cols = rows, cols
        self.lines = {}

    def getmaxyx(self):
        return self.rows, self.cols

    def addstr(self, y, x, s="", attr=0):
        self.lines[y] = self.lines.get(y, "").ljust(x) + str(s)

    def erase(self):
        self.lines = {}

    def refresh(self):
        pass

    def text(self):
        return "\n".join(self.lines[k] for k in sorted(self.lines))


class DetectionTest(unittest.TestCase):
    def test_registered(self):
        self.assertIn("sushi", ENGINES)

    def test_sushi_wins_over_vllm(self):
        with fake_engine():
            self.assertEqual(detect_backend("h", 1), "sushi")

    def test_mlx_serve_still_detected(self):
        with fake_engine("mlx_serve:prefill_tokens_total 1\nvllm:prompt_tokens_total 1\n"):
            self.assertEqual(detect_backend("h", 1), "mlx-serve")

    def test_plain_vllm_still_detected(self):
        with fake_engine("vllm:prompt_tokens_total 1\n"):
            self.assertEqual(detect_backend("h", 1), "vllm")

    def test_tensorfold_still_detected(self):
        with fake_engine("tensorfold:requests_running 1\n"):
            self.assertEqual(detect_backend("h", 1), "tensorfold")


class SampleTest(unittest.TestCase):
    def test_every_declared_key_resolves(self):
        with fake_engine():
            s = sushi.sample("h", 1)
            self.assertEqual([k for k in sushi.KEYS if s.get(k) is None], [])

    def test_absent_metric_is_none_not_zero(self):
        s = sushi.sample("h", 1)
        s["sushi:gpu_utilization_pct"] = None
        self.assertIsNone(sushi.val(s, "sushi:gpu_utilization_pct"))
        self.assertEqual(sushi.txt(s, "sushi:gpu_utilization_pct"), "N/A")
        self.assertEqual(sushi.num(s, "sushi:gpu_utilization_pct"), 0.0)

    def test_labelled_families_parsed(self):
        with fake_engine():
            lab = sushi.sample("h", 1)["labelled"]
        self.assertEqual(lab["tiers"], {"hot": 0.0, "ssd": 242.0, "held": 1473.0})
        self.assertEqual(lab["drafted"]["mtp"], 1000.0)
        self.assertEqual(lab["accepted"]["mtp"], 600.0)
        self.assertEqual(lab["serial"]["grammar"], 1.0)

    def test_multi_label_regex_needs_no_trailing_space(self):
        # a real regression guard: the label key class must be `+`, not a single char
        self.assertTrue(sushi._LINE_RE.match('sushi:prefix_cache_tier_hits_total{tier="hot"} 0'))
        self.assertIsNone(sushi._LINE_RE.match('sushi:x{1="a"} 0'))

    def test_lab_sum_totals_across_labels_not_the_last_one(self):
        """common.fetch_metrics keeps only the last label set per name, so the flat value of
        a labelled family is one arbitrary kind — summing labels is the only correct total."""
        with fake_engine():
            cur = sushi.sample("h", 1)
        self.assertEqual(sushi.lab_sum(cur, "write_bytes"), 3000.0)   # kv 1000 + ssm 2000
        self.assertEqual(sushi.lab_sum(cur, "store_bytes"), 2700.0)
        self.assertEqual(sushi.lab_sum(cur, "evictions"), 7.0)
        self.assertNotEqual(sushi.lab_sum(cur, "write_bytes"),
                            sushi.val(cur, "sushi:prefix_cache_write_bytes_total"))

    def test_rate_group_over_labelled_family(self):
        with fake_engine():
            cur = sushi.sample("h", 1)
        prev = dict(cur, t=cur["t"] - 2.0)
        prev["labelled"] = dict(cur["labelled"],
                                write_bytes={"kv": 500.0, "ssm": 1000.0})
        self.assertAlmostEqual(sushi.rate_group(cur, prev, "write_bytes"), 750.0)


class TierFootprintTest(unittest.TestCase):
    def test_counts_allocated_blocks_not_apparent_size(self):
        """Sushi's packs are sparse; summing st_size would report ~3x the real disk usage."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sparse.pack")
            with open(p, "wb") as fh:
                fh.truncate(64 * 2 ** 20)          # 64 MiB apparent, ~0 allocated
            apparent = os.stat(p).st_size
            nbytes, nfiles = sushi.tier_footprint(path=d, ttl=0, now=time.time() + 1e6)
            self.assertEqual(nfiles, 1)
            self.assertEqual(apparent, 64 * 2 ** 20)
            self.assertLess(nbytes, apparent, "sparse file must not be counted at apparent size")

    def test_missing_dir_reports_none_not_zero(self):
        b, f = sushi.tier_footprint(path="/nonexistent/sushi/tier", ttl=0, now=time.time() + 2e6)
        self.assertIsNone(b)
        self.assertIsNone(f)


class RateTest(unittest.TestCase):
    def setUp(self):
        ctx = fake_engine()
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.cur = sushi.sample("h", 1)

    def test_none_until_two_samples(self):
        self.assertIsNone(sushi.rate(self.cur, None, "sushi:generation_tokens_live"))

    def test_none_when_metric_absent(self):
        older = dict(self.cur, t=self.cur["t"] - 2.0)
        self.assertIsNone(sushi.rate({"t": self.cur["t"], "sushi:gpu_clock_mhz": None},
                                     older, "sushi:gpu_clock_mhz"))

    def test_rate_over_wall_seconds(self):
        older = dict(self.cur, t=self.cur["t"] - 2.0,
                     **{"sushi:generation_tokens_live": self.cur["sushi:generation_tokens_live"] - 100})
        self.assertAlmostEqual(sushi.rate(self.cur, older, "sushi:generation_tokens_live"), 50.0)

    def test_counter_reset_yields_no_negative_rate(self):
        older = dict(self.cur, t=self.cur["t"] - 1.0,
                     **{"sushi:generation_tokens_live": self.cur["sushi:generation_tokens_live"] + 999})
        self.assertIsNone(sushi.rate(self.cur, older, "sushi:generation_tokens_live"))
        self.assertIsNone(sushi.avg_rate([older, self.cur], "sushi:generation_tokens_live"))


class RenderTest(unittest.TestCase):
    """draw() must run inside the patched context: curses.color_pair() is evaluated at the
    call site and draw() swallows curses.error, so an unpatched call renders nothing."""

    def setUp(self):
        self.ctx = fake_engine()
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        self.cur = sushi.sample("h", 1)

    def test_frame_shows_real_values_not_placeholders(self):
        prev = dict(self.cur, t=self.cur["t"] - 2.0,
                    **{"sushi:generation_tokens_live": self.cur["sushi:generation_tokens_live"] - 200,
                       "sushi:prefill_tokens_total": self.cur["sushi:prefill_tokens_total"] - 400})
        scr = FakeStdscr()
        sushi.draw(scr, self.cur, prev, [prev, self.cur], 0.0, "h", 1, 2, [])
        out = scr.text()
        self.assertGreater(len(out), 500, "render produced almost nothing — patches not applied?")
        for expect in ("Sushi Performance", "Backend: sushi", "Decode TG", "100.0 tok/s",
                       "Prefill PP", "200.0 tok/s", "95 %", "70.5 GB", "60.0 %",
                       "ssd 242", "off (feature idle", "qwen4_exp",
                       "Rounds: spec 40  plain 12"):
            self.assertIn(expect, out, f"missing {expect!r} in:\n{out}")

    def test_ssd_tier_box_replaces_cumulative_averages(self):
        prev = dict(self.cur, t=self.cur["t"] - 2.0)
        prev_lab = {g: dict(v) for g, v in self.cur["labelled"].items()}
        for g in ("write_bytes", "store_bytes"):
            prev_lab[g]["kv"] -= 500.0
            prev_lab[g]["ssm"] -= 1000.0
        prev["labelled"] = prev_lab
        scr = FakeStdscr()
        sushi.draw(scr, self.cur, prev, [prev, self.cur], 0.0, "h", 1, 2, [])
        out = scr.text()
        for expect in ("SSD Tier (prefix cache)", "On disk: 30.0 GiB in 104 files",
                       "Writes:", "by kind:", "Stored:", "Evicted:", "Tier hits:",
                       "byte counter not published"):
            self.assertIn(expect, out, f"missing {expect!r} in:\n{out}")
        self.assertNotIn("Averages (cumulative)", out)

    def test_volume_bar_renders_without_any_cli_capacity_flag(self):
        """No capacity gauge and no --spill-cap: the volume is the only honest denominator."""
        prev = dict(self.cur, t=self.cur["t"] - 2.0)
        scr = FakeStdscr()
        sushi.draw(scr, self.cur, prev, [prev, self.cur], 0.0, "h", 1, 2, [])
        out = scr.text()
        self.assertIn("Volume used:", out)
        self.assertIn("█", out)
        self.assertIn("GiB free of", out)
        self.assertNotIn("--spill-cap", out)

    def test_backend_reads_no_undefined_cli_args(self):
        """Contract: every CLI attribute the backend reads must exist in the parser.

        This is the check that would have caught the fill bar silently never rendering:
        sushi read args.spill_cap, but --spill-cap had been retired from the parser, and
        getattr(..., None) turned that into a permanent no-op that no renderer test saw.

        Both access forms are matched. Matching only `args.x` would miss `getattr(args,
        "x", default)` — which is precisely how the original defect hid from this test.
        """
        import inspect
        import re
        from engine_metrics import parse_args
        defined = set(vars(parse_args([])))
        src = inspect.getsource(sushi)
        read = set(re.findall(r"args\.([a-z_][a-z0-9_]*)", src))
        read |= set(re.findall(r'getattr\(\s*args\s*,\s*["\']([a-z_][a-z0-9_]*)["\']', src))
        self.assertEqual(sorted(read - defined), [],
                         f"sushi reads args.{sorted(read - defined)} that the CLI never defines")

    def test_tier_absent_when_not_on_this_host(self):
        cur = dict(self.cur, tier_bytes=None, tier_files=None)
        scr = FakeStdscr()
        sushi.draw(scr, cur, None, [cur], 0.0, "h", 1, 2, [])
        self.assertIn("tier not on this host", scr.text())
        self.assertNotIn("On disk: 0.0 GiB", scr.text())

    def test_first_frame_reports_no_rates(self):
        scr = FakeStdscr()
        sushi.draw(scr, self.cur, None, [self.cur], 0.0, "h", 1, 2, [])
        self.assertIn("Decode TG (wall):", scr.text())

    def test_down_engine_shows_status_not_crash(self):
        scr = FakeStdscr()
        sushi.draw(scr, {"t": 0.0, "_error": "connection refused"}, None, [], 0.0,
                   "h", 1, 2, [])
        self.assertIn("DOWN", scr.text())

    def test_missing_optional_metrics_render_na(self):
        """The whole reason this backend exists: absent must not become 0."""
        cur = dict(self.cur)
        for k in ("sushi:gpu_utilization_pct", "sushi:memory_mb", "sushi:gpu_clock_mhz",
                  "sushi:ngram_warm_bytes", "sushi:prefill_tokens_expected",
                  "sushi:prefill_tokens_live", "sushi:requests_decoding",
                  "sushi:batched_group_size", "sushi:prefix_cache_tokens_total"):
            cur[k] = None
        scr = FakeStdscr()
        sushi.draw(scr, cur, None, [cur], 0.0, "h", 1, 2, [])
        out = scr.text()
        self.assertIn("N/A", out)
        self.assertNotIn("Footprint: 0.0 GB", out)
        self.assertNotIn("GPU: 0 %", out)


if __name__ == "__main__":
    unittest.main()
