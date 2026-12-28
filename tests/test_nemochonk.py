"""Tests for the nemochonk backend (MiaAI-Lab nemochonk-engine, NemoChonk-Flash-422B).

The engine emits `vllm:*` compat counters *and* its own `nemochonk_*` natives, and publishes
no histograms. Three properties are asserted here against a captured fixture, not a live
server:

  1. detection returns "nemochonk", not "vllm" — it emits both prefixes;
  2. a metric the engine does not emit yields None / "N/A", never a fabricated 0.0;
  3. prefill compute is `prompt_tokens_total - prompt_tokens_cached_total`, because the
     compat prompt counter includes cache-restored tokens (1.51M of 1.79M in the capture).

Fixtures are the real `/metrics`, `/health` and `/props` bodies captured from a TP=2
FITQ2-3.5bpw deployment on 2x DGX Spark (2026-12-28).
"""

import contextlib
import unittest
from unittest import mock

from engines import ENGINES, detect_backend, nemochonk

NEMO_TEXT = """\
# HELP nemochonk_up Engine health status (1=up).
# TYPE nemochonk_up gauge
nemochonk_up 1
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 1
vllm:num_requests_waiting{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 0
vllm:gpu_cache_usage_perc{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 0.025214
vllm:prompt_tokens_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 1795937
vllm:generation_tokens_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 241966
vllm:prefix_cache_hits_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 634
vllm:prefix_cache_queries_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 746
nemochonk_prompt_tokens_cached_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 1514509
nemochonk_mtp_drafted_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 95958
nemochonk_mtp_accepted_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 65410
nemochonk_copy_draft_accepted_total{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 12695
nemochonk_max_model_len{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 1048576
nemochonk_max_slots{model_name="NemoChonk-Flash-422B-FITQ2-3.5bpw"} 4
"""

HEALTH = {
    "status": "ok", "device": "NVIDIA GB10", "sm": "12.1", "vision": False,
    "max_slots": 4, "active_sessions": 1, "pending_requests": 0,
    "max_seq_len": 1048576, "kv_used_tokens": 50432, "kv_capacity_tokens": 2000128,
    "kv_paged": True, "kv_used_pages": 197, "kv_total_pages": 7813,
    "prompt_tokens_total": 1795937, "cached_tokens_total": 1514509,
    "generation_tokens_total": 241967, "prefix_cache_hits": 634,
    "prefix_cache_queries": 746, "mtp_drafted_total": 95958,
    "mtp_accepted_total": 65410, "copy_draft_accepted_total": 12695,
}

PROPS = {
    "default_generation_settings": {"n_ctx": 1048576, "model": "NemoChonk-Flash-422B-FITQ2-3.5bpw"},
    "total_slots": 4,
    "model_path": "NemoChonk-Flash-422B-FITQ2-3.5bpw",
    "modalities": {"vision": False, "audio": False},
}


def parse(text):
    """Unlabelled last-value map, matching what common.fetch_metrics returns."""
    out = {}
    for line in text.split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split(" ")
        if len(parts) >= 2:
            out[parts[0].split("{")[0]] = float(parts[-1])
    return out


def _json_by_path(path):
    if path == "/health":
        return HEALTH
    if path == "/props":
        return PROPS
    return None


@contextlib.contextmanager
def fake_engine(text=NEMO_TEXT, health=HEALTH, props=PROPS):
    """Serve the fixtures to both detect_backend and nemochonk.sample, no network.

    curses.color_pair() is patched out because it raises without initscr(), and draw()
    swallows curses.error — unpatched, every row would silently render nothing.
    """
    metrics = parse(text)

    def fetch_json(host, port, path, *a, **kw):
        return health if path == "/health" else (props if path == "/props" else None)

    with mock.patch("engines.common.http_get", return_value=text), \
         mock.patch("engines.common.fetch_metrics", return_value=(metrics, None)), \
         mock.patch("engines.common.fetch_json", side_effect=fetch_json), \
         mock.patch("engines.nemochonk.fetch_metrics", return_value=(metrics, None)), \
         mock.patch("engines.nemochonk.fetch_json", side_effect=fetch_json), \
         mock.patch("curses.color_pair", return_value=0), \
         mock.patch("engines.common.curses.color_pair", return_value=0):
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
        self.assertIn("nemochonk", ENGINES)

    def test_nemochonk_wins_over_vllm(self):
        with fake_engine():
            self.assertEqual(detect_backend("h", 1), "nemochonk")

    def test_plain_vllm_still_detected(self):
        with fake_engine("vllm:prompt_tokens_total 1\n"):
            self.assertEqual(detect_backend("h", 1), "vllm")

    def test_sushi_still_detected(self):
        with fake_engine("sushi:memory_mb 1\nvllm:prompt_tokens_total 1\n"):
            self.assertEqual(detect_backend("h", 1), "sushi")

    def test_tensorfold_still_detected(self):
        with fake_engine("tensorfold:requests_running 1\n"):
            self.assertEqual(detect_backend("h", 1), "tensorfold")


class SampleTest(unittest.TestCase):
    def test_every_declared_key_resolves(self):
        with fake_engine():
            s = nemochonk.sample("h", 1)
            self.assertEqual([k for k in nemochonk.KEYS if s.get(k) is None], [])

    def test_health_census_merged(self):
        with fake_engine():
            s = nemochonk.sample("h", 1)
            self.assertEqual(s["kv_total_pages"], 7813)
            self.assertEqual(s["kv_capacity_tokens"], 2000128)
            self.assertEqual(s["device"], "NVIDIA GB10")
            self.assertIs(s["vision"], False)

    def test_absent_metric_is_none_not_zero(self):
        stripped = "\n".join(l for l in NEMO_TEXT.splitlines()
                             if "prefix_cache" not in l and "gpu_cache" not in l)
        with fake_engine(stripped):
            s = nemochonk.sample("h", 1)
            self.assertIsNone(s["vllm:prefix_cache_hits_total"])
            self.assertIsNone(s["vllm:gpu_cache_usage_perc"])
            self.assertEqual(nemochonk.txt(s, "vllm:prefix_cache_hits_total"), "N/A")

    def test_computed_prefill_subtracts_cache_restored_tokens(self):
        with fake_engine():
            s = nemochonk.sample("h", 1)
            self.assertEqual(s["computed_prompt_tokens_total"], 1795937 - 1514509)

    def test_props_model_card_present(self):
        with fake_engine():
            s = nemochonk.sample("h", 1)
            self.assertEqual(s["props"]["total_slots"], 4)


class RateTest(unittest.TestCase):
    def _pair(self, **over):
        base = {"t": 1000.0, "vllm:generation_tokens_total": 1000.0,
                "vllm:prompt_tokens_total": 5000.0,
                "nemochonk_prompt_tokens_cached_total": 4000.0,
                "computed_prompt_tokens_total": 1000.0,
                "nemochonk_mtp_accepted_total": 100.0,
                "nemochonk_mtp_drafted_total": 200.0,
                "nemochonk_copy_draft_accepted_total": 5.0}
        b = dict(base, t=1010.0, **over)
        return base, b

    def test_none_until_two_samples(self):
        base, _ = self._pair()
        self.assertIsNone(nemochonk._wall_rate(base, None, "vllm:generation_tokens_total"))

    def test_wall_rate_over_seconds(self):
        a, b = self._pair(**{"vllm:generation_tokens_total": 1450.0})
        self.assertAlmostEqual(nemochonk._wall_rate(b, a, "vllm:generation_tokens_total"), 45.0)

    def test_counter_reset_yields_no_negative_rate(self):
        a, b = self._pair(**{"vllm:generation_tokens_total": 10.0})
        self.assertIsNone(nemochonk._wall_rate(b, a, "vllm:generation_tokens_total"))

    def test_missing_metric_yields_none_rate(self):
        a, b = self._pair()
        b = dict(b, **{"vllm:generation_tokens_total": None})
        self.assertIsNone(nemochonk._wall_rate(b, a, "vllm:generation_tokens_total"))

    def test_mtp_acceptance_ratio(self):
        a, b = self._pair(**{"nemochonk_mtp_accepted_total": 260.0,
                             "nemochonk_mtp_drafted_total": 400.0})
        d_acc = nemochonk._delta(b, a, "nemochonk_mtp_accepted_total")
        d_dtok = nemochonk._delta(b, a, "nemochonk_mtp_drafted_total")
        self.assertAlmostEqual(d_acc / d_dtok * 100.0, 80.0)


class RenderTest(unittest.TestCase):
    def _frame(self, text=NEMO_TEXT):
        # draw() must run inside the patch context: curses.color_pair() raises outside
        # initscr(), and the draw helpers swallow curses.error — rendering after the patch
        # exits produces a silently empty screen instead of an error.
        with fake_engine(text):
            a = nemochonk.sample("h", 1)
            b = nemochonk.sample("h", 1)
            b["t"] = a["t"] + 10.0
            b["vllm:generation_tokens_total"] += 450.0
            b["vllm:prompt_tokens_total"] += 100.0
            b["nemochonk_prompt_tokens_cached_total"] += 40.0
            b["computed_prompt_tokens_total"] += 60.0
            scr = FakeStdscr()
            nemochonk.draw(scr, b, a, [a, b], 0, "h", 1, 2, "NemoChonk-Flash-422B-FITQ2-3.5bpw",
                           rate_hist=[(a["t"], None, None), (b["t"], 6.0, 45.0)])
            return scr.text()

    def test_frame_shows_real_values_not_placeholders(self):
        out = self._frame()
        self.assertIn("NemoChonk Performance Dashboard", out)
        self.assertIn("NVIDIA GB10", out)
        self.assertIn("45.0 tok/s", out)          # TG wall = 450 tokens / 10 s
        self.assertIn("6.0 tok/s", out)           # PP computed = 60 / 10 s, not 10.0
        self.assertIn("10.0 tok/s", out)          # PP incl. cache-restored stays visible
        self.assertIn("2.0M", out)               # pool capacity from /health (format_num)
        self.assertIn("7,813", out)              # page census from /health
        self.assertIn("65.4K/96.0K", out)        # MTP accepted/drafted

    def test_latency_is_na_because_no_histograms_exist(self):
        out = self._frame()
        self.assertIn("N/A — engine publishes no histograms", out)

    def test_tau_is_na_because_no_round_counter_exists(self):
        out = self._frame()
        self.assertIn("N/A (no round counter published)", out)

    def test_rank_scope_note_is_rendered(self):
        out = self._frame()
        self.assertIn("rank 0 only", out)

    def test_down_engine_shows_status_not_crash(self):
        scr = FakeStdscr()
        with mock.patch("curses.color_pair", return_value=0):
            nemochonk.draw(scr, {"t": 1.0, "_error": "connection refused"}, None, [], 0,
                           "h", 1, 2, None, rate_hist=None)
        self.assertIn("Status: DOWN", scr.text())

    def test_missing_optional_metrics_render_na(self):
        stripped = "\n".join(l for l in NEMO_TEXT.splitlines()
                             if "max_slots" not in l and "max_model_len" not in l)
        with fake_engine(stripped, health={}, props={}):
            a = nemochonk.sample("h", 1)
            scr = FakeStdscr()
            nemochonk.draw(scr, a, None, [a], 0, "h", 1, 2, "m", rate_hist=None)
            out = scr.text()
        self.assertIn("N/A", out)
        self.assertNotIn("0.0 tok/s   avg 0.0", out)


if __name__ == "__main__":
    unittest.main()
