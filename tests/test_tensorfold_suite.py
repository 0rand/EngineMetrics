"""Isolated full-suite consumer behavior; no model, GPU, external services or dependencies."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine_metrics
from engines import tensorfold as tf
from engines.common import configure_http, fetch_metrics_labeled, http_get, parse_metrics_labeled
from engines.tensorfold_data import (
    Target, feature_states, freshness, histograms, population, rates, reset_detected,
)


def snapshot(text, t=100, instance="a"):
    _, raw, _ = parse_metrics_labeled(text, keep_buckets=True)
    return {"t": t, "_received": t, "_instance": instance, "_series": raw, "_error": None,
            "_status": "ok", "live_prefill": None, "live_decode": None}


def histogram(name, labels="", count=10, middle=5, upper=.1):
    prefix = labels + "," if labels else ""
    return (f'tensorfold:{name}_bucket{{{prefix}le="0"}} 0\n'
            f'tensorfold:{name}_bucket{{{prefix}le="{upper}"}} {middle}\n'
            f'tensorfold:{name}_bucket{{{prefix}le="1"}} {count}\n'
            f'tensorfold:{name}_bucket{{{prefix}le="+Inf"}} {count}\n'
            f'tensorfold:{name}_count{{{labels}}} {count}\n'
            f'tensorfold:{name}_sum{{{labels}}} {count * .1}\n')


@contextmanager
def endpoint(routes, token=None):
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if token and self.headers.get("Authorization") != "Bearer " + token:
                self.send_error(401)
                return
            value = routes.get(self.path)
            if isinstance(value, tuple):
                self.send_response(value[0])
                self.send_header("Location", value[1])
                self.end_headers()
                return
            if value is None:
                self.send_error(404)
                return
            body = (value if isinstance(value, str) else json.dumps(value)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address, seen
        finally:
            server.shutdown()
            thread.join()


class SuiteArithmetic(unittest.TestCase):
    def test_parser_keeps_escaped_labels_zero_buckets_and_finite_values(self):
        _, raw, _ = parse_metrics_labeled(
            'tensorfold:session_resumes_total{rank="1",tier="ram",note="a\\\\b\\n\\\"c}"} 0\n'
            'tensorfold:invalid NaN\n' + histogram("inter_token_latency_seconds"), True)
        self.assertEqual(raw["tensorfold:session_resumes_total"][0],
                         ({"rank": "1", "tier": "ram", "note": 'a\\b\n"c}'}, 0))
        self.assertNotIn("tensorfold:invalid", raw)
        self.assertEqual(len(raw["tensorfold:inter_token_latency_seconds_bucket"]), 4)

    def test_histogram_labels_never_mix_rank_source_or_outcome_populations(self):
        text = (histogram("spill_restore_seconds", 'rank="0",outcome="ok"', 10, 10)
                + histogram("spill_restore_seconds", 'rank="1",outcome="ok"', 100, 0)
                + histogram("spill_restore_seconds", 'rank="0",outcome="error"', 2, 0))
        stats = histograms(snapshot(text))
        self.assertEqual(len(stats), 3)
        by_scope = {key: item for (_, key), item in stats.items()}
        fast = by_scope[(("outcome", "ok"), ("rank", "0"))]
        slow = by_scope[(("outcome", "ok"), ("rank", "1"))]
        self.assertEqual(fast["count"], 10)
        self.assertAlmostEqual(fast["p90"], .09)
        self.assertAlmostEqual(slow["p50"], .55)
        self.assertGreater(slow["p99"], fast["p99"])

    def test_window_percentile_uses_matching_delta_population_and_empty_is_gap(self):
        before = snapshot(histogram("inter_token_latency_seconds", count=10, middle=10), 100)
        after = snapshot(histogram("inter_token_latency_seconds", count=20, middle=10), 102)
        interval = histograms(after, before, window=True)[("inter_token_latency_seconds", ())]
        self.assertEqual(interval["count"], 10)
        self.assertAlmostEqual(interval["p50"], .55)
        idle = histograms(after, after, window=True)
        # Equal-time samples are not a valid interval.
        self.assertEqual(idle, {})
        idle = histograms(dict(after, t=104), after, window=True)[("inter_token_latency_seconds", ())]
        self.assertEqual(idle["count"], 0)
        self.assertIsNone(idle["p99"])
        reset = snapshot(histogram("inter_token_latency_seconds", count=2, middle=1), 104)
        self.assertEqual(histograms(reset, after, window=True), {})
        self.assertEqual(histograms(dict(after, _instance="new"), before, window=True), {})

    def test_burst_itl_zero_is_distinct_from_request_average_tpot(self):
        text = ('tensorfold:inter_token_latency_seconds_bucket{le="0"} 9\n'
                'tensorfold:inter_token_latency_seconds_bucket{le="1"} 10\n'
                'tensorfold:inter_token_latency_seconds_bucket{le="+Inf"} 10\n'
                'tensorfold:inter_token_latency_seconds_count 10\n'
                'tensorfold:inter_token_latency_seconds_sum 1\n'
                + histogram("request_time_per_output_token_seconds", count=1, middle=1))
        stats = histograms(snapshot(text))
        self.assertEqual(stats[("inter_token_latency_seconds", ())]["p50"], 0)
        self.assertEqual(stats[("inter_token_latency_seconds", ())]["count"], 10)
        self.assertEqual(stats[("request_time_per_output_token_seconds", ())]["count"], 1)

    def test_missing_buckets_and_duplicate_labels_are_not_measured_populations(self):
        cur = snapshot(histogram("spill_restore_seconds"))
        cur["_series"]["tensorfold:spill_restore_seconds_bucket"].pop()
        self.assertEqual(histograms(cur), {})
        duplicate = snapshot('tensorfold:spec_verified_tokens_total{source="copy"} 1\n'
                             'tensorfold:spec_verified_tokens_total{source="copy"} 2\n')
        self.assertEqual(population(duplicate, "spec_verified_tokens_total"), {})

    def test_label_scoped_rates_reset_and_new_instance_drop_baselines(self):
        before = snapshot('tensorfold:scheduler_tokens_total{mode="decode"} 100\n'
                          'tensorfold:scheduler_tokens_total{mode="prefill_compute"} 400\n')
        after = snapshot('tensorfold:scheduler_tokens_total{mode="decode"} 140\n'
                         'tensorfold:scheduler_tokens_total{mode="prefill_compute"} 400\n', 102)
        self.assertEqual(rates(after, before, "scheduler_tokens_total"),
                         {(("mode", "decode"),): 20, (("mode", "prefill_compute"),): 0})
        self.assertEqual(rates(dict(after, _instance="b"), before, "scheduler_tokens_total"), {})
        self.assertTrue(reset_detected(dict(after, _instance="b"), before))
        reset = snapshot('tensorfold:scheduler_tokens_total{mode="decode"} 1\n', 104)
        self.assertTrue(reset_detected(reset, after))
        self.assertEqual(rates(reset, after, "scheduler_tokens_total"), {})

    def test_idle_feature_states_disabled_unsupported_stale_and_active_zero(self):
        cur = snapshot('tensorfold:telemetry_snapshot_timestamp_seconds{rank="1"} 100\n'
                       'tensorfold:telemetry_last_work_timestamp_seconds{rank="1"} 0\n'
                       'tensorfold:telemetry_feature_info{rank="1",feature="spill",state="active"} 1\n'
                       'tensorfold:telemetry_feature_info{rank="1",feature="graph",state="disabled"} 1\n'
                       'tensorfold:telemetry_feature_info{rank="1",feature="vision",state="unsupported"} 1\n'
                       'tensorfold:spill_loaded_total{rank="1"} 0\n')
        self.assertEqual(freshness(cur, now=105), "active")
        self.assertEqual(feature_states(cur, now=105),
                         [("1", "spill", "active"), ("1", "graph", "disabled"), ("1", "vision", "unsupported")])
        self.assertIn(("1", "spill", "stale"), feature_states(cur, now=120))
        self.assertEqual(population(cur, "spill_loaded_total"), {(("rank", "1"),): 0})
        self.assertEqual(freshness(dict(cur, _received=120), now=120), "stale (producer)")

    def test_eta_requires_actual_progress_and_stable_workset(self):
        before = snapshot("", 100)
        before["_load"] = {"prefill_progress": {"total_tokens": 100, "processed_tokens": 20,
                                               "left_tokens": 80, "workset_revision": 1}}
        after = snapshot("", 102)
        after["_load"] = {"prefill_progress": dict(before["_load"]["prefill_progress"],
                                                  processed_tokens=40, left_tokens=60)}
        self.assertEqual(tf.prefill_progress(after, before)[1], 6)
        for change in ({"workset_revision": 2}, {"processed_tokens": None},
                       {"total_tokens": 200}, {"left_tokens": 30}):
            changed = dict(after, _load={"prefill_progress": dict(after["_load"]["prefill_progress"], **change)})
            self.assertIsNone(tf.prefill_progress(changed, before)[1])
        self.assertIsNone(tf.prefill_progress(dict(after, _load=dict(after["_load"], fill_unknown=True)), before)[1])
        self.assertIsNone(tf.prefill_progress(dict(after, _instance="new"), before)[1])


class SchedulerSourcedPrefill(unittest.TestCase):
    """Patch 9006 exposes the scheduler's piece offsets as sched_done_tokens /
    sched_total_tokens. On CUDA the fill_at-derived processed_tokens reads 0 for the
    whole prompt, so without preferring the scheduler source the bar never moves."""

    def test_cuda_frozen_fill_at_still_yields_a_moving_bar(self):
        # Exactly the reported symptom: processed_tokens stuck at 0 while the scheduler
        # has clearly advanced.
        before = snapshot("", 100)
        before["_load"] = {"prefill_progress": {
            "total_tokens": 512191, "processed_tokens": 0, "left_tokens": 512191,
            "workset_revision": 7,
            "sched_total_tokens": 512191, "sched_done_tokens": 366592}}
        after = snapshot("", 130)
        after["_load"] = {"prefill_progress": dict(
            before["_load"]["prefill_progress"], sched_done_tokens=411648)}
        cur, eta = tf.prefill_progress(after, before)
        self.assertEqual(cur["processed"], 411648)   # scheduler value, not the frozen 0
        self.assertEqual(cur["total"], 512191)
        self.assertEqual(cur["remaining"], 512191 - 411648)
        self.assertFalse(cur["unknown"])
        self.assertIsNotNone(eta)                    # progress was made, so ETA is valid

    def test_fill_unknown_does_not_suppress_a_scheduler_driven_bar(self):
        # fill_unknown describes the fill_at path; it must not blank a sched bar.
        before = snapshot("", 100)
        before["_load"] = {"fill_unknown": True, "prefill_progress": {
            "total_tokens": 100, "processed_tokens": None, "left_tokens": None,
            "workset_revision": 1, "sched_total_tokens": 100, "sched_done_tokens": 40}}
        after = snapshot("", 102)
        after["_load"] = {"fill_unknown": True, "prefill_progress": dict(
            before["_load"]["prefill_progress"], sched_done_tokens=60)}
        cur, eta = tf.prefill_progress(after, before)
        self.assertFalse(cur["unknown"])
        self.assertEqual(cur["processed"], 60)
        self.assertIsNotNone(eta)

    def test_engines_without_the_patch_still_use_fill_at(self):
        # No sched keys: fall back to the old source, unchanged behaviour.
        before = snapshot("", 100)
        before["_load"] = {"prefill_progress": {"total_tokens": 100, "processed_tokens": 20,
                                                "left_tokens": 80, "workset_revision": 1}}
        after = snapshot("", 102)
        after["_load"] = {"prefill_progress": dict(before["_load"]["prefill_progress"],
                                                   processed_tokens=40, left_tokens=60)}
        cur, eta = tf.prefill_progress(after, before)
        self.assertEqual(cur["processed"], 40)
        self.assertEqual(eta, 6)

class RankAccounting(unittest.TestCase):
    def test_rank_selection_never_adds_follower_logical_or_session_work(self):
        current = snapshot('tensorfold:generation_tokens_total{rank="0"} 10\n'
                           'tensorfold:generation_tokens_total{rank="1"} 999\n'
                           'tensorfold:session_bounded_bytes{rank="0"} 100\n'
                           'tensorfold:session_bounded_bytes{rank="1"} 200\n')
        self.assertEqual(tf._metric(current["_series"], "generation_tokens_total"), 10)
        self.assertEqual(tf._metric(current["_series"], "session_bounded_bytes", rank=1), 200)
        self.assertEqual(population(current, "session_bounded_bytes", rank=0), {(("rank", "0"),): 100})
        self.assertEqual(population(current, "session_bounded_bytes", rank=1), {(("rank", "1"),): 200})
        self.assertIsNone(tf._metric(current["_series"], "spill_entries", rank=1))


class SuiteTargets(unittest.TestCase):
    def tearDown(self):
        configure_http("", 0, None)

    def test_failed_worker_is_local_no_overlap_or_poll_queue_and_head_keeps_updating(self):
        release = threading.Event()
        entered = threading.Event()
        finished = threading.Event()
        calls = []
        def blocked_worker():
            calls.append(1)
            entered.set()
            release.wait(2)
            finished.set()
            return {"t": time.time(), "_error": "HTTP 503", "_series": {}}
        worker = Target(blocked_worker, .01)
        head = Target(lambda: snapshot("tensorfold:generation_tokens_total 0\n", time.time()), .01)
        try:
            self.assertTrue(worker.schedule())
            self.assertTrue(entered.wait(1))
            for _ in range(100):
                self.assertFalse(worker.schedule())
            self.assertTrue(head.schedule())
            deadline = time.monotonic() + 1
            while head.snapshot()[0] is None and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertIsNone(head.snapshot()[0]["_error"])
            self.assertEqual(population(head.snapshot()[0], "generation_tokens_total"), {(): 0})
            self.assertIsNone(worker.snapshot()[0])
            release.set()
            self.assertTrue(finished.wait(1))
            self.assertEqual(len(calls), 1)
        finally:
            release.set()
            worker.close()
            head.close()

    def test_optional_targets_are_absent_without_explicit_cli_urls(self):
        args = engine_metrics.parse_args(["--engine", "tensorfold"])
        with patch.object(tf, "Target") as target:
            self.assertEqual(set(tf._make_targets(args)), {"head"})
            self.assertEqual(target.call_count, 1)

    def test_file_keys_are_target_scoped_and_redirects_cannot_leak_head_key(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("api", "shared", "vision"):
                path = Path(folder) / name
                path.write_text(name + "-secret\n")
                paths.append(str(path))
            with endpoint({"/metrics": "tensorfold:vision_requests_active 0\n"}, "vision-secret") as (vision, seen):
                url = f"http://{vision[0]}:{vision[1]}/metrics"
                args = engine_metrics.parse_args([
                    "--api-key-file", paths[0], "--metrics-key-file", paths[1],
                    "--worker-metrics-url", "http://127.0.0.1:8101/metrics",
                    "--vision-metrics-url", url, "--vision-metrics-key-file", paths[2]])
                self.assertEqual(args._worker_metrics_key, "shared-secret")
                self.assertEqual(args._vision_metrics_key, "vision-secret")
                result = tf.sample(None, None, url=url, diagnostics=False,
                                   headers={"Authorization": "Bearer " + args._vision_metrics_key})
                self.assertIsNone(result["_error"])
                self.assertEqual(seen, [("/metrics", "Bearer vision-secret")])
                with endpoint({"/metrics": (302, url)}) as (head, _):
                    configure_http(*head, "api-secret")
                    flat, _, _ = fetch_metrics_labeled(*head)
                    self.assertEqual(flat["_error"], "HTTP 302")
                self.assertEqual(len(seen), 1)

    def test_invalid_key_or_url_diagnostics_never_echo_secret_input(self):
        output = io.StringIO()
        with patch("sys.stderr", output), self.assertRaises(SystemExit):
            engine_metrics.parse_args(["--worker-metrics-url", "http://user:DO-NOT-PRINT@localhost/metrics"])
        self.assertNotIn("DO-NOT-PRINT", output.getvalue())
        with endpoint({"/metrics": "too-big"}) as (address, _):
            with self.assertRaises(ValueError):
                http_get(f"http://{address[0]}:{address[1]}/metrics", max_bytes=2)




if __name__ == "__main__":
    unittest.main()
