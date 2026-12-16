"""Native TensorFold HTTP contracts and monitoring rate boundaries (stdlib only)."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines import detect_backend
from engines import tensorfold as tf


@contextmanager
def engine(health, metrics, memory=None):
    routes = {"/health": health, "/metrics": metrics}
    if memory is not None:
        routes["/v1/memory"] = memory

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            value = routes.get(self.path)
            if value is None:
                self.send_error(404)
                return
            body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Type", "text/plain" if isinstance(value, str) else "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join()


class TensorFoldContracts(unittest.TestCase):
    def test_execution_backend_is_not_an_engine_key(self):
        with engine({"status": "ok", "backend": "cuda"},
                    "tensorfold:prompt_tokens_total 20\n") as address:
            self.assertEqual(detect_backend(*address), "tensorfold")

    def test_unknown_health_backend_preserves_other_engine_detection(self):
        for metrics, expected in (
            ("vllm:generation_tokens_total 20\n", "vllm"),
            ("vllm:generation_tokens_total 20\nmlx_serve:generation_tokens_live 25\n", "mlx-serve"),
            ("unrelated_counter 1\n", None),
        ):
            with self.subTest(expected=expected):
                with engine({"backend": "cuda"}, metrics) as address:
                    self.assertEqual(detect_backend(*address), expected)

    def test_current_native_counters_drive_totals_and_acceptance(self):
        metrics = '''tensorfold:server_info{model="native-model",backend="cuda",instance="process-a"} 1
 tensorfold:prompt_tokens_total 1000
 tensorfold:generation_tokens_total 600
 tensorfold:mtp_drafted_total 300
 tensorfold:mtp_accepted_total 210
 tensorfold:spec_decode_num_draft_tokens_total 300
 tensorfold:spec_decode_num_accepted_tokens_total 210
 tensorfold:decode_rounds_total 100
 tensorfold:request_prefill_seconds_sum 5
 tensorfold:request_decode_seconds_sum 6
 tensorfold:request_latency_seconds_sum 30
 tensorfold:request_latency_seconds_count 20
 tensorfold:time_to_first_token_seconds_sum 4
 tensorfold:time_to_first_token_seconds_count 20
 tensorfold:requests_total{key="client",status="200"} 4000
 tensorfold:requests_running 2
 tensorfold:requests_waiting 1
 tensorfold:device_memory_bytes 4096
'''
        health = {"status": "ok", "backend": "cuda", "max_batch_size": 4,
                  "live": {"connections": 3, "waiting": 1,
                           "prefill_tokens_per_second": 200, "decode_tokens_per_second": 80}}
        with engine(health, metrics, {"context_window": 262144}) as address:
            sample = tf.sample(*address)
        self.assertEqual(sample["prompt_tokens_total"], 1000)
        self.assertEqual(sample["generation_tokens_total"], 600)
        self.assertEqual(tf._ratio(sample["accepted_total"], sample["drafted_total"]), 0.7)
        self.assertEqual(sample["rounds_total"], 100)
        self.assertEqual(sample["completed_requests"], 20)
        self.assertEqual(tf._ratio(sample["latency_seconds_total"], sample["completed_requests"]), 1.5)
        self.assertEqual(tf._ratio(sample["ttft_seconds_total"], sample["ttft_requests"]), 0.2)
        self.assertEqual(sample["live_decode"], 80)
        self.assertEqual(sample["requests_running"], 2)
        self.assertEqual(sample["context_length"], 262144)
        self.assertEqual(sample["lanes"], 4)
        self.assertEqual(sample["_model"], "native-model")

    def test_stream_ratios_and_pool_counts_keep_distinct_scopes(self):
        metrics = '''tensorfold:kv_cache_usage_ratio{pool="0"} 0.75
 tensorfold:kv_cache_usage_ratio{pool="1"} 0.125
 tensorfold:kv_cache_usage_perc{stream="0"} 0.75
 tensorfold:kv_pool_capacity_tokens{pool="main"} 65536
 tensorfold:kv_pool_capacity_tokens{pool="other"} 32768
 tensorfold:kv_pool_available_tokens{pool="main"} 1000
 tensorfold:kv_pool_available_tokens{pool="other"} 2000
'''
        with engine({"status": "ok"}, metrics) as address:
            sample = tf.sample(*address)
        self.assertEqual(sample["kv_ratio_max"], 0.75)
        self.assertEqual(dict((labels["pool"], value) for labels, value in sample["kv_ratios"]),
                         {"0": 0.75, "1": 0.125})
        self.assertEqual(sample["kv_pool_capacity_tokens"], 98304)
        self.assertEqual(sample["kv_pool_available_tokens"], 3000)

    def test_missing_measurements_are_not_measured_zero(self):
        metrics = '''tensorfold:prompt_tokens_total 0
 tensorfold:generation_tokens_total 0
 tensorfold:mtp_drafted_total 0
 tensorfold:mtp_accepted_total 0
 tensorfold:device_memory_bytes 0
'''
        with engine({"status": "ok", "live": {"decode_tokens_per_second": 0}}, metrics) as address:
            sample = tf.sample(*address)
        self.assertEqual(sample["generation_tokens_total"], 0)
        self.assertEqual(sample["device_bytes"], 0)
        for key in ("cached_tokens_total", "kv_pool_capacity_tokens", "prompt_cache_states", "context_length"):
            self.assertIsNone(sample[key], key)
        self.assertIsNone(tf._ratio(sample["accepted_total"], sample["drafted_total"]))
        self.assertEqual(tf._ratio(0, 100), 0)

    def test_live_rates_do_not_depend_on_completed_counters_or_fabricate_fallback(self):
        cur = {"t": 12, "_instance": "a", "generation_tokens_total": 100, "live_decode": 80}
        self.assertEqual(tf._live_rate(cur, "decode"), 80)
        cur.update(generation_tokens_total=500, live_decode=0)
        self.assertEqual(tf._live_rate(cur, "decode"), 0)
        cur["live_decode"] = None
        self.assertIsNone(tf._live_rate(cur, "decode"))

    def test_counter_resets_missing_values_and_process_changes_are_gaps(self):
        prev = {"t": 10, "_instance": "a", "tokens": 100, "seconds": 2}
        cur = {"t": 12, "_instance": "a", "tokens": 160, "seconds": 3}
        self.assertEqual(tf._counter_rate(cur, prev, "tokens"), 30)
        self.assertEqual(tf._counter_rate(cur, prev, "tokens", "seconds"), 60)
        for changes in ({"tokens": 20}, {"tokens": None}, {"_instance": "b"}, {"t": 10}):
            with self.subTest(changes=changes):
                self.assertIsNone(tf._counter_rate(dict(cur, **changes), prev, "tokens"))
        self.assertIsNone(tf._counter_rate(cur, None, "tokens"))
        self.assertIsNone(tf._counter_rate(dict(cur, seconds=2), prev, "tokens", "seconds"))
        self.assertEqual(tf._counter_rate(dict(cur, tokens=100), prev, "tokens"), 0)


if __name__ == "__main__":
    unittest.main()
