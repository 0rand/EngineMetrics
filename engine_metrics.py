#!/usr/bin/env python3
"""Zero-dependency inference dashboard; optional TensorFold metrics targets are explicit.

Keys: q quit, r reset uptime, c clear rates. TensorFold: arrows, PgUp/PgDn
and Home/End scroll a single card dashboard on smaller terminals.
"""

import argparse
import curses
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engines import ENGINES, detect_backend
from engines.common import (
    COLOR_WARN, configure_http, init_colors, read_key_file, validate_metrics_url,
)
from engines.tensorfold_data import Target


def main(stdscr, args):
    init_colors()
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.keypad(True)
    state = {
        "start_time": time.time(), "prev": None,
        "history": deque(maxlen=max(2, args.window)), "rate_hist": deque(),
        "model_name": None, "scroll": 0,
    }
    backend = args.engine if args.engine != "auto" else None
    detector = None
    if backend is None:
        detector = Target(lambda: {"t": time.time(), "backend": detect_backend(args.host, args.port)}, args.interval)
    try:
        while True:
            stdscr.timeout(100 if backend in (None, "tensorfold") else args.interval * 1000)
            if backend is None:
                detector.schedule()
                detected, _, _ = detector.snapshot()
                backend = detected.get("backend") if detected else None
                if backend:
                    detector.close()
                else:
                    stdscr.erase()
                    try:
                        stdscr.addstr(0, 0, f"Waiting for engine at {args.host}:{args.port} ... (q to quit)",
                                      curses.color_pair(COLOR_WARN))
                    except curses.error:
                        pass
                    stdscr.refresh()
            if backend:
                ENGINES[backend].tick(stdscr, args, state)
            key = stdscr.getch()
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                state["start_time"] = time.time()
            elif key in (ord("c"), ord("C")):
                state["history"].clear()
                state["prev"] = None
                state["rate_hist"].clear()
                if backend and hasattr(ENGINES[backend], "clear"):
                    ENGINES[backend].clear(state)
            elif backend and hasattr(ENGINES[backend], "handle_key"):
                ENGINES[backend].handle_key(key, state, stdscr.getmaxyx()[0])
    finally:
        if detector:
            detector.close()
        if backend and hasattr(ENGINES[backend], "close"):
            ENGINES[backend].close(state)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="vLLM / TensorFold / mlx-serve / oMLX Performance Dashboard TUI")
    parser.add_argument("--host", default="localhost", help="engine host (default: localhost)")
    parser.add_argument("--port", type=int, default=8100, help="engine port (default: 8100)")
    parser.add_argument("--engine", choices=["auto"] + list(ENGINES), default="auto",
                        help="force backend instead of auto-detection")
    parser.add_argument("--interval", type=int, default=2, help="refresh seconds (default: 2)")
    parser.add_argument("--window", type=int, default=15, help="rate window in samples (default: 15)")
    parser.add_argument("--worker-metrics-url", help="optional rank metrics HTTP(S) URL; no implicit worker probe")
    parser.add_argument("--vision-metrics-url", help="optional encoder HTTP(S) URL (not binary RPC port)")
    parser.add_argument("--api-key-file", help="head API bearer token file, separate from exporter keys")
    parser.add_argument("--metrics-key-file", help="shared worker/vision metrics-only bearer token file")
    parser.add_argument("--worker-metrics-key-file", help="worker token file override")
    parser.add_argument("--vision-metrics-key-file", help="vision token file override")
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.window <= 0:
        parser.error("interval and window must be positive")
    try:
        configure_http(args.host, args.port, read_key_file(args.api_key_file))
        for name in ("worker", "vision"):
            url = getattr(args, name + "_metrics_url")
            if url:
                validate_metrics_url(url)
                path = getattr(args, name + "_metrics_key_file") or args.metrics_key_file
                setattr(args, "_" + name + "_metrics_key", read_key_file(path))
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    curses.wrapper(main, parse_args())
