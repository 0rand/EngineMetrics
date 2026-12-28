"""Engine registry + backend auto-detection.

Each engine module exposes:
    tick(stdscr, args, state)  — sample + draw one frame; mutates state
State dict (owned by the entrypoint): prev, history, rate_hist, start_time, model_name.
"""

from . import mlx_serve, nemochonk, omlx, splash, sushi, tensorfold, vllm

ENGINES = {
    "vllm": vllm,
    "tensorfold": tensorfold,
    "mlx-serve": mlx_serve,
    "omlx": omlx,
    "splash": splash,
    "sushi": sushi,
    "nemochonk": nemochonk,
}


def detect_backend(host, port):
    """Return an ENGINES key or None."""
    from .common import fetch_json, fetch_metrics

    h = fetch_json(host, port, "/health") or {}
    # Native TensorFold reports an execution backend such as "cuda", not an engine key.
    backend = h.get("backend") if isinstance(h, dict) else None
    if isinstance(backend, str) and backend in ENGINES:
        return backend
    # oMLX /health: {"status": "healthy", "engine_pool": {...}, ...}
    if isinstance(h, dict) and "engine_pool" in h:
        return "omlx"
    m, _ = fetch_metrics(host, port)
    # Splash emits splash:* metrics
    if any(k.startswith("splash_") for k in m):
        return "splash"
    # Sushi is an mlx-serve fork that renamed its namespace to sushi: while still emitting
    # the vllm:* compat counters, so this must be tested before both of those branches.
    if any(k.startswith("sushi:") for k in m):
        return "sushi"
    # nemochonk-engine emits vllm:* compat counters plus its own `nemochonk_*` natives
    # (underscore, not a namespace colon), so this must precede the vllm branch.
    if any(k.startswith("nemochonk_") for k in m):
        return "nemochonk"
    # mlx-serve also emits vllm:* compat counters, so check its native prefix FIRST
    if any(k.startswith("mlx_serve:") for k in m):
        return "mlx-serve"
    if any(k.startswith("vllm:") for k in m):
        return "vllm"
    if any(k.startswith("tensorfold:") for k in m):
        return "tensorfold"
    # oMLX fallback probe (no /metrics): /api/status has models_discovered
    s = fetch_json(host, port, "/api/status")
    if isinstance(s, dict) and "models_discovered" in s:
        return "omlx"
    return None
