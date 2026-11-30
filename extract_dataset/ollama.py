from __future__ import annotations
import os
import sys

from . import usage
from .llm_http import post_json, check_server as _check_server, check_model_listed

ollama_url = "http://localhost:11434/api/generate"
default_model = os.environ.get("VLLM_MODEL", "qwen3.5:latest")


def check_server(model: str, host: str = ollama_url) -> None:
    """Before a run: make sure Ollama is reachable and has `model` pulled. Raises FatalLLMError otherwise."""
    base = host.rsplit("/api/", 1)[0]
    server = f"Ollama at {base}"
    data = _check_server(f"{base}/api/tags", None, server)
    if data is None:
        return
    names = [m.get("name") for m in (data.get("models") or []) if isinstance(m, dict)]
    # "qwen3.5" and "qwen3.5:latest" are the same model in Ollama
    if ":" not in model and f"{model}:latest" in names:
        return
    check_model_listed(model, names, server)


def _generate(host: str, payload: dict, timeout: int) -> str:
    """POST to Ollama's /api/generate, record timing/token usage and return the response text."""
    data, elapsed = post_json(host, payload=payload, timeout=timeout)
    usage.record(elapsed, data.get("prompt_eval_count"), data.get("eval_count"))
    if data.get("done_reason") == "length":
        print("[warn] LLM response was cut off at the output token limit; "
              "the JSON is probably incomplete", file=sys.stderr)
    return (data.get("response") or "").strip()


def complete(model: str, system: str, user: str,
             host: str = ollama_url, timeout: int = 300) -> str:
    """Send a system + user prompt to Ollama (JSON mode) and return the raw response text."""
    payload = {
        "model": model,
        "system": system,
        "prompt": user,
        "stream": False,
        "format": "json",
        # Comment the next line if using Qwen2.5x or other models that don't support the "think" tag.
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 8192,
        },
    }
    return _generate(host, payload, timeout)
