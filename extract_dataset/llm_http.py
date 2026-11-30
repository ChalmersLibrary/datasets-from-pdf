"""HTTP helper shared by the LLM backends: retries on transient errors, clear messages on fatal ones."""
from __future__ import annotations

import os
import sys
import time

import requests


class FatalLLMError(RuntimeError):
    """An error that will fail every request (bad API key, unknown model/endpoint), so a batch should stop."""


# Worth retrying: timeouts, rate limiting, overloaded/restarting server or proxy.
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# Will not get better by retrying or by moving on to the next PDF.
_FATAL_STATUS = {401, 403, 404, 405}


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable, warning (instead of crashing) on a bad value."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"[warn] {name}={value!r} is not an integer; using {default}", file=sys.stderr)
        return default


max_retries = env_int("VLLM_RETRIES", 4)


def _body(response: requests.Response, limit: int = 500) -> str:
    text = (response.text or "").strip().replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


def _wait(attempt: int, response: requests.Response | None = None) -> float:
    """Seconds to wait before the next attempt: Retry-After if given, else 2, 4, 8, 16 … (max 60)."""
    if response is not None:
        try:
            return min(float(response.headers.get("Retry-After", "")), 120.0)
        except ValueError:
            pass
    return min(2.0 * 2 ** attempt, 60.0)


# Connection dropped or response cut off mid-transfer (e.g. by a proxy such as LiteLLM):
# not subclasses of ConnectionError, but just as transient.
_RETRY_EXCEPTIONS = (requests.Timeout, requests.ConnectionError,
                     requests.exceptions.ChunkedEncodingError,
                     requests.exceptions.ContentDecodingError)
# Malformed URL (e.g. VLLM_BASE_URL without "http://"): every request would fail.
_FATAL_EXCEPTIONS = (requests.exceptions.MissingSchema, requests.exceptions.InvalidSchema,
                     requests.exceptions.InvalidURL)


def request_json(method: str, url: str, *, payload: dict | None = None,
                 headers: dict | None = None, timeout: float = 300,
                 retries: int | None = None) -> tuple[dict, float]:
    """Send an HTTP request and return (parsed JSON response, seconds taken by the successful attempt).

    Retries timeouts, dropped connections and transient HTTP statuses up to `retries` times
    (default: VLLM_RETRIES). Raises FatalLLMError for auth/not-found errors and malformed URLs,
    requests.HTTPError (with the server's error message) for other HTTP errors, and ValueError
    if the response is not JSON.
    """
    retries = max_retries if retries is None else retries
    for attempt in range(retries + 1):
        last = attempt == retries
        start = time.perf_counter()
        try:
            response = requests.request(method, url, json=payload, headers=headers, timeout=timeout)
        except _FATAL_EXCEPTIONS as exc:
            raise FatalLLMError(f"invalid LLM server URL {url!r}: {exc}") from exc
        except _RETRY_EXCEPTIONS as exc:
            if last:
                raise
            wait = _wait(attempt)
            print(f"[warn] LLM request failed ({type(exc).__name__}); "
                  f"retry {attempt + 1}/{retries} in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        elapsed = time.perf_counter() - start

        status = response.status_code
        if status in _RETRY_STATUS and not last:
            wait = _wait(attempt, response)
            print(f"[warn] LLM server returned {status}; "
                  f"retry {attempt + 1}/{retries} in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if status in _FATAL_STATUS:
            raise FatalLLMError(f"{status} {response.reason} from {url}: {_body(response)}")
        if not response.ok:
            raise requests.HTTPError(f"{status} {response.reason} from {url}: {_body(response)}",
                                     response=response)
        try:
            return response.json(), elapsed
        except ValueError:
            raise ValueError(f"LLM server returned non-JSON response from {url}: {_body(response)}")

    raise AssertionError("unreachable")


def post_json(url: str, *, payload: dict, headers: dict | None = None,
              timeout: float = 300) -> tuple[dict, float]:
    """POST a JSON payload; see request_json."""
    return request_json("POST", url, payload=payload, headers=headers, timeout=timeout)


def get_json(url: str, *, headers: dict | None = None, timeout: float = 30) -> dict:
    """GET a JSON document (used for the start-up server check); see request_json."""
    return request_json("GET", url, headers=headers, timeout=timeout)[0]


def check_model_listed(model: str, available: list[str], server: str) -> None:
    """Raise FatalLLMError if the server lists its models and `model` is not among them."""
    available = [m for m in available if m]
    if not available:
        print(f"[warn] {server} did not list any models; skipping model check", file=sys.stderr)
        return
    if model in available or any("*" in m for m in available):   # "*": LiteLLM wildcard route
        return
    raise FatalLLMError(f"model {model!r} is not served by {server}; "
                        f"available: {', '.join(sorted(available))} (choose one with --model)")


def check_server(url: str, headers: dict | None, server: str) -> dict | None:
    """GET a model-list endpoint before a run. Returns its JSON, or None if the endpoint
    gave an unexpected error (then the run goes ahead and real requests decide).
    Raises FatalLLMError if the server cannot be reached or rejects the credentials."""
    try:
        return get_json(url, headers=headers)
    except FatalLLMError:
        raise
    except (requests.HTTPError, ValueError) as exc:
        print(f"[warn] could not list models on {server} ({exc}); skipping server check",
              file=sys.stderr)
        return None
    except requests.RequestException as exc:
        raise FatalLLMError(f"cannot reach {server} at {url}: {type(exc).__name__}: {exc}") from exc
