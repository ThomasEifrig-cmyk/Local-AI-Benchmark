"""Loopback-only HTTP clients for Ollama and llama.cpp."""
from dataclasses import dataclass, asdict
import hashlib
import http.client
import json
import math
import time

PROMPTS = {
    "explain": "Explain why seasons occur on Earth in four concise paragraphs.",
    "code": "Write a Python function to merge overlapping integer intervals. Include a short explanation and two examples.",
    "reason": "A workshop has 48 bolts. One third are used on Monday, then half the remaining bolts are used on Tuesday. Explain your calculation and how many bolts remain.",
}

def positive_number(value):
    return value if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0 else None

def token_rate(count, seconds):
    return count / seconds if positive_number(count) and positive_number(seconds) else None

def duration(value, divisor):
    return value / divisor if positive_number(value) else None

def token_count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

@dataclass
class Sample:
    backend: str
    model: str
    prompt_id: str
    prompt_sha256: str
    repetition: int
    e2e_s: float
    first_visible_text_s: float | None
    output_tokens: int | None
    prompt_tokens: int | None
    decode_s: float | None
    decode_tokens_per_s: float | None
    e2e_tokens_per_s: float | None
    prefill_tokens_per_s: float | None
    stop_reason: str | None
    text_sha256: str

    def to_dict(self):
        return asdict(self)

class BackendError(RuntimeError):
    pass

class LocalClient:
    def __init__(self, backend, port=None, timeout=120):
        if backend not in ("ollama", "llamacpp"):
            raise ValueError("Unsupported backend")
        self.backend = backend
        self.port = port if port is not None else (11434 if backend == "ollama" else 8080)
        if not 1 <= self.port <= 65535:
            raise ValueError("Invalid port")
        self.timeout = timeout
        self._model_ids = None

    def _open(self, method, path, body=None):
        # Direct loopback connection: no proxies, redirects, API keys or remote URLs.
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            con.request(method, path, body=None if body is None else json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Accept": "application/json"})
            response = con.getresponse()
            if response.status != 200:
                raise BackendError(f"{self.backend}: HTTP {response.status}")
            return con, response
        except BaseException:
            con.close()
            raise

    def _get_json(self, path):
        con, res = self._open("GET", path)
        try:
            return json.loads(res.read(8 * 1024 * 1024 + 1))
        finally:
            con.close()

    def models(self):
        if self.backend == "ollama":
            obj = self._get_json("/api/tags")
            data = obj.get("models", [])
            items = []
            for entry in data:
                name = entry.get("name") or entry.get("model")
                if not isinstance(name, str) or not name:
                    continue
                # Avoid known Ollama cloud model names / metadata.
                if name.lower().endswith((":cloud", "-cloud")) or entry.get("remote_host") or entry.get("remote_model") or not entry.get("size", 0):
                    continue
                items.append({"id": name, "digest": entry.get("digest"), "details": entry.get("details")})
        else:
            obj = self._get_json("/v1/models")
            items = [{"id": e["id"]} for e in obj.get("data", []) if isinstance(e.get("id"), str)]
        self._model_ids = {e["id"]: e for e in items}
        return items

    def verify_model(self, model):
        if self._model_ids is None:
            self.models()
        if self.backend == "ollama" and model not in self._model_ids and ":" not in model.rsplit("/", 1)[-1]:
            model += ":latest"
        if model not in self._model_ids:
            raise BackendError("Model not listed as local/available. Run the models command first; nothing will be downloaded.")
        return model

    def run(self, model, prompt_id, prompt, repetition, max_tokens=128, seed=42):
        model = self.verify_model(model)
        if self.backend == "ollama":
            path = "/api/generate"
            payload = {"model": model, "prompt": prompt, "stream": True,
                       "options": {"seed": seed, "temperature": 0, "num_predict": max_tokens}}
        else:
            path = "/completion"
            payload = {"model": model, "prompt": prompt, "stream": True,
                       "seed": seed, "temperature": 0, "n_predict": max_tokens, "cache_prompt": False}
        first = None
        text_hash = hashlib.sha256()
        final = None
        started = time.perf_counter()
        con, res = self._open("POST", path, payload)
        try:
            while True:
                raw = res.readline(1024 * 1024 + 1)
                if not raw:
                    break
                if len(raw) > 1024 * 1024:
                    raise BackendError("Oversized stream event")
                line = raw.strip()
                if not line:
                    continue
                if self.backend == "llamacpp":
                    if not line.startswith(b"data:"):
                        continue
                    line = line[5:].strip()
                    if line == b"[DONE]":
                        break
                obj = json.loads(line)
                if obj.get("error"):
                    raise BackendError("Backend returned an error during generation")
                content = obj.get("response" if self.backend == "ollama" else "content")
                if isinstance(content, str) and content:
                    if first is None:
                        first = time.perf_counter() - started
                    text_hash.update(content.encode("utf-8"))
                if obj.get("done" if self.backend == "ollama" else "stop") is True:
                    final = obj
                    break
        finally:
            con.close()
        elapsed = time.perf_counter() - started
        if final is None:
            raise BackendError("Stream ended without its final completion event")
        if self.backend == "ollama":
            out, inp = token_count(final.get("eval_count")), token_count(final.get("prompt_eval_count"))
            decode, prefill = duration(final.get("eval_duration"), 1e9), duration(final.get("prompt_eval_duration"), 1e9)
            reason = final.get("done_reason")
        else:
            timings = final.get("timings") or {}
            out, inp = token_count(timings.get("predicted_n")), token_count(timings.get("prompt_n"))
            decode, prefill = duration(timings.get("predicted_ms"), 1000), duration(timings.get("prompt_ms"), 1000)
            reason = final.get("stop_type")
        return Sample(self.backend, model, prompt_id, hashlib.sha256(prompt.encode()).hexdigest(),
                      repetition, elapsed, first, out, inp, decode, token_rate(out, decode),
                      token_rate(out, elapsed), token_rate(inp, prefill), reason, text_hash.hexdigest())
