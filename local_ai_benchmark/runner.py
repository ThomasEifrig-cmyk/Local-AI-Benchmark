import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import statistics
import uuid
from . import __version__
from .engine import BackendError, LocalClient, PROMPTS
from .resources import Monitor, hardware

EXPECTED_ERRORS = (OSError, ValueError, BackendError, http.client.HTTPException)

@dataclass(frozen=True)
class RunConfig:
    backend: str
    models: tuple[str, ...]
    port: int | None = None
    repeats: int = 3
    warmups: int = 1
    max_tokens: int = 128
    seed: int = 42
    prompts: tuple[str, ...] = tuple(PROMPTS)
    monitor: bool = True
    timeout: int = 120
    output: Path = Path("results")

    def __post_init__(self):
        if self.backend not in ("ollama", "llamacpp") or not self.models:
            raise ValueError("Select a backend and at least one model.")
        for name, value, low, high in [
            ("repeats", self.repeats, 1, 30), ("warmups", self.warmups, 0, 5),
            ("max_tokens", self.max_tokens, 1, 4096), ("timeout", self.timeout, 1, 3600),
            ("seed", self.seed, 0, 2147483647),
        ]:
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name}: expected {low}–{high}")
        if self.port is not None and (type(self.port) is not int or not 1 <= self.port <= 65535):
            raise ValueError("Invalid port")
        if not self.prompts or any(p not in PROMPTS for p in self.prompts):
            raise ValueError("Select at least one known prompt.")

def summarize(samples):
    groups = {}
    for sample in samples:
        groups.setdefault(sample["model"], []).append(sample)
    summaries = []
    for model, rows in groups.items():
        entry = {"model":model, "successful_samples":len(rows)}
        for key in ("e2e_s", "first_visible_text_s", "decode_tokens_per_s", "e2e_tokens_per_s", "prefill_tokens_per_s"):
            values = [s[key] for s in rows if s[key] is not None]
            entry[key] = {"median":statistics.median(values), "min":min(values), "max":max(values), "n":len(values)} if values else None
        summaries.append(entry)
    return summaries

def save(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    stem = directory / ("benchmark-" + tag)
    jp, cp = stem.with_suffix(".json"), stem.with_suffix(".csv")
    with jp.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    if report["samples"]:
        with cp.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["samples"][0]))
            writer.writeheader()
            writer.writerows(report["samples"])
        return jp, cp
    return (jp,)


def run_benchmark(config, *, cancel=None, progress=lambda event: None):
    """Run sequential samples, stop between requests, retain completed results.

    progress receives immutable-by-convention dictionaries; callers must not edit them.
    Errors during model discovery are raised; individual benchmark failures are recorded.
    """
    client = LocalClient(config.backend, config.port, config.timeout)
    available = client.models()
    models = list(dict.fromkeys(client.verify_model(m) for m in config.models))
    prompts = list(dict.fromkeys(config.prompts))
    report = {"schema_version":1, "tool_version":__version__, "started_utc":datetime.now(timezone.utc).isoformat(),
              "config":{"backend":config.backend,"port":client.port,"models":[x for x in available if x["id"] in models],
                        "repeats":config.repeats,"warmups":config.warmups,"max_tokens":config.max_tokens,
                        "seed":config.seed,"temperature":0,"prompt_ids":prompts,"monitor":config.monitor,
                        "timeout_s":config.timeout},
              "hardware":hardware(), "samples":[], "failures":[], "resources":{}}
    total = len(models) * (config.warmups + len(prompts) * config.repeats)
    completed = 0
    interrupted = False

    def stopped():
        return cancel is not None and cancel.is_set()

    def emit(kind, **kwargs):
        progress({"kind":kind, "completed":completed, "total":total, **kwargs})

    def failure(error, **meta):
        row = {**meta, "error":str(error)}
        report["failures"].append(row)
        emit("failure", failure=row.copy())

    emit("ready")
    try:
        for model in models:
            if stopped():
                break
            emit("model", model=model)
            warm_ok = True
            for i in range(config.warmups):
                if stopped():
                    break
                emit("working", model=model, phase="warmup", repetition=i+1)
                try:
                    client.run(model, "warmup", "Explain the concept of a warm-up in one sentence.", i+1, 16, config.seed)
                except EXPECTED_ERRORS as e:
                    failure(e, model=model, phase="warmup")
                    warm_ok = False
                completed += 1
                emit("progress")
                if not warm_ok:
                    # Discard remaining work for this model after a failed warmup.
                    completed += config.warmups-i-1 + len(prompts)*config.repeats
                    emit("progress")
                    break
            if stopped():
                break
            if not warm_ok:
                continue
            with Monitor(config.monitor) as monitor:
                for prompt_id in prompts:
                    if stopped():
                        break
                    for rep in range(1, config.repeats+1):
                        if stopped():
                            break
                        emit("working", model=model, phase="measurement", prompt=prompt_id, repetition=rep)
                        try:
                            sample = client.run(model,prompt_id,PROMPTS[prompt_id],rep,config.max_tokens,config.seed)
                            row = sample.to_dict()
                            report["samples"].append(row)
                            completed += 1
                            emit("sample", sample=row.copy())
                        except EXPECTED_ERRORS as e:
                            completed += 1
                            failure(e, model=model, phase="measurement", prompt=prompt_id, rep=rep)
            report["resources"][model] = monitor.summary()
    except KeyboardInterrupt:
        interrupted = True
    report["interrupted"] = interrupted or (stopped() and completed < total)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = summarize(report["samples"])
    files = save(report, Path(config.output))
    return report, files
