import argparse
import csv
from datetime import datetime, timezone
import json
import http.client
from pathlib import Path
import statistics
import sys
import uuid
from . import __version__
from .engine import BackendError, LocalClient, PROMPTS
from .resources import Monitor, hardware

def bounded_int(low, high):
    def validate(v):
        n = int(v)
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f"Expected {low}–{high}")
        return n
    return validate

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

def main(argv=None):
    parser = argparse.ArgumentParser(prog="local-ai-benchmark", description="Local-only AI performance benchmark")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--backend", choices=("ollama", "llamacpp"), default="ollama")
    parser.add_argument("--port", type=bounded_int(1,65535))
    parser.add_argument("--timeout", type=bounded_int(1,3600), default=120, help="Socket inactivity timeout (seconds)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List locally available models")
    sub.add_parser("hardware", help="Print system metadata")
    run = sub.add_parser("run", help="Run repeatable benchmark")
    run.add_argument("--model", action="append", required=True, help="Repeat to compare models")
    run.add_argument("--repeats", type=bounded_int(1,30), default=3)
    run.add_argument("--warmups", type=bounded_int(0,5), default=1)
    run.add_argument("--max-tokens", type=bounded_int(1,4096), default=128)
    run.add_argument("--seed", type=bounded_int(0,2147483647), default=42)
    run.add_argument("--prompt", choices=list(PROMPTS), action="append")
    run.add_argument("--output", type=Path, default=Path("results"))
    run.add_argument("--no-monitor", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "hardware":
        print(json.dumps(hardware(), indent=2))
        return 0
    client = LocalClient(args.backend, args.port, args.timeout)
    try:
        available = client.models()
        if args.command == "models":
            for entry in available:
                print(entry["id"])
            return 0
        models = list(dict.fromkeys(client.verify_model(m) for m in args.model))
    except (OSError, ValueError, BackendError, http.client.HTTPException) as e:
        print(f"Cannot connect/list models: {e}", file=sys.stderr)
        return 1
    prompts = list(dict.fromkeys(args.prompt or PROMPTS))
    report = {"schema_version":1, "tool_version":__version__, "started_utc":datetime.now(timezone.utc).isoformat(),
              "config":{"backend":args.backend,"port":client.port,"models":[x for x in available if x["id"] in models],
                        "repeats":args.repeats,"warmups":args.warmups,"max_tokens":args.max_tokens,
                        "seed":args.seed,"temperature":0,"prompt_ids":prompts,"monitor":not args.no_monitor},
              "hardware":hardware(), "samples":[], "failures":[], "resources":{}}
    interrupted = False
    try:
        for model in models:
            # Warm-up results are deliberately excluded from measurements.
            print(f"\nModel: {model}", flush=True)
            warm_ok = True
            for i in range(args.warmups):
                try:
                    client.run(model, "warmup", "Explain the concept of a warm-up in one sentence.", i+1, 16, args.seed)
                except (OSError, ValueError, BackendError, http.client.HTTPException) as e:
                    report["failures"].append({"model":model,"phase":"warmup","error":str(e)})
                    warm_ok = False
                    break
            if not warm_ok:
                continue
            with Monitor(not args.no_monitor) as monitor:
                for prompt_id in prompts:
                    for rep in range(1, args.repeats+1):
                        try:
                            sample = client.run(model,prompt_id,PROMPTS[prompt_id],rep,args.max_tokens,args.seed)
                            report["samples"].append(sample.to_dict())
                            speed = f"{sample.decode_tokens_per_s:.2f} tok/s" if sample.decode_tokens_per_s is not None else "decode speed unavailable"
                            print(f"  {prompt_id} #{rep}: {sample.e2e_s:.3f}s | {speed}", flush=True)
                        except (OSError, ValueError, BackendError, http.client.HTTPException) as e:
                            report["failures"].append({"model":model,"phase":"measurement","prompt":prompt_id,"rep":rep,"error":str(e)})
                            print(f"  Failed {prompt_id} #{rep}: {e}", file=sys.stderr)
            report["resources"][model] = monitor.summary()
    except KeyboardInterrupt:
        interrupted = True
    report["interrupted"] = interrupted
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = summarize(report["samples"])
    for path in save(report,args.output):
        print(f"Saved: {path}")
    if interrupted:
        return 130
    return 1 if report["failures"] or not report["samples"] else 0
