import argparse
import json
from pathlib import Path
import sys
from . import __version__
from .engine import LocalClient, PROMPTS
from .resources import hardware
from .runner import RunConfig, run_benchmark, summarize, save, EXPECTED_ERRORS

def bounded_int(low, high):
    def validate(v):
        n = int(v)
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f"Expected {low}–{high}")
        return n
    return validate

def main(argv=None):
    parser = argparse.ArgumentParser(prog="local-ai-benchmark", description="Local-only AI performance benchmark")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--backend", choices=("ollama", "llamacpp"), default="ollama")
    parser.add_argument("--port", type=bounded_int(1,65535))
    parser.add_argument("--timeout", type=bounded_int(1,3600), default=120, help="Socket inactivity timeout (seconds)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List locally available models")
    sub.add_parser("hardware", help="Print system metadata")
    sub.add_parser("gui", help="Open the desktop dashboard")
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
    if args.command == "gui":
        try:
            from .gui import launch
        except ImportError as exc:
            print(f"Tkinter is unavailable: {exc}. Install a Python build with Tk support.",file=sys.stderr)
            return 1
        return launch()
    if args.command == "hardware":
        print(json.dumps(hardware(), indent=2))
        return 0
    try:
        if args.command == "models":
            for entry in LocalClient(args.backend,args.port,args.timeout).models():
                print(entry["id"])
            return 0
        config = RunConfig(backend=args.backend, models=tuple(args.model), port=args.port,
                           repeats=args.repeats, warmups=args.warmups, max_tokens=args.max_tokens,
                           seed=args.seed, prompts=tuple(args.prompt or PROMPTS), monitor=not args.no_monitor,
                           timeout=args.timeout, output=args.output)
        def progress(event):
            if event["kind"] == "model":
                print(f"\nModel: {event['model']}", flush=True)
            elif event["kind"] == "sample":
                row=event["sample"]
                rate=row["decode_tokens_per_s"]
                speed=f"{rate:.2f} tok/s" if rate is not None else "decode speed unavailable"
                print(f"  {row['prompt_id']} #{row['repetition']}: {row['e2e_s']:.3f}s | {speed}", flush=True)
            elif event["kind"] == "failure":
                print(f"  Failed: {event['failure']}", file=sys.stderr)
        report, paths = run_benchmark(config, progress=progress)
    except EXPECTED_ERRORS as e:
        print(f"Cannot connect/list models or complete run: {e}",file=sys.stderr)
        return 1
    for path in paths:
        print(f"Saved: {path}")
    if report["interrupted"]:
        return 130
    return 1 if report["failures"] or not report["samples"] else 0
