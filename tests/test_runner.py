"""Regression tests for the shared CLI / desktop orchestration."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from local_ai_benchmark.engine import Sample, BackendError
from local_ai_benchmark.runner import RunConfig, run_benchmark

class MockClient:
    def __init__(self, backend, port, timeout):
        self.port=port or 11434
        self.calls=[]
    def models(self):return [{"id":"a"},{"id":"b"}]
    def verify_model(self, model):
        if model not in ("a","b"): raise BackendError("not local")
        return model
    def run(self, model, prompt_id, prompt, repetition, max_tokens, seed):
        self.calls.append((model,prompt_id))
        return Sample("ollama",model,prompt_id,"fake",repetition,1.0,0.2,8,2,0.5,16.0,8.0,2.0,"stop","fake")

class SharedRunnerTests(unittest.TestCase):
    def config(self, out, **kw):
        base=dict(backend="ollama",models=("a","b"),repeats=2,warmups=1,prompts=("code",),monitor=False,output=Path(out))
        base.update(kw)
        return RunConfig(**base)
    def test_validation(self):
        for kwargs in ({"models":()},{"repeats":0},{"warmups":6},{"max_tokens":4097},{"port":65536},{"prompts":("unknown",)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.config(".",**kwargs)
    def test_compare_and_progress(self):
        with tempfile.TemporaryDirectory() as out, patch("local_ai_benchmark.runner.LocalClient",MockClient):
            events=[]
            report,files=run_benchmark(self.config(out),progress=events.append)
            self.assertEqual(len(report["samples"]),4)
            self.assertEqual(len(report["summary"]),2)
            self.assertEqual(events[-1]["completed"],6)
            self.assertEqual(events[-1]["total"],6)
            self.assertEqual(len(files),2)
            self.assertEqual(json.loads(files[0].read_text())["tool_version"],"0.2.0")
    def test_stop_after_sample_retains_results(self):
        cancel=threading.Event()
        with tempfile.TemporaryDirectory() as out,patch("local_ai_benchmark.runner.LocalClient",MockClient):
            def progress(event):
                if event["kind"]=="sample":cancel.set()
            report,files=run_benchmark(self.config(out),cancel=cancel,progress=progress)
            self.assertTrue(report["interrupted"])
            self.assertEqual(len(report["samples"]),1)
            self.assertEqual(len(files),2)
    def test_already_stopped(self):
        cancel=threading.Event();cancel.set()
        with tempfile.TemporaryDirectory() as out,patch("local_ai_benchmark.runner.LocalClient",MockClient):
            report,files=run_benchmark(self.config(out),cancel=cancel)
            self.assertTrue(report["interrupted"])
            self.assertEqual(report["samples"],[])
            self.assertEqual(len(files),1)
    def test_warmup_failure_skips_model(self):
        class FailsWarmup(MockClient):
            def run(self,model,prompt_id,*args):
                if model=="a":raise BackendError("warmup failed")
                return super().run(model,prompt_id,*args)
        with tempfile.TemporaryDirectory() as out,patch("local_ai_benchmark.runner.LocalClient",FailsWarmup):
            events=[]
            report,_=run_benchmark(self.config(out),progress=events.append)
            self.assertEqual(len(report["failures"]),1)
            self.assertEqual(len(report["samples"]),2)
            self.assertEqual(events[-1]["completed"],6)
