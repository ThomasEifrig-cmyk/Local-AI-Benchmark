import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from local_ai_benchmark.engine import BackendError, LocalClient, token_rate
from local_ai_benchmark.cli import main, summarize

class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass
    def _send(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/api/tags":
            self._send(json.dumps({"models":[{"name":"test:latest","size":100,"digest":"abc"},
                {"name":"abc:cloud","size":100},{"name":"remote:latest","size":100,"remote_host":"example.org"},
                {"name":"empty:latest","size":0}]}).encode())
        elif self.path == "/v1/models":
            self._send(b'{"data":[{"id":"test.gguf"}]}')
        else:
            self.send_error(404)
    def do_POST(self):
        payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.captured.append(payload)
        if self.path == "/api/generate":
            events = [{"response":"hello ","done":False},{"response":"world","done":False}]
            if not self.server.truncate:
                events.append({"done":True,"eval_count":4,"eval_duration":200000000,
                               "prompt_eval_count":10,"prompt_eval_duration":500000000,"done_reason":"stop"})
            self._send(b"".join(json.dumps(e).encode()+b"\n" for e in events))
        elif self.path == "/completion":
            events=[{"content":"hello","stop":False},{"content":" world","stop":False},
                    {"stop":True,"timings":{"predicted_n":4,"predicted_ms":200,"prompt_n":10,"prompt_ms":500},"stop_type":"eos"}]
            self._send(b"".join(b"data: "+json.dumps(e).encode()+b"\n\n" for e in events))
        else:
            self.send_error(404)

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),FakeHandler)
        cls.server.captured=[]
        cls.server.truncate=False
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.port=cls.server.server_address[1]
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
    def test_ollama_list_local_only(self):
        client=LocalClient("ollama",self.port)
        self.assertEqual([x["id"] for x in client.models()],["test:latest"])
        self.assertEqual(client.verify_model("test"),"test:latest")
        for model in ["abc:cloud","remote","empty","missing"]:
            with self.assertRaises(BackendError): client.verify_model(model)
    def test_ollama_metrics(self):
        sample=LocalClient("ollama",self.port).run("test","p","prompt",1)
        self.assertEqual(sample.decode_tokens_per_s,20)
        self.assertEqual(sample.prefill_tokens_per_s,20)
        self.assertGreaterEqual(sample.e2e_s,sample.first_visible_text_s)
        self.assertEqual(sample.text_sha256,hashlib.sha256(b"hello world").hexdigest())
        self.assertEqual(self.server.captured[-1]["options"]["temperature"],0)
    def test_llamacpp_metrics(self):
        sample=LocalClient("llamacpp",self.port).run("test.gguf","p","prompt",1)
        self.assertEqual(sample.decode_tokens_per_s,20)
        self.assertEqual(sample.output_tokens,4)
        self.assertFalse(self.server.captured[-1]["cache_prompt"])
    def test_incomplete_stream_fails(self):
        self.server.truncate=True
        try:
            with self.assertRaises(BackendError):
                LocalClient("ollama",self.port).run("test","p","prompt",1)
        finally:
            self.server.truncate=False
    def test_no_fake_rate(self):
        self.assertIsNone(token_rate(3,0))
        self.assertIsNone(token_rate(None,1))
        self.assertIsNone(token_rate(3,float("nan")))
    def test_cli_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc=main(["--port",str(self.port),"run","--model","test","--prompt","code","--repeats","2","--warmups","1","--no-monitor","--output",tmp])
            self.assertEqual(rc,0)
            report=json.loads(next(Path(tmp).glob("*.json")).read_text())
            self.assertEqual(len(report["samples"]),2)
            self.assertEqual(report["summary"][0]["decode_tokens_per_s"]["median"],20)
            with next(Path(tmp).glob("*.csv")).open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),2)
    def test_cli_failure_no_download(self):
        before=len(self.server.captured)
        self.assertEqual(main(["--port",str(self.port),"run","--model","abc:cloud"]),1)
        self.assertEqual(len(self.server.captured),before)
    def test_summary_missing_metric(self):
        row={"model":"m","e2e_s":1,"first_visible_text_s":None,"decode_tokens_per_s":None,"e2e_tokens_per_s":None,"prefill_tokens_per_s":None}
        self.assertIsNone(summarize([row])[0]["decode_tokens_per_s"])
