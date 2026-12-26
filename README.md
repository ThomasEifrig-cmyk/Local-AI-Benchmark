# Local AI Benchmark

A lightweight, independent open-source tool for reproducible local LLM inference measurements. No cloud API keys, telemetry, account or model downloads are built into the benchmark.

**Status:** v0.1.0, early development. Command-line tool; graphical dashboard and installer are on the roadmap. Tested with simulated local API servers, not yet validated across real GPU hardware or model versions.

## Features
- Ollama and llama.cpp server adapters using direct IPv4 loopback HTTP.
- Three built-in prompts, fixed generation settings, warmups and repeated measurements.
- Client-side end-to-end latency and time to first nonempty visible response text.
- Backend-reported token counts, decode and prompt-evaluation throughput (when available).
- Optional system-wide CPU/RAM monitoring via psutil; NVIDIA GPU/VRAM sampling via nvidia-smi.
- JSON and CSV per-run reports, median/min/max by model, failure reporting.
- Standard-library core, Python 3.10+; designed for Windows and Linux.

## Quick start

Install Python 3.10 or newer. Start a **trusted, locally configured** inference server and install a model using your chosen runtime before running the benchmark.

From the project directory (no package installation required):

```bash
python -m local_ai_benchmark --version
python -m local_ai_benchmark models
python -m local_ai_benchmark run --model YOUR_LOCAL_MODEL
```

Replace YOUR_LOCAL_MODEL with a name returned by the models command. To compare two already installed models:

```bash
python -m local_ai_benchmark run --model MODEL_A --model MODEL_B --repeats 3 --warmups 1 --max-tokens 128
```

For llama.cpp, start llama-server with your local GGUF model and point to its listening port (default 8080):

```bash
python -m local_ai_benchmark --backend llamacpp models
python -m local_ai_benchmark --backend llamacpp run --model MODEL_ID
```

Optional monitoring dependency install: `python -m pip install ".[monitor]"`. Installing packages may require internet access; the benchmark itself can run offline. Use `--no-monitor` after the run command to disable sampling.

## Methodology and limitations

Run benchmarks on otherwise idle hardware with the same model revision, quantization, runtime version, context configuration, sampling settings and prompt suite. Record runtime configuration separately. This version captures Ollama model digest where available but cannot prove equivalence of backends or model files. Ollama prompt caching may affect results; llama.cpp disables prompt caching per request. Warmup measurements are omitted. For cold runs use `--warmups 0` and explicitly unload the model beforehand. Power/thermal state affects results. The fixed seed and temperature improve consistency but do not guarantee identical outputs on different runtimes.

The first-text metric is not exact first-token latency: a server may buffer tokens or emit hidden reasoning before visible text. Decode and prefill counts/durations come from the runtime, so their definitions and caching behavior may differ. Missing measurements are JSON null, not zero. End-to-end throughput includes all client-visible waiting. Resource sampling is system-wide and may miss short peaks; it is not per-process, GPU monitoring is NVIDIA only and unsupported metrics remain missing. This tool measures performance, not answer quality. Never compare throughput numbers alone as a quality score.

Results default to the ignored results/ directory. Text is hashed, not saved, but metadata may still identify hardware and environment; inspect and redact before sharing. The client never connects outside 127.0.0.1 or downloads models. It rejects known cloud-marked Ollama entries. A separately configured local runtime could forward requests elsewhere, so use a trusted backend with cloud access disabled or disconnect the network for strict offline operation.

## Development

```bash
python -m unittest discover -s tests -v
```

GitHub Actions is configured to run tests on Windows and Linux. Tests use mock loopback HTTP servers; they do not execute any real LLM. No benchmark performance figures are claimed until measured on actual hardware.

Runtime references:
- [Ollama generate API](https://docs.ollama.com/api/generate)
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

## Roadmap

- v0.2: accessible graphical interface; verified real-backend compatibility matrix.
- v0.3: reproducibility manifest with runtime and configuration fingerprints, charts and hardware comparisons.
- v0.4: automated release packaging and cross-platform integration tests.
- v1.0: stable release following real hardware testing and community feedback.

Contributions and reproducible bug reports are welcome. See CONTRIBUTING.md and SECURITY.md.

## License

MIT. See LICENSE. This project does not redistribute model weights or inference runtimes, which retain their own licenses.
