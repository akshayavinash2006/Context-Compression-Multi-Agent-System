# Test and Qwen 3 Benchmark Report

**Date:** 2026-11-12  
**Project:** GraphMem multi-agent context compression system

## Test run

Command:

```powershell
python -m pytest -q
```

Result: **64 passed, 1 failed** in 24.87 seconds.

The failing test is `tests/test_trace.py::test_trace_through_pipeline`. The worked-example answer is still `bearing_wear`, but the produced report trace does not contain a memory written by `sensor`; the test expects the trace to include `report`, `diagnosis`, `sensor`, and `history`. This is an outstanding trace coverage failure. It is reported here as observed; the test was not weakened or changed to make the suite green.

The targeted compression, agent graph, and Qwen benchmark tests also passed: **15 passed** with:

```powershell
python -m pytest -q tests/test_qwen3_benchmark.py tests/test_context_compression.py tests/test_compress.py tests/test_graphs.py
```

## Local Qwen 3 benchmark

The benchmark compared `full` history against `graph` memory on the simulator's one-question `worked_example`, seed 42, replay mode. Every recorded model call used `qwen3:8b`; **0 fallback calls** were recorded.

| Condition | Accuracy | Input tokens per task | Latency per question | Action score | Trace precision | Trace recall |
|---|---:|---:|---:|---:|---:|---:|
| Full history | 1.00 | 818 | 48.91 s | 0.67 | 0.67 | 1.00 |
| GraphMem | 1.00 | 707 | 41.21 s | 1.00 | 0.67 | 1.00 |

GraphMem used **111 fewer input tokens (13.6%)** in this one-question smoke run. The sample is too small to support a general accuracy or speed claim. Run details, calls, answers, traces, and derived metrics are in `results/qwen3_8b_smoke/run/` (including `results/qwen3_8b_smoke/run/results.md`).

### Whole-pipeline latency breakdown

| Condition | Pipeline wall time (s) | Summed LLM call time (s) | Context compression (ms) | Memory write/read & orchestration (ms) | Non-LLM share (%) |
|---|---:|---:|---:|---:|---:|
| Full history (`full`) | 48.974 | 48.910 | 8.51 | 55.49 | 0.13% |
| GraphMem (`graph`) | 41.521 | 41.209 | 3.77 | 308.53 | 0.75% |

GraphMem reduced **whole-pipeline wall time by 7.453 s (15.2%)**, trading ~253 ms of additional graph indexing and PPR retrieval work for **7.701 s** of saved `qwen3:8b` inference time (`17.869 s` vs `24.478 s` on `diagnosis`, and `23.339 s` vs `24.432 s` on `report`).

### Individual inter-agent communication latencies

| Condition | From → To | Channels (`via`) | Transfers | Memories (cited) | Transfer / compress (ms) | Sender turn (s) | Receiver turn (s) | End-to-end hop (s) |
|---|---|---|---:|---|---:|---:|---:|---:|
| `full` | `history → diagnosis` | read | 1 | 2 (1) | 4.88 | 0.009 | 24.483 | 24.492 |
| `full` | `sensor → diagnosis` | read | 1 | 6 (2) | 4.88 | 0.028 | 24.483 | 24.510 |
| `full` | `diagnosis → report` | handoff + read | 1 | 1 (0) | 2.67 | 24.483 | 24.436 | 48.919 |
| `full` | `history → report` | read | 1 | 2 (2) | 2.67 | 0.009 | 24.436 | 24.445 |
| `full` | `sensor → report` | read | 1 | 6 (2) | 2.67 | 0.028 | 24.436 | 24.464 |
| `graph` | `history → diagnosis` | push + read | 3 | 2 (2) | 52.04 | 0.051 | 17.871 | 17.922 |
| `graph` | `sensor → diagnosis` | read | 1 | 3 (0) | 13.61 | 0.077 | 17.871 | 17.948 |
| `graph` | `diagnosis → report` | handoff + read | 1 | 1 (1) | 9.32 | 17.871 | 23.342 | 41.212 |
| `graph` | `history → report` | read | 1 | 2 (2) | 9.32 | 0.051 | 23.342 | 23.393 |
| `graph` | `sensor → report` | push + read | 4 | 4 (1) | 86.45 | 0.103 | 23.342 | 23.444 |
| `graph` | `history → sensor` | push | 1 | 1 (0) | 12.86 | – | – | 0.013 |
| `graph` | `diagnosis → history` | push | 1 | 1 (0) | 25.71 | – | – | 0.026 |
| `graph` | `report → diagnosis` | push | 1 | 1 (0) | 12.86 | – | – | 0.013 |
| `graph` | `report → history` | push | 1 | 1 (0) | 12.86 | – | – | 0.013 |

Reproduce the small run:

```powershell
python -m eval.benchmark_qwen3 --scenarios results/qwen3_8b_smoke/worked_example.json --seeds 42 --out results/qwen3_8b_smoke/run
```

Run a wider dev benchmark with three seeds:

```powershell
python -m eval.benchmark_qwen3 --scenarios data/scenarios/dev --seeds 42 43 44 --out results/qwen3_8b
```

## API and runtime requirements

No hosted API key is needed. The benchmark connects to the local Ollama service and uses the installed `qwen3:8b` model. Ollama must be running on `127.0.0.1:11434`.
