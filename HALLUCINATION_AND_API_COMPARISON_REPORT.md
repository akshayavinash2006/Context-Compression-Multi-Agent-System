# Hallucination Justification and Local vs. Cloud API Comparison Report

**Date:** 2026-12-02  
**Branch:** `local-vs-api-analysis`  
**Project:** GraphMem — Graph-Based Context Compression and Explainability in Multi-Agent Systems

---

## 1. Executive Summary

This report documents an empirical evaluation of two tightly coupled questions in GraphMem:
1. **Why and how hallucinations occur** in a graph-compressed multi-agent diagnostic pipeline, and how GraphMem's provenance graph isolates their root causes.
2. **How local inference (`ollama`) compares against hosted API calls (`google_genai`)** across reasoning accuracy, hallucination susceptibility, citation grounding, token consumption, latency, and hardware feasibility.

Head-to-head experiments were run in `replay` mode (`seed=42`, `0` fallback calls) across two benchmarks:
- **`D001` (5-question multi-machine dev scenario):** `ollama:qwen2.5:3b` (`graph`) vs. `google_genai:gemini-3.5-flash-lite` (`full` and `graph`).
- **`WORKED` (1-question worked example):** `ollama:qwen2.5:3b` (`full` and `graph`), `google_genai:gemini-3.5-flash-lite` (`full` and `graph`), plus the repository's `ollama:qwen3:8b` baseline from `TEST_AND_BENCHMARK_REPORT.md`.

**Key findings:**
- **Compression was not the cause of hallucinations.** `ContextCompressor` preserved `0.9535–1.0000` heuristic information retention across every `diagnosis` and `report` turn. Hallucinations on `qwen2.5:3b` (`0.40` accuracy on `D001`) stemmed from **cross-entity keyword bleed** in shared graph retrieval, **top-$k$ retrieval omissions** at the `diagnosis` step, **weak 3B entity-machine binding**, and **citation schema failures**.
- **Upgrading to a stronger API model (`gemini-3.5-flash-lite`) eliminated all diagnostic errors on `D001` (`1.00` accuracy, `1.00` multi-hop accuracy)** under the *exact same* graph compression pipeline, while cutting tokens by **55.3%** (`5,227` vs. `11,703` tokens/task), flattening token growth slope by **98.9%** (`0.50` vs. `44.94` tokens/turn), and improving `trace_precision` from `0.722` (`full`) and `0.333` (local 3B) to **`0.909`**.
- **Hardware reality check:** Local `qwen2.5:3b` (`1.9 GB`) ran **13.0× slower** than the rate-limited Gemini API on `D001` (`473.48 s` vs. `36.48 s`) and **11.1× slower** on `WORKED` (`123.09 s` vs. `11.14 s`). Local `qwen3:8b` (`6.5 GB`) spilled `2.4 GiB` into swap on a 15 GiB CPU-only laptop (`100% CPU`) and stalled past 15 minutes before completing condition 1 of `D001`.

---

## 2. Experimental Setup and Datasets

All runs used `eval.run_experiment` (`mode=replay`, `temperature=0.0`, `agents.fallbacks=[]`, `SeedScopedCache` enabled in `results/llm_cache.sqlite`) so no fallback models mixed into results.

| Run Directory | Scenario | Model & Provider | Conditions | Fallback Calls |
|---|---|---|---|---:|
| `results/compare_api_gemini` | `D001` (41 events, 5 questions, 5 machines) | `google_genai:gemini-3.5-flash-lite` | `full`, `graph` | 0 |
| `results/qwen25_3b_smoke` | `D001` (41 events, 5 questions, 5 machines) | `ollama:qwen2.5:3b` | `graph` | 0 |
| `results/compare_worked_example/api_gemini` | `WORKED` (9 events, 1 question) | `google_genai:gemini-3.5-flash-lite` | `full`, `graph` | 0 |
| `results/compare_worked_example/local_qwen25_3b` | `WORKED` (9 events, 1 question) | `ollama:qwen2.5:3b` | `full`, `graph` | 0 |
| `TEST_AND_BENCHMARK_REPORT.md` | `WORKED` (9 events, 1 question) | `ollama:qwen3:8b` (faster host) | `full`, `graph` | 0 |

---

## 3. Part I — Justifying Hallucinations in GraphMem

In a multi-agent fault-diagnosis pipeline, a **hallucination** occurs whenever an agent emits an ungrounded diagnostic claim: attributing telemetry to the wrong machine, fabricating a normal/abnormal component state, guessing a root cause without retrieved evidence, or breaking `[M<id>]` evidence grounding.

### 3.1 Ruling Out Compression Loss
A common concern with context compression is that aggressive pruning deletes essential numbers or entity IDs. Turn-level telemetry in `turns.jsonl` disproves this hypothesis for `D001`:

| Run | Condition | Heuristic Information Retention (Min–Max) | Context Compression Ratio (Min–Max) |
|---|---|---:|---:|
| `D001` (`qwen2.5:3b`) | `graph` | `0.9535 – 1.0000` | `0.8711 – 1.0036` |
| `D001` (`gemini-3.5-flash-lite`) | `graph` | `0.9545 – 1.0000` | `0.9219 – 1.0050` |
| `D001` (`gemini-3.5-flash-lite`) | `full` | `0.9655 – 0.9796` | `0.7321 – 0.8456` |
| `WORKED` (`qwen2.5:3b`) | `graph` | `1.0000 – 1.0000` | `0.9504 – 0.9857` |

`ContextCompressor` triggered its safety guard (`compression_warning`) rather than stripping machine IDs or numeric limits, preserving `≥ 95.35%` of detected entities, numbers, and constraint markers.

### 3.2 Five Verified Failure Modes in `D001` (`ollama:qwen2.5:3b`)

Examining `scenarios.json`, `decisions.jsonl`, `turns.jsonl`, `calls.jsonl`, and `answers.jsonl` from `results/qwen25_3b_smoke` explains all three incorrect diagnoses (`E023`, `E038`, `E040`) and the grounding failures (`E024`):

1. **Cross-Entity Attribute Transfer + Missing Key Fact (`E038` — `cnc-5` overheating):**
   - **Gold facts:** `E034` (`M37`: `CNC-5` spindle temperature `77 °C > 70 °C`), `E016` (`M16`: `CNC-5` coolant pump delivering only **54% of rated flow**), and `E037` (`M39`: coolant spray weak) → `coolant_failure`.
   - **Delivered to `diagnosis` (`M40`):** `["M24", "M37", "M39", "M33", "M35", "M28"]`. `M16` was **omitted** from `diagnosis`'s retrieved context, whereas `M35` (`"VMC12 coolant pump flow normal at 100% of rated flow"`) and `M24` (the earlier `VMC-12` diagnosis) were pulled in via shared domain keywords (`coolant`, `pump`, `temperature`, `70 °C`).
   - **Observed hallucination:** `qwen2.5:3b` inverted the missing fact by transferring `VMC-12`'s `M35` reading onto `CNC-5` (*"since the coolant pump flow of CNC-5 is normal at 100% rated flow"*) and copied `M24`'s `sensor_fault` and `VMC-12` lubrication advice.

2. **Cross-Machine Citation Misattribution (`E040` — `lathe-4` vibration):**
   - **Gold facts:** `E025`/`M28` (`LATHE-4` vibration `6.9 mm/s`), `E030`/`M33` (`LATHE-4` spindle bearing replaced 20 months ago vs. 18-month interval), `E036`/`M38` (grinding noise) → `bearing_wear`.
   - **Delivered to `diagnosis` (`M43`):** `["M31", "M32", "M21", "M38", "M34", "M6", "M20", "M1"]`. `M33` was absent at `diagnosis` (though delivered later to `report`), while `M20`/`M21` (`CNC-8` uncalibrated vibration sensor) appeared via shared `vibration` keywords.
   - **Observed hallucination:** `qwen2.5:3b` claimed *"an uncalibrated or inaccurately reporting vibration sensor on LATHE-4 (cited in [M20])"*—falsely attributing a `CNC-8` memory (`M20`) to `LATHE-4`.

3. **Retrieval Omission + Unsupported Guessing (`E024` — `cnc-4` high current):**
   - **Gold facts:** `E017`/`M17` (`CNC-4` motor current `34 A > 30 A`), `E010`/`M10` (`CNC-4` heavy roughing) → `overload`.
   - **Delivered:** `diagnosis` (`M26`) received `["M25", "M10", "M24", "M9"]` (missing `M17`) and stated it lacked `CNC-4` current information while repeating `VMC-12` analysis. `report` (`M27`) received `["M26", "M18", "M25"]` (where `M18` is `VMC-12` `16 A`), guessed `overload`, and cited `M26` and `M18` (`citation_missing: true`).

4. **Cross-Turn Diagnosis Cascade (`E023` — `vmc-12` overheating):**
   - `diagnosis` (`M24`) received `M23` (`VMC-12` `86 °C`) and `M5` (`VMC-12` low oil) alongside `M22` (the `E021` `CNC-8` report). Despite noting low oil, the 3B model latched onto `M22`'s `sensor_fault` and ordered calibration of `CNC-8`'s vibration sensor for `VMC-12`.

5. **Citation Formatting Failures (`report` schema compliance):**
   - Across `D001`, `qwen2.5:3b` copied formatted prompt headers into JSON `evidence` arrays (e.g., `"M24 | diagnosis | t=23"` instead of `"M24"`), causing `citation_missing: true` on 3 of 5 `report` calls (`trace_precision = 0.333`, `unnecessary_context = 0.692`).
   - On `WORKED`, `qwen2.5:3b` achieved `1.00` accuracy but **`0.00` `citation_rate`** (omitting `[M<id>]` in `diagnosis` and repeating `"M8 | diagnosis"` in `report`), forcing the tracer fallback to link all delivered memories (`trace_precision = 0.333`).

### 3.3 Why GraphMem Still Surfaces Residual Gaps on Larger Models
- **Gemini API on `D001` (`E038`):** `diagnosis` called `expand_memory` once (`max_expand_per_turn: 1`), hit the single-tool-round cap before outputting a diagnosis, and returned `"No further information."` (`citation_missing: true`). `report` recovered `coolant_failure` cleanly because `M16`, `M37`, and `M39` were in `report`'s retrieved context.
- **Test-suite trace gap (`qwen3:8b` & `mock`):** As noted in `TEST_AND_BENCHMARK_REPORT.md` and verified locally (`64 passed, 1 failed`), `tests/test_trace.py::test_trace_through_pipeline` still fails because the `report` trace omits a `sensor`-authored memory node even when `root_cause` (`bearing_wear`) is correct.

### 3.4 Provenance as Justification
Without GraphMem's `derived_from` edges and `turns.jsonl` logs, a hallucinated diagnosis looks indistinguishable from a valid one. With GraphMem, every error is deterministically traceable to either (a) a **retrieval omission** (missing `M16`/`M17`/`M33` at `diagnosis`), (b) **cross-entity keyword bleed** (`M20`/`M22`/`M24`/`M35` entering the 8-item budget via generic terms), or (c) **model entity-binding failure** (`qwen2.5:3b` misattributing `[M20]` to `LATHE-4`).

---

## 4. Part II — Comparing Local vs. Cloud API Call Types

### 4.1 Architectural Differences in `agents/models.py` and `config.yaml`

| Property | Local Calls (`ollama`) | Cloud API Calls (`google_genai`, `groq`, `openrouter`) |
|---|---|---|
| **Presets** | `single_provider` (`qwen2.5:7b`), `qwen3_local` (`qwen3:8b`) | `multi_provider` (`groq` + `google_genai` + `ollama`) |
| **Transport & Auth** | Local HTTP (`http://127.0.0.1:11434/api/tags`), no API key | HTTPS + env keys (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`) |
| **Rate Limiting** | `rate_limits.ollama: 0` (hardware-bound) | `InMemoryRateLimiter` (`groq: 0.5`, `google_genai: 0.25`, `openrouter: 0.3` req/s) |
| **Determinism** | `temperature: 0.0`, explicit `seed`, fixed local weights | Non-deterministic remote serving (some Gemini models warn temperature is ignored); mitigated via `SeedScopedCache` (`results/llm_cache.sqlite`) |
| **Context & Framing** | `num_ctx: 8192`; Ollama wraps chat/tool schemas (inflating `provider_input_tokens`) | Provider-native structured output (`with_structured_output`) and tool calling |
| **Fallbacks** | `ModelChain` tries `fallbacks` (`allow_mock_fallback: false`); fails loudly if OOM/stopped | `ModelChain` tracks `errors` and `fallback_calls` on 429/outages so mixed-model runs are flagged |

### 4.2 Empirical Metrics Comparison

#### A. Five-Question Scenario (`D001`, `seed=42`, `replay`)

| Metric | API `gemini-3.5-flash-lite` (`full`) | API `gemini-3.5-flash-lite` (`graph`) | Local `qwen2.5:3b` (`graph`) |
|---|---:|---:|---:|
| Accuracy | **1.000** | **1.000** | 0.400 |
| Multi-hop Accuracy | **1.000** | **1.000** | 0.400 |
| Action Score | **0.653** | 0.627 | 0.347 |
| Calls | 10 | 12 | 13 |
| Input Tokens (`tiktoken`) | 11,703 | **5,227** | 6,697 |
| Provider Input Tokens | 13,610 | **6,322** | 8,820 |
| Output Tokens | 867 | **662** | 2,033 |
| Token Growth Slope (tok/turn) | 44.94 | **0.50** | 2.51 |
| Context Tokens / Turn | 1,019.6 | **289.1** | 331.9 |
| Stored Tokens (active) | 1,563 | **1,035** | 1,486 |
| Tool Calls (`expand_memory`) | 0 | 3 (`expand_rate=0.25`) | 9 (`expand_rate=0.692`) |
| Citation Rate | **1.000** | 0.900 | 0.700 |
| Unnecessary Context | 0.867 | 0.751 | 0.692 |
| Trace Precision / Recall | 0.722 / **1.000** | **0.909** / 0.769 | 0.333 / 0.692 |
| Latency / Question (s) | **5.271** | 7.156 | 94.593 |
| Whole-Pipeline Wall Time (s) | **26.611** | 36.476 | 473.479 |

#### B. One-Question Worked Example (`WORKED`, `seed=42`, `replay`)

| Model & Condition | Accuracy | Action | `tiktoken` In | Provider In | Output Tok | Tool Calls | Citation Rate | Trace Prec | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local `qwen2.5:3b` (`full`) | 1.00 | 0.667 | 1,352 | 1,682 | 363 | 4 | 0.00 | 0.286 | 126.061 |
| Local `qwen2.5:3b` (`graph`) | 1.00 | **1.000** | 1,204 | 1,519 | 400 | 4 | 0.00 | 0.333 | 123.094 |
| Local `qwen3:8b` (`full`)* | 1.00 | 0.67 | 818 | – | – | – | – | 0.67 | 48.974 |
| Local `qwen3:8b` (`graph`)* | 1.00 | **1.00** | **707** | – | – | – | – | 0.67 | 41.521 |
| API `gemini-3.5-flash-lite` (`full`) | 1.00 | **1.000** | 815 | 991 | 156 | 0 | 0.50 | 0.286 | **10.429** |
| API `gemini-3.5-flash-lite` (`graph`) | 1.00 | 0.667 | 733 | **897** | **139** | 0 | **1.00** | **0.667** | 11.135 |

*\*`qwen3:8b` figures are from `TEST_AND_BENCHMARK_REPORT.md` on a faster host; on this laptop (15 GiB RAM, no GPU), `qwen3:8b` (`6.5 GB`) ran 100% CPU, spilled `2.4 GiB` into swap, and failed to finish `D001` condition 1 within 15 minutes.*

### 4.3 Synthesis of Local vs. API Tradeoffs
1. **Competence & Hallucination Threshold:** Small local models (`3B`) cannot reliably isolate machine IDs inside shared multi-agent contexts or adhere to JSON citation schemas, producing 60% wrong diagnoses on `D001` and **3.0× more output tokens** (`2,033` vs. `662`) due to verbose rambling and repeated tool loops (`9` vs. `3` tool calls).
2. **Token Framing Inflation:** `provider_input_tokens` exceeded `tiktoken` counts by **31.7%** on local `qwen2.5:3b` (`8,820` vs. `6,697` on `D001`) and **20.9%** on `gemini-3.5-flash-lite` (`6,322` vs. `5,227`), validating GraphMem's use of a fixed shared tokenizer (`tiktoken:cl100k_base`) for fair algorithmic comparison.
3. **Latency vs. Rate Limits:** Cloud API inference is **11–13× faster** than local CPU `3B` execution even under a strict `0.25 req/s` client rate limiter (`36.5 s` vs. `473.5 s` on `D001`). However, extra `expand_memory` tool rounds penalize rate-limited APIs in wall-clock time (`36.5 s` for `graph` vs. `26.6 s` for `full`).
4. **Privacy, Cost, and Deployment Fit:** Local execution guarantees zero external data egress and zero per-token billing (desirable for air-gapped factory floors), whereas API calls trade external telemetry transmission and metered billing for frontier-grade multi-hop reasoning. GraphMem benefits both: it slashes API token costs by **55.3%** and prevents local CPU/VRAM context blowups (`growth_slope` `0.50` vs. `44.94`).

---

## 5. Recommendations

1. **Machine-ID Partitioning / Filtering in PPR (`graphmem/retrieve.py`):** When a query explicitly names a machine (`cnc-5`, `lathe-4`), downweight or filter prior `diagnosis`/`report` nodes belonging to other machines to eliminate cross-entity bleed before the prompt reaches small models.
2. **Allow Post-Expand Final Answer (`agents/graph.py`):** When `max_expand_per_turn` is reached, ensure the final non-tool `call_model` pass explicitly instructs the model to synthesize its diagnosis from retrieved + expanded text rather than returning `"No further information."` (observed on `D001` `E038` with Gemini).
3. **Strict Citation Normalization (`agents/schemas.py`):** Strip `"| role | t=..."` suffixes in `parse_report_text` / `ReportSchema` validation so smaller models emitting `"M24 | diagnosis | t=23"` do not corrupt `citation_rate` and `trace_precision`.
4. **Hybrid Deployment (`multi_provider`):** Keep lightweight entity/sensor normalization local (`3B`) or rule-based where privacy/cost matter, and route multi-hop `diagnosis` and structured `report` generation to high-parameter API models (`gemini-3.5-flash-lite` or Groq 70B+) when local GPUs are unavailable.
