# GraphMem: shared graph memory for multi-agent LLM systems

Implementation of `../graph_memory_implementation_plan.md`. Four agents (Sensor, History,
Diagnosis, Report) diagnose factory faults. Instead of re-reading one flat chat history,
they share a **memory graph**: every message is compressed, keyworded, deduplicated and
linked, and each agent gets a small ranked context (Personalized PageRank + token budget).
Every answer can be traced back to its source facts.

Everything is built on **LangGraph** and **LangChain**:

| Piece | LangGraph / LangChain |
|---|---|
| Write path W1–W4 | `StateGraph` with a merge / update / create branch (`graphmem/graphs/write_graph.py`) |
| Read path R1–R4 | `StateGraph` with PPR or vector-fallback branch (`graphmem/graphs/read_graph.py`) |
| Maintenance | `StateGraph` archive → merge keywords → cleanup (`graphmem/graphs/maintain_graph.py`) |
| Agents | Subgraph `read_context → call_model ⇄ ToolNode → parse_citations → write_answer` (`agents/graph.py`) |
| Orchestrator | `StateGraph` over scenario events, `SqliteSaver` checkpoints, optional `interrupt()` before Report |
| Models | `init_chat_model` for Ollama, Groq, Gemini, OpenRouter; rate limiters; fallback chain; `SQLiteCache` |
| Tools | `expand_memory`, `trace_memory` (`@tool`, memory injected from the run config) |
| Report | `with_structured_output(ReportSchema)` |
| Retrieval | every backend exposed as a `BaseRetriever`; Vector RAG on `InMemoryVectorStore` |
| Logging | `CallLogger(BaseCallbackHandler)` → `calls.jsonl` |

## Setup (Windows)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt            # enough for everything in mock mode
pip install -r requirements-models.txt     # optional: LLMLingua-2, spaCy, KeyBERT, MiniLM, NLI
python -m spacy download en_core_web_sm    # if you installed the models
copy .env.example .env                     # API keys for the multi_provider preset
```

LLMs: install [Ollama](https://ollama.com), then pull the models required by the selected preset.
For the local Qwen 3 benchmark below, run `ollama pull qwen3:8b`.
For free-tier APIs, put `GROQ_API_KEY` / `GOOGLE_API_KEY` / `OPENROUTER_API_KEY` in `.env`.

## Presets (`--preset`)

| Preset | Agents run on |
|---|---|
| `mock` | Deterministic rule-based chat model; no GPU, no network (tests, quick dev runs) |
| `single_provider` | All agents on local Ollama `qwen2.5:7b` (main controlled experiments) |
| `qwen3_local` | All agents on local Ollama `qwen3:8b` (same-model benchmark) |
| `multi_provider` | Sensor: Ollama 3B, History: Ollama 7B, Diagnosis: Groq Llama-3.3-70B, Report: Gemini Flash |

Unavailable models (no key, no server) are skipped with a printed reason and the next
model in the fallback chain is used (Ollama, then mock).

Heavy NLP models are used automatically when installed (`runtime.use_heavy_models: auto`);
otherwise light fallbacks are used: rule compressor, hashed embeddings, heuristic NLI, YAKE.

### Agent context compression

Before building each agent prompt, retrieved context and explicit Diagnosis-to-Report
handoffs pass through `graphmem.context_compression.ContextCompressor`. The default
`compression.context_ratio: 0.30` is a final budget relative to the rendered context
and uses the configured shared tokenizer (`agents.token_counter`). Sentence and code
units are scored against the receiving task; unselected units are compacted with the
existing rule compressor when they fit. Per-turn `turns` metadata records input/output
tokens, ratio, heuristic retention, latency, and any warning. No extra model call or
provider is introduced. This metric checks preservation of detected entities,
numbers, negations, and constraint/cause markers; it is not a semantic guarantee.
The original messages remain in SQLite cold storage and can be retrieved with the
delivered memory IDs via `expand_memory` / `GraphMemory.expand()`.

Tune `compression.context_ratio`, `compression.context_max_iterations`, and the
five `compression.context_weights` in `config.yaml`. The compressor reports when
the budget cannot safely be met. It does not claim lossless compression.

## Commands

```powershell
pytest -q                                                    # 40 tests, mock + light fallbacks
python -m data.simulator --n 10 --split dev                  # data/scenarios/dev
python -m data.simulator --n 50 --split test --injected 10   # data/scenarios/test
python -m eval.run_experiment --scenarios data/scenarios/dev --preset mock --out results/dev_mock
python -m eval.run_experiment --scenarios data/scenarios/test --preset single_provider --seeds 42 43 44 --out results/run_01 --emissions
python -m eval.run_experiment --conditions graph,graph:no_ppr,graph:no_merge,graph:no_push,graph:no_mmr,graph:no_compression,graph:budget=100 --scenarios data/scenarios/dev --preset mock --out results/ablations
python -m eval.benchmark_qwen3 --scenarios data/scenarios/dev --seeds 42 43 44 --out results/qwen3_8b
python -m viz.trace_view                  # trace of the worked example -> results/trace.html
python -m viz.trace_view --inject         # inject a wrong record; the trace points to it
python -m graphmem.warmup                 # download/cache heavy models
```

Each experiment directory gets `calls.jsonl`, `answers.jsonl`, `traces.jsonl`,
`memory_stats.jsonl`, `decisions.jsonl`, `per_run.csv`, `summary.csv`, `stats.csv`
(Wilcoxon vs graph) and `plots/`.

The Qwen 3 benchmark compares `full` history with `graph` memory under the same local
`qwen3:8b` model for every role. It aborts if Ollama is unavailable or a role resolves
to a different model, so a fallback cannot contaminate the comparison. It reports the
existing accuracy, token, latency, routing, and trace metrics. For a quick smoke run,
use `--limit 1 --seeds 42`; use multiple scenarios and seeds for a more stable result.
This benchmark uses Ollama on your machine and needs no hosted model API key.

## Car plant agents

The car-plant scenarios add agents modelled on real car factories (sources in
[docs/plant_agents.md](docs/plant_agents.md)):

| Agent | Task | Gold answer / metric |
|---|---|---|
| Supervisor (Control Room) | Routes each request to a pipeline (model, keyword-rule fallback) | `supervisor_routing_acc` |
| Quality Engineering (SPC) | Defect found at end-of-line on body B…/lot LOT-… → which machine made it, then Root Cause → Report | `spc_machine_acc`, `quality_report_acc` |
| Production Control (Traceability) | Which lots did a machine process while faulty? | `lot_precision`, `lot_recall`, `lot_exact` |
| Predictive Maintenance | Will a drifting measure reach its limit this shift, and when? | `predict_breach_acc`, `predict_eta_mae_min`, `predict_ok` |

Each scenario is one shift (06:00-14:00): event times follow the event order, every 2 hours each
body-line machine logs the production lots it processed, and the new answers go to `tasks.jsonl`.
The memory keeps time-stamped readings taken at different times apart (merge "time guard").

## 3D factory UI

A car plant where every zone (Press, Body, Paint, Powertrain, Final Assembly, Quality) has its
own monitoring agent, plus the Control Room (Supervisor), Maintenance (History), Root Cause
(Diagnosis), Quality Engineering, Production Control, Predictive Maintenance and Reports. The
real pipeline runs on the server and streams every memory write, read and LLM call to the UI.

```powershell
python -m data.automotive --n 10          # car-plant scenarios -> data/scenarios/plant
python scripts/fetch_models.py            # KayKit 3D models (CC0) -> ui/public/models
cd ui; npm install; npm run build; cd ..  # build the UI once
python -m server                          # open http://127.0.0.1:8000
```

While editing the UI, run `python -m server` and `cd ui; npm run dev` (http://localhost:5173, hot reload).
Demo link that starts a run straight away: `http://127.0.0.1:8000/?autostart=P001&preset=mock&delay=0.5`.

3D models: KayKit Space Base Bits and City Builder Bits by Kay Lousberg, CC0.

## Layout

```
graphmem/   memory system (compress, keywords, resolve, merge, notify, retrieve, trace, maintenance)
graphmem/graphs/   LangGraph write / read / maintenance graphs
agents/     prompts, schemas, model factory, mock LLM, callback logger, agent + orchestrator graphs
baselines/  full history, sliding window, rolling summary, vector RAG
data/       simulator, paraphraser, schema
eval/       experiment harness, metrics, statistics, plots
viz/        pyvis trace view
server/     FastAPI + WebSocket live server for the UI
ui/         React + three.js 3D factory UI
scripts/    fetch_models.py (downloads the 3D models)
tests/      pytest suite (plan §20)
```
