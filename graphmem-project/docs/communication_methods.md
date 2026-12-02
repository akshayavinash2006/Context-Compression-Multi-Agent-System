# How should agents share knowledge? Prompt vs MCP vs Token protocol

GraphMem has six agent roles: Sensor (or one monitoring agent per plant zone), History,
Diagnosis and Report. They share one memory graph. This document compares three ways that memory
can reach an agent, runs all three through the same experiment harness, and explains the trade-offs.

## 1. The three methods

```
PROMPT (push)                    MCP (pull)                           TOKEN PROTOCOL (coded push)
─────────────                    ──────────                           ───────────────────────────
orchestrator                     agent (LLM)                          orchestrator
  │ mem.read(agent, query)         │ "I need cnc-3 vibration facts"     │ mem.read(agent, query)
  │ compress                       ▼                                    │ compress
  ▼                              tool call: search_memory(query)        │ encode with codebook
prompt:                            │  JSON-RPC  tools/call              ▼
 MEMORY:                           ▼                                  prompt:
 [M3 | sensor | t=3] CNC-3 …     MCP server ──► mem.read()             Codes: S=sensor, SB=spindle bearing …
 [M5 | history | t=5] …            │                                   MEMORY:
 TASK: …                           ▼                                   [M3] S3 cnc-3 vibration 7.2mm/s …
  │                              tool result → LLM → (expand?) →       [M5] H5 cnc-3 SB LR 14mo ago; SI 12mo
  ▼                              answer                                 TASK: …
LLM answers (1 call)             (2–3 calls)                            LLM answers tersely in codes (1 call)
```

| | Prompt (current system) | MCP | Token protocol |
|---|---|---|---|
| Who decides what the agent sees | Orchestrator / retriever | **The agent itself**, via tool calls | Orchestrator / retriever |
| What travels | English memory lines in the prompt | MCP JSON-RPC messages: `tools/list`, `tools/call` | Compact codes plus a legend in the prompt |
| LLM calls per agent turn | 1 | 1 + one per tool round (search, expand) | 1 |
| Needs | Any chat model | A model that can call tools reliably | A model that can follow a codebook |
| Interoperability | Tied to this code base | **Any MCP client** (Claude Desktop, IDEs, other agent frameworks) can use the memory | Tied to the codebook |

### Prompt (push): the baseline
`read_context` in [agents/graph.py](../agents/graph.py) asks the memory for the top facts within a
token budget, runs the context compressor, and pastes the result into the prompt. The model never has
to ask for anything, but it also cannot ask for anything that was not delivered. (It can only use
`expand_memory` on the IDs it was given.)

### MCP (pull): Model Context Protocol
[comm/mcp_server.py](../comm/mcp_server.py) is an MCP server (official `mcp` SDK, `MCPServer`) that serves the
memory backend:

| MCP primitive | Name | What it does |
|---|---|---|
| tool | `search_memory(query)` | Ranked facts for the calling agent (same retriever and compressor as the prompt method) |
| tool | `expand_memory(memory_id)` | Full original text of a compressed fact |
| tool | `trace_memory(memory_id)` | Provenance: which facts and agents a fact came from |
| resource | `memory://stats` | Memory statistics (JSON) |

The agent's prompt contains only its role and task. It decides whether to search, what to search
for, and whether to expand a fact. [comm/mcp_bridge.py](../comm/mcp_bridge.py) runs an MCP `Client` against the
server **in-process over the SDK's in-memory transport**. Every request is a real JSON-RPC MCP message
(`initialize`, `tools/list`, `tools/call`). Only the network hop is skipped, so the server can share the
live memory with the experiment. Two arguments are filled in by the host, not the model: the
agent's identity, and the token budget, so the model cannot give itself a bigger context than
the other methods get.

The Report agent must return structured JSON. Providers do not allow tool calls and structured
output in the same request, so for Report the *host* calls `search_memory` over MCP on its behalf. This is
how MCP hosts (e.g. Claude Desktop) feed resources to a model.

The same server also runs standalone over stdio, so the factory memory can be explored live from any MCP client:

```powershell
python -m comm.mcp_server --scenario data/scenarios/dev/D001.json --light
npx @modelcontextprotocol/inspector .venv\Scripts\python -m comm.mcp_server --scenario data/scenarios/dev/D001.json --light
```

### Token protocol (compact codes)
[comm/token_protocol.py](../comm/token_protocol.py) rewrites the *same* facts the prompt method would send into
a fixed-vocabulary code format:

```
prompt:  [M12 | history | t=9] CNC-3 spindle bearing was last replaced 14 months ago; the service interval is 12 months.
token:   [M12] H9 cnc-3 SB LR 14mo ago; SI 12mo
legend:  H=history, SB=spindle bearing, LR=last replaced, SI=service interval
```

- Header `[M12 | history | t=9]` becomes `[M12] H9`. Machine IDs are normalised, times become `@14:05`, units
  shrink (`14 months` becomes `14mo`), and articles are dropped.
- Phrase codes come from the domain vocabulary ([domain/vocabulary.yaml](../domain/vocabulary.yaml)).
  **A code is kept only if the tokenizer counts it as shorter than the phrase it replaces.** "vibration"
  is already one token, so abbreviating it to "VIB" would *cost* tokens, and the codebook drops such codes
  automatically.
- Each prompt carries a legend of only the codes that appear in it, so the receiver can read it.
- Agents are asked to answer in the same terse style, so their messages (stored in memory and handed
  to the next agent) are compact too.
- Numbers, units, machine IDs, negations and citation IDs are never removed. `decode_line` restores
  the headers and phrases, and the tests check that every number survives.

## 2. What is held constant
Only the communication method changes:

- the same scenarios, events, questions and gold answers
- the same memory backend (graph memory, or full history as a second backend), retriever, token budget and
  context compressor; the MCP `search_memory` tool runs the identical read and compression
- the same models, tasks and role descriptions, and the same metrics and token counter (`tiktoken cl100k_base`)
- input tokens include the tool schemas sent with each call, because provider APIs bill them

## 3. How to run

```powershell
pip install -r requirements.txt     # adds the mcp SDK
pytest tests/test_comm.py -q

# offline (mock model): plumbing check plus token/call accounting
python -m eval.run_experiment --conditions graph,graph:mcp,graph:token,full,full:mcp,full:token `
       --scenarios data/scenarios/dev --preset mock --mode live --out results/comm_mock_dev
python -m eval.compare_comm results/comm_mock_dev

# real models (accuracy, real tool-use behaviour, real output lengths)
python -m eval.run_experiment --conditions graph,graph:mcp,graph:token `
       --scenarios data/scenarios/dev --preset multi_provider --mode live --limit 5 --out results/comm_real
python -m eval.compare_comm results/comm_real
```

`mcp` and `token` are condition modifiers like the existing ablations, so they combine with the
rest: `graph:mcp+budget=150`, `window:token`, and so on.

## 4. Results: offline run (mock model)

Setup: 10 dev scenarios (CNC shop, 41 events each, 3 questions each, 1–3 hop answers), live mode
(every event goes through its agent, so all 4 roles communicate), seed 42, two memory backends:
GraphMem (`graph`) and the full-history baseline (`full`). Raw files are in
`results/comm_mock_dev/` (`comm_comparison.csv`, `per_run.csv`, `plots/comm_comparison.png`).

![comparison](../results/comm_mock_dev/plots/comm_comparison.png)

| Memory | Method | Accuracy | Input tokens / scenario | Tokens / question | LLM calls / question | Context tokens / turn | MCP requests / scenario | Saving from codes | Legend tokens / turn | Trace precision | Trace recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| graph | prompt | 0.89 | 21,362 | 1,065 | 2.02 | 194 | – | – | – | 0.08 | 0.95 |
| graph | **mcp** | **0.96** | **12,980** (−39%) | 1,301 (+22%) | 3.00 | 38 | 8.6 | – | – | **0.90** | 0.79 |
| graph | token | 0.89 | 22,638 (+6%) | 1,097 (+3%) | 2.02 | 194 | – | 16% | 31 | 0.08 | 0.95 |
| full | prompt | 1.00 | 67,659 | 2,704 | 2.00 | 766 | – | – | – | 0.08 | 0.95 |
| full | **mcp** | 1.00 | **19,246** (−72%) | 2,979 (+10%) | 3.00 | 144 | 8.6 | – | – | **1.00** | 0.86 |
| full | token | 1.00 | 63,818 (−6%) | **2,541** (−6%) | 2.00 | 700 | – | 16% | 60 | 0.08 | 0.95 |

"Input tokens / scenario" counts every agent call in the scenario. "Tokens / question" counts only the
Diagnosis and Report calls that answer a question (input plus output).

### What the numbers say

**MCP (pull)**
- **The whole team uses far fewer tokens (−39% graph, −72% full history).** In push mode every
  Sensor and History turn gets a memory context it doesn't need: it only has to restate a new
  reading. With pull, those agents never call `search_memory`, so they pay nothing for memory.
- **Each question costs more (+10–22% tokens, 3 calls instead of 2).** Diagnosis now needs one call to
  decide what to search and a second call to answer, and the second call carries the conversation so far
  plus the tool schemas. This is the core MCP trade-off: you pay a round trip for the right to choose.
- **Provenance is much cleaner (trace precision 0.08 → 0.90).** In push mode an agent that cites nothing
  is treated as having used *everything* it was shown, so its message gets linked to every delivered fact
  and traces fill with false sources. With pull, an agent is only linked to what it actually asked for.
  Recall drops a little (0.95 → 0.79), because the agent sees less.
- **Accuracy rises on the graph backend (0.89 → 0.96), but mostly not because of MCP itself.** The mock
  model reasons identically in every mode. A control run with GraphMem's "skip facts already read" rule
  turned off in both modes (`results/comm_mock_control/`) shrinks the gap from 0.07 to 0.02
  (0.92 vs 0.94). The gain is a side effect on memory state: when Sensor and History don't read memory,
  they don't mark facts as read or add noisy links, so Diagnosis later gets better facts. That is still
  a real benefit of pull ("agents that don't need memory don't disturb it"), but it should not be read
  as "MCP makes the model smarter". Whether a *real* model searches for the right things is the open
  question, and it needs the real-model run.

**Token protocol (coded)**
- **The codes work: 16% fewer context tokens** for the same facts, with every number, unit and ID kept.
- **The legend eats most of the saving.** The receiver must be told what the codes mean (31–60
  tokens per turn here). On GraphMem's already-compressed ~190-token contexts the net effect is +6%.
  On the larger full-history contexts it is −6%. The protocol pays off only when contexts are large or the
  codebook is free: fixed in a cached system prompt, or learned by fine-tuning.
- **Most English words are already single tokens.** Of the candidate codes, only multi-word phrases
  ("spindle bearing" → `SB`) and the line headers actually save tokens. Letter abbreviations of single
  words would *increase* the count, so the codec rejects them. This caps how much a text-level token protocol can save.
- The mock model writes plain English, so the planned saving on *agent outputs* (terse coded answers
  stored in memory and handed to the next agent) does not show up here. It needs a real model.

**Latency** in this run is milliseconds of mock compute and is not meaningful. With real models, MCP adds
one full LLM round trip per tool round, which typically adds seconds per question.

## 5. Results: real models (to fill in)

Mock accuracy is a plumbing check: the mock "reads" the codes perfectly and always searches with the
question. The real behaviour of each method depends on the model:

```powershell
python -m eval.run_experiment --conditions graph,graph:mcp,graph:token --scenarios data/scenarios/dev `
       --preset multi_provider --mode live --limit 5 --out results/comm_real
python -m eval.compare_comm results/comm_real
```

What to look for: does the model actually call `search_memory`, and with good queries (MCP accuracy and
`mcp_requests`)? Does it understand the codes and answer tersely (token accuracy and `output_tokens`)? How much
latency does the extra MCP round trip add (`latency_per_question_s`)?

## 6. Summary of trade-offs

| Criterion | Prompt (push) | MCP (pull) | Token protocol |
|---|---|---|---|
| Total team token cost | Baseline | **Lowest**: idle agents pay nothing | About the same (±6%), depends on context size |
| Cost per question | **Lowest** | Higher: extra round trip and tool schemas | About the same |
| Latency | **Lowest** (1 call) | Highest (2–3 sequential calls) | Lowest (1 call) |
| Context precision / provenance | Noisy: unused context gets linked | **Cleanest**: only requested facts | Same as prompt |
| Dependence on model skill | Low | High: the model must call tools well | Medium: the model must follow the codebook |
| Interoperability | None | **Standard**: any MCP client can use the memory | None: custom format |
| Debuggability | Prompt is readable | Tool calls are logged and readable | Codes need the legend to read |

**When to use which**
- **Prompt**: small teams of agents that always need context, weak or small local models, and latency-critical paths.
- **MCP**: many agents where most turns don't need shared memory, memory shared across tools and applications,
  capable tool-calling models, and anywhere clean provenance matters.
- **Token protocol**: very large or repetitive contexts, or a fixed codebook that can be cached or fine-tuned in.
  On small, already-compressed contexts the legend overhead cancels the saving.
- They combine: an MCP server can return coded results, and a push system can switch to pull for
  agents that only occasionally need memory.

## 7. Limitations
- Mock results measure token and call accounting and memory-state effects, not real model reasoning.
- One seed and 10 scenarios; no significance testing between methods yet (`eval/stats.py` can add Wilcoxon tests).
- The MCP server runs in-process. Over stdio or HTTP each request would add transport latency (small next to LLM calls).
- Report uses a host-driven MCP read, because structured output cannot be combined with tool calls in one request.
- The full-history baseline's `trace()` was changed to expand each message once. Walking every path
  was exponential in live mode, where uncited answers inherit every delivered ID. Trace leaves, and so
  precision and recall, are unchanged.
