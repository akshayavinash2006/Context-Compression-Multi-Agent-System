r"""Agent subgraph + orchestrator StateGraph (plan §13.5).

Agent subgraph:  read_context -> call_model -(tool call)-> tools (ToolNode) -> call_model
                                           \-(answer)----> parse_citations -> write_answer
Orchestrator:    next_event -> replay_write | sensor | history          (observations)
                            -> supervisor -> diagnosis -> report        (machine problem)
                                          -> spc -> diagnosis -> report (defect found at inspection)
                                          -> traceability               (lots made while faulty)
                                          -> predictive                 (when will a trend hit its limit)
                 -> maintenance? -> next_event ... -> END
The Supervisor (plant control room, like the Siemens orchestrator agent / PROSA staff holon)
asks its model which pipeline a request needs and falls back to keyword rules.

Runtime objects (memory backend, model chains, call logger) travel in
config["configurable"], so one compiled graph serves every experimental condition.
"""
from __future__ import annotations

import operator
import re
import sqlite3
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from agents.prompts import (AGENT_PROMPT, DIAGNOSIS_TASK, HISTORY_TASK, MCP_PROMPT, PIPELINE_AGENTS,
                            PREDICT_TASK, REPORT_TASK, ROLES, SENSOR_TASK, SPC_TASK, SUPERVISOR_PROMPT,
                            TOKEN_PROMPT, TRACE_TASK, parse_route, role_for, route_by_rules, task_kind)
from agents.schemas import ReportSchema, parse_report_text
from agents.task_parsers import parse_lots, parse_machine, parse_prediction
from graphmem.config import resolve_path
from graphmem.lc import MEMORY_TOOLS
from graphmem.models import format_memory_line, normalize_machine
from graphmem.context_compression import ContextCompressor

CITE = re.compile(r"\[(M\d+)\]")
LINE_ID = re.compile(r"^\[(M\d+)[\] |]", re.M)        # IDs of memory lines in tool results (MCP mode)
AGENT_FOR_EVENT = {"sensor_reading": "sensor", "operator_note": "sensor", "maintenance": "history",
                   "spec": "history", "question": "supervisor",
                   # car plant: written by the zone agent that produced them
                   "production_log": "sensor", "quality_check": "sensor", "trend_reading": "sensor"}
TASK_AGENTS = ("spc", "traceability", "predictive")


def _rt(config: RunnableConfig) -> dict:
    return config["configurable"]


THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
THINK_OPEN = re.compile(r"<think>.*", re.S | re.I)          # unclosed block (answer cut off)


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks that reasoning models (e.g. qwen3) put in their answer."""
    return THINK_OPEN.sub("", THINK.sub("", text)).strip()


def _text(content: Any) -> str:
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                           if not (isinstance(p, dict) and p.get("type") in ("thinking", "reasoning")))
    return strip_reasoning(str(content or ""))


# ======================= communication methods (comm/) =======================
def _make_compressor(mem, cfg) -> ContextCompressor:
    return ContextCompressor(
        mem.count_tokens, target_ratio=cfg.compression.get("context_ratio", 0.30),
        weights=dict(cfg.compression.get("context_weights", {})) or None,
        max_iterations=cfg.compression.get("context_max_iterations", 2))


def _task_for(agent: str, query: str) -> str:
    return {"sensor": SENSOR_TASK, "history": HISTORY_TASK, "diagnosis": DIAGNOSIS_TASK, "report": REPORT_TASK,
            "spc": SPC_TASK, "traceability": TRACE_TASK, "predictive": PREDICT_TASK,
            }[task_kind(agent)].format(text=query, question=query)


def _encode_tokens(codec, count, context_text: str, compression_meta: dict) -> tuple[str, str, dict]:
    """Token protocol: same (compressed) facts, written as compact codes plus a legend."""
    coded = codec.encode_context(context_text) if context_text else ""
    legend = codec.legend(coded)
    meta = dict(compression_meta)
    meta["plain_tokens"] = compression_meta.get("tokens", count(context_text))
    meta["coded_tokens"] = count(coded)
    meta["legend_tokens"] = count(legend)
    meta["tokens"] = meta["coded_tokens"] + meta["legend_tokens"]
    return coded, legend, meta


def _read_context_mcp(s: dict, rt: dict) -> dict:
    """MCP: the agent starts without memory and pulls it through MCP tools.

    Report uses structured output (no tool calls in the same request), so its host reads the
    context over MCP on its behalf and adds the Diagnosis hand-off, like the prompt method does.
    """
    mem, agent, ev = rt["memory"], s["agent"], s["event"]
    query, h = ev["text"], s.get("handoff")
    task = _task_for(agent, query)
    role = role_for(agent, rt.get("zones"))
    budget = rt.get("token_budget") or rt["cfg"].retrieval.token_budget_default
    context_text, delivered, n_calls = "", [], 0
    if task_kind(agent) == "report":
        context_text = rt["mcp"].call_tool("search_memory", {"query": query}, agent=agent, token_budget=budget)
        n_calls = 1
        if context_text.startswith("(no facts"):
            context_text = ""
        delivered = LINE_ID.findall(context_text)
        if h:
            line = format_memory_line(h["memory_id"], h.get("agent", "diagnosis"), h["turn"], h["text"])
            context_text = line + ("\n" + context_text if context_text else "")
            delivered = [h["memory_id"]] + [m for m in delivered if m != h["memory_id"]]
            if hasattr(mem, "emit"):
                mem.emit("context_flow", {"from": h.get("agent", "diagnosis"), "to": agent,
                                          "memory_ids": [h["memory_id"]],
                                          "tokens": mem.count_tokens(context_text), "turn": h["turn"]})
        msgs = AGENT_PROMPT.format_messages(role=role["role"], role_description=role["description"],
                                            context=context_text or "(no facts available)", task=task)
    else:
        msgs = MCP_PROMPT.format_messages(role=role["role"], role_description=role["description"],
                                          context="", task=task)
    rt["logger"].set_context(turn=mem.now, agent=agent, event_id=ev.get("id"))
    tokens = mem.count_tokens(context_text)
    meta = {"memory_ids": delivered, "tokens_used": tokens, "original_reference": delivered,
            "mcp_calls": n_calls,
            "context_compression": {"tokens": tokens, "original_tokens": tokens, "ratio": 1.0, "retention": 1.0,
                                    "latency_s": 0.0, "warning": None}}
    return {"context": meta, "delivered": delivered, "messages": msgs, "task": task, "n_tool_calls": 0}


def _run_tools_mcp(s: dict, rt: dict) -> dict:
    """Executes the model's tool calls as MCP `tools/call` requests; tracks what was delivered."""
    bridge, agent = rt["mcp"], s["agent"]
    budget = rt.get("token_budget") or rt["cfg"].retrieval.token_budget_default
    delivered = list(s.get("delivered", []))
    ctx = dict(s.get("context") or {})
    msgs = []
    for tc in s["messages"][-1].tool_calls:
        if tc["name"] in bridge.tool_names:
            text = bridge.call_tool(tc["name"], tc.get("args") or {}, agent=agent, token_budget=budget)
        else:
            text = f"Unknown tool {tc['name']}. Available: {sorted(bridge.tool_names)}"
        delivered += [m for m in LINE_ID.findall(text) if m not in delivered]
        ctx["tokens_used"] = ctx.get("tokens_used", 0) + rt["memory"].count_tokens(text)
        ctx["mcp_calls"] = ctx.get("mcp_calls", 0) + 1
        msgs.append(ToolMessage(content=text, tool_call_id=tc["id"], name=tc["name"]))
    ctx["memory_ids"] = ctx["original_reference"] = delivered
    return {"messages": msgs, "n_tool_calls": s.get("n_tool_calls", 0) + 1, "delivered": delivered,
            "context": ctx}


# ======================= agent subgraph =======================
class AgentState(TypedDict, total=False):
    agent: str
    event: dict
    task: str
    handoff: dict | None            # Diagnosis output passed to Report: {"memory_id", "text", "turn"}
    context: dict
    delivered: list[str]
    messages: Annotated[list[AnyMessage], add_messages]
    n_tool_calls: int
    answer: str
    report: dict | None
    cited: list[str]
    citation_missing: bool
    memory_id: str
    write_latency_s: float
    write_notified: list[str]
    handoff_gap_s: float
    call_meta: dict


def build_agent_graph():
    def read_context(s: AgentState, config: RunnableConfig):
        t_enter = time.perf_counter()
        rt = _rt(config)
        mem, cfg, agent = rt["memory"], rt["cfg"], s["agent"]
        comm = rt.get("comm", "prompt")
        ev = s["event"]
        query = ev["text"]
        h = s.get("handoff")
        handoff_gap_s = max(0.0, t_enter - h["finished_pc"]) if h and h.get("finished_pc") else 0.0
        if comm == "mcp":
            return {**_read_context_mcp(s, rt), "handoff_gap_s": round(handoff_gap_s, 6)}
        ctx = mem.read(agent, query, token_budget=rt.get("token_budget") or cfg.retrieval.token_budget_default)
        context_text, delivered = ctx.context_text, list(ctx.memory_ids)
        if h:                                       # explicit hand-off, same for every condition
            line = format_memory_line(h["memory_id"], h.get("agent", "diagnosis"), h["turn"], h["text"])
            context_text = line + ("\n" + context_text if context_text else "")
            delivered = [h["memory_id"]] + [m for m in delivered if m != h["memory_id"]]
        task = _task_for(agent, query)
        role = role_for(agent, rt.get("zones"))
        context_compressor = ContextCompressor(
            mem.count_tokens, target_ratio=cfg.compression.get("context_ratio", 0.30),
            weights=dict(cfg.compression.get("context_weights", {})) or None,
            max_iterations=cfg.compression.get("context_max_iterations", 2))
        context_text, compression_meta = context_compressor(
            context_text, task=task, metadata={"reference": delivered})
        if hasattr(mem, "emit"):
            mem.emit("compress_context", {
                "turn": mem.now, "agent": agent, "event_id": ev.get("id"),
                "read_latency_s": round(ctx.latency_s, 6),
                "compression_latency_s": round(compression_meta["latency_s"], 6),
                "memory_ids": delivered, "tokens": compression_meta["tokens"],
                "original_tokens": compression_meta["original_tokens"],
            })
        if h and hasattr(mem, "emit"):
            mem.emit("context_flow", {
                "from": h.get("agent", "diagnosis"), "to": agent, "memory_ids": [h["memory_id"]],
                "tokens": compression_meta["tokens"], "turn": h["turn"],
                "latency_s": round(handoff_gap_s + ctx.latency_s + compression_meta["latency_s"], 6),
                "handoff_gap_s": round(handoff_gap_s, 6),
                "read_latency_s": round(ctx.latency_s, 6),
                "compression_latency_s": round(compression_meta["latency_s"], 6),
                "sender_latency_s": round(h.get("turn_latency_s", 0.0), 6),
                "sender_llm_latency_s": round(h.get("llm_latency_s", 0.0), 6),
            })
        if comm == "token":
            context_text, legend, compression_meta = _encode_tokens(rt["codec"], mem.count_tokens,
                                                                    context_text, compression_meta)
            msgs = TOKEN_PROMPT.format_messages(role=role["role"], role_description=role["description"],
                                                legend=legend or "(none)",
                                                context=context_text or "(no facts available)", task=task)
        else:
            msgs = AGENT_PROMPT.format_messages(role=role["role"], role_description=role["description"],
                                                context=context_text or "(no facts available)", task=task)
        rt["logger"].set_context(turn=mem.now, agent=agent, event_id=ev.get("id"))
        context_meta = ctx.to_dict()
        context_meta["context_compression"] = compression_meta
        context_meta["original_reference"] = delivered
        context_meta["tokens_used"] = compression_meta["tokens"]
        return {"context": context_meta, "delivered": delivered, "messages": msgs, "task": task,
                "handoff_gap_s": round(handoff_gap_s, 6), "n_tool_calls": 0}

    def call_model(s: AgentState, config: RunnableConfig):
        rt = _rt(config)
        chain = rt["models"].get(s["agent"]) or rt["models"][task_kind(s["agent"])]   # zone agents use the sensor model
        cap = rt["cfg"].agents.max_expand_per_turn
        cb = {"callbacks": [rt["logger"]]}
        if s["agent"] == "report":
            try:
                out, meta = chain.invoke(s["messages"], schema=ReportSchema, config=cb)
                report = out if isinstance(out, ReportSchema) else ReportSchema(**dict(out))
            except Exception:
                out, meta = chain.invoke(s["messages"], config=cb)
                report = parse_report_text(_text(out.content)) or ReportSchema(
                    machine="", root_cause="none", action="", evidence=[])
            report.machine = normalize_machine(report.machine)
            report.evidence = [str(e).strip("[] ") for e in report.evidence]
            msg = AIMessage(content=report.model_dump_json())
            return {"messages": [msg], "report": report.model_dump(), "call_meta": meta}
        if rt.get("comm") == "mcp":                 # search + up to `cap` expansions, all over MCP
            tools = rt["mcp"].tool_schemas if s.get("n_tool_calls", 0) < cap + 1 else None
        else:
            tools = MEMORY_TOOLS if s.get("n_tool_calls", 0) < cap else None
        out, meta = chain.invoke(s["messages"], tools=tools, config=cb)
        if not isinstance(out, AIMessage):
            out = AIMessage(content=_text(getattr(out, "content", out)))
        elif not out.tool_calls:      # keep the visible answer only (reasoning is still counted in the logs)
            out = AIMessage(content=_text(out.content), usage_metadata=out.usage_metadata,
                            response_metadata=out.response_metadata)
        if not tools and out.tool_calls:            # cap reached: ignore further tool requests
            out = AIMessage(content=_text(out.content) or "No further information.")
        return {"messages": [out], "call_meta": meta}

    def route_after_model(s: AgentState):
        return "tools" if tools_condition(s) == "tools" else "done"

    tool_node = ToolNode(MEMORY_TOOLS)

    def run_tools(s: AgentState, config: RunnableConfig):
        rt = _rt(config)
        if rt.get("comm") == "mcp":
            return _run_tools_mcp(s, rt)
        out = tool_node.invoke(s, config)
        msgs = out["messages"]
        if rt.get("comm") == "token":               # expanded originals travel in the compact format too
            msgs = [ToolMessage(content=rt["codec"].encode_context(str(m.content)), tool_call_id=m.tool_call_id,
                                name=m.name) if isinstance(m, ToolMessage) else m for m in msgs]
        return {"messages": msgs, "n_tool_calls": s.get("n_tool_calls", 0) + 1}

    def parse_citations(s: AgentState):
        delivered = s.get("delivered", [])
        if s.get("report"):
            answer = s["messages"][-1].content
            raw = s["report"].get("evidence", []) + CITE.findall(answer)
        else:
            answer = _text(s["messages"][-1].content)
            raw = CITE.findall(answer)
        cited = [m for m in dict.fromkeys(raw) if m in delivered]
        missing = not cited
        return {"answer": answer, "cited": cited or list(delivered), "citation_missing": missing}

    def write_answer(s: AgentState, config: RunnableConfig):
        rt = _rt(config)
        mem, agent = rt["memory"], s["agent"]
        kind = "observation" if task_kind(agent) in ("sensor", "history") else "derived"
        mid = mem.write(agent, s["answer"], derived_from=s["cited"], event_id=s["event"].get("id"), kind=kind)
        wi = getattr(mem, "last_write_info", {}) or {}
        mem.after_turn(agent, s.get("delivered", []), [] if s.get("citation_missing") else s["cited"])
        return {"memory_id": mid, "write_latency_s": wi.get("latency_s", 0.0),
                "write_notified": list(wi.get("notified", []))}

    g = StateGraph(AgentState)
    g.add_node("read_context", read_context)
    g.add_node("call_model", call_model)
    g.add_node("tools", run_tools)
    g.add_node("parse_citations", parse_citations)
    g.add_node("write_answer", write_answer)
    g.add_edge(START, "read_context")
    g.add_edge("read_context", "call_model")
    g.add_conditional_edges("call_model", route_after_model, {"tools": "tools", "done": "parse_citations"})
    g.add_edge("tools", "call_model")
    g.add_edge("parse_citations", "write_answer")
    g.add_edge("write_answer", END)
    return g.compile()


# ======================= orchestrator =======================
class RunState(TypedDict, total=False):
    events: list[dict]
    i: int
    turn: int
    current: dict | None
    last: dict                                   # last Diagnosis output (for Report)
    last_spc: dict | None                        # Quality/SPC output for the current request (for Diagnosis)
    route: str                                   # pipeline the Supervisor chose for the current request
    answers: Annotated[list[dict], operator.add]
    tasks: Annotated[list[dict], operator.add]   # Quality/SPC, Traceability and Predictive answers
    turns: Annotated[list[dict], operator.add]   # per agent turn summary (for metrics/demo)
    handoffs: Annotated[list[dict], operator.add]  # explicit agent-to-agent handoffs (for the demo stream)
    maintenance_log: Annotated[list[dict], operator.add]


def _task_record(name: str, ev: dict, out: dict, turn: int) -> dict:
    """One Quality/SPC, Traceability or Predictive answer with the fields the metrics compare."""
    answer = out["answer"]
    parsed = {"spc": lambda: {"machine": parse_machine(answer)},
              "traceability": lambda: {"lots": parse_lots(answer)},
              "predictive": lambda: parse_prediction(answer)}[name]()
    return {"event_id": ev["id"], "agent": name, "task": (ev.get("gold") or {}).get("task"),
            "question": ev["text"], "gold": ev.get("gold"), "answer": answer, "parsed": parsed,
            "cited": out.get("cited", []), "memory_id": out["memory_id"], "turn": turn}


LOT_NOTE = re.compile(r"\s*\(lot LOT[\s\-]?\d+\)", re.I)


def _traced_question(question: str, spc_answer: str) -> str:
    """Question for Diagnosis/Report after Quality/SPC: about the traced machine, not the lot.

    The lot already did its job (it led to the machine); keeping it would pull every production log
    of that lot into the context instead of the machine's own maintenance history."""
    machine = parse_machine(spc_answer)
    if not machine:
        return f"{question}\nQuality engineering: {spc_answer}"
    return f"Quality engineering traced this defect to {machine.upper()}. {LOT_NOTE.sub('', question)}"


def build_orchestrator(checkpointer=None, interrupt_before_report: bool = False):
    agent_graph = build_agent_graph()

    def supervisor(s: RunState, config: RunnableConfig):
        """Plant control room: picks the pipeline for a request (model first, keyword rules as fallback)."""
        rt, ev = _rt(config), s["current"]
        chain = rt["models"].get("supervisor") or rt["models"]["diagnosis"]
        rt["logger"].set_context(turn=rt["memory"].now, agent="supervisor", event_id=ev["id"])
        route, method, meta = None, "llm", {}
        try:
            out, meta = chain.invoke(SUPERVISOR_PROMPT.format_messages(text=ev["text"]),
                                     config={"callbacks": [rt["logger"]]})
            route = parse_route(_text(out.content))
        except Exception:                        # no model answered: the rules still route the request
            route = None
        if route is None:
            route, method = route_by_rules(ev["text"]), "rules"
        turn = {"turn": s["turn"], "agent": "supervisor", "event_id": ev["id"], "route": route,
                "gold_route": (ev.get("gold") or {}).get("task"), "route_method": method, "answer": route,
                "delivered": [], "cited": [], "context_tokens": 0,
                "provider": (meta or {}).get("provider"), "fallback_used": (meta or {}).get("fallback_used", False)}
        return {"route": route, "last_spc": None, "turns": [turn]}

    def after_supervisor(s: RunState):
        return PIPELINE_AGENTS[s["route"]][0]

    def next_event(s: RunState, config: RunnableConfig):
        i = s.get("i", 0)
        if i >= len(s["events"]):
            return {"current": None}
        rt = _rt(config)
        pace = float(rt.get("pace_s") or 0.0)
        if pace > 0 and i > 0:                          # demo pacing: space events out so viewers can follow
            time.sleep(pace)
        turn = rt["memory"].tick()
        return {"current": s["events"][i], "i": i + 1, "turn": turn}

    def route_event(s: RunState, config: RunnableConfig):
        ev = s.get("current")
        if ev is None:
            return "end"
        if _rt(config).get("mode", "replay") == "replay" and ev["type"] != "question":
            return "replay_write"
        return AGENT_FOR_EVENT.get(ev["type"], "sensor")

    def replay_write(s: RunState, config: RunnableConfig):
        ev = s["current"]
        mem = _rt(config)["memory"]
        t0 = time.perf_counter()
        mid = mem.write(ev["source_agent"], ev["text"], event_id=ev["id"], kind="observation")
        turn_lat = round(time.perf_counter() - t0, 6)
        wi = getattr(mem, "last_write_info", {}) or {}
        return {"turns": [{"turn": s["turn"], "agent": ev["source_agent"], "event_id": ev["id"],
                           "memory_id": mid, "replay": True, "turn_latency_s": turn_lat,
                           "read_latency_s": 0.0, "compression_latency_s": 0.0, "llm_latency_s": 0.0,
                           "write_latency_s": round(wi.get("latency_s", turn_lat), 6),
                           "notified": list(wi.get("notified", [])), "authors_read": {}}]}

    def make_runner(name: str):
        def run(s: RunState, config: RunnableConfig):
            rt = _rt(config)
            mem = rt["memory"]
            ev = s["current"]
            handoff = None
            agent = name
            if name == "sensor" and ev.get("source_agent") not in (None, "user", "sensor"):
                agent = ev["source_agent"]           # car plant: the zone's own agent
            spc = s.get("last_spc") if s.get("route") == "quality" else None
            if spc and name in ("diagnosis", "report"):  # the machine Quality/SPC traced the defect to
                ev = {**ev, "text": _traced_question(ev["text"], spc["answer"])}
            if spc and name == "diagnosis":
                handoff = {"memory_id": spc["memory_id"], "text": spc["answer"], "turn": spc["turn"],
                           "agent": "spc", "finished_pc": spc.get("finished_pc"),
                           "turn_latency_s": spc.get("turn_latency_s", 0.0),
                           "llm_latency_s": spc.get("llm_latency_s", 0.0),
                           "write_latency_s": spc.get("write_latency_s", 0.0)}
            if name == "report":
                if interrupt_before_report:
                    from langgraph.types import interrupt
                    interrupt({"question": ev["text"], "diagnosis": s["last"]})
                handoff = {
                    "memory_id": s["last"]["memory_id"], "text": s["last"]["answer"],
                    "turn": s["last"]["turn"], "finished_pc": s["last"].get("finished_pc"),
                    "turn_latency_s": s["last"].get("turn_latency_s", 0.0),
                    "llm_latency_s": s["last"].get("llm_latency_s", 0.0),
                    "write_latency_s": s["last"].get("write_latency_s", 0.0),
                }
            t_turn0 = time.perf_counter()
            start = rt["logger"].mark()
            out = agent_graph.invoke({"agent": agent, "event": ev, "handoff": handoff}, config)
            finished_pc = time.perf_counter()
            turn_lat = round(finished_pc - t_turn0, 6)
            rt["logger"].annotate_since(start, delivered=out.get("delivered", []), cited=out.get("cited", []),
                                        citation_missing=out.get("citation_missing", False),
                                        tool_rounds=out.get("n_tool_calls", 0))
            llm_lat = round(sum(r.get("latency_s", 0.0) for r in rt["logger"].records[start:]), 6)
            read_lat = round(out["context"].get("latency_s", 0.0), 6)
            comp_lat = round(out["context"].get("context_compression", {}).get("latency_s", 0.0), 6)
            write_lat = round(out.get("write_latency_s", 0.0), 6)
            handoff_gap = round(out.get("handoff_gap_s", 0.0), 6)
            authors_read: dict[str, list[str]] = {}
            writers_fn = getattr(mem, "writers_of", None)
            if writers_fn is not None:
                for mid_r in out.get("delivered", []):
                    for auth in writers_fn(mid_r):
                        if auth and auth != agent:
                            authors_read.setdefault(auth, []).append(mid_r)
            turn = {"turn": s["turn"], "agent": agent, "event_id": ev["id"], "memory_id": out["memory_id"],
                    "delivered": out.get("delivered", []), "cited": out.get("cited", []),
                    "context_tokens": out["context"]["tokens_used"], "answer": out["answer"],
                    "original_context_tokens": out["context"].get("context_compression", {}).get("original_tokens", 0),
                    "compression_ratio": out["context"].get("context_compression", {}).get("ratio", 1.0),
                    "information_retention": out["context"].get("context_compression", {}).get("retention", 1.0),
                    "compression_latency_s": comp_lat,
                    "read_latency_s": read_lat,
                    "llm_latency_s": llm_lat,
                    "write_latency_s": write_lat,
                    "handoff_gap_s": handoff_gap,
                    "turn_latency_s": turn_lat,
                    "notified": out.get("write_notified", []),
                    "authors_read": authors_read,
                    "handoff_from": handoff.get("agent", "diagnosis") if handoff else None,
                    "sender_turn_latency_s": round(handoff.get("turn_latency_s", 0.0), 6) if handoff else 0.0,
                    "compression_warning": out["context"].get("context_compression", {}).get("warning"),
                    "citation_missing": out.get("citation_missing", False),
                    "comm": rt.get("comm", "prompt"),
                    "mcp_calls": out["context"].get("mcp_calls", 0),
                    "legend_tokens": out["context"].get("context_compression", {}).get("legend_tokens", 0),
                    "plain_context_tokens": out["context"].get("context_compression", {}).get("plain_tokens"),
                    "coded_context_tokens": out["context"].get("context_compression", {}).get("coded_tokens"),
                    "provider": (out.get("call_meta") or {}).get("provider"),
                    "fallback_used": (out.get("call_meta") or {}).get("fallback_used", False)}
            update: dict = {"turns": [turn]}
            if handoff:                                 # make the agent-to-agent wire visible in the stream
                update["handoffs"] = [{
                    "turn": s["turn"], "event_id": ev["id"],
                    "from": handoff.get("agent", "diagnosis"), "to": agent,
                    "memory_ids": [handoff["memory_id"]],
                    "text": (handoff.get("text") or "").strip(),
                    "tokens": out["context"].get("tokens_used", 0),
                    "handoff_gap_s": handoff_gap,
                    "sender_turn_latency_s": round(handoff.get("turn_latency_s", 0.0), 6),
                    "zone_from": (ev.get("zone") if handoff.get("agent") in (None, agent) else None),
                    "comm": rt.get("comm", "prompt"),
                }]
            if name == "diagnosis":
                update["last"] = {**turn, "finished_pc": finished_pc}
            if name == "spc":
                update["last_spc"] = {**turn, "finished_pc": finished_pc}
            if name in TASK_AGENTS:
                update["tasks"] = [_task_record(name, s["current"], out, s["turn"])]
            if name == "report":
                q = s["current"]
                update["answers"] = [{
                    "event_id": q["id"], "question": q["text"], "gold": q.get("gold"),
                    "task": s.get("route", "diagnosis"), "hops": q.get("hops"), "report": out.get("report"),
                    "report_memory_id": out["memory_id"], "diagnosis_memory_id": s["last"]["memory_id"],
                    "diagnosis": s["last"]["answer"], "spc": (spc or {}).get("answer"), "turn": s["turn"]}]
            return update
        return run

    def maybe_maintain(s: RunState, config: RunnableConfig):
        n = _rt(config)["cfg"].maintenance.every_n_turns
        return "maintenance" if n and s["turn"] % n == 0 else "next"

    def maintenance(s: RunState, config: RunnableConfig):
        return {"maintenance_log": [_rt(config)["memory"].maintain()]}

    g = StateGraph(RunState)
    g.add_node("next_event", next_event)
    g.add_node("replay_write", replay_write)
    g.add_node("supervisor", supervisor)
    for name in ("sensor", "history", "diagnosis", "report") + TASK_AGENTS:
        g.add_node(name, make_runner(name))
    g.add_node("maintenance", maintenance)
    g.add_edge(START, "next_event")
    g.add_conditional_edges("next_event", route_event,
                            {"replay_write": "replay_write", "sensor": "sensor", "history": "history",
                             "supervisor": "supervisor", "end": END})
    g.add_conditional_edges("supervisor", after_supervisor,
                            {"diagnosis": "diagnosis", "spc": "spc", "traceability": "traceability",
                             "predictive": "predictive"})
    g.add_edge("spc", "diagnosis")
    g.add_edge("diagnosis", "report")
    for n in ("replay_write", "sensor", "history", "report", "traceability", "predictive"):
        g.add_conditional_edges(n, maybe_maintain, {"maintenance": "maintenance", "next": "next_event"})
    g.add_edge("maintenance", "next_event")
    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str | None):
    """LangGraph SqliteSaver: every orchestrator step is saved (inspection, time travel)."""
    if not path:
        return None
    from langgraph.checkpoint.sqlite import SqliteSaver
    p = resolve_path(path) if path != ":memory:" else path
    if p != ":memory:":
        p.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(p), check_same_thread=False))


def register_agents(memory, machines: list[str], zones: dict | None = None):
    core = ["history", "diagnosis", "report"] + ([] if zones else ["sensor"])
    for name in core:
        r = ROLES[name]
        memory.register_agent(name, r["role"], r["profile"] + (machines if name in ("sensor", "report") else []))
    if zones:                                     # car plant: Quality/SPC, Traceability, Predictive
        for name in TASK_AGENTS:
            r = ROLES[name]
            memory.register_agent(name, r["role"], r["profile"])
    for zid in zones or {}:                       # car plant: one monitoring agent per zone
        r = role_for(zid, zones)
        memory.register_agent(zid, r["role"], r["profile"])


def _prepare(scenario, memory, models, logger, cfg, mode, checkpointer, thread_id, token_budget,
             comm="prompt", pace_s: float = 0.0):
    zones = scenario.get("zones") or {}
    register_agents(memory, scenario.get("machines", []), zones)
    app = build_orchestrator(checkpointer, cfg.get("demo", {}).get("interrupt_before_report", False))
    configurable = {"thread_id": thread_id or scenario["scenario_id"], "memory": memory,
                    "models": models, "logger": logger, "cfg": cfg, "mode": mode,
                    "token_budget": token_budget, "zones": zones, "pace_s": float(pace_s or 0.0)}
    if comm != "prompt":                          # communication-method experiments (comm/)
        configurable.update(_comm_runtime(comm, memory, cfg, zones, token_budget))
    config = {"configurable": configurable,
              "recursion_limit": 8 * len(scenario["events"]) + 50}
    init = {"events": scenario["events"], "i": 0, "turn": 0, "answers": [], "tasks": [], "turns": [],
            "handoffs": [], "maintenance_log": []}
    return app, config, init


def _comm_runtime(comm: str, memory, cfg, zones: dict, token_budget: int | None) -> dict:
    if comm == "token":
        from comm.token_protocol import TokenCodec
        return {"comm": comm, "codec": TokenCodec(memory.count_tokens,
                                                  cfg.keywords.get("vocabulary", "domain/vocabulary.yaml"), zones)}
    if comm == "mcp":
        from comm.mcp_bridge import MCPBridge
        compressor = _make_compressor(memory, cfg)
        return {"comm": comm, "mcp": MCPBridge(
            memory, token_budget or cfg.retrieval.token_budget_default,
            postprocess=lambda text, query: compressor(text, task=query)[0])}
    raise ValueError(f"unknown communication method {comm!r}; choose prompt, mcp or token")


def _close_comm(config: dict) -> dict:
    bridge = config["configurable"].get("mcp")
    if bridge is None:
        return {}
    bridge.close()
    return dict(bridge.stats)


def run_scenario(scenario: dict, memory, models: dict, logger, cfg, mode: str = "replay",
                 checkpointer=None, thread_id: str | None = None, token_budget: int | None = None,
                 comm: str = "prompt", pace_s: float = 0.0) -> dict:
    """Runs one scenario through the orchestrator graph; returns the final RunState.

    `comm` picks how agents get memory: prompt (default), mcp or token (see comm/).
    `pace_s` adds a delay between events (demo pacing; 0 = no delay)."""
    app, config, init = _prepare(scenario, memory, models, logger, cfg, mode, checkpointer, thread_id,
                                 token_budget, comm, pace_s)
    try:
        final = app.invoke(init, config)
    finally:
        stats = _close_comm(config)
    if stats:
        final = {**final, "comm_stats": stats}
    return final


def stream_scenario(scenario: dict, memory, models: dict, logger, cfg, mode: str = "replay",
                    checkpointer=None, thread_id: str | None = None, token_budget: int | None = None,
                    comm: str = "prompt", pace_s: float = 0.0):
    """Same as run_scenario but yields LangGraph `updates` events (for the live demo)."""
    app, config, init = _prepare(scenario, memory, models, logger, cfg, mode, checkpointer, thread_id,
                                 token_budget, comm, pace_s)
    try:
        yield from app.stream(init, config, stream_mode="updates")
    finally:
        _close_comm(config)
