"""MCP server that exposes the shared agent memory (any backend: graph, full, window, ...).

Tools
  search_memory(agent, query, token_budget?)  ranked facts for this agent, one `[M12 | agent | t=3] text` per line
  expand_memory(memory_id)                    full original text of a compressed memory
  trace_memory(memory_id)                     provenance: the facts and agents a memory came from
Resources
  memory://stats                              backend statistics (JSON)

In experiments the server runs in-process (see comm/mcp_bridge.py). Standalone, it replays a
scenario into GraphMemory and serves it over stdio, so any MCP client (MCP Inspector, Claude
Desktop, ...) can query the factory memory:

    python -m comm.mcp_server --scenario data/scenarios/dev/D001.json
    npx @modelcontextprotocol/inspector .venv/Scripts/python -m comm.mcp_server --scenario data/scenarios/dev/D001.json
"""
from __future__ import annotations

import argparse
import json

from mcp.server.mcpserver import MCPServer

from graphmem.lc import _expand_text, _trace_text


def build_server(backend, default_budget: int = 300, name: str = "graphmem", postprocess=None) -> MCPServer:
    """`postprocess(text, query) -> text` is applied to search results (the experiments pass the same
    context compressor the prompt method uses, so both methods deliver the same facts)."""
    server = MCPServer(name, instructions=(
        "Shared memory of a factory maintenance team. Call search_memory first with what you need "
        "to know; every fact has an ID like M12 that you must cite. Use expand_memory when a fact "
        "looks cut off and trace_memory to see where a fact came from."))

    @server.tool()
    def search_memory(agent: str, query: str, token_budget: int = 0) -> str:
        """Search the team's shared memory. Returns the most relevant facts for `query`, one per line, each starting with its ID like [M12 | sensor | t=3]."""
        res = backend.read(agent, query, token_budget=token_budget or default_budget)
        text = res.context_text
        if text and postprocess is not None:
            text = postprocess(text, query)
        return text or "(no facts found)"

    @server.tool()
    def expand_memory(memory_id: str) -> str:
        """Return the full original text(s) of a memory such as 'M7', when its compressed text looks incomplete."""
        return _expand_text(backend, memory_id)

    @server.tool()
    def trace_memory(memory_id: str) -> str:
        """Return the provenance of a memory such as 'M4': the facts and agents it was derived from."""
        return _trace_text(backend, memory_id)

    @server.resource("memory://stats", mime_type="application/json")
    def stats() -> str:
        """Statistics of the memory backend (writes, active memories, stored tokens, ...)."""
        return json.dumps(backend.stats(), default=str)

    return server


def main(argv=None):
    from agents.graph import register_agents
    from graphmem.config import load_config
    from graphmem.memory import GraphMemory
    ap = argparse.ArgumentParser(description="Serve a scenario's GraphMemory over MCP (stdio).")
    ap.add_argument("--scenario", required=True, help="scenario JSON; its non-question events are written to memory")
    ap.add_argument("--light", action="store_true", help="light NLP fallbacks (fast start)")
    args = ap.parse_args(argv)
    cfg = load_config(overrides={"runtime.use_heavy_models": False} if args.light else None)
    with open(args.scenario, encoding="utf-8") as f:
        sc = json.load(f)
    mem = GraphMemory(cfg, scenario_id=sc["scenario_id"])
    register_agents(mem, sc.get("machines", []), sc.get("zones") or {})
    for ev in sc["events"]:
        if ev["type"] != "question":
            mem.tick()
            mem.write(ev["source_agent"], ev["text"], event_id=ev["id"], kind="observation")
    build_server(mem, cfg.retrieval.token_budget_default).run("stdio")


if __name__ == "__main__":
    main()
