"""Synchronous MCP client for the (synchronous) LangGraph agents.

The MCP server (comm/mcp_server.py) and an MCP `Client` run on a background asyncio loop and
talk over the SDK's in-memory transport. Every request is a real JSON-RPC MCP message
(`initialize`, `tools/list`, `tools/call`); only the network is skipped, so the server can share
the live memory backend with the rest of the experiment.
"""
from __future__ import annotations

import asyncio
import copy
import json
import threading
import time

from mcp import Client
from mcp.client._memory import InMemoryTransport

from comm.mcp_server import build_server

HOST_ARGS = {"agent", "token_budget"}   # filled in by the host (identity, fair budget), not by the model


class MCPBridge:
    def __init__(self, backend, default_budget: int = 300, timeout: float = 60.0, postprocess=None):
        self.server = build_server(backend, default_budget, postprocess=postprocess)
        self.default_budget = default_budget
        self.timeout = timeout
        self.stats = {"mcp_requests": 0, "mcp_tool_calls": 0, "mcp_bytes": 0, "mcp_latency_s": 0.0}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-bridge")
        self._thread.start()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._main = asyncio.run_coroutine_threadsafe(self._session(), self._loop)
        if not self._ready.wait(timeout) or self._error:
            self.close()
            raise RuntimeError(f"MCP client failed to connect: {self._error!r}")
        listing = self._run(self.client.list_tools())
        self.stats["mcp_requests"] += 1
        self.mcp_tools = listing.tools
        self.tool_schemas = [self._openai_schema(t) for t in self.mcp_tools]

    async def _session(self):
        self._stop = asyncio.Event()
        try:
            async with Client(InMemoryTransport(self.server)) as client:
                self.client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:          # surfaced to the constructor
            self._error = e
            self._ready.set()

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout)

    @staticmethod
    def _openai_schema(tool) -> dict:
        """MCP tool -> OpenAI-style function schema for bind_tools; host-filled args are hidden."""
        params = copy.deepcopy(tool.input_schema or {"type": "object", "properties": {}})
        for a in HOST_ARGS:
            params.get("properties", {}).pop(a, None)
            if a in params.get("required", []):
                params["required"].remove(a)
        params.pop("title", None)
        for p in params.get("properties", {}).values():
            p.pop("title", None)
        return {"type": "function",
                "function": {"name": tool.name, "description": tool.description or "", "parameters": params}}

    @property
    def tool_names(self) -> set[str]:
        return {t.name for t in self.mcp_tools}

    def call_tool(self, name: str, args: dict, agent: str | None = None, token_budget: int | None = None) -> str:
        args = {k: v for k, v in (args or {}).items() if k not in HOST_ARGS}
        props = next((t.input_schema.get("properties", {}) for t in self.mcp_tools if t.name == name), {})
        if "agent" in props and agent:
            args["agent"] = agent
        if "token_budget" in props:
            args["token_budget"] = token_budget or self.default_budget
        t0 = time.perf_counter()
        res = self._run(self.client.call_tool(name, args))
        self.stats["mcp_latency_s"] += time.perf_counter() - t0
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        self.stats["mcp_requests"] += 1
        self.stats["mcp_tool_calls"] += 1
        self.stats["mcp_bytes"] += len(json.dumps({"name": name, "arguments": args})) + len(text.encode("utf-8"))
        if res.is_error:
            return f"Tool error: {text}"
        return text

    def read_resource(self, uri: str) -> str:
        res = self._run(self.client.read_resource(uri))
        self.stats["mcp_requests"] += 1
        return "\n".join(getattr(c, "text", "") for c in res.contents)

    def close(self):
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._main.result(5)
            except Exception:
                pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
