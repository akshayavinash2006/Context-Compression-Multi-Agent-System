"""Communication methods (comm/): prompt vs MCP vs token protocol."""
import json
import re

import pytest

from agents.graph import register_agents
from comm.mcp_bridge import MCPBridge
from comm.token_protocol import TokenCodec
from data.simulator import worked_example
from eval.compare_comm import comparison, to_markdown
from eval.metrics import compute_all
from eval.run_experiment import parse_comm, parse_condition, run_one
from graphmem.memory import GraphMemory
from graphmem.tokens import TokenCounter

NUM = re.compile(r"\d+(?:\.\d+)?")


@pytest.fixture
def filled_mem(cfg):
    sc = worked_example()
    mem = GraphMemory(cfg)
    register_agents(mem, sc["machines"])
    for e in sc["events"]:
        if e["type"] != "question":
            mem.tick()
            mem.write(e["source_agent"], e["text"], event_id=e["id"], kind="observation")
    return mem


def test_condition_parsing():
    assert parse_comm("graph") == "prompt"
    assert parse_comm("graph:mcp") == "mcp"
    assert parse_comm("full:token+budget=200") == "token"
    assert parse_condition("graph:mcp+budget=150") == ("graph", {}, 150)
    with pytest.raises(ValueError):
        parse_comm("graph:mcp+token")


def test_codec_keeps_facts_and_saves_tokens():
    count = TokenCounter()
    codec = TokenCodec(count)
    ctx = ("[M12 | history | t=9] CNC 3 spindle bearing was last replaced 14 months ago; the service interval "
           "is 12 months.\n[M3 | sensor | t=3] CNC-3 spindle vibration hit 7.2 mm/s at 14:05, above the 6 mm/s limit.")
    coded = codec.encode_context(ctx)
    assert coded.splitlines()[0].startswith("[M12] H9 cnc-3 SB")
    assert sorted(NUM.findall(coded)) == sorted(NUM.findall(ctx.replace("CNC 3", "cnc-3")))
    assert count(coded) < count(ctx)
    # every code in use is explained by the legend, and decoding restores the phrases
    legend = codec.legend(coded)
    assert "SB=spindle bearing" in legend and "H=history" in legend
    decoded = codec.decode_context(coded)
    assert "[M12 | history | t=9]" in decoded and "spindle bearing" in decoded and "14 months" in decoded
    # only codes that are shorter in tokens than their phrase are kept
    assert all(count(" " + c) < count(" " + t) for t, c in codec.codes.items())


def test_mcp_bridge_serves_memory(filled_mem):
    with MCPBridge(filled_mem) as bridge:
        assert bridge.tool_names == {"search_memory", "expand_memory", "trace_memory"}
        search = next(t for t in bridge.tool_schemas if t["function"]["name"] == "search_memory")
        assert set(search["function"]["parameters"]["properties"]) == {"query"}   # agent/budget are host-filled
        text = bridge.call_tool("search_memory", {"query": "Why is CNC-3 vibrating?"}, agent="diagnosis")
        assert re.search(r"^\[M\d+ \|", text, re.M) and "CNC-3" in text
        assert "original" in bridge.call_tool("expand_memory", {"memory_id": "M1"})
        assert json.loads(bridge.read_resource("memory://stats"))["active_memories"] > 0
        assert bridge.stats["mcp_tool_calls"] == 2 and bridge.stats["mcp_bytes"] > 0


@pytest.mark.parametrize("cond", ["graph", "graph:mcp", "graph:token", "full:token"])
def test_every_method_answers_correctly(cfg, tmp_path, cond):
    sc = worked_example()
    run_one(cond, sc, 42, cfg, "mock", "live", tmp_path)
    answers = [json.loads(x) for x in open(tmp_path / "answers.jsonl", encoding="utf-8")]
    gold = [e["gold"] for e in sc["events"] if e["type"] == "question"][0]
    assert answers[0]["report"]["root_cause"] == gold["root_cause"]
    turns = [json.loads(x) for x in open(tmp_path / "turns.jsonl", encoding="utf-8")]
    diag = [t for t in turns if t["agent"] == "diagnosis"][0]
    assert diag["delivered"] and not diag["citation_missing"]
    assert diag["comm"] == (parse_comm(cond))
    run = json.loads(open(tmp_path / "runs.jsonl", encoding="utf-8").readline())
    if cond == "graph:mcp":
        assert run["mcp_tool_calls"] >= 2 and diag["mcp_calls"] >= 1
        calls = [json.loads(x) for x in open(tmp_path / "calls.jsonl", encoding="utf-8")]
        assert [c["tool_calls"] for c in calls if c["agent"] == "diagnosis"][:2] == [1, 0]
    if cond.endswith(":token"):
        assert diag["coded_context_tokens"] < diag["plain_context_tokens"]


def test_comparison_table(cfg, tmp_path):
    sc = worked_example()
    for cond in ("graph", "graph:mcp", "graph:token"):
        run_one(cond, sc, 42, cfg, "mock", "live", tmp_path)
    (tmp_path / "scenarios.json").write_text(json.dumps({sc["scenario_id"]: sc}))
    compute_all(tmp_path)
    table = comparison(tmp_path)
    assert list(table.index) == [("graph", "prompt"), ("graph", "mcp"), ("graph", "token")]
    assert table.loc[("graph", "mcp"), "calls_per_question"] > table.loc[("graph", "prompt"), "calls_per_question"]
    assert "| graph | mcp |" in to_markdown(table)
