"""Car plant scenarios (one agent per zone) and the live server for the 3D UI."""
from collections import Counter

import pytest

from agents.callbacks import CallLogger
from agents.graph import run_scenario
from agents.models import get_models
from data.automotive import ZONES, generate_plant
from data.simulator import validate
from graphmem.memory import GraphMemory


@pytest.fixture(scope="module")
def plant():
    s = generate_plant(1, seed=42)
    validate(s)
    return s


def test_plant_scenario_has_zone_agents(plant):
    assert set(plant["zones"]) == set(ZONES)
    sources = {e["source_agent"] for e in plant["events"] if e["type"] in ("sensor_reading", "operator_note")}
    assert sources and sources <= set(ZONES)          # shop-floor messages come from their zone's agent
    for e in plant["events"]:
        if e["type"] == "question":
            assert e["zone"] in ZONES and e["gold"]["machine"] in ZONES[e["zone"]]["machines"]


def test_plant_faults_are_zone_specific():
    """A welding robot never gets a spindle fault, a paint booth never gets a weld fault, etc."""
    from graphmem.models import ACTIONS, causes_for
    seen = set()
    for i in range(1, 21):
        s = generate_plant(i, seed=42)
        validate(s)
        for e in s["events"]:
            if e["type"] == "question" and e["gold"].get("root_cause", "none") != "none":
                cause, machine = e["gold"]["root_cause"], e["gold"]["machine"]
                assert cause in causes_for(machine), (machine, cause)
                assert e["gold"]["action"] == ACTIONS[cause]
                seen.add(cause)
    assert {"weld_tip_wear", "oven_burner_fault", "torque_tool_drift"} & seen   # car-plant faults appear


def test_report_schema_accepts_plant_causes():
    from agents.schemas import ReportSchema, parse_report_text
    assert ReportSchema(machine="rob-11", root_cause="weld_tip_wear", action="dress tips").root_cause == "weld_tip_wear"
    rep = parse_report_text('{"machine": "PNT-3", "root_cause": "oven burner fault", "action": "x", "evidence": []}')
    assert rep.root_cause == "oven_burner_fault" and rep.machine == "pnt-3"


@pytest.mark.parametrize("mode", ["replay", "live"])
def test_plant_pipeline_runs_with_zone_agents(cfg, plant, mode):
    mem = GraphMemory(cfg)
    events = Counter()
    mem.listener = lambda kind, payload: events.update([kind])
    log = CallLogger()
    log.listener = lambda kind, payload: events.update([kind])
    out = run_scenario(plant, mem, get_models(cfg, "mock"), log, cfg, mode=mode)
    writers = {w for m, d in mem.store.g.nodes(data=True) if d["type"] == "memory" for w in mem.store.writers(m)}
    assert writers & set(ZONES)
    questions = [e for e in plant["events"] if e["type"] == "question"]
    # root-cause questions end in a Report; traceability / predictive questions in a task answer
    assert len(out["answers"]) == sum(e["gold"]["task"] in ("diagnosis", "quality") for e in questions)
    assert {t["agent"] for t in out["tasks"]} == {"spc", "traceability", "predictive"} & {
        {"quality": "spc"}.get(e["gold"]["task"], e["gold"]["task"]) for e in questions}
    assert events["write"] > 0 and events["read"] > 0 and events["llm"] > 0
    if mode == "live":
        agents = {t["agent"] for t in out["turns"]}
        assert agents & set(ZONES)                     # zone agents called the (mock) LLM themselves


def test_server_streams_a_run(tmp_path, monkeypatch, plant):
    import json

    from fastapi.testclient import TestClient

    import server.app as srv
    d = tmp_path / "plant"
    d.mkdir()
    (d / "P001.json").write_text(json.dumps(plant), encoding="utf-8")
    monkeypatch.setattr(srv, "SCENARIO_DIRS", {"plant": d})
    monkeypatch.setattr(srv, "CFG", srv.CFG.copy())
    srv.CFG.runtime.use_heavy_models = False
    srv.CFG.runtime.llm_cache = None
    c = TestClient(srv.app)
    assert c.get("/api/scenarios").json()[0]["has_zones"] is True
    seen = Counter()
    with c.websocket_connect("/ws/run") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "start", "scenario": "P001", "preset": "mock", "delay": 0})
        while True:
            m = ws.receive_json()
            seen[m["type"]] += 1
            if m["type"] == "run_started":
                rid = m["run_id"]
                assert "gold" not in json.dumps(m["scenario"]["events"])      # answer key is not leaked
            if m["type"] in ("done", "error"):
                break
    assert m["type"] == "done" and seen["answer"] >= 1 and seen["write"] > 0
    assert seen["pipeline_step"] > 0 and m.get("pipeline_latency_s", 0) >= 0
    assert c.get(f"/api/runs/{rid}").json()["pipeline_latency_s"] >= 0
    assert c.get(f"/api/runs/{rid}/memory/M1").json()["id"] == "M1"
    assert c.get(f"/api/runs/{rid}/trace/M1").json()["id"] == "M1"
    assert c.get(f"/api/runs/{rid}/graph").json()["nodes"]


def test_latency_report_and_benchmark_endpoint(cfg, tmp_path):
    import json
    from fastapi.testclient import TestClient
    from data.simulator import worked_example
    from eval.latency import make_latency_plots_and_report
    from eval.run_experiment import run_one
    import server.app as srv

    sc = worked_example()
    for cond in ("full", "graph"):
        run_one(cond, sc, 42, cfg, "mock", "replay", tmp_path)
    (tmp_path / "scenarios.json").write_text(json.dumps({sc["scenario_id"]: sc}), encoding="utf-8")
    data = make_latency_plots_and_report(tmp_path)
    assert len(data["pipeline"]) == 2
    assert len(data["communications"]) > 0
    assert (tmp_path / "results.md").exists()
    assert (tmp_path / "plots" / "latency.png").exists()
    assert (tmp_path / "plots" / "agent_comm_latency.png").exists()
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "Whole-pipeline latency" in md and "Individual inter-agent communication latencies" in md

    c = TestClient(srv.app)
    res = c.get("/api/benchmarks/latest")
    assert res.status_code == 200
    assert "pipeline" in res.json() and "communications" in res.json()
