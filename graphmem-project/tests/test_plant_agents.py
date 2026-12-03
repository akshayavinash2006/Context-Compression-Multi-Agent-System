"""Car-plant agents: Supervisor, Quality/SPC, Traceability and Predictive maintenance."""
import pytest

from agents.callbacks import CallLogger
from agents.graph import run_scenario
from agents.models import get_models
from agents.prompts import parse_route, route_by_rules
from agents.task_parsers import parse_lots, parse_machine, parse_prediction
from baselines import FullHistory
from data.automotive import generate_plant
from data.plant_tasks import fit_eta
from data.simulator import alter_number, validate
from eval.metrics import plant_task_metrics
from graphmem.memory import GraphMemory
from graphmem.merge import different_times


@pytest.fixture(scope="module")
def scenarios():
    out = [generate_plant(i, seed=42) for i in range(1, 13)]
    for s in out:
        validate(s)
    return out


def questions(s, task=None):
    return [e for e in s["events"] if e["type"] == "question" and (task is None or e["gold"]["task"] == task)]


def test_every_task_type_appears(scenarios):
    tasks = {e["gold"]["task"] for s in scenarios for e in questions(s)}
    assert tasks == {"diagnosis", "quality", "traceability", "predictive"}
    assert all(questions(s, "traceability") and questions(s, "predictive") for s in scenarios)


def test_gold_answers_are_backed_by_earlier_events(scenarios):
    for s in scenarios:
        ev = {e["id"]: e for e in s["events"]}
        for q in questions(s, "quality"):            # the QC fact names the body's lot, the log names the machine
            g = q["gold"]
            qc, log = ev[g["supporting_events"][0]], ev[g["supporting_events"][1]]
            assert qc["type"] == "quality_check" and g["lot"] in qc["text"] and g["body"] in qc["text"]
            assert log["type"] == "production_log" and g["lot"] in log["text"]
            assert parse_machine(log["text"]) == g["source_machine"] == g["machine"]
            assert parse_machine(q["text"]) == ""    # the question does not give the machine away
        for q in questions(s, "traceability"):
            logs = [ev[x]["text"] for x in q["gold"]["supporting_events"]]
            assert sorted({l for t in logs for l in parse_lots(t)}) == q["gold"]["lots"]
        for q in questions(s, "predictive"):
            assert all(ev[x]["type"] == "trend_reading" for x in q["gold"]["supporting_events"])


def test_events_follow_the_shift_clock(scenarios):
    for s in scenarios:
        logs = [e["text"] for e in s["events"] if e["type"] == "production_log"]
        starts = [t.split("between ")[1][:5] for t in logs]
        assert starts == sorted(starts)


def test_supervisor_rules_route_every_question(scenarios):
    for s in scenarios:
        for q in questions(s):
            assert route_by_rules(q["text"]) == q["gold"]["task"], q["text"]
    assert parse_route("Pipeline: Traceability.") == "traceability" and parse_route("no idea") is None


def test_parsers():
    assert parse_lots("Affected lots: LOT-208, lot 209 and LOT-208") == ["LOT-208", "LOT-209"]
    assert parse_machine("The defect comes from ROB 11 in the body shop") == "rob-11"
    assert parse_prediction("Prediction: reaches the limit at about 12:40 [M3]") == \
        {"will_breach": True, "eta_min": 760}
    assert parse_prediction("Prediction: does not reach the limit before the shift ends at 14:00") == \
        {"will_breach": False, "eta_min": None}
    assert fit_eta([0, 60, 120], [10, 20, 30], 50) == pytest.approx(240)
    assert fit_eta([0, 60], [30, 20], 50) is None                # moving away from the limit


def test_merge_keeps_time_series_apart():
    assert different_times("ROB-12 electrode cap wear 54% at 07:10", "ROB-12 electrode cap wear 61% at 08:30")
    assert not different_times("CNC-3 vibration 7.2 mm/s at 14:05", "Second report: CNC-3 7.2 mm/s at 14:05")
    assert not different_times("bearing replaced 14 months ago", "bearing replaced 10 months ago")


def test_wrong_record_never_changes_the_machine_id():
    import random
    rng = random.Random(0)
    for text in ["ROB-11 transformer replaced 9 days ago", "CNC 3 spindle bearing replaced 14 months ago",
                 "PNT4 bell cup not cleaned for 5 shifts", "ROB-11 secondary current drifted to 8.8 kA"]:
        wrong = alter_number(text, rng)
        assert wrong != text and parse_machine(wrong) == parse_machine(text)


@pytest.mark.parametrize("backend", ["graph", "full"])
def test_pipelines_run_and_score(cfg, scenarios, backend):
    s = scenarios[0]
    mem = GraphMemory(cfg) if backend == "graph" else FullHistory(cfg)
    out = run_scenario(s, mem, get_models(cfg, "mock"), CallLogger(), cfg, mode="replay")
    sup = [t for t in out["turns"] if t.get("agent") == "supervisor"]
    assert len(sup) == len(questions(s)) and all(t["route"] == t["gold_route"] for t in sup)
    assert {t["agent"] for t in out["tasks"]} == {"spc", "traceability", "predictive"} & {
        {"quality": "spc"}.get(e["gold"]["task"], e["gold"]["task"]) for e in questions(s)}
    m = plant_task_metrics(out["answers"], sup, out["tasks"])
    assert m["supervisor_routing_acc"] == 1.0
    if backend == "full":                    # everything is in context: the mock solves every task
        assert m["lot_exact"] == 1.0 and m["predict_ok"] == 1.0
        assert m.get("spc_machine_acc", 1.0) == 1.0 and m.get("quality_report_acc", 1.0) == 1.0


def test_quality_pipeline_hands_the_machine_to_diagnosis(cfg, scenarios):
    s = next(s for s in scenarios if questions(s, "quality"))
    out = run_scenario(s, FullHistory(cfg), get_models(cfg, "mock"), CallLogger(), cfg, mode="replay")
    q = {a["event_id"]: a for a in out["answers"] if a["task"] == "quality"}
    assert q
    for a in q.values():
        assert a["spc"] and a["report"]["machine"] == a["gold"]["machine"]
        diag = next(t for t in out["turns"] if t["agent"] == "diagnosis" and t["event_id"] == a["event_id"])
        spc = next(t for t in out["turns"] if t["agent"] == "spc" and t["event_id"] == a["event_id"])
        assert spc["memory_id"] in diag["delivered"]        # explicit hand-off, like Diagnosis -> Report
