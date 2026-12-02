"""Deterministic rule-based chat model (LangChain BaseChatModel) for tests and offline runs.

It behaves like a careful small LLM restricted to the MEMORY block: it finds the machine
in the task, reads the facts about that machine, applies root-cause rules, cites the IDs
it used, can call the expand_memory tool, and supports structured output for Report.
Accuracy therefore depends only on which facts the memory backend delivered.

Communication methods (comm/): with MCP tools it first calls search_memory (like a model that
knows it starts without memory); with the token protocol it reads the compact codes through the
codebook. Input tokens include the bound tool schemas, as provider APIs bill them.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from graphmem.models import ACTIONS, ROOT_CAUSES, causes_for
from graphmem.tokens import TokenCounter

MACHINE = re.compile(r"\b(cnc|vmc|hmc|lathe|press|mill|grinder|robot|edm|prs|rob|pnt|asm|agv|qc)"
                     r"[\s\-‑]?(\d{1,4})\b(?![.:]\d)", re.I)
LINE = re.compile(r"^\[(M\d+)(?: original)? \| ([^|\]]+) \| t=(\d+)\]\s*(.*)$")

CAUSE_CUES = {
    "misalignment": re.compile(r"coupling|alignment|misalign"),
    "imbalance": re.compile(r"off-cent(re|er)|unbalanc|imbalance"),
    "coolant_failure": re.compile(r"coolant"),
    "overload": re.compile(r"heavy|deep cut|roughing|overload"),
    "lubrication_failure": re.compile(r"lubrication|oil level"),
    "sensor_fault": re.compile(r"calibration|jumped"),
    "belt_wear": re.compile(r"belt.*(crack|worn|overdue)|crack.*belt"),
    # car plant (only checked for machines of that type, see causes_for)
    "die_misalignment": re.compile(r"shim|die (set )?(was )?(changed|swapped)|burrs"),
    "material_overload": re.compile(r"high-strength|bottom dead centre"),
    "press_lube_failure": re.compile(r"grease pressure|lubrication pump|squeal"),
    "weld_tip_wear": re.compile(r"tip dressing|tips were last dressed|mushroom"),
    "weld_current_drift": re.compile(r"secondary current|transformer|cold weld"),
    "tcp_offset": re.compile(r"\btcp\b|collided|gun crash|flange edge"),
    "oven_burner_fault": re.compile(r"burner|flame.failure|under-cured"),
    "booth_humidity": re.compile(r"dehumidifier|humidity|damp"),
    "atomizer_clog": re.compile(r"bell cup|atomizer|spray pattern"),
    "torque_tool_drift": re.compile(r"nutrunner|out of calibration|calibration expired"),
    "conveyor_chain_wear": re.compile(r"elongation|chain jumping"),
    "agv_battery_wear": re.compile(r"charge cycles|late to the door line"),
    "agv_guidance_fault": re.compile(r"guide tape|wobbling"),
    "gauge_drift": re.compile(r"master-part|laser gauge|actually in tolerance"),
    "leak_rig_fault": re.compile(r"nozzle|no water inside"),
}
SYMPTOMS = {
    "vibration": re.compile(r"vibrat\w*.*(above|exceed|rose|jump|over)|(above|exceed|over).*vibrat"),
    "temperature": re.compile(r"temperature.*(above|rising|over)|(above|over).*°c"),
    "current": re.compile(r"current.*(above|over)"),
    "speed": re.compile(r"fluctuat"),
    "tonnage": re.compile(r"tonnage.*(above|over)"),
    "weld": re.compile(r"nugget.*(below|under)|failed.*nugget"),
    "position": re.compile(r"position error.*(above|over)"),
    "cure": re.compile(r"(oven|cure).*(below|under)"),
    "finish": re.compile(r"(defect rate|film build).*(above|below|over|under)"),
    "torque": re.compile(r"torque.*outside"),
    "stoppage": re.compile(r"stopped \d+ times"),
    "agv_stop": re.compile(r"stopped mid-route"),
    "path": re.compile(r"path deviation.*(above|over)"),
    "gauge": re.compile(r"reject rate.*(above|over)"),
    "leak": re.compile(r"leak test failed"),
}
QUESTION_SYMPTOMS = {"vibration": r"vibrat|shak", "temperature": r"hot|temperature|overheat",
                     "current": r"current|amps", "speed": r"speed|fluctuat|unstable",
                     "tonnage": r"tonnage", "weld": r"nugget|weak weld", "position": r"off position",
                     "cure": r"cure", "finish": r"paint finish|paint defect", "torque": r"torque",
                     "stoppage": r"conveyor", "agv_stop": r"mid-route", "path": r"off its path",
                     "gauge": r"rejecting", "leak": r"leak"}
COMPATIBLE = {
    "vibration": {"bearing_wear", "misalignment", "imbalance", "sensor_fault"},
    "temperature": {"coolant_failure", "lubrication_failure", "press_lube_failure"},
    "current": {"overload"},
    "speed": {"belt_wear"},
    "tonnage": {"die_misalignment", "material_overload"},
    "weld": {"weld_tip_wear", "weld_current_drift"},
    "position": {"tcp_offset"},
    "cure": {"oven_burner_fault"},
    "finish": {"booth_humidity", "atomizer_clog"},
    "torque": {"torque_tool_drift"},
    "stoppage": {"conveyor_chain_wear"},
    "agv_stop": {"agv_battery_wear"},
    "path": {"agv_guidance_fault"},
    "gauge": {"gauge_drift"},
    "leak": {"leak_rig_fault"},
}
NORMAL = re.compile(r"\b(normal|within|no issues?|ok|healthy)\b")
ABNORMAL = re.compile(r"\b(above|exceed\w*|dropped|low|crack\w*|overdue|rising)\b")
COMPONENTS = ["electrode tip", "tip dressing", "weld controller", "transformer", "die set", "die", "coil",
              "lubrication pump", "grease", "burner", "dehumidifier", "bell cup", "atomizer", "nutrunner",
              "chain", "battery pack", "guide tape", "laser gauge", "spray nozzle",
              "spindle bearing", "bearing", "coolant pump", "coolant", "coupling", "fixture",
              "lubrication", "belt", "sensor", "motor"]


# ---- car plant tasks (Quality/SPC, Traceability, Predictive maintenance) ----
LOT = re.compile(r"\bLOT[\s\-]?(\d{1,5})\b", re.I)
HHMM = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
DEFECT_STAGE = [("asm", re.compile(r"torque|wheel.nut")), ("rob", re.compile(r"nugget|weld|seam")),
                ("pnt", re.compile(r"paint|clear coat|cure|film")), ("prs", re.compile(r"burr|split|panel"))]
STAGE_NAME = {"prs": "press", "rob": "body-shop welding", "pnt": "paint", "asm": "final assembly"}
READING = re.compile(r"(\d+(?:\.\d+)?)\s?(%|ms|Pa|°C|px)\s+(?:at\s+)?([01]?\d|2[0-3]):([0-5]\d)")
LIMIT_Q = re.compile(r"will\s+(.+?)\s+reach its\s+(\d+(?:\.\d+)?)\s?(%|ms|Pa|°C|px)\s+limit", re.I)


def _minutes(h: str, m: str) -> int:
    return int(h) * 60 + int(m)


def _machines_in(text: str) -> set[str]:
    return {canon_machine(m) for m in MACHINE.finditer(text)}


def canon_machine(m: re.Match) -> str:
    return f"{m.group(1).lower()}-{int(m.group(2))}"


def parse_lines(text: str) -> list[dict]:
    out = []
    for raw in text.splitlines():
        m = LINE.match(raw.strip())
        if m:
            out.append({"id": m.group(1), "agent": m.group(2).strip(), "turn": int(m.group(3)),
                        "text": m.group(4), "low": m.group(4).lower()})
    return out


def bearing_overdue(low: str) -> bool:
    if "bearing" not in low:
        return False
    if "overdue" in low:
        return True
    a = re.search(r"replaced (\d+) months", low)
    b = re.search(r"interval (?:is |of )?(\d+) months", low)
    return bool(a and b and int(a.group(1)) > int(b.group(1)))


class Diagnoser:
    """Root-cause rules over the facts about one machine."""

    def __init__(self, lines: list[dict], task: str):
        self.task = task
        found = [canon_machine(m) for m in MACHINE.finditer(task)]
        if not found:
            counts: dict[str, int] = {}
            for ln in lines:
                for m in MACHINE.finditer(ln["text"]):
                    counts[canon_machine(m)] = counts.get(canon_machine(m), 0) + 1
            found = sorted(counts, key=lambda k: -counts[k])[:1]
        self.machine = found[0] if found else ""
        rel = [ln for ln in lines if self.machine and self.machine in
               {canon_machine(m) for m in MACHINE.finditer(ln["text"])}]
        self.lines = self._apply_corrections(rel)

    @staticmethod
    def _apply_corrections(lines):
        drop = set()
        for ln in lines:
            if "correction" in ln["low"]:
                comps = [c for c in COMPONENTS if c in ln["low"]]
                for other in lines:
                    if other is not ln and other["turn"] < ln["turn"] and any(c in other["low"] for c in comps[:1]):
                        drop.add(other["id"])
        return [ln for ln in lines if ln["id"] not in drop]

    def diagnose(self) -> tuple[str, list[str]]:
        symptoms: dict[str, list[str]] = {}
        for name, pat in QUESTION_SYMPTOMS.items():
            if re.search(pat, self.task.lower()):
                symptoms.setdefault(name, [])
        scores = {c: 0.0 for c in causes_for(self.machine)}   # only faults this machine type can have
        evidence = {c: [] for c in scores}
        for ln in self.lines:
            low = ln["low"]
            for name, pat in SYMPTOMS.items():
                if pat.search(low):
                    symptoms.setdefault(name, []).append(ln["id"])
            if NORMAL.search(low) and not ABNORMAL.search(low):
                continue
            if "bearing_wear" in scores and bearing_overdue(low):
                scores["bearing_wear"] += 2
                evidence["bearing_wear"].append(ln["id"])
            for cause, pat in CAUSE_CUES.items():
                if cause in scores and pat.search(low):
                    scores[cause] += 2
                    evidence[cause].append(ln["id"])
            # an explicit label (e.g. from the Diagnosis hand-off) counts as a cue
            for cause in scores:
                if cause in low:
                    scores[cause] += 3
                    evidence[cause].append(ln["id"])
        for sym, ids in symptoms.items():
            for cause in COMPATIBLE[sym]:
                if scores.get(cause, 0) > 0:
                    scores[cause] += 1
                    evidence[cause] += ids
        best = max(scores, key=lambda c: (scores[c], -ROOT_CAUSES.index(c)))
        if scores[best] < 2:
            return "none", []
        return best, list(dict.fromkeys(evidence[best]))


_CODEC = None


class RuleBasedChatModel(BaseChatModel):
    """Offline stand-in for an LLM. expand_policy: never | short | always."""

    expand_policy: str = "short"
    model_name: str = "rule-based"

    @property
    def _llm_type(self) -> str:
        return "rule-based-mock"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "expand_policy": self.expand_policy}

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        formatted = [convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)

    # ---------- generation ----------
    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        tools = [t["function"]["name"] for t in kwargs.get("tools") or []]
        human = next((m for m in messages if isinstance(m, HumanMessage)), None)
        text = str(human.content) if human else ""
        context, task = self._split(text)
        lines = parse_lines(self._decoded(context))
        for m in messages:                       # expanded originals arrive as ToolMessages
            if isinstance(m, ToolMessage):
                lines += parse_lines(self._decoded(str(m.content)))
        already_expanded = any(isinstance(m, ToolMessage) for m in messages)
        record_task = task.startswith(("New input", "New maintenance"))

        if text.startswith("ROUTE THIS REQUEST:"):          # Supervisor: same keyword rules as its fallback
            from agents.prompts import route_by_rules
            msg = AIMessage(content=route_by_rules(text.split(":", 1)[1]))
        elif "ReportSchema" in tools:
            msg = self._report(lines, task, structured=True)
        elif text.startswith("SUMMARISE"):
            msg = AIMessage(content=self._summarise(text))
        elif "search_memory" in tools and not already_expanded and not record_task:
            question = task.split("\n", 1)[0]
            msg = AIMessage(content="", tool_calls=[{
                "name": "search_memory", "args": {"query": question}, "id": "call_search"}])
        elif "expand_memory" in tools and not already_expanded and (target := self._want_expand(lines, task)):
            msg = AIMessage(content="", tool_calls=[{
                "name": "expand_memory", "args": {"memory_id": target}, "id": f"call_{target}"}])
        elif "Trace the defect upstream" in task:
            msg = AIMessage(content=self._spc(lines, task))
        elif "Start the answer with 'Affected lots:'" in task:
            msg = AIMessage(content=self._trace(lines, task))
        elif "fit a straight-line trend" in task:
            msg = AIMessage(content=self._predict(lines, task))
        elif "Write the final report as JSON" in task:
            msg = self._report(lines, task, structured=False)
        elif task.startswith(("New input", "New maintenance")):
            body = task.split("\n", 2)[1] if "\n" in task else task
            msg = AIMessage(content=body.strip())
        else:
            msg = AIMessage(content=self._diagnose_text(lines, task))

        counter = TokenCounter()
        n_in = counter.count_messages(messages)
        if kwargs.get("tools"):                  # tool schemas are part of the billed prompt
            n_in += counter(json.dumps(kwargs["tools"]))
        n_out = counter(str(msg.content)) + sum(counter(json.dumps(tc["args"])) for tc in msg.tool_calls)
        msg.usage_metadata = {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}
        msg.response_metadata = {"model_name": self.model_name, "provider": "mock"}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _split(text: str) -> tuple[str, str]:
        if "MEMORY:" in text and "TASK:" in text:
            ctx = text.split("MEMORY:", 1)[1].split("TASK:", 1)[0]
            return ctx.strip(), text.split("TASK:", 1)[1].strip()
        if text.startswith("TASK:"):              # MCP prompt: no memory block, the model must search
            return "", text.split("TASK:", 1)[1].strip()
        return "", text

    @staticmethod
    def _decoded(text: str) -> str:
        """Token protocol: expand compact codes back to plain facts (the mock 'reads' the legend)."""
        global _CODEC
        if not re.search(r"^\[M\d+\] [A-Z]", text, re.M):
            return text
        if _CODEC is None:
            from comm.token_protocol import TokenCodec
            _CODEC = TokenCodec(TokenCounter())
        return _CODEC.decode_context(text)

    def _want_expand(self, lines, task) -> str | None:
        if self.expand_policy == "never" or not lines:
            return None
        d = Diagnoser(lines, task)
        rel = d.lines or lines
        if self.expand_policy == "always":
            return rel[0]["id"]
        for ln in rel:                       # "short": a fact that looks cut off
            if len(ln["text"].split()) < 5:
                return ln["id"]
        return None

    def _diagnose_text(self, lines, task) -> str:
        d = Diagnoser(lines, task)
        cause, ev = d.diagnose()
        cites = " ".join(f"[{e}]" for e in ev)
        if cause == "none":
            return f"No clear root cause found for {d.machine or 'the machine'} in the available facts. " \
                   f"Action: {ACTIONS['none']}."
        return (f"Likely root cause for {d.machine}: {cause} based on {cites}. "
                f"Action: {ACTIONS[cause]}.")

    # ---------- car plant tasks ----------
    @staticmethod
    def _spc(lines, task) -> str:
        """Defect type -> process step; the body's lot -> the machine of that step that processed it."""
        q = task.split("\n", 1)[0]
        lot = LOT.search(q)
        stage = next((p for p, pat in DEFECT_STAGE if pat.search(q.lower())), None)
        if not lot or not stage:
            return "Could not trace the defect: the lot or the defect type is unclear."
        lot_id = int(lot.group(1))
        with_lot = [ln for ln in lines if lot_id in {int(x) for x in LOT.findall(ln["text"])}]
        qc = [ln["id"] for ln in with_lot if not _machines_in(ln["text"])]
        for ln in with_lot:
            for mach in _machines_in(ln["text"]):
                if mach.split("-")[0] == stage:
                    cites = " ".join(f"[{i}]" for i in [ln["id"]] + qc[:1])
                    return (f"The defect comes from {mach}: it processed lot LOT-{lot_id} in the "
                            f"{STAGE_NAME[stage]} step {cites}.")
        return f"Could not trace the defect: no {STAGE_NAME[stage]} production log for lot LOT-{lot_id}."

    @staticmethod
    def _trace(lines, task) -> str:
        """Lots in the machine's production logs whose window overlaps the fault window."""
        q = task.split("\n", 1)[0]
        mm, times = MACHINE.search(q), HHMM.findall(q)
        if not mm or len(times) < 2:
            return "Affected lots: none found (machine or fault window unclear)."
        mach = canon_machine(mm)
        t0, t1 = _minutes(*times[0]), _minutes(*times[1])
        lots, cites = set(), []
        for ln in lines:
            ls, ts = LOT.findall(ln["text"]), HHMM.findall(ln["text"])
            if mach not in _machines_in(ln["text"]) or not ls or len(ts) < 2:
                continue
            a, b = _minutes(*ts[0]), _minutes(*ts[1])
            if a < t1 and b > t0:
                lots |= {int(x) for x in ls}
                cites.append(ln["id"])
        if not lots:
            return f"Affected lots: none found for {mach} in the available facts."
        return ("Affected lots: " + ", ".join(f"LOT-{x}" for x in sorted(lots)) + " "
                + " ".join(f"[{i}]" for i in dict.fromkeys(cites)))

    @staticmethod
    def _predict(lines, task) -> str:
        """Straight-line fit through the machine's readings of the measure, extrapolated to the limit."""
        from data.plant_tasks import fit_eta
        q = task.split("\n", 1)[0]
        mm, lq = MACHINE.search(q), LIMIT_Q.search(q)
        if not mm or not lq:
            return "Prediction: not enough information to forecast."
        mach, limit, unit = canon_machine(mm), float(lq.group(2)), lq.group(3)
        key = lq.group(1).split()[-1].lower()                 # last word of the measure name, e.g. "wear"
        end = HHMM.findall(q.split("ends at", 1)[1]) if "ends at" in q else []
        shift_end = _minutes(*end[0]) if end else 14 * 60
        points, cites = {}, []
        for ln in lines:
            if mach not in _machines_in(ln["text"]) or key not in ln["low"]:
                continue
            for v, u, h, m in READING.findall(ln["text"]):
                if u == unit:
                    points[_minutes(h, m)] = float(v)
                    cites.append(ln["id"])
        cite = " ".join(f"[{i}]" for i in dict.fromkeys(cites))
        if len(points) < 2:
            return f"Prediction: not enough readings to forecast {mach}. {cite}".strip()
        ts = sorted(points)
        eta = fit_eta(ts, [points[t] for t in ts], limit)
        if eta is None or eta > shift_end:
            return f"Prediction: does not reach the limit before the shift ends {cite}"
        eta = int(round(eta))
        return f"Prediction: reaches the limit at about {eta // 60:02d}:{eta % 60:02d} {cite}"

    def _report(self, lines, task, structured: bool) -> AIMessage:
        d = Diagnoser(lines, task)
        cause, ev = d.diagnose()
        args = {"machine": d.machine, "root_cause": cause, "action": ACTIONS[cause], "evidence": ev}
        if structured:
            return AIMessage(content="", tool_calls=[{"name": "ReportSchema", "args": args, "id": "call_report"}])
        return AIMessage(content=json.dumps(args))

    @staticmethod
    def _summarise(text: str) -> str:
        cur = text.split("CURRENT SUMMARY:", 1)[1].split("NEW MESSAGES:", 1)[0].strip()
        new = text.split("NEW MESSAGES:", 1)[1].split("Write the updated summary", 1)[0]
        keep = [ln for ln in cur.splitlines() if ln.strip() and ln.strip() != "(empty)"]
        for ln in new.splitlines():
            m = LINE.match(ln.strip())
            if m:
                short = " ".join(m.group(4).split()[:15])
                keep.append(f"[{m.group(1)} | {m.group(2).strip()} | t={m.group(3)}] {short}")
        keep = list(dict.fromkeys(keep))[-30:]
        return "\n".join(keep)
