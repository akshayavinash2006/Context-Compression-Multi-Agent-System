"""Role prompts as LangChain ChatPromptTemplates (plan §13.2-13.3)."""
from __future__ import annotations

import re

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from graphmem.models import CAUSES_BY_PREFIX, CNC_CAUSES

ROLES = {
    "sensor": {
        "role": "Sensor",
        "description": "You read machine sensor data and operator notes and report anomalies "
                       "with exact values, units, limits and times.",
        "profile": ["vibration", "temperature", "current", "pressure", "limit", "threshold",
                    "speed fluctuation"],
    },
    "history": {
        "role": "History",
        "description": "You keep track of maintenance logs and specifications: replacements, "
                       "service dates and service intervals.",
        "profile": ["maintenance", "replaced", "interval", "service", "spindle bearing", "bearing",
                    "coolant pump", "belt", "lubrication", "calibration", "coupling",
                    # car plant
                    "die set", "electrode tip", "tip dressing", "transformer", "tcp", "burner",
                    "dehumidifier", "atomizer", "nutrunner", "conveyor chain", "battery pack",
                    "guide tape", "laser gauge", "spray nozzle"],
    },
    "diagnosis": {
        "role": "Diagnosis",
        "description": "You find the most likely root cause of a machine problem by combining "
                       "sensor anomalies with maintenance history, and recommend an action.",
        "profile": ["vibration", "overheating", "temperature", "noise", "current", "wear",
                    "misalignment", "imbalance", "spindle bearing", "bearing", "coolant pump",
                    "belt", "lubrication", "calibration", "overdue", "interval", "replaced",
                    # car plant
                    "tonnage", "weld nugget", "position error", "cure temperature", "paint defect",
                    "film build", "torque", "path deviation", "reject rate", "water leak"],
    },
    "report": {
        "role": "Report",
        "description": "You write the final structured maintenance report for the plant manager.",
        "profile": ["root cause", "action", "overdue"],
    },
    # ---- car plant agents (see docs/plant_agents.md for the real-plant sources) ----
    "supervisor": {
        "role": "Supervisor",
        "description": "You work in the plant control room and route every request to the right "
                       "specialist agents.",
        "profile": [],
    },
    "spc": {
        "role": "Quality engineering (SPC)",
        "description": "You trace defects found at end-of-line inspection back to the process step and "
                       "the machine that caused them, using the production logs of each lot.",
        "profile": ["weld nugget", "position error", "paint defect", "film build", "cure temperature",
                    "burrs", "torque", "reject rate", "lot", "bodies", "welded", "painted", "stamped",
                    "assembled"],
    },
    "traceability": {
        "role": "Traceability",
        "description": "You find which production lots and bodies a machine processed during a time "
                       "window, so they can be quarantined.",
        "profile": ["lot", "bodies", "welded", "painted", "stamped", "assembled", "between"],
    },
    "predictive": {
        "role": "Predictive maintenance",
        "description": "You follow slowly drifting machine measures over time and forecast when they "
                       "will reach their limit, so maintenance can be planned before a failure.",
        "profile": ["limit", "electrode tip", "wear", "pressure", "temperature", "battery",
                    "calibration", "stopping time"],
    },
}

PIPELINES = ("diagnosis", "quality", "traceability", "predictive")
# Which agents run, in order, for each pipeline the Supervisor can pick.
PIPELINE_AGENTS = {"diagnosis": ["diagnosis", "report"], "quality": ["spc", "diagnosis", "report"],
                   "traceability": ["traceability"], "predictive": ["predictive"]}
_ROUTE_RULES = [
    ("predictive", re.compile(r"\b(reach|predict|forecast|trend|estimate when)\b", re.I)),
    ("traceability", re.compile(r"\b(which lots|quarantin\w*|which bodies)\b", re.I)),
    ("quality", re.compile(r"\b(body\s+B\d+|lot\s+LOT|end-of-line)\b", re.I)),
]


def route_by_rules(text: str) -> str:
    """Keyword routing: the Supervisor's fallback when the model gives no clear answer."""
    for pipeline, pat in _ROUTE_RULES:
        if pat.search(text):
            return pipeline
    return "diagnosis"


def parse_route(text: str) -> str | None:
    """First pipeline name in a model answer, or None."""
    m = re.search(r"\b(" + "|".join(PIPELINES) + r")\b", (text or "").lower())
    return m.group(1) if m else None


def role_for(agent: str, zones: dict | None = None) -> dict:
    """Role of any agent: the four core roles, or a zone monitoring agent (car plant)."""
    if agent in ROLES:
        return ROLES[agent]
    z = (zones or {}).get(agent, {})
    name = z.get("name", agent.title())
    return {
        "role": f"{name} monitoring",
        "description": f"You monitor the {name} ({z.get('description', 'a production zone')}). You read its "
                       "machine sensor data and operator notes and report anomalies with exact values, "
                       "units, limits and times.",
        "profile": ROLES["sensor"]["profile"] + list(z.get("keywords", [])) + list(z.get("machines", [])),
    }


def task_kind(agent: str) -> str:
    """Which task template an agent uses: zone agents behave like the Sensor agent."""
    return agent if agent in ("history", "diagnosis", "report", "spc", "traceability", "predictive") else "sensor"


SYSTEM = (
    "You are the {role} agent in a factory maintenance team. {role_description}\n"
    "Use only the facts in MEMORY. Each fact starts with an ID like [M12].\n"
    "Cite the IDs of every fact you use, in square brackets.\n"
    "If a fact looks incomplete and you need its full original text, call the expand_memory tool."
)

AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "MEMORY:\n{context}\n\nTASK:\n{task}"),
    MessagesPlaceholder("scratch", optional=True),
])

# ---- communication-method variants (comm/): same roles and tasks, different delivery of memory ----
MCP_SYSTEM = (
    "You are the {role} agent in a factory maintenance team. {role_description}\n"
    "You do not see the team memory directly. It is served by an MCP server: call the search_memory "
    "tool with what you need to know. Facts come back with IDs like [M12].\n"
    "Use only facts returned by the tools and cite the IDs of every fact you use, in square brackets.\n"
    "If a fact looks incomplete, call expand_memory. If the task needs no team knowledge, answer directly."
)

MCP_PROMPT = ChatPromptTemplate.from_messages([
    ("system", MCP_SYSTEM),
    ("human", "{context}TASK:\n{task}"),
    MessagesPlaceholder("scratch", optional=True),
])

TOKEN_SYSTEM = (
    "You are the {role} agent in a factory maintenance team. {role_description}\n"
    "Use only the facts in MEMORY, coded as `[ID] <agent><turn> text`. Codes: {legend}.\n"
    "Cite the IDs of every fact you use, in square brackets.\n"
    "Answer tersely in the same coded style; keep all numbers, units and machine IDs.\n"
    "If a fact looks incomplete and you need its full original text, call the expand_memory tool."
)

TOKEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", TOKEN_SYSTEM),
    ("human", "MEMORY:\n{context}\n\nTASK:\n{task}"),
    MessagesPlaceholder("scratch", optional=True),
])

DIAGNOSIS_TASK = (
    "{question}\n"
    "Answer in two sentences: the most likely root cause for the machine, citing fact IDs, "
    "then the recommended action."
)

_PREFIX_NAMES = {"prs": "press", "rob": "welding robot", "pnt": "paint booth/oven", "asm": "assembly line",
                 "agv": "AGV", "qc": "quality rig"}
CAUSE_MENU = "; ".join(
    [f"cnc/vmc/lathe machine tools: {', '.join(CNC_CAUSES)}"]
    + [f"{p} ({_PREFIX_NAMES.get(p, p)}): {', '.join(cs)}" for p, cs in CAUSES_BY_PREFIX.items()])

REPORT_TASK = (
    "Question: {question}\n"
    "Write the final report as JSON with fields: machine (e.g. 'cnc-3'), root_cause (one of the causes for "
    "that machine type, or none; " + CAUSE_MENU + "), action, evidence (list of fact IDs you relied on)."
)

SPC_TASK = (
    "{question}\n"
    "Trace the defect upstream: decide which process step (press, body-shop welding, paint, final assembly) "
    "makes this kind of defect, then find in the production logs which machine of that step processed "
    "this body's lot. Answer in one sentence naming the machine ID, citing fact IDs."
)

TRACE_TASK = (
    "{question}\n"
    "Use the production logs of this machine. List every lot it processed in a log window that overlaps "
    "the fault window, with the body range, citing fact IDs. Start the answer with 'Affected lots:'."
)

PREDICT_TASK = (
    "{question}\n"
    "Use every reading of this measure for this machine (time and value), fit a straight-line trend and "
    "extrapolate it to the limit. Answer 'Prediction: reaches the limit at about HH:MM' or "
    "'Prediction: does not reach the limit before the shift ends', citing fact IDs."
)

SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are the Supervisor agent in the control room of a car plant. Route each request to "
               "exactly one pipeline:\n"
               "- diagnosis: a named machine has a problem; find its root cause.\n"
               "- quality: a defect was found on a body or lot at inspection; find which upstream machine "
               "caused it.\n"
               "- traceability: list the lots or bodies a machine processed during a time window.\n"
               "- predictive: forecast whether or when a drifting measure reaches its limit.\n"
               "Reply with only the pipeline name."),
    ("human", "ROUTE THIS REQUEST:\n{text}"),
])

SENSOR_TASK = "New input from the shop floor:\n{text}\nReport it concisely, keeping all values, units and times."
HISTORY_TASK = "New maintenance/spec record:\n{text}\nRecord the key facts concisely, keeping all numbers."

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You maintain a running summary of a factory maintenance team's conversation. "
               "Keep every machine ID, number, unit, limit and maintenance fact. Be concise."),
    ("human", "SUMMARISE\nCURRENT SUMMARY:\n{summary}\n\nNEW MESSAGES:\n{messages}\n\n"
              "Write the updated summary."),
])
