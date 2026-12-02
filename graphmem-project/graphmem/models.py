"""Shared dataclasses (plan §7, §9.3)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field


@dataclass
class ReadResult:
    memory_ids: list[str] = field(default_factory=list)
    context_text: str = ""
    tokens_used: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    seeds_used: dict[str, float] = field(default_factory=dict)
    fallback: str | None = None          # None | "vector" | "empty"
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ReadResult":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class AgentProfile:
    name: str
    role: str
    profile: dict[str, float] = field(default_factory=dict)   # canonical keyword -> weight
    inbox: list[str] = field(default_factory=list)


# Machine-tool faults (CNC machining; also the default for unknown machine types).
CNC_CAUSES = [
    "bearing_wear", "misalignment", "imbalance", "coolant_failure", "overload",
    "lubrication_failure", "sensor_fault", "belt_wear",
]

# Car plant: each machine type has its own fault catalogue (machine-ID prefix -> causes).
CAUSES_BY_PREFIX = {
    "prs": ["die_misalignment", "material_overload", "press_lube_failure"],      # stamping presses
    "rob": ["weld_tip_wear", "weld_current_drift", "tcp_offset"],                # welding robots
    "pnt": ["oven_burner_fault", "booth_humidity", "atomizer_clog"],             # paint booths / ovens
    "asm": ["torque_tool_drift", "conveyor_chain_wear"],                         # assembly line
    "agv": ["agv_battery_wear", "agv_guidance_fault"],                           # automated guided vehicles
    "qc":  ["gauge_drift", "leak_rig_fault"],                                    # end-of-line quality
}

ROOT_CAUSES = CNC_CAUSES + [c for cs in CAUSES_BY_PREFIX.values() for c in cs] + ["none"]


ACTIONS = {
    "bearing_wear": "replace spindle bearing",
    "misalignment": "realign motor coupling",
    "imbalance": "rebalance and re-mount fixture",
    "coolant_failure": "repair coolant pump",
    "overload": "reduce cutting load",
    "lubrication_failure": "refill and repair lubrication unit",
    "sensor_fault": "recalibrate vibration sensor",
    "belt_wear": "replace drive belt",
    # press shop
    "die_misalignment": "realign and re-shim the die",
    "material_overload": "adjust shut height and tonnage for the new coil material",
    "press_lube_failure": "repair the press central lubrication pump",
    # body shop
    "weld_tip_wear": "dress or replace the electrode tips",
    "weld_current_drift": "recalibrate the weld controller current",
    "tcp_offset": "re-teach the robot TCP calibration",
    # paint shop
    "oven_burner_fault": "service the curing oven gas burner",
    "booth_humidity": "repair the booth air-supply dehumidifier",
    "atomizer_clog": "clean or replace the bell atomizer cup",
    # final assembly
    "torque_tool_drift": "recalibrate the nutrunner torque tool",
    "conveyor_chain_wear": "replace the conveyor drive chain",
    "agv_battery_wear": "replace the AGV battery pack",
    "agv_guidance_fault": "repair the AGV guide tape and re-map the route",
    # quality
    "gauge_drift": "re-master and recalibrate the laser gauge",
    "leak_rig_fault": "repair the leak-test spray nozzles",
    "none": "no action needed",
}


def causes_for(machine: str) -> list[str]:
    """Possible root causes for a machine, from its ID prefix (e.g. 'rob-11' -> welding faults)."""
    prefix = str(machine or "").split("-")[0].lower()
    return CAUSES_BY_PREFIX.get(prefix, CNC_CAUSES)


_MACHINE_RE = re.compile(r"\b([a-z]{2,6})[\s\-_]?(\d{1,4})\b", re.I)


def normalize_machine(s) -> str:
    """'CNC-3', 'CNC 3', 'cnc3', 'Machine CNC_3' -> 'cnc-3' (same form as the answer key)."""
    text = str(s or "").strip()
    m = _MACHINE_RE.search(text)
    return f"{m.group(1).lower()}-{int(m.group(2))}" if m else text.lower()


def format_memory_line(mid: str, agent: str, turn: int, text: str) -> str:
    """One context line, as in plan §9.3."""
    text = " ".join(str(text).split())
    return f"[{mid} | {agent} | t={turn}] {text}"
