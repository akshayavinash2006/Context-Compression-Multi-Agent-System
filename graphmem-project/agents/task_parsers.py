"""Read the answers of the Quality/SPC, Traceability and Predictive agents into structured fields.

The three agents answer in plain text (any chat model can do that); these parsers pull out
what the metrics compare with the gold answer.
"""
from __future__ import annotations

import re

LOT_RE = re.compile(r"\bLOT[\s\-]?(\d{1,5})\b", re.I)
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
MACHINE_RE = re.compile(r"\b(cnc|vmc|lathe|prs|rob|pnt|asm|agv|qc)[\s\-]?(\d{1,4})\b(?![.:]\d)", re.I)
NEGATIVE = re.compile(r"\b(does not|doesn't|will not|won't|not reach|no breach|never|stays below|"
                      r"stays above|remains? (below|within)|not before)\b", re.I)


def parse_lots(text: str) -> list[str]:
    return sorted({f"LOT-{int(m.group(1))}" for m in LOT_RE.finditer(text or "")})


def parse_machine(text: str) -> str:
    m = MACHINE_RE.search(text or "")
    return f"{m.group(1).lower()}-{int(m.group(2))}" if m else ""


def task_correct(agent: str, parsed: dict, gold: dict, eta_tolerance_min: float = 30) -> bool:
    """Is a Quality/SPC, Traceability or Predictive answer right? (predictive: time within 30 min)"""
    if agent == "spc":
        return parsed.get("machine") == gold.get("source_machine")
    if agent == "traceability":
        return set(parsed.get("lots", [])) == set(gold.get("lots", []))
    if agent == "predictive":
        if parsed.get("will_breach") != gold.get("will_breach"):
            return False
        return not gold.get("will_breach") or (
            parsed.get("eta_min") is not None and abs(parsed["eta_min"] - gold["eta_min"]) <= eta_tolerance_min)
    return False


def parse_prediction(text: str) -> dict:
    """{'will_breach': bool, 'eta_min': minutes since midnight or None}."""
    text = text or ""
    body = text.split("Prediction:", 1)[1] if "Prediction:" in text else text
    if NEGATIVE.search(body.split(".")[0]):
        return {"will_breach": False, "eta_min": None}
    times = [int(h) * 60 + int(m) for h, m in TIME_RE.findall(body)]
    eta = times[0] if times else None
    return {"will_breach": eta is not None, "eta_min": eta}
