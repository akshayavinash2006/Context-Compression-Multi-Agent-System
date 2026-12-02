"""Car-plant tasks for the Quality/SPC, Traceability and Predictive Maintenance agents.

Adds to a generated plant scenario (data.automotive.generate_plant):

* a shift clock (06:00-14:00): every event gets a time that follows the event order, and the
  times written in shop-floor messages are rewritten to match it;
* production logs: every 2 hours each body-line machine (press, body, paint, assembly) logs the
  production lots it processed ("ROB-11 welded lot LOT-208 (bodies B1240 to B1299) between 08:00
  and 10:00"). Lot-level traceability is the minimum IATF 16949 (8.5.2.1) asks of car plants;
* quality tasks: some faults are no longer seen on the machine itself but at end-of-line
  inspection on a body (as at Audi Neckarsulm or BMW AIQX). The Quality/SPC agent has to trace
  the body's lot back to the machine that processed it, then Diagnosis finds the root cause;
* a traceability task: which lots did a faulty machine process during the fault window?
* a predictive-maintenance task: a machine logs a slowly drifting measure; will it reach its
  limit before the end of the shift, and when?

Every task question carries a gold answer (`gold["task"]` names the task).
"""
from __future__ import annotations

import random
import re

from data.plant_faults import PLANT_CAUSES, plant_values, prefix

SHIFT_START, SHIFT_LEN = 6 * 60, 8 * 60          # minutes; one shift 06:00-14:00
SHIFT_END = SHIFT_START + SHIFT_LEN
N_WINDOWS = 4                                     # production logs every 2 hours
LOTS_PER_WINDOW, BODIES_PER_LOT = 2, 60           # 60 jobs per hour

# Body-line stages: which machines process car bodies, and how their logs read.
STAGES = {"prs": "stamped panels for", "rob": "welded", "pnt": "painted", "asm": "assembled"}
STAGE_NAMES = {"prs": "press (stamping)", "rob": "body shop (welding)", "pnt": "paint shop",
               "asm": "final assembly"}

# Defects found at end-of-line inspection, per fault symptom: what QC sees on the body.
QC_DEFECTS = {
    "weld": {"check": "End-of-line teardown at {time}: body {B} (lot {L}) weld nugget {nug} mm, below the "
                      "{nuglim} mm minimum.",
             "question": "Body {B} (lot {L}) failed the weld nugget teardown at end-of-line. Which machine "
                         "caused it, what is the root cause, and what should we do?"},
    "position": {"check": "End-of-line vision check at {time}: body {B} (lot {L}) has weld seams {pe} mm off "
                          "position, beyond the {pelim} mm tolerance.",
                 "question": "Body {B} (lot {L}) has weld seams off position at end-of-line. Which machine "
                             "caused it, what is the root cause, and what should we do?"},
    "cure": {"check": "End-of-line paint audit at {time}: body {B} (lot {L}) has soft clear coat that failed "
                      "the cure hardness check.",
             "question": "Body {B} (lot {L}) failed the paint cure hardness check at end-of-line. Which "
                         "machine caused it, what is the root cause, and what should we do?"},
    "finish": {"check": "End-of-line paint audit at {time}: body {B} (lot {L}) shows paint defects on the "
                        "roof and bonnet.",
               "question": "Body {B} (lot {L}) failed the paint audit with paint defects at end-of-line. "
                           "Which machine caused it, what is the root cause, and what should we do?"},
    "tonnage": {"check": "End-of-line audit at {time}: body {B} (lot {L}) has burrs and a split on the door "
                         "outer panel.",
                "question": "Body {B} (lot {L}) has burrs and a split door panel at end-of-line. Which "
                            "machine caused it, what is the root cause, and what should we do?"},
    "torque": {"check": "End-of-line torque audit at {time}: body {B} (lot {L}) wheel nuts at {nm} Nm, "
                        "outside the {nmspec} ± {nmtol} Nm spec.",
               "question": "Body {B} (lot {L}) failed the wheel-nut torque audit at end-of-line. Which "
                           "machine caused it, what is the root cause, and what should we do?"},
}

# Slowly drifting measures for predictive maintenance, per machine type:
# (name, unit, limit, direction +1 rising / -1 falling, start range, decimals)
TRENDS = {
    "prs": ("clutch-brake stopping time", " ms", 250, +1, (170, 200), 0),
    "rob": ("electrode cap wear", "%", 80, +1, (30, 50), 0),
    "pnt": ("booth filter pressure drop", " Pa", 250, +1, (120, 160), 0),
    "asm": ("conveyor gearbox oil temperature", " °C", 80, +1, (52, 60), 0),
    "agv": ("battery state of health", "%", 70, -1, (88, 94), 0),
    "qc":  ("vision camera calibration error", " px", 2.0, +1, (0.6, 1.0), 2),
}

TIME_RE = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)\b")


def clock(f: float, step: int = 5) -> str:
    """Shift time for a position f in [0, 1] of the scenario, rounded to `step` minutes."""
    m = SHIFT_START + round(f * SHIFT_LEN / step) * step
    m = min(max(m, SHIFT_START), SHIFT_END)
    return f"{m // 60:02d}:{m % 60:02d}"


def minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def hhmm(m: float) -> str:
    m = int(round(m))
    return f"{m // 60:02d}:{m % 60:02d}"


def surface(machine: str, rng: random.Random) -> str:
    p, n = machine.split("-")
    return rng.choices([f"{p.upper()}-{n}", f"{p.upper()} {n}"], weights=[6, 1])[0]


def add_plant_tasks(s: dict, rng: random.Random, zone_of: dict[str, str]) -> dict:
    """Adds the shift clock, production logs and the three new task types to a plant scenario."""
    orig = s["events"]
    n = len(orig)
    items = [{"f": (i + 0.5) / n, "ev": e} for i, e in enumerate(orig)]
    by_id = {e["id"]: it for e, it in zip(orig, items)}

    # ---- 1. shift clock: rewrite message times so they follow the event order ----
    time_of: dict[str, str] = {}
    for it in items:
        e = it["ev"]
        if e["type"] == "question" or not TIME_RE.search(e["text"]):
            continue
        t = time_of.get(e.get("duplicate_of") or "", clock(it["f"]))   # a duplicate keeps the original time
        time_of[e["id"]] = t
        e["text"] = TIME_RE.sub(t, e["text"])

    new: list[dict] = []
    counter = [0]

    def add(f: float, ev: dict) -> dict:
        counter[0] += 1
        ev = {"id": f"N{counter[0]:03d}", "turn": 0, **ev}
        it = {"f": f, "ev": ev}
        new.append(it)
        by_id[ev["id"]] = it
        return ev

    # ---- 2. production logs (lots per 2-hour window, per body-line machine) ----
    machines = s["machines"]
    lot0, body0 = rng.randint(100, 800), rng.randrange(1000, 6000, 10)
    lots = {}                                                   # lot id -> (first body, last body, window)
    for w in range(N_WINDOWS):
        for j in range(LOTS_PER_WINDOW):
            k = w * LOTS_PER_WINDOW + j
            lots[f"LOT-{lot0 + k}"] = (body0 + k * BODIES_PER_LOT, body0 + (k + 1) * BODIES_PER_LOT - 1, w)
    window_lots = {w: [l for l, v in lots.items() if v[2] == w] for w in range(N_WINDOWS)}
    prodlog: dict[tuple[str, int], dict] = {}                   # (machine, window) -> {"ev", "lots"}
    for p, verb in STAGES.items():
        group = sorted(m for m in machines if prefix(m) == p)
        if not group:
            continue
        for w in range(N_WINDOWS - 1):                         # the end-of-shift log comes after every task
            wl = list(window_lots[w])
            if len(group) > 1:
                rng.shuffle(wl)
            share = {m: (wl if len(group) == 1 else wl[i::len(group)]) for i, m in enumerate(group)}
            t0, t1 = clock(w / N_WINDOWS), clock((w + 1) / N_WINDOWS)
            for m, ls in share.items():
                if not ls:
                    continue
                ls = sorted(ls)
                lo, hi = min(lots[l][0] for l in ls), max(lots[l][1] for l in ls)
                lot_txt = f"lot {ls[0]}" if len(ls) == 1 else "lots " + " and ".join(ls)
                text = f"{surface(m, rng)} {verb} {lot_txt} (bodies B{lo} to B{hi}) between {t0} and {t1}."
                ev = add((w + 1) / N_WINDOWS - 0.002, {
                    "type": "production_log", "source_agent": zone_of.get(m, "sensor"), "text": text,
                    "entities": [m] + [l.lower() for l in ls], "needed_by": ["spc", "traceability"]})
                prodlog[(m, w)] = {"ev": ev, "lots": ls}

    # ---- 3. quality tasks: a fault is first seen at end-of-line, on a body ----
    def cause_symptom(q):
        return PLANT_CAUSES.get(q["gold"]["root_cause"], {}).get("symptom")

    cands = [it for it in items if it["ev"]["type"] == "question" and it["ev"]["gold"]["root_cause"] != "none"
             and prefix(it["ev"]["gold"]["machine"]) in STAGES and cause_symptom(it["ev"]) in QC_DEFECTS]
    drop: set[str] = set()
    for qit in rng.sample(cands, min(2, len(cands))):
        q = qit["ev"]
        g, machine, sym = q["gold"], q["gold"]["machine"], cause_symptom(q)
        sensor = by_id[g["supporting_events"][0]]
        w_max = max((w for w in range(N_WINDOWS) if (w + 1) / N_WINDOWS < qit["f"]), default=-1)
        w = min(w_max, int(sensor["f"] * N_WINDOWS))
        if w < 0 or (machine, w) not in prodlog:
            continue
        log = prodlog[(machine, w)]
        lot = rng.choice(log["lots"])
        body = f"B{rng.randint(lots[lot][0], lots[lot][1])}"
        vals = {**plant_values(rng), "time": clock(sensor["f"])}
        se = sensor["ev"]
        se.update(type="quality_check", source_agent="quality", entities=[lot.lower()],
                  needed_by=["spc", "diagnosis"],
                  text=QC_DEFECTS[sym]["check"].format(B=body, L=lot, **vals))
        se.pop("role", None)
        drop |= {e["id"] for e in orig if e.get("duplicate_of") == se["id"]}   # they would name the machine
        q["text"] = QC_DEFECTS[sym]["question"].format(B=body, L=lot)
        g.update(task="quality", body=body, lot=lot, source_machine=machine,
                 supporting_events=[se["id"], log["ev"]["id"]] + g["supporting_events"][1:])
        q["hops"] = len(g["supporting_events"])

    # ---- 4. traceability task: which lots did a machine process while it was faulty? ----
    faulty = [it["ev"]["gold"]["machine"] for it in items if it["ev"]["type"] == "question"
              and it["ev"]["gold"]["root_cause"] != "none"]
    line_machines = sorted({m for m, _ in prodlog})
    pool = [m for m in faulty if m in line_machines] or line_machines
    if pool:
        m = rng.choice(pool)
        w1 = rng.randint(0, N_WINDOWS - 2)
        w0 = max(0, w1 - rng.randint(0, 1))
        logs = [prodlog[(m, w)] for w in range(w0, w1 + 1) if (m, w) in prodlog]
        t0, t1 = clock(w0 / N_WINDOWS), clock((w1 + 1) / N_WINDOWS)
        affected = sorted({l for lg in logs for l in lg["lots"]})
        add((w1 + 1) / N_WINDOWS + rng.uniform(0.02, 0.08), {
            "type": "question", "source_agent": "user",
            "text": f"{surface(m, rng)} was running out of spec from {t0} until it was repaired at {t1}. "
                    "Which lots and bodies did it process in that time? List them so they can be quarantined.",
            "gold": {"task": "traceability", "machine": m, "window": [t0, t1], "lots": affected,
                     "bodies": [[lots[l][0], lots[l][1]] for l in affected],
                     "supporting_events": [lg["ev"]["id"] for lg in logs]},
            "hops": len(logs)})

    # ---- 5. predictive-maintenance task: will a drifting measure reach its limit this shift? ----
    trend_pool = [m for m in machines if prefix(m) in TRENDS]
    for k, m in enumerate(rng.sample(trend_pool, min(2, len(trend_pool)))):
        name, unit, lim, sign, (lo, hi), dec = TRENDS[prefix(m)]
        breach = (k == 0) if len(trend_pool) > 1 else rng.random() < 0.6
        n_read = rng.randint(4, 5)
        fs = sorted(0.05 + i * 0.55 / (n_read - 1) + rng.uniform(-0.02, 0.02) for i in range(n_read))
        tq_f = fs[-1] + rng.uniform(0.03, 0.08)
        ts = [minutes(clock(f)) for f in fs]
        tq = minutes(clock(tq_f))
        v0 = rng.uniform(lo, hi) if dec else rng.randint(lo, hi)
        eta = rng.uniform(tq + 40, SHIFT_END - 15) if breach else SHIFT_END + rng.uniform(90, 300)
        rate = sign * (lim - v0) / (eta - ts[0])                         # units per minute (> 0)
        noise = abs(lim - v0) * 0.015
        vs = [round(v0 + sign * rate * (t - ts[0]) + rng.uniform(-noise, noise), dec) for t in ts]
        if not dec:
            vs = [int(v) for v in vs]
        gold_eta = fit_eta(ts, vs, lim)
        reading_evs = []
        for f, t, v in zip(fs, ts, vs):
            reading_evs.append(add(f, {
                "type": "trend_reading", "source_agent": zone_of.get(m, "sensor"),
                "text": f"{surface(m, rng)} {name} {v}{unit} at {hhmm(t)}; the limit is {lim}{unit}.",
                "entities": [m], "needed_by": ["predictive"]}))
        will = gold_eta is not None and gold_eta <= SHIFT_END
        add(tq_f, {
            "type": "question", "source_agent": "user",
            "text": f"Based on the readings so far, will {surface(m, rng)} {name} reach its {lim}{unit} limit "
                    f"before the shift ends at {hhmm(SHIFT_END)}? If yes, estimate when, so maintenance can "
                    "be planned.",
            "gold": {"task": "predictive", "machine": m, "measure": name, "limit": lim, "will_breach": will,
                     "eta": hhmm(gold_eta) if will else None,
                     "eta_min": round(gold_eta, 1) if gold_eta is not None else None,
                     "asked_at": hhmm(tq), "supporting_events": [e["id"] for e in reading_evs]},
            "hops": len(reading_evs)})

    # ---- 6. merge, order by time, renumber ----
    for it in items:
        e = it["ev"]
        if e["type"] == "question":
            e["gold"].setdefault("task", "diagnosis")
    allit = [it for it in items if it["ev"]["id"] not in drop] + new
    allit.sort(key=lambda it: it["f"])
    remap = {it["ev"]["id"]: f"E{i:03d}" for i, it in enumerate(allit, start=1)}
    events = []
    for i, it in enumerate(allit, start=1):
        e = it["ev"]
        e["id"], e["turn"] = remap[e["id"]], i
        if e["type"] == "question":
            g = e["gold"]
            g["supporting_events"] = [remap[x] for x in g.get("supporting_events", []) if x in remap]
        else:
            e.setdefault("entities", [])
            e.setdefault("needed_by", [])
            for ref in ("duplicate_of", "corrects"):
                e[ref] = remap.get(e.get(ref)) if e.get(ref) else None
        events.append(e)
    s["events"] = events
    inj = s.get("injected_error")
    if inj:
        inj["event_id"] = remap.get(inj["event_id"], inj["event_id"])
    s["shift"] = {"start": hhmm(SHIFT_START), "end": hhmm(SHIFT_END)}
    s["lots"] = {l: {"bodies": [a, b], "window": [clock(w / N_WINDOWS), clock((w + 1) / N_WINDOWS)]}
                 for l, (a, b, w) in lots.items()}
    return s


def fit_eta(ts: list[float], vs: list[float], limit: float) -> float | None:
    """Least-squares line through (time, value); minute at which it reaches `limit` (None: never)."""
    n = len(ts)
    if n < 2:
        return None
    mt, mv = sum(ts) / n, sum(vs) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    if not sxx:
        return None
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / sxx
    if abs(slope) < 1e-9:
        return None
    eta = mt + (limit - mv) / slope
    return eta if eta >= ts[-1] else None
