"""Car plant fault library: zone-specific faults, questions, distractors, fillers and specs.

Used by data.simulator.generate(plant=True). Each machine only gets faults from its own
type's catalogue (graphmem.models.CAUSES_BY_PREFIX), e.g. a welding robot gets weld-tip
wear, never a spindle bearing. Each cause carries its own "duplicate" text (a second
report of the sensor fact).
"""
from __future__ import annotations

import random

PLANT_CAUSES = {
    # ---------- Press shop (stamping presses) ----------
    "die_misalignment": {
        "symptom": "tonnage",
        "sensor": ["{M} left/right tonnage imbalance reached {ti}% at {time}, above the {tilim}% limit.",
                   "Hey team, {M} tonnage imbalance is {ti}% between left and right at {time}, above the "
                   "{tilim}% limit."],
        "history": ["{M} die set was changed {d} days ago and the die was not re-shimmed.",
                    "Die change record: {M} die swapped {d} days ago; shim check was skipped."],
        "extra": ["Operator sees burrs along one edge of the door panels coming off {M}."],
        "duplicate": "Second report on {M}: tonnage imbalance measured {ti}% at {time}, over the {tilim}% limit.",
    },
    "material_overload": {
        "symptom": "tonnage",
        "sensor": ["{M} peak tonnage {kn} kN at {time}, above the rated {knr} kN.",
                   "{M} is hitting {kn} kN peak tonnage at {time}, above the rated {knr} kN."],
        "history": ["Production plan: {M} switched to high-strength steel coil {coil} for the B-pillar job.",
                    "Material log: {M} now running thicker high-strength steel coil {coil} for B-pillars."],
        "extra": ["Operator says {M} slows down near bottom dead centre on every stroke."],
        "duplicate": "Second report on {M}: peak tonnage measured {kn} kN at {time}, over the rated {knr} kN.",
    },
    "press_lube_failure": {
        "symptom": "temperature",
        "sensor": ["{M} slide gib temperature {t} °C at {time}, above the {tlim} °C limit.",
                   "{M} slide gibs are at {t} °C at {time}, above the {tlim} °C limit and rising."],
        "history": ["{M} central lubrication pump reported low grease pressure; last refill {d} days ago.",
                    "Maintenance log: grease pressure low on the {M} lubrication pump, refilled {d} days ago."],
        "extra": ["Operator hears a squeal from the {M} slide on the down stroke."],
        "duplicate": "Second report on {M}: slide gib temperature measured {t} °C at {time}, over the "
                     "{tlim} °C limit.",
    },
    # ---------- Body shop (spot-welding robots) ----------
    "weld_tip_wear": {
        "symptom": "weld",
        "sensor": ["{M} weld nugget check failed at {time}: nugget diameter {nug} mm, below the {nuglim} mm minimum.",
                   "Teardown test at {time}: {M} weld nuggets are {nug} mm, below the {nuglim} mm minimum."],
        "history": ["{M} electrode tips were last dressed {tw} welds ago; the dressing interval is {twiv} welds.",
                    "Maintenance log: tip dressing on {M} done {tw} welds ago, interval {twiv} welds."],
        "extra": ["Operator sees mushroomed electrode caps and extra spatter on {M}."],
        "duplicate": "Second report on {M}: nugget diameter measured {nug} mm at {time}, under the "
                     "{nuglim} mm minimum.",
    },
    "weld_current_drift": {
        "symptom": "weld",
        "sensor": ["{M} weld nugget check failed at {time}: nugget diameter {nug} mm, below the {nuglim} mm minimum.",
                   "{M} weld nuggets measured {nug} mm at {time}, below the {nuglim} mm minimum."],
        "history": ["{M} weld controller secondary current drifted to {ka} kA against the {kaset} kA setpoint "
                    "after the transformer swap {d} days ago.",
                    "Maintenance log: {M} transformer replaced {d} days ago; secondary current now {ka} kA vs "
                    "{kaset} kA setpoint."],
        "extra": ["Quality notes cold welds on the roof rail from {M}."],
        "duplicate": "Second report on {M}: nugget diameter measured {nug} mm at {time}, under the "
                     "{nuglim} mm minimum.",
    },
    "tcp_offset": {
        "symptom": "position",
        "sensor": ["{M} seam position error {pe} mm at {time}, above the {pelim} mm tolerance.",
                   "Vision check: {M} seam position error is {pe} mm at {time}, above the {pelim} mm tolerance."],
        "history": ["{M} welding gun collided with a fixture {d} days ago; TCP calibration was not repeated.",
                    "Incident log: {M} gun crash {d} days ago, robot TCP not re-taught afterwards."],
        "extra": ["Operator sees {M} weld spots creeping toward the flange edge."],
        "duplicate": "Second report on {M}: seam position error measured {pe} mm at {time}, over the "
                     "{pelim} mm tolerance.",
    },
    # ---------- Paint shop (booths and curing ovens) ----------
    "oven_burner_fault": {
        "symptom": "cure",
        "sensor": ["{M} curing oven zone 3 temperature {ot} °C at {time}, below the {otmin} °C cure minimum.",
                   "{M} oven zone 3 is at {ot} °C at {time}, below the {otmin} °C cure minimum."],
        "history": ["{M} oven gas burner tripped on flame failure {fa} times this week; burner service is overdue.",
                    "Maintenance log: {M} burner flame-failure trips {fa} times this week, service overdue."],
        "extra": ["Quality finds soft, under-cured clear coat on bodies from {M}."],
        "duplicate": "Second report on {M}: oven zone 3 measured {ot} °C at {time}, under the "
                     "{otmin} °C cure minimum.",
    },
    "booth_humidity": {
        "symptom": "finish",
        "sensor": ["{M} paint defect rate {dr}% at {time}, above the {drlim}% limit (orange peel, solvent pop).",
                   "Hey team, {M} paint defect rate is {dr}% at {time}, above the {drlim}% limit, mostly "
                   "orange peel."],
        "history": ["{M} air-supply dehumidifier has been offline for {d} days; booth humidity is {rh}%.",
                    "Facilities log: dehumidifier on the {M} air supply down {d} days, booth at {rh}% humidity."],
        "extra": ["Operator notes the {M} booth feels damp and the windows are fogging."],
        "duplicate": "Second report on {M}: paint defect rate measured {dr}% at {time}, over the {drlim}% limit.",
    },
    "atomizer_clog": {
        "symptom": "finish",
        "sensor": ["{M} film build {fb} µm at {time}, below the {fbmin} µm minimum; paint defect rate above limit.",
                   "{M} film build is {fb} µm at {time}, below the {fbmin} µm minimum, paint defects above limit."],
        "history": ["{M} bell atomizer cup cleaning was skipped for {sh} shifts.",
                    "Maintenance log: bell cup on the {M} atomizer not cleaned for {sh} shifts."],
        "extra": ["Operator sees an uneven spray pattern from the {M} bell."],
        "duplicate": "Second report on {M}: film build measured {fb} µm at {time}, under the {fbmin} µm minimum.",
    },
    # ---------- Final assembly (line and AGVs) ----------
    "torque_tool_drift": {
        "symptom": "torque",
        "sensor": ["{M} wheel-nut torque audit at {time}: {nm} Nm against the {nmspec} Nm spec, outside the "
                   "±{nmtol} Nm tolerance.",
                   "Torque audit on {M} at {time} read {nm} Nm, outside the {nmspec} ± {nmtol} Nm spec."],
        "history": ["{M} DC nutrunner calibration expired {d} days ago.",
                    "Tool crib record: nutrunner on {M} out of calibration for {d} days."],
        "extra": ["Operator says the {M} nutrunner clicks off earlier than usual."],
        "duplicate": "Second report on {M}: torque audit measured {nm} Nm at {time}, outside the {nmspec} Nm spec.",
    },
    "conveyor_chain_wear": {
        "symptom": "stoppage",
        "sensor": ["{M} line conveyor stopped {st} times on chain-slack alarms by {time}.",
                   "Andon: {M} conveyor stopped {st} times on chain-slack alarms by {time}."],
        "history": ["{M} conveyor chain elongation measured at {el}%, above the {ellim}% wear limit.",
                    "Inspection: {M} drive chain elongation {el}%, above the {ellim}% wear limit."],
        "extra": ["Operator hears the {M} chain jumping on the drive sprocket."],
        "duplicate": "Second report on {M}: conveyor stopped {st} times on chain-slack alarms by {time}.",
    },
    "agv_battery_wear": {
        "symptom": "agv_stop",
        "sensor": ["{M} stopped mid-route at {time} with battery charge at {soc}%, below the {soclim}% minimum.",
                   "{M} stopped mid-route at {time}; battery charge {soc}%, below the {soclim}% minimum."],
        "history": ["{M} battery pack has done {cyc} charge cycles; rated life is {cyclim} cycles.",
                    "Fleet log: {M} battery pack at {cyc} charge cycles against a rated life of {cyclim}."],
        "extra": ["Line side reports {M} parts deliveries arriving late to the door line."],
        "duplicate": "Second report on {M}: stopped mid-route at {time}, battery charge {soc}%.",
    },
    "agv_guidance_fault": {
        "symptom": "path",
        "sensor": ["{M} path deviation {pd} mm at {time}, above the {pdlim} mm limit; vehicle went into safe stop.",
                   "{M} path deviation reached {pd} mm at {time}, above the {pdlim} mm limit, safe stop triggered."],
        "history": ["Floor guide tape for {M} was damaged near station {stn} {d} days ago by a forklift.",
                    "Facilities log: {M} magnetic guide tape torn near station {stn} {d} days ago."],
        "extra": ["Operator sees {M} wobbling as it passes station {stn}."],
        "duplicate": "Second report on {M}: path deviation measured {pd} mm at {time}, over the {pdlim} mm limit.",
    },
    # ---------- Quality (end-of-line inspection) ----------
    "gauge_drift": {
        "symptom": "gauge",
        "sensor": ["{M} gap-and-flush reject rate {rr}% at {time}, above the {rrlim}% limit; rework finds "
                   "the panels in spec.",
                   "{M} gap-and-flush reject rate is {rr}% of bodies at {time}, above the {rrlim}% limit."],
        "history": ["{M} laser gauge master-part check is {d} days overdue; last check showed a {go} mm offset.",
                    "Metrology log: {M} laser gauge master-part check overdue {d} days, {go} mm offset."],
        "extra": ["Manual re-measure of bodies rejected by {M} shows the gaps are actually in tolerance."],
        "duplicate": "Second report on {M}: gap-and-flush reject rate measured {rr}% at {time}, over the "
                     "{rrlim}% limit.",
    },
    "leak_rig_fault": {
        "symptom": "leak",
        "sensor": ["{M} water-leak test failed {lf} cars in a row by {time}.",
                   "{M} water-leak test failed {lf} consecutive cars by {time}."],
        "history": ["{M} leak-test spray nozzle pressure is {lp} bar against the {lps} bar setpoint after the "
                    "filter change.",
                    "Maintenance log: {M} spray nozzles at {lp} bar vs {lps} bar setpoint since the filter change."],
        "extra": ["Teardown of the failed cars from {M} finds no water inside the cabin."],
        "duplicate": "Second report on {M}: water-leak test failed {lf} cars by {time}.",
    },
}

PLANT_QUESTIONS = {
    "tonnage": ["Why is {M} showing abnormal tonnage and what should we do?",
                "What is causing the tonnage problem on {M}?"],
    "weld": ["Why are welds from {M} failing the nugget check and what should we do?",
             "What is causing the weak welds on {M}?"],
    "position": ["Why are the {M} weld seams off position and what should we do?"],
    "cure": ["Why is the {M} oven not reaching cure temperature and what should we do?"],
    "finish": ["Why is the paint finish from {M} defective and what should we do?",
               "What is causing the paint defects on {M}?"],
    "torque": ["Why are {M} torque audits failing and what should we do?"],
    "stoppage": ["Why does the {M} conveyor keep stopping and what should we do?"],
    "agv_stop": ["Why did {M} stop mid-route and what should we do?"],
    "path": ["Why is {M} drifting off its path and what should we do?"],
    "gauge": ["Why is {M} rejecting so many bodies and what should we do?"],
    "leak": ["Why is {M} failing cars on the water-leak test and what should we do?"],
}

# Healthy-machine facts that share words with real faults, per machine-ID prefix.
PLANT_DISTRACTORS = {
    "prs": [("sensor_reading", "sensor", "{M} tonnage imbalance {ti2}% at {time}, within the {tilim}% limit."),
            ("maintenance", "history", "{M} central lubrication pump grease pressure normal after the weekly check."),
            ("maintenance", "history", "{M} die set inspected {d} days ago, shims normal.")],
    "rob": [("sensor_reading", "sensor", "{M} weld nugget diameter {nug2} mm at {time}, within spec."),
            ("maintenance", "history", "{M} electrode tips dressed {tw2} welds ago, within the interval, normal."),
            ("sensor_reading", "sensor", "{M} seam position error {pe2} mm at {time}, within tolerance.")],
    "pnt": [("sensor_reading", "sensor", "{M} oven zone 3 temperature {ot2} °C at {time}, normal."),
            ("sensor_reading", "sensor", "{M} paint defect rate {dr2}% at {time}, within the {drlim}% limit."),
            ("maintenance", "history", "{M} bell atomizer cup cleaned this shift, condition normal.")],
    "asm": [("sensor_reading", "sensor", "{M} wheel-nut torque audit {nmspec} Nm at {time}, within spec."),
            ("maintenance", "history", "{M} conveyor chain inspected {d} days ago, elongation normal.")],
    "agv": [("sensor_reading", "sensor", "{M} battery charge {soc2}% at {time}, normal."),
            ("maintenance", "history", "{M} guide tape route checked {d} days ago, condition normal.")],
    "qc":  [("sensor_reading", "sensor", "{M} gap-and-flush reject rate {rr2}% at {time}, within the {rrlim}% limit."),
            ("maintenance", "history", "{M} leak-test spray nozzle pressure normal at the {lps} bar setpoint.")],
}
# Routine shop-floor chatter per prefix; "*" entries can appear for any machine.
PLANT_FILLERS = {
    "prs": [("operator_note", "sensor", "{M} finished {job} hood inner panels this shift.")],
    "rob": [("operator_note", "sensor", "{M} completed {job} spot welds on the underbody, no issues.")],
    "pnt": [("operator_note", "sensor", "{M} colour change to metallic grey for batch {job} completed.")],
    "asm": [("operator_note", "sensor", "{M} station rebalanced for the new trim level, takt time unchanged.")],
    "agv": [("operator_note", "sensor", "{M} delivered kit {job} to the door line on time.")],
    "qc":  [("operator_note", "sensor", "{M} passed {job} bodies through end-of-line audit this shift.")],
    "*":   [("operator_note", "sensor", "Shift handover: {M} running batch {job}, no issues reported."),
            ("operator_note", "sensor", "Body-in-white buffer at {bar} bodies before the paint shop."),
            ("maintenance", "history", "Supplier delivery of spare electrode caps delayed by {d} days."),
            ("operator_note", "sensor", "Build sequence for VIN batch {job} released to final assembly.")],
}
PLANT_SPECS = [
    ("Press tonnage is rated at {knr} kN; the left/right tonnage imbalance limit is {tilim}%.",
     ["sensor", "diagnosis"]),
    ("Body-shop weld nuggets must be at least {nuglim} mm; seam position tolerance is {pelim} mm.",
     ["sensor", "diagnosis"]),
    ("Paint oven cure minimum is {otmin} °C; the paint defect rate limit is {drlim}%.", ["sensor", "diagnosis"]),
    ("Wheel-nut torque spec is {nmspec} ± {nmtol} Nm; AGVs must keep at least {soclim}% battery charge.",
     ["sensor", "diagnosis"]),
    ("Gap-and-flush reject limit at end-of-line is {rrlim}%.", ["sensor", "diagnosis"]),
]


def plant_values(rng: random.Random) -> dict:
    """Template values for the car-plant faults (fault values outside limits, '2' values inside)."""
    twiv, cyclim = rng.choice([200, 250, 300]), rng.choice([1500, 2000])
    return {
        "ti": rng.randint(14, 25), "ti2": rng.randint(2, 7), "tilim": 10,
        "kn": rng.randint(2700, 3100), "knr": 2500, "coil": rng.randint(100, 999),
        "nug": round(rng.uniform(3.2, 4.4), 1), "nug2": round(rng.uniform(5.5, 6.5), 1), "nuglim": 5,
        "twiv": twiv, "tw": twiv + rng.randint(80, 200), "tw2": rng.randint(20, twiv - 50),
        "ka": round(rng.uniform(8.0, 9.0), 1), "kaset": 10.5,
        "pe": round(rng.uniform(1.8, 3.5), 1), "pe2": round(rng.uniform(0.2, 0.7), 1), "pelim": 1.0,
        "ot": rng.randint(118, 128), "ot2": rng.randint(142, 150), "otmin": 140, "fa": rng.randint(3, 7),
        "dr": rng.randint(9, 18), "dr2": rng.randint(1, 3), "drlim": 5, "rh": rng.randint(78, 90),
        "fb": rng.randint(22, 31), "fbmin": 40, "sh": rng.randint(3, 6),
        "nm": rng.choice([96, 98, 142, 145]), "nmspec": 120, "nmtol": 10,
        "st": rng.randint(4, 9), "el": round(rng.uniform(3.2, 4.5), 1), "ellim": 3,
        "soc": rng.randint(4, 9), "soc2": rng.randint(55, 90), "soclim": 15,
        "cyc": cyclim + rng.randint(200, 600), "cyclim": cyclim,
        "pd": rng.randint(40, 90), "pdlim": 25, "stn": rng.randint(10, 40),
        "rr": rng.randint(8, 15), "rr2": rng.randint(1, 2), "rrlim": 3, "go": round(rng.uniform(0.4, 0.9), 1),
        "lf": rng.randint(4, 7), "lp": round(rng.uniform(1.2, 2.0), 1), "lps": 3.5,
    }


def prefix(machine: str) -> str:
    return machine.split("-")[0].lower()
