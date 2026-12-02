# Car plant agents

The car plant scenario (`data/automotive.py`, `data/plant_tasks.py`) uses agents modelled on
roles found in real car factories. Each new agent was chosen because it exists in car plants
**and** because it tests a different ability of the shared memory.

| Agent (id) | What it does here | Memory ability it tests |
|---|---|---|
| Zone agents (`press`, `body`, `paint`, `powertrain`, `assembly`, `quality`) | Report sensor readings, production logs, quality checks and trend readings from their zone | Writing (compression, dedup, links) |
| Supervisor (`supervisor`) | Plant control room: routes each request to a pipeline | Coordination (no memory read) |
| Maintenance (`history`) | Maintenance logs, service intervals, specs | Corrections (update) |
| Root Cause (`diagnosis`) | Finds the root cause of a machine problem | Multi-hop retrieval |
| Quality Engineering (`spc`) | Traces a defect found at end-of-line inspection back to the machine that caused it | Cross-zone links (defect → lot → machine) |
| Production Control (`traceability`) | Lists the lots a machine processed while it was faulty | Retrieval by time window |
| Predictive Maintenance (`predictive`) | Forecasts when a drifting measure reaches its limit | Keeping a time series (old readings must survive) |
| Reports (`report`) | Final structured report | Hand-off and citations |

## Pipelines

```
question -> Supervisor -> diagnosis:    Root Cause -> Report
                       -> quality:      Quality Engineering -> Root Cause -> Report
                       -> traceability: Production Control
                       -> predictive:   Predictive Maintenance
```

The Supervisor asks its model for the pipeline and falls back to keyword rules when the answer is
unclear (`agents/prompts.py: route_by_rules`). Every routing decision is logged with its method.

## Where each agent comes from (car plants)

**Supervisor / orchestrator**
- BMW: autonomous AI agents are the top level of its AI maturity model for production and are to be
  built into the factory digital twin; BMW iFACTORY plants run in-house AI assistants and agents.
- Mercedes-Benz MO360 (Digital Factory Campus Berlin): AI agents from a "virtual data science team"
  replace manual root-cause analysis.
- Daimler-Benz Sindelfingen paint shop (MASCADA project): agent-based control on the PROSA
  architecture, where a "staff" holon coordinates product, resource and order holons.
- Supporting: Siemens Industrial AI agents use an orchestrator that assigns work to specialist agents.

**Quality / SPC**
- Audi Neckarsulm: AI checks about 1.5 million spot welds per shift on 300 cars (roll-out began 2023),
  replacing random ultrasound sampling.
- Audi Ingolstadt body shop: 92 measuring stations with 412 sensors, about 3 million records a day.
- BMW AIQX (camera/sensor AI inspection in all plants), BMW Spartanburg (about 500,000 weld studs a
  day monitored by AI), BMW Regensburg GenAI4Q (a custom inspection plan per car).
- SPC is one of the AIAG core tools referenced by IATF 16949.

**Traceability**
- IATF 16949 clause 8.5.2 / 8.5.2.1: unique identification of outputs and a risk-based traceability
  plan; traceability at least by manufactured lot. That is why the scenario logs production **lots**.
- BMW body shop: laser-marked body parts whose data stays available through all later steps.
- Recalls are limited to VIN or build-date ranges (e.g. a 2026 Land Rover Defender weld-stud recall
  covering 582 vehicles), which needs this record.
- Note: car plants keep traceability in their MES database; turning it into an agent is our design.

**Predictive maintenance**
- BMW smart data analytics: connected production data is used to predict wear and raise system
  availability ("every minute saved means another vehicle built").
- Supporting: Siemens Senseye predictive maintenance.

Planned but not built (described as future work): maintenance planner / work orders, spare parts,
production impact. They are real plant roles but would not test anything new in the memory.

## Sources
- BMW iFACTORY (2026): https://www.bmwgroup.com/en/news/general/2026/the-bmw-ifactory.html
- BMW AI maturity levels / agents: https://www.automotivemanufacturingsolutions.com/factory-transformation/how-the-car-plant-becomes-a-learning-system/2685728
- Mercedes-Benz Digital Factory Campus: https://media.mbusa.com/releases/release-cf381cd2fcff624ae37d3911631103dc-mercedes-benz-accelerates-the-transformation-of-its-production-network-by-integrating-ai-and-humanoid-robots-at-its-digital-factory-campus-in-berlin
- Holonic control, MASCADA at Daimler: https://arxiv.org/pdf/2002.04525
- PROSA: https://doi.org/10.1016/S0166-3615(98)00102-X
- Audi spot-weld AI: https://www.audi.com/en/press-releases/audi-begins-roll-out-of-artificial-intelligence-for-quality-control-of-spot-welds-15443
- Audi Ingolstadt body shop data: https://modo.volkswagengroup.it/en/lab/how-big-data-make-production-precise-and-sustainable
- BMW AIQX / GenAI4Q: https://roboticsandautomationnews.com/2025/05/05/bmw-experiments-with-ai-for-smarter-vehicle-quality-control/90350/
- BMW smart data analytics (laser marking, wear prediction): https://www.press.bmwgroup.com/global/article/detail/T0273931EN/smart-data-analytics:-bmw-group-relies-on-intelligent-use-of-production-data-for-efficient-processes-and-premium-quality?language=en
- IATF 16949 8.5.2: https://16949store.com/iatf-16949-requirements/section-08-quality-management-system-operations/identification-and-traceability/
- AIAG core tools: https://aiag.org/quality/quality-core-tools
- Siemens Industrial AI agents: https://news.siemens.com/en-us/ai-agents-manufacturing

Some figures come from company press releases and trade press; check clause numbers against the
official IATF text before citing them.
