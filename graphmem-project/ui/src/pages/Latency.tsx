import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import { getJSON } from "../api";
import { Card, Empty, Page, Stat, stagger } from "../components/ui";
import { ZONES, zoneFor } from "../layout";
import { go } from "../router";
import { fmtDuration, useStore, type ContextFlow, type FlowVia, type PipelineStep } from "../store";

interface BenchPipelineRow {
  condition: string; scenario: string; seed: number;
  wall_s: number; llm_s: number; compression_s: number; read_s: number; write_s: number; non_llm_s: number; overhead_s: number;
}
interface BenchAgentRow {
  condition: string; scenario: string; seed: number; agent: string;
  calls: number; turns: number; writes: number; llm_s: number; mean_call_s: number; compression_s: number; read_s: number; write_s: number; total_s: number;
}
interface BenchCommRow {
  condition: string; scenario: string; seed: number;
  from_agent: string; to_agent: string; via: string;
  transfers: number; push_events: number; read_events: number; handoff_events: number;
  memories_count: number; cited_count: number;
  transfer_s: number; compression_s: number; sender_s: number; receiver_s: number; hop_s: number; active_hops: number;
}
interface BenchPayload {
  source: string | null;
  pipeline: BenchPipelineRow[];
  agents: BenchAgentRow[];
  communications: BenchCommRow[];
}

type EdgeMetricMode = "hop" | "transfer";
type DataSourceMode = "live" | "benchmark";

const STAGE_META = [
  { key: "llm", label: "LLM Inference", color: "#a78bfa" },
  { key: "write", label: "Memory Write & Push", color: "#38bdf8" },
  { key: "read", label: "Memory Retrieval (PPR / Read)", color: "#fbbf24" },
  { key: "compress", label: "Context Compression", color: "#2ee6d0" },
  { key: "overhead", label: "Handoff & Orchestration", color: "#f472b6" },
] as const;

const VIA_COLOR: Record<string, string> = {
  handoff: "#f472b6",
  read: "#fbbf24",
  push: "#22d3ee",
};

function agentDisplayName(id: string): string {
  if (id === "sensor") return "Sensor Agent";
  const z = ZONES.find((x) => x.id === id);
  return z ? z.name : id;
}

function agentColor(id: string): string {
  if (id === "sensor") return "#5eead4";
  return zoneFor(id).color;
}

function edgePrimaryColor(via: string[]): string {
  if (via.includes("handoff")) return VIA_COLOR.handoff;
  if (via.includes("read")) return VIA_COLOR.read;
  return VIA_COLOR.push;
}

// ---------- 1. Whole-Pipeline Step Timeline / Waterfall Chart ----------
function PipelineTimelineChart({ steps }: { steps: PipelineStep[] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const W = 780, H = 250, PL = 48, PR = 52, PT = 18, PB = 30;
  if (steps.length === 0) {
    return <Empty>Pipeline step latencies appear here in real time as each event and agent turn executes.</Empty>;
  }
  const maxStep = Math.max(...steps.map((s) => s.stepLatencyS), 0.0001);
  const maxCum = Math.max(...steps.map((s) => s.pipelineLatencyS), maxStep, 0.0001);
  const innerW = W - PL - PR;
  const innerH = H - PT - PB;
  const bw = Math.max(4, Math.min(28, (innerW / steps.length) * 0.72));
  const xCenter = (i: number) => PL + ((i + 0.5) / steps.length) * innerW;
  const yStep = (v: number) => PT + innerH - (v / maxStep) * innerH;
  const yCum = (v: number) => PT + innerH - (v / maxCum) * innerH;
  const cumPath = steps.map((s, i) => `${i ? "L" : "M"}${xCenter(i).toFixed(1)},${yCum(s.pipelineLatencyS).toFixed(1)}`).join(" ");
  const hovered = hoverIdx !== null ? steps[hoverIdx] : undefined;

  return (
    <div className="lat-timeline-wrap" onMouseLeave={() => setHoverIdx(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart lat-chart" role="img" aria-label="Step-by-step and cumulative pipeline latency">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const yy = PT + innerH * (1 - f);
          return (
            <g key={f}>
              <line x1={PL} x2={W - PR} y1={yy} y2={yy} className="gridline" />
              {f > 0 && <text x={PL - 6} y={yy + 3} className="axis" textAnchor="end">{fmtDuration(maxStep * f)}</text>}
              {f > 0 && <text x={W - PR + 6} y={yy + 3} className="axis" fill="#2ee6d0">{fmtDuration(maxCum * f)}</text>}
            </g>
          );
        })}
        {steps.map((st, i) => {
          const cx = xCenter(i);
          const llm = st.llmLatencyS;
          const comp = st.compressionLatencyS;
          const rd = st.readLatencyS;
          const wr = st.writeLatencyS;
          const ov = Math.max(0, st.stepLatencyS - llm - comp - rd - wr);
          const parts: [number, string][] = [
            [wr, "#38bdf8"],
            [rd, "#fbbf24"],
            [comp, "#2ee6d0"],
            [llm, "#a78bfa"],
            [ov, "#f472b6"],
          ];
          let curBottom = PT + innerH;
          return (
            <g key={st.seq} className={`lat-bar-group ${hoverIdx === i ? "hot" : ""}`} onMouseEnter={() => setHoverIdx(i)}>
              <rect x={cx - bw / 2 - 2} y={PT} width={bw + 4} height={innerH} fill="transparent" />
              {parts.map(([val, col], pi) => {
                if (val <= 0) return null;
                const h = Math.max(1.5, (val / maxStep) * innerH);
                curBottom -= h;
                return <rect key={pi} x={cx - bw / 2} y={curBottom} width={bw} height={h} rx={2} fill={col} opacity={hoverIdx === null || hoverIdx === i ? 0.92 : 0.35} />;
              })}
              {(steps.length <= 18 || i === 0 || i === steps.length - 1 || i % Math.ceil(steps.length / 10) === 0) && (
                <text x={cx} y={H - 8} className="axis" textAnchor="middle">t{st.turn}</text>
              )}
            </g>
          );
        })}
        <path d={cumPath} fill="none" stroke="#2ee6d0" strokeWidth={2.2} style={{ filter: "drop-shadow(0 0 5px rgba(46,230,208,0.55))" }} />
        {steps.map((st, i) => (
          <circle key={`c-${st.seq}`} cx={xCenter(i)} cy={yCum(st.pipelineLatencyS)} r={hoverIdx === i ? 4.5 : 2.6} fill="#2ee6d0"
            onMouseEnter={() => setHoverIdx(i)} />
        ))}
        <circle cx={xCenter(steps.length - 1)} cy={yStep(steps[steps.length - 1].stepLatencyS)} r={0} />
      </svg>
      {hovered && (
        <div className="lat-float-tip">
          <div className="lft-head">
            <b style={{ color: agentColor(hovered.agent) }}>{agentDisplayName(hovered.agent)}</b>
            <span>Turn {hovered.turn}{hovered.eventId ? ` · ${hovered.eventId}` : ""}{hovered.replay ? " · replay write" : ""}</span>
          </div>
          <div className="lft-grid">
            <span>Step total: <b>{fmtDuration(hovered.stepLatencyS)}</b></span>
            <span>Cumulative pipeline: <b>{fmtDuration(hovered.pipelineLatencyS)}</b></span>
            {hovered.llmLatencyS > 0 && <span>LLM: <b>{fmtDuration(hovered.llmLatencyS)}</b></span>}
            {hovered.readLatencyS > 0 && <span>Read: <b>{fmtDuration(hovered.readLatencyS)}</b></span>}
            {hovered.compressionLatencyS > 0 && <span>Compress: <b>{fmtDuration(hovered.compressionLatencyS)}</b></span>}
            {hovered.writeLatencyS > 0 && <span>Write: <b>{fmtDuration(hovered.writeLatencyS)}</b></span>}
          </div>
        </div>
      )}
    </div>
  );
}

// ---------- 2. Interactive Agent-to-Agent Communication Latency Network ----------
interface EdgeItem {
  from: string;
  to: string;
  via: FlowVia[];
  transfers: number;
  memoriesCount: number;
  transferS: number;
  compressS: number;
  senderS: number;
  receiverS: number;
  hopS: number;
  activeHops: number;
}

function AgentCommGraph({ edges, mode, focusAgent, onSelectAgent }: {
  edges: EdgeItem[];
  mode: EdgeMetricMode;
  focusAgent?: string;
  onSelectAgent: (a: string | undefined) => void;
}) {
  const [hoverEdge, setHoverEdge] = useState<string | null>(null);
  const W = 960, H = 400;

  const layout = useMemo(() => {
    const activeIds = new Set<string>();
    for (const e of edges) { activeIds.add(e.from); activeIds.add(e.to); }
    const col0 = [...activeIds].filter((a) => a !== "diagnosis" && a !== "report").sort((a, b) => {
      if (a === "history") return 1;
      if (b === "history") return -1;
      return a.localeCompare(b);
    });
    const col1 = activeIds.has("diagnosis") ? ["diagnosis"] : [];
    const col2 = activeIds.has("report") ? ["report"] : [];

    const pos = new Map<string, { x: number; y: number; tier: number }>();
    const placeCol = (ids: string[], x: number, tier: number) => {
      ids.forEach((id, i) => {
        const y = ((i + 1) / (ids.length + 1)) * (H - 44) + 22;
        pos.set(id, { x, y, tier });
      });
    };
    placeCol(col0, 155, 0);
    placeCol(col1, 515, 1);
    placeCol(col2, 825, 2);
    return { nodes: [...pos.entries()].map(([id, p]) => ({ id, ...p })), pos };
  }, [edges]);

  if (edges.length === 0) {
    return <Empty>As agents push, read, and hand off memories to each other, every directed agent-to-agent latency link renders here.</Empty>;
  }

  const valOf = (e: EdgeItem) => (mode === "hop" ? (e.activeHops > 0 ? e.hopS : e.transferS) : e.transferS);
  const maxVal = Math.max(...edges.map(valOf), 0.000001);
  const NODE_W = 148, NODE_H = 44;

  const selectedEdgeObj = hoverEdge ? edges.find((e) => `${e.from}->${e.to}` === hoverEdge) : undefined;

  return (
    <div className="comm-graph-wrap">
      <div className="comm-tier-labels" aria-hidden>
        <span style={{ left: "16%" }}>Zone Sensors & Maintenance</span>
        <span style={{ left: "53.6%" }}>Diagnosis (Control Room)</span>
        <span style={{ left: "86%" }}>Structured Reporting</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="comm-svg" role="img" aria-label="Directed inter-agent communication latency graph">
        <defs>
          {(["handoff", "read", "push"] as const).map((k) => (
            <marker key={k} id={`arr-${k}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={VIA_COLOR[k]} />
            </marker>
          ))}
        </defs>

        {edges.map((e) => {
          const p1 = layout.pos.get(e.from);
          const p2 = layout.pos.get(e.to);
          if (!p1 || !p2) return null;
          const key = `${e.from}->${e.to}`;
          const reverseExists = edges.some((o) => o.from === e.to && o.to === e.from);
          const forward = p1.x <= p2.x;
          const x1 = forward ? p1.x + NODE_W / 2 : p1.x - NODE_W / 2;
          const x2 = forward ? p2.x - NODE_W / 2 - 4 : p2.x + NODE_W / 2 + 4;
          const sameCol = p1.x === p2.x;
          const y1 = p1.y + (reverseExists ? (forward ? -7 : 7) : 0);
          const y2 = p2.y + (reverseExists ? (forward ? -7 : 7) : 0);

          let dPath: string;
          let lx: number, ly: number;
          if (sameCol) {
            const bulge = -78;
            dPath = `M${p1.x - NODE_W / 2},${p1.y} C${p1.x - NODE_W / 2 + bulge},${p1.y} ${p2.x - NODE_W / 2 + bulge},${p2.y} ${p2.x - NODE_W / 2},${p2.y}`;
            lx = p1.x - NODE_W / 2 + bulge * 0.72;
            ly = (p1.y + p2.y) / 2;
          } else if (!forward) {
            // Feedback push arc (e.g. report -> history or diagnosis -> history) curves cleanly underneath
            const arcY = Math.max(y1, y2) + 68;
            dPath = `M${x1},${y1 + 6} C${x1 - 60},${arcY} ${x2 + 60},${arcY} ${x2},${y2 + 6}`;
            lx = (x1 + x2) / 2;
            ly = arcY - 12;
          } else {
            const spanSpan = Math.abs(p2.tier - p1.tier);
            const lift = spanSpan > 1 ? (y1 < H / 2 ? -42 : 42) : 0;
            const dx = (x2 - x1) * 0.46;
            dPath = `M${x1},${y1} C${x1 + dx},${y1 + lift} ${x2 - dx},${y2 + lift} ${x2},${y2}`;
            lx = (x1 + x2) / 2;
            ly = (y1 + y2) / 2 + lift * 0.72;
          }

          const val = valOf(e);
          const strokeW = 1.6 + (val / maxVal) * 3.2;
          const primaryVia = e.via.includes("handoff") ? "handoff" : e.via.includes("read") ? "read" : "push";
          const col = edgePrimaryColor(e.via);
          const isFocused = !focusAgent || e.from === focusAgent || e.to === focusAgent;
          const isHovered = hoverEdge === key;
          const dim = (focusAgent && !isFocused) || (hoverEdge && !isHovered);
          const label = fmtDuration(val);
          const pillW = Math.max(58, label.length * 7.2 + 16);

          return (
            <g key={key} className={`comm-edge-g ${dim ? "dim" : ""} ${isHovered ? "hot" : ""}`}
              onMouseEnter={() => setHoverEdge(key)} onMouseLeave={() => setHoverEdge(null)}>
              <path d={dPath} fill="none" stroke="transparent" strokeWidth={16} />
              <path d={dPath} fill="none" stroke={col} strokeWidth={strokeW}
                className={`comm-edge-path ${primaryVia}`} markerEnd={`url(#arr-${primaryVia})`} />
              <g transform={`translate(${lx},${ly})`} className="comm-pill">
                <rect x={-pillW / 2} y={-11} width={pillW} height={22} rx={11} stroke={col} />
                <text x={0} y={4} textAnchor="middle" fill={col}>{label}</text>
              </g>
            </g>
          );
        })}

        {layout.nodes.map((n) => {
          const col = agentColor(n.id);
          const active = focusAgent === n.id;
          const dim = focusAgent && focusAgent !== n.id && !edges.some((e) => (e.from === focusAgent && e.to === n.id) || (e.to === focusAgent && e.from === n.id));
          const inCount = edges.filter((e) => e.to === n.id).length;
          const outCount = edges.filter((e) => e.from === n.id).length;
          return (
            <g key={n.id} transform={`translate(${n.x},${n.y})`} className={`comm-node ${dim ? "dim" : ""} ${active ? "active" : ""}`}
              onClick={() => onSelectAgent(active ? undefined : n.id)}>
              <rect x={-NODE_W / 2} y={-NODE_H / 2} width={NODE_W} height={NODE_H} rx={14} stroke={col} />
              <circle cx={-NODE_W / 2 + 16} cy={-4} r={4.5} fill={col} />
              <text x={-NODE_W / 2 + 28} y={-1} className="comm-node-name">{agentDisplayName(n.id)}</text>
              <text x={-NODE_W / 2 + 28} y={13} className="comm-node-sub">{inCount} in · {outCount} out</text>
            </g>
          );
        })}
      </svg>

      <div className="comm-legend-bar">
        <div className="comm-legend-items">
          <span><i style={{ background: VIA_COLOR.handoff }} />Direct hand-off (`diagnosis → report`)</span>
          <span><i style={{ background: VIA_COLOR.read }} />Shared-memory read + compression</span>
          <span><i style={{ background: VIA_COLOR.push }} />Proactive inbox push</span>
        </div>
        <span className="muted small">
          {selectedEdgeObj
            ? `${agentDisplayName(selectedEdgeObj.from)} → ${agentDisplayName(selectedEdgeObj.to)}: transfer ${fmtDuration(selectedEdgeObj.transferS)} · receiver ${fmtDuration(selectedEdgeObj.receiverS)} · end-to-end hop ${fmtDuration(selectedEdgeObj.activeHops > 0 ? selectedEdgeObj.hopS : selectedEdgeObj.transferS)}`
            : focusAgent
              ? `Filtering links touching ${agentDisplayName(focusAgent)} (click again to reset)`
              : "Click an agent or hover an edge pill to inspect exact communication latencies"}
        </span>
      </div>
    </div>
  );
}

// ---------- Main Page ----------
export function Latency() {
  const store = useStore();
  const [sourceMode, setSourceMode] = useState<DataSourceMode>("live");
  const [bench, setBench] = useState<BenchPayload | null>(null);
  const [benchCond, setBenchCond] = useState<string>("graph");
  const [edgeMode, setEdgeMode] = useState<EdgeMetricMode>("hop");
  const [focusAgent, setFocusAgent] = useState<string | undefined>(undefined);

  useEffect(() => {
    getJSON<BenchPayload>("/api/benchmarks/latest").then((d) => {
      if (d && d.pipeline.length > 0) setBench(d);
    }).catch(() => {});
  }, []);

  const hasLiveRun = Boolean(store.runId || store.pipelineSteps.length > 0 || store.llmTotalS > 0);
  // Automatically show live when a run starts
  useEffect(() => {
    if (store.wsStatus === "running") setSourceMode("live");
  }, [store.wsStatus]);

  const benchConds = useMemo(() => [...new Set((bench?.pipeline ?? []).map((p) => p.condition))], [bench]);
  useEffect(() => {
    if (benchConds.length > 0 && !benchConds.includes(benchCond)) {
      setBenchCond(benchConds.includes("graph") ? "graph" : benchConds[0]);
    }
  }, [benchConds, benchCond]);

  // Compute unified metrics for either Live Run or Saved Benchmark
  const view = useMemo(() => {
    if (sourceMode === "benchmark" && bench && bench.pipeline.length > 0) {
      const pRows = bench.pipeline.filter((r) => r.condition === benchCond);
      const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
      const totalS = avg(pRows.map((r) => r.wall_s));
      const llmS = avg(pRows.map((r) => r.llm_s));
      const writeS = avg(pRows.map((r) => r.write_s));
      const readS = avg(pRows.map((r) => r.read_s));
      const compressS = avg(pRows.map((r) => r.compression_s));
      const overheadS = Math.max(0, totalS - llmS - writeS - readS - compressS);

      const fullRows = bench.pipeline.filter((r) => r.condition === "full");
      const fullWallS = fullRows.length ? avg(fullRows.map((r) => r.wall_s)) : 0;

      const cRows = bench.communications.filter((c) => c.condition === benchCond);
      const edgeMap = new Map<string, EdgeItem>();
      for (const c of cRows) {
        const k = `${c.from_agent}->${c.to_agent}`;
        const prev = edgeMap.get(k);
        const vias = c.via.split("+").map((s) => s.trim()).filter(Boolean) as FlowVia[];
        if (!prev) {
          edgeMap.set(k, {
            from: c.from_agent, to: c.to_agent, via: vias,
            transfers: c.transfers, memoriesCount: c.memories_count,
            transferS: c.transfer_s, compressS: c.compression_s,
            senderS: c.sender_s, receiverS: c.receiver_s, hopS: c.hop_s, activeHops: c.active_hops,
          });
        } else {
          edgeMap.set(k, {
            ...prev,
            via: [...new Set([...prev.via, ...vias])] as FlowVia[],
            transfers: prev.transfers + c.transfers,
            memoriesCount: prev.memoriesCount + c.memories_count,
            transferS: prev.transferS + c.transfer_s,
            compressS: prev.compressS + c.compression_s,
            senderS: prev.senderS + c.sender_s,
            receiverS: prev.receiverS + c.receiver_s,
            hopS: prev.hopS + c.hop_s,
            activeHops: prev.activeHops + c.active_hops,
          });
        }
      }

      const agRows = bench.agents.filter((a) => a.condition === benchCond);
      const perAgent = agRows.map((a) => ({
        id: a.agent,
        calls: a.calls,
        writes: a.writes,
        llmS: a.llm_s,
        compressS: a.compression_s,
        readS: a.read_s,
        writeS: a.write_s,
        totalS: a.total_s,
      })).sort((a, b) => b.totalS - a.totalS);

      // Synthesize timeline steps from benchmark agents for visual clarity
      const synthSteps: PipelineStep[] = agRows.filter((a) => a.total_s > 0).map((a, idx) => ({
        seq: idx + 1,
        node: a.agent,
        agent: a.agent,
        turn: idx + 1,
        stepLatencyS: a.total_s,
        pipelineLatencyS: agRows.slice(0, idx + 1).reduce((s, x) => s + x.total_s, 0),
        readLatencyS: a.read_s,
        compressionLatencyS: a.compression_s,
        llmLatencyS: a.llm_s,
        writeLatencyS: a.write_s,
        handoffGapS: 0,
      }));

      return {
        isBenchmark: true,
        label: `${bench.source} · ${benchCond}`,
        totalS, llmS, writeS, readS, compressS, overheadS,
        nonLlmS: writeS + readS + compressS + overheadS,
        fullWallS,
        edges: [...edgeMap.values()],
        perAgent,
        steps: synthSteps,
      };
    }

    // Live store metrics
    const sumStages = store.llmTotalS + store.writeTotalS + store.readTotalS + store.compressTotalS + store.handoffTotalS;
    const totalS = Math.max(store.pipelineLatencyS, sumStages);
    const overheadS = Math.max(0, totalS - store.llmTotalS - store.writeTotalS - store.readTotalS - store.compressTotalS);
    const edges: EdgeItem[] = store.contextFlows.map((f: ContextFlow) => ({
      from: f.from,
      to: f.to,
      via: f.via,
      transfers: f.count,
      memoriesCount: f.memories.length,
      transferS: f.transferLatencyS,
      compressS: f.compressionLatencyS,
      senderS: f.senderLatencyS,
      receiverS: f.receiverLatencyS,
      hopS: f.hopLatencyS,
      activeHops: f.activeHops,
    }));
    const perAgent = Object.entries(store.agents)
      .map(([id, a]) => {
        const subSum = a.llmLatencyS + a.readLatencyS + a.compressLatencyS + a.writeLatencyS;
        return {
          id,
          calls: a.calls,
          writes: a.writes,
          llmS: a.llmLatencyS,
          compressS: a.compressLatencyS,
          readS: a.readLatencyS,
          writeS: a.writeLatencyS,
          totalS: Math.max(a.turnLatencyS, subSum),
        };
      })
      .filter((a) => a.totalS > 0 || a.writes > 0 || a.calls > 0)
      .sort((a, b) => b.totalS - a.totalS);

    return {
      isBenchmark: false,
      label: store.scenarioId ? `Live run · ${store.scenarioId} (${store.condition})` : "Live run",
      totalS,
      llmS: store.llmTotalS,
      writeS: store.writeTotalS,
      readS: store.readTotalS,
      compressS: store.compressTotalS,
      overheadS,
      nonLlmS: store.writeTotalS + store.readTotalS + store.compressTotalS + overheadS,
      fullWallS: 0,
      edges,
      perAgent,
      steps: store.pipelineSteps,
    };
  }, [sourceMode, bench, benchCond, store]);

  const stages = [
    { ...STAGE_META[0], value: view.llmS },
    { ...STAGE_META[1], value: view.writeS },
    { ...STAGE_META[2], value: view.readS },
    { ...STAGE_META[3], value: view.compressS },
    { ...STAGE_META[4], value: view.overheadS },
  ];
  const nonLlmStages = stages.slice(1);
  const totalTransfers = view.edges.reduce((a, e) => a + e.transfers, 0);
  const totalTransferLat = view.edges.reduce((a, e) => a + e.transferS, 0);
  const speedupPct = view.isBenchmark && view.fullWallS > 0 && benchCond !== "full"
    ? ((1 - view.totalS / view.fullWallS) * 100)
    : 0;
  const sortedEdges = [...view.edges].sort((a, b) => {
    const va = edgeMode === "hop" ? (a.activeHops > 0 ? a.hopS : a.transferS) : a.transferS;
    const vb = edgeMode === "hop" ? (b.activeHops > 0 ? b.hopS : b.transferS) : b.transferS;
    return vb - va;
  });
  const maxAgentLat = Math.max(...view.perAgent.map((a) => a.totalS), 0.0001);

  return (
    <Page
      title="Pipeline & Inter-Agent Latency"
      sub="End-to-end pipeline execution time and individual communication latencies between every pair of agents."
      actions={
        <div className="lat-top-controls">
          {bench && bench.pipeline.length > 0 && (
            <div className="seg">
              <button className={sourceMode === "live" ? "on" : ""} onClick={() => setSourceMode("live")}>
                {sourceMode === "live" && <motion.i layoutId="lat-src-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
                <span>Live Run</span>
              </button>
              <button className={sourceMode === "benchmark" ? "on" : ""} onClick={() => setSourceMode("benchmark")}>
                {sourceMode === "benchmark" && <motion.i layoutId="lat-src-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
                <span>Qwen3 Benchmark</span>
              </button>
            </div>
          )}
          {sourceMode === "benchmark" && benchConds.length > 1 && (
            <div className="seg">
              {benchConds.map((c) => (
                <button key={c} className={benchCond === c ? "on" : ""} onClick={() => setBenchCond(c)}>
                  {benchCond === c && <motion.i layoutId="lat-cond-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
                  <span>{c === "graph" ? "GraphMem" : c === "full" ? "Full History" : c}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      }
    >
      {!hasLiveRun && sourceMode === "live" && (
        <div className="card lat-cta">
          <div>
            <span className="eyebrow">Ready to measure</span>
            <p className="muted">Start a live simulation on the Run page to watch pipeline and agent-to-agent latencies stream in real time{bench ? ", or switch to Qwen3 Benchmark above to inspect recorded benchmark timings." : "."}</p>
          </div>
          <div className="lat-cta-btns">
            {bench && <button className="btn" onClick={() => setSourceMode("benchmark")}>Inspect Qwen3 Benchmark</button>}
            <button className="btn primary" onClick={() => go("run")}>Start a Run →</button>
          </div>
        </div>
      )}

      {/* KPI Row */}
      <motion.div className="stat-row" variants={stagger}>
        <Stat
          label="Whole-pipeline latency"
          value={fmtDuration(view.totalS)}
          tone="var(--accent)"
          note={speedupPct > 0 ? `${speedupPct.toFixed(1)}% faster vs Full History (${fmtDuration(view.fullWallS)})` : "Excludes UI pacing delay"}
        />
        <Stat
          label="LLM inference total"
          value={fmtDuration(view.llmS)}
          note={view.totalS > 0 ? `${((view.llmS / view.totalS) * 100).toFixed(1)}% of whole pipeline` : "Across all model calls"}
        />
        <Stat
          label="Memory & compression overhead"
          value={fmtDuration(view.nonLlmS)}
          tone="var(--ok)"
          note={`Compress ${fmtDuration(view.compressS)} · R/W ${fmtDuration(view.readS + view.writeS)}`}
        />
        <Stat
          label="Inter-agent communications"
          value={totalTransfers}
          suffix={` (${view.edges.length} links)`}
          note={totalTransfers > 0 ? `Transfer total: ${fmtDuration(totalTransferLat)}` : "Push, read & hand-off"}
        />
      </motion.div>

      {/* 1. Whole-Pipeline Breakdown & Timeline */}
      <div className="grid-main">
        <Card
          title="Whole-pipeline stage breakdown"
          aside={<span className="muted small">{view.label}</span>}
        >
          {view.totalS <= 0 ? (
            <Empty>Run a scenario to decompose whole-pipeline latency across LLM, memory, compression, and handoff stages.</Empty>
          ) : (
            <div className="stage-stack">
              <div className="stage-bar-label">
                <span>Full pipeline ({fmtDuration(view.totalS)})</span>
                <span className="muted">LLM vs Non-LLM stages</span>
              </div>
              <div className="stacked-bar">
                {stages.map((st) => {
                  const pct = view.totalS > 0 ? (st.value / view.totalS) * 100 : 0;
                  if (pct <= 0) return null;
                  return (
                    <motion.span
                      key={st.key}
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.max(pct, 1.2)}%` }}
                      transition={{ duration: 0.6, ease: "easeOut" }}
                      style={{ background: st.color }}
                      title={`${st.label}: ${fmtDuration(st.value)} (${pct.toFixed(2)}%)`}
                    />
                  );
                })}
              </div>

              {view.nonLlmS > 0 && (
                <>
                  <div className="stage-bar-label sub">
                    <span>Memory, Compression & Handoff Zoom ({fmtDuration(view.nonLlmS)})</span>
                    <span className="muted">{((view.nonLlmS / Math.max(view.totalS, 1e-9)) * 100).toFixed(2)}% of total</span>
                  </div>
                  <div className="stacked-bar sub">
                    {nonLlmStages.map((st) => {
                      const pct = view.nonLlmS > 0 ? (st.value / view.nonLlmS) * 100 : 0;
                      if (pct <= 0) return null;
                      return (
                        <motion.span
                          key={st.key}
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.max(pct, 2)}%` }}
                          transition={{ duration: 0.6, ease: "easeOut" }}
                          style={{ background: st.color }}
                          title={`${st.label}: ${fmtDuration(st.value)}`}
                        />
                      );
                    })}
                  </div>
                </>
              )}

              <div className="stage-cards">
                {stages.map((st) => {
                  const pct = view.totalS > 0 ? (st.value / view.totalS) * 100 : 0;
                  return (
                    <div key={st.key} className="stage-item">
                      <span className="stage-dot" style={{ background: st.color }} />
                      <div>
                        <span className="stage-name">{st.label}</span>
                        <b>{fmtDuration(st.value)}</b>
                        <em>{pct.toFixed(pct < 1 && pct > 0 ? 2 : 1)}%</em>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </Card>

        <Card title="Latency by individual agent">
          {view.perAgent.length === 0 ? (
            <Empty>Per-agent execution times appear here.</Empty>
          ) : (
            <ul className="bars lat-agent-bars">
              {view.perAgent.map((a) => (
                <li key={a.id} onClick={() => setFocusAgent(focusAgent === a.id ? undefined : a.id)} className="clickable">
                  <span style={{ color: agentColor(a.id) }}>{agentDisplayName(a.id)}</span>
                  <div className="bar">
                    <motion.i
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.max(3, (a.totalS / maxAgentLat) * 100)}%` }}
                      transition={{ duration: 0.6, ease: "easeOut" }}
                      style={{ background: agentColor(a.id) }}
                    />
                  </div>
                  <b>{fmtDuration(a.totalS)}</b>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      {/* Step-by-step pipeline timeline */}
      {!view.isBenchmark && (
        <Card
          title="Step-by-step pipeline latency timeline"
          aside={
            <div className="legend">
              <span><i className="sw" style={{ background: "#38bdf8" }} />Write</span>
              <span><i className="sw" style={{ background: "#fbbf24" }} />Read</span>
              <span><i className="sw" style={{ background: "#2ee6d0" }} />Compress</span>
              <span><i className="sw" style={{ background: "#a78bfa" }} />LLM</span>
              <span><i className="sw g" />Cumulative</span>
            </div>
          }
        >
          <PipelineTimelineChart steps={view.steps} />
        </Card>
      )}

      {/* 2. Individual Inter-Agent Communication Latencies */}
      <Card
        title="Inter-agent communication latency network"
        aside={
          <div className="seg">
            <button className={edgeMode === "hop" ? "on" : ""} onClick={() => setEdgeMode("hop")}>
              {edgeMode === "hop" && <motion.i layoutId="edge-mode-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
              <span>End-to-End Hop</span>
            </button>
            <button className={edgeMode === "transfer" ? "on" : ""} onClick={() => setEdgeMode("transfer")}>
              {edgeMode === "transfer" && <motion.i layoutId="edge-mode-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
              <span>Memory / Transfer Overhead</span>
            </button>
          </div>
        }
      >
        <AgentCommGraph edges={view.edges} mode={edgeMode} focusAgent={focusAgent} onSelectAgent={setFocusAgent} />
      </Card>

      {/* Pairwise Table */}
      <Card
        title="Pairwise agent-to-agent latency breakdown"
        aside={<span className="muted small">{sortedEdges.length} directed agent pairs</span>}
      >
        {sortedEdges.length === 0 ? (
          <Empty>No inter-agent communications recorded yet.</Empty>
        ) : (
          <div className="lat-table-wrap">
            <table className="lat-table">
              <thead>
                <tr>
                  <th>From → To Agent</th>
                  <th>Channels</th>
                  <th>Transfers</th>
                  <th>Memories</th>
                  <th>Transfer / Compress</th>
                  <th>Sender Turn</th>
                  <th>Receiver Turn</th>
                  <th>End-to-End Hop</th>
                </tr>
              </thead>
              <tbody>
                {sortedEdges
                  .filter((e) => !focusAgent || e.from === focusAgent || e.to === focusAgent)
                  .map((e) => {
                    const hopVal = e.activeHops > 0 ? e.hopS : e.transferS;
                    return (
                      <tr key={`${e.from}->${e.to}`}>
                        <td className="pair-cell">
                          <span className="ag-dot" style={{ background: agentColor(e.from) }} />
                          <b>{agentDisplayName(e.from)}</b>
                          <span className="muted">→</span>
                          <span className="ag-dot" style={{ background: agentColor(e.to) }} />
                          <b>{agentDisplayName(e.to)}</b>
                        </td>
                        <td>
                          <div className="badges">
                            {e.via.map((v) => (
                              <span key={v} className="via-pill" style={{ ["--vc" as string]: VIA_COLOR[v] ?? "#94a3b8" }}>{v.toUpperCase()}</span>
                            ))}
                          </div>
                        </td>
                        <td className="num">{e.transfers}</td>
                        <td className="num">{e.memoriesCount}</td>
                        <td className="num">{fmtDuration(e.transferS)}</td>
                        <td className="num">{e.senderS > 0 ? fmtDuration(e.senderS) : "–"}</td>
                        <td className="num">{e.receiverS > 0 ? fmtDuration(e.receiverS) : "–"}</td>
                        <td className="num highlight">{fmtDuration(hopVal)}</td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </Page>
  );
}
