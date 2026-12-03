import { create } from "zustand";
import { readable, parseReport, reportLine } from "./report";
import { short, type Msg } from "./messages";

// ---------- server message types ----------
export interface ScenarioInfo { id: string; kind: string; events: number; questions: number; machines: string[]; has_zones: boolean; injected: boolean }
export interface PlantEvent { id: string; turn: number; type: string; source_agent: string; text: string; zone?: string | null; hops?: number }
export interface WriteMsg { turn: number; agent: string; event_id?: string; decision: string; memory_id: string; target?: string | null; superseded?: string | null; notified: string[]; text: string; original: string; kind: string; tokens: number; orig_tokens?: number; keywords: string[]; derived_from: string[]; stats?: Record<string, unknown>; orig_tokens_total: number; latency_s?: number }
export interface ReadMsg { turn: number; agent: string; query: string; memory_ids: string[]; tokens_used: number; budget?: number; fallback?: string | null; full_history_tokens: number; latency_s?: number }
export interface LlmMsg { agent: string; turn: number; provider?: string; model?: string; input_tokens: number; output_tokens?: number; latency_s?: number; tool_calls?: number; error?: string | null; fallback_used?: boolean }
export interface Report { machine: string; root_cause: string; action: string; evidence: string[] }
// Quality/SPC, Traceability or Predictive answer (car plant agents).
export interface TaskMsg {
  event_id: string; agent: "spc" | "traceability" | "predictive"; task: string; question: string; answer: string;
  parsed: { machine?: string; lots?: string[]; will_breach?: boolean; eta_min?: number | null };
  gold: { source_machine?: string; lots?: string[]; will_breach?: boolean; eta?: string | null };
  memory_id: string; turn: number; correct: boolean;
}
export const TASK_LABEL: Record<string, string> = { spc: "Quality engineering", traceability: "Traceability", predictive: "Predictive maintenance" };
export interface AnswerMsg { event_id: string; question: string; gold: { machine: string; root_cause: string; action: string; supporting_events: string[] }; hops?: number; report: Report; report_memory_id: string; diagnosis_memory_id: string; diagnosis: string; turn: number; correct: boolean }

export type AgentStatus = "idle" | "writing" | "reading" | "thinking";
export interface AgentState {
  status: AgentStatus; since: number; writes: number; reads: number; calls: number; inputTokens: number;
  lastText: string; lastDelivered: string[]; lastMemory?: string; provider?: string;
  llmLatencyS: number; writeLatencyS: number; readLatencyS: number; compressLatencyS: number; turnLatencyS: number;
}

export interface Packet { id: number; from: string; to: string; color: string; born: number; duration: number; label?: string; msg?: number }
export interface FeedItem { id: number; turn: number; kind: string; agent?: string; text: string; tag?: string; tagColor?: string; memoryId?: string }
export interface TokenPoint { call: number; graph: number; full: number }
// Agent -> agent context transfer: a memory written by `from` reached `to` (pushed, read, or handed off).
export type FlowVia = "push" | "read" | "handoff";
export interface ContextFlow {
  from: string; to: string; memories: string[]; count: number; tokens: number; lastTurn: number; via: FlowVia[];
  transferLatencyS: number; compressionLatencyS: number; senderLatencyS: number; receiverLatencyS: number; hopLatencyS: number; activeHops: number;
}
export interface PipelineStep {
  seq: number; node: string; agent: string; turn: number; eventId?: string; memoryId?: string; replay?: boolean;
  stepLatencyS: number; pipelineLatencyS: number; readLatencyS: number; compressionLatencyS: number;
  llmLatencyS: number; writeLatencyS: number; handoffGapS: number;
}

export function fmtDuration(seconds: number | undefined | null): string {
  const s = Math.max(0, Number(seconds ?? 0));
  if (!Number.isFinite(s) || s === 0) return "0 ms";
  if (s < 0.01) return `${(s * 1000).toFixed(2)} ms`;
  if (s < 1) return `${(s * 1000).toFixed(1)} ms`;
  if (s < 60) return `${s.toFixed(2)} s`;
  const m = Math.floor(s / 60);
  return `${m}m ${(s % 60).toFixed(1)}s`;
}

// Everything the UI has seen about one memory, built from the live stream.
export interface MemInfo {
  id: string; text: string; kind: string; turn: number; tokens: number; origTokens?: number;
  authors: string[]; readers: string[]; pushedTo: string[]; derivedFrom: string[];
  supersedes?: string; supersededBy?: string; keywords: string[];
}
// One write by one agent. Merges commit into an existing memory, so one memory can have several commits.
export interface Commit { seq: number; memoryId: string; decision: string; turn: number; text: string; original: string; notified: string[]; superseded?: string | null }

const MAX_COMMITS = 60;
const addUnique = (xs: string[], x: string) => (xs.includes(x) ? xs : [...xs, x]);

interface FlowDelta {
  memoryId?: string;
  via?: FlowVia;
  turn?: number;
  tokens?: number;
  transferS?: number;
  compressS?: number;
  senderS?: number;
  receiverS?: number;
  hopS?: number;
  activeHop?: number;
}

function addFlow(flows: ContextFlow[], from: string, to: string, d: FlowDelta): ContextFlow[] {
  if (!from || !to || from === to) return flows;
  const i = flows.findIndex((f) => f.from === from && f.to === to);
  if (i < 0) {
    return [...flows, {
      from, to,
      memories: d.memoryId ? [d.memoryId] : [],
      count: d.via ? 1 : 0,
      tokens: d.tokens ?? 0,
      lastTurn: d.turn ?? 0,
      via: d.via ? [d.via] : [],
      transferLatencyS: d.transferS ?? 0,
      compressionLatencyS: d.compressS ?? 0,
      senderLatencyS: d.senderS ?? 0,
      receiverLatencyS: d.receiverS ?? 0,
      hopLatencyS: d.hopS ?? 0,
      activeHops: d.activeHop ?? 0,
    }];
  }
  const f = flows[i];
  const next: ContextFlow = {
    ...f,
    memories: d.memoryId ? addUnique(f.memories, d.memoryId).slice(-24) : f.memories,
    count: f.count + (d.via ? 1 : 0),
    lastTurn: d.turn ?? f.lastTurn,
    tokens: d.tokens || f.tokens,
    via: d.via ? (addUnique(f.via, d.via) as FlowVia[]) : f.via,
    transferLatencyS: f.transferLatencyS + (d.transferS ?? 0),
    compressionLatencyS: f.compressionLatencyS + (d.compressS ?? 0),
    senderLatencyS: f.senderLatencyS + (d.senderS ?? 0),
    receiverLatencyS: f.receiverLatencyS + (d.receiverS ?? 0),
    hopLatencyS: f.hopLatencyS + (d.hopS ?? 0),
    activeHops: f.activeHops + (d.activeHop ?? 0),
  };
  return flows.map((g, j) => (j === i ? next : g));
}

export interface RunConfig { scenario: string; preset: string; condition: string; mode: string; delay: number }

type Status = "disconnected" | "connected" | "running" | "done" | "stopped" | "error";

interface State {
  wsStatus: Status;
  error?: string;
  scenarios: ScenarioInfo[];
  presets: string[];
  runId?: string;
  scenarioId?: string;
  condition: string;
  preset: string;
  models: Record<string, { primary: string; skipped: string[] }>;
  zonesInRun: string[];
  totalEvents: number;
  turn: number;
  agents: Record<string, AgentState>;
  packets: Packet[];
  messages: Msg[];          // what moved between whom, newest first
  paused: boolean;          // server is holding before the next event
  lastEvent?: { turn: number; text: string; source: string };   // the event most recently announced
  focusMsg?: number;        // message whose route is highlighted on the floor
  hubPulse: { at: number; color: string };
  feed: FeedItem[];
  tokens: TokenPoint[];
  contextFlows: ContextFlow[];
  memories: Record<string, MemInfo>;
  memWriteLat: Record<string, number>;
  commits: Record<string, Commit[]>;   // agent -> its writes, oldest first
  pipelineSteps: PipelineStep[];
  pipelineLatencyS: number;
  llmTotalS: number;
  writeTotalS: number;
  readTotalS: number;
  compressTotalS: number;
  handoffTotalS: number;
  graphCum: number;
  fullCum: number;
  lastRead: Record<string, ReadMsg>;
  counts: { create: number; merge: number; update: number; append: number; active: number; superseded: number; origTokens: number; storedTokens: number };
  question?: { text: string; eventId: string; zone?: string | null };
  answers: AnswerMsg[];
  tasks: TaskMsg[];
  starting: boolean;       // Start pressed, waiting for the server to prepare the run
  startedAt?: number;       // performance.now() when the run began
  finishedAt?: number;
  cfg: RunConfig;
  setCfg: (p: Partial<RunConfig>) => void;
  selectedAgent?: string;
  openMemory?: string;      // memory id shown in the drawer
  openTrace?: string;       // memory id shown in the trace modal
  set: (p: Partial<State>) => void;
  reset: () => void;
  handle: (m: Record<string, unknown>) => void;
}

let seq = 1;
const now = () => performance.now();
const blankAgent = (): AgentState => ({
  status: "idle", since: 0, writes: 0, reads: 0, calls: 0, inputTokens: 0, lastText: "", lastDelivered: [],
  llmLatencyS: 0, writeLatencyS: 0, readLatencyS: 0, compressLatencyS: 0, turnLatencyS: 0,
});
const DECISION_COLOR: Record<string, string> = { create: "#38bdf8", merge: "#4ade80", update: "#f87171", append: "#94a3b8" };
export const decisionColor = (d: string) => DECISION_COLOR[d] ?? "#94a3b8";

const runReset = {
  turn: 0, totalEvents: 0, agents: {} as Record<string, AgentState>, packets: [] as Packet[], feed: [] as FeedItem[],
  tokens: [] as TokenPoint[], contextFlows: [] as ContextFlow[], memories: {} as Record<string, MemInfo>,
  memWriteLat: {} as Record<string, number>, commits: {} as Record<string, Commit[]>,
  pipelineSteps: [] as PipelineStep[], pipelineLatencyS: 0, llmTotalS: 0, writeTotalS: 0, readTotalS: 0, compressTotalS: 0, handoffTotalS: 0,
  graphCum: 0, fullCum: 0, lastRead: {} as Record<string, ReadMsg>,
  counts: { create: 0, merge: 0, update: 0, append: 0, active: 0, superseded: 0, origTokens: 0, storedTokens: 0 },
  messages: [] as Msg[], paused: false, focusMsg: undefined as number | undefined, lastEvent: undefined,
  question: undefined, answers: [] as AnswerMsg[], tasks: [] as TaskMsg[], openMemory: undefined, openTrace: undefined, error: undefined,
};

export const useStore = create<State>((set, get) => ({
  wsStatus: "disconnected",
  scenarios: [],
  presets: ["mock"],
  condition: "graph",
  preset: "mock",
  models: {},
  zonesInRun: [],
  hubPulse: { at: 0, color: "#22d3ee" },
  ...runReset,
  starting: false,
  cfg: { scenario: "", preset: "mock", condition: "graph", mode: "replay", delay: 0.5 },
  setCfg: (p) => set({ cfg: { ...get().cfg, ...p } }),
  set: (p) => set(p),
  reset: () => set({ ...runReset }),

  handle: (m) => {
    const s = get();
    // A run that was replaced or stopped can still deliver late messages; ignore anything from another run.
    if (m.type !== "run_started" && m.run_id && s.runId && m.run_id !== s.runId) return;
    const t = now();
    const agentPatch = (name: string, patch: Partial<AgentState>) => ({
      ...s.agents, [name]: { ...(s.agents[name] ?? blankAgent()), ...patch },
    });
    const feed = (item: Omit<FeedItem, "id">) => [{ id: seq++, ...item }, ...get().feed].slice(0, 250);
    const packet = (from: string, to: string, color: string, duration = 900): Packet => ({ id: seq++, from, to, color, born: t, duration });
    // Lanes only run between a building and the memory core, so agent-to-agent traffic travels via the core.
    const relay = (from: string, to: string, color: string, label: string, msgId: number, delay = 0): Packet[] =>
      from === "hub" || to === "hub"
        ? [{ ...packet(from, to, color, 1300), born: t + delay, label, msg: msgId }]
        : [{ ...packet(from, "hub", color, 1100), born: t + delay, label, msg: msgId },
           { ...packet("hub", to, color, 1100), born: t + delay + 1000, label, msg: msgId }];
    const newMsg = (m: Omit<Msg, "id">): Msg => ({ id: seq++, ...m });
    const log = (...ms: Msg[]) => [...ms.reverse(), ...get().messages].slice(0, 300);

    switch (m.type) {
      case "run_started": {
        const sc = m.scenario as { events: PlantEvent[]; zones?: Record<string, unknown> };
        set({ ...runReset, starting: false, startedAt: t, finishedAt: undefined, runId: m.run_id as string, wsStatus: "running", models: m.models as State["models"],
          zonesInRun: Object.keys(sc.zones ?? {}), totalEvents: sc.events.length, condition: m.condition as string,
          preset: m.preset as string });
        break;
      }
      case "event": {
        const ev = m.event as PlantEvent;
        const patch: Partial<State> = { turn: m.turn as number, lastEvent: { turn: m.turn as number, text: ev.text, source: ev.source_agent } };
        if (typeof m.pipeline_latency_s === "number") patch.pipelineLatencyS = m.pipeline_latency_s;
        if (ev.type === "question") {
          patch.question = { text: ev.text, eventId: ev.id, zone: ev.zone };
          patch.feed = feed({ turn: m.turn as number, kind: "question", agent: "supervisor", text: ev.text, tag: "QUESTION", tagColor: "#f472b6" });
          patch.messages = log(newMsg({ turn: m.turn as number, kind: "question", from: "user", to: "supervisor", title: "Question", text: ev.text, color: "#f472b6" }));
        }
        set(patch);
        break;
      }
      case "write": {
        const w0 = m as unknown as WriteMsg;
        const w: WriteMsg = { ...w0, text: readable(w0.text) };   // reports are stored as JSON; show them as a sentence
        const wLat = Number(w.latency_s ?? 0);
        const st = (w.stats ?? {}) as Record<string, number>;
        const counts = { ...s.counts, [w.decision]: (s.counts[w.decision as keyof typeof s.counts] as number ?? 0) + 1,
          active: st.active_memories ?? s.counts.active, superseded: st.superseded_memories ?? s.counts.superseded,
          origTokens: w.orig_tokens_total ?? s.counts.origTokens, storedTokens: st.stored_tokens_active ?? s.counts.storedTokens };
        const wm = newMsg({ turn: w.turn, kind: "write", from: w.agent, to: "hub", title: `${w.decision.toUpperCase()} ${w.memory_id}`,
          text: w.text, original: w.original, memoryIds: [w.memory_id], pushedTo: w.notified, tokens: w.tokens,
          origTokens: w.orig_tokens, color: decisionColor(w.decision) });
        const packets = [...s.packets, { ...packet(w.agent, "hub", decisionColor(w.decision), 1300), label: `${w.memory_id} · ${short(w.text, 40)}`, msg: wm.id }];
        for (const n of w.notified.slice(0, 3)) packets.push({ ...packet("hub", n, "#22d3ee", 1200), born: t + 1100, label: `inbox · ${w.memory_id}`, msg: wm.id });

        const prev = s.memories[w.memory_id];
        const memories = { ...s.memories, [w.memory_id]: {
          id: w.memory_id, text: w.text, kind: w.kind, turn: prev?.turn ?? w.turn, tokens: w.tokens, origTokens: w.orig_tokens,
          authors: addUnique(prev?.authors ?? [], w.agent), readers: prev?.readers ?? [],
          pushedTo: [...new Set([...(prev?.pushedTo ?? []), ...w.notified])], derivedFrom: w.derived_from ?? [],
          keywords: w.keywords ?? [], supersedes: w.superseded ?? prev?.supersedes, supersededBy: prev?.supersededBy,
        } };
        if (w.superseded && memories[w.superseded]) memories[w.superseded] = { ...memories[w.superseded], supersededBy: w.memory_id };
        const memWriteLat = { ...s.memWriteLat, [w.memory_id]: (s.memWriteLat[w.memory_id] ?? 0) + wLat };
        const commit: Commit = { seq: seq++, memoryId: w.memory_id, decision: w.decision, turn: w.turn, text: w.text,
          original: w.original, notified: w.notified, superseded: w.superseded };
        const commits = { ...s.commits, [w.agent]: [...(s.commits[w.agent] ?? []), commit].slice(-MAX_COMMITS) };
        let flows = s.contextFlows;
        const perPushLat = w.notified.length > 0 ? wLat / w.notified.length : 0;
        for (const n of w.notified) {
          flows = addFlow(flows, w.agent, n, { memoryId: w.memory_id, via: "push", turn: w.turn, tokens: w.tokens, transferS: perPushLat });
        }
        const curAg = s.agents[w.agent] ?? blankAgent();

        set({
          counts, packets, memories, memWriteLat, commits, contextFlows: flows, messages: log(wm),
          writeTotalS: s.writeTotalS + wLat,
          hubPulse: { at: t + 800, color: decisionColor(w.decision) },
          agents: agentPatch(w.agent, {
            status: "writing", since: t, writes: curAg.writes + 1,
            writeLatencyS: curAg.writeLatencyS + wLat, lastText: w.text, lastMemory: w.memory_id,
          }),
          feed: feed({ turn: w.turn, kind: "write", agent: w.agent, text: `${w.text}${wLat > 0 ? ` · ${fmtDuration(wLat)}` : ""}`, tag: w.decision.toUpperCase(), tagColor: decisionColor(w.decision), memoryId: w.memory_id }),
        });
        break;
      }
      case "read": {
        const r = m as unknown as ReadMsg;
        const rLat = Number(r.latency_s ?? 0);
        const rm = newMsg({ turn: r.turn, kind: "read", from: "hub", to: r.agent, title: `${r.memory_ids.length} facts`,
          text: r.memory_ids.map((id) => `[${id}] ${s.memories[id]?.text ?? ""}`.trim()).join("\n") || "No facts matched",
          memoryIds: r.memory_ids, tokens: r.tokens_used, color: "#fbbf24" });
        const packets = [...s.packets];
        r.memory_ids.slice(0, 5).forEach((_, i) => packets.push({ ...packet("hub", r.agent, "#fbbf24", 1200), born: t + i * 120,
          ...(i === 0 ? { label: `${r.memory_ids.length} facts · ${r.tokens_used} tok`, msg: rm.id } : {}) }));
        const memories = { ...s.memories };
        let flows = s.contextFlows;
        const authorMems = new Map<string, string[]>();
        for (const id of r.memory_ids) {
          const mi = memories[id];
          if (!mi) continue;
          memories[id] = { ...mi, readers: addUnique(mi.readers, r.agent) };
          for (const author of mi.authors) {
            if (author !== r.agent) {
              authorMems.set(author, [...(authorMems.get(author) ?? []), id]);
            }
          }
        }
        const nAuthors = Math.max(1, authorMems.size);
        for (const [author, ids] of authorMems.entries()) {
          ids.forEach((id, idx) => {
            flows = addFlow(flows, author, r.agent, {
              memoryId: id, via: "read", turn: r.turn, tokens: r.tokens_used,
              transferS: idx === 0 ? rLat / nAuthors : 0,
            });
          });
        }
        const curAg = s.agents[r.agent] ?? blankAgent();
        set({
          packets, memories, contextFlows: flows, lastRead: { ...s.lastRead, [r.agent]: r }, messages: log(rm),
          readTotalS: s.readTotalS + rLat,
          agents: agentPatch(r.agent, {
            status: "reading", since: t, reads: curAg.reads + 1,
            readLatencyS: curAg.readLatencyS + rLat, lastDelivered: r.memory_ids,
          }),
          feed: feed({ turn: r.turn, kind: "read", agent: r.agent, text: `${r.memory_ids.length} facts delivered, ${r.tokens_used} tokens${rLat > 0 ? ` · ${fmtDuration(rLat)}` : ""}${r.fallback ? ` (${r.fallback} fallback)` : ""}`, tag: "READ", tagColor: "#fbbf24" }),
        });
        break;
      }
      case "compress_context": {
        const ag = m.agent as string;
        const cLat = Number(m.compression_latency_s ?? 0);
        const ids = (m.memory_ids as string[] | undefined) ?? [];
        const authors = new Set<string>();
        for (const id of ids) {
          for (const auth of s.memories[id]?.authors ?? []) {
            if (auth !== ag) authors.add(auth);
          }
        }
        let flows = s.contextFlows;
        const share = authors.size > 0 ? cLat / authors.size : 0;
        for (const auth of authors) {
          flows = addFlow(flows, auth, ag, { compressS: share, transferS: share, turn: m.turn as number });
        }
        const curAg = s.agents[ag] ?? blankAgent();
        set({
          compressTotalS: s.compressTotalS + cLat,
          contextFlows: flows,
          agents: agentPatch(ag, { compressLatencyS: curAg.compressLatencyS + cLat }),
        });
        break;
      }
      case "context_flow": {
        // Explicit hand-off (Diagnosis -> Report): the memory goes straight into the receiver's prompt.
        const from = m.from as string, to = m.to as string;
        const gapS = Number(m.handoff_gap_s ?? 0);
        let flows = s.contextFlows;
        const memories = { ...s.memories };
        const ids = (m.memory_ids as string[] | undefined) ?? [];
        ids.forEach((id, idx) => {
          flows = addFlow(flows, from, to, {
            memoryId: id, via: "handoff", turn: m.turn as number, tokens: m.tokens as number,
            transferS: idx === 0 ? gapS : 0,
          });
          if (memories[id]) memories[id] = { ...memories[id], readers: addUnique(memories[id].readers, to) };
        });
        const htext = ids.map((id) => s.memories[id]?.text).filter(Boolean).join("\n") || ids.join(", ");
        const hm = newMsg({ turn: m.turn as number, kind: "handoff", from, to, title: "Hand-off", text: htext,
          memoryIds: ids, tokens: m.tokens as number, color: "#f472b6" });
        set({ contextFlows: flows, memories, handoffTotalS: s.handoffTotalS + gapS, messages: log(hm),
          packets: [...s.packets, ...relay(from, to, "#f472b6", short(htext, 40), hm.id)] });
        break;
      }
      case "llm_start": {
        const a = m.agent as string;
        set({ agents: agentPatch(a, { status: "thinking", since: t, provider: m.provider as string }) });
        break;
      }
      case "llm": {
        const l = m as unknown as LlmMsg;
        const lLat = Number(l.latency_s ?? 0);
        const rd = s.lastRead[l.agent];
        const fullCall = rd ? l.input_tokens - rd.tokens_used + rd.full_history_tokens : l.input_tokens;
        const graphCum = s.graphCum + l.input_tokens;
        const fullCum = s.fullCum + Math.max(fullCall, l.input_tokens);
        const a = s.agents[l.agent] ?? blankAgent();
        set({
          graphCum, fullCum, llmTotalS: s.llmTotalS + lLat,
          tokens: [...s.tokens, { call: s.tokens.length + 1, graph: graphCum, full: fullCum }],
          agents: agentPatch(l.agent, {
            status: "idle", since: t, calls: a.calls + 1,
            inputTokens: a.inputTokens + l.input_tokens,
            llmLatencyS: a.llmLatencyS + lLat, provider: l.provider,
          }),
          feed: feed({ turn: l.turn, kind: "llm", agent: l.agent, text: l.error ? `error: ${l.error}` :
              `${l.provider ?? "?"} · ${l.input_tokens} in / ${l.output_tokens ?? 0} out · ${fmtDuration(lLat)}${l.tool_calls ? " · tool call" : ""}`,
            tag: l.error ? "ERROR" : "LLM", tagColor: l.error ? "#f87171" : "#a78bfa" }),
        });
        break;
      }
      case "pipeline_step": {
        const ag = (m.agent as string) || "hub";
        const stepLat = Number(m.step_latency_s ?? m.turn_latency_s ?? 0);
        const pipeLat = Number(m.pipeline_latency_s ?? (s.pipelineLatencyS + stepLat));
        const turnLat = Number(m.turn_latency_s ?? stepLat);
        const gapS = Number(m.handoff_gap_s ?? 0);
        const senderTurnS = Number(m.sender_turn_latency_s ?? 0);
        const step: PipelineStep = {
          seq: seq++,
          node: String(m.node ?? "step"),
          agent: ag,
          turn: Number(m.turn ?? s.turn),
          eventId: m.event_id as string | undefined,
          memoryId: m.memory_id as string | undefined,
          replay: Boolean(m.replay),
          stepLatencyS: stepLat,
          pipelineLatencyS: pipeLat,
          readLatencyS: Number(m.read_latency_s ?? 0),
          compressionLatencyS: Number(m.compression_latency_s ?? 0),
          llmLatencyS: Number(m.llm_latency_s ?? 0),
          writeLatencyS: Number(m.write_latency_s ?? 0),
          handoffGapS: gapS,
        };
        let flows = s.contextFlows;
        const authorsRead = (m.authors_read as Record<string, string[]> | undefined) ?? {};
        for (const [auth, mids] of Object.entries(authorsRead)) {
          if (!auth || auth === ag) continue;
          const isHandoff = auth === "diagnosis" && ag === "report";
          const sLat = isHandoff && senderTurnS > 0
            ? senderTurnS
            : [...new Set(mids)].reduce((acc, mid) => acc + (s.memWriteLat[mid] ?? 0), 0);
          flows = addFlow(flows, auth, ag, {
            turn: step.turn,
            senderS: sLat,
            receiverS: turnLat,
            hopS: sLat + (isHandoff ? gapS : 0) + turnLat,
            activeHop: 1,
          });
        }
        const patch: Partial<State> = {
          pipelineLatencyS: pipeLat,
          pipelineSteps: [...s.pipelineSteps, step].slice(-300),
          contextFlows: flows,
        };
        if (ag !== "hub") {
          const curAg = s.agents[ag] ?? blankAgent();
          patch.agents = agentPatch(ag, { turnLatencyS: curAg.turnLatencyS + turnLat });
        }
        set(patch);
        break;
      }
      case "maintain":
        set({ feed: feed({ turn: s.turn, kind: "maintain", text: `maintenance: ${m.archived} archived, ${m.keywords_merged} keywords merged`, tag: "MAINT", tagColor: "#64748b" }) });
        break;
      case "answer": {
        const a = m as unknown as AnswerMsg;
        const am = newMsg({ turn: a.turn, kind: "answer", from: "report", to: "user", title: a.correct ? "Correct" : "Incorrect",
          text: reportLine(parseReport(JSON.stringify(a.report)) ?? { ...a.report }), memoryIds: [a.report_memory_id],
          color: a.correct ? "#4ade80" : "#f87171" });
        set({ answers: [...s.answers, a], question: undefined, messages: log(am),
          feed: feed({ turn: a.turn, kind: "answer", agent: "report", text: `${a.report.machine}: ${a.report.root_cause} (expected ${a.gold.root_cause})`,
            tag: a.correct ? "CORRECT" : "WRONG", tagColor: a.correct ? "#4ade80" : "#f87171", memoryId: a.report_memory_id }) });
        break;
      }
      case "route": {                       // the Control Room (Supervisor) picked a pipeline
        const first: Record<string, string> = { diagnosis: "diagnosis", quality: "spc", traceability: "traceability", predictive: "predictive" };
        const to = first[m.route as string] ?? "diagnosis";
        const qm = newMsg({ turn: m.turn as number, kind: "route", from: "supervisor", to, title: `Route · ${m.route}`,
          text: `${s.question?.text ? `"${s.question.text}" ` : ""}sent to ${m.route}${m.method === "rules" ? " (keyword rules)" : ""}`,
          color: "#fb7185" });
        set({ packets: [...s.packets, ...relay("supervisor", to, "#fb7185", `→ ${m.route}`, qm.id)], messages: log(qm),
          feed: feed({ turn: m.turn as number, kind: "route", agent: "supervisor", text: `routed to ${m.route}${m.method === "rules" ? " (keyword rules)" : ""}`,
            tag: "ROUTE", tagColor: "#fb7185" }) });
        break;
      }
      case "task": {
        const k = m as unknown as TaskMsg;
        const shown = k.agent === "spc" ? `traced to ${k.parsed.machine || "?"} (expected ${k.gold.source_machine})`
          : k.agent === "traceability" ? `lots ${(k.parsed.lots ?? []).join(", ") || "none"} (expected ${(k.gold.lots ?? []).join(", ")})`
          : k.answer;
        const km = newMsg({ turn: k.turn, kind: "task", from: k.agent, to: "user", title: k.correct ? "Correct" : "Incorrect",
          text: shown, memoryIds: [k.memory_id], color: k.correct ? "#4ade80" : "#f87171" });
        set({ tasks: [...s.tasks, k], question: k.agent === "spc" ? s.question : undefined, messages: log(km),
          feed: feed({ turn: k.turn, kind: "task", agent: k.agent, text: shown, tag: k.correct ? "CORRECT" : "WRONG",
            tagColor: k.correct ? "#4ade80" : "#f87171", memoryId: k.memory_id }) });
        break;
      }
      case "playback":
        set({ paused: Boolean(m.paused) });
        break;
      case "done": {
        const donePipe = typeof m.pipeline_latency_s === "number" ? m.pipeline_latency_s : s.pipelineLatencyS;
        set({ wsStatus: (m.status as Status) ?? "done", finishedAt: t, starting: false, pipelineLatencyS: donePipe, paused: false });
        break;
      }
      case "error":
        set({ wsStatus: "error", error: m.message as string, starting: false });
        break;
    }
  },
}));

// Agents fall back to idle a moment after their last action, so the floor calms down between events.
export function settleAgents() {
  const s = useStore.getState();
  const t = now();
  let changed = false;
  const agents = { ...s.agents };
  for (const [k, a] of Object.entries(agents)) {
    if (a.status !== "idle" && a.status !== "thinking" && t - a.since > 1600) { agents[k] = { ...a, status: "idle" }; changed = true; }
  }
  const packets = s.packets.filter((p) => t - p.born < p.duration + 100);
  if (changed || packets.length !== s.packets.length) s.set({ agents, packets });
}
