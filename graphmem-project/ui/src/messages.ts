import { zoneFor } from "./layout";

// One thing that moved between two parties during a run, with its actual content.
export type MsgKind = "question" | "route" | "write" | "read" | "handoff" | "answer" | "task";

export interface Msg {
  id: number;
  turn: number;
  kind: MsgKind;
  from: string;              // agent id, "hub" (shared memory) or "user" (plant manager)
  to: string;
  title: string;             // short label, e.g. "CREATE M47" or "5 facts"
  text: string;              // what was actually sent
  original?: string;         // for writes: the message before compression
  memoryIds?: string[];
  pushedTo?: string[];       // for writes: agents whose inbox received it
  tokens?: number;
  origTokens?: number;
  color: string;
}

export const KIND_META: Record<MsgKind, { label: string; color: string; verb: string }> = {
  question: { label: "Question", color: "#f472b6", verb: "asks" },
  route: { label: "Route", color: "#fb7185", verb: "routes to" },
  write: { label: "Write", color: "#2ee6d0", verb: "stores in" },
  read: { label: "Read", color: "#fbbf24", verb: "delivers to" },
  handoff: { label: "Hand-off", color: "#f472b6", verb: "hands off to" },
  answer: { label: "Answer", color: "#4ade80", verb: "answers" },
  task: { label: "Answer", color: "#4ade80", verb: "answers" },
};

export function who(id: string): string {
  if (id === "hub") return "Shared memory";
  if (id === "user") return "Plant manager";
  return zoneFor(id).name;
}

export function whoColor(id: string): string {
  if (id === "hub") return "#2ee6d0";
  if (id === "user") return "#e8f0fa";
  return zoneFor(id).color;
}

export const short = (s: string, n = 46) => {
  const t = (s ?? "").replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
};
