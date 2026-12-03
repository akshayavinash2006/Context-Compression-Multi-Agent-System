import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { KIND_META, who, whoColor, type Msg, type MsgKind } from "../messages";
import { useStore } from "../store";

const FILTERS: { id: string; label: string; kinds: MsgKind[] | null }[] = [
  { id: "all", label: "All", kinds: null },
  { id: "agents", label: "Between agents", kinds: ["question", "route", "handoff", "answer", "task"] },
  { id: "memory", label: "Memory", kinds: ["write", "read"] },
];

function Party({ id }: { id: string }) {
  return <span className="party" style={{ color: whoColor(id) }}>{who(id)}</span>;
}

function Row({ m, open, onToggle }: { m: Msg; open: boolean; onToggle: () => void }) {
  const set = useStore((s) => s.set);
  const meta = KIND_META[m.kind];
  const changed = m.original && m.original.trim() !== m.text.trim();
  return (
    <motion.li layout="position" initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}
      className={`msg ${open ? "open" : ""}`} style={{ ["--c" as string]: m.color }}
      onMouseEnter={() => set({ focusMsg: m.id })} onMouseLeave={() => set({ focusMsg: undefined })}>
      <button className="msg-head" onClick={onToggle} aria-expanded={open}>
        <span className="msg-turn">t{m.turn}</span>
        <span className="msg-route"><Party id={m.from} /><i>{meta.verb}</i><Party id={m.to} /></span>
        <span className="msg-tag">{m.title}</span>
      </button>
      <p className="msg-text">{m.text}</p>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div className="msg-more" initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}>
            {changed && (
              <div className="msg-block">
                <span className="label">Original message (before compression)</span>
                <p>{m.original}</p>
              </div>
            )}
            {m.kind === "write" && m.tokens !== undefined && (
              <p className="muted small">{m.tokens} tokens stored{m.origTokens ? ` (from ${m.origTokens})` : ""}</p>
            )}
            {m.kind === "read" && m.tokens !== undefined && <p className="muted small">{m.tokens} tokens put into the prompt</p>}
            {m.pushedTo && m.pushedTo.length > 0 && (
              <p className="muted small">Also pushed to the inbox of {m.pushedTo.map(who).join(", ")}</p>
            )}
            {m.memoryIds && m.memoryIds.length > 0 && (
              <div className="chips">{m.memoryIds.map((id) => <code key={id} className="chip link" onClick={() => set({ openMemory: id })}>{id}</code>)}</div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </motion.li>
  );
}

// What moved between whom, with the actual content. Hover a row to see its route on the floor.
export function MessageLog() {
  const messages = useStore((s) => s.messages);
  const [filter, setFilter] = useState("all");
  const [open, setOpen] = useState<number>();
  const kinds = FILTERS.find((f) => f.id === filter)?.kinds;
  const rows = kinds ? messages.filter((m) => kinds.includes(m.kind)) : messages;
  return (
    <section className="card glass msglog">
      <header className="card-head">
        <h2>Message log</h2>
        <span className="muted">{messages.length}</span>
      </header>
      <div className="msg-filters">
        {FILTERS.map((f) => (
          <button key={f.id} className={filter === f.id ? "on" : ""} onClick={() => setFilter(f.id)}>{f.label}</button>
        ))}
      </div>
      <ul className="msg-list">
        {rows.length === 0 && <li className="muted msg-empty">{messages.length ? "Nothing of this kind yet." : "Start a run. Every message between agents and memory appears here with its content."}</li>}
        {rows.slice(0, 80).map((m) => <Row key={m.id} m={m} open={open === m.id} onToggle={() => setOpen(open === m.id ? undefined : m.id)} />)}
      </ul>
      <p className="msg-hint">Hover a message to light up its route · click to expand</p>
    </section>
  );
}
