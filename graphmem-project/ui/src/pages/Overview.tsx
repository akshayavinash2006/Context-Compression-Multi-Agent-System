import { AnimatePresence, motion } from "framer-motion";
import { AgentLens } from "../components/AgentLens";
import { AgentSheet } from "../components/AgentSheet";
import { MessageLog } from "../components/MessageLog";
import { pauseRun, stepRun } from "../api";
import { who } from "../messages";
import { Counter, Spark } from "../components/ui";
import { ZONES } from "../layout";
import { go } from "../router";
import { Factory } from "../scene/Factory";
import { STATUS_COLOR, STATUS_LABEL } from "../status";
import { fmtDuration, useStore } from "../store";

const LEGEND = [["#2ee6d0", "Writing"], ["#fbbf24", "Reading"], ["#a78bfa", "Calling LLM"], ["#4ade80", "Merged"], ["#f87171", "Replaced"]];

// Pause the run, step one event at a time, and see which event is waiting.
function Playback() {
  const { wsStatus, paused, lastEvent } = useStore();
  if (wsStatus !== "running") return null;
  return (
    <div className={`playback ${paused ? "paused" : ""}`}>
      <div className="pb-buttons">
        <button className="btn" onClick={() => pauseRun(!paused)} aria-pressed={paused}>
          {paused ? <><svg viewBox="0 0 24 24"><path d="M7 5v14l12-7z" /></svg>Resume</> : <><svg viewBox="0 0 24 24"><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>Pause</>}
        </button>
        <button className="btn" onClick={stepRun} disabled={!paused} title={paused ? "Process the waiting event, then pause again" : "Pause first to step one event at a time"}>
          <svg viewBox="0 0 24 24"><path d="M6 5v14l9-7zM16 5h3v14h-3z" /></svg>Next event
        </button>
      </div>
      {paused && lastEvent && (
        <p className="pb-note"><b>Waiting:</b> event {lastEvent.turn} from {who(lastEvent.source)}: “{lastEvent.text}”</p>
      )}
    </div>
  );
}

function SceneOverlay() {
  const { cfg, scenarios, turn, totalEvents, question, wsStatus } = useStore();
  const sc = scenarios.find((s) => s.id === cfg.scenario);
  return (
    <>
      <div className="scene-title">
        <span className="eyebrow">{wsStatus === "running" ? "Live shift" : "Plant floor"}</span>
        <h1>{sc ? `Scenario ${sc.id}` : "AutoPlant"}</h1>
        <p>{sc ? `${sc.events} events · ${sc.questions} diagnosis questions` : "Open the Run page to choose options and start a run."}</p>
        {totalEvents > 0 && <p className="turn">Event <b><Counter value={turn} /></b> of {totalEvents}</p>}
      </div>
      <Playback />
      <div className="scene-legend">{LEGEND.map(([c, l]) => <span key={l}><i style={{ background: c, boxShadow: `0 0 8px ${c}` }} />{l}</span>)}</div>
      <AnimatePresence>
        {question && (
          <motion.div className="scene-question" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 16 }}>
            <span className="eyebrow">Now diagnosing</span>
            <p>{question.text}</p>
            <div className="q-bar"><span /></div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}

function Rail() {
  const { tokens, graphCum, fullCum, condition, agents, counts, selectedAgent, pipelineLatencyS, llmTotalS, set } = useStore();
  const saved = fullCum > 0 ? Math.round((1 - graphCum / fullCum) * 100) : 0;
  const pipeS = Math.max(pipelineLatencyS, llmTotalS);
  return (
    <aside className="rail">
      <AnimatePresence mode="wait">
        {selectedAgent ? (
          <AgentSheet key="sheet" id={selectedAgent} onClose={() => set({ selectedAgent: undefined })} />
        ) : (
          <motion.div key="rail" className="rail-stack" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <section className="card glass hero-kpi">
              <span className="eyebrow">Tokens & pipeline latency</span>
              <div className="kpi"><b><Counter value={graphCum} /></b>{fullCum > 0 && condition !== "full" && <em className="delta up">−{saved}%</em>}</div>
              <p className="muted">{fullCum > 0 && condition !== "full" ? <>vs <Counter value={fullCum} /> with full history</> : "Starts counting with the first model call"}</p>
              {pipeS > 0 && <p className="muted">Pipeline latency: <b style={{ color: "var(--accent)" }}>{fmtDuration(pipeS)}</b></p>}
              <Spark values={tokens.map((t) => t.graph)} />
              <div className="rail-links">
                <button className="link-btn" onClick={() => go("analytics")}>Analytics →</button>
                <button className="link-btn" onClick={() => go("latency")}>Latency →</button>
              </div>
            </section>

            <MessageLog />

            <section className="card glass">
              <header className="card-head"><h2>Agents</h2><span className="muted">{counts.active} memories</span></header>
              <ul className="roster">
                {ZONES.map((z) => {
                  const st = agents[z.id]?.status ?? "idle";
                  return (
                    <li key={z.id} onClick={() => set({ selectedAgent: z.id })}>
                      <span className="r-dot" style={{ background: STATUS_COLOR[st], boxShadow: st !== "idle" ? `0 0 10px ${STATUS_COLOR[st]}` : "none" }} />
                      <span className="r-name">{z.name}</span>
                      <span className="r-status" style={{ color: st === "idle" ? undefined : STATUS_COLOR[st] }}>{st === "idle" ? "" : STATUS_LABEL[st]}</span>
                    </li>
                  );
                })}
              </ul>
            </section>

          </motion.div>
        )}
      </AnimatePresence>
    </aside>
  );
}

export function Overview() {
  const selected = useStore((s) => s.selectedAgent);
  return (
    <motion.div className="overview" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: 0.15 } }}>
      <div className={`floor ${selected ? "with-lens" : ""}`}>
        <motion.div className="scene" initial={{ opacity: 0, scale: 0.985 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.6, ease: "easeOut" }}>
          <Factory />
          <SceneOverlay />
        </motion.div>
        <AnimatePresence>{selected && <AgentLens key={selected} id={selected} />}</AnimatePresence>
      </div>
      <Rail />
    </motion.div>
  );
}
