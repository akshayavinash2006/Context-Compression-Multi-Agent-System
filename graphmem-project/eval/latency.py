"""Whole-pipeline and inter-agent communication latency analysis, plots, and results.md."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.metrics import KEY, group, read_jsonl  # noqa: E402


def _infer_memory_authors(key: tuple, decisions: list[dict], steps: list[dict],
                          turns: list[dict], scenario: dict) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Map memory_id -> list of writer agents and memory_id -> write_latency_s."""
    authors: dict[str, list[str]] = {}
    write_lat: dict[str, float] = {}

    for st in steps:
        mid = st.get("memory_id")
        ag = st.get("agent")
        if mid and ag:
            authors.setdefault(mid, [])
            if ag not in authors[mid]:
                authors[mid].append(ag)
            write_lat[mid] = write_lat.get(mid, 0.0) + float(st.get("write_latency_s") or 0.0)

    for d in decisions:
        mid = d.get("memory_id")
        ag = d.get("agent")
        if mid and ag:
            authors.setdefault(mid, [])
            if ag not in authors[mid]:
                authors[mid].append(ag)
            if not steps:
                write_lat[mid] = write_lat.get(mid, 0.0) + float(d.get("latency_s") or 0.0)

    for t in turns:
        mid = t.get("memory_id")
        ag = t.get("agent")
        if mid and ag:
            authors.setdefault(mid, [])
            if ag not in authors[mid]:
                authors[mid].append(ag)
            if mid not in write_lat:
                write_lat[mid] = float(t.get("write_latency_s") or 0.0)

    # Reconstruct flat-store replay writes (e.g. full/window/vector) when decisions/steps are absent
    if not steps and not decisions and scenario:
        turn_by_ev_agent = {(t.get("event_id"), t.get("agent")): t for t in turns}
        seq_idx = 0
        for ev in scenario.get("events", []):
            if ev.get("type") != "question":
                seq_idx += 1
                mid = f"M{seq_idx}"
                src = ev.get("source_agent") or "sensor"
                authors.setdefault(mid, [src])
                write_lat.setdefault(mid, 0.0)
            else:
                for role in ("diagnosis", "report"):
                    t_rec = turn_by_ev_agent.get((ev.get("id"), role))
                    if t_rec and t_rec.get("memory_id"):
                        seq_idx = max(seq_idx + 1, int(str(t_rec["memory_id"]).lstrip("M") or (seq_idx + 1)))
                        authors.setdefault(t_rec["memory_id"], [role])
                        write_lat.setdefault(t_rec["memory_id"], float(t_rec.get("write_latency_s") or 0.0))

    return authors, write_lat


def analyze_directory(out: str | Path) -> dict:
    """Compute whole-pipeline, per-agent, and pairwise inter-agent latency breakdowns."""
    out = Path(out)
    scenarios_path = out / "scenarios.json"
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8")) if scenarios_path.exists() else {}

    logs = {
        n: group(read_jsonl(out / f"{n}.jsonl"))
        for n in ("calls", "turns", "pipeline_steps", "decisions", "runs", "answers")
    }
    keys = sorted(set(logs["runs"]) | set(logs["calls"]) | set(logs["turns"]))

    pipeline_rows: list[dict] = []
    agent_rows: list[dict] = []
    comm_rows: list[dict] = []

    for k in keys:
        cond, sid, seed = k
        calls = logs["calls"].get(k, [])
        turns = logs["turns"].get(k, [])
        steps = logs["pipeline_steps"].get(k, [])
        decisions = logs["decisions"].get(k, [])
        runs = logs["runs"].get(k, [])
        sc = scenarios.get(sid, {})

        wall_s = float((runs[0] if runs else {}).get("wall_s") or 0.0)
        llm_s = float(sum(float(c.get("latency_s") or 0.0) for c in calls))
        comp_s = float(sum(float(t.get("compression_latency_s") or 0.0) for t in turns))
        read_s = float(sum(float(t.get("read_latency_s") or 0.0) for t in (steps or turns)))
        if steps:
            write_s = float(sum(float(st.get("write_latency_s") or 0.0) for st in steps))
        elif decisions:
            write_s = float(sum(float(d.get("latency_s") or 0.0) for d in decisions))
        else:
            write_s = float(sum(float(t.get("write_latency_s") or 0.0) for t in turns))
        handoff_gap_s = float(sum(float(t.get("handoff_gap_s") or 0.0) for t in turns))
        non_llm_s = max(0.0, wall_s - llm_s) if wall_s > 0 else (comp_s + read_s + write_s + handoff_gap_s)

        # For legacy logs recorded before per-op write/read timers, distribute measured memory wall overhead
        # across the recorded writes and reads so transfer latencies reflect actual measured runtime.
        n_writes_total = len(steps) if steps else (len(decisions) if decisions else (
            sum(1 for e in sc.get("events", []) if e.get("type") != "question") + len(turns)
        ))
        n_reads_total = len(turns)
        legacy_unattributed_s = max(0.0, non_llm_s - comp_s - read_s - write_s - handoff_gap_s)
        est_op_s = 0.0
        if write_s == 0.0 and read_s == 0.0 and legacy_unattributed_s > 0 and (n_writes_total + n_reads_total) > 0:
            est_op_s = legacy_unattributed_s / (n_writes_total + n_reads_total)
            write_s = est_op_s * n_writes_total
            read_s = est_op_s * n_reads_total

        other_overhead_s = max(0.0, non_llm_s - comp_s - read_s - write_s)

        pipeline_rows.append({
            "condition": cond, "scenario": sid, "seed": seed,
            "wall_s": wall_s,
            "llm_s": llm_s,
            "compression_s": comp_s,
            "read_s": read_s,
            "write_s": write_s,
            "non_llm_s": non_llm_s,
            "overhead_s": other_overhead_s,
        })

        # Per-agent latency aggregation
        by_agent: dict[str, dict] = defaultdict(lambda: {
            "calls": 0, "llm_s": 0.0, "compression_s": 0.0, "read_s": 0.0, "write_s": 0.0, "turns": 0, "writes": 0
        })
        for c in calls:
            ag = c.get("agent") or "unknown"
            by_agent[ag]["calls"] += 1
            by_agent[ag]["llm_s"] += float(c.get("latency_s") or 0.0)
        for t in turns:
            ag = t.get("agent") or "unknown"
            by_agent[ag]["turns"] += 1
            by_agent[ag]["compression_s"] += float(t.get("compression_latency_s") or 0.0)
            by_agent[ag]["read_s"] += float(t.get("read_latency_s") or 0.0)
            if not steps and not decisions:
                by_agent[ag]["write_s"] += float(t.get("write_latency_s") or 0.0)
        for st in steps:
            ag = st.get("agent") or "unknown"
            by_agent[ag]["writes"] += 1
            by_agent[ag]["write_s"] += float(st.get("write_latency_s") or 0.0)
        if not steps:
            for d in decisions:
                ag = d.get("agent") or "unknown"
                by_agent[ag]["writes"] += 1
                by_agent[ag]["write_s"] += float(d.get("latency_s") or 0.0)

        for ag, m in sorted(by_agent.items()):
            total_ag = m["llm_s"] + m["compression_s"] + m["read_s"] + m["write_s"]
            agent_rows.append({
                "condition": cond, "scenario": sid, "seed": seed, "agent": ag,
                "calls": m["calls"], "turns": m["turns"], "writes": m["writes"],
                "llm_s": m["llm_s"],
                "mean_call_s": m["llm_s"] / m["calls"] if m["calls"] else 0.0,
                "compression_s": m["compression_s"],
                "read_s": m["read_s"],
                "write_s": m["write_s"],
                "total_s": total_ag,
            })

        # Inter-agent communication latencies (directed edges from_agent -> to_agent)
        authors, mem_write_lat = _infer_memory_authors(k, decisions, steps, turns, sc)
        if est_op_s > 0:
            for mid_k in authors:
                if mem_write_lat.get(mid_k, 0.0) <= 0.0:
                    mem_write_lat[mid_k] = est_op_s
        # Map (event_id, agent) -> active turn latency (llm + read + compress + write)
        turn_total_by_ev_ag: dict[tuple, float] = {}
        calls_by_ev_ag: dict[tuple, float] = defaultdict(float)
        for c in calls:
            calls_by_ev_ag[(c.get("event_id"), c.get("agent"))] += float(c.get("latency_s") or 0.0)
        for t in turns:
            ek = (t.get("event_id"), t.get("agent"))
            t_tot = float(t.get("turn_latency_s") or 0.0)
            if t_tot <= 0:
                t_tot = (calls_by_ev_ag.get(ek, 0.0)
                         + float(t.get("read_latency_s") or 0.0)
                         + float(t.get("compression_latency_s") or 0.0)
                         + float(t.get("write_latency_s") or 0.0))
            turn_total_by_ev_ag[ek] = t_tot

        edges: dict[tuple[str, str], dict] = defaultdict(lambda: {
            "push_events": 0, "read_events": 0, "handoff_events": 0,
            "memories": set(), "cited": set(), "via": set(),
            "transfer_s": 0.0, "compression_s": 0.0,
            "sender_s": 0.0, "receiver_s": 0.0, "hop_s": 0.0, "active_hops": 0,
        })

        # 1) Proactive push notifications on write
        push_sources = steps if steps else decisions
        for item in push_sources:
            src = item.get("agent")
            mid = item.get("memory_id")
            raw_w = float(item.get("write_latency_s") if "write_latency_s" in item else (item.get("latency_s") or 0.0))
            w_lat = raw_w if raw_w > 0 else est_op_s
            notified_list = list(item.get("notified") or [])
            per_dst_w = w_lat / max(1, len(notified_list))
            for dst in notified_list:
                if not src or not dst or src == dst:
                    continue
                e = edges[(src, dst)]
                e["push_events"] += 1
                e["via"].add("push")
                if mid:
                    e["memories"].add(mid)
                e["transfer_s"] += per_dst_w

        # 2) Context reads & explicit diagnosis -> report handoffs on agent turns
        for t in turns:
            dst = t.get("agent")
            ev_id = t.get("event_id")
            if not dst:
                continue
            delivered = list(t.get("delivered") or [])
            cited_set = set(t.get("cited") or [])
            raw_r = float(t.get("read_latency_s") or 0.0)
            r_lat = raw_r if raw_r > 0 else est_op_s
            c_lat = float(t.get("compression_latency_s") or 0.0)
            h_gap = float(t.get("handoff_gap_s") or 0.0)
            recv_turn_s = turn_total_by_ev_ag.get((ev_id, dst), 0.0)

            # Group delivered memories by source author
            src_mems: dict[str, list[str]] = defaultdict(list)
            if t.get("authors_read"):
                for auth, mids in t["authors_read"].items():
                    if auth != dst:
                        src_mems[auth].extend(mids)
            else:
                for mid in delivered:
                    for auth in authors.get(mid, []):
                        if auth != dst:
                            src_mems[auth].append(mid)

            n_srcs = max(1, len(src_mems))
            for src, mids in src_mems.items():
                e = edges[(src, dst)]
                is_handoff = (src == "diagnosis" and dst == "report")
                if is_handoff:
                    e["handoff_events"] += 1
                    e["via"].add("handoff")
                e["read_events"] += 1
                e["via"].add("read")
                for m in mids:
                    e["memories"].add(m)
                    if m in cited_set:
                        e["cited"].add(m)
                share_transfer = (r_lat + c_lat) / n_srcs + (h_gap if is_handoff else 0.0)
                e["transfer_s"] += share_transfer
                e["compression_s"] += c_lat / n_srcs
                sender_s = turn_total_by_ev_ag.get((ev_id, src), sum(mem_write_lat.get(m, 0.0) for m in set(mids)))
                e["sender_s"] += sender_s
                e["receiver_s"] += recv_turn_s
                e["hop_s"] += sender_s + h_gap + recv_turn_s
                e["active_hops"] += 1

        for (src, dst), e in sorted(edges.items()):
            transfers = e["push_events"] + e["read_events"]
            comm_rows.append({
                "condition": cond, "scenario": sid, "seed": seed,
                "from_agent": src, "to_agent": dst,
                "via": " + ".join(sorted(e["via"])),
                "transfers": transfers,
                "push_events": e["push_events"],
                "read_events": e["read_events"],
                "handoff_events": e["handoff_events"],
                "memories_count": len(e["memories"]),
                "cited_count": len(e["cited"]),
                "transfer_s": round(e["transfer_s"], 6),
                "compression_s": round(e["compression_s"], 6),
                "sender_s": round(e["sender_s"], 6),
                "receiver_s": round(e["receiver_s"], 6),
                "hop_s": round(e["hop_s"] if e["active_hops"] else e["transfer_s"], 6),
                "active_hops": e["active_hops"],
            })

    return {
        "pipeline": pipeline_rows,
        "agents": agent_rows,
        "communications": comm_rows,
    }


def make_latency_plots_and_report(out: str | Path) -> dict:
    """Generate plots/latency.png, plots/agent_comm_latency.png, and results.md."""
    out = Path(out)
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    data = analyze_directory(out)

    pipe_df = pd.DataFrame(data["pipeline"])
    ag_df = pd.DataFrame(data["agents"])
    comm_df = pd.DataFrame(data["communications"])

    if pipe_df.empty:
        return data

    # ---------- Plot 1: Whole-pipeline & per-agent latency (plots/latency.png) ----------
    pipe_cond = pipe_df.groupby("condition", sort=False)[["wall_s", "llm_s", "non_llm_s", "compression_s"]].mean()
    llm_agents = ag_df[ag_df["calls"] > 0] if not ag_df.empty else pd.DataFrame()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left panel: Whole pipeline vs agent LLM breakdown
    ax0 = axes[0]
    conds = list(pipe_cond.index)
    x = np.arange(len(conds))
    series: list[tuple[str, list[float], str]] = []
    palette = ["#38bdf8", "#fb923c", "#a78bfa", "#f472b6", "#facc15"]
    if not llm_agents.empty:
        piv = llm_agents.groupby(["condition", "agent"])["llm_s"].mean().unstack(fill_value=0.0).reindex(conds, fill_value=0.0)
        for idx, ag_name in enumerate(piv.columns):
            series.append((ag_name, list(piv[ag_name].values), palette[idx % len(palette)]))
    series.append(("Non-LLM overhead", list(pipe_cond["non_llm_s"].values), "#94a3b8"))
    series.append(("Pipeline wall time", list(pipe_cond["wall_s"].values), "#22c55e"))

    w = min(0.22, 0.8 / max(1, len(series)))
    offset0 = -(len(series) - 1) * w / 2
    for idx, (label, vals, color) in enumerate(series):
        bars = ax0.bar(x + offset0 + idx * w, vals, width=w, label=label, color=color)
        for b, v in zip(bars, vals):
            if v > 0:
                txt = f"{v:.2f}s" if v >= 0.1 else f"{v * 1000:.0f}ms"
                ax0.text(b.get_x() + b.get_width() / 2, b.get_height(), txt,
                         ha="center", va="bottom", fontsize=7.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels(conds)
    ax0.set_ylabel("Mean latency (seconds)")
    ax0.set_title("Whole-pipeline & per-agent latency")
    ax0.legend(fontsize=8, framealpha=0.9)
    ax0.margins(y=0.14)

    # Right panel: Inter-agent communication hop latency per edge
    ax1 = axes[1]
    if not comm_df.empty:
        active_comm = comm_df[comm_df["active_hops"] > 0].copy()
        target_df = active_comm if not active_comm.empty else comm_df.copy()
        metric_col = "hop_s" if not active_comm.empty else "transfer_s"
        target_df["edge"] = target_df["from_agent"] + " → " + target_df["to_agent"]
        epiv = target_df.groupby(["edge", "condition"])[metric_col].mean().unstack(fill_value=0.0)
        for c in conds:
            if c not in epiv.columns:
                epiv[c] = 0.0
        epiv = epiv[conds]
        y_pos = np.arange(len(epiv.index))
        bh = min(0.36, 0.75 / max(1, len(conds)))
        cond_colors = ["#64748b", "#14b8a6", "#3b82f6", "#f59e0b", "#ec4899"]
        for idx, c in enumerate(conds):
            vals = list(epiv[c].values)
            bars = ax1.barh(y_pos + (idx - (len(conds) - 1) / 2) * bh, vals, height=bh,
                            label=c, color=cond_colors[idx % len(cond_colors)])
            for b, v in zip(bars, vals):
                if v > 0:
                    txt = f" {v:.2f}s" if v >= 0.1 else f" {v * 1000:.1f}ms"
                    ax1.text(b.get_width(), b.get_y() + b.get_height() / 2, txt,
                             va="center", ha="left", fontsize=7.5)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(epiv.index)
        ax1.invert_yaxis()
        ax1.set_xlabel("End-to-end communication hop latency (s)" if not active_comm.empty else "Transfer latency (s)")
        ax1.set_title("Inter-agent communication latency by pair")
        ax1.legend(fontsize=8, framealpha=0.9)
        ax1.margins(x=0.22)
    else:
        ax1.text(0.5, 0.5, "No inter-agent communications recorded", ha="center", va="center")
        ax1.set_axis_off()

    fig.tight_layout()
    fig.savefig(plots / "latency.png", dpi=140)
    plt.close(fig)

    # ---------- Plot 2: Detailed inter-agent communication transfer & hop view ----------
    if not comm_df.empty:
        comm_df_plot = comm_df.copy()
        comm_df_plot["edge"] = comm_df_plot["from_agent"] + " → " + comm_df_plot["to_agent"]
        fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.2))

        # Left: Context compression / transfer overhead in ms
        tpiv = (comm_df_plot.groupby(["edge", "condition"])["transfer_s"].mean().unstack(fill_value=0.0) * 1000.0)
        for c in conds:
            if c not in tpiv.columns:
                tpiv[c] = 0.0
        tpiv = tpiv[conds]
        y_pos = np.arange(len(tpiv.index))
        bh = min(0.36, 0.75 / max(1, len(conds)))
        cond_colors = ["#64748b", "#14b8a6", "#3b82f6", "#f59e0b", "#ec4899"]
        for idx, c in enumerate(conds):
            vals = list(tpiv[c].values)
            bars = axes2[0].barh(y_pos + (idx - (len(conds) - 1) / 2) * bh, vals, height=bh,
                                 label=c, color=cond_colors[idx % len(cond_colors)])
            for b, v in zip(bars, vals):
                if v > 0:
                    axes2[0].text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.2f} ms",
                                  va="center", ha="left", fontsize=7.5)
        axes2[0].set_yticks(y_pos)
        axes2[0].set_yticklabels(tpiv.index)
        axes2[0].invert_yaxis()
        axes2[0].set_xlabel("Memory routing + retrieval + compression (ms)")
        axes2[0].set_title("Inter-agent transfer & compression overhead")
        axes2[0].legend(fontsize=8)
        axes2[0].margins(x=0.25)

        # Right: Receiver processing + end-to-end hop time in seconds
        hpiv = comm_df_plot.groupby(["edge", "condition"])["hop_s"].mean().unstack(fill_value=0.0)
        for c in conds:
            if c not in hpiv.columns:
                hpiv[c] = 0.0
        hpiv = hpiv[conds]
        for idx, c in enumerate(conds):
            vals = list(hpiv[c].values)
            bars = axes2[1].barh(y_pos + (idx - (len(conds) - 1) / 2) * bh, vals, height=bh,
                                 label=c, color=cond_colors[idx % len(cond_colors)])
            for b, v in zip(bars, vals):
                if v > 0:
                    txt = f" {v:.2f} s" if v >= 0.1 else f" {v * 1000:.2f} ms"
                    axes2[1].text(b.get_width(), b.get_y() + b.get_height() / 2, txt,
                                  va="center", ha="left", fontsize=7.5)
        axes2[1].set_yticks(y_pos)
        axes2[1].set_yticklabels(hpiv.index)
        axes2[1].invert_yaxis()
        axes2[1].set_xlabel("End-to-end agent hop latency (s)")
        axes2[1].set_title("End-to-end inter-agent hop latency")
        axes2[1].legend(fontsize=8)
        axes2[1].margins(x=0.25)

        fig2.tight_layout()
        fig2.savefig(plots / "agent_comm_latency.png", dpi=140)
        plt.close(fig2)

    # ---------- Markdown report: results.md ----------
    lines = [
        "# Pipeline & Inter-Agent Latency Results",
        "",
        "Whole-pipeline wall time measures the complete scenario run from first event ingestion to final structured report. "
        "It decomposes into **LLM inference time** per agent, **task-aware context compression**, and **memory write/retrieval/orchestration overhead**. "
        "Inter-agent communication latencies track every directed interaction (`From Agent → To Agent`) across proactive inbox `push`, shared-memory `read`, and direct `diagnosis → report` `handoff`.",
        "",
        "## 1. Whole-pipeline latency",
        "",
        "| Condition | Pipeline wall time (s) | Summed LLM call time (s) | Context compression (ms) | Memory & orchestration overhead (ms) | Non-LLM share (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cond, row in pipe_cond.iterrows():
        wall = row["wall_s"]
        llm = row["llm_s"]
        comp_ms = row["compression_s"] * 1000.0
        mem_orch_ms = max(0.0, row["non_llm_s"] - row["compression_s"]) * 1000.0
        share = (row["non_llm_s"] / wall * 100.0) if wall > 0 else 0.0
        lines.append(f"| {cond} | {wall:.3f} | {llm:.3f} | {comp_ms:.2f} | {mem_orch_ms:.2f} | {share:.2f}% |")

    if "full" in pipe_cond.index and "graph" in pipe_cond.index:
        fw, gw = pipe_cond.loc["full", "wall_s"], pipe_cond.loc["graph", "wall_s"]
        if fw > 0:
            diff = fw - gw
            pct = (diff / fw) * 100.0
            lines.extend([
                "",
                f"> **Whole-pipeline speedup (`graph` vs `full`):** GraphMem completed the full pipeline in **{gw:.3f} s** vs **{fw:.3f} s** "
                f"(**{diff:+.3f} s / {pct:.1f}% faster**), trading ~{(pipe_cond.loc['graph', 'non_llm_s'] - pipe_cond.loc['full', 'non_llm_s']) * 1000:.0f} ms of graph indexing/PPR routing for "
                f"**{pipe_cond.loc['full', 'llm_s'] - pipe_cond.loc['graph', 'llm_s']:.3f} s** of saved LLM inference time.",
            ])

    lines.extend([
        "",
        "## 2. Per-agent latency",
        "",
        "| Condition | Agent | Total LLM time (s) | Mean LLM call (s) | Context compression (ms) | Calls |",
        "|---|---|---:|---:|---:|---:|",
    ])
    if not ag_df.empty:
        ag_agg = ag_df[ag_df["calls"] > 0].groupby(["condition", "agent"], sort=False).agg(
            llm_s=("llm_s", "mean"), mean_call_s=("mean_call_s", "mean"),
            compression_s=("compression_s", "mean"), calls=("calls", "mean")
        ).reset_index()
        for _, r in ag_agg.iterrows():
            lines.append(
                f"| {r['condition']} | {r['agent']} | {r['llm_s']:.3f} | {r['mean_call_s']:.3f} | "
                f"{r['compression_s'] * 1000.0:.2f} | {int(round(r['calls']))} |"
            )

    lines.extend([
        "",
        "## 3. Individual inter-agent communication latencies",
        "",
        "Each row represents a directed communication channel `From Agent → To Agent` observed during execution:",
        "- **Transfer / compression latency (ms):** memory write/push routing, retrieval, handoff gap, and task-aware context compression along that link.",
        "- **Sender turn (s) & Receiver turn (s):** active processing latency of the sending and receiving agents on turns where context crossed that link.",
        "- **End-to-end hop latency (s):** combined `Sender → Memory/Handoff → Receiver` latency for that agent-to-agent interaction.",
        "",
        "| Condition | From → To | Channels (`via`) | Transfers | Memories (cited) | Transfer / compress (ms) | Sender turn (s) | Receiver turn (s) | End-to-end hop (s) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|",
    ])
    if not comm_df.empty:
        comm_agg = comm_df.groupby(["condition", "from_agent", "to_agent", "via"], sort=False).agg(
            transfers=("transfers", "mean"),
            memories_count=("memories_count", "mean"),
            cited_count=("cited_count", "mean"),
            transfer_s=("transfer_s", "mean"),
            sender_s=("sender_s", "mean"),
            receiver_s=("receiver_s", "mean"),
            hop_s=("hop_s", "mean"),
        ).reset_index()
        for _, r in comm_agg.iterrows():
            lines.append(
                f"| {r['condition']} | `{r['from_agent']} → {r['to_agent']}` | {r['via']} | "
                f"{int(round(r['transfers']))} | {int(round(r['memories_count']))} ({int(round(r['cited_count']))}) | "
                f"{r['transfer_s'] * 1000.0:.2f} | {r['sender_s']:.3f} | {r['receiver_s']:.3f} | {r['hop_s']:.3f} |"
            )

    lines.extend([
        "",
        "## Visualizations",
        "",
        "![Whole-pipeline and inter-agent latency](plots/latency.png)",
        "",
        "![Inter-agent transfer overhead and end-to-end hop latency](plots/agent_comm_latency.png)",
        "",
    ])
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    return data
