"""Side-by-side comparison of agent communication methods: prompt vs MCP vs token protocol.

python -m eval.run_experiment --conditions graph,graph:mcp,graph:token,full,full:mcp,full:token \
       --scenarios data/scenarios/dev --preset mock --out results/comm_mock
python -m eval.compare_comm results/comm_mock

Writes comm_comparison.csv, comm_comparison.md and plots/comm_comparison.png into the directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.metrics import per_run_table  # noqa: E402

METHODS = ["prompt", "mcp", "token"]
COLORS = {"prompt": "#4C72B0", "mcp": "#DD8452", "token": "#55A868"}
COLUMNS = {   # metric -> (label, format)
    "accuracy": ("Accuracy", "{:.2f}"),
    "multihop_acc": ("Multi-hop acc.", "{:.2f}"),
    "tokens_per_task": ("Input tokens / scenario", "{:,.0f}"),
    "output_tokens": ("Output tokens / scenario", "{:,.0f}"),
    "tokens_per_question": ("Tokens / question", "{:,.0f}"),
    "calls_per_question": ("LLM calls / question", "{:.2f}"),
    "latency_per_question_s": ("Latency / question (s)", "{:.2f}"),
    "context_tokens_per_turn": ("Context tokens / turn", "{:.0f}"),
    "citation_rate": ("Citation rate", "{:.2f}"),
    "unnecessary_context": ("Unused context", "{:.2f}"),
    "trace_recall": ("Trace recall", "{:.2f}"),
    "mcp_requests": ("MCP requests / scenario", "{:.1f}"),
    "code_saving": ("Saving from codes", "{:.0%}"),
    "legend_tokens_per_turn": ("Legend tokens / turn", "{:.1f}"),
}
PLOTS = ["accuracy", "tokens_per_task", "tokens_per_question", "calls_per_question",
         "latency_per_question_s", "context_tokens_per_turn"]


def backend_of(cond: str) -> str:
    name, _, mods = cond.partition(":")
    rest = [m for m in mods.split("+") if m and m not in METHODS]
    return name + (":" + "+".join(rest) if rest else "")


def comparison(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "per_run.csv") if (out / "per_run.csv").exists() else per_run_table(out)
    if "comm" not in df:
        df["comm"] = "prompt"
    df["comm"] = df["comm"].fillna("prompt")
    df["backend"] = df["condition"].map(backend_of)
    cols = [c for c in COLUMNS if c in df]
    table = df.groupby(["backend", "comm"])[cols].mean()
    table["runs"] = df.groupby(["backend", "comm"]).size()
    table = table.reset_index()
    table["_order"] = table["comm"].map({m: i for i, m in enumerate(METHODS)})
    return table.sort_values(["backend", "_order"]).drop(columns="_order").set_index(["backend", "comm"])


def to_markdown(table: pd.DataFrame) -> str:
    cols = [c for c in COLUMNS if c in table and table[c].notna().any() and (table[c] != 0).any()]
    head = "| Memory | Method | " + " | ".join(COLUMNS[c][0] for c in cols) + " | Runs |"
    lines = [head, "|" + "---|" * (len(cols) + 3)]
    for (backend, comm), row in table.iterrows():
        cells = [("–" if pd.isna(row[c]) else COLUMNS[c][1].format(row[c])) for c in cols]
        lines.append(f"| {backend} | {comm} | " + " | ".join(cells) + f" | {int(row['runs'])} |")
    return "\n".join(lines)


def plot(table: pd.DataFrame, path: Path):
    metrics = [m for m in PLOTS if m in table]
    backends = list(dict.fromkeys(table.index.get_level_values(0)))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    width = 0.8 / len(METHODS)
    x = np.arange(len(backends))
    for ax, m in zip(axes.flat, metrics):
        for i, comm in enumerate(METHODS):
            vals = [table[m].get((b, comm), np.nan) for b in backends]
            ax.bar(x + (i - 1) * width, vals, width, label=comm, color=COLORS[comm])
        ax.set_xticks(x, backends)
        ax.set_title(COLUMNS[m][0])
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="method", loc="lower center", ncol=len(METHODS), frameon=False)
    fig.suptitle("Agent communication methods: prompt (push) vs MCP (pull) vs token protocol (coded)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="experiment directory (from eval.run_experiment)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    table = comparison(out)
    table.to_csv(out / "comm_comparison.csv")
    md = to_markdown(table)
    (out / "comm_comparison.md").write_text(md + "\n", encoding="utf-8")
    plot(table, out / "plots" / "comm_comparison.png")
    print(md)
    print(f"\nwritten: {out / 'comm_comparison.csv'}, {out / 'comm_comparison.md'}, "
          f"{out / 'plots' / 'comm_comparison.png'}")


if __name__ == "__main__":
    main()
