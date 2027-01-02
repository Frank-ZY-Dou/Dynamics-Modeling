"""Plot per-trial differences for the full-coverage force comparison (Fig. 8)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

TASKS = tuple(f"force_{axis}_{sign}" for axis in "xyz" for sign in ("plus", "minus"))


def plot(table: Path, output: Path) -> None:
    with table.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == "test"]
    values = {(r["task"], r["method"]): r for r in rows}
    if len(values) != 12 or len(rows) != len(values):
        raise ValueError("Expected two methods on six pushes")

    ink, rust, gray = "#1c1b19", "#9c351b", "#6c6965"
    plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "mathtext.fontset": "stix", "font.size": 9})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.42, 1.89))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.718, bottom=0.225, wspace=0.16)
    for j, metric in enumerate(("component", "magnitude")):
        ax = axes[j]
        ax.set_title(metric.capitalize(), fontsize=9.3, fontweight="bold", pad=3)
        ax.set_ylim(5.55, -0.55)
        ax.axvline(0, color=ink, linewidth=0.65)
        ax.set_yticks(range(6), ["+X", "−X", "+Y", "−Y", "+Z", "−Z"])
        if j == 0:
            ax.set_xlim(-0.214, 0.025)
            ax.set_xticks([-0.2, -0.15, -0.1, -0.05, 0], ["−.20", "−.15", "−.10", "−.05", "0"])
        else:
            ax.set_xlim(-0.315, 0.37)
            ax.set_xticks([-0.3, -0.15, 0, 0.15, 0.3], ["−.30", "−.15", "0", ".15", ".30"])
        ax.tick_params(axis="x", which="major", length=2.4, width=0.45, labelsize=8.1, pad=2.2, color=gray)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set(color=gray, linewidth=0.5)
        for i, task in enumerate(TASKS):
            our, ref = (values[task, method] for method in ("selected", "released"))
            x = []
            for band in ("weak", "strong"):
                key = f"{band}_{metric}_N"
                x.append(float(our[key]) - float(ref[key]))
            ax.plot(x, [i - 0.14, i + 0.14], lw=0.7, color="#aaa6a2", zorder=1)
            ax.plot(x[0], i - 0.14, "o", ms=4.3, mec=ink, mew=0.8, mfc="white", zorder=2, label=r"$\leq 2$ N")
            ax.plot(x[1], i + 0.14, "D", ms=3.2, mec=rust, mew=0.5, mfc=rust, zorder=3, label=r"$>2$ N")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[:2],
        labels[:2],
        frameon=False,
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(0.985, 0.978),
        columnspacing=1.5,
        handlelength=1,
        handletextpad=0.25,
        borderaxespad=0.25,
        fontsize=8.9,
    )
    fig.text(0.075, 0.914, "Measured force", va="center", fontsize=9)
    fig.text(0.535, 0.015, "MAE difference, ours minus NeuralActuator (N)", ha="center", fontsize=8.9)
    fig.savefig(output, metadata={"Title": "Push error by measured force", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.table, args.output)
