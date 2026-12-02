#!/usr/bin/env python3
"""
Generate publication-grade experimental figures for the PGM-Index (VLDB 2020)
replication report from benchmark CSV outputs.
"""

import os
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "pgm": "#1B4F72",       # Deep navy blue
    "btree": "#C0392B",     # Crimson red
    "bsearch": "#7F8C8D",   # Slate gray
    "stdmap": "#D4AC0D",    # Ochre gold
    "accent": "#117A65",    # Teal
    "purple": "#6C3483",    # Plum
}

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_pareto_frontier():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "pareto_static.csv"))
    datasets = ["Uniform", "Normal", "Lognormal", "Clustered_TS"]
    titles = {
        "Uniform": "Uniform (2.0M keys)",
        "Normal": "Normal (2.0M keys)",
        "Lognormal": "Lognormal / Skewed (1.93M keys)",
        "Clustered_TS": "Clustered Timestamps (2.0M keys)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=300)
    axes = axes.flatten()

    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds]
        pgm = sub[sub["method"] == "PGMIndex"].sort_values("index_bytes")
        bt = sub[sub["method"] == "BPlusTree"]
        bs = sub[sub["method"] == "BinarySearch"]
        mp = sub[sub["method"] == "StdMap"]

        # Plot PGM Pareto curve (KB vs ns)
        ax.plot(
            pgm["index_bytes"] / 1024.0,
            pgm["lookup_ns"],
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            color=PALETTE["pgm"],
            label="PGM-Index (ε = 8..1024)",
            zorder=4,
        )

        # Annotate key epsilon points
        for eps_mark, offset in [(16, (-14, 9)), (64, (-10, 10)), (1024, (5, 7))]:
            row = pgm[pgm["epsilon"] == eps_mark]
            if not row.empty:
                x = row["index_bytes"].values[0] / 1024.0
                y = row["lookup_ns"].values[0]
                ax.annotate(
                    f"ε={eps_mark}",
                    xy=(x, y),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=7.5,
                    color=PALETTE["pgm"],
                    fontweight="bold",
                )

        # B+-Tree marker
        if not bt.empty:
            ax.scatter(
                bt["index_bytes"] / 1024.0,
                bt["lookup_ns"],
                marker="s",
                s=75,
                color=PALETTE["btree"],
                label="B+-Tree (B=64)",
                zorder=5,
            )

        # Binary Search horizontal reference line (0 index bytes)
        if not bs.empty:
            bs_y = bs["lookup_ns"].values[0]
            ax.axhline(
                bs_y,
                color=PALETTE["bsearch"],
                linestyle=":",
                linewidth=1.6,
                label=f"Binary Search ({bs_y:.0f} ns, 0 KB)",
                zorder=2,
            )

        # std::map marker (if measured)
        if not mp.empty:
            ax.scatter(
                mp["index_bytes"] / 1024.0,
                mp["lookup_ns"],
                marker="^",
                s=80,
                color=PALETTE["stdmap"],
                label="std::map (RB-Tree)",
                zorder=5,
            )

        ymin, ymax = ax.get_ylim()
        ax.set_ylim(max(0, ymin - 0.10 * (ymax - ymin)), ymax + 0.08 * (ymax - ymin))
        ax.set_xscale("log")
        ax.set_title(titles[ds])
        ax.set_xlabel("Index Memory Footprint (KB, log scale)")
        ax.set_ylabel("Point Lookup Latency (ns)")
        ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.88)

    fig.suptitle(
        "Static Space–Time Pareto Frontier: PGM-Index vs. B+-Tree, Binary Search & std::map",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(RESULTS_DIR, "fig1_pareto.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_epsilon_scaling():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "pareto_static.csv"))
    pgm = df[df["method"] == "PGMIndex"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    ds_styles = [
        ("Uniform", PALETTE["pgm"], "o"),
        ("Normal", PALETTE["accent"], "s"),
        ("Lognormal", PALETTE["btree"], "^"),
        ("Clustered_TS", PALETTE["purple"], "D"),
    ]

    for ds, color, marker in ds_styles:
        sub = pgm[pgm["dataset"] == ds].sort_values("epsilon")
        ax1.plot(
            sub["epsilon"],
            sub["leaf_segments"],
            marker=marker,
            linewidth=2.0,
            color=color,
            label=ds.replace("_", " "),
        )
        ax2.plot(
            sub["epsilon"],
            sub["range100_ns"],
            marker=marker,
            linewidth=2.0,
            color=color,
            label=ds.replace("_", " "),
        )

    # Reference O(1/eps^2) slope line anchored at Uniform eps=16
    uni = pgm[pgm["dataset"] == "Uniform"].sort_values("epsilon")
    eps_vals = uni["epsilon"].values.astype(float)
    anchor_y = uni[uni["epsilon"] == 16]["leaf_segments"].values[0]
    ref_y = anchor_y * (16.0 / eps_vals) ** 2
    ax1.plot(
        eps_vals,
        ref_y,
        linestyle="--",
        color="#333333",
        linewidth=1.3,
        label=r"Theoretical $\propto \varepsilon^{-2}$ slope",
    )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_title("Leaf Segments vs. Error Bound ε")
    ax1.set_xlabel("Error Bound ε (log2 scale)")
    ax1.set_ylabel("Number of Leaf Segments (log scale)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88)

    ax2.set_xscale("log", base=2)
    ax2.set_title("Range-100 Query Latency vs. Error Bound ε")
    ax2.set_xlabel("Error Bound ε (log2 scale)")
    ax2.set_ylabel("Range-100 Query Latency (ns)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "fig2_eps_scaling.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_scalability():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "scalability.csv"))
    uni = df[df["dataset"] == "Uniform"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    for method, label, color, marker in [
        ("PGMIndex_64", "PGM-Index (ε=64)", PALETTE["pgm"], "o"),
        ("BPlusTree", "B+-Tree (B=64)", PALETTE["btree"], "s"),
        ("BinarySearch", "Binary Search", PALETTE["bsearch"], "^"),
    ]:
        sub = uni[uni["method"] == method].sort_values("n_keys")
        ax1.plot(
            sub["n_keys"] / 1e6,
            sub["lookup_ns"],
            marker=marker,
            linewidth=2.0,
            color=color,
            label=label,
        )
        if method != "BinarySearch":
            ax2.plot(
                sub["n_keys"] / 1e6,
                sub["index_bytes"] / 1024.0,
                marker=marker,
                linewidth=2.0,
                color=color,
                label=label,
            )

    ax1.set_title("Point Lookup Latency Scalability (Uniform)")
    ax1.set_xlabel("Dataset Size (Millions of Keys)")
    ax1.set_ylabel("Lookup Latency (ns)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    ax2.set_yscale("log")
    ax2.set_title("Index Memory Footprint Scalability (Uniform)")
    ax2.set_xlabel("Dataset Size (Millions of Keys)")
    ax2.set_ylabel("Index Size (KB, log scale)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "fig3_scalability.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_dynamic_workloads():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "dynamic_bench.csv"))
    workloads = ["ReadHeavy_80R_15I_5D", "Balanced_50R_40I_10D", "WriteHeavy_20R_70I_10D"]
    wl_labels = ["Read-Heavy\n(80R/15I/5D)", "Balanced\n(50R/40I/10D)", "Write-Heavy\n(20R/70I/10D)"]
    methods = [
        ("DynamicPGM_64", "Dynamic PGM (ε=64)", PALETTE["pgm"]),
        ("BPlusTree", "B+-Tree (B=64)", PALETTE["btree"]),
        ("StdMap", "std::map (RB-Tree)", PALETTE["stdmap"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    x = np.arange(len(workloads))
    width = 0.25

    for i, (m, label, color) in enumerate(methods):
        sub = df[df["method"] == m].set_index("workload").loc[workloads]
        thr = sub["throughput_kops"].values / 1000.0  # Mops/s
        mem = sub["final_index_bytes"].values / 1024.0  # KB

        bars1 = ax1.bar(x + (i - 1) * width, thr, width, label=label, color=color, edgecolor="white")
        bars2 = ax2.bar(x + (i - 1) * width, mem, width, label=label, color=color, edgecolor="white")

        for b in bars1:
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.08,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        for b in bars2:
            val = b.get_height()
            txt = f"{val:.1f}KB" if val < 1024 else f"{val/1024:.1f}MB"
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(wl_labels)
    ax1.set_ylabel("Throughput (Million ops/sec)")
    ax1.set_ylim(0, 4.7)
    ax1.set_title("Dynamic Workload Throughput (500K + 200K ops)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(wl_labels)
    ax2.set_yscale("log")
    ax2.set_ylim(0.5, 80000)
    ax2.set_ylabel("Final Index Memory (KB, log scale)")
    ax2.set_title("Final Index Memory Footprint (Log Scale)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "fig4_dynamic.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_pareto_frontier()
    plot_epsilon_scaling()
    plot_scalability()
    plot_dynamic_workloads()

    # Copy figures to parent intermediate folder for LaTeX compilation
    parent_dir = os.path.abspath("..")
    for fn in ["fig1_pareto.png", "fig2_eps_scaling.png", "fig3_scalability.png", "fig4_dynamic.png"]:
        shutil.copyfile(os.path.join(RESULTS_DIR, fn), os.path.join(parent_dir, fn))
    print("All figures generated and staged for LaTeX report.")
