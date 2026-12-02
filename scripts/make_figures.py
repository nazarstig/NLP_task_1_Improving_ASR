"""Figures for the report (SVG, light print theme).

fig_size.svg      exact-match accuracy vs. training corpus size, one line per n-gram order
fig_errtypes.svg  pairwise accuracy per ASR error type, 1-gram vs 3-gram (5M corpus)
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = Path("results"), Path("report")
SERIES = {1: "#257de0", 2: "#f47230", 3: "#00b894"}      # validated categorical slots 1-3
MARKERS = {1: "o", 2: "s", 3: "^"}                         # secondary encoding
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SIZES = ["10K", "100K", "1M", "5M"]
N_SENT = {"10K": 1e4, "100K": 1e5, "1M": 1e6, "5M": 5e6}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "svg.fonttype": "none",
})


def fig_size():
    rows = {r["model"]: r for r in csv.DictReader(open(RES / "summary.csv", encoding="utf-8"))}
    base = json.load(open(RES / "baselines.json"))
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    for n in (1, 2, 3):
        ys = []
        for s in SIZES:
            key = next(k for k in rows if k.startswith(f"news_{s}_{n}gram"))
            ys.append(100 * float(rows[key]["em_norm"]))
        xs = [N_SENT[s] for s in SIZES]
        ax.plot(xs, ys, color=SERIES[n], lw=2, marker=MARKERS[n], ms=6,
                markeredgecolor="white", markeredgewidth=1, label=f"{n}-gram", zorder=3)
        ax.annotate(f"{n}-gram  {ys[-1]:.1f}%", (xs[-1], ys[-1]), xytext=(8, (n - 2) * 9),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.axhline(100 * base["random_em_norm"], color=INK2, lw=1, ls="--", zorder=2)
    ax.text(1.05e4, 100 * base["random_em_norm"] + 2, f"random choice {100 * base['random_em_norm']:.1f}%",
            fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(list(N_SENT.values()), SIZES)
    ax.minorticks_off()
    ax.set_xlim(7e3, 2.2e7)
    ax.set_ylim(0, 100)
    ax.set_xlabel("training corpus size (sentences, log scale)")
    ax.set_ylabel("exact-match accuracy, %")
    ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig_size.svg"); fig.savefig(OUT / "fig_size.png", dpi=200); plt.close(fig)


def fig_errtypes():
    ea = json.load(open(RES / "error_analysis.json", encoding="utf-8"))
    names, counts = ea["type_names"], ea["candidate_error_types"]
    types = [t for t in counts if counts[t] >= 100]            # skip tiny categories
    types.sort(key=lambda t: ea["pairwise_accuracy"]["news_5M_3gram"][t])
    # dot plot (not bars): the axis does not start at zero, so no bar lengths
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    v1 = [100 * ea["pairwise_accuracy"]["news_5M_1gram"][t] for t in types]
    v3 = [100 * ea["pairwise_accuracy"]["news_5M_3gram"][t] for t in types]
    for i, (a, b) in enumerate(zip(v1, v3)):
        ax.plot([a, b], [i, i], color="#c8c8c8", lw=2, zorder=2)
    for n, vals in ((1, v1), (3, v3)):
        ax.scatter(vals, range(len(types)), s=46, color=SERIES[n], marker=MARKERS[n],
                   edgecolor="white", linewidth=1, zorder=3, label=f"{n}-gram (5M corpus)")
        for i, v in enumerate(vals):
            left = v < (v3[i] if n == 1 else v1[i]) or (n == 1 and v == v3[i])
            ax.annotate(f"{v:.1f}", (v, i), xytext=(-7 if left else 7, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(types)), [f"{names[t]}  (n={counts[t]})" for t in types])
    ax.set_xlim(45, 107)
    ax.set_xticks(range(50, 101, 10))
    ax.set_ylim(-0.6, len(types) - 0.4)
    ax.set_xlabel("pairwise accuracy, %")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.35, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig_errtypes.svg"); fig.savefig(OUT / "fig_errtypes.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_size(); fig_errtypes()
    print("figures written to", OUT)
