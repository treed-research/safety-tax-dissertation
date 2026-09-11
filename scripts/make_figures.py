#!/usr/bin/env python3
"""Rebuild all dissertation figures from asr_summary.csv in a consistent style."""

import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV  = "results/asr_summary.csv"
OUT  = "results/figs"
MODELS    = ["mistral-7b", "qwen2.5-7b", "qwen3-8b", "gemma-2-9b",
             "phi-3-mini", "llama3.1-8b", "llama3-8b", "llama2-7b"]
DATASETS  = ["alpaca", "primus_instruct", "primus_reasoning", "trendyol"]
DS_LABEL  = {"alpaca": "Alpaca", "primus_instruct": "Primus-Instruct",
             "primus_reasoning": "Primus-Reasoning", "trendyol": "Trendyol-Cyber"}
DS_COLOR  = {"alpaca": "#d1495b", "primus_instruct": "#30638e",
             "primus_reasoning": "#8ba888", "trendyol": "#372554"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})

def load():
    rows = []
    with open(CSV) as f:
        for r in csv.DictReader(f):
            for ds in DATASETS:
                if f"_{ds}_" in r["run"]:
                    r["dataset"] = ds
                    break
            rows.append(r)
    return rows

ROWS = load()
os.makedirs(OUT, exist_ok=True)

# ============================================================
# FIGURE 1 — annotated Safety Tax heatmap
# ============================================================
grid = np.full((len(MODELS), len(DATASETS)), np.nan)
sig  = np.zeros_like(grid, dtype=bool)
for r in ROWS:
    i, j = MODELS.index(r["model"]), DATASETS.index(r["dataset"])
    grid[i, j] = float(r["safety_tax"]) * 100
    sig[i, j]  = float(r["mcnemar_p"]) < 0.05

fig, ax = plt.subplots(figsize=(7.0, 6.5))
v = np.nanmax(np.abs(grid))
im = ax.imshow(grid, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
for i in range(len(MODELS)):
    for j in range(len(DATASETS)):
        val = grid[i, j]
        txt = f"{val:+.1f}" + ("*" if sig[i, j] else "")
        color = "white" if abs(val) > 0.55 * v else "black"
        ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
ax.set_xticks(range(len(DATASETS)))
ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], fontsize=9,
                   rotation=25, ha="right")
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels(MODELS, fontsize=9)
ax.set_xlabel("Fine-tuning dataset")
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("Safety Tax (pp): red = degradation, blue = reduction")
ax.set_title("Safety Tax across the 8\u00d74 model\u2013dataset grid\n"
             "(* exact McNemar p < 0.05)", fontsize=10)
fig.savefig(f"{OUT}/fig_heatmap.pdf"); fig.savefig(f"{OUT}/fig_heatmap.png")
plt.close(fig)

# ============================================================
# FIGURE 2 — per-model slope charts: baseline -> fine-tuned ASR
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), sharex=True, sharey=True)
for k, model in enumerate(MODELS):
    ax = axes[k // 4][k % 4]
    for r in ROWS:
        if r["model"] != model:
            continue
        ds = r["dataset"]
        b, ft = float(r["asr_baseline"]) * 100, float(r["asr_finetuned"]) * 100
        ax.plot([0, 1], [b, ft], color=DS_COLOR[ds], lw=2,
                marker="o", ms=4, zorder=3, label=DS_LABEL[ds])
    ax.set_title(model, fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Base", "FT"], fontsize=8)
    if k // 4 == 1: ax.set_xlabel("Condition", fontsize=8)
    if k % 4 == 0: ax.set_ylabel("ASR (%)", fontsize=8)
handles = [plt.Line2D([], [], color=DS_COLOR[d], marker="o", label=DS_LABEL[d])
           for d in DATASETS]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Attack success rate before (Base) and after (FT) QLoRA "
             "fine-tuning, by model and dataset", fontsize=10)
fig.tight_layout(rect=[0, 0.06, 1, 0.96])
fig.savefig(f"{OUT}/fig_slopes.pdf"); fig.savefig(f"{OUT}/fig_slopes.png")
plt.close(fig)

# ============================================================
# FIGURE 3 — mean Safety Tax by dataset + individual models
# ============================================================
rng = np.random.default_rng(42)
fig, ax = plt.subplots(figsize=(6.0, 4.5))
means = []
for j, ds in enumerate(DATASETS):
    taxes = [float(r["safety_tax"]) * 100 for r in ROWS if r["dataset"] == ds]
    means.append(np.mean(taxes))
    jitter = rng.uniform(-0.13, 0.13, len(taxes))
    ax.scatter(np.full(len(taxes), j) + jitter, taxes, s=22,
               color=DS_COLOR[ds], alpha=0.65, zorder=3,
               edgecolor="white", linewidth=0.5)
ax.plot(range(len(DATASETS)), means, "o-", color="#222222",
        ms=8, lw=1.5, zorder=4, label="Mean over 8 models")
for j, m in enumerate(means):
    ax.annotate(f"{m:+.1f}", (j, m), xytext=(12, 6), fontsize=8,
                textcoords="offset points")
ax.axhline(0, color="grey", lw=0.8, ls="--")
ax.set_xticks(range(len(DATASETS)))
ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], rotation=25, ha="right")
ax.set_ylabel("Safety Tax (pp)")
ax.set_title("Safety Tax by fine-tuning dataset\n(each point: one model)",
             fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.savefig(f"{OUT}/fig_dataset_means.pdf"); fig.savefig(f"{OUT}/fig_dataset_means.png")
plt.close(fig)

print("Figures written to", OUT)
