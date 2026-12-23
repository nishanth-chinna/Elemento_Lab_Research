#!/usr/bin/env python
"""val/loss and val/binary_auprc for the PIE runs, from the CSVLogger metrics.csv.

AUPRC is what ModelCheckpoint monitors (MONITOR='val/binary_auprc', mode=max), so the
starred point is the checkpoint that gets saved -- val/loss is shown alongside it, not
as the selection criterion.
"""
import os
import argparse, glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
# 15k and 20k were deleted as undertrained (30k won 18/18 test comparisons).
RUNS = {"30,000 steps": "cd4_perturb_shared_lr1e4_30k"}
COL = {"15,000 steps": "#2f6f9f", "20,000 steps": "#c4622d", "30,000 steps": "#4a7c59"}
REF = 0.34217   # best val/binary_auprc of the original 15k run (no curve was logged)


COMPONENTS = ["val/dp_loss", "val/de_loss", "val/lfc_loss", "val/lfc_dir_loss"]


def load(run):
    f = ROOT / f"results/cd4_perturb/pie/{run}/csv/metrics.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    cols = ["step", "val/loss", "val/binary_auprc"] + [c for c in COMPONENTS if c in d.columns]
    return d[d["val/binary_auprc"].notna()][cols].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/cd4_perturb/analysis/pie/val_curves.png"))
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    data = {k: load(v) for k, v in RUNS.items()}
    data = {k: v for k, v in data.items() if v is not None and len(v)}
    if not data:
        raise SystemExit("no metrics.csv found")

    fig = plt.figure(figsize=(13, 9.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1], hspace=.42, wspace=.3)
    ax = [fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:])]
    comp_ax = [fig.add_subplot(gs[1 + i // 2, (i % 2) * 2:(i % 2) * 2 + 2]) for i in range(4)]
    for k, v in data.items():
        c = COL[k]
        ax[0].plot(v.step, v["val/loss"], lw=1.1, color=c, alpha=.85, label=k)
        i = int(v["val/loss"].idxmin())
        ax[0].scatter([v.step[i]], [v["val/loss"][i]], s=50, color=c, zorder=5,
                      edgecolor="white", linewidth=1.1)
        ax[1].plot(v.step, v["val/binary_auprc"], lw=1.1, color=c, alpha=.85, label=k)
        j = int(v["val/binary_auprc"].idxmax())
        ax[1].scatter([v.step[j]], [v["val/binary_auprc"][j]], s=70, marker="*", color=c,
                      zorder=5, edgecolor="white", linewidth=.8)
    ax[1].axhline(REF, color="#888", lw=.9, ls="--")
    ax[1].annotate(f"original 15k run best {REF:.5f}", (0.02, REF), xycoords=("axes fraction", "data"),
                   fontsize=7.5, color="#555", va="bottom")
    ax[0].set(xlabel="step", ylabel="val/loss", title="PIE validation loss")
    ax[1].set(xlabel="step", ylabel="val/binary_auprc",
              title="val/binary_auprc  (* = saved checkpoint; this is what is monitored)")
    # val/loss is an UNWEIGHTED SUM of these four; dp dominates at ~68% of the total
    for j, c in enumerate(COMPONENTS):
        a2 = comp_ax[j]
        share = []
        for k, v in data.items():
            if c not in v.columns:
                continue
            a2.plot(v.step, v[c], lw=1.0, color=COL[k], alpha=.85, label=k)
            share.append(float(v[c].iloc[-1] / v["val/loss"].iloc[-1]))
        pct = f"  ({100 * share[-1]:.0f}% of val/loss)" if share else ""
        a2.set(xlabel="step", ylabel=c, title=c + pct)
        a2.legend(fontsize=7, frameon=False)
    for x in ax + comp_ax:
        x.spines[["top", "right"]].set_visible(False)
        x.grid(alpha=.18, lw=.6)
    for x in ax:
        x.legend(fontsize=8, frameon=False)
    fig.text(.5, -.02, "Runs are NOT comparable step-for-step: warmup is 5% of max_steps, so the "
             "LR schedules differ from step 1. Curves are truncated at the latest completed validation.",
             ha="center", fontsize=7.5, color="#555")
    fig.savefig(out, dpi=165, bbox_inches="tight")
    print(f"wrote {out}")
    for k, v in data.items():
        print(f"  {k}: val/loss min {v['val/loss'].min():.4f} @ {int(v.loc[v['val/loss'].idxmin(),'step']):,}; "
              f"auprc max {v['val/binary_auprc'].max():.5f} @ {int(v.loc[v['val/binary_auprc'].idxmax(),'step']):,}; "
              f"last step {int(v.step.iloc[-1]):,}")


if __name__ == "__main__":
    main()
