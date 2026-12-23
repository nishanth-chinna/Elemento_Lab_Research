#!/usr/bin/env python
"""Rank LUAD perturbation predictions by AUCell on the published CD4 exhaustion panel.

maxRank is swept: the 5% default sees only part of the panel, so a single cutoff is not
reportable. NEGATIVE delta = exhaustion reduced = the favourable direction.
"""
from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import numpy as np

PUB39 = [
    "CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2", "ITM2A", "CCL4",
    "IRAG2", "RNF19A", "MTHFD2", "IFNG", "YWHAQ", "SMCO4", "RGS2", "RGS1", "IL6ST",
    "TOX", "BTLA", "CD200", "ZBED2", "TNFSF8", "CTLA4", "SNX9", "COTL1", "ITPR1",
    "DUSP4", "NAP1L4", "IL21", "CREG1", "SRGN", "DTHD1", "PTPN13", "TMEM243",
]
DROP = ("ZZEF1",)

# Read from preprocess_cd4_perturb.py so the panels cannot drift from the gene space.
_PREP = Path("" + os.environ.get("PROJECT_ROOT", ".") + "/scripts/cd4_perturb_scripts/"
             "data_prep/preprocess_cd4_perturb.py")


def _readout(name):
    import re as _re
    m = _re.search(rf"^{name}\s*=\s*(\[.*?\])", _PREP.read_text(), _re.S | _re.M)
    if not m:
        raise SystemExit(f"FATAL: {name} not found in {_PREP}")
    return eval(m.group(1))


PANEL_DIR = Path("" + os.environ.get("PROJECT_ROOT", ".") + "/data/panels")


def panel_genes(which, panel_file=None):
    if panel_file:
        return [l.strip() for l in Path(panel_file).read_text().split() if l.strip()]
    if which == "pub39":
        return _readout("PUB39_READOUT")
    if which == "protected40":
        # the full protected readout set: PUB39_READOUT + REG8_READOUT, deduped
        return list(dict.fromkeys(_readout("PUB39_READOUT") + _readout("REG8_READOUT")))
    f = PANEL_DIR / f"{which}_genes.txt"
    if f.exists():
        return [l.strip() for l in f.read_text().split() if l.strip()]
    raise SystemExit(f"unknown panel {which!r} (no {f})")


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def ranks_desc(profile: np.ndarray) -> np.ndarray:
    n, g = profile.shape
    out = np.empty((n, g), dtype=np.int32)
    for i in range(n):
        order = np.argsort(-profile[i], kind="stable")
        out[i, order] = np.arange(1, g + 1, dtype=np.int32)
    return out


def aucell_from_ranks(rank: np.ndarray, cols: np.ndarray, max_rank: int) -> np.ndarray:
    r = rank[:, cols].astype(np.int64)
    contrib = np.where(r <= max_rank, max_rank - r + 1, 0)
    return contrib.sum(axis=1) / (max_rank * len(cols))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--panel", default="pub39",
                    help="pub39 | protected40 | cd8_exh_pub | any data/panels/<name>_genes.txt")
    ap.add_argument("--panel-file", default=None, help="explicit gene-list file, overrides --panel")
    ap.add_argument("--exclude-panel-perts", action="store_true",
                    help="drop perturbations that are themselves panel members: knocking "
                         "out a panel gene lowers the score mechanically")
    ap.add_argument("--pert-subset", default=None,
                    help="file of perturbation names; score and null ONLY these rows. The "
                         "subset must be defined independently of delta_aucell or the test "
                         "is circular.")
    ap.add_argument("--max-rank-fracs", default=None,
                    help="comma-separated fractions of G, e.g. 0.005,0.01,0.02; "
                         "default is the 5/10/20/100% sweep")
    ap.add_argument("--min-coverage", type=float, default=0.70,
                    help="fail if fewer than this fraction of panel genes are in the gene space")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    import pandas as pd

    P = Path(a.preprocessed)
    m = json.loads((P / "meta.json").read_text())
    genes = m["genes"]; G = len(genes); gi = {g: i for i, g in enumerate(genes)}
    ctrl_all = np.load(P / "ctrl_means.npy")
    ctx_row = m["context_to_id"]

    t = pq.read_table(a.predictions, columns=["context", "perturbation", "delta_p_pred"]).to_pandas()
    t = t[~t.perturbation.isin(DROP)]
    PANEL = list(dict.fromkeys(panel_genes(a.panel, a.panel_file)))
    panel = [g for g in PANEL if g in gi]
    pcols = np.array([gi[g] for g in panel])
    print(f"{len(t):,} rows, G={G}, panel={Path(a.panel_file).stem if a.panel_file else a.panel} {len(panel)}/{len(PANEL)} genes present")
    missing = [g for g in PANEL if g not in gi]
    if missing:
        print(f"  panel genes absent from the LUAD gene space ({len(missing)}): {missing}")
    cov = len(panel) / max(len(PANEL), 1)
    if cov < a.min_coverage:
        raise SystemExit(f"FATAL: only {len(panel)}/{len(PANEL)} panel genes present "
                         f"({100*cov:.0f}% < {100*a.min_coverage:.0f}%); scoring would be a "
                         f"different panel than the one named")

    mean_expr = ctrl_all.mean(axis=0)
    dq = np.quantile(mean_expr, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(dq, mean_expr, side="right") - 1, 0, 9)
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}
    want = [int(dec[c]) for c in pcols]
    rng = np.random.default_rng(a.seed)

    if a.max_rank_fracs:
        fr = [float(x) for x in a.max_rank_fracs.split(",")]
        MAXRANKS = sorted({max(1, int(round(G * f))) for f in fr})
    else:
        MAXRANKS = [int(round(G * 0.05)), int(round(G * 0.10)), int(round(G * 0.20)), G]
    print(f"maxRank sweep: {MAXRANKS}  (as % of G: "
          + ", ".join(f"{100*m/G:.2g}%" for m in MAXRANKS) + ")\n")

    recs = []
    per_ctx_rank = {}
    if a.exclude_panel_perts:
        n0 = t.perturbation.nunique()
        t = t[~t.perturbation.isin(set(PANEL))]
        print(f"excluded panel-member perturbations: {n0:,} -> {t.perturbation.nunique():,}")

    if a.pert_subset:
        keep = {l.strip() for l in open(a.pert_subset) if l.strip()}
        n0 = len(t)
        t = t[t.perturbation.isin(keep)]
        print(f"pert-subset {Path(a.pert_subset).name}: {len(keep):,} names -> "
              f"{t.perturbation.nunique():,} scored ({n0:,} -> {len(t):,} rows)\n")
        if t.empty:
            raise SystemExit("pert-subset matched no rows")

    for cx in sorted(set(t.context)):
        sub = t[t.context == cx]
        perts = sub.perturbation.to_numpy()
        pred = np.vstack([np.asarray(x, dtype=np.float32) for x in sub.delta_p_pred])
        base = ctrl_all[ctx_row[cx]]
        rk_ctrl = ranks_desc(base[None, :])
        rk_pred = ranks_desc(base[None, :] + pred)
        inside = {mr: int((rk_ctrl[0, pcols] <= mr).sum()) for mr in MAXRANKS}
        print(f"[{cx}] n={len(sub):,}   panel genes inside maxRank: "
              + "  ".join(f"{mr}:{inside[mr]}/{len(panel)}" for mr in MAXRANKS))

        for mr in MAXRANKS:
            c0 = aucell_from_ranks(rk_ctrl, pcols, mr)[0]
            d = aucell_from_ranks(rk_pred, pcols, mr) - c0
            # is the spread panel-specific, or does any expression-matched set move as much?
            nulls = []
            for _ in range(a.n_null):
                pick = np.array([rng.choice(by_dec[q]) for q in want])
                b0 = aucell_from_ranks(rk_ctrl, pick, mr)[0]
                nulls.append(np.std(aucell_from_ranks(rk_pred, pick, mr) - b0))
            nulls = np.asarray(nulls)
            z = (d.std() - nulls.mean()) / nulls.std(ddof=1) if nulls.std(ddof=1) > 0 else np.nan
            tag = "G(all)" if mr == G else str(mr)
            print(f"   mr={tag:>6}  ctrl AUCell={c0:.5f}  delta mean={d.mean():+.5f} "
                  f"sd={d.std():.5f} range[{d.min():+.5f},{d.max():+.5f}]  "
                  f"matched-null sd={nulls.mean():.5f}  z={z:+.2f}")
            per_ctx_rank[(cx, mr)] = (perts, d)
            recs.append(pd.DataFrame(dict(context=cx, max_rank=mr, perturbation=perts,
                                          delta_aucell=d)))

        # does the cutoff change the answer?
        ref = per_ctx_rank[(cx, MAXRANKS[0])][1]
        cons = "  ".join(f"mr{('G' if mr==G else mr)} rho={spearman(ref, per_ctx_rank[(cx,mr)][1]):+.3f}"
                         for mr in MAXRANKS[1:])
        print(f"   ranking stability vs mr={MAXRANKS[0]}: {cons}")

        mr = MAXRANKS[1] if len(MAXRANKS) > 1 else MAXRANKS[0]
        perts_, d = per_ctx_rank[(cx, mr)]
        o = np.argsort(d)
        print(f"   top {a.top} exhaustion-REDUCING   (mr={mr}): {list(perts_[o[:a.top]])}")
        print(f"   top {a.top} exhaustion-INCREASING (mr={mr}): {list(perts_[o[-a.top:][::-1]])}")
        print()

    df = pd.concat(recs, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}  ({len(df):,} rows)")

    print("\ncross-context agreement of the AUCell ranking:")
    for mr in MAXRANKS:
        cxs = sorted(set(t.context))
        for i in range(len(cxs)):
            for j in range(i + 1, len(cxs)):
                pa, da = per_ctx_rank[(cxs[i], mr)]
                pb, db = per_ctx_rank[(cxs[j], mr)]
                sa = pd.Series(da, index=pa); sb = pd.Series(db, index=pb)
                k = sa.index.intersection(sb.index)
                tag = "G(all)" if mr == G else str(mr)
                print(f"  mr={tag:>6}  {cxs[i]:11s} vs {cxs[j]:11s} rho={spearman(sa[k], sb[k]):+.4f}")


if __name__ == "__main__":
    main()
