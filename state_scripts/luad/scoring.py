"""
Model-agnostic signature scoring: signature means, leave-one-out, baseline-corrected
deltas, z-scores, candidate tables. Both the scGPT and STATE backends call it.

Deliberately NOT a copy of the functions in perturbation_predict_cd4_perturb.py: those
close over module-level globals (gene2idx, cyto_idx, mem_eff_idx, ...), which is why they
could not be reused. Here the gene space and panels are held by a scorer object.

Verified to reproduce the scGPT predict script's numbers exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SignatureScorer:
    """Signature scoring over a fixed gene space.

    gene_names is the model's output gene space in order; panels is {"cyto": [...], ...}."""

    def __init__(self, gene_names, panels):
        self.gene_names = list(map(str, gene_names))
        self.gene2idx = {g: i for i, g in enumerate(self.gene_names)}
        self.panels = {k: list(v) for k, v in panels.items()}
        self.idx = {k: [self.gene2idx[g] for g in v if g in self.gene2idx]
                    for k, v in self.panels.items()}
        self.missing = {k: [g for g in v if g not in self.gene2idx]
                        for k, v in self.panels.items()}

    def report_coverage(self, log=print):
        for k, v in self.panels.items():
            absent = self.missing[k]
            if absent:
                log(f"Signature '{k}': {len(absent)}/{len(v)} genes NOT in scoring space, "
                    f"dropped from scoring: {absent}")
            else:
                log(f"Signature '{k}': all {len(v)} genes present in scoring space")

    def loo(self, key, drop_idx):
        """Panel indices with the perturbed gene's own index removed.

        A knockout drives its target toward zero, which would lower its own panel's mean."""
        if drop_idx is None:
            return self.idx[key]
        return [i for i in self.idx[key] if i != drop_idx]

    def score(self, pred_vec, ctrl_vec, pert_gene=None, contrasts=()):
        """Signature scores for one prediction against a baseline expression VECTOR.

        A vector, not pre-reduced scalars, so leave-one-out can drop the gene from BOTH sides."""
        drop = self.gene2idx.get(pert_gene) if pert_gene else None
        out, delta = {}, {}
        for k in self.panels:
            i = self.loo(k, drop)
            s = float(np.mean(pred_vec[i])) if i else np.nan
            c = float(np.mean(ctrl_vec[i])) if i else np.nan
            out[f"{k}_score"] = round(s, 6)
            delta[k] = s - c
            out[f"delta_{k}"] = round(delta[k], 6)
        for fav, unfav in contrasts:
            out[f"{fav}_minus_{unfav}_delta"] = round(delta[fav] - delta[unfav], 6)
        return out

    def zscore_table(self, pred_cache, splits, contrasts=(), leave_one_out=True):
        """Gene-wise z across perturbations, then per-signature means.

        Removing each gene's offset makes this rank differently, not just shift, vs the deltas."""
        keys = list(pred_cache)
        if len(keys) < 2:
            return pd.DataFrame()
        M = np.stack([pred_cache[k] for k in keys])
        Z = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-9)
        rows = []
        for n, k in enumerate(keys):
            drop = self.gene2idx.get(k.split("+")[0]) if leave_one_out else None
            r = {"perturbation": k, "split": splits.get(k, "?")}
            vals = {}
            for p in self.panels:
                i = self.loo(p, drop)
                vals[p] = float(np.mean(Z[n][i])) if i else np.nan
                r[f"{p}_zscore"] = round(vals[p], 6)
            for fav, unfav in contrasts:
                r[f"{fav}_minus_{unfav}_zscore"] = round(vals[fav] - vals[unfav], 6)
            rows.append(r)
        return pd.DataFrame(rows)


def candidates_only(df, candidate_perts):
    """Rows whose perturbation is a reference regulator. Empty frame when there are none.

    Membership, not split == "candidate": get_split() would otherwise drop regulators here."""
    if df is None:
        return pd.DataFrame(columns=["perturbation", "split"])
    if df.empty:
        return df
    return df[df["perturbation"].isin(candidate_perts)]


def write_baseline_tables(frames, out_dir, prefix, sort_col, candidate_perts, log=print):
    """One CSV per baseline, plus a candidate-only copy of each.

    They rank identically but delta VALUES differ, so a magnitude needs its own baseline."""
    written = []
    for tag, df in frames.items():
        if df is None or df.empty:
            continue
        full = df.sort_values(sort_col, ascending=False) if sort_col in df.columns else df
        p = out_dir / f"{prefix}_{tag}.csv"
        full.to_csv(p, index=False)
        log(f"Saved {tag} scores ({len(full)} perturbations) to {p}")
        written.append(p)
        cand = candidates_only(full, candidate_perts)
        if not cand.empty:
            cp = out_dir / f"{prefix}_{tag}_candidate.csv"
            cand.to_csv(cp, index=False)
            log(f"Saved {tag} candidate scores ({len(cand)} genes) to {cp}")
            written.append(cp)
    return written
