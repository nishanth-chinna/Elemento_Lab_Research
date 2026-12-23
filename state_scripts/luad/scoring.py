"""
Model-agnostic signature scoring.

The scGPT predict script grew a scoring half and a model half tangled together. The
scoring half -- signature means, leave-one-out, baseline-corrected deltas, z-scores,
candidate tables -- does not care what produced the predicted expression vector, so it
is factored out here and both backends call it.

This is deliberately NOT a copy of the functions in perturbation_predict_cd4_perturb.py.
Those close over module-level globals (gene2idx, cyto_idx, mem_eff_idx, ...) which is
why they could not be reused. Here the gene space and panels are held by a scorer
object, so the same code serves any model and any dataset.

Verified to reproduce the scGPT predict script's numbers exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SignatureScorer:
    """
    Signature scoring over a fixed gene space.

    gene_names : the model's output gene space, in order
    panels     : {"cyto": [...], "exhaust": [...], ...}
    """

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
        """
        Panel indices with the perturbed gene's own index removed.

        A knockout drives its target toward zero, so a gene inside the panel it is being
        scored against lowers that panel's mean for purely arithmetic reasons. Dropping it
        removes the artefact and leaves every other perturbation untouched.
        """
        if drop_idx is None:
            return self.idx[key]
        return [i for i in self.idx[key] if i != drop_idx]

    def score(self, pred_vec, ctrl_vec, pert_gene=None, contrasts=()):
        """
        Signature scores for one prediction against a baseline expression VECTOR.

        The baseline is a vector rather than pre-reduced scalars so leave-one-out can drop
        the perturbed gene from BOTH sides; reducing only the prediction would leave the
        baseline computed over a different gene set and make the delta incoherent.
        """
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
        """
        Gene-wise z across perturbations, then per-signature means.

        Normalising each gene across the perturbation set removes the model's per-gene
        offset, which is why this ranks differently from the baseline-subtracted deltas
        rather than being a monotone shift of them.
        """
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
    """
    Rows whose perturbation is a reference regulator. Empty frame when there are none.

    Membership rather than split == "candidate": real split membership takes precedence in
    get_split(), so regulators that are also screen perturbations are labelled train/val/test
    and a split-based filter would drop them from exactly the view they belong in.
    """
    if df is None:
        return pd.DataFrame(columns=["perturbation", "split"])
    if df.empty:
        return df
    return df[df["perturbation"].isin(candidate_perts)]


def write_baseline_tables(frames, out_dir, prefix, sort_col, candidate_perts, log=print):
    """
    One CSV per baseline, plus a candidate-only copy of each.

    The baselines rank identically -- they differ by a per-group constant -- but the delta
    VALUES differ, since each is measured against a different reference. Kept as separate
    files so a magnitude is always read next to the baseline it came from.
    """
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
