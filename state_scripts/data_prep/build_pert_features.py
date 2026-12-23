#!/usr/bin/env python
"""Build a perturbation FEATURE matrix so STATE can predict perturbations unseen in training.

Why this exists
---------------
STATE's default `pert_rep: onehot` makes each perturbation a learned LOOKUP SLOT: the
one-hot indexes a column of `pert_encoder.0.weight` (768 x n_perts). A perturbation that
never appears in a training batch never receives a gradient, so its column stays at
initialisation and the model has no information about it at all.

Measured on the 2026-11-09 full v2 run (results/cd4_perturb/state/state_cd4_perturb_stim8hr_v2_1e-4,
2400 steps): pert_encoder column norms were 1.1309 +/- 0.136 for the 205 TRAIN
perturbations but 0.9038 +/- 0.015 for the 83 TEST and 0.9011 +/- 0.016 for the 23 VAL --
sitting exactly on the 0.9058 expected from the untouched U(-1/sqrt(312)) init
(Mann-Whitney train vs test p = 3e-40). Held-out metrics from that model
(precision_at_N 0.000, de_nsig_counts_pred 0.067) are therefore NOT undertraining; the
model is decoding a random vector.

With a feature file, `pert_encoder` instead maps FEATURES -> embedding, so a gene held out
of training gets a meaningful vector from weights trained on other genes. That is what
makes held-out perturbation prediction a real question for STATE, and it is also what
makes the comparison against scGPT/GEARS like-for-like: those encode a perturbation
through gene identity (gene tokens, GO graph) and can already score an unseen gene.

Feature sources
---------------
scgpt   gene token embeddings from scGPT_human/best_model.pt (encoder.embedding.weight,
        60697 x 512) indexed via vocab.json. Local, no new dependencies, and it ties STATE
        and scGPT to the SAME gene representation -- so a difference between the two is a
        difference in model, not in how the perturbation was described.
coexpr  each gene's correlation profile against the N most variable genes, computed from
        CONTROL cells only. Fully self-contained (needs nothing but the dataset) and
        interpretable, but control-cell co-expression is a weaker proxy for what a
        knockout does than a representation trained across tissues.

The control
-----------
`non-targeting` is given an all-zero feature ON PURPOSE. `pert_encoder.0` has a bias, so a
zero input maps every control cell to that single learned bias vector -- exactly the
"no perturbation" semantics we want. This is the one case where a zero vector is correct.

The trap this script exists to prevent
--------------------------------------
cell_load silently fills perturbations missing from the feature dict with ZERO vectors
(cell_load/data_modules/perturbation_dataloader.py:567-585), logging only an INFO line:

    for pert in missing:
        featurization_dict[pert] = torch.zeros(feature_dim)
    logger.info("Set %d missing perturbations to zero vectors.", len(missing))

Every missing gene would then collapse onto the control's bias embedding and receive an
IDENTICAL prediction, while training proceeds and converges normally. That is the same
silent-failure class as the malformed `[fewshot]` TOML that sent every cell to train. So
this script REFUSES to write a file that does not cover every non-control perturbation,
rather than leaving the fill-in to the loader.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))


def dataset_perts(h5: Path, pert_col: str = "gene") -> list[str]:
    import anndata as ad
    a = ad.read_h5ad(h5, backed="r")
    if pert_col not in a.obs.columns:
        sys.exit(f"FATAL: {h5} has no obs['{pert_col}']; columns={list(a.obs.columns)}")
    return sorted(str(x) for x in a.obs[pert_col].unique())


def feats_scgpt(perts, control, model_dir: Path, normalize: bool):
    vocab_p, ckpt_p = model_dir / "vocab.json", model_dir / "best_model.pt"
    for p in (vocab_p, ckpt_p):
        if not p.exists():
            sys.exit(f"FATAL: {p} not found")
    vocab = json.load(open(vocab_p))
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    key = "encoder.embedding.weight"
    if key not in sd:
        cands = [k for k, v in sd.items() if getattr(v, "ndim", 0) == 2 and "emb" in k.lower()]
        sys.exit(f"FATAL: {key} not in checkpoint; embedding-like keys: {cands}")
    W = sd[key].float()
    if W.shape[0] != len(vocab):
        sys.exit(f"FATAL: embedding rows {W.shape[0]} != vocab size {len(vocab)}; "
                 "the vocab and checkpoint do not belong together")
    out, missing = {}, []
    for p in perts:
        if p == control:
            continue
        if p in vocab:
            v = W[vocab[p]].clone()
            # Match the input scale of the one-hot setup (exactly 1.0), so the effective
            # learning rate on pert_encoder is not silently rescaled by embedding norm.
            if normalize:
                n = torch.linalg.vector_norm(v)
                if n > 0:
                    v = v / n
            out[p] = v
        else:
            missing.append(p)
    return out, missing, W.shape[1]


def feats_coexpr(perts, control, h5: Path, n_hvg: int, normalize: bool):
    import anndata as ad
    import scanpy as sc
    a = ad.read_h5ad(h5)
    ctrl = a[a.obs["gene"].astype(str) == control]
    if ctrl.n_obs == 0:
        sys.exit(f"FATAL: no control cells ('{control}') in {h5}")
    sc.pp.highly_variable_genes(ctrl, n_top_genes=min(n_hvg, ctrl.n_vars - 1))
    hv = ctrl.var_names[ctrl.var["highly_variable"]]
    X = ctrl[:, hv].X
    X = np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=np.float32)
    # correlation of every gene against the HVG panel, computed on control cells only
    Xa = np.asarray(ctrl.X.todense() if hasattr(ctrl.X, "todense") else ctrl.X, dtype=np.float32)
    Xc = Xa - Xa.mean(0, keepdims=True)
    Hc = X - X.mean(0, keepdims=True)
    sx = np.linalg.norm(Xc, axis=0) + 1e-9
    sh = np.linalg.norm(Hc, axis=0) + 1e-9
    C = (Xc.T @ Hc) / np.outer(sx, sh)          # (n_genes, n_hvg)
    name_to_row = {str(g): i for i, g in enumerate(ctrl.var_names)}
    out, missing = {}, []
    for p in perts:
        if p == control:
            continue
        if p in name_to_row:
            v = torch.from_numpy(np.nan_to_num(C[name_to_row[p]]).copy())
            if normalize:
                n = torch.linalg.vector_norm(v)
                if n > 0:
                    v = v / n
            out[p] = v
        else:
            missing.append(p)
    return out, missing, C.shape[1]



def feats_go(perts, control, a, normalize):
    """Binary gene x GO-term features from a GAF.

    Why GO rather than an embedding: a feature set only transfers to a held-out perturbation
    if feature similarity identifies perturbations with SIMILAR EFFECTS. scGPT token
    embeddings fail that test on this screen (r=-0.004, z=-0.68 vs a shuffled null) and so
    does control-cell co-expression (z=+1.04). Co-membership of a pathway or complex is the
    candidate that should work, because knocking out two members of the same complex
    genuinely does produce related transcriptional effects. Arc's PIE reaches the same
    conclusion from the other direction -- it is built on curated knowledge sources.

    Term filtering is not cosmetic. A term annotating 5000 genes separates nothing, and a
    term annotating one of our perturbations cannot make it similar to any other, so both
    only add dimensions that dilute the cosine. Defaults keep terms of 5-500 genes that
    cover at least 2 of the perturbations in hand.
    """
    import gzip
    import numpy as np

    aspects = set("PFC") if a.go_aspect == "PFC" else {a.go_aspect}
    targets = {p for p in perts if p != control}
    gene2terms, term2genes = {}, {}
    opener = gzip.open if str(a.gaf).endswith(".gz") else open
    with opener(a.gaf, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            sym, qual, go, ev, asp = f[2], f[3], f[4], f[6], f[8]
            if asp not in aspects:
                continue
            if qual.startswith("NOT"):          # an explicit negative annotation
                continue
            if a.go_exclude_iea and ev == "IEA":
                continue
            gene2terms.setdefault(sym, set()).add(go)
            term2genes.setdefault(go, set()).add(sym)

    keep = {t for t, g in term2genes.items()
            if a.go_min_genes <= len(g) <= a.go_max_genes
            and len(g & targets) >= a.go_min_perts}
    terms = sorted(keep)
    if not terms:
        sys.exit("FATAL: no GO terms survived filtering; loosen --go-min-perts/--go-max-genes")
    tidx = {t: i for i, t in enumerate(terms)}
    print(f"  GO: {len(term2genes):,} terms read (aspect {a.go_aspect}) -> {len(terms):,} kept "
          f"({a.go_min_genes}-{a.go_max_genes} genes, >={a.go_min_perts} of our perturbations)")

    out, missing = {}, []
    for p in perts:
        if p == control:
            continue
        ts = gene2terms.get(p, set()) & keep
        if not ts:
            missing.append(p)
            continue
        v = np.zeros(len(terms), dtype=np.float32)
        for t in ts:
            v[tidx[t]] = 1.0
        out[p] = torch.from_numpy(v)
    dim = len(terms)

    if a.go_svd and out:
        # Raw GO vectors are sparse and high-dimensional; an optional SVD gives a dense,
        # lower-rank basis. Fitted on OUR perturbations only, so it cannot leak information
        # about genes outside this dataset.
        names = sorted(out)
        M = np.stack([out[n].numpy() for n in names])
        k = min(a.go_svd, min(M.shape) - 1)
        U, S, _ = np.linalg.svd(M - M.mean(0, keepdims=True), full_matrices=False)
        Z = (U[:, :k] * S[:k]).astype(np.float32)
        out = {n: torch.from_numpy(Z[i]) for i, n in enumerate(names)}
        dim = k
        print(f"  GO: reduced {len(terms)} terms -> {k} SVD components")

    if normalize:
        for kk in list(out):
            nrm = torch.linalg.vector_norm(out[kk])
            if nrm > 0:
                out[kk] = out[kk] / nrm
    return out, missing, dim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=["rest", "stim8hr", "stim48hr"])
    ap.add_argument("--data-tag", default=os.environ.get("DATA_TAG", "v2"))
    ap.add_argument("--data-root", default=str(ROOT / "data" / "state_data"))
    ap.add_argument("--source", default="scgpt", choices=["scgpt", "coexpr", "go"])
    ap.add_argument("--gaf", default=str(ROOT / "data" / "go_annotations" / "goa_human.gaf.gz"),
                    help="go only: GO annotation file (GAF 2.2) from current.geneontology.org")
    ap.add_argument("--go-aspect", default="P", choices=["P", "F", "C", "PFC"],
                    help="go only: P=biological process (default), F=molecular function, "
                         "C=cellular component, PFC=all three")
    ap.add_argument("--go-min-genes", type=int, default=5,
                    help="go only: drop terms annotating fewer genes than this (noise)")
    ap.add_argument("--go-max-genes", type=int, default=500,
                    help="go only: drop terms annotating more than this (uninformative)")
    ap.add_argument("--go-min-perts", type=int, default=2,
                    help="go only: drop terms that annotate fewer than this many of OUR "
                         "perturbations -- such a column cannot create similarity between "
                         "any two of them, so it only adds dimensions")
    ap.add_argument("--go-svd", type=int, default=0,
                    help="go only: reduce to this many SVD components (0 = keep raw binary)")
    ap.add_argument("--go-fallback", default="refuse", choices=["refuse", "onehot"],
                    help="what to do with perturbations GO cannot annotate. 'refuse' "
                         "(default) aborts. 'onehot' appends an identity block so every "
                         "perturbation is still distinguishable -- the encoding then "
                         "degrades to one-hot exactly where knowledge is missing, instead "
                         "of collapsing those genes onto the control. NOTE the trade-off: "
                         "a one-hot block gives the model a shortcut for TRAINED "
                         "perturbations, which can reduce the pressure to use the GO block "
                         "and therefore weaken held-out generalisation.")
    ap.add_argument("--allow-missing", action="store_true",
                    help="write only the perturbations that DO have features. For "
                         "diagnostics (scoring the feature set) ONLY -- never for training, "
                         "because cell_load zero-fills whatever is absent.")
    ap.add_argument("--go-exclude-iea", action="store_true",
                    help="go only: drop IEA (electronic, uncurated) annotations. Cuts "
                         "coverage substantially; off by default")
    ap.add_argument("--scgpt-dir", default=str(ROOT / "scGPT_human"))
    ap.add_argument("--n-hvg", type=int, default=512, help="coexpr only: feature dimension")
    ap.add_argument("--control", default="non-targeting")
    ap.add_argument("--no-normalize", action="store_true",
                    help="keep raw feature scale instead of L2-normalising each vector")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    tag = a.data_tag.strip()
    sfx = f"_{tag}" if tag else ""
    ddir = Path(a.data_root) / f"cd4_perturb_{a.condition}{sfx}"
    h5 = ddir / f"cd4_perturb_{a.condition}.h5ad"
    if not h5.exists():
        sys.exit(f"FATAL: {h5} not found (wrong --data-root/--data-tag?)")

    perts = dataset_perts(h5)
    if a.control not in perts:
        sys.exit(f"FATAL: control '{a.control}' not among obs['gene']; found e.g. {perts[:5]}")
    normalize = not a.no_normalize
    print(f"dataset   : {h5}")
    print(f"perts     : {len(perts)} (incl. control '{a.control}')")
    print(f"source    : {a.source}   normalize: {normalize}")

    if a.source == "scgpt":
        feats, missing, dim = feats_scgpt(perts, a.control, Path(a.scgpt_dir), normalize)
    elif a.source == "go":
        feats, missing, dim = feats_go(perts, a.control, a, normalize)
    else:
        feats, missing, dim = feats_coexpr(perts, a.control, h5, a.n_hvg, normalize)

    # REFUSE on incomplete coverage. See the module docstring: the loader would quietly
    # zero-fill these and collapse them onto the control embedding.
    if missing and a.source == "go" and a.go_fallback == "onehot":
        # Append an identity block: each perturbation gets its own extra dimension. Genes
        # with GO terms keep them AND gain a slot; genes without fall back to a pure one-hot
        # rather than a zero vector. Reported, never silent.
        names = sorted(set(perts) - {a.control})
        oh = {n: i for i, n in enumerate(names)}
        dim2 = dim + len(names)
        new_feats = {}
        for n in names:
            v = torch.zeros(dim2)
            if n in feats:
                v[:dim] = feats[n] * (len(feats[n]) and 1.0)
            v[dim + oh[n]] = 1.0
            if normalize:
                nn = torch.linalg.vector_norm(v)
                if nn > 0:
                    v = v / nn
            new_feats[n] = v
        print(f"  FALLBACK: {len(missing)} of {len(names)} perturbations have no GO term; "
              f"appended a {len(names)}-dim one-hot block (dim {dim} -> {dim2}). "
              f"Those genes are encoded by one-hot ALONE: {sorted(missing)[:10]}"
              f"{' ...' if len(missing) > 10 else ''}")
        feats, dim, missing = new_feats, dim2, []
    if missing and a.allow_missing:
        print(f"  --allow-missing: writing only the {len(feats)} covered perturbations; "
              f"{len(missing)} omitted. DIAGNOSTIC USE ONLY -- not valid for training.")
        perts = [p for p in perts if p in feats or p == a.control]
        missing = []
    if missing:
        sys.exit(f"FATAL: {len(missing)} of {len(perts) - 1} perturbations have no "
                 f"{a.source} feature, and cell_load would silently set them to ZERO "
                 f"vectors (identical to the control). Missing: {sorted(missing)}\n"
                 f"  --go-fallback onehot  : append a one-hot block so they stay distinct\n"
                 f"  --go-aspect PFC --go-max-genes 5000 --go-min-perts 1 : loosen filters\n"
                 f"  --allow-missing       : diagnostics only, NOT for training")

    feats[a.control] = torch.zeros(dim)         # deliberate; maps to pert_encoder's bias
    tag = a.source + (f"_{a.go_aspect}" if a.source == "go" and a.go_aspect != "P" else "") \
          + (f"_svd{a.go_svd}" if a.source == "go" and a.go_svd else "")
    out = Path(a.out) if a.out else ddir / f"pert_features_{tag}{'_raw' if not normalize else ''}.pt"
    if out.exists() and not a.overwrite:
        sys.exit(f"FATAL: {out} exists; pass --overwrite to replace it")

    torch.save(feats, out)

    # Verify what was written, rather than trusting the save.
    back = torch.load(out, weights_only=False)
    assert set(back) == set(perts), "round-trip lost perturbations"
    dims = {tuple(v.shape) for v in back.values()}
    assert dims == {(dim,)}, f"ragged feature dims: {dims}"
    nz = [p for p, v in back.items() if float(torch.linalg.vector_norm(v)) == 0.0]
    assert nz == [a.control], f"unexpected all-zero features (collapse onto control): {nz}"
    norms = torch.stack([torch.linalg.vector_norm(v) for p, v in back.items() if p != a.control])
    print(f"\nwrote {out}")
    print(f"  entries   : {len(back)}  dim: {dim}")
    print(f"  norms     : mean {norms.mean():.4f}  min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"  all-zero  : {nz} (the control, by design)")
    print(f"\nuse it with:\n  PERT_FEATURES={out} sbatch scripts/shell_scripts/"
          f"shell_scripts/state/submit_job_state_cd4_perturb.sh train {a.condition} <lr>")


if __name__ == "__main__":
    main()
