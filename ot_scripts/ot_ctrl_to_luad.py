"""
Optimal-transport domain adaptation between the Marson2025 CD4 perturbation screen
and the CD4 LUAD tumour-infiltrating dataset.

The control (NTC) cells of Marson2025 and the LUAD CD4 cells are two empirical
distributions over the same biological cell type observed under very different
conditions (in vitro screen vs tumour microenvironment). We estimate a transport
plan between them and use its barycentric projection as an explicit map

    T : source cell -> target manifold

so that a control cell can be pushed onto the LUAD manifold (or the reverse, see
--direction). The map is fit on a subsample, then extended out-of-sample by
k-NN displacement averaging, which is what lets you apply the same T to the
*perturbed* cells that were never part of the fit.

Two properties of this problem drive the design:

  1. The two populations are not the same mixture. LUAD contains Tregs, Tfh and
     terminally exhausted states that essentially do not exist in an in vitro
     screen, and the screen contains blasting/cycling states that are rare in
     tumour. Balanced OT must move every unit of source mass somewhere, so it
     smears control cells onto states that have no in vitro counterpart. Hence
     unbalanced OT (--solver unbalanced) is the default: reg_m controls how
     hard the marginals are enforced, and mass that has no good partner is
     allowed to be destroyed rather than mismatched.

  2. The cost must be computed in a space where Euclidean distance means
     something. Raw counts do not qualify (different depth, different chemistry,
     different gene space). We intersect the gene spaces, renormalise from raw
     counts on the intersection, standardise within each dataset, and run PCA.
     Standardising within dataset removes the first-order technical offset while
     leaving the compositional/biological shift for OT to model -- fully
     batch-correcting first (e.g. running OT on Harmony coordinates) would
     delete the very shift you are trying to estimate.

Usage
-----
    python ot_ctrl_to_luad.py --condition rest --solver unbalanced

    # reverse map, if you want to score LUAD cells with a model that lives in
    # the Marson gene space
    python ot_ctrl_to_luad.py --condition rest --direction luad_to_ctrl

Requires POT:  pip install pot
"""

import argparse
import os
import sys
import time
import json

import numpy as np
import scipy.sparse as sp


# The CD4 signature panels used for scoring, copied from
# scripts/marson2025_scripts/perturbation_predict/perturbation_predict_marson2025.py
# (cytotoxicity / mem_eff / exhaustion / naive_cm / treg). Overlaps between panels are
# intentional there (IFNG, IL7R, CTLA4, TIGIT) and deduplicated in SIGNATURE_GENES below.
CD4_SIGNATURES = {
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
}

# Flat, deduplicated, order-stable. These are the downstream readout, so they are forced
# into the shared gene space regardless of HVG selection (see build_shared_space).
SIGNATURE_GENES = list(dict.fromkeys(g for panel in CD4_SIGNATURES.values() for g in panel))

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", default="rest",
                    choices=["rest", "stim8hr", "stim48hr", "all"],
                    help="which Marson2025 stimulation condition to transport. 'all' pools "
                         "the controls of all three into ONE source and fits a single map: "
                         "three independent fits are each free to park their cloud wherever "
                         "LUAD density is highest, which can erase the differences between "
                         "conditions (barycentric projection is a conditional mean, and "
                         "entropic reg smooths further). One function applied to three "
                         "inputs cannot relocate them independently.")
    ap.add_argument("--data-root", default="/athena/cayuga_0014/scratch/nic4030/data")
    ap.add_argument("--out-dir", default="/athena/cayuga_0014/scratch/nic4030/results/ot_ctrl_to_luad")

    ap.add_argument("--direction", default="ctrl_to_luad",
                    choices=["ctrl_to_luad", "luad_to_ctrl"],
                    help="ctrl_to_luad pushes Marson NTC cells onto the LUAD manifold; "
                         "luad_to_ctrl does the reverse")

    # --- shared representation ---
    ap.add_argument("--min-sd", type=float, default=1e-3,
                    help="drop genes whose SD in the standardisation frame is below this "
                         "before scaling. Guards the division in (X - mu)/sd: a gene that "
                         "is near silent in the reference dataset otherwise produces "
                         "standardised values of 1e7+ and dominates every pairwise "
                         "distance. Only matters in full gene space; PCA hid it.")
    ap.add_argument("--target-cell-type", nargs="*", default=None,
                    help="restrict the TARGET to these LUAD cell types (matched against "
                         "obs cell_type / cell_type_fine, substring, case-insensitive). "
                         "Default: all LUAD cells. Note the exhausted compartment is small "
                         "-- Exh 1390 and Pre-exh 1612 of 79854 -- so a minibatch of 2000 "
                         "would exceed the whole target; lower --n-target to match.")
    ap.add_argument("--n-hvg", type=int, default=0,
                    help="HVGs selected jointly on the intersected gene space. 0 (the "
                         "default) uses ALL shared genes and skips HVG selection; the "
                         "intersection is already ~5000 genes, so selecting 2000 of them "
                         "was discarding 60%% of the shared space for no stated reason "
                         "beyond the scanpy convention. Pass a positive count to restore "
                         "HVG selection.")
    ap.add_argument("--n-pcs", type=int, default=0,
                    help="0 (the default) SKIPS PCA and solves the transport directly in "
                         "the shared gene space. The previous default of 50 captured only "
                         "0.096-0.150 of the variance (see the run logs), so the cost "
                         "matrix was built from roughly a tenth of the data. Cost is "
                         "modest: Sinkhorn still works on an n_source x n_target matrix, "
                         "and only the one-off distance computation grows. A positive "
                         "value restores PCA.")
    ap.add_argument("--force-genes", nargs="*", default=SIGNATURE_GENES,
                    help="genes added to the HVG set regardless of variance rank, so the "
                         "readout never depends on HVG selection. Defaults to the 41 CD4 "
                         "signature genes; pass --force-genes with no values to disable.")
    ap.add_argument("--scale", default="per_dataset",
                    choices=["per_dataset", "target", "none"],
                    help="how to standardise before PCA. 'per_dataset' (original) centres "
                         "each dataset separately, which strips the domain offset along "
                         "with the technical one -- auc_before ~0.49 means the clouds are "
                         "already inseparable before transport. 'target' scales both with "
                         "the target's mean/sd, preserving the offset for OT to model.")
    ap.add_argument("--pca-fit", default="both", choices=["both", "target"],
                    help="'both' fits PCA on the concatenation; 'target' fits on the "
                         "target only and projects the source into it, which keeps the "
                         "target geometry canonical")

    # --- OT ---
    ap.add_argument("--solver", default="unbalanced",
                    choices=["unbalanced", "sinkhorn", "emd"])
    ap.add_argument("--reg", type=float, default=0.05,
                    help="entropic regularisation, relative to median cost (cost is "
                         "normalised to median 1 before solving)")
    ap.add_argument("--reg-m", type=float, default=1.0,
                    help="marginal relaxation for unbalanced OT; smaller = more mass "
                         "allowed to be created/destroyed. Try 0.1-10.")
    ap.add_argument("--n-source", type=int, default=6000, help="cells per minibatch, source")
    ap.add_argument("--n-target", type=int, default=6000, help="cells per minibatch, target")
    ap.add_argument("--n-batches", type=int, default=10,
                    help="minibatch-OT replicates; the map is averaged over them")
    ap.add_argument("--num-iter-max", type=int, default=2000,
                    help="Sinkhorn iteration cap per batch. Low --reg needs more: at 0.01 "
                         "and 0.005 every batch hit the 2000 default, so those maps were "
                         "stopped early rather than solved. ~0.165 s/iter at 2000-cell "
                         "batches, so 10000 is up to ~27 min/batch; converged batches stop "
                         "early on their own.")
    ap.add_argument("--knn-oos", type=int, default=15,
                    help="neighbours used to extend the map to cells outside the fit")

    # --- what to write ---
    ap.add_argument("--transport-perturbed", action="store_true",
                    help="also push the perturbed Marson cells through the same map "
                         "(ctrl_to_luad only)")
    ap.add_argument("--readout-perturbed", default="pca",
                    choices=["none", "neighbour", "pca"],
                    help="readout for the TRANSPORTED PERTURBED cells, separate from the "
                         "control readout. Default 'pca', which with --n-pcs 0 is the "
                         "exact barycentric output in gene space. Deliberately NOT "
                         "'neighbour': averaging each transported perturbed cell over its "
                         "k nearest real LUAD cells replaces the predicted perturbation "
                         "effect with measured control-state expression, so whatever the "
                         "perturbation did survives only as a change of neighbourhood. "
                         "The control mapping is a different job -- there the point is to "
                         "land on real LUAD values -- so --readout stays 'neighbour'.")
    ap.add_argument("--readout", default="neighbour",
                    choices=["none", "neighbour", "pca"],
                    help="how to give transported cells expression values. 'neighbour' "
                         "(default) averages the k nearest MEASURED target cells over "
                         "--readout-genes; 'pca' inverse-transforms the latent coords, "
                         "which is lossy for sparse genes (PDCD1 r=0.43, GNLY r=0.21 -- "
                         "see results/ot_signature_reconstruction.csv); 'none' writes "
                         "coordinates only.")
    ap.add_argument("--readout-genes", nargs="*", default=["all"],
                    help="genes the neighbour readout returns. The literal 'all' (the "
                         "default) returns every gene in the shared space, so the "
                         "transported control object comes back on the same ~5000-gene "
                         "space as the transported perturbed cells rather than only the "
                         "41 signature genes. Pass an explicit gene list to narrow it.")
    ap.add_argument("--knn-readout", type=int, default=15,
                    help="neighbours averaged for --readout neighbour")
    ap.add_argument("--write-expression", action="store_true",
                    help="deprecated alias for --readout pca")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# Data loading and shared representation
# --------------------------------------------------------------------------- #

def load_datasets(args, log):
    import scanpy as sc
    import anndata as ad

    luad_path = os.path.join(args.data_root, "CD4_LUAD_data", "CD4_raw_data.h5ad")
    conditions = ["rest", "stim8hr", "stim48hr"] if args.condition == "all" \
        else [args.condition]

    # Read one condition at a time and drop the full object before the next, so
    # peak memory is one 3.5 GB file rather than three.
    ctrl_parts, pert_parts = [], []
    for cond in conditions:
        marson_path = os.path.join(
            args.data_root, "marson2025_data",
            f"marson2025_{cond}_preprocessed.h5ad")
        log(f"reading {marson_path}")
        marson = sc.read_h5ad(marson_path)
        log(f"  marson[{cond}] {marson.shape}")

        # Keep only the non-targeting controls for fitting the map. The perturbed
        # cells are held aside; they must not influence the estimate of where the
        # *unperturbed* state sits.
        c = marson[marson.obs["condition"] == "ctrl"].copy()
        c.obs["stim_condition"] = cond
        log(f"  marson[{cond}] ctrl cells: {c.n_obs}")
        ctrl_parts.append(c)
        if args.transport_perturbed:
            p = marson[marson.obs["condition"] != "ctrl"].copy()
            p.obs["stim_condition"] = cond
            pert_parts.append(p)
        del marson

    marson_ctrl = ctrl_parts[0] if len(ctrl_parts) == 1 else \
        ad.concat(ctrl_parts, join="inner", label=None, index_unique="-")
    del ctrl_parts
    if marson_ctrl.n_obs == 0:
        raise SystemExit("no cells with condition=='ctrl' in the Marson object")
    if len(conditions) > 1:
        log(f"  pooled ctrl cells: {marson_ctrl.n_obs}\n"
            f"{marson_ctrl.obs['stim_condition'].value_counts()}")

    marson_pert = None
    if args.transport_perturbed:
        marson_pert = pert_parts[0] if len(pert_parts) == 1 else \
            ad.concat(pert_parts, join="inner", label=None, index_unique="-")
        del pert_parts

    log(f"reading {luad_path}")
    luad = sc.read_h5ad(luad_path)
    log(f"  luad   {luad.shape}")

    # LUAD: raw object. Keep CD4 T cells only if the annotation lets us; the
    # file is named CD4 but the annotation may still carry stray populations.
    if "cell_type" in luad.obs:
        vc = luad.obs["cell_type"].value_counts()
        log(f"  luad cell_type:\n{vc.head(20)}")
    if "Tissue_Type" in luad.obs:
        log(f"  luad Tissue_Type:\n{luad.obs['Tissue_Type'].value_counts()}")

    # Optional: restrict the transport TARGET to named LUAD states. Matching is a
    # case-insensitive substring over whichever annotation column exists, so
    # "exh" picks up both "Exh" and "Pre-exh" while "pre-exh" picks only the latter.
    if args.target_cell_type:
        col = next((c for c in ("cell_type_fine", "cell_type") if c in luad.obs), None)
        if col is None:
            raise SystemExit("--target-cell-type given but LUAD has no cell_type column")
        want = [w.lower() for w in args.target_cell_type]
        lab = luad.obs[col].astype(str).str.lower()
        keep = lab.apply(lambda v: any(w in v for w in want)).values
        if keep.sum() == 0:
            raise SystemExit(f"--target-cell-type {args.target_cell_type} matched no cells "
                             f"in '{col}'. Available: "
                             f"{sorted(luad.obs[col].astype(str).unique())}")
        log(f"  target restricted on '{col}' to {args.target_cell_type}: "
            f"{int(keep.sum())} of {luad.n_obs} cells\n"
            f"{luad.obs[col][keep].value_counts()}")
        luad = luad[keep].copy()

    return marson_ctrl, marson_pert, luad


def _counts_layer(adata):
    """Raw counts, whatever they happen to be called in this object."""
    if "counts" in adata.layers:
        return adata.layers["counts"]
    return adata.X


def build_shared_space(source, target, args, log,
                       extra=None):
    """Put both datasets on one gene space, renormalise, standardise per dataset,
    and PCA.

    Renormalising *after* intersecting genes matters: each object was
    library-size normalised over its own gene set, so the same cell carries a
    different total after subsetting. We go back to counts and redo it.

    Standardising within each dataset (rather than jointly) centres away the
    per-dataset mean/scale offset. That offset is mostly technical; what is left
    -- the shape and relative position of the two clouds -- is what OT should be
    explaining.

    `extra` is an optional list of further AnnData objects (e.g. the perturbed
    cells) to be carried through exactly the same transformation using the
    *source* scaler, so they land in the same coordinate system.
    """
    import scanpy as sc
    import anndata as ad
    from sklearn.decomposition import PCA

    shared = source.var_names.intersection(target.var_names)
    log(f"shared genes: {len(shared)} "
        f"(source {source.n_vars}, target {target.n_vars})")
    if len(shared) < 500:
        raise SystemExit("too few shared genes -- check that both objects use "
                         "the same symbol convention (HGNC vs Ensembl)")

    def prep(adata):
        a = ad.AnnData(
            X=sp.csr_matrix(_counts_layer(adata[:, shared])),
            obs=adata.obs.copy(),
            var=adata[:, shared].var.copy(),
        )
        a.layers["counts"] = a.X.copy()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        return a

    s = prep(source)
    t = prep(target)
    log(f"  renormalised on shared space: source {s.shape}, target {t.shape}")

    # Joint HVG selection with the dataset as batch key, so a gene has to be
    # variable in both to be picked -- genes that are variable only in one are
    # usually the technical/compositional artefacts we do not want dominating
    # the cost.
    if args.n_hvg and args.n_hvg > 0:
        joint = ad.concat({"source": s, "target": t}, label="dataset", index_unique="-")
        joint.layers["counts"] = sp.vstack([s.layers["counts"], t.layers["counts"]]).tocsr()
        sc.pp.highly_variable_genes(joint, n_top_genes=args.n_hvg, flavor="seurat_v3",
                                    layer="counts", batch_key="dataset", subset=False)
        hvg = joint.var_names[joint.var["highly_variable"]].tolist()
        log(f"  joint HVGs: {len(hvg)} of {s.n_vars} shared")
        del joint
    else:
        # All shared genes. The OT plan is solved in PCA space either way, so the gene
        # count changes what feeds the PCA, not the dimensionality of the transport
        # problem -- the cost is in PCA and HVG selection, not Sinkhorn.
        hvg = list(s.var_names)
        log(f"  no HVG selection: using all {len(hvg)} shared genes")

    # Readout genes must be in the space whether or not they are variable enough to
    # be picked. HVG selection is about what defines the geometry; it should not get
    # to decide whether a scoring gene exists. On stim8hr, 40 of the 41 CD4 signature
    # genes were selected anyway -- CD40LG was the only one dropped -- so this adds
    # almost nothing to the cost and removes a silent failure mode.
    forced = [g for g in (args.force_genes or []) if g in set(shared) and g not in set(hvg)]
    if forced:
        hvg = hvg + forced
        log(f"  + {len(forced)} forced readout genes not selected as HVGs: {forced}")
    missing = [g for g in (args.force_genes or []) if g not in set(shared)]
    if missing:
        log(f"  WARNING: {len(missing)} forced genes absent from the shared space, "
            f"cannot be scored downstream: {missing}")

    # Readout genes must exist in the space, whatever HVG selection thinks of them.
    # On stim8hr, 40 of the 41 CD4 signature genes were picked anyway but CD40LG
    # (mem/eff) was not, so it could not be scored through latent_to_expression.
    # Forcing them in costs a handful of dimensions and removes the dependence of the
    # readout on an unrelated variance ranking.
    forced = [g for g in (getattr(args, "force_genes", None) or []) if g in shared]
    added = [g for g in forced if g not in set(hvg)]
    if added:
        hvg = hvg + added
        log(f"  forced {len(added)} readout gene(s) into the space: {added}")
    absent = [g for g in (getattr(args, "force_genes", None) or []) if g not in shared]
    if absent:
        log(f"  WARNING: readout gene(s) not in the shared gene space, cannot be "
            f"scored: {absent}")

    def densify(a):
        X = a[:, hvg].X
        return np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float32)

    Xs, Xt = densify(s), densify(t)

    # Drop genes with no usable variance in the standardisation frame BEFORE scaling.
    # `sd + 1e-8` is not a sufficient guard: under --scale target a gene that is near
    # silent in LUAD but expressed in Marson divides a ~0.1 source value by a ~1e-8
    # target sd and lands at ~1e7. Measured on the first full-gene run, 687 of 5004
    # genes exceeded |1e3| with a maximum of 7.9e8, and those genes contributed ~4e19
    # to a typical squared distance against ~1e4 from the other 4317 -- so the cost
    # matrix was determined entirely by genes carrying no information, every reg value
    # returned the same uniform plan, and perplexity sat at exactly n_target.
    # PCA-50 masked this because a direction with no target variance gets no component;
    # it only surfaces in full gene space.
    ref_sd = Xt.std(0) if args.scale == "target" else np.minimum(Xs.std(0), Xt.std(0))
    keep = ref_sd >= args.min_sd
    if not keep.all():
        dropped = int((~keep).sum())
        lost = [g for g, k in zip(hvg, keep) if not k]
        forced_lost = [g for g in (getattr(args, "force_genes", None) or []) if g in set(lost)]
        log(f"  dropped {dropped} of {len(hvg)} genes with sd < {args.min_sd} in the "
            f"'{args.scale}' frame (they would dominate the cost after scaling)")
        if forced_lost:
            log(f"  WARNING: {len(forced_lost)} forced readout gene(s) dropped: {forced_lost}")
        hvg = [g for g, k in zip(hvg, keep) if k]
        Xs, Xt = Xs[:, keep], Xt[:, keep]
        s, t = s[:, hvg].copy(), t[:, hvg].copy()

    # Standardisation. `per_dataset` centres each dataset on its own mean, which
    # removes the first-order technical offset -- but it also removes most of what
    # OT is supposed to estimate: with it, auc_before sits at ~0.49 in every run,
    # i.e. a classifier cannot separate screen from tumour cells BEFORE any
    # transport, so there is no directional signal left for the map to follow.
    # `target` applies the TARGET's scaler to both, keeping LUAD as the reference
    # frame and preserving the offset. `none` standardises neither.
    mu_s, sd_s = Xs.mean(0), Xs.std(0) + 1e-8
    mu_t, sd_t = Xt.mean(0), Xt.std(0) + 1e-8
    if args.scale == "per_dataset":
        Zs = (Xs - mu_s) / sd_s
        Zt = (Xt - mu_t) / sd_t
    elif args.scale == "target":
        Zs = (Xs - mu_t) / sd_t          # source measured in the target's frame
        Zt = (Xt - mu_t) / sd_t
        mu_s, sd_s = mu_t, sd_t          # so out-of-sample cells use the same scaler
    else:                                 # none
        Zs, Zt = Xs, Xt
        mu_s, sd_s = np.zeros_like(mu_s), np.ones_like(sd_s)
        mu_t, sd_t = np.zeros_like(mu_t), np.ones_like(sd_t)
    log(f"  standardisation: {args.scale}")

    if args.n_pcs and args.n_pcs > 0:
        pca = PCA(n_components=args.n_pcs, svd_solver="randomized",
                  random_state=args.seed)
        if args.pca_fit == "target":
            pca.fit(Zt)
        else:
            pca.fit(np.vstack([Zs, Zt]))
        Ps, Pt = pca.transform(Zs), pca.transform(Zt)
        log(f"  PCA fit on '{args.pca_fit}': {Ps.shape} / {Pt.shape}, "
            f"explained var {pca.explained_variance_ratio_.sum():.3f}")
    else:
        # No PCA: the transport is solved on the standardised gene matrix itself. PCA was
        # only ever choosing how to measure distance between cells; it never constrained
        # the output. At 50 components it was explaining 0.096-0.150 of the variance, so
        # the cost matrix came from about a tenth of the data. `pca` stays None, which
        # makes latent_to_expression() the identity -- a `--readout pca` is then exact
        # rather than a lossy rank-k reconstruction.
        pca = None
        Ps, Pt = Zs, Zt
        log(f"  no PCA: transporting directly in gene space, {Ps.shape} / {Pt.shape}")

    # Measured target expression for the readout genes, on the same log1p(CP10K) scale
    # as everything else. It is what `--readout neighbour` averages over, so the scored
    # values are real measurements rather than a reconstruction. Taken from the prepped
    # target `t`, so the normalisation is the shared-gene-space one, NOT a
    # renormalisation over the readout subset.
    if args.readout_genes and [x.lower() for x in args.readout_genes] == ["all"]:
        readout_genes = list(t.var_names)
    else:
        readout_genes = [g for g in (args.readout_genes or []) if g in set(t.var_names)]
    readout_expr = None
    if readout_genes:
        R = t[:, readout_genes].X
        readout_expr = np.asarray(R.todense() if sp.issparse(R) else R, dtype=np.float32)
        log(f"  readout genes: {len(readout_genes)} "
            f"({'all shared genes' if len(readout_genes) == t.n_vars else 'explicit list'}); "
            f"readout_expr {readout_expr.nbytes/1e9:.2f} GB")

    space = {
        "hvg": hvg, "pca": pca,
        "mu_s": mu_s, "sd_s": sd_s, "mu_t": mu_t, "sd_t": sd_t,
        "source_obs": s.obs, "target_obs": t.obs,
        "readout_genes": readout_genes, "readout_expr": readout_expr,
    }

    Pe = []
    if extra:
        for a in extra:
            e = prep(a)
            Xe = densify(e)
            Ze = (Xe - mu_s) / sd_s
            Pe.append(Ze if pca is None else pca.transform(Ze))
            log(f"  extra object projected: {Pe[-1].shape}")

    return Ps, Pt, space, Pe


def neighbour_expression(P_query, P_target, expr, k=15, log=print):
    """Expression for transported cells, read off their nearest REAL target cells.

    The alternative, inverse-PCA (`--readout pca`), rebuilds each gene from its
    component inside the 50 PCs, and measurement says that is lossy exactly where it
    matters: correlation between true and reconstructed LUAD expression is 0.43 for
    PDCD1, 0.43 TOX, 0.45 LAG3, 0.37 HAVCR2, 0.21 GNLY, 0.22 TBX21 -- so ~75-95% of
    the cell-to-cell variation in the key exhaustion and effector markers is lost
    (results/ot_signature_reconstruction.csv). Sparse genes fare worst, and the net
    score is a difference of two panel means, so that noise compounds.

    Averaging the k nearest measured target cells keeps real values, needs no
    inversion, and works for any gene in the target object rather than only the ones
    that survived HVG selection. Inverse-distance weights, matching OTBarycentricMap.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k, len(P_target))).fit(P_target)
    dist, idx = nn.kneighbors(P_query)
    w = 1.0 / (dist + 1e-8)
    w /= w.sum(1, keepdims=True)
    out = np.einsum("nk,nkg->ng", w, expr[idx]).astype(np.float32)
    log(f"  neighbour readout: {out.shape[0]} cells x {out.shape[1]} genes, k={k}")
    return out


def latent_to_expression(P, space, which="target"):
    """Invert PCA + standardisation to get back to the shared HVG gene space.

    Caveats worth stating out loud: PCA is lossy, so this is a denoised
    reconstruction, not counts. Values are on the log1p(CP10K) scale and can be
    negative -- clip at 0 if a downstream tool assumes non-negativity, and do
    not feed the result to anything expecting integers.
    """
    # pca is None when --n-pcs 0: the coordinates ARE the standardised gene space, so the
    # inverse is just the de-standardisation below. No reconstruction loss in that mode.
    Z = P if space["pca"] is None else space["pca"].inverse_transform(P)
    mu = space[f"mu_{'t' if which == 'target' else 's'}"]
    sd = space[f"sd_{'t' if which == 'target' else 's'}"]
    return Z * sd + mu


# --------------------------------------------------------------------------- #
# The transport map
# --------------------------------------------------------------------------- #

class OTBarycentricMap:
    """Minibatch entropic OT with a barycentric-projection map and k-NN
    out-of-sample extension.

    Why minibatch: a full plan between 167k source and 80k target cells is a
    1.3e10-entry dense matrix (>50 GB in float32). Fatras et al. (2020) show
    that averaging plans over random minibatches is a consistent, and in
    practice well-behaved, estimator of the map. Each replicate sees a fresh
    draw of both marginals, so the averaged displacement is far less sensitive
    to any single subsample than one 6k-vs-6k solve would be.

    Why barycentric projection: the plan G is a soft coupling, not a function.
    T(x_i) = sum_j G_ij x_j / sum_j G_ij is its conditional mean -- the standard
    way to read a map off a Kantorovich plan.

    Why k-NN extension: T is only defined on the cells that took part in a
    solve. For anything else (all the perturbed cells) we average the
    displacement vectors of its nearest fitted neighbours. This is the same
    device POT's ot.da.*Transport.transform uses for out-of-sample points.
    """

    def __init__(self, solver="unbalanced", reg=0.05, reg_m=1.0,
                 n_source=6000, n_target=6000, n_batches=10, seed=0,
                 num_iter_max=2000):
        self.solver = solver
        self.reg = reg
        self.num_iter_max = num_iter_max
        self.reg_m = reg_m
        self.n_source = n_source
        self.n_target = n_target
        self.n_batches = n_batches
        self.seed = seed

        self.anchors_ = None       # fitted source coords
        self.displacements_ = None # T(x) - x at those anchors
        self.diagnostics_ = []

    # -- one minibatch solve ------------------------------------------------ #
    def _solve(self, Xs, Xt):
        import ot

        M = ot.dist(Xs, Xt, metric="sqeuclidean")
        # Normalising by the median makes `reg` and `reg_m` comparable across
        # datasets and across minibatch sizes, instead of being tied to the
        # arbitrary scale of the PCA coordinates.
        med = np.median(M)
        M = M / max(med, 1e-12)

        a = np.full(Xs.shape[0], 1.0 / Xs.shape[0])
        b = np.full(Xt.shape[0], 1.0 / Xt.shape[0])

        if self.solver == "emd":
            G = ot.emd(a, b, M, numItermax=1_000_000)
        elif self.solver == "sinkhorn":
            G, lg = ot.bregman.sinkhorn_log(a, b, M, reg=self.reg,
                                            numItermax=self.num_iter_max, log=True)
            # POT warns on non-convergence, but Python prints a given warning once per
            # call site, so the warning cannot tell you HOW MANY batches hit the cap.
            # At reg<=0.01 every batch ran to the old 2000 cap (identical 331 s each).
            err = lg.get("err", [np.inf])
            self._last_err = float(err[-1]) if len(err) else float("nan")
            self._last_iters = len(err) * 10  # POT records err every 10 iterations
        elif self.solver == "unbalanced":
            G = ot.unbalanced.sinkhorn_unbalanced(
                a, b, M, reg=self.reg, reg_m=self.reg_m,
                method="sinkhorn_stabilized", numItermax=self.num_iter_max)
        else:
            raise ValueError(self.solver)

        G = np.asarray(G)
        if not np.all(np.isfinite(G)):
            raise FloatingPointError(
                "non-finite transport plan -- raise --reg (entropic blur) or "
                "--reg-m, the solve did not converge")
        # Divergence check. Stabilised unbalanced Sinkhorn stays finite while still
        # blowing up: at reg=0.01 on a median-1 cost the kernel exp(-M/reg) underflows
        # for almost every pair, the scaling vectors compensate by exploding, and the
        # plan ends up with astronomic mass piled on a few entries (seen: G.sum()=3.5e10,
        # row perplexity 4.7, a third of rows empty). isfinite does not catch that.
        total = float(G.sum())
        if not (1e-3 < total < 1.05):
            raise FloatingPointError(
                f"transport plan carries {total:.3g} of the available unit mass -- "
                f"expected ~1. Below 1e-3 means --reg-m is too small (mass destroyed "
                f"rather than matched); above 1 means the solve diverged, so raise "
                f"--reg (try 0.05) or lower --reg-m.")
        return G, M

    # -- fit ---------------------------------------------------------------- #
    def fit(self, Xs, Xt, log=print):
        rng = np.random.default_rng(self.seed)
        ns, nt = len(Xs), len(Xt)

        acc = np.zeros_like(Xs)      # summed transported position
        cnt = np.zeros(ns)           # times each source cell was drawn

        for b in range(self.n_batches):
            si = rng.choice(ns, size=min(self.n_source, ns), replace=False)
            ti = rng.choice(nt, size=min(self.n_target, nt), replace=False)
            xs, xt = Xs[si], Xt[ti]

            t0 = time.time()
            G, M = self._solve(xs, xt)

            row = G.sum(1, keepdims=True)
            # Rows with essentially no mass occur under unbalanced OT: that
            # source cell had no acceptable partner. Leave it where it is
            # rather than dividing by ~0 and flinging it to the origin.
            kept = (row[:, 0] > 1e-12)
            Tx = xs.copy()
            Tx[kept] = (G[kept] @ xt) / row[kept]

            acc[si] += Tx
            cnt[si] += 1

            d = {
                "batch": b,
                "seconds": round(time.time() - t0, 1),
                # fraction of source mass actually transported (unbalanced OT
                # destroys the rest); a very low number means reg_m is too small
                # a and b are uniform PROBABILITY vectors (each sums to 1), so a plan
                # that transports everything has G.sum() == 1. The old form multiplied
                # by len(xs), which made a perfect plan read 6000 and a 0.5% plan read
                # 0.005 -- off by the batch size in both directions. Fraction of source
                # mass actually transported: 1.0 = all kept, <1 = destroyed by the
                # unbalanced relaxation, >1 = the solve has diverged and created mass.
                "mass_kept": float(G.sum()),
                "rows_unmatched": int((~kept).sum()),
                # effective number of target cells each source cell spreads
                # over, via perplexity of the row distribution. ~1 means the map
                # is nearly deterministic; very large means reg is blurring
                # everything into the target mean.
                "mean_row_perplexity": float(_mean_perplexity(G[kept])),
                "mean_transport_cost": float((G * M).sum() / max(G.sum(), 1e-12)),
                "final_err": getattr(self, "_last_err", None),
                # The whole descent, not just its last value: err[-1] alone cannot
                # distinguish a solve that has plateaued from one still descending, which
                # is exactly the question when a run reports 0/N converged. Subsampled to
                # ~200 points so a 200k-iteration solve does not write 20k numbers.
                "err_trace": getattr(self, "_err_trace", []),
                "approx_iters": getattr(self, "_last_iters", None),
                "converged": (getattr(self, "_last_iters", 0) or 0) < self.num_iter_max,
            }
            self.diagnostics_.append(d)
            log(f"  batch {b}: {json.dumps(d)}")

        seen = cnt > 0
        if not seen.all():
            log(f"  {(~seen).sum()} source cells never sampled; "
                f"they will be mapped by k-NN extension")
        self.anchors_ = Xs[seen]
        self.displacements_ = acc[seen] / cnt[seen, None] - Xs[seen]
        log(f"  fitted on {seen.sum()} anchors, mean |displacement| "
            f"{np.linalg.norm(self.displacements_, axis=1).mean():.3f}")
        return self

    # -- apply -------------------------------------------------------------- #
    def transform(self, X, k=15):
        """Push arbitrary source-space points onto the target manifold."""
        from sklearn.neighbors import NearestNeighbors

        if self.anchors_ is None:
            raise RuntimeError("call fit first")
        nn = NearestNeighbors(n_neighbors=min(k, len(self.anchors_))).fit(self.anchors_)
        dist, idx = nn.kneighbors(X)
        # inverse-distance weights, so a cell that is itself an anchor is
        # dominated by its own displacement
        w = 1.0 / (dist + 1e-8)
        w /= w.sum(1, keepdims=True)
        disp = (w[:, :, None] * self.displacements_[idx]).sum(1)
        return X + disp


def _mean_perplexity(G):
    if len(G) == 0:
        return float("nan")
    P = G / G.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), axis=1)
    return np.exp(H).mean()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def energy_distance(X, Y, n=2000, seed=0):
    """Two-sample energy distance. Zero iff the distributions match, and unlike
    a raw Wasserstein number it is comparable before/after because it does not
    depend on the sample size the same way."""
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(n, len(Y)), replace=False)]
    xy = cdist(X, Y).mean()
    xx = cdist(X, X).mean()
    yy = cdist(Y, Y).mean()
    return float(2 * xy - xx - yy)


def dataset_discriminability(X, Y, seed=0, n=4000):
    """How well can a classifier still tell the two sets apart? 0.5 = the
    transported source is indistinguishable from the target, 1.0 = untouched
    domain gap. This is the single most informative number here: OT can reduce
    a distributional distance while leaving the clouds trivially separable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(n, len(Y)), replace=False)]
    Z = np.vstack([X, Y])
    y = np.r_[np.zeros(len(X)), np.ones(len(Y))]
    clf = LogisticRegression(max_iter=2000)
    return float(cross_val_score(clf, Z, y, cv=3, scoring="roc_auc").mean())


def neighbour_composition(P_src, P_tgt, tgt_labels, k=15):
    """Which target states do the transported cells land in? If the LUAD data
    has Tregs and exhausted cells and every transported control cell lands on
    naive/central-memory, the map has simply not moved them far enough -- or
    reg_m is letting it destroy all the hard-to-match mass."""
    from sklearn.neighbors import NearestNeighbors
    import pandas as pd
    nn = NearestNeighbors(n_neighbors=k).fit(P_tgt)
    _, idx = nn.kneighbors(P_src)
    lab = np.asarray(tgt_labels)[idx].ravel()
    s = pd.Series(lab).value_counts(normalize=True)
    return s


def condition_collapse(P_raw, P_mapped, labels, P_tgt, tgt_labels, log):
    """Did the map erase the differences BETWEEN source conditions?

    The source-vs-target checks cannot see this failure: a map that squashes
    rest, stim8hr and stim48hr onto one spot in LUAD scores a *better*
    discriminability than one that keeps them apart, because collapsing reduces
    the spread that makes the source identifiable. So measure it directly.

    Barycentric projection is a conditional mean and entropic reg smooths it
    further, so the transported cloud is systematically less dispersed than the
    target and averages land in dense regions. Pairwise AUC between conditions
    before vs after says how much of the between-condition structure survived:
    ~0.5 after = collapsed, a small drop from the 'before' value = preserved.
    """
    import itertools
    import numpy as np
    res = {"pairwise_auc_before": {}, "pairwise_auc_after": {},
           "composition_after_by_condition": {}}
    labels = np.asarray(labels)
    conds = sorted(set(labels.tolist()))
    if len(conds) < 2:
        return None
    for a, b in itertools.combinations(conds, 2):
        ia, ib = labels == a, labels == b
        key = f"{a}_vs_{b}"
        res["pairwise_auc_before"][key] = dataset_discriminability(P_raw[ia], P_raw[ib])
        res["pairwise_auc_after"][key] = dataset_discriminability(P_mapped[ia], P_mapped[ib])
        log(f"  condition separation {key}: AUC {res['pairwise_auc_before'][key]:.3f} "
            f"-> {res['pairwise_auc_after'][key]:.3f}")
    drops = [res["pairwise_auc_before"][k] - res["pairwise_auc_after"][k]
             for k in res["pairwise_auc_before"]]
    res["mean_auc_drop"] = float(np.mean(drops))
    res["collapsed"] = bool(max(res["pairwise_auc_after"].values()) < 0.60)
    log(f"  mean AUC drop {res['mean_auc_drop']:+.3f}; "
        f"{'CONDITIONS COLLAPSED' if res['collapsed'] else 'conditions preserved'}")

    # Same question in interpretable form: do the three conditions land on the
    # same LUAD states? Identical compositions = collapsed, regardless of AUC.
    if tgt_labels is not None:
        for c in conds:
            comp = neighbour_composition(P_mapped[labels == c], P_tgt, tgt_labels)
            res["composition_after_by_condition"][c] = comp.head(12).to_dict()
            log(f"  nearest-LUAD-state composition after mapping [{c}]:\n{comp.head(8)}")
    return res


def validate(P_src_raw, P_src_mapped, P_tgt, space, args, log):
    res = {}
    res["energy_before"] = energy_distance(P_src_raw, P_tgt, seed=args.seed)
    res["energy_after"] = energy_distance(P_src_mapped, P_tgt, seed=args.seed)
    res["auc_before"] = dataset_discriminability(P_src_raw, P_tgt, seed=args.seed)
    res["auc_after"] = dataset_discriminability(P_src_mapped, P_tgt, seed=args.seed)
    log("validation: " + json.dumps({k: round(v, 4) for k, v in res.items()}))

    tobs = space["target_obs"]
    for key in ("cell_type_fine", "cell_type"):
        if key in tobs:
            comp_before = neighbour_composition(P_src_raw, P_tgt, tobs[key].values)
            comp_after = neighbour_composition(P_src_mapped, P_tgt, tobs[key].values)
            log(f"nearest-target-{key} composition, before mapping:\n"
                f"{comp_before.head(12)}")
            log(f"nearest-target-{key} composition, after mapping:\n"
                f"{comp_after.head(12)}")
            log(f"actual target {key} composition:\n"
                f"{tobs[key].value_counts(normalize=True).head(12)}")
            res[f"composition_after_{key}"] = comp_after.head(20).to_dict()
            # The acceptance criterion. Discriminability is unreliable here: after
            # per-dataset standardisation the clouds can already be linearly
            # inseparable (auc_before ~ 0.5), so "0.5 after" proves nothing. What the
            # map is FOR is making the source land on the target's states in the
            # target's proportions, so score exactly that: L1 between the composition
            # of nearest target states and the true target composition. It must GO
            # DOWN. In the reg_m=1.0 run it went 0.148 -> 0.315, i.e. the map pushed
            # control cells toward naive/TCM and away from Treg/pre-exh/exh.
            actual = tobs[key].value_counts(normalize=True)
            states = set(actual.index) | set(comp_before.index) | set(comp_after.index)
            l1 = lambda c: float(sum(abs(c.get(s, 0.0) - actual.get(s, 0.0)) for s in states))
            res["composition_l1_before"] = l1(comp_before)
            res["composition_l1_after"] = l1(comp_after)
            res["composition_l1_improved"] = bool(
                res["composition_l1_after"] < res["composition_l1_before"])
            log(f"composition L1 vs true target: {res['composition_l1_before']:.3f} -> "
                f"{res['composition_l1_after']:.3f} "
                f"({'better' if res['composition_l1_improved'] else 'WORSE'})")
            break

    # Collapse check, only meaningful when several conditions were pooled into
    # one fit (--condition all).
    sobs = space["source_obs"]
    if "stim_condition" in sobs and sobs["stim_condition"].nunique() > 1:
        log("condition-collapse check:")
        tgt_lab = None
        for key in ("cell_type_fine", "cell_type"):
            if key in tobs:
                tgt_lab = tobs[key].values
                break
        cc = condition_collapse(P_src_raw, P_src_mapped,
                                sobs["stim_condition"].values, P_tgt, tgt_lab, log)
        if cc is not None:
            res["condition_collapse"] = cc
    return res


# --------------------------------------------------------------------------- #

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, f"ot_{args.condition}_{args.direction}.log"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    log(f"args: {vars(args)}")
    np.random.seed(args.seed)

    marson_ctrl, marson_pert, luad = load_datasets(args, log)
    if args.n_target > luad.n_obs:
        log(f"  --n-target {args.n_target} exceeds the target pool ({luad.n_obs}); "
            f"lowering to {luad.n_obs}")
        args.n_target = luad.n_obs

    if args.direction == "ctrl_to_luad":
        source, target = marson_ctrl, luad
        extra = [marson_pert] if marson_pert is not None else None
    else:
        source, target = luad, marson_ctrl
        extra = None
        if args.transport_perturbed:
            log("--transport-perturbed ignored for direction=luad_to_ctrl")

    Ps, Pt, space, Pe = build_shared_space(source, target, args, log, extra=extra)

    log(f"fitting OT map ({args.solver})")
    ot_map = OTBarycentricMap(
        solver=args.solver, reg=args.reg, reg_m=args.reg_m,
        n_source=args.n_source, n_target=args.n_target,
        n_batches=args.n_batches, seed=args.seed,
        num_iter_max=args.num_iter_max,
    ).fit(Ps, Pt, log=log)

    log("applying map to all source cells")
    Ps_mapped = ot_map.transform(Ps, k=args.knn_oos)

    # Persist the fitted map. anchors_/displacements_ ARE the map: transform() is a k-NN
    # lookup over them plus an addition, so saving them makes the ~17 h Sinkhorn solve
    # reusable on new data instead of discarded when the process exits. The coordinate frame
    # has to go with them -- gene order and the scaler that put cells into that frame -- or
    # the arrays are numbers with no way to place new data beside them. PCA fits are not
    # saved; --n-pcs 0 is the only mode used, where pca is None and the coordinates ARE the
    # standardised gene space. Written after fit and before validation so a failure in
    # validation does not cost the solve.
    map_path = os.path.join(args.out_dir, f"ot_map_{args.condition}_{args.direction}.npz")
    if space["pca"] is not None:
        log(f"  NOTE: --n-pcs {args.n_pcs} was used, so the saved map is in PCA space; "
            f"reusing it requires the same PCA fit, which is not persisted")
    np.savez_compressed(
        map_path,
        anchors=ot_map.anchors_.astype(np.float32),
        displacements=ot_map.displacements_.astype(np.float32),
        genes=np.array(space["hvg"]),
        mu_s=np.asarray(space["mu_s"], dtype=np.float32),
        sd_s=np.asarray(space["sd_s"], dtype=np.float32),
        mu_t=np.asarray(space["mu_t"], dtype=np.float32),
        sd_t=np.asarray(space["sd_t"], dtype=np.float32),
        knn_oos=np.array(args.knn_oos),
        scale=np.array(args.scale),
        n_pcs=np.array(args.n_pcs),
        reg=np.array(args.reg),
        condition=np.array(args.condition),
        direction=np.array(args.direction))
    log(f"saved fitted map: {ot_map.anchors_.shape[0]} anchors x "
        f"{ot_map.anchors_.shape[1]} dims "
        f"({os.path.getsize(map_path) / 1e6:.1f} MB) -> {os.path.basename(map_path)}")

    res = validate(Ps, Ps_mapped, Pt, space, args, log)
    res["diagnostics"] = ot_map.diagnostics_
    with open(os.path.join(args.out_dir,
                           f"metrics_{args.condition}_{args.direction}.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=str)

    # ---- write results ---- #
    import anndata as ad
    import pandas as pd

    def _obj_index(i):
        # pandas 3 re-infers an arrow string dtype from .astype(str), so go through
        # a numpy object array, which it leaves alone
        return pd.Index(np.asarray(i, dtype=object), dtype=object)

    def h5ad_safe(a):
        """Force obs/var to plain object strings, in place, before writing.

        pandas 3 makes every new string index and text column Arrow-backed, and
        anndata refuses to write those unless `allow_write_nullable_strings` is
        toggled. Job 3349244 ran all 24 batches and the full validation, then died
        on exactly this while writing obs['_index'] -- a two-hour job lost at the
        final step, with a truncated h5ad left behind.

        Toggling the setting is NOT the fix: it writes an encoding the older
        anndata in scgpt_conda cannot read ("No read method registered for
        IOSpec(encoding_type='nullable-string-array')"), and scgpt_conda is where
        the downstream scoring lives. Casting to object keeps the file readable in
        both environments, verified round-trip. var matters too: AnnData generates
        its index itself, so sanitising obs alone still fails.
        """
        for attr in ("obs", "var"):
            df = getattr(a, attr).copy()
            df.index = _obj_index(df.index)
            for c in df.columns:
                if isinstance(df[c].dtype, pd.CategoricalDtype):
                    df[c] = pd.Categorical(
                        np.asarray(df[c].astype(object), dtype=object),
                        categories=_obj_index([str(x) for x in df[c].cat.categories]))
                elif pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
                    df[c] = pd.Series(np.asarray(df[c].astype(object), dtype=object),
                                      index=df.index, dtype=object)
            setattr(a, attr, df)
        return a

    # metrics nest dicts, bools and floats; a JSON string round-trips cleanly and
    # sidesteps anndata's rules on what an uns value may contain
    ot_uns = {"args": json.dumps(vars(args)),
              "metrics": json.dumps({k: v for k, v in res.items() if k != "diagnostics"},
                                    default=str)}

    def with_readout(P_mapped, obs_df, mode=None):
        """AnnData for transported cells, with expression if a readout was asked for.

        `mode` selects which readout applies: the control mapping and the perturbed
        mapping are different jobs and take different readouts (see --readout-perturbed).
        """
        mode = args.readout if mode is None else mode
        if mode == "neighbour" and space["readout_expr"] is not None:
            X = neighbour_expression(P_mapped, Pt, space["readout_expr"],
                                     k=args.knn_readout, log=log)
            var = pd.DataFrame(index=space["readout_genes"])
        elif mode == "pca":
            X = latent_to_expression(P_mapped, space, which="target")
            var = pd.DataFrame(index=space["hvg"])
            log(f"  barycentric readout: {X.shape[0]} cells x {X.shape[1]} genes")
        else:
            X = np.zeros((len(obs_df), 1), dtype=np.float32)
            var = pd.DataFrame(index=["_placeholder"])
        a = ad.AnnData(X=X, obs=obs_df, var=var)
        a.uns["ot"] = ot_uns
        return a

    obs = space["source_obs"].copy()
    out = with_readout(Ps_mapped, obs)
    out.obsm["X_pca_source"] = Ps
    out.obsm["X_pca_transported"] = Ps_mapped

    if args.write_expression or args.readout == "pca":
        E = latent_to_expression(Ps_mapped, space, which="target")
        out = ad.AnnData(X=np.asarray(E, dtype=np.float32),
                         obs=obs,
                         var=pd.DataFrame(index=space["hvg"]))
        out.obsm["X_pca_source"] = Ps
        out.obsm["X_pca_transported"] = Ps_mapped
        out.uns["ot"] = dict(ot_uns, note="X is a PCA reconstruction on the log1p(CP10K) "
                                          "scale; not counts, may be negative")

    path = os.path.join(args.out_dir,
                        f"transported_{args.condition}_{args.direction}.h5ad")
    h5ad_safe(out)
    out.write_h5ad(path)
    log(f"wrote {path}")

    if Pe:
        Pp_mapped = ot_map.transform(Pe[0], k=args.knn_oos)
        pobs = marson_pert.obs.copy()
        pout = with_readout(Pp_mapped, pobs, mode=args.readout_perturbed)
        pout.obsm["X_pca_source"] = Pe[0]
        pout.obsm["X_pca_transported"] = Pp_mapped
        ppath = os.path.join(args.out_dir,
                             f"transported_perturbed_{args.condition}.h5ad")
        h5ad_safe(pout)
        pout.write_h5ad(ppath)
        log(f"wrote {ppath}")

    log("done")
    logf.close()


if __name__ == "__main__":
    main()
