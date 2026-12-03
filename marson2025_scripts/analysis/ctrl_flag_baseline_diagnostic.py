"""Does a zero-flag ("no perturbation") forward pass work as the control for Cohen's d,
in place of the REEP5 neutral-knockout prediction?

scGPT's pred_perturb reads only x[:,0] (expression) and x[:,1] (the 0/1 perturbation flag);
the gene NAME is used solely for batch_size = len(batch_data.pert). So an all-zero flag
vector is a genuine unperturbed query, and GEARS trains on exactly that input: its 'ctrl'
category sets pert_idx=None with an identity target (X=cell, y=same cell), and 'ctrl' is in
the train split while the train dataloader (pertdata.py:220) does not filter it out.

Measured here, all on ONE fixed 300-cell pool so every contrast is paired:
  1. identity    -- how close pred(zero-flag) is to the input cells (the training target)
  2. divergence  -- how far pred(zero-flag) sits from pred(REEP5) and pred(EMC7)
  3. footing     -- per-cell SD of each control, vs a perturbed prediction and vs raw cells
  4. offset      -- %positive dg_exhaust across perturbations under each control choice
Run on the Marson ctrl pool (in-distribution) so the LUAD domain shift is not a confound.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--condition", default="stim8hr")
ap.add_argument("--lr-tag", default="5e-6")
ap.add_argument("--n-perts", type=int, default=60)
ap.add_argument("--pool-size", type=int, default=300)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None)
a = ap.parse_args()

ROOT = Path("/athena/cayuga_0014/scratch/nic4030")
PRE  = ROOT / "scGPT_human"
GD   = ROOT / "data/marson2025_data"
CKPT = ROOT / f"results/marson2025_{a.condition}_perturbation_results_{a.lr_tag}/models/best_model.pt"
assert CKPT.exists(), f"no checkpoint at {CKPT}"

from gears import PertData
from gears.utils import create_cell_graph_for_prediction
from scgpt.model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab

pad_token, pad_value, pert_pad_id = "<pad>", 0, 2
include_zero_gene, eval_batch_size, amp, dropout = "all", 32, True, 0.2

print(f"[load] pert_data marson2025_{a.condition}", flush=True)
pert_data = PertData(str(GD)); pert_data.load(data_path=str(GD / f"marson2025_{a.condition}"))
pert_data.prepare_split(split="simulation", seed=1)

vocab = GeneVocab.from_file(PRE / "vocab.json")
for s in [pad_token, "<cls>", "<eoc>"]:
    if s not in vocab: vocab.append_token(s)
cfg = json.load(open(PRE / "args.json"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[load] device={device}  checkpoint={CKPT}", flush=True)
model = TransformerGenerator(
    len(vocab), cfg["embsize"], cfg["nheads"], cfg["d_hid"], cfg["nlayers"],
    nlayers_cls=cfg["n_layers_cls"], n_cls=1, vocab=vocab, dropout=dropout,
    pad_token=pad_token, pad_value=pad_value, pert_pad_id=pert_pad_id, do_mvc=False,
    cell_emb_style="cls", mvc_decoder_style="inner product, detach",
    use_fast_transformer=False)
model.load_state_dict(torch.load(CKPT, map_location=device)); model.to(device); model.eval()

ctrl = pert_data.adata[pert_data.adata.obs["condition"] == "ctrl"].copy()
if "gene_name" not in ctrl.var.columns: ctrl.var["gene_name"] = ctrl.var_names
idx = np.sort(np.random.default_rng(a.seed).choice(ctrl.n_obs, min(a.pool_size, ctrl.n_obs), replace=False))
pool = ctrl[idx].copy()
glist = pool.var["gene_name"].tolist()
gids  = np.array([vocab[g] if g in vocab else vocab[pad_token] for g in glist], dtype=int)
Xpool = pool.X.toarray() if hasattr(pool.X, "toarray") else np.asarray(pool.X)
print(f"[pool] {pool.n_obs} cells x {len(glist)} genes (seed={a.seed})", flush=True)

def run(graphs):
    out = []
    with torch.no_grad():
        for b in DataLoader(graphs, batch_size=eval_batch_size, shuffle=False):
            b.to(device)
            out.append(model.pred_perturb(b, include_zero_gene, gene_ids=gids, amp=amp).cpu().numpy())
    return np.concatenate(out, axis=0)

def pred_pert(gene):
    if gene not in glist: return None
    pi = [int(np.where(np.array(glist) == gene)[0][0])]
    return run([create_cell_graph_for_prediction(x, pi, [gene]).to(device) for x in Xpool])

def pred_zeroflag():
    # pert_idx = [] -> the loop in create_cell_graph_for_prediction never fires, flags stay 0.
    # pert=["ctrl"] is a one-element list exactly like the perturbed case, so len(batch.pert)
    # collates to the real batch size.
    gs = []
    for x in Xpool:
        pf = np.zeros(len(x))
        gs.append(Data(x=torch.Tensor(np.vstack([x, pf])).T, pert=["ctrl"]).to(device))
    return run(gs)

EXH = ["PDCD1","CXCL13","TOX","CTLA4","TIGIT","HAVCR2","LAG3","ENTPD1","TNFRSF9",
       "RGS1","RGS2","DUSP4","BTLA","CD200","IL21"]
g2i = {g:i for i,g in enumerate(glist)}
ei  = [g2i[g] for g in EXH if g in g2i]
print(f"[panel] exhaustion genes present: {len(ei)}/{len(EXH)}", flush=True)

def paired_d(P, C, cols):
    dif = P[:,cols] - C[:,cols]; sd = dif.std(0, ddof=1)
    return float(np.nanmean(np.where(sd>0, dif.mean(0)/np.maximum(sd,1e-12), np.nan)))

print("[run] zero-flag control ...", flush=True); Z = pred_zeroflag()
print("[run] REEP5 ...", flush=True);             R = pred_pert("REEP5")
print("[run] EMC7 ...", flush=True);              E = pred_pert("EMC7")

res = {"condition": a.condition, "lr_tag": a.lr_tag, "pool": int(pool.n_obs),
       "n_exh_genes": len(ei)}

# 1. identity: is pred(zero-flag) close to the input cells it was trained to reproduce?
res["identity_corr_zeroflag_vs_input"] = float(np.median(
    [np.corrcoef(Z[i], Xpool[i])[0,1] for i in range(len(Z))]))
res["identity_rmse_zeroflag_vs_input"] = float(np.sqrt(((Z - Xpool)**2).mean()))
if R is not None:
    res["identity_corr_reep5_vs_input"] = float(np.median(
        [np.corrcoef(R[i], Xpool[i])[0,1] for i in range(len(R))]))

# 2. divergence between the candidate controls
if R is not None:
    res["zeroflag_vs_reep5_mean_abs_delta"] = float(np.abs(Z.mean(0) - R.mean(0)).mean())
    res["zeroflag_vs_reep5_corr"] = float(np.corrcoef(Z.mean(0), R.mean(0))[0,1])
    res["zeroflag_vs_reep5_exh_paired_d"] = paired_d(R, Z, ei)   # does REEP5 itself look perturbed?
if E is not None:
    res["zeroflag_vs_emc7_exh_paired_d"] = paired_d(E, Z, ei)
    res["reep5_vs_emc7_exh_paired_d"] = paired_d(R, E, ei) if R is not None else None

# 3. variance footing: all three must be on the same scale or d is not comparable
res["percell_sd_zeroflag"] = float(Z.std(0, ddof=1).mean())
res["percell_sd_reep5"]    = float(R.std(0, ddof=1).mean()) if R is not None else None
res["percell_sd_rawcells"] = float(Xpool.std(0, ddof=1).mean())

# 4. systematic offset across perturbations, under each control
perts = [p.split("+")[0] for p in pert_data.adata.obs["condition"].unique()
         if p != "ctrl" and "+ctrl" in p]
perts = [p for p in perts if p in g2i and p not in ("REEP5","EMC7")][:a.n_perts]
print(f"[run] {len(perts)} perturbations for the offset test ...", flush=True)
dz, dr = [], []
for n, g in enumerate(perts):
    P = pred_pert(g)
    if P is None: continue
    keep = [c for c in ei if c != g2i.get(g)]      # leave-one-out, as the pipeline does
    dz.append(paired_d(P, Z, keep))
    if R is not None: dr.append(paired_d(P, R, keep))
    if (n+1) % 10 == 0: print(f"   {n+1}/{len(perts)}", flush=True)
dz, dr = np.array(dz), np.array(dr)
res["n_perts_scored"] = int(len(dz))
res["pct_positive_vs_zeroflag"] = float(100*(dz>0).mean())
res["pct_positive_vs_reep5"]    = float(100*(dr>0).mean()) if len(dr) else None
res["median_d_vs_zeroflag"]     = float(np.median(dz))
res["median_d_vs_reep5"]        = float(np.median(dr)) if len(dr) else None
res["sd_d_vs_zeroflag"]         = float(dz.std(ddof=1))
res["sd_d_vs_reep5"]            = float(dr.std(ddof=1)) if len(dr) else None
if len(dr):
    from scipy.stats import spearmanr
    res["rank_agreement_zeroflag_vs_reep5"] = float(spearmanr(dz, dr).correlation)

print("\n================ RESULTS ================")
for k, v in res.items():
    print(f"  {k:42s} {v if not isinstance(v,float) else round(v,5)}")
out = a.out or str(ROOT / f"results/ctrl_flag_diagnostic_{a.condition}_{a.lr_tag}.json")
json.dump(res, open(out,"w"), indent=2); print(f"\nwrote {out}")
