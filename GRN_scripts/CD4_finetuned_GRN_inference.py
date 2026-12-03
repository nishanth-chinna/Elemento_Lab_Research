print('Started')

# =============================================================================
# Fine-tune the pretrained whole-human scGPT model on a custom (LUAD) dataset
# with the self-supervised masked-expression objective, then run the
# embedding-based GRN workflow on the FINE-TUNED gene embeddings.
#
# There is no "GRN objective" in scGPT. GRN inference is a read-out of the gene
# embedding table. So we fine-tune the standard masked-value-prediction (MLM)
# objective on LUAD, which reshapes that table, and only THEN cluster it.
# The HVG set used for fine-tuning == the gene set used for the GRN, so the
# genes whose embeddings get updated are exactly the ones we cluster.
# =============================================================================

# ------------------------------------------------------------------ SET THESE
lr              = 1e-4          # fine-tune LR (higher than your 1e-6 pert LR is fine for MLM)
n_hvg           = 1200         # genes for BOTH fine-tuning inputs AND the GRN (keep them equal)
n_bins          = 51
mask_ratio      = 0.4          # fraction of expression values masked for the MLM objective
epochs          = 15
batch_size      = 32
eval_batch_size = 32
early_stop      = 5
grn_resolution  = 40           # Louvain resolution for gene-program extraction (tutorial default)
min_program_sz  = 5            # keep clusters with >= this many genes

# dataset-specific columns / paths -- VERIFY against your LUAD adata
h5ad_path    = "../../../data/luad_data/CD4_raw_data.h5ad"   # <-- your LUAD file
celltype_col = "cell_type"     # <-- adata.obs column with cell-type labels (for metagene scoring)
batch_col    = None            # <-- e.g. "sample"/"batch" to enable batch objective; None disables it
gene_col     = "gene_name"     # <-- adata.var column holding gene symbols
load_model   = "../../../scGPT_human"   # <-- the WHOLE-HUMAN pretrained model dir

# objective toggles
do_mvc = True    # masked value prediction for cell embedding (GEPC) -- helps shape embeddings
do_ecs = False   # elastic cell similarity -- optional regularizer

# validation / comparison
run_enrichment  = True                 # Reactome enrichment per program (needs internet on the node)
enrichr_gene_set = "Reactome_2022"     # Enrichr library for the comparison
# ---------------------------------------------------------------------------

import json, os, sys, time, copy, warnings
from pathlib import Path
from typing import Dict
import numpy as np

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# --- (mirror your environment's sys.path hygiene) --------------------------
home = '/home/fs01/nic4030/.local/lib/python3.11/site-packages'
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
for p in (base, home):
    if p in sys.path:
        sys.path.remove(p)

import scanpy as sc
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import scgpt as scg
from scgpt.model import TransformerModel                       # NOTE: TransformerModel, not TransformerGenerator
from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.loss import masked_mse_loss, masked_relative_error
from scgpt.preprocess import Preprocessor
from scgpt.utils import set_seed
from scgpt.tasks import GeneEmbedding                          # the GRN helper used by the tutorial

warnings.filterwarnings("ignore")
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pad_token   = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]
pad_value   = -2
mask_value  = -1
max_seq_len = n_hvg + 1        # +1 for the <cls> token
include_zero_gene = False      # for MLM we tokenize expressed genes (tutorial-style)
amp = True

# ------------------------------------------------------------------ OUTPUT DIRS
save_dir = Path(os.getcwd()) / f"../../../results/luad_grn_finetuned_{str(lr)}"
model_save_dir = save_dir / "models";   model_save_dir.mkdir(parents=True, exist_ok=True)
grn_save_dir   = save_dir / "grn";      grn_save_dir.mkdir(parents=True, exist_ok=True)
logger = scg.logger
scg.utils.add_file_handler(logger, save_dir / "run.log")
logger.info(f"Run start {time.strftime('%Y-%m-%d %H:%M:%S')} | save_dir={save_dir}")

# =============================================================================
# 1. LOAD + PREPROCESS LUAD  (this is where YOUR data selects the gene set)
# =============================================================================
adata = sc.read_h5ad(h5ad_path)
if gene_col not in adata.var:
    adata.var[gene_col] = adata.var_names
adata.var["gene_name"] = adata.var[gene_col].astype(str)

# vocab from the pretrained model -- keep only genes the model knows
model_dir = Path(load_model)
vocab = GeneVocab.from_file(model_dir / "vocab.json")
for s in special_tokens:
    if s not in vocab:
        vocab.append_token(s)
adata.var["id_in_vocab"] = [1 if g in vocab else -1 for g in adata.var["gene_name"]]
adata = adata[:, adata.var["id_in_vocab"] >= 0].copy()
logger.info(f"{adata.n_vars} genes kept after vocab match")

preprocessor = Preprocessor(
    use_key="X",
    filter_gene_by_counts=3,
    filter_cell_by_counts=False,
    normalize_total=1e4,
    result_normed_key="X_normed",
    log1p=True,
    result_log1p_key="X_log1p",
    subset_hvg=n_hvg,
    hvg_flavor="seurat_v3",
    binning=n_bins,
    result_binned_key="X_binned",
)
preprocessor(adata, batch_key=batch_col)

genes    = adata.var["gene_name"].tolist()
gene_ids = np.array(vocab(genes), dtype=int)
n_genes  = len(genes)
vocab.set_default_index(vocab[pad_token])
logger.info(f"GRN/fine-tune gene set: {n_genes} HVGs")

# =============================================================================
# 2. BUILD MODEL + LOAD PRETRAINED WEIGHTS (with your QKV reconciliation)
# =============================================================================
with open(model_dir / "args.json") as f:
    cfg = json.load(f)
embsize = cfg["embsize"]; nhead = cfg["nheads"]; d_hid = cfg["d_hid"]
nlayers = cfg["nlayers"]; n_layers_cls = cfg.get("n_layers_cls", 3)

use_batch = batch_col is not None
num_batch_labels = adata.obs[batch_col].nunique() if use_batch else 0
if use_batch:
    adata.obs["batch_id"] = adata.obs[batch_col].astype("category").cat.codes.values

# NOTE: TransformerModel's constructor args vary slightly across scGPT versions.
# If you hit a TypeError, diff these kwargs against your installed scgpt.model.TransformerModel.
model = TransformerModel(
    ntoken=len(vocab),
    d_model=embsize,
    nhead=nhead,
    d_hid=d_hid,
    nlayers=nlayers,
    nlayers_cls=n_layers_cls,
    n_cls=1,
    vocab=vocab,
    dropout=0.2,
    pad_token=pad_token,
    pad_value=pad_value,
    do_mvc=do_mvc,
    do_dab=False,
    use_batch_labels=use_batch,
    num_batch_labels=num_batch_labels,
    domain_spec_batchnorm=False,
    input_emb_style="continuous",
    cell_emb_style="cls",
    mvc_decoder_style="inner product",
    ecs_threshold=0.3,
    explicit_zero_prob=False,
    use_fast_transformer=False,          # keep standard attention (matches your setup)
    pre_norm=False,
)

def _reconcile_qkv_naming(pretrained_dict, model_dict):
    """scGPT_human stores QKV as 'Wqkv.*'; nn.MultiheadAttention uses 'in_proj_*'."""
    model_has = any("Wqkv" in k for k in model_dict)
    ckpt_has  = any("Wqkv" in k for k in pretrained_dict)
    if ckpt_has and not model_has:
        return {k.replace("Wqkv.", "in_proj_"): v for k, v in pretrained_dict.items()}
    if model_has and not ckpt_has:
        return {k.replace("in_proj_", "Wqkv."): v for k, v in pretrained_dict.items()}
    return pretrained_dict

model_dict = model.state_dict()
pretrained = torch.load(model_dir / "best_model.pt", map_location=device)
pretrained = _reconcile_qkv_naming(pretrained, model_dict)
# load EVERYTHING that matches (backbone + MLM/MVC decoder heads), not just the encoder prefix,
# because MLM fine-tuning needs a warm-started expression decoder.
pretrained = {k: v for k, v in pretrained.items()
              if k in model_dict and v.shape == model_dict[k].shape}
assert any(("in_proj" in k) or ("Wqkv" in k) for k in pretrained), \
    "Attention QKV weights did NOT load -- naming mismatch not resolved"
logger.info(f"Loaded {len(pretrained)} pretrained tensors "
            f"(incl. embedding: {'encoder.embedding.weight' in pretrained})")
model_dict.update(pretrained)
model.load_state_dict(model_dict, strict=False)
model.to(device)

def extract_embeddings(m):
    """Gene token embeddings straight from the encoder table (tutorial-style)."""
    m.eval()
    with torch.no_grad():
        e = m.encoder(torch.tensor(gene_ids, dtype=torch.long, device=device))
    return e.detach().cpu().numpy()

# snapshot the PRETRAINED (zero-shot) embeddings BEFORE any fine-tuning
emb_pretrained = extract_embeddings(model)
np.save(grn_save_dir / "gene_embeddings_pretrained.npy", emb_pretrained)

# =============================================================================
# 3. TOKENIZE + MASK  (build MLM training tensors)
# =============================================================================
all_counts = adata.layers["X_binned"]
all_counts = all_counts.toarray() if hasattr(all_counts, "toarray") else all_counts
idx = np.arange(adata.n_obs)
train_idx, valid_idx = train_test_split(idx, test_size=0.1, random_state=42,
                                        shuffle=True)

def _tokenize(rows):
    return tokenize_and_pad_batch(
        all_counts[rows], gene_ids, max_len=max_seq_len, vocab=vocab,
        pad_token=pad_token, pad_value=pad_value,
        append_cls=True, include_zero_gene=include_zero_gene,
    )

tok_train, tok_valid = _tokenize(train_idx), _tokenize(valid_idx)

def _make_dataset(tok, rows):
    masked = random_mask_value(tok["values"], mask_ratio=mask_ratio,
                               mask_value=mask_value, pad_value=pad_value)
    tensors = {
        "gene_ids": tok["genes"],
        "values": masked,               # input (masked)
        "target_values": tok["values"], # ground truth
    }
    if use_batch:
        tensors["batch_labels"] = torch.from_numpy(
            adata.obs["batch_id"].values[rows]).long()
    return tensors

train_t, valid_t = _make_dataset(tok_train, train_idx), _make_dataset(tok_valid, valid_idx)

class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, d): self.d = d
    def __len__(self):     return self.d["gene_ids"].shape[0]
    def __getitem__(self, i): return {k: v[i] for k, v in self.d.items()}

train_loader = torch.utils.data.DataLoader(SeqDataset(train_t), batch_size=batch_size, shuffle=True)
valid_loader = torch.utils.data.DataLoader(SeqDataset(valid_t), batch_size=eval_batch_size, shuffle=False)

# =============================================================================
# 4. FINE-TUNE (masked-expression objective)
# =============================================================================
criterion = masked_mse_loss
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
scaler    = torch.cuda.amp.GradScaler(enabled=amp)

def _run_batch(batch, train: bool):
    input_gene_ids = batch["gene_ids"].to(device)
    input_values   = batch["values"].to(device)
    target_values  = batch["target_values"].to(device)
    src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
    batch_labels = batch["batch_labels"].to(device) if use_batch else None
    with torch.cuda.amp.autocast(enabled=amp):
        out = model(
            input_gene_ids, input_values,
            src_key_padding_mask=src_key_padding_mask,
            batch_labels=batch_labels,
            CLS=False, CCE=False, MVC=do_mvc, ECS=do_ecs,
        )
        masked_positions = input_values.eq(mask_value)
        loss = criterion(out["mlm_output"], target_values, masked_positions)
        if do_mvc and "mvc_output" in out:
            loss = loss + criterion(out["mvc_output"], target_values, masked_positions)
        if do_ecs and "loss_ecs" in out:
            loss = loss + 10.0 * out["loss_ecs"]
    mre = masked_relative_error(out["mlm_output"], target_values, masked_positions)
    return loss, mre

best_val = float("inf"); best_model = None; patience = 0
for epoch in range(1, epochs + 1):
    t0 = time.time()
    model.train()
    for batch in train_loader:
        loss, _ = _run_batch(batch, train=True)
        model.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
        scaler.step(optimizer); scaler.update()
    model.eval()
    with torch.no_grad():
        vl = [ _run_batch(b, train=False) for b in valid_loader ]
        val_loss = float(np.mean([l.item() for l, _ in vl]))
    logger.info(f"epoch {epoch:3d} | val mse {val_loss:.4f} | {time.time()-t0:.1f}s")
    if val_loss < best_val:
        best_val, best_model, patience = val_loss, copy.deepcopy(model), 0
    else:
        patience += 1
        if patience >= early_stop:
            logger.info(f"Early stop @ {epoch}"); break
    scheduler.step()

model = best_model if best_model is not None else model
torch.save(model.state_dict(), model_save_dir / "best_model.pt")
logger.info(f"Fine-tuned model saved | best val mse {best_val:.4f}")

# =============================================================================
# 5. EXTRACT FINE-TUNED EMBEDDINGS + DRIFT CHECK vs PRETRAINED
# =============================================================================
emb_finetuned = extract_embeddings(model)
np.save(grn_save_dir / "gene_embeddings_finetuned.npy", emb_finetuned)

def _row_cosine(a, b):
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (an * bn).sum(1)

cos = _row_cosine(emb_pretrained, emb_finetuned)          # per-gene cosine pre vs post
l2  = np.linalg.norm(emb_finetuned - emb_pretrained, axis=1)
logger.info("=" * 60)
logger.info("EMBEDDING DRIFT (pretrained -> fine-tuned)")
logger.info(f"  per-gene cosine  : mean {cos.mean():.4f}  median {np.median(cos):.4f}  min {cos.min():.4f}")
logger.info(f"  per-gene L2 shift: mean {l2.mean():.4f}  median {np.median(l2):.4f}  max {l2.max():.4f}")
if cos.mean() > 0.999:
    logger.warning("  Embeddings barely moved (cosine ~1). LR too low, too few epochs, or too few "
                   "genes got gradient signal -- the GRN will be ~identical to zero-shot.")
order = np.argsort(cos)                                    # most-shifted = smallest cosine
logger.info(f"  10 most-shifted genes : {[genes[i] for i in order[:10]]}")
logger.info(f"  10 least-shifted genes: {[genes[i] for i in order[-10:]]}")
logger.info("=" * 60)

# =============================================================================
# 6. GRN + ENRICHMENT ON BOTH EMBEDDINGS  (zero-shot vs fine-tuned)
# =============================================================================
# NOTE: GeneEmbedding method signatures vary a little across scGPT versions;
# if any call errors, check scgpt/tasks/grn.py in your install.
def run_grn(emb_matrix, tag):
    d  = {g: emb_matrix[i] for i, g in enumerate(genes)}
    ge = GeneEmbedding(d)
    gd = ge.get_adata(resolution=grn_resolution)
    mgs = ge.get_metagenes(gd)
    mgs = {k: v for k, v in mgs.items() if len(v) >= min_program_sz}
    outdir = grn_save_dir / tag; outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "metagenes.json", "w") as f:
        json.dump({str(k): list(v) for k, v in mgs.items()}, f, indent=2)
    ge.score_metagenes(adata, mgs)
    ge.plot_metagenes_scores(adata, mgs, celltype_col,
                             save=str(outdir / "metagene_scores.png"))
    logger.info(f"[{tag}] {len(mgs)} programs (>= {min_program_sz} genes)")
    return mgs, outdir

def enrich(mgs, outdir, tag):
    """Reactome enrichment per program; summarizes how many programs are significantly enriched."""
    if not run_enrichment:
        return {"n_programs": len(mgs)}
    import gseapy as gp
    n_sig, per_prog = 0, {}
    for k, gl in mgs.items():
        try:
            res = gp.enrichr(gene_list=list(gl), gene_sets=[enrichr_gene_set],
                             organism="Human", outdir=None).results
        except Exception as e:
            logger.warning(f"[{tag}] enrichr failed for program {k}: {e}")
            continue
        res = res.sort_values("Adjusted P-value")
        sig = res[res["Adjusted P-value"] < 0.05]
        top = res.iloc[0] if len(res) else None
        per_prog[str(k)] = {
            "n_genes": len(gl),
            "n_sig_terms": int(len(sig)),
            "top_term": (top["Term"] if top is not None else None),
            "top_adjp": (float(top["Adjusted P-value"]) if top is not None else None),
        }
        n_sig += int(len(sig) > 0)
    with open(outdir / "enrichment.json", "w") as f:
        json.dump(per_prog, f, indent=2)
    frac = n_sig / max(len(mgs), 1)
    logger.info(f"[{tag}] {n_sig}/{len(mgs)} programs with >=1 significant "
                f"{enrichr_gene_set} term (adj p<0.05) = {frac:.2%}")
    return {"n_programs": len(mgs), "n_enriched": n_sig, "frac_enriched": frac}

summary = {}
for tag, mat in [("pretrained", emb_pretrained), ("finetuned", emb_finetuned)]:
    mgs, outdir = run_grn(mat, tag)
    summary[tag] = enrich(mgs, outdir, tag)

logger.info("=" * 60)
logger.info("ZERO-SHOT vs FINE-TUNED SUMMARY")
for tag, s in summary.items():
    logger.info(f"  {tag:10s}: {s}")
logger.info("=" * 60)
with open(grn_save_dir / "comparison_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
logger.info("GRN workflow complete.")