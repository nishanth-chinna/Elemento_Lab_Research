print('Started')

import argparse
import json
import os
import sys

def lr_to_tag(value):
    """
    Canonical compact directory tag for a learning rate.

    Python's float repr writes 1e-05 and 0.0001; the runs are named 1e-5 and 1e-4. Deriving
    the tag from the parsed float rather than echoing the string as typed means --lr 1e-5,
    1e-05 and 0.00001 all land in ONE directory instead of three, so a re-run with the value
    typed differently overwrites its predecessor rather than silently forking the grid.
    """
    mantissa, exponent = f"{float(value):e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


# Run-specific parameters, passed on the command line so one submit script drives the grid.
#   python perturbation_finetune_GSE119450.py --condition nostim --lr 1e-5 [--scgenept]
ap = argparse.ArgumentParser(description="Fine-tune scGPT/scGenePT on GSE119450 (CD8).")
ap.add_argument("--condition", default="nostim", choices=["full", "stim", "nostim"],
                help="which GSE119450 subset to train on. 'full' pools stimulated and "
                     "unstimulated cells; 'nostim' is the closest analogue to the CD4 "
                     "'rest' domain, which transferred best to LUAD.")
ap.add_argument("--lr", default="5e-5",
                help="learning rate. Normalised by lr_to_tag() for the results directory, "
                     "so 1e-5, 1e-05 and 0.00001 all name the same run.")
ap.add_argument("--run-tag", default="",
                help="suffix for the results directory, so a config can be re-trained without "
                     "overwriting the model already there. --run-tag repro writes to "
                     "..._perturbation_results_5e-6_repro; omitted, the path is unchanged.")
ap.add_argument("--scgenept", action="store_true",
                help="use scGenePT (GO-C gene embeddings) instead of plain scGPT")
ap.add_argument("--seed", type=int, default=42,
                help="RNG seed for training. Was hardcoded at 42; exposed so the seed "
                     "sensitivity of the CD8 ranking can be measured the way it was for CD4, "
                     "where the finetune seed moved rho_z on the old mem_eff-exhaust axis from "
                     "+0.324 to -0.382 while the PREDICT seed changed nothing. Pair it with "
                     "--run-tag so each seed writes its own directory.")
ap.add_argument("--epochs", type=int, default=15,
                help="training epochs (ceiling). 15 with early_stop 7 was tuned on the CD4 "
                     "validation curves; change only deliberately.")
args = ap.parse_args()

# lr_tag is the canonical form of --lr and is the ONLY thing that goes into a path; lr is
# the numeric value used by the optimiser. Keeping them apart also means the training loop
# reassigning `lr` from the scheduler cannot affect any directory name.
try:
    lr_value = float(args.lr)
except ValueError:
    ap.error(f"--lr must be a number, got {args.lr!r}")
lr_tag         = lr_to_tag(args.lr)
condition      = args.condition
using_scGenePT = args.scgenept
import time
import copy
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Union, Optional
import warnings
import psutil
import gc

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
home = '/home/fs01/nic4030/.local/lib/python3.11/site-packages'
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
#conda_env = '/athena/cayuga_0014/scratch/nic4030/scgpt_conda/lib/python3.11/site-packages'
if base in sys.path:
    sys.path.remove(base)
if home in sys.path:
    sys.path.remove(home)
#if conda_env not in sys.path:
    #sys.path.append(conda_env)
#sys.path.append(home)
#sys.path.append(base)
print(sys.path)

from sklearn.model_selection import train_test_split
if using_scGenePT:
    scgenept_path = '/athena/cayuga_0014/scratch/nic4030/scGenePT'
    if scgenept_path not in sys.path:
        sys.path.insert(0, scgenept_path)
    from models.scGenePT import scGenePT
    from utils.data_loading import initialize_go_embeddings, get_embs_to_include

import scanpy as sc
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torchtext
from torch import nn
from torch.nn import functional as F
from torchtext.vocab import Vocab, build_vocab_from_iterator
from torchtext._torchtext import (
    Vocab as VocabPybind,
)
import torch_geometric
from torch_geometric.loader import DataLoader
import gears
from gears import PertData, GEARS
from gears.inference import compute_metrics, deeper_analysis, non_dropout_analysis
from gears.utils import create_cell_graph_dataset_for_prediction
import gdown

import scgpt as scg
#from scgpt.model import model
from scgpt.model import TransformerGenerator
from scgpt.loss import (
    masked_mse_loss,
    criterion_neg_log_bernoulli,
    masked_relative_error,
)
from scgpt.tokenizer import tokenize_batch, pad_batch, tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed, map_raw_id_to_vocab_id
from scgpt.preprocess import Preprocessor
matplotlib.rcParams["savefig.transparent"] = False
warnings.filterwarnings("ignore")
set_seed(args.seed)

# settings for data prcocessing
pad_token = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]
pad_value = 0  # for padding values
pert_pad_id = 2

#n_hvg = 0  # number of highly variable genes
include_zero_gene = "all"  # include zero expr genes in training input, "all", "batch-wise", "row-wise", or False
max_seq_len = 1536
n_hvg = 5000
n_bins = 51
data_is_raw = True  # whether the input data is raw count data
#max_seq_len = 500

# settings for training
MLM = True  # whether to use masked language modeling, currently it is always on.
CLS = False  # celltype classification objective
CCE = False  # Contrastive cell embedding objective
MVC = False  # Masked value prediction for cell embedding
ECS = False  # Elastic cell similarity objective
cell_emb_style = "cls"
mvc_decoder_style = "inner product, detach"
amp = True
load_model = "../../../scGPT_human"
load_param_prefixs = [
    "encoder",
    "value_encoder",
    "transformer_encoder",
]
#load_param_prefixs = None  # if not None, only load the params that start with the prefix in the list
print(f"load_param_prefixs: {load_param_prefixs}")

# settings for optimizer
lr = lr_value
# The stim subset was run at 16 in the original scripts; nostim matches it so the two
# single-state conditions are trained identically and can be compared directly. full stays
# at 32, as in the original. Keyed to the condition rather than a flag so a run cannot be
# launched with a batch size that does not match how its condition was trained before.
batch_size = {"full": 32, "stim": 16, "nostim": 16}[condition]
eval_batch_size = batch_size
epochs = args.epochs
schedule_interval = 1
# Patience 7 with a 15-epoch ceiling. Measured over the 21 v2 runs: the best model
# appeared at epoch 6.7 on average and 17 of 21 runs then burned exactly 10 more
# epochs under the old patience of 10. Replaying the real validation curves, 15/7
# cuts 21% of the epochs and degrades the best validation loss in only two runs
# (rest_1e-6, stim8hr_1e-6, the two weakest) by at most 0.0013.
early_stop = 7

# settings for the model
embsize = 512  # embedding dimension
d_hid = 512  # dimension of the feedforward network model in nn.TransformerEncoder
nlayers = 12  # number of nn.TransformerEncoderLayer in nn.TransformerEncoder
nhead = 8  # number of heads in nn.MultiheadAttention
n_layers_cls = 3
dropout = 0.2  # dropout probability
# flash-attn is not installed in any of the envs here, so scGPT downgrades a True to False
# at construction time (generation_model.py) and builds standard nn.MultiheadAttention either
# way. Setting it False explicitly makes the attention parameter naming deterministic, which
# is what reconcile_qkv_naming() below relies on. Matches the CD4 script.
use_fast_transformer = False

# logging
log_interval = 10

# dataset and evaluation choices
split = "simulation"
data_name = "gse119450"

# The signature panels live in preprocess_GSE119450.py and perturbation_predict_GSE119450.py.
# Stale shorter copies used to sit here and fed cytotoxicity_perts / exhaustion_perts, which
# nothing read: perts_to_plot is set explicitly below. Removed so there is no third copy to
# drift out of step with the other two.

# Held-out perturbations to plot. These were FGFBP2 and CXCR6, copied from the CD4 script;
# neither is in this screen, which targets 20 genes, so both panels came out empty. SOCS1
# and CD5 are in the test split for all three conditions.
perts_to_plot = ['SOCS1+ctrl', 'CD5+ctrl']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Flat one-directory-per-run layout, matching the marson2025 (CD4) scripts, so a single
# evaluate_runs.py invocation can sweep both datasets. Replaces the old nested
# GSE119450_results/{arch}_{cond}/... convention, which differed between the base and stim
# scripts.
arch_tag = "scgenept_" if using_scGenePT else ""

# Appended to the results directory. Finetune and predict share one directory, so re-training
# a config in place replaces the best_model.pt that predict loads; a tag keeps the two apart.
run_suffix = ""
if args.run_tag:
    if not args.run_tag.replace("_", "").replace("-", "").isalnum():
        sys.exit(f"--run-tag must be alphanumeric with - or _ (got '{args.run_tag}')")
    run_suffix = f"_{args.run_tag}"

save_dir = Path(os.getcwd()) / f"../../../results/GSE119450_{condition}_{arch_tag}perturbation_results_{lr_tag}{run_suffix}"
save_dir.mkdir(parents=True, exist_ok=True)
model_save_dir = save_dir / "models"
model_save_dir.mkdir(parents=True, exist_ok=True)
metrics_save_dir = save_dir / "metrics"
metrics_save_dir.mkdir(parents=True, exist_ok=True)
plots_save_dir = save_dir / "plots/CD8_ctrl"
plots_save_dir.mkdir(parents=True, exist_ok=True)
signature_pert_results_save_dir = save_dir / "signature_pert_results/CD8_ctrl"
signature_pert_results_save_dir.mkdir(parents=True, exist_ok=True)
logger = scg.logger
scg.utils.add_file_handler(logger, save_dir / "run.log")
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"saving to save_dir: {save_dir}, model_save_dir: {model_save_dir}, metrics_save_dir: {metrics_save_dir}, plots_save_dir: {plots_save_dir}, signature_pert_results_save_dir: {signature_pert_results_save_dir}")

pert_data = PertData(str(Path(os.getcwd()) / "../../../data/GSE119450/"))
H5AD_SUFFIX = {"full": "", "stim": "_stim", "nostim": "_nostim"}[condition]
h5ad_path = f'../../../data/GSE119450/GSE119450_data/GSE119450_preprocessed{H5AD_SUFFIX}.h5ad'
adata = sc.read_h5ad(h5ad_path)
adata.obs['gene'] = adata.obs['condition'].apply(lambda x: x.split('+')[0] if x != 'ctrl' else 'non-targeting')
logger.info(f"Genes: {adata.obs['gene'].unique()}")
logger.info(adata.obs['condition'].value_counts())

# A perturbation whose target gene is absent from var_names cannot be scored downstream and
# its DE list comes back empty. Report it here rather than discovering it at scoring time.
pert_genes = [g for g in adata.obs['gene'].unique().tolist() if g != 'non-targeting']
missing = [g for g in pert_genes if g not in adata.var_names]
logger.info(f"Perturbation genes missing from var_names: {len(missing)}")
if missing:
    logger.warning(f"Missing genes: {missing}")

GEARS_DATASET = {"full": "GSE119450", "stim": "GSE119450_stim", "nostim": "GSE119450_nostim"}[condition]
# Built once by preprocess_GSE119450.py; see the note in the CD4 script. GEARS lowercases
# the dataset name for its directory, so GSE119450_nostim lives at data/GSE119450/gse119450_nostim.
pert_data.load(data_path=str(Path(os.getcwd()) / f"../../../data/GSE119450/{GEARS_DATASET.lower()}"))
pert_data.prepare_split(split=split, seed=1)
pert_data.get_dataloader(batch_size=batch_size, test_batch_size=eval_batch_size)

# ── DE Gene Diagnostic for All Test Perturbations ─────────────────────────────

logger.info("=" * 60)
logger.info("DE GENE DIAGNOSTIC: ALL TEST PERTURBATIONS")
logger.info("=" * 60)

test_perts = pert_data.subgroup["test_subgroup"].get("unseen_single", [])

logger.info(f"Subgroup keys: {pert_data.subgroup['test_subgroup'].keys()}")
logger.info(f"All subgroup structure: {pert_data.subgroup}")

de_dict = pert_data.adata.uns.get("top_non_dropout_de_20", {})
logger.info(f"DE dict type: {type(de_dict)}")
logger.info(f"DE dict sample keys: {list(de_dict.keys())[:10]}")
logger.info(f"Total keys in DE dict: {len(de_dict)}")

for pert_key in test_perts:
    logger.info(f"\n--- {pert_key} ---")
    
    # Cell count
    pert_cells = pert_data.adata[pert_data.adata.obs["condition"] == pert_key]
    n_cells = pert_cells.n_obs
    logger.info(f"  N test cells: {n_cells}")
    
    # DE gene list
    de_idx = pert_data.adata.uns.get("top_non_dropout_de_20", {}).get('CD8_Tcell_' + pert_key + '_1+1', [])
    logger.info(f"  N DE genes: {len(de_idx)}")

    if len(de_idx) > 0:
        # Use label-based lookup:
        var_index = pert_data.adata.var.index  # the actual index of var (may be gene IDs)
        logger.info(f"adata.var index sample: {list(var_index[:5])}")
        logger.info(f"adata.var columns: {list(pert_data.adata.var.columns)}")
        # Then map DE IDs to gene names:
        de_idx_str = [str(i) for i in de_idx]
        de_genes = pert_data.adata.var.loc[
            pert_data.adata.var.index.isin(de_idx_str), "gene_name"
        ].values
        # Convert indices to gene names
        #de_idx = [int(i) for i in de_idx]
        #gene_names = pert_data.adata.var["gene_name"].values
        #de_genes = gene_names[de_idx]
        logger.info(f"DE gene names: {de_genes}")  # show first 5
    else:
        logger.info("  WARNING: Empty DE gene list, pearson_de will be 0")
        continue
    
    # Check DE genes are in adata (use var index labels, not gene names)
    available_idx = [s for s in de_idx_str if s in pert_data.adata.var.index]
    logger.info(f"  N DE genes in adata: {len(available_idx)}/{len(de_idx_str)}")

    if len(available_idx) == 0:
        logger.info("  WARNING: No DE genes found in adata.var, pearson_de will be 0")
        continue

    # Expression variance of DE genes across test cells
    expr = pert_cells[:, available_idx].X
    if hasattr(expr, "toarray"):
        expr = expr.toarray()
    
    variances = expr.var(axis=0)
    n_zero_var = int((variances == 0).sum())
    mean_var = float(variances.mean())
    
    logger.info(f"  Mean DE gene variance: {mean_var:.6f}")
    logger.info(f"  N zero-variance DE genes: {n_zero_var}/{len(available_idx)}")
    
    if n_zero_var == len(available_idx):
        logger.info("  WARNING: ALL DE genes have zero variance, pearson_de will be 0")
    elif n_zero_var > 0:
        logger.info(f"  WARNING: {n_zero_var} DE genes have zero variance")
    
    if n_cells < 10:
        logger.info(f"  WARNING: Very few test cells ({n_cells}), metrics unreliable")

logger.info("=" * 60)
logger.info("END OF DIAGNOSTIC")
logger.info("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────

if load_model is not None:
    model_dir = Path(load_model)
    model_config_file = model_dir / "args.json"
    model_file = model_dir / "best_model.pt"
    vocab_file = model_dir / "vocab.json"

    vocab = GeneVocab.from_file(vocab_file)
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
    
    pert_data.adata.var["id_in_vocab"] = [
        1 if gene in vocab else -1 for gene in pert_data.adata.var["gene_name"]
    ]

    gene_ids_in_vocab = np.array(pert_data.adata.var["id_in_vocab"])
    logger.info(
        f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes "
        f"in vocabulary of size {len(vocab)}."
    )
    genes = pert_data.adata.var["gene_name"].tolist()

    # model
    with open(model_config_file, "r") as f:
        model_configs = json.load(f)
    logger.info(
        f"Resume model from {model_file}, the model args will override the "
        f"config {model_config_file}."
    )
    embsize = model_configs["embsize"]
    nhead = model_configs["nheads"]
    d_hid = model_configs["d_hid"]
    nlayers = model_configs["nlayers"]
    n_layers_cls = model_configs["n_layers_cls"]
else:
    genes = pert_data.adata.var["gene_name"].tolist()
    vocab = Vocab(
        VocabPybind(genes + special_tokens, None)
    )  # bidirectional lookup [gene <-> int]
vocab.set_default_index(vocab["<pad>"])
gene_ids = np.array(
    [vocab[gene] if gene in vocab else vocab["<pad>"] for gene in genes], dtype=int
)
n_genes = len(genes)

ntokens = len(vocab)  # size of vocabulary
if using_scGenePT:
    models_dir = "/athena/cayuga_0014/scratch/nic4030/scGenePT/models/"
    model_type = "scgenept_go_c_gpt_concat"  # GO Cellular Component, concatenation mode

    dataset_genes = pert_data.adata.var["gene_name"].tolist()
    embs_to_include = get_embs_to_include(model_type)
    go_embs, go_emb_type, go_emb_dim, found_genes_go = initialize_go_embeddings(
        embs_to_include, dataset_genes, vocab, model_type, models_dir
    )
    logger.info(f"GO-C embedding coverage: {len(found_genes_go)}/{len(dataset_genes)} genes "
                f"({100*len(found_genes_go)/len(dataset_genes):.1f}%)")

    model = scGenePT(
        ntoken=ntokens, d_model=embsize, nhead=nhead, d_hid=d_hid, nlayers=nlayers,
        nlayers_cls=n_layers_cls, n_cls=1, vocab=vocab, n_perturbagens=2, dropout=dropout,
        pad_token=pad_token, pad_value=pad_value, pert_pad_id=pert_pad_id,
        use_fast_transformer=use_fast_transformer, embs_to_include=embs_to_include,
        genept_embs=None, genept_emb_type=None, genept_emb_size=None,
        go_embs_to_include=go_embs, go_emb_type=go_emb_type, go_emb_size=go_emb_dim,
    )
else:
    model = TransformerGenerator(
        ntokens, embsize, nhead, d_hid, nlayers,
        nlayers_cls=n_layers_cls, n_cls=1, vocab=vocab,
        dropout=dropout, pad_token=pad_token, pad_value=pad_value,
        pert_pad_id=pert_pad_id, do_mvc=MVC,
        cell_emb_style=cell_emb_style, mvc_decoder_style=mvc_decoder_style,
        use_fast_transformer=use_fast_transformer,
    )
def reconcile_qkv_naming(pretrained_dict, model_dict):
    """
    scGPT_human stores attention QKV as 'Wqkv.*'; standard nn.MultiheadAttention
    uses 'in_proj_*'. Without reconciling, every layer's query/key/value input
    projection silently fails the key match and does NOT load.
    """
    model_has_wqkv = any("Wqkv" in k for k in model_dict)
    ckpt_has_wqkv = any("Wqkv" in k for k in pretrained_dict)
    if ckpt_has_wqkv and not model_has_wqkv:
        pretrained_dict = {k.replace("Wqkv.", "in_proj_"): v for k, v in pretrained_dict.items()}
    elif model_has_wqkv and not ckpt_has_wqkv:
        pretrained_dict = {k.replace("in_proj_", "Wqkv."): v for k, v in pretrained_dict.items()}
    return pretrained_dict


if load_param_prefixs is not None and load_model is not None:
    # only load params that start with the prefix
    model_dict = model.state_dict()
    pretrained_dict = torch.load(model_file, map_location=device)
    pretrained_dict = reconcile_qkv_naming(pretrained_dict, model_dict)  # BEFORE the key/shape filter
    pretrained_dict = {
            k: v
            for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
    }
    pretrained_dict = {
        k: v
        for k, v in pretrained_dict.items()
        if any([k.startswith(prefix) for prefix in load_param_prefixs])
    }
    for k, v in pretrained_dict.items():
        logger.info(f"Loading params {k} with shape {v.shape}")
    # attention QKV must be among the loaded params, else the backbone is half-initialized
    assert any(("in_proj" in k) or ("Wqkv" in k) for k in pretrained_dict), \
        "Attention QKV weights did NOT load, checkpoint/model naming mismatch not resolved"
    logger.info(f"Total pretrained tensors loaded: {len(pretrained_dict)}")
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)  # strict=False: GO layers are new
elif load_model is not None:
    try:
        model.load_state_dict(torch.load(model_file, map_location=device), strict=False)
        logger.info(f"Loading all model params from {model_file}")
    except:
        # only load params that are in the model and match the size
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_file, map_location=device)
        pretrained_dict = reconcile_qkv_naming(pretrained_dict, model_dict)  # BEFORE the key/shape filter
        pretrained_dict = {
            k: v
            for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        for k, v in pretrained_dict.items():
            logger.info(f"Loading params {k} with shape {v.shape}")
        assert any(("in_proj" in k) or ("Wqkv" in k) for k in pretrained_dict), \
            "Attention QKV weights did NOT load, checkpoint/model naming mismatch not resolved"
        logger.info(f"Total pretrained tensors loaded: {len(pretrained_dict)}")
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)  # strict=False: GO layers are new
model.to(device)
logger.info(f"Model params loaded from {model_file}")

criterion = masked_mse_loss
criterion_cls = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, schedule_interval, gamma=0.9)
scaler = torch.cuda.amp.GradScaler(enabled=amp)

def train(model: nn.Module, train_loader: torch.utils.data.DataLoader) -> None:
    """
    Train the model for one epoch.
    """
    model.train()
    total_loss, total_mse = 0.0, 0.0
    start_time = time.time()

    num_batches = len(train_loader)
    for batch, batch_data in enumerate(train_loader):
        batch_size = len(batch_data.y)
        batch_data.to(device)
        x: torch.Tensor = batch_data.x  # (batch_size * n_genes, 2)
        ori_gene_values = x[:, 0].view(batch_size, n_genes)
        pert_flags = x[:, 1].long().view(batch_size, n_genes)
        target_gene_values = batch_data.y  # (batch_size, n_genes)

        if include_zero_gene in ["all", "batch-wise"]:
            if include_zero_gene == "all":
                input_gene_ids = torch.arange(n_genes, device=device, dtype=torch.long)
            else:
                input_gene_ids = (
                    ori_gene_values.nonzero()[:, 1].flatten().unique().sort()[0]
                )
            # sample input_gene_id
            if len(input_gene_ids) > max_seq_len:
                input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[
                    :max_seq_len
                ]
            input_values = ori_gene_values[:, input_gene_ids]
            input_pert_flags = pert_flags[:, input_gene_ids]
            target_values = target_gene_values[:, input_gene_ids]

            mapped_input_gene_ids = map_raw_id_to_vocab_id(input_gene_ids, gene_ids)
            mapped_input_gene_ids = mapped_input_gene_ids.repeat(batch_size, 1)

            # src_key_padding_mask = mapped_input_gene_ids.eq(vocab[pad_token])
            src_key_padding_mask = torch.zeros_like(
                input_values, dtype=torch.bool, device=device
            )

        with torch.cuda.amp.autocast(enabled=amp):
            output_dict = model.forward(
                mapped_input_gene_ids,
                input_values,
                input_pert_flags,
                src_key_padding_mask=src_key_padding_mask,
                CLS=CLS,
                CCE=CCE,
                MVC=MVC,
                ECS=ECS,
            )
            output_values = output_dict["mlm_output"]
            
            masked_positions = torch.ones_like(
                input_values, dtype=torch.bool
            )  # Use all
            loss = loss_mse = criterion(output_values, target_values, masked_positions)
            #loss = loss_mse = combined_loss(
            #    output_values,
            #    target_values,
            #    masked_positions,
            #    de_idx=all_de_idx,
            #    de_weight=10.0,
            #    down_weight=2.5,
            #    alpha=0.3,
            #)

        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("always")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=False if scaler.is_enabled() else True,
            )
            if len(w) > 0:
                logger.warning(
                    f"Found infinite gradient. This may be caused by the gradient "
                    f"scaler. The current scale is {scaler.get_scale()}. This warning "
                    "can be ignored if no longer occurs after autoscaling of the scaler."
                )
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.empty_cache()

        total_loss += loss.item()
        total_mse += loss_mse.item()
        if batch % log_interval == 0 and batch > 0:
            lr = scheduler.get_last_lr()[0]
            ms_per_batch = (time.time() - start_time) * 1000 / log_interval
            cur_loss = total_loss / log_interval
            cur_mse = total_mse / log_interval
            # ppl = math.exp(cur_loss)
            logger.info(
                f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | "
                f"lr {lr:05.5f} | ms/batch {ms_per_batch:5.2f} | "
                f"loss {cur_loss:5.2f} | mse {cur_mse:5.2f} |"
            )
            total_loss = 0
            total_mse = 0
            start_time = time.time()

def evaluate(model: nn.Module, val_loader: torch.utils.data.DataLoader) -> float:
    """
    Evaluate the model on the evaluation data.
    """
    model.eval()
    total_loss = 0.0
    total_error = 0.0

    with torch.no_grad():
        for batch, batch_data in enumerate(val_loader):
            logger.info(f'Percent Complete: {batch / len(val_loader) * 100}%')
            # Get overall system memory information
            mem = psutil.virtual_memory()
            # Used memory
            logger.info(f"Used RAM: {mem.used / (1024**3):.2f} GB")
            batch_size = len(batch_data.y)
            batch_data.to(device)
            x: torch.Tensor = batch_data.x  # (batch_size * n_genes, 2)
            ori_gene_values = x[:, 0].view(batch_size, n_genes)
            pert_flags = x[:, 1].long().view(batch_size, n_genes)
            target_gene_values = batch_data.y  # (batch_size, n_genes)

            if include_zero_gene in ["all", "batch-wise"]:
                if include_zero_gene == "all":
                    input_gene_ids = torch.arange(n_genes, device=device)
                else:  # when batch-wise
                    input_gene_ids = (
                        ori_gene_values.nonzero()[:, 1].flatten().unique().sort()[0]
                    )

                # sample input_gene_id
                if len(input_gene_ids) > max_seq_len:
                    input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[
                        :max_seq_len
                    ]
                input_values = ori_gene_values[:, input_gene_ids]
                input_pert_flags = pert_flags[:, input_gene_ids]
                target_values = target_gene_values[:, input_gene_ids]

                mapped_input_gene_ids = map_raw_id_to_vocab_id(input_gene_ids, gene_ids)
                mapped_input_gene_ids = mapped_input_gene_ids.repeat(batch_size, 1)

                # src_key_padding_mask = mapped_input_gene_ids.eq(vocab[pad_token])
                src_key_padding_mask = torch.zeros_like(
                    input_values, dtype=torch.bool, device=input_values.device
                )
            with torch.cuda.amp.autocast(enabled=amp):
                output_dict = model(
                    mapped_input_gene_ids,
                    input_values,
                    input_pert_flags,
                    src_key_padding_mask=src_key_padding_mask,
                    CLS=CLS,
                    CCE=CCE,
                    MVC=MVC,
                    ECS=ECS,
                    do_sample=True,
                )
                output_values = output_dict["mlm_output"]

                masked_positions = torch.ones_like(
                    input_values, dtype=torch.bool, device=input_values.device
                )
                #loss = combined_loss(
                    #output_values,
                    #target_values,
                    #masked_positions,
                    #de_idx=all_de_idx,
                    #de_weight=10.0,
                    #down_weight=2.5,
                    #alpha=0.3,
                #)
                loss = criterion(output_values, target_values, masked_positions)
            total_loss += loss.item()
            total_error += masked_relative_error(
                output_values, target_values, masked_positions
            ).item()
    return total_loss / len(val_loader), total_error / len(val_loader)

def eval_perturb(
    loader: DataLoader, model: TransformerGenerator, device: torch.device
) -> Dict:
    """
    Run model in inference mode using a given data loader
    """

    model.eval()
    model.to(device)
    pert_cat = []
    pred = []
    truth = []
    pred_de = []
    truth_de = []
    results = {}
    logvar = []

    for itr, batch in enumerate(loader):
        logger.info(f'Percent Complete: {itr / len(loader) * 100}%')
        batch.to(device)
        pert_cat.extend(batch.pert)

        with torch.no_grad():
            p = model.pred_perturb(batch, include_zero_gene, gene_ids=gene_ids)
            t = batch.y
            pred.extend(p.cpu())
            truth.extend(t.cpu())

            # Differentially expressed genes
            for itr, de_idx in enumerate(batch.de_idx):
                pred_de.append(p[itr, de_idx])
                truth_de.append(t[itr, de_idx])

    # all genes
    results["pert_cat"] = np.array(pert_cat)
    pred = torch.stack(pred)
    truth = torch.stack(truth)
    results["pred"] = pred.detach().cpu().numpy().astype(float)
    results["truth"] = truth.detach().cpu().numpy().astype(float)

    pred_de = torch.stack(pred_de)
    truth_de = torch.stack(truth_de)
    results["pred_de"] = pred_de.detach().cpu().numpy().astype(float)
    results["truth_de"] = truth_de.detach().cpu().numpy().astype(float)

    return results

def testing(
    data, model: TransformerGenerator, device: torch.device, prefix
):

    #test_loader = pert_data.dataloader["test_loader"]
    test_res = eval_perturb(data, model, device)
    test_metrics, test_pert_res = compute_metrics(test_res)
    # test_metrics = compute_perturbation_metrics(
    #     test_res, pert_data.adata[pert_data.adata.obs["condition"] == "ctrl"]
    # )
    logger.info(test_metrics)
    preds = test_res["pred_de"]
    logger.info(f"pred_de mean across perts: {preds.mean():.4f}")
    logger.info(f"pred_de std across perts: {preds.std():.4f}")
    logger.info(f"Are all perts predicting same thing? std per gene: {preds.std(axis=0).mean():.6f}")

    deeper_res = deeper_analysis(pert_data.adata, test_res)
    non_dropout_res = non_dropout_analysis(pert_data.adata, test_res)

    metrics = ["pearson_delta", "pearson_delta_de"]
    metrics_non_dropout = [
        "pearson_delta_top20_de_non_dropout",
        "pearson_top20_de_non_dropout",
    ]
    subgroup_analysis = {}
    for name in pert_data.subgroup["test_subgroup"].keys():
        subgroup_analysis[name] = {}
        for m in metrics:
            subgroup_analysis[name][m] = []

        for m in metrics_non_dropout:
            subgroup_analysis[name][m] = []

    for name, pert_list in pert_data.subgroup["test_subgroup"].items():
        for pert in pert_list:
            for m in metrics:
                subgroup_analysis[name][m].append(deeper_res[pert][m])

            for m in metrics_non_dropout:
                subgroup_analysis[name][m].append(non_dropout_res[pert][m])

    # Report the mean, and skip subgroups with no perturbations. A simulation split of
    # single-gene knockouts leaves combo_seen0/1/2 empty, so logging them unconditionally
    # emitted nine "nan" lines per run from np.mean([]).
    for name, result in subgroup_analysis.items():
        for m in result.keys():
            values = subgroup_analysis[name][m]
            if not values:
                continue
            logger.info("test_" + name + "_" + m + ": " + str(np.mean(values)))
    empty = [n for n, r in subgroup_analysis.items()
             if not any(r[m] for m in r)]
    if empty:
        logger.info(f"Subgroups with no test perturbations, not reported: {empty}")

    # Collapse to {mean, n} for the JSON. The per-perturbation values are NOT duplicated
    # here: they are written to *_test_pert_res.json keyed by perturbation name, which is
    # the form a paired comparison between runs actually needs. Storing them again as bare
    # arrays in split order meant the only way to know which value belonged to which
    # perturbation was to assume the split ordering had not changed.
    subgroup_summary = {
        name: {m: {"mean": float(np.mean(v)) if v else None, "n": len(v)}
               for m, v in result.items()}
        for name, result in subgroup_analysis.items()
    }

    # Save the dicts in json. This block runs AFTER deeper_analysis()/non_dropout_analysis()
    # so their per-perturbation output can be persisted alongside compute_metrics'. Before,
    # the dump happened first and the delta metrics survived only as subgroup means inside an
    # append-only run.log, which made it impossible to test whether the difference between
    # two runs was real: a paired test needs the per-perturbation values.
    def jsonable(x):
        if isinstance(x, dict):
            return {k: jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [jsonable(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    merged_pert_res = {p: dict(v) for p, v in test_pert_res.items()}
    for source in (deeper_res, non_dropout_res):
        for p, vals in source.items():
            merged_pert_res.setdefault(p, {}).update(
                {k: v for k, v in vals.items() if k in set(metrics) | set(metrics_non_dropout)}
            )

    with open(f"{metrics_save_dir}/{prefix}_test_metrics.json", "w") as f:
        json.dump(jsonable(test_metrics), f)
    with open(f"{metrics_save_dir}/{prefix}_test_pert_res.json", "w") as f:
        json.dump(jsonable(merged_pert_res), f)
    with open(f"{metrics_save_dir}/{prefix}_test_subgroup_analysis.json", "w") as f:
        json.dump(jsonable(subgroup_summary), f)
    logger.info(f"Saved per-perturbation metrics for {len(merged_pert_res)} perturbations "
                f"({sorted(set().union(*(set(v) for v in merged_pert_res.values())))})")

# -----------------------------------------------------------------------------

test_loader = pert_data.dataloader['test_loader']
testing(test_loader, model, device, 'initial')

best_val_loss = float("inf")
best_model = None
patience = 0
epoch_init = 1

val_losses_history = []
train_loader = pert_data.dataloader['train_loader']
valid_loader = pert_data.dataloader['val_loader']
val_loss, val_mre = evaluate(
    model,
    valid_loader,
)
logger.info(
    f"Initial evaluation on {data_name}, valid loss/mse {val_loss:5.4f} |"
)
for epoch in range(epoch_init, epochs + 1):
    epoch_start_time = time.time()
    train_loader = pert_data.dataloader["train_loader"]
    valid_loader = pert_data.dataloader["val_loader"]
    logger.info(f'Epoch: {epoch}')
    train(
        model,
        train_loader,
    )
    val_loss, val_mre = evaluate(
        model,
        valid_loader,
    )
    val_losses_history.append(val_loss)
    elapsed = time.time() - epoch_start_time
    logger.info("-" * 89)
    logger.info(
        f"| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | "
        f"valid loss/mse {val_loss:5.4f} |"
    )
    logger.info("-" * 89)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model = copy.deepcopy(model)
        logger.info(f"Best model with score {best_val_loss:5.4f}")
        patience = 0
    else:
        patience += 1
        if patience >= early_stop:
            logger.info(f"Early stop at epoch {epoch}")
            break
    scheduler.step()
torch.save(best_model.state_dict(), model_save_dir / "best_model.pt")
logger.info(f"Best model saved in {model_save_dir}")
# Add this right after training loop completes, before inference
logger.info(f"Training completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Best val loss achieved: {best_val_loss:.4f}")
# Check checkpoint modification time
ckpt_path = model_save_dir / "best_model.pt"
mod_time = os.path.getmtime(ckpt_path)
logger.info(f"Checkpoint last modified: {time.ctime(mod_time)}")

epoch_history = list(range(1, epoch + 1))
plt.plot(epoch_history, val_losses_history)
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Validation Loss over Epochs")
plt.savefig(model_save_dir / "validation_loss.png")
plt.close()

logger.info("Emptying cache to prepare for testing...")
torch.cuda.empty_cache()
test_loader = pert_data.dataloader['test_loader']
testing(test_loader, best_model, device, 'final')