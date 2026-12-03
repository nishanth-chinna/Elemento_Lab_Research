print('Started')

import json
import os
import sys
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
conda_env = '/athena/cayuga_0014/scratch/nic4030/scgpt_conda/lib/python3.11/site-packages'
if base in sys.path:
    sys.path.remove(base)
if home in sys.path:
    sys.path.remove(home)
if conda_env not in sys.path:
    sys.path.append(conda_env)
sys.path.append(home)
sys.path.append(base)
print(sys.path)

from sklearn.model_selection import train_test_split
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
set_seed(42)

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
load_model = "scGPT_human"
load_param_prefixs = [
    "encoder",
    "value_encoder",
    "transformer_encoder",
]
#load_param_prefixs = None  # if not None, only load the params that start with the prefix in the list
print(f"load_param_prefixs: {load_param_prefixs}")

# settings for optimizer
lr = 1e-4
batch_size = 32
eval_batch_size = 32
epochs = 30
schedule_interval = 1
early_stop = 7

# settings for the model
embsize = 512  # embedding dimension
d_hid = 512  # dimension of the feedforward network model in nn.TransformerEncoder
nlayers = 12  # number of nn.TransformerEncoderLayer in nn.TransformerEncoder
nhead = 8  # number of heads in nn.MultiheadAttention
n_layers_cls = 3
dropout = 0.2  # dropout probability
use_fast_transformer = True  # whether to use fast transformer

# logging
log_interval = 10

# dataset and evaluation choices
split = "simulation"
data_name = "gse119450"
#perts_to_plot = ["GATA3+ctrl"]
cytotoxicity_signature = [
    "PRF1",
    "GNLY",
    "NKG7",
    "GZMB",
    "GZMH",
    "CTSW",
    "CST7",
]
exhaustion_signature = [
    "PDCD1",
    "HAVCR2",
    "LAG3",
    "TIGIT",
    "CTLA4",
    "ENTPD1",
    "TOX",
    "CXCL13",
    "LAYN",
]
cytotoxicity_perts = [gene + '+ctrl' for gene in cytotoxicity_signature]
exhaustion_perts = [gene + '+ctrl' for gene in exhaustion_signature]
perts_to_plot = cytotoxicity_perts + exhaustion_perts

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

save_dir = Path(os.getcwd()) / "GSE119450_perturbation_results"
save_dir.mkdir(parents=True, exist_ok=True)
print(f"saving to {save_dir}")

logger = scg.logger
scg.utils.add_file_handler(logger, save_dir / "run.log")
# log running date and current git commit
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")

pert_data = PertData(os.getcwd())
h5ad_path = 'GSE119450_data/GSE119450_RAW.h5ad'
adata = sc.read_h5ad(h5ad_path)
adata.obs['gene'] = adata.obs['condition'].apply(lambda x: x.split('+')[0] if x != 'ctrl' else 'non-targeting')
logger.info(f"Genes: {adata.obs['gene'].unique()}")
print(adata.X)
plt.figure(figsize=(8, 4))
if hasattr(adata.X, 'toarray'):
    plt.hist(adata.X.data)
else:
    plt.hist(adata.X[adata.X > 0].flatten())
plt.yscale('log')
plt.savefig(Path(os.getcwd()) / "histogram1.png", dpi=150, bbox_inches='tight')
plt.show()

sc.pp.normalize_total(adata)
sc.pp.log1p(adata) # This is the log normalization step
sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat_v3")
adata = adata[:, adata.var['highly_variable'] | 
              adata.var['gene_name'].isin(adata.obs['gene'].unique()) | 
              adata.var['gene_name'].isin(cytotoxicity_signature + exhaustion_signature)
            ].copy()
#print(adata.X.shape)
print(adata.X)
plt.figure(figsize=(8, 4))
if hasattr(adata.X, 'toarray'):
    plt.hist(adata.X.data)
else:
    plt.hist(adata.X[adata.X > 0].flatten())
plt.savefig(Path(os.getcwd()) / "histogram2.png", dpi=150, bbox_inches='tight')
plt.show()

pert_data.new_data_process(dataset_name='GSE119450_hvg', adata=adata)
print(pert_data.adata.X)
plt.figure(figsize=(8, 4))
if hasattr(pert_data.adata.X, 'toarray'):
    plt.hist(pert_data.adata.X.data)
else:
    plt.hist(pert_data.adata.X[pert_data.adata.X > 0].flatten())
plt.savefig(Path(os.getcwd()) / "histogram3.png", dpi=150, bbox_inches='tight')
plt.show()
#pert_data.load(data_path='./GSE119450_hvg/')
pert_data.prepare_split(split=split, seed=1)
pert_data.get_dataloader(batch_size=batch_size, test_batch_size=eval_batch_size)
#pert_data_no_split = copy.deepcopy(pert_data)
#pert_data_no_split.prepare_split(split='no_split', seed=1)
#no_split_loader = pert_data_no_split.get_dataloader(batch_size=batch_size)['test_loader']
print(pert_data.adata.X)
plt.figure(figsize=(8, 4))
if hasattr(pert_data.adata.X, 'toarray'):
    plt.hist(pert_data.adata.X.data)
else:
    plt.hist(pert_data.adata.X[pert_data.adata.X > 0].flatten())
plt.savefig(Path(os.getcwd()) / "histogram4.png", dpi=150, bbox_inches='tight')
plt.show()