import copy
import json
import os
from pathlib import Path
import sys
import warnings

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

import torch
from anndata import AnnData
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import pandas as pd
import tqdm
import gseapy as gp

from torchtext.vocab import Vocab
from torchtext._torchtext import (
    Vocab as VocabPybind,
)

import scgpt as scg
from scgpt.tasks import GeneEmbedding
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.model import TransformerModel
from scgpt.preprocess import Preprocessor
from scgpt.utils import set_seed

os.environ["KMP_WARNINGS"] = "off"
warnings.filterwarnings("ignore")

set_seed(42)
pad_token = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]
n_hvg = 2000
n_bins = 51
mask_value = -1
pad_value = -2
n_input_bins = n_bins

save_dir = Path(os.getcwd()) / f"../../results/CD8_zero_shot_GRN_inference"
save_dir.mkdir(parents=True, exist_ok=True)
logger = scg.logger
scg.utils.add_file_handler(logger, save_dir / "run.log")

# Specify model path; here we load the pre-trained scGPT blood model
model_dir = Path("drive/MyDrive/Colab Notebooks/scGPT_human")
model_config_file = model_dir / "args.json"
model_file = model_dir / "best_model.pt"
vocab_file = model_dir / "vocab.json"

vocab = GeneVocab.from_file(vocab_file)
for s in special_tokens:
    if s not in vocab:
        vocab.append_token(s)

# Retrieve model parameters from config files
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

gene2idx = vocab.get_stoi()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ntokens = len(vocab)  # size of vocabulary
model = TransformerModel(
    ntokens,
    embsize,
    nhead,
    d_hid,
    nlayers,
    vocab=vocab,
    pad_value=pad_value,
    n_input_bins=n_input_bins,
)

def _reconcile_qkv_naming(pretrained_dict, model_dict):
    """scGPT_human stores attention QKV as 'Wqkv.*'; standard nn.MultiheadAttention
    uses 'in_proj_*'. Without reconciling, every layer's query/key/value input
    projection silently fails the key match and does NOT load."""
    model_has_wqkv = any("Wqkv" in k for k in model_dict)
    ckpt_has_wqkv = any("Wqkv" in k for k in pretrained_dict)
    if ckpt_has_wqkv and not model_has_wqkv:
        pretrained_dict = {k.replace("Wqkv.", "in_proj_"): v for k, v in pretrained_dict.items()}
    elif model_has_wqkv and not ckpt_has_wqkv:
        pretrained_dict = {k.replace("in_proj_", "Wqkv."): v for k, v in pretrained_dict.items()}
    return pretrained_dict

try:
    model.load_state_dict(torch.load(model_file))
    logger.info(f"Loading all model params from {model_file}")
except:
    # only load params that are in the model and match the size
    model_dict = model.state_dict()
    pretrained_dict = torch.load(model_file, map_location=device)
    pretrained_dict = _reconcile_qkv_naming(pretrained_dict, model_dict)  # BEFORE the key/shape filter
    pretrained_dict = {
        k: v
        for k, v in pretrained_dict.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }
    # attention QKV must be among the loaded params, else the backbone is half-initialized
    assert any(("in_proj" in k) or ("Wqkv" in k) for k in pretrained_dict), \
        "Attention QKV weights did NOT load -- checkpoint/model naming mismatch not resolved"
    logger.info(f"Total pretrained tensors loaded: {len(pretrained_dict)}")
    for k, v in pretrained_dict.items():
        logger.info(f"Loading params {k} with shape {v.shape}")
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)

model.to(device)

adata = sc.read("drive/MyDrive/Colab Notebooks/normalized_CD8_no_hvg.h5ad", cache=True)  # 34233 × 28687
ori_batch_col = "Batch"
adata.obs["celltype"] = adata.obs["cell.type"].astype(str)
data_is_raw = False

# Preprocess the data following the scGPT data pre-processing pipeline
preprocessor = Preprocessor(
    use_key="X",  # the key in adata.layers to use as raw data
    filter_gene_by_counts=3,  # step 1 - can vary?
    filter_cell_by_counts=False,  # step 2
    #normalize_total=1e4,  # 3. whether to normalize the raw data and to what sum
    #result_normed_key="X_normed",  # the key in adata.layers to store the normalized data
    #log1p=data_is_raw,  # 4. whether to log1p the normalized data
    #result_log1p_key="X_log1p",
    subset_hvg=n_hvg,  # 5. whether to subset the raw data to highly variable genes
    hvg_flavor="seurat_v3" if data_is_raw else "cell_ranger",
    binning=n_bins,  # 6. whether to bin the raw data and to what number of bins
    result_binned_key="X_binned",  # the key in adata.layers to store the binned data
)
preprocessor(adata, batch_key="Batch")

# Retrieve the data-independent gene embeddings from scGPT
gene_ids = np.array([id for id in gene2idx.values()])
gene_embeddings = model.encoder(torch.tensor(gene_ids, dtype=torch.long).to(device))
gene_embeddings = gene_embeddings.detach().cpu().numpy()

# Filter on the intersection between the Immune Human HVGs found in step 1.2 and scGPT's 30+K foundation model vocab
gene_embeddings = {gene: gene_embeddings[i] for i, gene in enumerate(gene2idx.keys()) if gene in adata.var.index.tolist()}
logger.info('Retrieved gene embeddings for {} genes.'.format(len(gene_embeddings)))

# Construct gene embedding network
embed = GeneEmbedding(gene_embeddings)

# Perform Louvain clustering with desired resolution; here we specify resolution=40
gdata = embed.get_adata(resolution=2) # can vary?
# Retrieve the gene clusters
metagenes = embed.get_metagenes(gdata)
str_metagenes = {}
for mg, genes in metagenes.items():
  str_metagenes[mg] = str(genes)
logger.info(str_metagenes)
pd.DataFrame.from_dict(str_metagenes, orient="index").to_excel("drive/MyDrive/Colab Notebooks/metagenes.xlsx")

# Obtain the set of gene programs from clusters with #genes >= 3
mgs = dict()
for mg, genes in metagenes.items():
    if len(genes) > 1:
        mgs[mg] = genes
logger.info(f"Total gene programs (clusters with >= 2 genes): {len(mgs)}")

# Here are the gene programs identified
for prog, genes in mgs.items():
  logger.info(f"Gene program {prog}: {len(genes)} genes")

plt.figure(figsize=(20, 10))
sns.set(font_scale=0.6)
embed.score_metagenes(adata, metagenes)
embed.plot_metagenes_scores(adata, mgs, "celltype")
plt.savefig("drive/MyDrive/Colab Notebooks/gene_program_activation_human.png")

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

cytotoxicity_mgs = []
exhaustion_mgs = []

for mg in mgs:
  print('MG:', mg)
  CD_genes = mgs[mg]
  print(CD_genes)
  if any(item in cytotoxicity_signature for item in CD_genes):
    print("cytotoxicity")
    print(list(set(cytotoxicity_signature) & set(CD_genes)))
    cytotoxicity_mgs.append(mg)
  if any(item in exhaustion_signature for item in CD_genes):
    print("exhaustion")
    print(list(set(exhaustion_signature) & set(CD_genes)))
    exhaustion_mgs.append(mg)
  # Compute cosine similarities among genes in this gene program
  df_CD = pd.DataFrame(columns=['Gene', 'Similarity', 'Gene1'])
  for i in tqdm.tqdm(CD_genes):
    df = embed.compute_similarities(i, CD_genes)
    df['Gene1'] = i
    df_CD = pd.concat([df_CD, df], ignore_index=True)
  df_CD_sub = df_CD[df_CD['Similarity']<0.99].sort_values(by='Gene') # Filter out edges from each gene to itself

  input_node_weights = [(row['Gene'], row['Gene1'], round(row['Similarity'], 2)) for i, row in df_CD_sub.iterrows()]
  G = nx.Graph()
  G.add_weighted_edges_from(input_node_weights)

  filename = 'drive/MyDrive/Colab Notebooks/similarities_' + mg + '.xlsx'
  df_CD_sub.to_excel(filename)
print('Cytotoxicity MGs:', cytotoxicity_mgs)
print('Exhaustion MGs:', exhaustion_mgs)

# Plot the cosine similarity network; strong edges (> select threshold) are highlighted
thresh = 0
plt.figure(figsize=(20, 20))
widths = nx.get_edge_attributes(G, 'weight')

elarge = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] > thresh]
esmall = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] <= thresh]

pos = nx.spring_layout(G, k=0.4, iterations=15, seed=3)

width_large = {}
width_small = {}
for i, v in enumerate(list(widths.values())):
    if v > thresh:
        width_large[list(widths.keys())[i]] = v*20
    else:
        width_small[list(widths.keys())[i]] = max(v, 0)*20

nx.draw_networkx_edges(G, pos,
                       edgelist = width_small.keys(),
                       width=list(width_small.values()),
                       edge_color='lightblue',
                       alpha=0.8)
nx.draw_networkx_edges(G, pos,
                       edgelist = width_large.keys(),
                       width = list(width_large.values()),
                       alpha = 0.5,
                       edge_color = "blue",
                      )
# node labels
nx.draw_networkx_labels(G, pos, font_size=25, font_family="sans-serif")
# edge weight labels
d = nx.get_edge_attributes(G, "weight")
edge_labels = {k: d[k] for k in elarge}
nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=15)

ax = plt.gca()
ax.margins(0.08)
plt.axis("off")
plt.savefig("drive/MyDrive/Colab Notebooks/network_3.png")
plt.show()

