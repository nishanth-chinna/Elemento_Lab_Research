print('Started')

import json
import os
import sys
import time
import copy
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Union, Optional
import warnings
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

import scanpy as sc
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import anndata as ad
ad.settings.allow_write_nullable_strings = True
import pandas as pd
import matplotlib.pyplot as plt

CD8_adata_path = '../../data/CD8_LUAD_data/CD8_raw_data.h5ad'
adata = sc.read_h5ad(CD8_adata_path)

print(adata)

# 1. QC filtering on combined object (or per-dataset before concat if preferred)
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# 2. Store raw counts
adata.layers["counts"] = adata.X.copy()
print(adata.X)

# 3. Normalize and log-transform jointly
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 4. Save log-normalized HVG subset for scGPT
adata.raw = adata

print(adata.X)
adata.write_h5ad('../../data/CD8_LUAD_data/CD8_preprocessed.h5ad')
print('Finished')