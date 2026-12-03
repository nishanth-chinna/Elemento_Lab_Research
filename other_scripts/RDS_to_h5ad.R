library(Seurat)
library(SeuratDisk)
library(anndataR)

seurat_obj <- readRDS("../../data/CD4_LUAD_data/CD4_harmony_Subject.ID_2023-05-14.rds")

# Fix metadata
colnames(seurat_obj@meta.data) <- gsub("\\.", "_", colnames(seurat_obj@meta.data))
seurat_obj@meta.data <- data.frame(
  lapply(seurat_obj@meta.data, function(x) {
    if (is.factor(x)) as.character(x)
    else if (is.character(x)) iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT")
    else x
  }),
  row.names = rownames(seurat_obj@meta.data),
  stringsAsFactors = FALSE
)

DefaultAssay(seurat_obj) <- "RNA"

# Use write_h5ad directly — no as_AnnData needed
write_h5ad(
  seurat_obj,
  path = "../../data/CD4_LUAD_data/CD4_raw_data.h5ad",
  assay_name = "RNA",
  x_mapping = "counts",
  obs_mapping = TRUE,
  var_mapping = TRUE,
  obsm_mapping = list(
    X_pca     = "pca",
    X_harmony = "harmony",
    X_umap    = "umap"
  )
)


