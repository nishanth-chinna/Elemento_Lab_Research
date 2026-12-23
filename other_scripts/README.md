# other_scripts

Utilities that belong to no single model.

| file | what it does |
|---|---|
| `RDS_to_h5ad.R` | converts a Seurat `.rds` into `.h5ad`, fixing the metadata so Python readers accept it. Used once on the LUAD TIL data; driven by `shell_scripts/setup/submit_RDS_to_h5ad.sh` |
