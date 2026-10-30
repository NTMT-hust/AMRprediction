$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python drug_model/train_drug_embeddings_gine.py --epochs 500 --patience 100
if ($LASTEXITCODE -ne 0) { throw "Drug GNN training failed" }

python train.py --split holdout-sites --epochs 1000 --patience 100
if ($LASTEXITCODE -ne 0) { throw "SHINE training failed" }