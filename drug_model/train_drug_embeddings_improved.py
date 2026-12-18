"""Self-supervised molecular GNN for learning drug embeddings from SMILES.

Trains with SGD + Stochastic Weight Averaging (SWA) on DrugCentral molecules
(drugcentral_name_smiles.csv, split into train/val) and evaluates on the >100
DRIAMS antibiotics (drug_smiles_mapping (1).csv) as the held-out test set.
Saves embeddings for the DRIAMS antibiotics to drug_embeddings_all.npy / .csv.
"""

from train import main

if __name__ == "__main__":
    main()
