"""Load pretrained DRIAMS spectrum and drug embeddings with PyTorch DataLoaders."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class DRIAMSEmbeddingDataset(Dataset):
    """DRIAMS vectors paired row-by-row with the saved metadata CSV."""

    def __init__(self, run_dir: str | Path, split: str = "train"):
        run_dir = Path(run_dir)
        embedding_path = run_dir / f"embeddings_{split}.npz"
        metadata_path = run_dir / f"metadata_{split}.csv"
        if not embedding_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Missing {split} DRIAMS embeddings or metadata in {run_dir}. "
                "Run pretrain_driams.py first to generate them."
            )

        with np.load(embedding_path) as data:
            self.embeddings = torch.from_numpy(data["embeddings"].astype(np.float32))
        self.metadata = pd.read_csv(metadata_path).fillna("")
        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                f"Embedding/metadata row mismatch: {len(self.embeddings)} vs {len(self.metadata)}"
            )

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, index):
        metadata = {key: str(value) for key, value in self.metadata.iloc[index].items()}
        return self.embeddings[index], metadata


class DrugEmbeddingDataset(Dataset):
    """Drug vectors and their names from drug_embeddings_all.csv."""

    def __init__(self, csv_path: str | Path):
        table = pd.read_csv(csv_path)
        if "drug" not in table.columns:
            raise ValueError(f"Expected a 'drug' column in {csv_path}")
        self.drugs = table["drug"].astype(str).tolist()
        values = table.drop(columns="drug").apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Drug embeddings contain NaN or infinite values: {csv_path}")
        self.embeddings = torch.from_numpy(values)

    def __len__(self):
        return len(self.drugs)

    def __getitem__(self, index):
        return self.embeddings[index], self.drugs[index]


def create_embedding_loaders(
    driams_run_dir: str | Path,
    drug_csv: str | Path,
    split: str = "train",
    batch_size: int = 128,
    num_workers: int = 0,
    shuffle_driams: bool = True,
):
    """Return separate loaders; these embeddings are not paired across datasets."""
    driams_ds = DRIAMSEmbeddingDataset(driams_run_dir, split)
    drug_ds = DrugEmbeddingDataset(drug_csv)
    driams_loader = DataLoader(
        driams_ds,
        batch_size=batch_size,
        shuffle=shuffle_driams,
        num_workers=num_workers,
    )
    drug_loader = DataLoader(
        drug_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return driams_loader, drug_loader


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_dir = root / "driams_model" / "runs" / "driams_pretrain" / "holdout-sites"
    drug_csv = root / "drug_model" / "drug_embeddings_improved" / "drug_embeddings_all.csv"
    driams_loader, drug_loader = create_embedding_loaders(
        run_dir, drug_csv, split="train", batch_size=64
    )

    spectra_vectors, spectra_metadata = next(iter(driams_loader))
    drug_vectors, drug_names = next(iter(drug_loader))
    print("DRIAMS batch:", spectra_vectors.shape)
    print("DRIAMS metadata fields:", list(spectra_metadata))
    print("Drug batch:", drug_vectors.shape)
    print("Drug names:", drug_names[:5])
