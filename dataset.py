from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData
from driams_model.embedding_dataloader import DRIAMSEmbeddingDataset, DrugEmbeddingDataset


class CustomDataset(Dataset):
    def __init__(self, driams_path, drugs_path, pairs_path, drug_table=None):
        super().__init__()

        driams = self._load_split_dir_embeddings(Path(driams_path))

        drugs, self.drug_names = self._load_drug_embeddings(
            Path(drugs_path), Path(drug_table) if drug_table else None
        )
        self.pairs_df = pd.read_csv(pairs_path, dtype={"isolate_id": str})

        required = {"isolate_id", "drugname", "label"}
        missing = required - set(self.pairs_df.columns)
        if missing:
            raise ValueError(f"pairs.csv missing columns: {sorted(missing)}")

        self.pairs_df["isolate_id"] = (
            self.pairs_df["isolate_id"].astype(str).str.strip()
        )

        self.pairs_df["isolate_idx"] = (
            self.pairs_df["isolate_id"].map(self.isolate_to_idx)
        )

        # Pairs for isolates outside this split directory's embeddings (e.g. other
        # sites when using a-only) cannot be used; drop them rather than crash.
        unmatched = self.pairs_df["isolate_idx"].isna()
        if unmatched.all():
            examples = self.pairs_df["isolate_id"].head(5).tolist()
            raise ValueError(
                "No isolate IDs in pairs.csv match the metadata. "
                f"pairs examples: {examples}; "
                f"metadata examples: {list(self.isolate_to_idx)[:5]}. "
                "Check how isolate_id was generated."
            )
        if unmatched.any():
            print(
                f"[CustomDataset] Dropping {int(unmatched.sum()):,} pairs "
                f"({self.pairs_df.loc[unmatched, 'isolate_id'].nunique():,} isolates) "
                "without embeddings in this split."
            )
            self.pairs_df = self.pairs_df.loc[~unmatched].reset_index(drop=True)

        # Map drug names to the correct drug embedding rows.
        self.drug_to_idx = {
            name: idx for idx, name in enumerate(self.drug_names)
        }

        self.pairs_df["drug_idx"] = (
            self.pairs_df["drugname"]
            .astype(str)
            .str.strip()
            .map(self.drug_to_idx)
        )

        # Drug-class labels (e.g. 'Quinolones', 'Aminoglycosides') have no embedding.
        no_drug = self.pairs_df["drug_idx"].isna()
        if no_drug.any():
            missing_drugs = sorted(
                self.pairs_df.loc[no_drug, "drugname"].unique().tolist()
            )
            print(
                f"[CustomDataset] Dropping {int(no_drug.sum()):,} pairs with no drug "
                f"embedding: {missing_drugs}"
            )
            self.pairs_df = self.pairs_df.loc[~no_drug].reset_index(drop=True)

        self.pair_index = torch.tensor(
            self.pairs_df[["isolate_idx", "drug_idx"]]
            .to_numpy(dtype=np.int64),
            dtype=torch.long,
        )

        self.labels = torch.tensor(
            self.pairs_df["label"].to_numpy(dtype=np.int64),
            dtype=torch.long,
        )

        # Check that the pair indices point to existing embedding rows.
        if self.pair_index[:, 0].min() < 0 or self.pair_index[:, 0].max() >= len(driams):
            raise IndexError("isolate_id is outside the DRIAMS embedding array")
        if self.pair_index[:, 1].min() < 0 or self.pair_index[:, 1].max() >= len(drugs):
            raise IndexError("drugname is outside the drug embedding array")

        self.data = HeteroData()
        self.data["isolate"].x = torch.from_numpy(driams)
        self.data["drug"].x = torch.from_numpy(drugs)

    @staticmethod
    def _load_drug_embeddings(drugs_path: Path, drug_table: Path | None = None):

        if drug_table is not None and drug_table.is_file():
            drug_dataset = DrugEmbeddingDataset(drug_table)
            return drug_dataset.embeddings.numpy(), drug_dataset.drugs

        raw = np.load(drugs_path, allow_pickle=True)

        # Saved as a dict {drug_name: vector, ...}
        if raw.ndim == 0 and isinstance(raw.item(), dict):
            d = raw.item()
            if "embeddings" in d:
                names = [str(n).strip() for n in d["names"]] if "names" in d else None
                emb = np.asarray(d["embeddings"], dtype=np.float32)
            else:
                names = [str(n).strip() for n in d.keys()]
                emb = np.vstack([np.asarray(v, dtype=np.float32) for v in d.values()])
        else:
            names = None
            if raw.dtype == object and raw.ndim == 1:
                emb = np.vstack([np.asarray(v, dtype=np.float32) for v in raw])
            elif raw.dtype == object and raw.ndim == 2:
                try:
                    emb = raw.astype(np.float32)
                except (ValueError, TypeError):
                    names = [str(n).strip() for n in raw[:, 0]]
                    emb = raw[:, 1:].astype(np.float32)
            else:
                emb = np.asarray(raw, dtype=np.float32)

        if names is None:
            # Fall back to the CSV saved next to the .npy (column 'drug').
            csv_path = drugs_path.with_suffix(".csv")
            if not csv_path.exists():
                raise FileNotFoundError(
                    f"Drug names unavailable: {csv_path} not found next to {drugs_path}"
                )
            names = pd.read_csv(csv_path)["drug"].astype(str).str.strip().tolist()

        if len(names) != len(emb):
            raise ValueError(f"{len(names)} drug names but {len(emb)} embeddings")
        return emb, names

    def _load_split_dir_embeddings(self, split_dir: Path):
        all_embeddings = []
        all_metadata = []
        offset = 0

        for split in ("train", "val", "test"):
            embedding_dataset = DRIAMSEmbeddingDataset(split_dir, split)
            embeddings = embedding_dataset.embeddings.numpy()
            metadata = embedding_dataset.metadata.astype(str)

            if len(embeddings) != len(metadata):
                raise ValueError(
                    f"{split}: {len(embeddings)} embeddings but "
                    f"{len(metadata)} metadata records"
                )

            # Preserve the exact row correspondence.
            metadata = metadata.reset_index(drop=True)
            metadata["global_embedding_idx"] = (
                np.arange(len(metadata)) + offset
            )

            all_embeddings.append(embeddings)
            all_metadata.append(metadata)
            offset += len(embeddings)

        self.metadata = pd.concat(all_metadata, ignore_index=True)
        self.isolate_embeddings = np.concatenate(all_embeddings, axis=0)

        # Embedding-row ranges for each split, used to assign pairs to splits.
        self.isolate_split_ranges = {}
        start = 0
        for part, emb in zip(("train", "val", "test"), all_embeddings):
            self.isolate_split_ranges[part] = np.arange(start, start + len(emb))
            start += len(emb)

        # Prefer the actual isolate ID if the metadata contains one.
        if "isolate_id" in self.metadata.columns:
            self.metadata["isolate_id"] = (
                self.metadata["isolate_id"].astype(str).str.strip()
            )
            key_column = "isolate_id"

        else:
            # pairs.csv (data/extract_all_pairs.py) uses the raw DRIAMS `code` as
            # isolate_id; codes are unique UUIDs, so use them directly as the key.
            if "code" not in self.metadata.columns:
                raise ValueError("Metadata missing column: 'code'")

            self.metadata["isolate_id"] = self.metadata["code"].astype(str).str.strip()
            key_column = "isolate_id"

        if self.metadata[key_column].duplicated().any():
            duplicates = self.metadata.loc[
                self.metadata[key_column].duplicated(keep=False),
                key_column,
            ].head(10).tolist()

            raise ValueError(
                f"Duplicate isolate identifiers in metadata: {duplicates}"
            )

        self.isolate_to_idx = dict(
            zip(
                self.metadata[key_column],
                self.metadata["global_embedding_idx"].astype(int),
            )
        )

        return self.isolate_embeddings

    def get_pair_split_indices(self):
        """Maps pairs to train/val/test indices using a 'split' column or isolate membership."""
        if "split" in self.pairs_df.columns:
            split_col = self.pairs_df["split"].str.lower()
            return {
                part: np.flatnonzero((split_col == part).to_numpy())
                for part in ("train", "val", "test")
            }

        isolate_indices = self.pair_index[:, 0].numpy()
        return {
            part: np.flatnonzero(
                np.isin(isolate_indices, self.isolate_split_ranges[part])
            )
            for part in ("train", "val", "test")
        }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Pair shape is [2]: [isolate_id, drugname].
        return self.pair_index[idx], self.labels[idx]

    def build_split_graph(self, indices):
        """Build a standalone graph for one split (train, val or test).

        The graph holds only the isolates that occur in `indices` and an edge
        for every pair in `indices`. It shares no nodes or edges with the graphs
        of the other splits. Drug nodes keep their global indices.

        Returns (graph, local_pairs, labels). `local_pairs` has columns
        [local_isolate_idx, drug_idx] and indexes into this graph.
        """
        indices = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        pairs = self.pair_index[indices]
        labels = self.labels[indices]

        unique_isolates, local_isolate_idx = torch.unique(
            pairs[:, 0], return_inverse=True
        )
        local_pairs = torch.stack((local_isolate_idx, pairs[:, 1]), dim=1)

        graph = HeteroData()
        graph["isolate"].x = self.data["isolate"].x[unique_isolates]
        graph["drug"].x = self.data["drug"].x
        edges = local_pairs.T.contiguous()
        graph["isolate", "tested", "drug"].edge_index = edges
        graph["drug", "rev_tested", "isolate"].edge_index = edges.flip(0)
        return graph, local_pairs, labels
