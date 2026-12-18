import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData
from data.splits import default_split_manifest_path, load_or_create_driams_split_manifest
from driams_model.embedding_dataloader import DRIAMSEmbeddingDataset, DrugEmbeddingDataset


class CustomDataset(Dataset):
    def __init__(
        self,
        driams_path=None,
        drugs_path=None,
        pairs_path=None,
        drug_table=None,
        isolate_features: str = "embedding",
        spectra_path: str | Path | None = None,
        spectra_norm: str = "peak",
        split_mode: str = "holdout-sites",
        k_folds: int = 5,
        seed: int = 42,
    ):
        super().__init__()
        if isolate_features not in ("embedding", "raw-spectra"):
            raise ValueError(f"Unsupported isolate_features: {isolate_features}")
        self.isolate_features = isolate_features
        self.spectra_norm = spectra_norm
        self.split_mode = split_mode

        if isolate_features == "raw-spectra":
            if spectra_path is None:
                raise ValueError("spectra_path is required when isolate_features='raw-spectra'.")
            driams = self._load_raw_spectra(
                Path(spectra_path),
                pairs_path=pairs_path,
                spectra_norm=spectra_norm,
                split_mode=split_mode,
                k_folds=k_folds,
                seed=seed,
            )
        else:
            if driams_path is None:
                raise ValueError("driams_path is required when isolate_features='embedding'.")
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

        self.pairs_df["isolate_idx"] = self.pairs_df["isolate_idx"].astype(np.int64)
        self.pairs_df["drug_idx"] = self.pairs_df["drug_idx"].astype(np.int64)

        if "site" in self.metadata.columns:
            idx_to_site = dict(
                zip(
                    self.metadata["global_embedding_idx"].astype(int),
                    self.metadata["site"].astype(str).str.strip(),
                )
            )
            self.pairs_df["site"] = self.pairs_df["isolate_idx"].map(idx_to_site)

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
        self.split_dir = Path(split_dir)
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

            # Preserve the exact row correspondence and record which Stage-2 split file it came from.
            metadata = metadata.reset_index(drop=True)
            metadata["pretrain_split"] = split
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

    @staticmethod
    def _normalize_raw_spectra_inplace(spectra: np.ndarray, mode: str) -> np.ndarray:
        if mode == "none":
            return spectra
        if mode == "peak":
            peaks = np.maximum(spectra.max(axis=1, keepdims=True), 1e-8)
            spectra /= peaks
            return spectra
        if mode == "l2":
            norms = np.maximum(np.linalg.norm(spectra, axis=1, keepdims=True), 1e-8)
            spectra /= norms
            return spectra
        if mode == "log1p":
            np.multiply(spectra, 1000.0, out=spectra)
            np.log1p(np.maximum(spectra, 0.0), out=spectra)
            return spectra
        raise ValueError(f"Unsupported spectra_norm mode: {mode}")

    def _load_raw_spectra(
        self,
        spectra_path: Path,
        pairs_path: str | Path | None,
        spectra_norm: str = "peak",
        split_mode: str = "holdout-sites",
        k_folds: int = 5,
        seed: int = 42,
    ) -> np.ndarray:
        spectra_path = Path(spectra_path).expanduser().resolve()
        if not spectra_path.is_file():
            raise FileNotFoundError(f"Raw spectra file not found: {spectra_path}")

        with np.load(spectra_path) as data:
            spectra = data["spectra"].astype(np.float32, copy=True)
            meta = pd.DataFrame(
                {
                    "site": data["sites"],
                    "year": data["years"],
                    "code": data["sample_ids"],
                    "species": data["species"],
                }
            ).fillna("")

        if spectra.ndim != 2:
            raise ValueError(f"Expected 2D spectra array [N, bins], got {spectra.shape}")
        if len(spectra) != len(meta):
            raise ValueError(f"{len(spectra)} spectra vs {len(meta)} metadata rows in {spectra_path}")

        manifest = load_or_create_driams_split_manifest(
            spectra_meta=meta,
            split_mode=split_mode,
            k_folds=k_folds,
            seed=seed,
            pairs_path=pairs_path,
        )
        val_fold_arr = np.asarray(manifest["val_fold_per_row"], dtype=np.int64)

        meta = meta.astype(str).reset_index(drop=True)
        meta["code"] = meta["code"].str.strip()
        meta["isolate_id"] = meta["code"]
        meta["val_fold"] = val_fold_arr
        meta["global_embedding_idx"] = np.arange(len(meta), dtype=np.int64)

        if meta["isolate_id"].duplicated().any():
            duplicates = meta.loc[
                meta["isolate_id"].duplicated(keep=False), "isolate_id"
            ].head(10).tolist()
            raise ValueError(f"Duplicate isolate identifiers in raw spectra metadata: {duplicates}")

        self._normalize_raw_spectra_inplace(spectra, spectra_norm)
        self.split_dir = None
        self.metadata = meta
        self.isolate_embeddings = spectra
        self.isolate_split_ranges = {
            "train": np.flatnonzero(val_fold_arr > 0),
            "val": np.flatnonzero(val_fold_arr == 0),
            "test": np.flatnonzero(val_fold_arr == -1),
        }
        self.isolate_to_idx = dict(
            zip(meta["isolate_id"], meta["global_embedding_idx"].astype(int))
        )
        print(
            f"[CustomDataset] Loaded raw spectra {spectra.shape} from {spectra_path.name} "
            f"(spectra_norm='{spectra_norm}', split='{split_mode}')",
            flush=True,
        )
        return self.isolate_embeddings

    def _resolve_isolate_val_folds(self, k_folds: int = 5, seed: int = 42) -> np.ndarray:
        """Return per-isolate `val_fold` array of shape [num_isolates]:
          * 0 .. k_folds-1 : train/val fold assignment for each train/val isolate
          * -1             : held-out test isolate (e.g. DRIAMS-B/C/D)
          * -2             : unused isolate

        Priority:
          1. Pre-computed split manifest saved in `split_dir / split_manifest.json`
             or `data/driams_split_<split>_k<k_folds>_seed<seed>.json`.
          2. `val_fold` column saved directly in `metadata_{train,val,test}.csv` by `pretrain_driams.py`.
          3. Exact Stage-2 `isolate_split_ranges` (`val` -> fold 0, `train` -> folds 1..k_folds-1
             stratified at the isolate level by species & resistance rate, `test` -> -1).
        """
        num_isolates = len(self.metadata)
        codes = self.metadata["isolate_id"].astype(str).str.strip().tolist()

        # 1. Check split_manifest.json in split_dir or data/
        manifest_candidates = []
        if self.split_dir is not None:
            manifest_candidates.append(self.split_dir / "split_manifest.json")
            split_name = self.split_dir.name
        else:
            split_name = self.split_mode
        manifest_candidates.append(default_split_manifest_path(split_name, k_folds=k_folds, seed=seed))
        for cand in manifest_candidates:
            if cand.is_file():
                try:
                    manifest = json.loads(cand.read_text(encoding="utf-8"))
                    if int(manifest.get("k_folds", k_folds)) == int(k_folds) and "code_to_val_fold" in manifest:
                        c2f = manifest["code_to_val_fold"]
                        mapped = np.array([int(c2f.get(c, -999)) for c in codes], dtype=np.int64)
                        if (mapped > -999).all() and (mapped >= -1).any():
                            return mapped
                except Exception:
                    pass

        # 2. Check `val_fold` column saved in metadata_{train,val,test}.csv
        if "val_fold" in self.metadata.columns:
            try:
                vf = pd.to_numeric(self.metadata["val_fold"], errors="coerce")
                if not vf.isna().any() and int(vf.max()) == k_folds - 1:
                    return vf.to_numpy(dtype=np.int64)
            except Exception:
                pass

        # 3. Construct isolate-level K-fold partition preserving exact Stage-2 train/val/test isolate ranges
        val_fold = np.full(num_isolates, -2, dtype=np.int64)
        test_iso = self.isolate_split_ranges["test"]
        val0_iso = self.isolate_split_ranges["val"]
        train0_iso = self.isolate_split_ranges["train"]

        val_fold[test_iso] = -1
        val_fold[val0_iso] = 0

        if k_folds <= 2 or len(train0_iso) < (k_folds - 1):
            val_fold[train0_iso] = 1
            return val_fold

        species = (
            self.metadata["species"].iloc[train0_iso].fillna("").astype(str).str.strip().to_numpy()
            if "species" in self.metadata.columns
            else np.zeros(len(train0_iso), dtype=str)
        )
        sp_counts = pd.Series(species).value_counts()
        strat = np.where(pd.Series(species).map(sp_counts).to_numpy() >= (k_folds - 1), species, "__rare__")
        skf = StratifiedKFold(n_splits=k_folds - 1, shuffle=True, random_state=seed)
        for sub_fold, (_, val_rel) in enumerate(skf.split(train0_iso, strat), start=1):
            val_fold[train0_iso[val_rel]] = sub_fold
        return val_fold

    def get_driams_a_kfold_splits(self, k_folds: int = 5, seed: int = 42):
        """Build unified isolate-level Stratified K-Fold train/val splits on DRIAMS-A and test on DRIAMS-B/C/D.

        Uses the exact same isolate-level split as `driams_model/pretrain_driams.py` and `data/splits.py`
        so that `train`, `val`, and `test` graphs never share any isolate nodes.
        """
        if k_folds < 2:
            raise ValueError(f"k_folds must be >= 2, got {k_folds}")

        isolate_val_fold = self._resolve_isolate_val_folds(k_folds=k_folds, seed=seed)
        pair_isolates = self.pair_index[:, 0].numpy()
        pair_val_fold = isolate_val_fold[pair_isolates]

        test_indices = np.flatnonzero(pair_val_fold == -1)
        if len(test_indices) == 0:
            raise ValueError("No test pairs found for the held-out test isolates.")

        folds = []
        for f in range(k_folds):
            val_indices = np.flatnonzero(pair_val_fold == f)
            train_indices = np.flatnonzero((pair_val_fold >= 0) & (pair_val_fold != f))
            if len(train_indices) == 0 or len(val_indices) == 0:
                raise ValueError(
                    f"Fold {f + 1}/{k_folds} has empty train ({len(train_indices)}) or val ({len(val_indices)}) pairs."
                )
            folds.append({
                "train": train_indices,
                "val": val_indices,
                "test": test_indices,
            })
        return folds

    def get_pair_split_indices(self, fold: int = 0, k_folds: int = 5, seed: int = 42):
        """Maps pairs to train/val/test indices using the unified isolate-level split."""
        if "split" in self.pairs_df.columns:
            split_col = self.pairs_df["split"].str.lower()
            return {
                part: np.flatnonzero((split_col == part).to_numpy())
                for part in ("train", "val", "test")
            }

        folds = self.get_driams_a_kfold_splits(k_folds=k_folds, seed=seed)
        return folds[fold % k_folds]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Pair shape is [2]: [isolate_id, drugname].
        return self.pair_index[idx], self.labels[idx]

    def build_split_graph(self, indices):
        """Build a standalone graph for one split (train, val or test).

        The graph holds only the isolates that occur in `indices` and an
        unlabeled structural edge for every pair in `indices` (all resistance/
        susceptibility labels on drug-isolate edges are hidden).
        Also stores per-isolate connection-type matrices `pos_conn` and
        `neg_conn` ([num_split_isolates, num_drugs]) so dynamic isolate-isolate
        edges with 2 features [positive, negative] can be built and deleted at
        each message-passing layer with target pairs masked out.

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

        num_split_isolates = int(unique_isolates.numel())
        num_drugs = int(self.data["drug"].x.size(0))
        pos_conn = torch.zeros((num_split_isolates, num_drugs), dtype=torch.float32)
        neg_conn = torch.zeros((num_split_isolates, num_drugs), dtype=torch.float32)

        pos_mask = labels == 1
        neg_mask = labels == 0
        if pos_mask.any():
            pos_conn[local_pairs[pos_mask, 0], local_pairs[pos_mask, 1]] = 1.0
        if neg_mask.any():
            neg_conn[local_pairs[neg_mask, 0], local_pairs[neg_mask, 1]] = 1.0

        graph = HeteroData()
        graph["isolate"].x = self.data["isolate"].x[unique_isolates]
        graph["isolate"].pos_conn = pos_conn
        graph["isolate"].neg_conn = neg_conn
        graph["drug"].x = self.data["drug"].x
        # Unlabeled structural edges between isolate and drug (all labels hidden)
        edges = local_pairs.T.contiguous()
        graph["isolate", "tested", "drug"].edge_index = edges
        graph["drug", "rev_tested", "isolate"].edge_index = edges.flip(0)
        return graph, local_pairs, labels
