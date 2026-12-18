"""Unified isolate-level split generator and loader for the DRIAMS + SHINE pipeline.

Splits the DRIAMS isolates BEFORE training the DRIAMS spectrum encoder and persists
the split manifest so both `driams_model/pretrain_driams.py` and the SHINE heterograph
(`dataset.py`, `train.py`, `test.py`) use the exact same isolate-level splits:
  - `holdout-sites`:
      * Train / Val: DRIAMS-A isolates partitioned into K stratified folds
        (stratified jointly by bacterial species and isolate susceptibility profile).
      * Test: 100% of DRIAMS-B, DRIAMS-C, and DRIAMS-D isolates.
  - `a2018-b2018-cd2018`: Train on DRIAMS-A 2018, validate on DRIAMS-B 2018,
    and test on DRIAMS-C/D 2018.
  - `a-only`, `b-only`, `random-all`:
      * Isolates partitioned into K stratified folds (train/val) + 10% held-out test isolates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TRAIN_SITES = ("DRIAMS-A",)
VALIDATION_SITES = ("DRIAMS-A",)
TEST_SITES = ("DRIAMS-B", "DRIAMS-C", "DRIAMS-D")
ALL_SITES = ("DRIAMS-A", "DRIAMS-B", "DRIAMS-C", "DRIAMS-D")


def default_split_manifest_path(split_mode: str, k_folds: int = 5, seed: int = 42, root_dir: str | Path | None = None) -> Path:
    base = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent
    return base / f"driams_split_{split_mode}_k{k_folds}_seed{seed}.json"


def _build_isolate_strat_labels(
    meta: pd.DataFrame,
    isolate_rows: np.ndarray,
    k_folds: int,
    pairs_path: str | Path | None = None,
) -> np.ndarray:
    """Build stratification labels for isolates combining species and resistance profile."""
    sub_meta = meta.iloc[isolate_rows].reset_index(drop=True)
    codes = sub_meta["code"].astype(str).str.strip().to_numpy()
    species = sub_meta["species"].fillna("").astype(str).str.strip().to_numpy()

    # Optional resistance profile bucket from all_pairs.csv
    res_bucket = np.zeros(len(sub_meta), dtype=np.int64)
    if pairs_path is not None and Path(pairs_path).is_file():
        try:
            pairs_df = pd.read_csv(pairs_path, usecols=["isolate_id", "label"], dtype={"isolate_id": str})
            pairs_df["isolate_id"] = pairs_df["isolate_id"].astype(str).str.strip()
            iso_means = pairs_df.groupby("isolate_id")["label"].mean()
            mapped = pd.Series(codes).map(iso_means).to_numpy(dtype=np.float64)
            # Bucket 0: no pairs, 1: mostly resistant (<0.5), 2: mostly susceptible (>=0.5)
            res_bucket = np.where(np.isnan(mapped), 0, np.where(mapped < 0.5, 1, 2))
        except Exception:
            res_bucket = np.zeros(len(sub_meta), dtype=np.int64)

    joint = np.array([f"{sp}__{rb}" for sp, rb in zip(species, res_bucket)], dtype=object)
    joint_counts = pd.Series(joint).value_counts()
    sp_counts = pd.Series(species).value_counts()

    strat = np.where(
        pd.Series(joint).map(joint_counts).to_numpy() >= k_folds,
        joint,
        np.where(
            pd.Series(species).map(sp_counts).to_numpy() >= k_folds,
            species,
            np.array([f"__rare__{rb}" for rb in res_bucket], dtype=object),
        ),
    )
    strat_counts = pd.Series(strat).value_counts()
    strat = np.where(pd.Series(strat).map(strat_counts).to_numpy() >= k_folds, strat, "__rare__")
    return strat.astype(str)


def create_driams_split_manifest(
    spectra_meta: pd.DataFrame,
    split_mode: str = "holdout-sites",
    k_folds: int = 5,
    seed: int = 42,
    pairs_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict:
    """Create and optionally save the unified isolate-level K-fold split manifest."""
    if k_folds < 2:
        raise ValueError(f"k_folds must be >= 2, got {k_folds}")

    meta = spectra_meta.copy().reset_index(drop=True)
    meta["code"] = meta["code"].astype(str).str.strip()
    sites = meta["site"].astype(str).str.strip().to_numpy()

    def site_rows(*names):
        return np.flatnonzero(np.isin(sites, names))

    if split_mode == "holdout-sites":
        missing = [s for s in ALL_SITES if not len(site_rows(s))]
        if missing:
            raise ValueError(f"Site holdout requires data for all four sites; missing: {missing}")
        train_val_rows = site_rows(*TRAIN_SITES)
        test_rows = site_rows(*TEST_SITES)
    elif split_mode == "a2018-b2018-cd2018":
        years = pd.to_numeric(meta["year"], errors="coerce").to_numpy()
        train_rows = np.flatnonzero((sites == "DRIAMS-A") & (years == 2018))
        val_rows = np.flatnonzero((sites == "DRIAMS-B") & (years == 2018))
        test_rows = np.flatnonzero(np.isin(sites, ("DRIAMS-C", "DRIAMS-D")) & (years == 2018))
        if not len(train_rows) or not len(val_rows) or not len(test_rows):
            raise ValueError(
                "2018 cohort split requires non-empty DRIAMS-A/B/C/D 2018 cohorts; "
                f"found A={len(train_rows)}, B={len(val_rows)}, CD={len(test_rows)}"
            )
        if k_folds != 2:
            raise ValueError("a2018-b2018-cd2018 uses --k-folds 2 (fold 0 is the requested split).")
        val_fold_per_row = np.full(len(meta), -2, dtype=np.int64)
        val_fold_per_row[train_rows] = 1
        val_fold_per_row[val_rows] = 0
        val_fold_per_row[test_rows] = -1
        fold_train_rows = np.sort(train_rows)
        fold_val_rows = np.sort(val_rows)
        fold_test_rows = np.sort(test_rows)
        folds_dict = {"0": {
            "fold": 0,
            "train_rows": fold_train_rows.tolist(),
            "val_rows": fold_val_rows.tolist(),
            "test_rows": fold_test_rows.tolist(),
            "train_codes": meta["code"].iloc[fold_train_rows].tolist(),
            "val_codes": meta["code"].iloc[fold_val_rows].tolist(),
            "test_codes": meta["code"].iloc[fold_test_rows].tolist(),
        }, "1": {
            "fold": 1,
            "train_rows": fold_val_rows.tolist(),
            "val_rows": fold_train_rows.tolist(),
            "test_rows": fold_test_rows.tolist(),
            "train_codes": meta["code"].iloc[fold_val_rows].tolist(),
            "val_codes": meta["code"].iloc[fold_train_rows].tolist(),
            "test_codes": meta["code"].iloc[fold_test_rows].tolist(),
        }}
        train_val_rows = np.concatenate([train_rows, val_rows])
        test_rows = fold_test_rows
        manifest = {
            "split_mode": split_mode, "k_folds": 2, "seed": int(seed),
            "num_total_spectra": int(len(meta)),
            "num_train_val_spectra": int(len(train_val_rows)),
            "num_test_spectra": int(len(test_rows)),
            "val_fold_per_row": val_fold_per_row.tolist(),
            "code_to_val_fold": dict(zip(meta["code"].tolist(), val_fold_per_row.tolist())),
            "folds": folds_dict,
        }
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[splits] Saved 2018 cohort split -> {out_p} (A train={len(train_rows):,}, B val={len(val_rows):,}, CD test={len(test_rows):,})", flush=True)
        return manifest
    elif split_mode in ("a-only", "b-only", "random-all"):
        if split_mode == "a-only":
            pool = site_rows("DRIAMS-A")
        elif split_mode == "b-only":
            pool = site_rows("DRIAMS-B")
        else:
            pool = np.arange(len(meta), dtype=np.int64)
        if len(pool) < k_folds + 1:
            raise ValueError(f"Not enough spectra ({len(pool)}) for split={split_mode} with k_folds={k_folds}")
        rng = np.random.default_rng(seed)
        permuted = rng.permutation(pool)
        test_count = max(1, int(0.1 * len(pool)))
        test_rows = np.sort(permuted[:test_count])
        train_val_rows = np.sort(permuted[test_count:])
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    strat_labels = _build_isolate_strat_labels(meta, train_val_rows, k_folds=k_folds, pairs_path=pairs_path)
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    # Assign each spectrum row a val_fold in {0..k_folds-1} for train/val pool, -1 for test, -2 for unused
    val_fold_per_row = np.full(len(meta), -2, dtype=np.int64)
    val_fold_per_row[test_rows] = -1

    folds_dict = {}
    for fold_idx, (train_rel, val_rel) in enumerate(skf.split(train_val_rows, strat_labels)):
        fold_train_rows = np.sort(train_val_rows[train_rel])
        fold_val_rows = np.sort(train_val_rows[val_rel])
        val_fold_per_row[fold_val_rows] = fold_idx
        folds_dict[str(fold_idx)] = {
            "fold": fold_idx,
            "train_rows": fold_train_rows.tolist(),
            "val_rows": fold_val_rows.tolist(),
            "test_rows": np.sort(test_rows).tolist(),
            "train_codes": meta["code"].iloc[fold_train_rows].tolist(),
            "val_codes": meta["code"].iloc[fold_val_rows].tolist(),
            "test_codes": meta["code"].iloc[np.sort(test_rows)].tolist(),
        }

    manifest = {
        "split_mode": split_mode,
        "k_folds": int(k_folds),
        "seed": int(seed),
        "num_total_spectra": int(len(meta)),
        "num_train_val_spectra": int(len(train_val_rows)),
        "num_test_spectra": int(len(test_rows)),
        "val_fold_per_row": val_fold_per_row.tolist(),
        "code_to_val_fold": dict(zip(meta["code"].tolist(), val_fold_per_row.tolist())),
        "folds": folds_dict,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[splits] Saved unified DRIAMS split manifest ({split_mode}, k_folds={k_folds}, seed={seed}) -> {out_p} "
            f"(train_val_isolates={len(train_val_rows):,}, test_isolates={len(test_rows):,})",
            flush=True,
        )

    return manifest


def load_or_create_driams_split_manifest(
    spectra_meta: pd.DataFrame | None = None,
    split_mode: str = "holdout-sites",
    k_folds: int = 5,
    seed: int = 42,
    pairs_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict:
    """Load an existing split manifest or create and save it if missing."""
    path = Path(manifest_path) if manifest_path is not None else default_split_manifest_path(split_mode, k_folds, seed)
    size_mismatch = False
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        same_size = spectra_meta is None or int(manifest.get("num_total_spectra", -1)) == len(spectra_meta)
        if (
            same_size
            and manifest.get("split_mode") == split_mode
            and int(manifest.get("k_folds", k_folds)) == int(k_folds)
            and int(manifest.get("seed", seed)) == int(seed)
        ):
            return manifest
        if not same_size:
            size_mismatch = True

    if spectra_meta is None:
        raise FileNotFoundError(
            f"Split manifest not found at {path} and spectra_meta was not provided to create it."
        )
    save_target = path if (manifest_path is not None or not size_mismatch) else None
    return create_driams_split_manifest(
        spectra_meta=spectra_meta,
        split_mode=split_mode,
        k_folds=k_folds,
        seed=seed,
        pairs_path=pairs_path,
        output_path=save_target,
    )


def get_fold_row_splits(manifest: dict, fold: int = 0) -> dict[str, np.ndarray]:
    """Return {'train': np.ndarray, 'val': np.ndarray, 'test': np.ndarray} row indices for `fold`."""
    k_folds = int(manifest["k_folds"])
    fold_entry = manifest["folds"][str(fold % k_folds)]
    return {
        "train": np.asarray(fold_entry["train_rows"], dtype=np.int64),
        "val": np.asarray(fold_entry["val_rows"], dtype=np.int64),
        "test": np.asarray(fold_entry["test_rows"], dtype=np.int64),
    }


def split_sites(sites, labels=None, k_folds=5, fold=0, seed=42):
    """Return (train, validation, test) indices where DRIAMS-A is split via
    Stratified K-Fold CV and DRIAMS-B/C/D form the held-out test set."""
    driams_a = np.asarray([i for i, site in enumerate(sites) if site in TRAIN_SITES], dtype=np.int64)
    test = [i for i, site in enumerate(sites) if site in TEST_SITES]

    if len(driams_a) == 0:
        return [], [], test

    if labels is not None:
        y = np.asarray(labels)[driams_a]
    else:
        y = np.zeros(len(driams_a), dtype=np.int64)

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(driams_a, y))
    train_rel, val_rel = splits[fold % k_folds]
    return driams_a[train_rel].tolist(), driams_a[val_rel].tolist(), test


def iter_driams_a_kfold_splits(sites, labels, k_folds=5, seed=42):
    """Yield (fold_idx, train_indices, val_indices, test_indices) across K folds."""
    driams_a = np.asarray([i for i, site in enumerate(sites) if site in TRAIN_SITES], dtype=np.int64)
    test = np.asarray([i for i, site in enumerate(sites) if site in TEST_SITES], dtype=np.int64)
    y = np.asarray(labels)[driams_a]

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    for fold_idx, (train_rel, val_rel) in enumerate(skf.split(driams_a, y)):
        yield fold_idx, driams_a[train_rel], driams_a[val_rel], test


def split_random(total_samples, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """Randomly split data into train/val/test sets with specified ratios."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    rng = np.random.RandomState(seed)
    indices = np.arange(total_samples)
    rng.shuffle(indices)

    train_size = int(total_samples * train_ratio)
    val_size = int(total_samples * val_ratio)

    train_indices = indices[:train_size].tolist()
    val_indices = indices[train_size:train_size + val_size].tolist()
    test_indices = indices[train_size + val_size:].tolist()

    return train_indices, val_indices, test_indices


def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute and save the unified isolate-level DRIAMS train/val/test K-fold split before training."
    )
    parser.add_argument("--spectra", default="driams_model/runs/site_spectra_6000.npz")
    parser.add_argument("--pairs", default="data/all_pairs.csv")
    parser.add_argument(
        "--split",
        choices=("a-only", "b-only", "holdout-sites", "random-all", "a2018-b2018-cd2018"),
        default="holdout-sites",
    )
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    spectra_path = Path(args.spectra).expanduser().resolve()
    if not spectra_path.is_file():
        raise FileNotFoundError(f"Spectra file not found: {spectra_path}")

    with np.load(spectra_path) as data:
        meta = pd.DataFrame(
            {
                "site": data["sites"],
                "year": data["years"],
                "code": data["sample_ids"],
                "species": data["species"],
            }
        )

    out_path = Path(args.output) if args.output else default_split_manifest_path(args.split, args.k_folds, args.seed)
    create_driams_split_manifest(
        spectra_meta=meta,
        split_mode=args.split,
        k_folds=args.k_folds,
        seed=args.seed,
        pairs_path=args.pairs,
        output_path=out_path,
    )


if __name__ == "__main__":
    main()
