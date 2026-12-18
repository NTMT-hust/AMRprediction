"""Train non-graph logistic models per species-drug pair.

Runs a comparison using either deterministic DRIAMS embeddings, preprocessed
6000-bin spectra, or both. Resistance is label 1 / the positive class.
Each species-drug group is fitted independently on the saved training split and
reported on validation and test splits.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from driams_model.analyze_snr import stream_spectrum_chunks


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIR = ROOT / "driams_model" / "runs" / "driams_vae" / "random-all"
DEFAULT_PAIRS = ROOT / "data" / "all_pairs.csv"
DEFAULT_SPECTRA = ROOT / "driams_model" / "runs" / "site_spectra_6000.npz"
DEFAULT_OUTPUT = ROOT / "runs" / "species_drug_logreg"


def preprocess_raw_spectra(x: np.ndarray, transform: str, normalization: str) -> np.ndarray:
    """Match deterministic DRIAMS preprocessing for the raw-spectrum baseline."""
    np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(x, 0.0, out=x)
    if transform == "sqrt":
        np.sqrt(x, out=x)
    elif transform == "log1p":
        np.log1p(x, out=x)
    elif transform != "none":
        raise ValueError(f"Unknown raw intensity transform: {transform}")

    if normalization == "tic":
        denominator = x.sum(axis=1, keepdims=True)
    elif normalization == "l2":
        denominator = np.sqrt(np.einsum("ij,ij->i", x, x, optimize=True))[:, None]
    elif normalization == "none":
        return x
    else:
        raise ValueError(f"Unknown raw normalization: {normalization}")
    np.divide(x, denominator, out=x, where=denominator > 0)
    return x


def load_joined_pairs(args) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    pairs = pd.read_csv(args.pairs, dtype={"isolate_id": str})
    required_pairs = {"isolate_id", "drugname", "label"}
    if not required_pairs.issubset(pairs.columns):
        raise ValueError(f"Pairs file must contain {sorted(required_pairs)}")
    pairs["isolate_id"] = pairs["isolate_id"].astype(str).str.strip()
    pairs["drugname"] = pairs["drugname"].astype(str).str.strip()
    pairs["label"] = pd.to_numeric(pairs["label"], errors="raise").astype(np.int64)
    if not pairs["label"].isin([0, 1]).all():
        raise ValueError("Expected binary labels with Resistant=1 and Susceptible=0")
    pairs = pairs.drop_duplicates(["isolate_id", "drugname", "label"])

    parts = []
    embeddings = {}
    for split in ("train", "val", "test"):
        meta_path = args.split_dir / f"metadata_{split}.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing split metadata: {meta_path}")
        meta = pd.read_csv(meta_path, dtype={"code": str, "site": str, "year": str})
        required_meta = {"code", "species", "site", "year"}
        if not required_meta.issubset(meta.columns):
            raise ValueError(f"{meta_path} must contain {sorted(required_meta)}")
        meta["code"] = meta["code"].astype(str).str.strip()
        meta["species"] = meta["species"].fillna("").astype(str).str.strip()
        meta["_feature_row"] = np.arange(len(meta), dtype=np.int64)

        if args.features in ("embedding", "both"):
            embedding_path = args.split_dir / f"embeddings_{split}.npz"
            if not embedding_path.is_file():
                raise FileNotFoundError(f"Missing DRIAMS embeddings: {embedding_path}")
            with np.load(embedding_path, allow_pickle=False) as data:
                vectors = np.asarray(data["embeddings"], dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(meta):
                raise ValueError(
                    f"Embedding rows in {embedding_path} do not match {meta_path} "
                    f"({len(vectors)} vs {len(meta)})"
                )
            embeddings[split] = vectors

        joined = pairs.merge(
            meta[["code", "species", "site", "year", "_feature_row"]],
            left_on="isolate_id",
            right_on="code",
            how="inner",
            validate="many_to_one",
        )
        joined["split"] = split
        parts.append(joined)

    records = pd.concat(parts, ignore_index=True)
    if records.empty:
        raise ValueError("No isolate IDs in the pairs file matched the split metadata")
    return records, embeddings


def build_raw_memmap(args, records: pd.DataFrame, checkpoint_config: dict, temp_dir: Path):
    """Stream only labeled spectra to a temporary memory-mapped feature array."""
    with np.load(args.spectra, allow_pickle=False) as archive:
        sample_ids = archive["sample_ids"].astype(str)
    id_to_row = {}
    for row_idx, sample_id in enumerate(sample_ids):
        sample_id = str(sample_id).strip()
        if sample_id in id_to_row:
            raise ValueError(f"Duplicate sample ID in raw spectra archive: {sample_id}")
        id_to_row[sample_id] = row_idx

    needed_ids = set(records["code"].astype(str).str.strip())
    raw_rows = sorted(id_to_row[code] for code in needed_ids if code in id_to_row)
    missing_ids = needed_ids - set(id_to_row)
    if not raw_rows:
        raise ValueError("No labeled isolate IDs matched the raw spectra archive")
    if missing_ids:
        print(f"[raw spectra] {len(missing_ids):,} labeled IDs were absent from the raw archive.")

    raw_row_to_slot = {row: slot for slot, row in enumerate(raw_rows)}
    code_to_slot = {
        code: raw_row_to_slot[row]
        for code, row in id_to_row.items()
        if row in raw_row_to_slot
    }
    n_bins = 6000
    feature_path = temp_dir / "raw_spectra.npy"
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float32, shape=(len(raw_rows), n_bins)
    )

    copied = 0
    for start, chunk in stream_spectrum_chunks(args.spectra, args.chunk_rows):
        for offset in range(len(chunk)):
            slot = raw_row_to_slot.get(start + offset)
            if slot is not None:
                features[slot] = chunk[offset]
                copied += 1
    if copied != len(raw_rows):
        raise IOError(f"Copied {copied} of {len(raw_rows)} selected spectra")

    transform = args.raw_transform or checkpoint_config.get("intensity_transform", "none")
    normalization = args.raw_normalization or checkpoint_config.get("normalization", "none")
    for start in range(0, len(features), args.chunk_rows):
        preprocess_raw_spectra(
            features[start : start + args.chunk_rows],
            transform=transform,
            normalization=normalization,
        )
    features.flush()
    print(
        f"[raw spectra] cached {len(features):,} labeled isolates with "
        f"transform={transform}, normalization={normalization}"
    )
    records = records.copy()
    records["_raw_slot"] = records["code"].map(code_to_slot)
    if records["_raw_slot"].isna().any():
        raise ValueError("Some joined pairs do not have raw spectrum rows")
    records["_raw_slot"] = records["_raw_slot"].astype(np.int64)
    return features, records, {"intensity_transform": transform, "normalization": normalization}


def get_features(rows: pd.DataFrame, source: str, embeddings: dict, raw_features):
    if source == "embedding":
        if rows.empty:
            dimension = next(iter(embeddings.values())).shape[1]
            return np.empty((0, dimension), dtype=np.float32)
        split_names = rows["split"].to_numpy()
        feature_rows = rows["_feature_row"].to_numpy(dtype=np.int64)
        return np.stack([
            embeddings[split_name][feature_row]
            for split_name, feature_row in zip(split_names, feature_rows)
        ]).astype(np.float32, copy=False)
    return np.stack([raw_features[int(slot)] for slot in rows["_raw_slot"]]).astype(
        np.float32, copy=False
    )


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict:
    if not len(y):
        return {"n_eval": 0, "n_resistant": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "auroc": None}
    predictions = model.predict(x)
    probs = model.predict_proba(x)[:, 1]
    has_both = len(np.unique(y)) == 2
    return {
        "n_eval": int(len(y)),
        "n_resistant": int(np.sum(y == 1)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
        "auroc": float(roc_auc_score(y, probs)) if has_both else None,
        "predictions": predictions,
        "probabilities": probs,
    }


def run_models(args) -> tuple[Path, Path, dict]:
    records, embeddings = load_joined_pairs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.encoder_checkpoint or (args.split_dir / "encoder.pt")
    checkpoint_config = {}
    if checkpoint_path.is_file():
        import torch

        checkpoint_config = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )

    raw_features = None
    raw_info = {"intensity_transform": None, "normalization": None}
    with tempfile.TemporaryDirectory(prefix="species_drug_", dir=args.output_dir) as temp:
        if args.features in ("raw", "both"):
            raw_features, records, raw_info = build_raw_memmap(
                args, records, checkpoint_config, Path(temp)
            )

        metrics = []
        predictions_out = []
        fitted = {source: {} for source in ("embedding", "raw") if args.features == "both" or args.features == source}

        for (species, drug), group in records.groupby(["species", "drugname"], sort=True):
            train = group[group["split"] == "train"].reset_index(drop=True)
            y_train = train["label"].to_numpy(dtype=np.int64)
            class_counts = np.bincount(y_train, minlength=2)
            skip_reason = None
            if len(train) < args.min_train_samples:
                skip_reason = f"train_count_below_{args.min_train_samples}"
            elif class_counts.min() < args.min_class_count:
                skip_reason = f"class_count_below_{args.min_class_count}"

            for source in fitted:
                if skip_reason:
                    for split in ("val", "test"):
                        eval_rows = group[group["split"] == split]
                        metrics.append({
                            "species": species,
                            "drugname": drug,
                            "feature_source": source,
                            "eval_split": split,
                            "status": "skipped",
                            "skip_reason": skip_reason,
                            "n_train": int(len(train)),
                            "n_train_susceptible": int(class_counts[0]),
                            "n_train_resistant": int(class_counts[1]),
                            "n_eval": int(len(eval_rows)),
                            "n_resistant": int((eval_rows["label"] == 1).sum()),
                            "accuracy": None,
                            "precision": None,
                            "recall": None,
                            "f1": None,
                            "auroc": None,
                        })
                    continue

                x_train = get_features(train, source, embeddings, raw_features)
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=args.c,
                        class_weight="balanced",
                        max_iter=args.max_iter,
                        solver="lbfgs",
                        random_state=args.seed,
                    ),
                )
                model.fit(x_train, y_train)
                fitted[source][f"{species}|||{drug}"] = model

                for split in ("val", "test"):
                    eval_rows = group[group["split"] == split].reset_index(drop=True)
                    y_eval = eval_rows["label"].to_numpy(dtype=np.int64)
                    x_eval = get_features(eval_rows, source, embeddings, raw_features) if len(eval_rows) else np.empty((0, x_train.shape[1]), dtype=np.float32)
                    result = evaluate(model, x_eval, y_eval)
                    metrics.append({
                        "species": species,
                        "drugname": drug,
                        "feature_source": source,
                        "eval_split": split,
                        "status": "trained",
                        "skip_reason": "",
                        "n_train": int(len(train)),
                        "n_train_susceptible": int(class_counts[0]),
                        "n_train_resistant": int(class_counts[1]),
                        "n_eval": result["n_eval"],
                        "n_resistant": result["n_resistant"],
                        "accuracy": result["accuracy"],
                        "precision": result["precision"],
                        "recall": result["recall"],
                        "f1": result["f1"],
                        "auroc": result["auroc"],
                    })
                    for index, row in eval_rows.iterrows():
                        predictions_out.append({
                            "species": species,
                            "drugname": drug,
                            "feature_source": source,
                            "eval_split": split,
                            "isolate_id": row["isolate_id"],
                            "site": row["site"],
                            "year": row["year"],
                            "true_label": int(y_eval[index]),
                            "true_class": "Resistant" if y_eval[index] == 1 else "Susceptible",
                            "pred_label": int(result["predictions"][index]),
                            "pred_class": "Resistant" if result["predictions"][index] == 1 else "Susceptible",
                            "prob_resistant": float(result["probabilities"][index]),
                        })

        metrics_path = args.output_dir / "species_drug_metrics.csv"
        predictions_path = args.output_dir / "species_drug_predictions.csv"
        pd.DataFrame(metrics).to_csv(metrics_path, index=False)
        pd.DataFrame(predictions_out).to_csv(predictions_path, index=False)
        for source, models in fitted.items():
            joblib.dump(models, args.output_dir / f"species_drug_models_{source}.joblib", compress=3)
        summary = {
            "pairs_matched": int(len(records)),
            "species_drug_groups": int(records.groupby(["species", "drugname"]).ngroups),
            "trained_embedding_models": len(fitted.get("embedding", {})),
            "trained_raw_models": len(fitted.get("raw", {})),
            "positive_class": "Resistant (label 1)",
            "raw_preprocessing": raw_info,
            "feature_sources": list(fitted),
            "split_dir": str(args.split_dir),
        }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if raw_features is not None:
            raw_features.flush()
            del raw_features
    return metrics_path, predictions_path, summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--spectra", type=Path, default=DEFAULT_SPECTRA)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR, help="Driams VAE run folder containing split metadata and embeddings")
    parser.add_argument("--encoder-checkpoint", type=Path, default=None, help="Defaults to <split-dir>/encoder.pt for matching raw preprocessing")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--features", choices=("both", "embedding", "raw"), default="both")
    parser.add_argument("--raw-transform", choices=("none", "sqrt", "log1p"), default=None)
    parser.add_argument("--raw-normalization", choices=("none", "l2", "tic"), default=None)
    parser.add_argument("--min-train-samples", type=int, default=20)
    parser.add_argument("--min-class-count", type=int, default=5, help="Require this many S and R examples in each training group")
    parser.add_argument("--c", type=float, default=1.0, help="Inverse logistic-regression regularization strength")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-rows", type=int, default=256, help="Rows per chunk when streaming raw spectra")
    args = parser.parse_args()
    if args.min_train_samples < 1 or args.min_class_count < 1 or args.c <= 0 or args.max_iter < 1 or args.chunk_rows < 1:
        parser.error("minimum sample counts, C, max-iter, and chunk-rows must be positive")
    return args


def main() -> None:
    args = parse_args()
    metrics, predictions, summary = run_models(args)
    print(json.dumps(summary, indent=2))
    print(f"Metrics: {metrics}")
    print(f"Predictions: {predictions}")


if __name__ == "__main__":
    main()
