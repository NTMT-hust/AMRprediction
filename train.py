import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from SHINE.code.models import IsolateDrugSHINE
from dataset import CustomDataset
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_focal_loss_with_logits(logits, targets, alpha, gamma, reduction="sum"):
    """Alpha-balanced focal loss for binary targets and raw logits."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities_correct = torch.exp(-bce)
    alpha_per_item = torch.where(targets == 1, alpha, 1.0 - alpha)
    loss = alpha_per_item * (1.0 - probabilities_correct).pow(gamma) * bce
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction: {reduction}")


def apply_site_unique_drug_split(dataset, split_indices):
    """Keep, in each split, only pairs whose drug occurs in no other split."""
    parts = ("train", "val", "test")
    drug_idx = dataset.pair_index[:, 1].numpy()
    drug_sets = {
        part: set(np.unique(drug_idx[split_indices[part]]).tolist())
        for part in parts
    }

    filtered, summary = {}, {}
    for part in parts:
        others = set().union(*(drug_sets[p] for p in parts if p != part))
        unique = sorted(drug_sets[part] - others)
        idx = split_indices[part]
        idx = idx[np.isin(drug_idx[idx], unique)]
        filtered[part] = idx
        summary[part] = {
            "drugs": sorted(dataset.drug_names[i] for i in unique),
            "num_drugs": len(unique),
            "num_pairs": int(len(idx)),
            "num_isolates": int(len(np.unique(dataset.pair_index[idx, 0].numpy()))),
            "positive_fraction": (
                float(dataset.labels[idx].float().mean().item())
                if len(idx) else float("nan")
            ),
            "num_pairs_before": int(len(split_indices[part])),
        }

    empty = [part for part in parts if len(filtered[part]) == 0]
    if empty:
        counts = {p: summary[p]["num_pairs"] for p in parts}
        raise ValueError(
            f"Site-unique drug split leaves no pairs in {empty} (pairs={counts}). "
            "Use --drug-split none or another drug rule."
        )
    return filtered, summary


def build_graphs_and_loaders(dataset, split_indices, batch_size, device, fold_label=""):
    """Build independent train/val/test graphs and DataLoaders for one split/fold."""
    graphs, loaders = {}, {}
    prefix = f"[fold {fold_label}] " if fold_label else ""
    for part in ("train", "val", "test"):
        graph, local_pairs, labels = dataset.build_split_graph(split_indices[part])
        graphs[part] = graph.to(device)
        loaders[part] = DataLoader(
            TensorDataset(local_pairs, labels),
            batch_size=batch_size,
            shuffle=(part == "train"),
        )
        active_drugs = int(torch.unique(local_pairs[:, 1]).numel())
        iso_dim = int(graph["isolate"].x.size(1))
        print(
            f"{prefix}[graph:{part}] isolates={graph['isolate'].num_nodes:,} (dim={iso_dim}) "
            f"drugs={graph['drug'].num_nodes:,} (active={active_drugs:,}) "
            f"edges={graph['isolate', 'tested', 'drug'].edge_index.size(1):,}",
            flush=True,
        )
    return graphs, loaders


def train_epoch(model, data, loader, optimizer, device, alpha, gamma):
    model.train()
    total_items = len(loader.dataset)
    total_loss = 0.0

    for pair_batch, labels in loader:
        pair_batch = pair_batch.to(device)
        labels = labels.to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_batch(data, pair_batch).squeeze(-1)
        loss_sum = binary_focal_loss_with_logits(
            logits, labels, alpha=alpha, gamma=gamma, reduction="sum"
        )
        (loss_sum / len(pair_batch)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss_sum.detach().item()

    return total_loss / total_items


def compute_metrics_from_probs(y_true, y_prob, total_loss):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (y_prob >= 0.5).astype(np.int64)
    auroc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else float("nan")
    )
    # VME: resistant cases (positive class) incorrectly predicted susceptible.
    # ME: susceptible cases incorrectly predicted resistant.
    res_mask = y_true == 1
    susc_mask = y_true == 0
    vme = float((y_pred[res_mask] == 0).mean()) if res_mask.any() else float("nan")
    me = float((y_pred[susc_mask] == 1).mean()) if susc_mask.any() else float("nan")
    return {
        "loss": float(total_loss / len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": auroc,
        "vme": vme,
        "me": me,
    }


@torch.no_grad()
def validate_epoch(model, data, loader, device, alpha, gamma, return_probs=False):
    """Returns metrics with resistant (label 1) as the positive class."""
    model.eval()

    total_loss = 0.0
    all_labels, all_probs = [], []

    for pair_batch, labels in loader:
        pair_batch = pair_batch.to(device)
        labels = labels.to(device=device, dtype=torch.float32)

        logits = model.forward_batch(data, pair_batch).squeeze(-1)
        total_loss += binary_focal_loss_with_logits(
            logits, labels, alpha=alpha, gamma=gamma, reduction="sum"
        ).item()
        probabilities = torch.sigmoid(logits)
        all_labels.append(labels.to(torch.long).cpu())
        all_probs.append(probabilities.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_prob = torch.cat(all_probs).numpy()
    metrics = compute_metrics_from_probs(y_true, y_prob, total_loss)
    if return_probs:
        return metrics, y_true, y_prob
    return metrics


def format_metrics(metrics, prefix=""):
    return " | ".join(f"{prefix}{k}={v:.4f}" for k, v in metrics.items())


def json_metrics(metrics):
    """Make metric values JSON-safe; non-finite numbers become null."""
    result = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
            result[key] = number if np.isfinite(number) else None
        else:
            result[key] = value
    return result


def compute_drug_prior_baseline(dataset, split_indices, focal_alpha, focal_gamma):
    """Per-drug empirical susceptibility rate from train split evaluated on train/val/test."""
    drug_idx = dataset.pair_index[:, 1].numpy()
    labels_np = dataset.labels.numpy().astype(np.int64)

    train_idx = split_indices["train"]
    train_df = pd.DataFrame({"drug": drug_idx[train_idx], "label": labels_np[train_idx]})
    per_drug_rate = train_df.groupby("drug")["label"].mean()
    global_rate = float(labels_np[train_idx].mean())

    eps = 1e-6
    baseline = {}
    for part in ("train", "val", "test"):
        idx = split_indices[part]
        y_true = labels_np[idx]
        y_prob = pd.Series(drug_idx[idx]).map(per_drug_rate).fillna(global_rate).to_numpy(dtype=np.float64)
        clipped = np.clip(y_prob, eps, 1.0 - eps)
        logits = torch.from_numpy(np.log(clipped / (1.0 - clipped))).float()
        targets = torch.from_numpy(y_true).float()
        loss_sum = binary_focal_loss_with_logits(
            logits, targets, alpha=focal_alpha, gamma=focal_gamma, reduction="sum"
        ).item()
        baseline[part] = compute_metrics_from_probs(y_true, y_prob, loss_sum)
    return baseline


def _slugify_drug_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("_")
    return slug or "unknown_drug"


def save_per_drug_and_site_outputs(
    dataset: CustomDataset,
    split_indices_arr: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    summary_csv_path: Path,
    per_drug_dir: Path | None = None,
    predictions_csv_path: Path | None = None,
    per_site_csv_path: Path | None = None,
    threshold: float = 0.5,
) -> tuple[list[dict], list[dict]]:
    """Build predictions, compute per-drug (and per-site) metrics, and save files for every drug."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.nan_to_num(np.asarray(y_prob, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (y_prob >= threshold).astype(np.int64)
    eps = 1e-6
    clipped = np.clip(y_prob, eps, 1.0 - eps)
    y_logit = np.log(clipped / (1.0 - clipped))

    split_pairs_df = dataset.pairs_df.iloc[split_indices_arr].reset_index(drop=True)
    meta_cols = [c for c in ("site", "year", "species") if c in dataset.metadata.columns]
    meta_lookup = dataset.metadata.set_index("isolate_id")[meta_cols] if meta_cols else None

    pred_df = pd.DataFrame({
        "pair_idx": split_indices_arr,
        "isolate_id": split_pairs_df["isolate_id"].to_numpy(),
        "drugname": split_pairs_df["drugname"].to_numpy(),
    })
    if meta_lookup is not None:
        for col in meta_cols:
            pred_df[col] = pred_df["isolate_id"].map(meta_lookup[col]).to_numpy()

    label_to_name = {0: "Susceptible", 1: "Resistant"}
    pred_df["true_label"] = y_true
    pred_df["true_class"] = [label_to_name[int(v)] for v in y_true]
    pred_df["pred_label"] = y_pred
    pred_df["pred_class"] = [label_to_name[int(v)] for v in y_pred]
    pred_df["prob_resistant"] = y_prob
    pred_df["prob_susceptible"] = 1.0 - y_prob
    pred_df["logit"] = y_logit
    pred_df["correct"] = y_true == y_pred

    if predictions_csv_path is not None:
        predictions_csv_path = Path(predictions_csv_path)
        predictions_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(predictions_csv_path, index=False)

    if per_drug_dir is not None:
        per_drug_dir = Path(per_drug_dir)
        per_drug_dir.mkdir(parents=True, exist_ok=True)

    per_drug_records = []
    for drug, group in pred_df.groupby("drugname", sort=True):
        yt = group["true_label"].to_numpy()
        yp = group["pred_label"].to_numpy()
        ypr = group["prob_resistant"].to_numpy()
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())
        has_both = len(np.unique(yt)) > 1
        rec = {
            "drugname": str(drug),
            "num_pairs": int(len(group)),
            "num_isolates": int(group["isolate_id"].nunique()),
            "positive_fraction": float(yt.mean()),
            "accuracy": float((yt == yp).mean()),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else None,
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "auroc": float(roc_auc_score(yt, ypr)) if has_both else None,
            "auprc": float(average_precision_score(yt, ypr)) if has_both else None,
            "vme": float(fn / (tp + fn)) if (tp + fn) > 0 else None,
            "me": float(fp / (tn + fp)) if (tn + fp) > 0 else None,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }
        per_drug_records.append(rec)

        if per_drug_dir is not None:
            slug = _slugify_drug_name(drug)
            group.to_csv(per_drug_dir / f"{slug}_predictions.csv", index=False)
            _safe_write_text(
                per_drug_dir / f"{slug}_metrics.json",
                json.dumps(rec, indent=2),
                mode="w",
            )

    summary_csv_path = Path(summary_csv_path)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_drug_records).to_csv(summary_csv_path, index=False)

    per_site_records = []
    if "site" in pred_df.columns:
        for site, group in pred_df.groupby("site", sort=True):
            yt = group["true_label"].to_numpy()
            yp = group["pred_label"].to_numpy()
            ypr = group["prob_resistant"].to_numpy()
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            tn, fp, fn, tp = (int(x) for x in cm.ravel())
            has_both = len(np.unique(yt)) > 1
            per_site_records.append({
                "site": str(site),
                "num_pairs": int(len(group)),
                "num_isolates": int(group["isolate_id"].nunique()),
                "num_drugs": int(group["drugname"].nunique()),
                "positive_fraction": float(yt.mean()),
                "accuracy": float((yt == yp).mean()),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else None,
                "f1": float(f1_score(yt, yp, zero_division=0)),
                "auroc": float(roc_auc_score(yt, ypr)) if has_both else None,
                "auprc": float(average_precision_score(yt, ypr)) if has_both else None,
                "vme": float(fn / (tp + fn)) if (tp + fn) > 0 else None,
                "me": float(fp / (tn + fp)) if (tn + fp) > 0 else None,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            })
        if per_site_csv_path is not None and per_site_records:
            per_site_csv_path = Path(per_site_csv_path)
            per_site_csv_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(per_site_records).to_csv(per_site_csv_path, index=False)

    return per_drug_records, per_site_records
def _safe_write_text(path: Path, text: str, mode: str = "w", retries: int = 5):
    for attempt in range(retries):
        try:
            with path.open(mode, encoding="utf-8") as f:
                f.write(text)
            return
        except OSError:
            if attempt + 1 == retries:
                return
            time.sleep(0.1 * (attempt + 1))


def _safe_torch_save(payload, path: Path, retries: int = 5):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            torch.save(payload, path)
            return
        except OSError:
            if attempt + 1 == retries:
                raise
            time.sleep(0.15 * (attempt + 1))


class MetricsLogger:
    """Prints a line and mirrors it to <output stem>_metrics.txt; keeps a JSON copy."""

    def __init__(self, output_path, run_info):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.txt_path = output_path.with_name(output_path.stem + "_metrics.txt")
        self.json_path = output_path.with_name(output_path.stem + "_metrics.json")
        self.record = {"run": run_info, "epochs": [], "final": None}
        _safe_write_text(self.txt_path, "", mode="w")

    def log(self, message, also_print=True):
        if also_print:
            print(message, flush=True)
        _safe_write_text(self.txt_path, message + "\n", mode="a")

    def add_epoch(self, epoch, running_train_loss, metrics_by_part, lr=None, extra=None):
        entry = {
            "epoch": epoch,
            "running_train_loss": float(running_train_loss),
            **({} if lr is None else {"lr": float(lr)}),
            **{part: json_metrics(m) for part, m in metrics_by_part.items()},
        }
        if extra:
            entry.update(extra)
        self.record["epochs"].append(entry)
        self.save_json()

    def set_final(self, best_epoch, metrics_by_part, extra=None):
        final_dict = {
            "best_epoch": best_epoch,
            **{part: json_metrics(m) for part, m in metrics_by_part.items()},
        }
        if extra:
            final_dict.update(extra)
        self.record["final"] = final_dict
        self.save_json()

    def save_json(self):
        _safe_write_text(self.json_path, json.dumps(self.record, indent=2), mode="w")


def train_single_fold(
    fold_idx,
    num_folds,
    dataset,
    split_indices,
    args,
    device,
    fold_output_path,
    primary_output_path=None,
    global_best_tracker=None,
):
    fold_seed = args.seed + fold_idx
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    fold_label = f"{fold_idx + 1}/{num_folds}"
    print(f"\n==================== FOLD {fold_label} ====================", flush=True)
    graphs, loaders = build_graphs_and_loaders(
        dataset, split_indices, args.batch_size, device, fold_label=fold_label
    )

    train_labels = loaders["train"].dataset.tensors[1].float()
    positive_fraction = float(train_labels.mean().item())
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError("Focal loss needs both classes in the training split.")
    focal_alpha = 1.0 - positive_fraction
    focal_gamma = args.focal_gamma
    print(
        f"[fold {fold_label}] [loss] alpha-balanced focal loss: "
        f"alpha_positive={focal_alpha:.4f}, alpha_negative={1.0 - focal_alpha:.4f}, "
        f"gamma={focal_gamma:.2f}",
        flush=True,
    )

    prior_baseline = compute_drug_prior_baseline(
        dataset, split_indices, focal_alpha, focal_gamma
    )
    print(
        f"[fold {fold_label}] [drug-prior baseline] "
        f"val_auroc={prior_baseline['val']['auroc']:.4f} (acc={prior_baseline['val']['accuracy']:.4f}) | "
        f"test_auroc={prior_baseline['test']['auroc']:.4f} (acc={prior_baseline['test']['accuracy']:.4f})",
        flush=True,
    )

    model = IsolateDrugSHINE(
        graphs["train"].metadata(),
        hidden_channels=args.hidden_channels,
        num_classes=1,
        set1_mode=args.set1_mode,
        sbgnn_aggr=args.sbgnn_aggr,
        dropout=args.dropout,
    ).to(device)

    train_step = lambda opt: train_epoch(
        model, graphs["train"], loaders["train"], opt, device,
        focal_alpha, focal_gamma,
    )
    evaluate = lambda split: validate_epoch(
        model, graphs[split], loaders[split], device, focal_alpha, focal_gamma
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    warmup = max(0, args.warmup_epochs)
    lr_floor = args.min_lr / max(args.learning_rate, 1e-12)

    def lr_lambda(epochs_done: int) -> float:
        if args.lr_schedule == "none":
            return 1.0
        if warmup and epochs_done < warmup:
            return (epochs_done + 1) / warmup
        progress = (epochs_done - warmup) / max(1, args.epochs - warmup)
        return lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    run_info = {
        key: value for key, value in vars(args).items()
    } | {
        "fold": fold_idx + 1,
        "k_folds": num_folds,
        "focal_alpha_positive": focal_alpha,
        "focal_gamma": focal_gamma,
        "prior_baseline": {part: json_metrics(m) for part, m in prior_baseline.items()},
    }
    logger = MetricsLogger(fold_output_path, run_info)
    print(f"[fold {fold_label}] [metrics] logging to {logger.txt_path} and {logger.json_path}", flush=True)

    best_val_f1 = float("nan")
    best_val_loss = float("inf")
    best_state = None
    best_epoch = None
    epochs_without_improvement = 0
    interrupted = False

    try:
        for epoch in range(1, args.epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            running_train_loss = train_step(optimizer)
            scheduler.step()

            train_metrics = evaluate("train")
            val_metrics = evaluate("val")
            test_epoch_metrics = evaluate("test")
            val_loss = val_metrics["loss"]
            val_f1 = val_metrics["f1"]
            val_auroc_gain = val_metrics["auroc"] - prior_baseline["val"]["auroc"]
            test_auroc_gain = test_epoch_metrics["auroc"] - prior_baseline["test"]["auroc"]
            logger.log(
                f"epoch {epoch:03d} | lr={current_lr:.2e} | running_train_loss={running_train_loss:.4f} | "
                f"d_auroc_vs_prior(val={val_auroc_gain:+.4f}, test={test_auroc_gain:+.4f})\n"
                f"  train | {format_metrics(train_metrics)}\n"
                f"  val   | {format_metrics(val_metrics)}\n"
                f"  test  | {format_metrics(test_epoch_metrics)}"
            )
            logger.add_epoch(
                epoch,
                running_train_loss,
                {"train": train_metrics, "val": val_metrics, "test": test_epoch_metrics},
                lr=current_lr,
                extra={
                    "val_auroc_gain_vs_prior": None if np.isnan(val_auroc_gain) else float(val_auroc_gain),
                    "test_auroc_gain_vs_prior": None if np.isnan(test_auroc_gain) else float(test_auroc_gain),
                },
            )

            if best_state is None or val_loss < best_val_loss:
                best_val_f1 = val_f1
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0

                interim_metrics = {
                    "train": train_metrics,
                    "val": val_metrics,
                    "test": test_epoch_metrics,
                }
                interim_payload = {
                    "model_state_dict": best_state,
                    "split": args.split,
                    "drug_split": args.drug_split,
                    "fold": fold_idx + 1,
                    "best_fold": fold_idx + 1,
                    "k_folds": num_folds,
                    "best_val_loss": best_val_loss,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "warmup_epochs": args.warmup_epochs,
                    "test_loss": test_epoch_metrics["loss"],
                    "test_accuracy": test_epoch_metrics["accuracy"],
                    "test_metrics": test_epoch_metrics,
                    "final_metrics": interim_metrics,
                    "hidden_channels": args.hidden_channels,
                    "dropout": args.dropout,
                    "set1_mode": args.set1_mode,
                    "sbgnn_aggr": args.sbgnn_aggr,
                    "isolate_features": args.isolate_features,
                    "driams_embedding_dir": args.driams_embedding_dir,
                    "spectra": args.spectra,
                    "spectra_norm": args.spectra_norm,
                    "loss_function": "alpha_balanced_binary_focal_loss",
                    "focal_alpha_positive": focal_alpha,
                    "focal_alpha_negative": 1.0 - focal_alpha,
                    "focal_gamma": focal_gamma,
                }
                _safe_torch_save(interim_payload, fold_output_path)
                if primary_output_path is not None and (
                    global_best_tracker is None or best_val_loss < global_best_tracker["best_val_loss"]
                ):
                    if global_best_tracker is not None:
                        global_best_tracker["best_val_loss"] = best_val_loss
                    _safe_torch_save(interim_payload, primary_output_path)
                    primary_output_path = Path(primary_output_path)
                    main_txt = primary_output_path.with_name(primary_output_path.stem + "_metrics.txt")
                    main_json = primary_output_path.with_name(primary_output_path.stem + "_metrics.json")
                    try:
                        _safe_write_text(main_txt, logger.txt_path.read_text(encoding="utf-8"), mode="w")
                    except OSError:
                        pass
                    _safe_write_text(main_json, json.dumps(logger.record, indent=2), mode="w")
            elif epoch > args.warmup_epochs:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    logger.log(
                        f"Early stopping (fold {fold_label}); best validation loss={best_val_loss:.4f} "
                        f"(f1={best_val_f1:.4f}, epoch {best_epoch})"
                    )
                    break
    except KeyboardInterrupt:
        interrupted = True
        logger.log(
            f"[fold {fold_label}] Training interrupted by user; finalizing best checkpoint from epoch {best_epoch}."
        )

    if best_state is None:
        best_epoch = 0
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    model.load_state_dict(best_state)
    final_metrics = {}
    final_Metrics_train = evaluate("train")
    final_metrics["train"] = final_Metrics_train
    val_metrics, val_y_true, val_y_prob = validate_epoch(
        model, graphs["val"], loaders["val"], device,
        focal_alpha, focal_gamma, return_probs=True
    )
    final_metrics["val"] = val_metrics
    test_metrics, test_y_true, test_y_prob = validate_epoch(
        model, graphs["test"], loaders["test"], device,
        focal_alpha, focal_gamma, return_probs=True
    )
    final_metrics["test"] = test_metrics

    fold_output_path = Path(fold_output_path)
    fold_stem = fold_output_path.stem
    fold_out_dir = fold_output_path.parent
    fold_val_per_drug, _ = save_per_drug_and_site_outputs(
        dataset=dataset,
        split_indices_arr=split_indices["val"],
        y_true=val_y_true,
        y_prob=val_y_prob,
        summary_csv_path=fold_out_dir / f"{fold_stem}_val_per_drug_metrics.csv",
    )
    fold_test_per_drug, fold_test_per_site = save_per_drug_and_site_outputs(
        dataset=dataset,
        split_indices_arr=split_indices["test"],
        y_true=test_y_true,
        y_prob=test_y_prob,
        summary_csv_path=fold_out_dir / f"{fold_stem}_test_per_drug_metrics.csv",
        per_site_csv_path=fold_out_dir / f"{fold_stem}_test_per_site_metrics.csv",
    )

    logger.log(f"=== Fold {fold_label} Final classification metrics (best-val-loss checkpoint, epoch {best_epoch}) ===")
    for part, metrics in final_metrics.items():
        logger.log(f"{part:<5} | {format_metrics(metrics)}")
    logger.log(format_metrics(test_metrics, "test_"))
    if fold_test_per_site:
        for site_rec in fold_test_per_site:
            auroc_s = f"{site_rec['auroc']:.4f}" if site_rec["auroc"] is not None else "N/A"
            vme_s = f"{site_rec['vme']:.4f}" if site_rec["vme"] is not None else "N/A"
            me_s = f"{site_rec['me']:.4f}" if site_rec["me"] is not None else "N/A"
            logger.log(
                f"  site:{site_rec['site']} (n={site_rec['num_pairs']:,}) | "
                f"acc={site_rec['accuracy']:.4f} | f1={site_rec['f1']:.4f} | "
                f"auroc={auroc_s} | vme={vme_s} | me={me_s}"
            )
    logger.set_final(
        best_epoch,
        final_metrics,
        extra={
            "val_per_drug_metrics": fold_val_per_drug,
            "test_per_drug_metrics": fold_test_per_drug,
            "test_per_site_metrics": fold_test_per_site,
        },
    )

    checkpoint_payload = {
        "label_mapping": {"Susceptible": 0, "Resistant": 1},
        "positive_class": "Resistant",
        "model_state_dict": best_state,
        "split": args.split,
        "drug_split": args.drug_split,
        "fold": fold_idx + 1,
        "best_fold": fold_idx + 1,
        "k_folds": num_folds,
        "best_val_loss": best_val_loss,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "warmup_epochs": args.warmup_epochs,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_metrics": test_metrics,
        "final_metrics": final_metrics,
        "hidden_channels": args.hidden_channels,
        "dropout": args.dropout,
        "set1_mode": args.set1_mode,
        "sbgnn_aggr": args.sbgnn_aggr,
        "isolate_features": args.isolate_features,
        "driams_embedding_dir": args.driams_embedding_dir,
        "spectra": args.spectra,
        "spectra_norm": args.spectra_norm,
        "loss_function": "alpha_balanced_binary_focal_loss",
        "focal_alpha_positive": focal_alpha,
        "focal_alpha_negative": 1.0 - focal_alpha,
        "focal_gamma": focal_gamma,
    }
    _safe_torch_save(checkpoint_payload, fold_output_path)
    print(
        f"[fold {fold_label}] Saved fold checkpoint: {fold_output_path} "
        f"(+ per-drug CSVs for {len(fold_test_per_drug)} test drugs)",
        flush=True,
    )

    del graphs, loaders
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fold": fold_idx + 1,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_f1": best_val_f1,
        "focal_alpha": focal_alpha,
        "focal_gamma": focal_gamma,
        "final_metrics": final_metrics,
        "prior_baseline": prior_baseline,
        "best_state": best_state,
        "split_indices": split_indices,
        "val_y_true": val_y_true,
        "val_y_prob": val_y_prob,
        "test_y_true": test_y_true,
        "test_y_prob": test_y_prob,
        "test_per_drug": fold_test_per_drug,
        "test_per_site": fold_test_per_site,
        "logger": logger,
        "checkpoint_payload": checkpoint_payload,
        "interrupted": interrupted,
    }


def summarize_kfold_metrics(fold_results):
    summary = {}
    for part in ("train", "val", "test"):
        keys = fold_results[0]["final_metrics"][part].keys()
        summary[part] = {}
        for k in keys:
            vals = np.array([r["final_metrics"][part][k] for r in fold_results], dtype=np.float64)
            summary[part][k] = {
                "mean": None if np.isnan(vals).all() else float(np.nanmean(vals)),
                "std": None if np.isnan(vals).all() else float(np.nanstd(vals)),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Train IsolateDrugSHINE with Stratified K-Fold CV on DRIAMS-A and test on DRIAMS-B/C/D across all drugs."
    )
    parser.add_argument(
        "--split",
        choices=("a-only", "b-only", "holdout-sites", "random-all", "a2018-b2018-cd2018"),
        default="holdout-sites",
        help="Split strategy (default: holdout-sites = train/val on DRIAMS-A, test on DRIAMS-B/C/D).",
    )
    parser.add_argument(
        "--driams-embedding-dir",
        default="driams_model/runs/driams_vae",
        help="Parent directory containing the strategy-specific pretraining folder.",
    )
    parser.add_argument(
        "--isolate-features",
        choices=("embedding", "raw-spectra"),
        default="embedding",
        help="Isolate input representation: pretrained encoder embeddings ('embedding', default) or 6000-bin MALDI-TOF spectra ('raw-spectra').",
    )
    parser.add_argument(
        "--raw-spectra",
        action="store_true",
        help="Shortcut flag for --isolate-features raw-spectra.",
    )
    parser.add_argument(
        "--spectra",
        default="driams_model/runs/site_spectra_6000.npz",
        help="Path to binned MALDI-TOF spectra .npz used when --isolate-features raw-spectra.",
    )
    parser.add_argument(
        "--spectra-norm",
        choices=("peak", "l2", "log1p", "none"),
        default="peak",
        help="Per-spectrum normalization when using raw spectra (default: 'peak').",
    )
    parser.add_argument("--pairs", default="data/all_pairs.csv")
    parser.add_argument(
        "--drug-embeddings",
        default="drug_model/drug_embeddings_gine/drug_embeddings_all.npy",
    )
    parser.add_argument(
        "--drug-table",
        default="drug_model/drug_embeddings_gine/drug_embeddings_all.csv",
    )
    parser.add_argument(
        "--drug-split",
        choices=("site-unique", "none"),
        default="none",
        help="Drug-level filter (default: 'none' to train and evaluate SHINE on all drugs).",
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=5,
        help="Number of stratified folds on DRIAMS-A for train/val cross-validation (default: 5).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional 0-based fold index to run a single fold; omit to run all K folds.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--warmup-epochs", type=int, default=5,
        help="Ignore the first N epochs for early stopping patience.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--weight-decay", type=float, default=1e-3,
        help="AdamW decoupled weight decay (default: 1e-3).",
    )
    parser.add_argument(
        "--lr-schedule", choices=("cosine", "none"), default="cosine",
        help="Learning-rate schedule: linear warmup then cosine decay to --min-lr (default: cosine).",
    )
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Final learning rate for cosine schedule.")
    parser.add_argument(
        "--dropout", type=float, default=0.3,
        help="SBGNN update MLP dropout rate (default: 0.3).",
    )
    parser.add_argument(
        "--focal-gamma", type=float, default=2.0,
        help="Focusing parameter for binary focal loss (0 recovers alpha-balanced BCE).",
    )
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument(
        "--set1-mode",
        choices=("unsigned", "signed"),
        default="unsigned",
        help="SBGNN Set_1 cross-type (isolate <-> drug) relation mode: 'unsigned' (default, all labels hidden) or 'signed' (Eq. 2-3).",
    )
    parser.add_argument(
        "--sbgnn-aggr",
        choices=("gat", "mean"),
        default="gat",
        help="SBGNN relation aggregator: 'gat' (SBGNN-GAT, Eq. 7) or 'mean' (SBGNN-MEAN, Eq. 6).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="runs/shine_isolate_drug.pt")
    args = parser.parse_args()
    if args.raw_spectra:
        args.isolate_features = "raw-spectra"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.warmup_epochs < 0:
        raise ValueError("--warmup-epochs must be non-negative.")
    if args.epochs <= args.warmup_epochs:
        raise ValueError(
            f"--epochs ({args.epochs}) must be greater than --warmup-epochs "
            f"({args.warmup_epochs}) or no checkpoint can be saved."
        )
    if args.focal_gamma < 0:
        raise ValueError("--focal-gamma must be non-negative.")
    if args.k_folds < 2:
        raise ValueError("--k-folds must be at least 2.")

    if args.isolate_features == "raw-spectra":
        dataset = CustomDataset(
            driams_path=None,
            drugs_path=args.drug_embeddings,
            pairs_path=args.pairs,
            drug_table=args.drug_table,
            isolate_features="raw-spectra",
            spectra_path=args.spectra,
            spectra_norm=args.spectra_norm,
            split_mode=args.split,
            k_folds=args.k_folds,
            seed=args.seed,
        )
    else:
        split_dir = Path(args.driams_embedding_dir) / args.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        dataset = CustomDataset(
            driams_path=split_dir,
            drugs_path=args.drug_embeddings,
            pairs_path=args.pairs,
            drug_table=args.drug_table,
        )

    if args.split == "holdout-sites":
        all_folds = dataset.get_driams_a_kfold_splits(k_folds=args.k_folds, seed=args.seed)
    else:
        all_folds = [dataset.get_pair_split_indices(fold=f, k_folds=args.k_folds, seed=args.seed) for f in range(args.k_folds)]

    if args.fold is not None:
        if not (0 <= args.fold < args.k_folds):
            raise ValueError(f"--fold must be in [0, {args.k_folds - 1}], got {args.fold}")
        fold_indices_to_run = [args.fold]
    else:
        fold_indices_to_run = list(range(args.k_folds))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fold_results = []
    global_best_tracker = {"best_val_loss": float("inf")}
    for f_idx in fold_indices_to_run:
        split_indices = all_folds[f_idx]
        if args.split == "holdout-sites" and args.drug_split == "site-unique":
            split_indices, _ = apply_site_unique_drug_split(dataset, split_indices)

        fold_ckpt_path = output_path.with_name(f"{output_path.stem}_fold{f_idx + 1}{output_path.suffix}")
        res = train_single_fold(
            fold_idx=f_idx,
            num_folds=args.k_folds,
            dataset=dataset,
            split_indices=split_indices,
            args=args,
            device=device,
            fold_output_path=fold_ckpt_path,
            primary_output_path=output_path,
            global_best_tracker=global_best_tracker,
        )
        fold_results.append(res)
        if res.get("interrupted"):
            break

    # Select best fold by lowest validation loss
    best_fold_res = min(fold_results, key=lambda r: r["best_val_loss"])
    kfold_summary = summarize_kfold_metrics(fold_results)

    # Compute ensemble prediction on DRIAMS-B/C/D test split across all trained folds
    y_true_test = fold_results[0]["test_y_true"]
    mean_y_prob_test = np.mean([r["test_y_prob"] for r in fold_results], axis=0)
    mean_alpha = float(np.mean([r["focal_alpha"] for r in fold_results]))
    # Compute ensemble focal loss from logit of average probability
    eps = 1e-6
    clipped_prob = np.clip(mean_y_prob_test, eps, 1.0 - eps)
    ens_logits = torch.from_numpy(np.log(clipped_prob / (1.0 - clipped_prob))).float()
    ens_targets = torch.from_numpy(y_true_test).float()
    ens_total_loss = binary_focal_loss_with_logits(
        ens_logits, ens_targets, alpha=mean_alpha, gamma=args.focal_gamma, reduction="sum"
    ).item()
    ensemble_test_metrics = compute_metrics_from_probs(y_true_test, mean_y_prob_test, ens_total_loss)

    # Save ensemble per-drug and per-site results (including individual files per drug)
    ens_per_drug_csv = output_path.with_name(f"{output_path.stem}_ensemble_test_per_drug_metrics.csv")
    ens_per_site_csv = output_path.with_name(f"{output_path.stem}_ensemble_test_per_site_metrics.csv")
    ens_pred_csv = output_path.with_name(f"{output_path.stem}_ensemble_test_predictions.csv")
    ens_per_drug_dir = output_path.parent / f"{output_path.stem}_ensemble_per_drug"
    ensemble_per_drug_metrics, ensemble_per_site_metrics = save_per_drug_and_site_outputs(
        dataset=dataset,
        split_indices_arr=fold_results[0]["split_indices"]["test"],
        y_true=y_true_test,
        y_prob=mean_y_prob_test,
        summary_csv_path=ens_per_drug_csv,
        per_drug_dir=ens_per_drug_dir,
        predictions_csv_path=ens_pred_csv,
        per_site_csv_path=ens_per_site_csv,
    )

    # Copy best fold's epoch logs into the primary <output_stem>_metrics.txt and append K-fold summary
    main_txt_path = output_path.with_name(output_path.stem + "_metrics.txt")
    main_json_path = output_path.with_name(output_path.stem + "_metrics.json")
    best_fold_txt = best_fold_res["logger"].txt_path.read_text(encoding="utf-8")

    summary_title = (
        "Fixed cohort split (Train: DRIAMS-A 2018 | Val: DRIAMS-B 2018 | Test: DRIAMS-C/D 2018)"
        if args.split == "a2018-b2018-cd2018"
        else f"Stratified {len(fold_results)}-Fold Cross-Validation Summary (Train/Val: DRIAMS-A | Test: DRIAMS-B/C/D)"
    )
    summary_lines = [
        "",
        f"=== {summary_title} ===",
    ]
    for r in fold_results:
        summary_lines.append(
            f"  Fold {r['fold']}/{args.k_folds} (best_epoch={r['best_epoch']:03d}) | "
            f"val_loss={r['final_metrics']['val']['loss']:.4f} | "
            f"val_f1={r['final_metrics']['val']['f1']:.4f} | "
            f"val_auroc={r['final_metrics']['val']['auroc']:.4f} | "
            f"val_vme={r['final_metrics']['val']['vme']:.4f} | "
            f"val_me={r['final_metrics']['val']['me']:.4f} | "
            f"test_f1={r['final_metrics']['test']['f1']:.4f} | "
            f"test_auroc={r['final_metrics']['test']['auroc']:.4f} | "
            f"test_vme={r['final_metrics']['test']['vme']:.4f} | "
            f"test_me={r['final_metrics']['test']['me']:.4f}"
        )
    for part in ("train", "val", "test"):
        part_str = " | ".join(
            f"{k}={v['mean']:.4f}±{v['std']:.4f}"
            for k, v in kfold_summary[part].items()
            if v["mean"] is not None
        )
        summary_lines.append(f"cv_{part:<4} | {part_str}")
    test_group_name = "DRIAMS-C/D 2018" if args.split == "a2018-b2018-cd2018" else "DRIAMS-BCD"
    summary_lines.append(
        f"ensemble_test ({test_group_name}) | {format_metrics(ensemble_test_metrics)}"
    )
    for site_rec in ensemble_per_site_metrics:
        auroc_s = f"{site_rec['auroc']:.4f}" if site_rec["auroc"] is not None else "N/A"
        vme_s = f"{site_rec['vme']:.4f}" if site_rec["vme"] is not None else "N/A"
        me_s = f"{site_rec['me']:.4f}" if site_rec["me"] is not None else "N/A"
        summary_lines.append(
            f"  ensemble_site:{site_rec['site']} (n={site_rec['num_pairs']:,}) | "
            f"acc={site_rec['accuracy']:.4f} | f1={site_rec['f1']:.4f} | "
            f"auroc={auroc_s} | vme={vme_s} | me={me_s}"
        )
    summary_lines.append(
        f"Saved ensemble per-drug results ({len(ensemble_per_drug_metrics)} drugs): {ens_per_drug_csv} & {ens_per_drug_dir}"
    )
    summary_lines.append(
        f"Best fold: Fold {best_fold_res['fold']}/{args.k_folds} "
        f"(epoch {best_fold_res['best_epoch']}, val_loss={best_fold_res['best_val_loss']:.4f})"
    )
    summary_block = "\n".join(summary_lines)
    print(summary_block, flush=True)

    _safe_write_text(main_txt_path, best_fold_txt + summary_block + "\n", mode="w")

    main_json_record = json.loads(json.dumps(best_fold_res["logger"].record))
    main_json_record["label_mapping"] = {"Susceptible": 0, "Resistant": 1}
    main_json_record["positive_class"] = "Resistant"
    main_json_record["best_fold"] = best_fold_res["fold"]
    main_json_record["kfold_summary"] = kfold_summary
    main_json_record["ensemble_test_metrics"] = json_metrics(ensemble_test_metrics)
    main_json_record["ensemble_test_per_drug_metrics"] = ensemble_per_drug_metrics
    main_json_record["ensemble_test_per_site_metrics"] = ensemble_per_site_metrics
    main_json_record["folds"] = [
        {
            "fold": r["fold"],
            "best_epoch": r["best_epoch"],
            "best_val_loss": float(r["best_val_loss"]),
            "best_val_f1": float(r["best_val_f1"]),
            "final": {part: json_metrics(m) for part, m in r["final_metrics"].items()},
        }
        for r in fold_results
    ]
    _safe_write_text(main_json_path, json.dumps(main_json_record, indent=2), mode="w")

    # Save primary checkpoint (best fold state dict + all K fold state dicts for ensemble testing)
    main_checkpoint = dict(best_fold_res["checkpoint_payload"])
    main_checkpoint["best_fold"] = best_fold_res["fold"]
    main_checkpoint["fold_model_state_dicts"] = [r["best_state"] for r in fold_results]
    main_checkpoint["kfold_summary"] = kfold_summary
    main_checkpoint["ensemble_test_metrics"] = ensemble_test_metrics
    _safe_torch_save(main_checkpoint, output_path)
    print(f"Saved primary checkpoint (best fold + {len(fold_results)}-fold ensemble): {output_path}", flush=True)


if __name__ == "__main__":
    main()
