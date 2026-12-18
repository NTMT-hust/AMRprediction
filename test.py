import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from dataset import CustomDataset
from SHINE.code.models import IsolateDrugSHINE
from train import apply_site_unique_drug_split, binary_focal_loss_with_logits


CLASS_NAMES = ("Susceptible (0)", "Resistant (1, positive)")


def load_checkpoint_and_config(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Also check for companion <stem>_metrics.json saved by train.py to recover run args.
    metrics_json_path = checkpoint_path.with_name(checkpoint_path.stem + "_metrics.json")
    saved_run_args = {}
    if metrics_json_path.exists():
        try:
            saved_run_args = json.loads(
                metrics_json_path.read_text(encoding="utf-8")
            ).get("run", {})
        except Exception:
            saved_run_args = {}

    return checkpoint, saved_run_args


@torch.no_grad()
def run_inference(model, graph, loader, device, alpha, gamma, threshold=0.5, fold_state_dicts=None):
    model.eval()

    total_loss = 0.0
    all_labels, all_logits, all_probs, all_preds = [], [], [], []

    if fold_state_dicts and len(fold_state_dicts) > 1:
        fold_prob_list = []
        y_true_ref = None
        for sd in fold_state_dicts:
            model.load_state_dict(sd)
            model.eval()
            probs_fold, labels_fold = [], []
            for pair_batch, labels in loader:
                pair_batch = pair_batch.to(device)
                logits = model.forward_batch(graph, pair_batch).squeeze(-1)
                probs_fold.append(torch.sigmoid(logits).cpu())
                if y_true_ref is None:
                    labels_fold.append(labels.to(torch.long).cpu())
            if y_true_ref is None:
                y_true_ref = torch.cat(labels_fold)
            fold_prob_list.append(torch.cat(probs_fold))

        mean_probs = torch.stack(fold_prob_list, dim=0).mean(dim=0)
        eps = 1e-6
        clipped = mean_probs.clamp(eps, 1.0 - eps)
        mean_logits = torch.log(clipped / (1.0 - clipped))
        if alpha is not None and gamma is not None:
            total_loss = binary_focal_loss_with_logits(
                mean_logits, y_true_ref.float(), alpha=alpha, gamma=gamma, reduction="sum"
            ).item()
        all_labels.append(y_true_ref)
        all_logits.append(mean_logits)
        all_probs.append(mean_probs)
        all_preds.append((mean_probs >= threshold).to(torch.long))
    else:
        for pair_batch, labels in loader:
            pair_batch = pair_batch.to(device)
            labels_float = labels.to(device=device, dtype=torch.float32)

            logits = model.forward_batch(graph, pair_batch).squeeze(-1)
            if alpha is not None and gamma is not None:
                total_loss += binary_focal_loss_with_logits(
                    logits, labels_float, alpha=alpha, gamma=gamma, reduction="sum"
                ).item()

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).to(torch.long)

            all_labels.append(labels.to(torch.long).cpu())
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_logit = np.nan_to_num(torch.cat(all_logits).numpy(), nan=0.0, posinf=20.0, neginf=-20.0)
    y_prob = np.nan_to_num(torch.cat(all_probs).numpy(), nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = torch.cat(all_preds).numpy()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    has_both_classes = len(np.unique(y_true)) > 1
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else float("nan")
    auprc = (
        float(average_precision_score(y_true, y_prob))
        if has_both_classes
        else float("nan")
    )
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    # VME: resistant cases (positive class) incorrectly predicted susceptible.
    # ME: susceptible cases incorrectly predicted resistant.
    vme = fn / (tp + fn) if (tp + fn) > 0 else float("nan")
    me = fp / (tn + fp) if (tn + fp) > 0 else float("nan")

    metrics = {
        "num_samples": int(len(y_true)),
        "loss": float(total_loss / len(y_true)) if len(y_true) > 0 else float("nan"),
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": auroc,
        "auprc": auprc,
        "vme": float(vme),
        "me": float(me),
        "threshold": float(threshold),
    }

    cm_dict = {
        "labels": [0, 1],
        "class_names": list(CLASS_NAMES),
        "matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    return y_true, y_pred, y_prob, y_logit, metrics, cm, cm_dict


def build_predictions_dataframe(
    dataset: CustomDataset,
    split_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    y_logit: np.ndarray,
) -> pd.DataFrame:
    split_pairs_df = dataset.pairs_df.iloc[split_indices].reset_index(drop=True)

    meta_cols = [c for c in ("site", "year", "species") if c in dataset.metadata.columns]
    meta_lookup = dataset.metadata.set_index("isolate_id")[meta_cols] if meta_cols else None

    pred_df = pd.DataFrame({
        "pair_idx": split_indices,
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

    return pred_df


def _slugify_drug_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("_")
    return slug or "unknown_drug"


def compute_per_drug_metrics(pred_df: pd.DataFrame, per_drug_dir: Path | None = None) -> list[dict]:
    if per_drug_dir is not None:
        per_drug_dir = Path(per_drug_dir)
        per_drug_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for drug, group in pred_df.groupby("drugname", sort=True):
        y_true = group["true_label"].to_numpy()
        y_pred = group["pred_label"].to_numpy()
        y_prob = group["prob_resistant"].to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())
        has_both = len(np.unique(y_true)) > 1
        rec = {
            "drugname": str(drug),
            "num_pairs": int(len(group)),
            "num_isolates": int(group["isolate_id"].nunique()),
            "positive_fraction": float(y_true.mean()),
            "accuracy": float((y_true == y_pred).mean()),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else None,
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "auroc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
            "auprc": float(average_precision_score(y_true, y_prob)) if has_both else None,
            "vme": float(fn / (tp + fn)) if (tp + fn) > 0 else None,
            "me": float(fp / (tn + fp)) if (tn + fp) > 0 else None,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }
        records.append(rec)

        if per_drug_dir is not None:
            slug = _slugify_drug_name(drug)
            group.to_csv(per_drug_dir / f"{slug}_predictions.csv", index=False)
            (per_drug_dir / f"{slug}_metrics.json").write_text(
                json.dumps(sanitize_for_json(rec), indent=2), encoding="utf-8"
            )
    return records


def compute_per_site_metrics(pred_df: pd.DataFrame) -> list[dict]:
    if "site" not in pred_df.columns:
        return []
    records = []
    for site, group in pred_df.groupby("site", sort=True):
        y_true = group["true_label"].to_numpy()
        y_pred = group["pred_label"].to_numpy()
        y_prob = group["prob_resistant"].to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())
        has_both = len(np.unique(y_true)) > 1
        records.append({
            "site": str(site),
            "num_pairs": int(len(group)),
            "num_isolates": int(group["isolate_id"].nunique()),
            "num_drugs": int(group["drugname"].nunique()),
            "positive_fraction": float(y_true.mean()),
            "accuracy": float((y_true == y_pred).mean()),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else None,
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "auroc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
            "auprc": float(average_precision_score(y_true, y_prob)) if has_both else None,
            "vme": float(fn / (tp + fn)) if (tp + fn) > 0 else None,
            "me": float(fp / (tn + fp)) if (tn + fp) > 0 else None,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })
    return records


def save_confusion_matrix_plot(cm: np.ndarray, metrics: dict, split_name: str, output_path: Path):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    fig.suptitle(
        f"IsolateDrugSHINE Confusion Matrix ({split_name} split, N={metrics['num_samples']:,})\n"
        f"Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | "
        f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f} | "
        f"AUROC={metrics['auroc']:.4f} | VME={metrics['vme']:.4f} | ME={metrics['me']:.4f}",
        fontsize=12,
        fontweight="bold",
    )

    panels = [
        (axes[0], cm, "Counts", "{:d}", "Blues"),
        (axes[1], cm_norm, "Row-Normalized (%)", "{:.2%}", "Blues"),
    ]

    for ax, matrix, title, fmt, cmap in panels:
        im = ax.imshow(matrix, interpolation="nearest", cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                cell_label = (
                    f"{cm[i, j]:,}\n({cm_norm[i, j]:.1%})"
                    if title == "Counts"
                    else fmt.format(matrix[i, j])
                )
                ax.text(
                    j,
                    i,
                    cell_label,
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_drug_wise_visualization(
    per_drug_metrics: list[dict],
    split_name: str,
    metrics_plot_path: Path,
    per_drug_cm_plot_path: Path,
):
    if not per_drug_metrics:
        return

    df = pd.DataFrame(per_drug_metrics).sort_values("num_pairs", ascending=False).reset_index(drop=True)
    drugs = df["drugname"].tolist()
    y_pos = np.arange(len(drugs))

    # --- Figure 1: Drug-wise Metrics + Outcome Breakdown ---
    row_height = 0.65 if len(drugs) > 20 else 1.1
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, row_height * len(drugs))), constrained_layout=True)
    fig.suptitle(
        f"IsolateDrugSHINE Drug-Wise Evaluation ({split_name} split)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel A: Grouped horizontal bars for Accuracy, Precision, Recall, F1, AUROC, VME, ME
    ax0 = axes[0]
    metric_defs = [
        ("accuracy", "Accuracy", "#2563eb"),
        ("precision", "Precision", "#0d9488"),
        ("recall", "Recall", "#16a34a"),
        ("f1", "F1 Score", "#d97706"),
        ("auroc", "AUROC", "#7c3aed"),
        ("vme", "VME", "#dc2626"),
        ("me", "ME", "#ea580c"),
    ]
    bar_height = 0.11
    offsets = np.linspace(-3 * bar_height, 3 * bar_height, len(metric_defs))

    for offset, (col, label, color) in zip(offsets, metric_defs):
        vals = [0.0 if v is None or pd.isna(v) else float(v) for v in df[col]]
        bars = ax0.barh(y_pos + offset, vals, height=bar_height, label=label, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax0.text(
                    min(v + 0.015, 1.03),
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                )

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([f"{d}\n(n={n:,})" for d, n in zip(df["drugname"], df["num_pairs"])], fontsize=9)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 1.14)
    ax0.set_xlabel("Score")
    ax0.set_title("Per-Drug Classification Metrics", fontsize=11, fontweight="bold", pad=28)
    ax0.grid(axis="x", alpha=0.25)
    ax0.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=7,
        frameon=False,
        fontsize=8.0,
    )

    # Panel B: Stacked % composition of TP, TN, FP, FN per drug
    ax1 = axes[1]
    totals = df["num_pairs"].to_numpy(dtype=float)
    parts = [
        ("tp", "TP (Susc)", "#16a34a"),
        ("tn", "TN (Res)", "#2563eb"),
        ("fp", "FP", "#f59e0b"),
        ("fn", "FN", "#dc2626"),
    ]
    left = np.zeros(len(df))
    for col, label, color in parts:
        counts = df[col].to_numpy(dtype=float)
        pcts = np.divide(counts * 100.0, totals, out=np.zeros_like(totals), where=totals > 0)
        ax1.barh(y_pos, pcts, left=left, height=0.55, label=label, color=color, alpha=0.9)
        for idx, (pct, cnt) in enumerate(zip(pcts, df[col])):
            if pct >= 8.0:
                ax1.text(
                    left[idx] + pct / 2.0,
                    y_pos[idx],
                    f"{int(cnt)}\n({pct:.0f}%)",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                )
        left += pcts

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["drugname"], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Percentage of Pairs (%)")
    ax1.set_title("Per-Drug Confusion Matrix Breakdown (TP / TN / FP / FN)", fontsize=11, fontweight="bold", pad=28)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )

    metrics_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(metrics_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Grid of Per-Drug 2x2 Confusion Matrices ---
    n_drugs = len(df)
    ncols = min(6 if n_drugs > 12 else 3, n_drugs)
    nrows = int(np.ceil(n_drugs / ncols))
    fig2, axes2 = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 3.5 * nrows), constrained_layout=True
    )
    fig2.suptitle(
        f"Per-Drug Confusion Matrices ({split_name} split)",
        fontsize=14,
        fontweight="bold",
    )
    axes_flat = np.atleast_1d(axes2).ravel()

    for idx, row in df.iterrows():
        ax = axes_flat[idx]
        cm_drug = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        row_sums = cm_drug.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm_drug.astype(float),
            row_sums,
            out=np.zeros_like(cm_drug, dtype=float),
            where=row_sums != 0,
        )

        im = ax.imshow(cm_drug, interpolation="nearest", cmap="Blues")
        auroc_str = f"{row['auroc']:.3f}" if row["auroc"] is not None and not pd.isna(row["auroc"]) else "N/A"
        vme_str = f"{row['vme']:.3f}" if row.get("vme") is not None and not pd.isna(row.get("vme")) else "N/A"
        me_str = f"{row['me']:.3f}" if row.get("me") is not None and not pd.isna(row.get("me")) else "N/A"
        ax.set_title(
            f"{row['drugname']} (n={int(row['num_pairs']):,})\n"
            f"Acc={row['accuracy']:.3f} | F1={row['f1']:.3f} | AUROC={auroc_str}\n"
            f"VME={vme_str} | ME={me_str}",
            fontsize=9.0,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Susc (0)", "Pred Res (1)"], fontsize=8.5)
        ax.set_yticklabels(["Actual Susc (0)", "Actual Res (1)"], fontsize=8.5)

        thresh = cm_drug.max() / 2.0 if cm_drug.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm_drug[i, j]:,}\n({cm_norm[i, j]:.1%})",
                    ha="center",
                    va="center",
                    color="white" if cm_drug[i, j] > thresh else "black",
                    fontsize=9.5,
                    fontweight="bold",
                )

    for idx in range(n_drugs, len(axes_flat)):
        axes_flat[idx].axis("off")

    per_drug_cm_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(per_drug_cm_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig2)


def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def main():
    parser = argparse.ArgumentParser(
        description="Run test-only evaluation for IsolateDrugSHINE and save all predictions and confusion matrix."
    )
    parser.add_argument(
        "--checkpoint",
        default="runs/shine_isolate_drug.pt",
        help="Path to the trained model checkpoint (.pt).",
    )
    parser.add_argument(
        "--split",
        choices=("a-only", "b-only", "holdout-sites", "random-all", "a2018-b2018-cd2018"),
        default=None,
        help="Split strategy (defaults to value stored in checkpoint).",
    )
    parser.add_argument(
        "--eval-split",
        choices=("train", "val", "test"),
        default="test",
        help="Which data split to evaluate (default: test).",
    )
    parser.add_argument(
        "--driams-embedding-dir",
        default=None,
        help="Parent directory containing the strategy-specific pretraining folder.",
    )
    parser.add_argument(
        "--isolate-features",
        choices=("embedding", "raw-spectra"),
        default=None,
        help="Isolate input representation (defaults to checkpoint value or 'embedding').",
    )
    parser.add_argument(
        "--raw-spectra",
        action="store_true",
        help="Shortcut flag for --isolate-features raw-spectra.",
    )
    parser.add_argument(
        "--spectra",
        default=None,
        help="Path to binned MALDI-TOF spectra .npz used when --isolate-features raw-spectra.",
    )
    parser.add_argument(
        "--spectra-norm",
        choices=("peak", "l2", "log1p", "none"),
        default=None,
        help="Per-spectrum normalization when using raw spectra (defaults to checkpoint value or 'peak').",
    )
    parser.add_argument("--pairs", default=None, help="Path to pairs CSV.")
    parser.add_argument("--drug-embeddings", default=None, help="Path to drug embeddings .npy.")
    parser.add_argument("--drug-table", default=None, help="Path to drug embeddings .csv.")
    parser.add_argument(
        "--drug-split",
        choices=("site-unique", "none"),
        default=None,
        help="Drug-level split rule for holdout-sites (defaults to run config or site-unique).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-channels", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--use-ensemble",
        action="store_true",
        help="Average probabilities across all fold state_dicts stored in the checkpoint when available.",
    )
    parser.add_argument(
        "--set1-mode",
        choices=("unsigned", "signed"),
        default=None,
        help="SBGNN Set_1 cross-type relation mode (defaults to checkpoint value or 'unsigned').",
    )
    parser.add_argument(
        "--sbgnn-aggr",
        choices=("gat", "mean"),
        default=None,
        help="SBGNN relation aggregator (defaults to checkpoint value or 'gat').",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for predicting Resistant (positive label 1).",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save predictions and confusion matrix (defaults to checkpoint directory).",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Filename prefix for saved files (defaults to <checkpoint_stem>_<eval_split>).",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint_path = Path(args.checkpoint)
    checkpoint, saved_run_args = load_checkpoint_and_config(checkpoint_path, device)

    split = args.split or checkpoint.get("split") or saved_run_args.get("split")
    if not split:
        raise ValueError(
            "Could not determine --split from checkpoint; please pass --split explicitly."
        )

    driams_embedding_dir = (
        args.driams_embedding_dir
        or checkpoint.get("driams_embedding_dir")
        or saved_run_args.get("driams_embedding_dir")
        or "driams_model/runs/driams_pretrain"
    )
    pairs_path = args.pairs or saved_run_args.get("pairs") or "data/all_pairs.csv"
    drug_embeddings = (
        args.drug_embeddings
        or saved_run_args.get("drug_embeddings")
        or "drug_model/drug_embeddings_gine/drug_embeddings_all.npy"
    )
    drug_table = (
        args.drug_table
        or saved_run_args.get("drug_table")
        or "drug_model/drug_embeddings_gine/drug_embeddings_all.csv"
    )
    drug_split = (
        args.drug_split
        or checkpoint.get("drug_split")
        or saved_run_args.get("drug_split")
        or "none"
    )
    k_folds = int(checkpoint.get("k_folds") or saved_run_args.get("k_folds") or 5)
    fold_num = int(checkpoint.get("best_fold") or checkpoint.get("fold") or saved_run_args.get("fold") or 1)
    seed = int(saved_run_args.get("seed") or 42)
    batch_size = int(args.batch_size or saved_run_args.get("batch_size") or 512)
    hidden_channels = int(
        args.hidden_channels
        or checkpoint.get("hidden_channels")
        or saved_run_args.get("hidden_channels")
        or 128
    )
    dropout = float(
        args.dropout
        if args.dropout is not None
        else checkpoint.get("dropout", saved_run_args.get("dropout", 0.3))
    )
    set1_mode = (
        args.set1_mode
        or checkpoint.get("set1_mode")
        or saved_run_args.get("set1_mode")
        or "unsigned"
    )
    sbgnn_aggr = (
        args.sbgnn_aggr
        or checkpoint.get("sbgnn_aggr")
        or saved_run_args.get("sbgnn_aggr")
        or "gat"
    )
    focal_alpha = checkpoint.get(
        "focal_alpha_positive", saved_run_args.get("focal_alpha_positive")
    )
    focal_gamma = checkpoint.get(
        "focal_gamma", saved_run_args.get("focal_gamma", 2.0)
    )
    isolate_features = (
        "raw-spectra"
        if args.raw_spectra
        else (
            args.isolate_features
            or checkpoint.get("isolate_features")
            or saved_run_args.get("isolate_features")
            or "embedding"
        )
    )
    spectra_path = (
        args.spectra
        or checkpoint.get("spectra")
        or saved_run_args.get("spectra")
        or "driams_model/runs/site_spectra_6000.npz"
    )
    spectra_norm = (
        args.spectra_norm
        or checkpoint.get("spectra_norm")
        or saved_run_args.get("spectra_norm")
        or "peak"
    )

    print(f"[checkpoint] loaded {checkpoint_path} (fold={fold_num}/{k_folds}, best_epoch={checkpoint.get('best_epoch')})")
    print(
        f"[config] split={split} | isolate_features={isolate_features} | drug_split={drug_split} | "
        f"eval_split={args.eval_split} | hidden_channels={hidden_channels} | "
        f"device={device}"
    )

    if isolate_features == "raw-spectra":
        dataset = CustomDataset(
            driams_path=None,
            drugs_path=drug_embeddings,
            pairs_path=pairs_path,
            drug_table=drug_table,
            isolate_features="raw-spectra",
            spectra_path=spectra_path,
            spectra_norm=spectra_norm,
            split_mode=split,
            k_folds=k_folds,
            seed=seed,
        )
    else:
        split_dir = Path(driams_embedding_dir) / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        dataset = CustomDataset(
            driams_path=split_dir,
            drugs_path=drug_embeddings,
            pairs_path=pairs_path,
            drug_table=drug_table,
        )

    split_indices = dataset.get_pair_split_indices(
        fold=max(0, fold_num - 1), k_folds=k_folds, seed=seed
    )
    if split == "holdout-sites" and drug_split == "site-unique":
        split_indices, summary = apply_site_unique_drug_split(dataset, split_indices)
        info = summary[args.eval_split]
        print(
            f"[drug-split:{args.eval_split}] drugs={info['num_drugs']} "
            f"isolates={info['num_isolates']:,} pairs={info['num_pairs']:,} "
            f"(before={info['num_pairs_before']:,}) "
            f"positive_fraction={info['positive_fraction']:.4f}\n"
            f"  drugs: {', '.join(info['drugs'])}"
        )

    eval_indices = split_indices[args.eval_split]
    graph, local_pairs, labels = dataset.build_split_graph(eval_indices)
    graph = graph.to(device)
    loader = DataLoader(
        TensorDataset(local_pairs, labels),
        batch_size=batch_size,
        shuffle=False,
    )
    print(
        f"[graph:{args.eval_split}] isolates={graph['isolate'].num_nodes:,} "
        f"drugs={graph['drug'].num_nodes:,} "
        f"edges={graph['isolate', 'tested', 'drug'].edge_index.size(1):,}"
    )

    model = IsolateDrugSHINE(
        graph.metadata(),
        hidden_channels=hidden_channels,
        num_classes=1,
        set1_mode=set1_mode,
        sbgnn_aggr=sbgnn_aggr,
        dropout=dropout,
    ).to(device)

    # Materialize lazy parameters before loading state_dict.
    with torch.no_grad():
        _ = model.encode(graph.x_dict, graph.edge_index_dict)
    model.load_state_dict(checkpoint["model_state_dict"])

    fold_state_dicts = checkpoint.get("fold_model_state_dicts") if args.use_ensemble else None
    if fold_state_dicts:
        print(f"[ensemble] Evaluating {len(fold_state_dicts)}-fold ensemble on {args.eval_split} split")

    y_true, y_pred, y_prob, y_logit, metrics, cm, cm_dict = run_inference(
        model=model,
        graph=graph,
        loader=loader,
        device=device,
        alpha=focal_alpha,
        gamma=focal_gamma,
        threshold=args.threshold,
        fold_state_dicts=fold_state_dicts,
    )

    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"{checkpoint_path.stem}_{args.eval_split}"

    predictions_csv_path = output_dir / f"{prefix}_predictions.csv"
    cm_csv_path = output_dir / f"{prefix}_confusion_matrix.csv"
    cm_png_path = output_dir / f"{prefix}_confusion_matrix.png"
    per_drug_csv_path = output_dir / f"{prefix}_per_drug_metrics.csv"
    per_site_csv_path = output_dir / f"{prefix}_per_site_metrics.csv"
    per_drug_dir = output_dir / f"{prefix}_per_drug"
    drug_metrics_png_path = output_dir / f"{prefix}_drug_wise_metrics.png"
    per_drug_cm_png_path = output_dir / f"{prefix}_per_drug_confusion_matrices.png"
    results_json_path = output_dir / f"{prefix}_results.json"

    # 1. Save all predictions
    pred_df = build_predictions_dataframe(
        dataset, eval_indices, y_true, y_pred, y_prob, y_logit
    )
    pred_df.to_csv(predictions_csv_path, index=False)

    # 2. Save confusion matrix CSV
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Susceptible_0", "Actual_Resistant_1"],
        columns=["Pred_Susceptible_0", "Pred_Resistant_1"],
    )
    cm_df.index.name = "Actual\\Predicted"
    cm_df.to_csv(cm_csv_path)

    # 3. Save confusion matrix plot PNG
    save_confusion_matrix_plot(cm, metrics, args.eval_split, cm_png_path)

    # 4. Save per-drug metrics CSV, individual per-drug files, per-site metrics, drug-wise plots, and full results JSON
    per_drug_metrics = compute_per_drug_metrics(pred_df, per_drug_dir=per_drug_dir)
    pd.DataFrame(per_drug_metrics).to_csv(per_drug_csv_path, index=False)
    per_site_metrics = compute_per_site_metrics(pred_df)
    if per_site_metrics:
        pd.DataFrame(per_site_metrics).to_csv(per_site_csv_path, index=False)
    save_drug_wise_visualization(
        per_drug_metrics,
        args.eval_split,
        drug_metrics_png_path,
        per_drug_cm_png_path,
    )

    results_payload = sanitize_for_json({
        "checkpoint": str(checkpoint_path),
        "positive_class": "Resistant",
        "label_mapping": {"Susceptible": 0, "Resistant": 1},
        "best_epoch": checkpoint.get("best_epoch"),
        "ensemble": bool(fold_state_dicts),
        "num_ensemble_folds": len(fold_state_dicts) if fold_state_dicts else 1,
        "split": split,
        "drug_split": drug_split,
        "eval_split": args.eval_split,
        "metrics": metrics,
        "confusion_matrix": cm_dict,
        "per_site_metrics": per_site_metrics,
        "per_drug_metrics": per_drug_metrics,
    })
    results_json_path.write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )

    print(f"\n=== {args.eval_split.upper()} METRICS ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<14}: {v:.4f}")
        else:
            print(f"  {k:<14}: {v}")

    print("\n=== CONFUSION MATRIX ===")
    print(cm_df.to_string())
    print(
        f"  TN={cm_dict['tn']:,} | FP={cm_dict['fp']:,} | "
        f"FN={cm_dict['fn']:,} | TP={cm_dict['tp']:,}"
    )

    if per_site_metrics:
        print("\n=== PER-SITE METRICS ===")
        for s in per_site_metrics:
            auroc_s = f"{s['auroc']:.4f}" if s["auroc"] is not None else "N/A"
            vme_s = f"{s['vme']:.4f}" if s["vme"] is not None else "N/A"
            me_s = f"{s['me']:.4f}" if s["me"] is not None else "N/A"
            print(
                f"  {s['site']:<10} (n={s['num_pairs']:,}, drugs={s['num_drugs']}) | "
                f"Acc={s['accuracy']:.4f} | F1={s['f1']:.4f} | AUROC={auroc_s} | VME={vme_s} | ME={me_s}"
            )

    print("\n=== SAVED ARTIFACTS ===")
    print(f"  Predictions CSV            : {predictions_csv_path}")
    print(f"  Confusion Matrix CSV       : {cm_csv_path}")
    print(f"  Confusion Matrix PNG       : {cm_png_path}")
    print(f"  Per-Drug Metrics CSV       : {per_drug_csv_path}")
    print(f"  Per-Drug Individual Files  : {per_drug_dir} ({len(per_drug_metrics)} drugs)")
    if per_site_metrics:
        print(f"  Per-Site Metrics CSV       : {per_site_csv_path}")
    print(f"  Drug-Wise Metrics PNG      : {drug_metrics_png_path}")
    print(f"  Per-Drug Confusion Mat PNG : {per_drug_cm_png_path}")
    print(f"  Full Results JSON          : {results_json_path}")


if __name__ == "__main__":
    main()

