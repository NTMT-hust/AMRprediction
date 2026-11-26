import argparse
import json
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

from dataset import CustomDataset, graph_edge_states
from SHINE.code.models import IsolateDrugSHINE
from train import (
    SPLIT_CHOICES,
    apply_site_unique_drug_split,
    binary_focal_loss_with_logits,
    resolve_embedding_split_dir,
)


CLASS_NAMES = ("Resistant (0)", "Susceptible (1)")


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
def run_inference(model, graph, loader, device, alpha, gamma, threshold=0.5):
    model.eval()
    # Evaluated edges are UNKNOWN; only context (train) edges show R/S.
    h = model.encode(graph.x_dict, graph.edge_index_dict, graph_edge_states(graph))

    total_loss = 0.0
    all_labels, all_logits, all_probs, all_preds = [], [], [], []

    for pair_batch, labels in loader:
        pair_batch = pair_batch.to(device)
        labels_float = labels.to(device=device, dtype=torch.float32)

        logits = model.decode(h, pair_batch).squeeze(-1)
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
    y_logit = torch.cat(all_logits).numpy()
    y_prob = torch.cat(all_probs).numpy()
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
    # VME: true Resistant (0) predicted as Susceptible (1) -> FP / (TN + FP)
    # ME:  true Susceptible (1) predicted as Resistant (0) -> FN / (TP + FN)
    vme = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    me = fn / (tp + fn) if (tp + fn) > 0 else 0.0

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

    label_to_name = {0: "Resistant", 1: "Susceptible"}
    pred_df["true_label"] = y_true
    pred_df["true_class"] = [label_to_name[int(v)] for v in y_true]
    pred_df["pred_label"] = y_pred
    pred_df["pred_class"] = [label_to_name[int(v)] for v in y_pred]
    pred_df["prob_susceptible"] = y_prob
    pred_df["prob_resistant"] = 1.0 - y_prob
    pred_df["logit"] = y_logit
    pred_df["correct"] = y_true == y_pred

    return pred_df


def compute_per_drug_metrics(pred_df: pd.DataFrame) -> list[dict]:
    records = []
    for drug, group in pred_df.groupby("drugname", sort=True):
        y_true = group["true_label"].to_numpy()
        y_pred = group["pred_label"].to_numpy()
        y_prob = group["prob_susceptible"].to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())
        vme = fp / (tn + fp) if (tn + fp) > 0 else 0.0
        me = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        has_both = len(np.unique(y_true)) > 1
        records.append({
            "drugname": str(drug),
            "num_pairs": int(len(group)),
            "num_isolates": int(group["isolate_id"].nunique()),
            "positive_fraction": float(y_true.mean()),
            "accuracy": float((y_true == y_pred).mean()),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "auroc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
            "vme": float(vme),
            "me": float(me),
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
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, 1.1 * len(drugs))), constrained_layout=True)
    fig.suptitle(
        f"IsolateDrugSHINE Drug-Wise Evaluation ({split_name} split)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel A: Grouped horizontal bars for Accuracy, Precision, Recall, F1, AUROC
    ax0 = axes[0]
    metric_defs = [
        ("accuracy", "Accuracy", "#2563eb"),
        ("precision", "Precision", "#0d9488"),
        ("recall", "Recall", "#16a34a"),
        ("f1", "F1 Score", "#d97706"),
        ("auroc", "AUROC", "#7c3aed"),
    ]
    bar_height = 0.15
    offsets = np.linspace(-2 * bar_height, 2 * bar_height, len(metric_defs))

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
        ncol=5,
        frameon=False,
        fontsize=8.5,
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
    ncols = min(3, n_drugs)
    nrows = int(np.ceil(n_drugs / ncols))
    fig2, axes2 = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), constrained_layout=True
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
        ax.set_title(
            f"{row['drugname']} (n={int(row['num_pairs']):,})\n"
            f"Acc={row['accuracy']:.3f} | F1={row['f1']:.3f} | AUROC={auroc_str}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Res (0)", "Pred Susc (1)"], fontsize=8.5)
        ax.set_yticklabels(["Actual Res (0)", "Actual Susc (1)"], fontsize=8.5)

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
        choices=SPLIT_CHOICES,
        default=None,
        help="Split strategy (defaults to value stored in checkpoint).",
    )
    parser.add_argument(
        "--train-years",
        type=int,
        nargs="+",
        default=None,
        help="Years assigned to train for year-split / a-year-split (defaults to checkpoint or 2015 2016).",
    )
    parser.add_argument(
        "--val-years",
        type=int,
        nargs="+",
        default=None,
        help="Years assigned to validation for year-split / a-year-split (defaults to checkpoint or 2017).",
    )
    parser.add_argument(
        "--test-years",
        type=int,
        nargs="+",
        default=None,
        help="Years assigned to test for year-split / a-year-split (defaults to checkpoint or 2018).",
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
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for predicting Susceptible (label 1).",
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
        or saved_run_args.get("drug_split")
        or "site-unique"
    )
    batch_size = int(args.batch_size or saved_run_args.get("batch_size") or 512)
    hidden_channels = int(
        args.hidden_channels
        or checkpoint.get("hidden_channels")
        or saved_run_args.get("hidden_channels")
        or 128
    )
    focal_alpha = checkpoint.get(
        "focal_alpha_positive", saved_run_args.get("focal_alpha_positive")
    )
    focal_gamma = checkpoint.get(
        "focal_gamma", saved_run_args.get("focal_gamma", 2.0)
    )
    train_years = (
        args.train_years
        or checkpoint.get("train_years")
        or saved_run_args.get("train_years")
        or [2015, 2016]
    )
    val_years = (
        args.val_years
        or checkpoint.get("val_years")
        or saved_run_args.get("val_years")
        or [2017]
    )
    test_years = (
        args.test_years
        or checkpoint.get("test_years")
        or saved_run_args.get("test_years")
        or [2018]
    )

    split_dir = resolve_embedding_split_dir(driams_embedding_dir, split)

    print(f"[checkpoint] loaded {checkpoint_path} (best_epoch={checkpoint.get('best_epoch')})")
    print(
        f"[config] split={split} | drug_split={drug_split} | "
        f"eval_split={args.eval_split} | hidden_channels={hidden_channels} | "
        f"device={device}"
    )

    dataset = CustomDataset(
        driams_path=split_dir,
        drugs_path=drug_embeddings,
        pairs_path=pairs_path,
        drug_table=drug_table,
    )

    split_indices = dataset.get_pair_split_indices(
        split_mode=split,
        train_years=train_years,
        val_years=val_years,
        test_years=test_years,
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
    # Old checkpoints (no "eval_graph") used standalone split graphs.
    eval_graph = checkpoint.get("eval_graph", "separate")
    context = (
        split_indices["train"]
        if eval_graph == "transductive" and args.eval_split != "train"
        else None
    )
    if args.eval_split == "train":
        target_edges = (
            "visible"
            if checkpoint.get("use_edge_labels") and (
                checkpoint.get("label_mask_mode") == "none"
                or checkpoint.get("eval_hidden_edges") == "remove"
            )
            else "unknown"
        )
    else:
        # Old checkpoints kept val/test edges with state UNKNOWN.
        target_edges = checkpoint.get("eval_hidden_edges", "unknown")
    graph, local_pairs, labels = dataset.build_split_graph(
        eval_indices, context_indices=context, target_edges=target_edges,
    )
    graph = graph.to(device)
    loader = DataLoader(
        TensorDataset(local_pairs, labels),
        batch_size=batch_size,
        shuffle=False,
    )
    print(
        f"[graph:{args.eval_split}] isolates={graph['isolate'].num_nodes:,} "
        f"drugs={graph['drug'].num_nodes:,} "
        f"edges={graph['isolate', 'tested', 'drug'].edge_index.size(1):,} "
        f"(target={graph.num_target_edges:,} [{graph.target_edges}], "
        f"context/visible={graph.num_context_edges:,}, eval_graph={eval_graph})"
    )

    model = IsolateDrugSHINE(
        graph.metadata(),
        hidden_channels=hidden_channels,
        num_classes=1,
        # Edge R/S labels are never passed here, so they stay hidden (UNKNOWN).
        use_edge_labels=checkpoint.get("use_edge_labels", False),
    ).to(device)

    # Materialize lazy SAGEConv parameters before loading state_dict.
    with torch.no_grad():
        _ = model.encode(graph.x_dict, graph.edge_index_dict)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred, y_prob, y_logit, metrics, cm, cm_dict = run_inference(
        model=model,
        graph=graph,
        loader=loader,
        device=device,
        alpha=focal_alpha,
        gamma=focal_gamma,
        threshold=args.threshold,
    )

    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"{checkpoint_path.stem}_{args.eval_split}"

    predictions_csv_path = output_dir / f"{prefix}_predictions.csv"
    cm_csv_path = output_dir / f"{prefix}_confusion_matrix.csv"
    cm_png_path = output_dir / f"{prefix}_confusion_matrix.png"
    per_drug_csv_path = output_dir / f"{prefix}_per_drug_metrics.csv"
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
        index=["Actual_Resistant_0", "Actual_Susceptible_1"],
        columns=["Pred_Resistant_0", "Pred_Susceptible_1"],
    )
    cm_df.index.name = "Actual\\Predicted"
    cm_df.to_csv(cm_csv_path)

    # 3. Save confusion matrix plot PNG
    save_confusion_matrix_plot(cm, metrics, args.eval_split, cm_png_path)

    # 4. Save per-drug metrics CSV, drug-wise plots, and full results JSON
    per_drug_metrics = compute_per_drug_metrics(pred_df)
    pd.DataFrame(per_drug_metrics).to_csv(per_drug_csv_path, index=False)
    save_drug_wise_visualization(
        per_drug_metrics,
        args.eval_split,
        drug_metrics_png_path,
        per_drug_cm_png_path,
    )

    results_payload = sanitize_for_json({
        "checkpoint": str(checkpoint_path),
        "best_epoch": checkpoint.get("best_epoch"),
        "split": split,
        "drug_split": drug_split,
        "eval_split": args.eval_split,
        "metrics": metrics,
        "confusion_matrix": cm_dict,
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

    print("\n=== SAVED ARTIFACTS ===")
    print(f"  Predictions CSV            : {predictions_csv_path}")
    print(f"  Confusion Matrix CSV       : {cm_csv_path}")
    print(f"  Confusion Matrix PNG       : {cm_png_path}")
    print(f"  Per-Drug Metrics CSV       : {per_drug_csv_path}")
    print(f"  Drug-Wise Metrics PNG      : {drug_metrics_png_path}")
    print(f"  Per-Drug Confusion Mat PNG : {per_drug_cm_png_path}")
    print(f"  Full Results JSON          : {results_json_path}")


if __name__ == "__main__":
    main()

