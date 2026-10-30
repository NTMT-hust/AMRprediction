import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch_geometric.data import HeteroData

from SHINE.code.models import IsolateDrugSHINE
from dataset import CustomDataset
from sklearn.metrics import (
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
    """Keep, in each split, only pairs whose drug occurs in no other split.

    For holdout-sites this means train = drugs unique to DRIAMS-A, val = drugs
    unique to DRIAMS-C/D and test = drugs unique to DRIAMS-B, so the three
    splits have disjoint drug sets (cold-drug evaluation).
    """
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


def build_split_loaders(args, device):
    split_dir = Path(args.driams_embedding_dir) / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    dataset = CustomDataset(
        driams_path=split_dir,
        drugs_path=args.drug_embeddings,
        pairs_path=args.pairs,
        drug_table=args.drug_table,
    )

    split_indices = dataset.get_pair_split_indices()

    # Holdout-sites only: drug split on top of the site split.
    if args.split == "holdout-sites" and args.drug_split == "site-unique":
        split_indices, summary = apply_site_unique_drug_split(dataset, split_indices)
        for part, info in summary.items():
            print(
                f"[drug-split:{part}] drugs={info['num_drugs']} "
                f"isolates={info['num_isolates']:,} pairs={info['num_pairs']:,} "
                f"(before={info['num_pairs_before']:,}) "
                f"positive_fraction={info['positive_fraction']:.4f}\n"
                f"  drugs: {', '.join(info['drugs'])}",
                flush=True,
            )
        output_path = Path(args.output)
        split_path = output_path.with_name(output_path.stem + "_drug_split.json")
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(
            {
                "split": args.split,
                "drug_split": args.drug_split,
                "rule": "each split keeps only drugs that occur in no other split",
                "parts": summary,
            },
            indent=2,
        ))
        print(f"[drug-split] saved drug lists: {split_path}", flush=True)

    # Each split gets its own independent graph: only that split's isolates and
    # only that split's pairs as edges. Val/test are predicted on their own
    # graphs and never see train nodes or edges.
    data = dataset.data
    graphs, loaders = {}, {}
    for part in ("train", "val", "test"):
        graph, local_pairs, labels = dataset.build_split_graph(split_indices[part])
        graphs[part] = graph.to(device)
        loaders[part] = DataLoader(
            TensorDataset(local_pairs, labels),
            batch_size=args.batch_size,
            shuffle=(part == "train"),
        )
        print(
            f"[graph:{part}] isolates={graph['isolate'].num_nodes:,} "
            f"drugs={graph['drug'].num_nodes:,} "
            f"edges={graph['isolate', 'tested', 'drug'].edge_index.size(1):,}",
            flush=True,
        )
    return dataset, data, graphs, loaders


def train_epoch(model, data, loader, optimizer, device, alpha, gamma):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # Encode the graph once; accumulate decoder-batch gradients before stepping.
    h = model.encode(data.x_dict, data.edge_index_dict)
    total_items = len(loader.dataset)
    total_loss = 0.0

    for batch_num, (pair_batch, labels) in enumerate(loader):
        pair_batch = pair_batch.to(device)
        labels = labels.to(device=device, dtype=torch.float32)

        logits = model.decode(h, pair_batch).squeeze(-1)
        loss_sum = binary_focal_loss_with_logits(
            logits, labels, alpha=alpha, gamma=gamma, reduction="sum"
        )
        (loss_sum / total_items).backward(
            retain_graph=(batch_num < len(loader) - 1)
        )
        total_loss += loss_sum.detach().item()

    optimizer.step()
    return total_loss / total_items


@torch.no_grad()
def validate_epoch(model, data, loader, device, alpha, gamma):
    """Returns a dict of metrics. Positive class = label 1 (susceptible)."""
    model.eval()
    h = model.encode(data.x_dict, data.edge_index_dict)

    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    for pair_batch, labels in loader:
        pair_batch = pair_batch.to(device)
        labels = labels.to(device=device, dtype=torch.float32)

        logits = model.decode(h, pair_batch).squeeze(-1)
        total_loss += binary_focal_loss_with_logits(
            logits, labels, alpha=alpha, gamma=gamma, reduction="sum"
        ).item()
        probabilities = torch.sigmoid(logits)
        all_labels.append(labels.to(torch.long).cpu())
        all_preds.append((probabilities >= 0.5).to(torch.long).cpu())
        all_probs.append(probabilities.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    y_prob = torch.cat(all_probs).numpy()

    # AUROC is undefined when only one class is present in y_true.
    auroc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) > 1
        else float("nan")
    )
    return {
        "loss": total_loss / len(y_true),
        "accuracy": float((y_true == y_pred).mean()),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": auroc,
    }


def format_metrics(metrics, prefix=""):
    return " | ".join(f"{prefix}{k}={v:.4f}" for k, v in metrics.items())


def json_metrics(metrics):
    """Plain floats for JSON; NaN (e.g. undefined AUROC) becomes null."""
    return {k: (None if np.isnan(v) else float(v)) for k, v in metrics.items()}


class MetricsLogger:
    """Prints a line and mirrors it to <output stem>_metrics.txt; keeps a JSON copy."""

    def __init__(self, output_path, run_info):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.txt_path = output_path.with_name(output_path.stem + "_metrics.txt")
        self.json_path = output_path.with_name(output_path.stem + "_metrics.json")
        self.record = {"run": run_info, "epochs": [], "final": None}
        self.txt_path.write_text("", encoding="utf-8")

    def log(self, message):
        print(message, flush=True)
        with self.txt_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    def add_epoch(self, epoch, running_train_loss, metrics_by_part):
        self.record["epochs"].append({
            "epoch": epoch,
            "running_train_loss": float(running_train_loss),
            **{part: json_metrics(m) for part, m in metrics_by_part.items()},
        })
        self.save_json()

    def set_final(self, best_epoch, metrics_by_part):
        self.record["final"] = {
            "best_epoch": best_epoch,
            **{part: json_metrics(m) for part, m in metrics_by_part.items()},
        }
        self.save_json()

    def save_json(self):
        self.json_path.write_text(json.dumps(self.record, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=("a-only", "b-only", "holdout-sites", "random-all"),
        required=True,
        help="Must match the split strategy used for DRIAMS pretraining.",
    )
    parser.add_argument(
        "--driams-embedding-dir",
        default="driams_model/runs/driams_pretrain",
        help="Parent directory containing the strategy-specific pretraining folder.",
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
        default="site-unique",
        help="Drug-level split applied on top of the site split. Only used with "
        "--split holdout-sites (train/val/test keep only drugs unique to their "
        "own sites); ignored for other splits.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument(
        "--warmup-epochs", type=int, default=100,
        help="Ignore the first N epochs for best-model selection and early "
        "stopping; checkpoint tracking starts at epoch N+1.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--focal-gamma", type=float, default=2.0,
        help="Focusing parameter for binary focal loss (0 recovers alpha-balanced BCE).",
    )
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="runs/shine_isolate_drug.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.split not in {"a-only", "b-only", "holdout-sites", "random-all"}:
        raise ValueError(f"Unknown split strategy: {args.split}")
    if args.warmup_epochs < 0:
        raise ValueError("--warmup-epochs must be non-negative.")
    if args.epochs <= args.warmup_epochs:
        raise ValueError(
            f"--epochs ({args.epochs}) must be greater than --warmup-epochs "
            f"({args.warmup_epochs}) or no checkpoint can be saved."
        )

    dataset, data, graphs, loaders = build_split_loaders(args, device)

    train_labels = loaders["train"].dataset.tensors[1].float()
    positive_fraction = float(train_labels.mean().item())
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError("Focal loss needs both classes in the training split.")
    # With label 1 = susceptible and label 0 = resistant, this balances the
    # classes: alpha is the negative-class frequency, and 1-alpha the positive.
    focal_alpha = 1.0 - positive_fraction
    focal_gamma = args.focal_gamma
    if focal_gamma < 0:
        raise ValueError("--focal-gamma must be non-negative.")
    print(
        f"[loss] alpha-balanced focal loss: alpha_positive={focal_alpha:.4f}, "
        f"alpha_negative={1.0 - focal_alpha:.4f}, gamma={focal_gamma:.2f}",
        flush=True,
    )

    model = IsolateDrugSHINE(
        graphs["train"].metadata(),
        hidden_channels=args.hidden_channels,
        num_classes=1,
    ).to(device)
    train_step = lambda optimizer: train_epoch(
        model, graphs["train"], loaders["train"], optimizer, device,
        focal_alpha, focal_gamma,
    )
    # Each split is encoded and predicted on its own graph.
    evaluate = lambda split: validate_epoch(
        model, graphs[split], loaders[split], device, focal_alpha, focal_gamma
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    logger = MetricsLogger(args.output, {
        key: value for key, value in vars(args).items()
    } | {"focal_alpha_positive": focal_alpha, "focal_gamma": focal_gamma})
    print(f"[metrics] logging to {logger.txt_path} and {logger.json_path}", flush=True)

    best_val_f1 = float("-inf")
    best_val_loss = float("nan")
    best_state = None
    best_epoch = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        running_train_loss = train_step(optimizer)

        # Evaluate every split in eval mode so the metrics are comparable.
        train_metrics = evaluate("train")
        val_metrics = evaluate("val")
        test_epoch_metrics = evaluate("test")
        val_loss = val_metrics["loss"]
        val_f1 = val_metrics['f1']
        logger.log(
            f"epoch {epoch:03d} | running_train_loss={running_train_loss:.4f}\n"
            f"  train | {format_metrics(train_metrics)}\n"
            f"  val   | {format_metrics(val_metrics)}\n"
            f"  test  | {format_metrics(test_epoch_metrics)}"
        )
        logger.add_epoch(epoch, running_train_loss, {
            "train": train_metrics, "val": val_metrics, "test": test_epoch_metrics,
        })

        # Warm-up: the first --warmup-epochs epochs are neither checkpointed
        # nor counted toward early-stopping patience.
        if epoch <= args.warmup_epochs:
            continue

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                logger.log(
                    f"Early stopping; best validation f1={best_val_f1:.4f} "
                    f"(loss={best_val_loss:.4f}, epoch {best_epoch})"
                )
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    final_metrics = {part: evaluate(part) for part in ("train", "val", "test")}
    test_metrics = final_metrics["test"]
    logger.log(f"=== Final classification metrics (best-val checkpoint, epoch {best_epoch}) ===")
    for part, metrics in final_metrics.items():
        logger.log(f"{part:<5} | {format_metrics(metrics)}")
    logger.log(format_metrics(test_metrics, "test_"))
    logger.set_final(best_epoch, final_metrics)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "split": args.split,
            "best_val_loss": best_val_loss,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
            "warmup_epochs": args.warmup_epochs,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_metrics": test_metrics,
            "final_metrics": final_metrics,
            "hidden_channels": args.hidden_channels,
            "loss_function": "alpha_balanced_binary_focal_loss",
            "focal_alpha_positive": focal_alpha,
            "focal_alpha_negative": 1.0 - focal_alpha,
            "focal_gamma": focal_gamma,
        },
        output_path,
    )
    print(f"Saved checkpoint: {output_path}")


if __name__ == "__main__":
    main()
