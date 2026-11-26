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

from SHINE.code.models import IsolateDrugSHINE, EDGE_UNKNOWN
from dataset import CustomDataset, graph_edge_states
from sklearn.metrics import (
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


SPLIT_CHOICES = (
    "a-only",
    "b-only",
    "holdout-sites",
    "random-all",
    "year-split",
    "a-year-split",
)


def resolve_embedding_split_dir(embedding_root, split):
    """Resolve the DRIAMS embedding directory for `split`, falling back to an
    all-site pretraining directory when year-split / a-year-split has not been
    separately pretrained."""
    root = Path(embedding_root)
    split_dir = root / split
    if split_dir.exists():
        return split_dir
    if split in ("year-split", "a-year-split"):
        fallbacks = (
            ("a-only", "holdout-sites", "random-all")
            if split == "a-year-split"
            else ("holdout-sites", "random-all")
        )
        for fb in fallbacks:
            candidate = root / fb
            if candidate.exists():
                print(
                    f"[embeddings] {split_dir} not found; using isolate embeddings from "
                    f"{candidate} and partitioning by year metadata.",
                    flush=True,
                )
                return candidate
    raise FileNotFoundError(f"Split directory not found: {split_dir}")


def build_split_loaders(args, device):
    split_dir = resolve_embedding_split_dir(args.driams_embedding_dir, args.split)

    dataset = CustomDataset(
        driams_path=split_dir,
        drugs_path=args.drug_embeddings,
        pairs_path=args.pairs,
        drug_table=args.drug_table,
    )

    split_indices = dataset.get_pair_split_indices(
        split_mode=args.split,
        train_years=args.train_years,
        val_years=args.val_years,
        test_years=args.test_years,
    )

    if args.split in ("year-split", "a-year-split"):
        year_map = {
            "train": args.train_years,
            "val": args.val_years,
            "test": args.test_years,
        }
        for part in ("train", "val", "test"):
            idx = split_indices[part]
            iso_idx = np.unique(dataset.pair_index[idx, 0].numpy())
            pos_frac = (
                float(dataset.labels[idx].float().mean().item())
                if len(idx)
                else float("nan")
            )
            print(
                f"[{args.split}:{part}] years={year_map[part]} "
                f"isolates={len(iso_idx):,} pairs={len(idx):,} "
                f"positive_fraction={pos_frac:.4f}",
                flush=True,
            )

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

    # Train graph: only train isolates/edges. Val/test graphs:
    #   --eval-graph separate:     only that split's isolates and edges.
    #   --eval-graph transductive: that split's isolates/edges plus all train
    #                              isolates/edges (R/S visible).
    # --eval-hidden-edges decides what happens to the val/test edges: kept
    # with state UNKNOWN, or removed so val/test isolates have no link to
    # the trained network (their R/S results are never used).
    # The train graph shows all R/S labels with --label-mask-mode none, so
    # the "train" metrics are computed the same way the model is trained.
    data = dataset.data
    graphs, loaders = {}, {}
    for part in ("train", "val", "test"):
        context = (
            split_indices["train"]
            if part != "train" and args.eval_graph == "transductive"
            else None
        )
        if part == "train":
            target_edges = (
                "visible"
                if args.edge_labels and (
                    args.label_mask_mode == "none"
                    or args.eval_hidden_edges == "remove"
                )
                else "unknown"
            )
        else:
            target_edges = args.eval_hidden_edges
        graph, local_pairs, labels = dataset.build_split_graph(
            split_indices[part], context_indices=context,
            target_edges=target_edges,
        )
        graphs[part] = graph.to(device)
        loaders[part] = DataLoader(
            TensorDataset(local_pairs, labels),
            batch_size=args.batch_size,
            shuffle=(part == "train"),
        )
        print(
            f"[graph:{part}] isolates={graph['isolate'].num_nodes:,} "
            f"drugs={graph['drug'].num_nodes:,} "
            f"edges={graph['isolate', 'tested', 'drug'].edge_index.size(1):,} "
            f"(target={graph.num_target_edges:,} [{graph.target_edges}], "
            f"context/visible={graph.num_context_edges:,})",
            flush=True,
        )
    return dataset, data, graphs, loaders


def sample_edge_label_states(labels, mask_ratio, isolate_idx=None):
    """R/S edge states for the train graph with a random subset hidden.

    Returns (edge_state, hidden): edge_state[i] is the label (0=R, 1=S) of
    edge i, or EDGE_UNKNOWN if hidden[i]. Only hidden edges may be used as
    supervision targets, otherwise the model just reads its own label.

    isolate_idx=None hides individual edges. Otherwise a `mask_ratio`
    fraction of isolates is hidden with *all* their edges, which mimics
    predicting new val/test isolates that have no known R/S results.
    """
    if isolate_idx is None:
        hidden = torch.rand(labels.numel()) < mask_ratio
    else:
        hidden_isolates = torch.rand(int(isolate_idx.max()) + 1) < mask_ratio
        hidden = hidden_isolates[isolate_idx]
    if not hidden.any():
        hidden[torch.randint(labels.numel(), (1,))] = True
    edge_state = labels.clone()
    edge_state[hidden] = EDGE_UNKNOWN
    return edge_state, hidden


def edge_label_rounds(labels, isolate_idx, mode, mask_ratio, folds):
    """Yield (edge_state, supervised_idx) rounds for one training epoch.

    Each round is one graph encoding: edges in `supervised_idx` are the
    prediction targets; edge_state holds 0=R / 1=S for edges whose label is
    shown in message passing and EDGE_UNKNOWN for hidden ones.

    none:   every train edge shows its R/S label and every pair is predicted
            (one round). The target's own label is in the graph -> leakage.
    kfold:  edges are split into `folds` random folds; in round k fold k is
            hidden and predicted while all other edges show R/S. Every pair
            is predicted once per epoch, never with its own label visible.
    edge / isolate: one round, a random `mask_ratio` share of edges (or of
            isolates with all their edges) hidden and predicted.
    """
    n = labels.numel()
    if mode == "none":
        yield labels.clone(), torch.arange(n)
    elif mode == "kfold":
        for fold in torch.randperm(n).chunk(folds):
            edge_state = labels.clone()
            edge_state[fold] = EDGE_UNKNOWN
            yield edge_state, fold
    else:
        edge_state, hidden = sample_edge_label_states(
            labels, mask_ratio,
            isolate_idx=isolate_idx if mode == "isolate" else None,
        )
        yield edge_state, hidden.nonzero(as_tuple=True)[0]


def train_epoch(model, data, loader, optimizer, device, alpha, gamma,
                label_mask_ratio=0.5, label_mask_mode="edge", label_folds=5,
                hidden_edges="remove"):
    """Dynamically split train edges into message-passing edges and supervision
    edges each epoch according to `label_mask_mode` (see edge_label_rounds).

    For each round:
      - `supervised` edges are the prediction targets for the decoder.
      - The remaining edges (`msg_mask`) act as the message-passing edges.
      - If `hidden_edges == "remove"` (and mode != "none"), supervision edges
        are removed from `edge_index_dict` during `model.encode()`.
      - If `hidden_edges == "unknown"`, supervision edges remain in
        `edge_index_dict` with state EDGE_UNKNOWN.
    Gradients of all rounds are accumulated and the optimizer steps once per epoch.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # Graph edges are stored in the same order as the loader's pairs
    # (see CustomDataset.build_split_graph), so edge i <-> pair i.
    all_pairs, all_labels = loader.dataset.tensors
    if label_mask_Ratio_disabled := (label_mask_mode == "none" or label_mask_ratio is None):
        rounds = [(all_labels.clone(), torch.arange(all_labels.numel()))]
    else:
        rounds = list(edge_label_rounds(
            all_labels, all_pairs[:, 0], label_mask_mode,
            label_mask_ratio, label_folds,
        ))
    total_items = sum(supervised.numel() for _, supervised in rounds)
    total_loss = 0.0

    for edge_state, supervised in rounds:
        if not label_mask_Ratio_disabled and hidden_edges == "remove":
            msg_mask = torch.ones(all_labels.numel(), dtype=torch.bool, device=device)
            msg_mask[supervised.to(device)] = False
            edge_index_dict = {
                et: edge_index[:, msg_mask]
                for et, edge_index in data.edge_index_dict.items()
            }
            if model.use_edge_labels:
                msg_state = edge_state.to(device)[msg_mask]
                edge_state_dict = {et: msg_state for et in data.edge_index_dict}
            else:
                edge_state_dict = None
        else:
            edge_index_dict = data.edge_index_dict
            if model.use_edge_labels:
                edge_state = edge_state.to(device)
                edge_state_dict = {et: edge_state for et in data.edge_index_dict}
            else:
                edge_state_dict = None

        # Encode once per round using message-passing edges; decode supervision batches.
        h = model.encode(data.x_dict, edge_index_dict, edge_state_dict)
        supervised = supervised[torch.randperm(supervised.numel())]
        batches = supervised.split(loader.batch_size)

        for batch_num, batch_idx in enumerate(batches):
            pair_batch = all_pairs[batch_idx].to(device)
            labels = all_labels[batch_idx].to(device=device, dtype=torch.float32)

            logits = model.decode(h, pair_batch).squeeze(-1)
            loss_sum = binary_focal_loss_with_logits(
                logits, labels, alpha=alpha, gamma=gamma, reduction="sum"
            )
            (loss_sum / total_items).backward(
                retain_graph=(batch_num < len(batches) - 1)
            )
            total_loss += loss_sum.detach().item()

    optimizer.step()
    return total_loss / total_items


@torch.no_grad()
def validate_epoch(model, data, loader, device, alpha, gamma):
    """Returns a dict of metrics. Positive class = label 1 (susceptible)."""
    model.eval()
    # Edge states come from build_split_graph: the evaluated (target) edges
    # are always UNKNOWN; only context (train) edges show their R/S label.
    h = model.encode(data.x_dict, data.edge_index_dict, graph_edge_states(data))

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

    tn, fp, fn, tp = (
        int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    # VME: true Resistant (0) predicted as Susceptible (1) -> FP / (TN + FP)
    # ME:  true Susceptible (1) predicted as Resistant (0) -> FN / (TP + FN)
    vme = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    me = fn / (tp + fn) if (tp + fn) > 0 else 0.0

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
        "vme": float(vme),
        "me": float(me),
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
        choices=SPLIT_CHOICES,
        required=True,
        help="Split strategy: a-only, b-only, holdout-sites, random-all, "
        "year-split (temporal split across all sites), or a-year-split "
        "(temporal split within DRIAMS-A).",
    )
    parser.add_argument(
        "--train-years",
        type=int,
        nargs="+",
        default=[2015, 2016],
        help="Years assigned to train for year-split / a-year-split (default: 2015 2016).",
    )
    parser.add_argument(
        "--val-years",
        type=int,
        nargs="+",
        default=[2017],
        help="Years assigned to validation for year-split / a-year-split (default: 2017).",
    )
    parser.add_argument(
        "--test-years",
        type=int,
        nargs="+",
        default=[2018],
        help="Years assigned to test for year-split / a-year-split (default: 2018).",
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
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=120)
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
    parser.add_argument(
        "--edge-labels", action="store_true",
        help="Add the R/S label as a feature of the isolate-drug edges of the "
        "train graph. Labels are always hidden (UNKNOWN) at evaluation.",
    )
    parser.add_argument(
        "--label-mask-ratio", type=float, default=0.5,
        help="Fraction of train edges held out as supervision targets each "
        "epoch (with --label-mask-mode edge or isolate); the remaining "
        "(1 - ratio) edges are used for message passing.",
    )
    parser.add_argument(
        "--label-mask-mode", choices=("none", "kfold", "edge", "isolate"),
        default="edge",
        help="How train edges are split into message-passing edges and "
        "supervision edges each epoch. "
        "edge/isolate: hold out a random --label-mask-ratio share of edges "
        "(or isolates with all their edges) as supervision targets and use "
        "the rest for message passing. "
        "kfold: split train edges into --label-folds folds; in each round "
        "one fold is supervised and the remaining (K-1) folds are used for "
        "message passing. "
        "none: all train edges stay in message passing and all are supervised.",
    )
    parser.add_argument(
        "--label-folds", type=int, default=5,
        help="With --label-mask-mode kfold: number of folds (= graph "
        "encodings per epoch). Each round shows (K-1)/K of the train labels.",
    )
    parser.add_argument(
        "--eval-hidden-edges", choices=("remove", "unknown"), default="remove",
        help="How val/test (target) edges appear in their evaluation graph. "
        "remove: dropped, so val/test isolates are not connected to the "
        "trained network. unknown: kept with edge state UNKNOWN (note: with "
        "--label-mask-mode none the UNKNOWN state is never seen in training).",
    )
    parser.add_argument(
        "--eval-graph", choices=("transductive", "separate"),
        default="transductive",
        help="transductive: predict val/test on the train graph extended with "
        "the val/test isolates and edges (val/test R/S hidden, train R/S "
        "visible). separate: val/test use their own standalone graphs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="runs/shine_isolate_drug.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.split not in SPLIT_CHOICES:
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

    if args.label_mask_mode in ("edge", "isolate") and not 0.0 < args.label_mask_ratio <= 1.0:
        raise ValueError("--label-mask-ratio must be in (0, 1].")
    if args.label_mask_mode == "kfold" and args.label_folds < 2:
        raise ValueError("--label-folds must be >= 2.")
    if args.edge_labels and args.label_mask_mode == "none":
        print(
            "[warning] --label-mask-mode none: each train pair's own R/S label "
            "is visible in message passing while it is predicted (leakage); "
            "val/test labels are hidden, so train metrics will be optimistic.",
            flush=True,
        )
    model = IsolateDrugSHINE(
        graphs["train"].metadata(),
        hidden_channels=args.hidden_channels,
        num_classes=1,
        use_edge_labels=args.edge_labels,
    ).to(device)
    train_step = lambda optimizer: train_epoch(
        model, graphs["train"], loaders["train"], optimizer, device,
        focal_alpha, focal_gamma,
        label_mask_ratio=args.label_mask_ratio,
        label_mask_mode=args.label_mask_mode,
        label_folds=args.label_folds,
        hidden_edges=args.eval_hidden_edges,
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
            "train_years": args.train_years,
            "val_years": args.val_years,
            "test_years": args.test_years,
            "best_val_loss": best_val_loss,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
            "warmup_epochs": args.warmup_epochs,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_metrics": test_metrics,
            "final_metrics": final_metrics,
            "hidden_channels": args.hidden_channels,
            "use_edge_labels": args.edge_labels,
            "label_mask_ratio": args.label_mask_ratio,
            "label_mask_mode": args.label_mask_mode,
            "label_folds": args.label_folds,
            "eval_graph": args.eval_graph,
            "eval_hidden_edges": args.eval_hidden_edges,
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
