from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset

from spectrum_model import DRIAMSResNetEncoder, barlow_twins_loss

EXPECTED_BINS = 6000
SITES = ("DRIAMS-A", "DRIAMS-B", "DRIAMS-C", "DRIAMS-D")


def load_site_spectra(path):
    """Load binned spectra and per-spectrum metadata from site_spectra_6000.npz."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Site spectra file not found: {path}")

    with np.load(path) as data:
        spectra = data["spectra"].astype(np.float32, copy=False)
        meta = pd.DataFrame(
            {
                "site": data["sites"],
                "year": data["years"],
                "code": data["sample_ids"],
                "species": data["species"],
            }
        )

    if spectra.ndim != 2 or spectra.shape[1] != EXPECTED_BINS:
        raise ValueError(
            f"Expected spectra of shape [N, {EXPECTED_BINS}] in {path}, got {spectra.shape}"
        )
    if len(spectra) != len(meta):
        raise ValueError(f"{len(spectra)} spectra but {len(meta)} metadata rows in {path}")
    if not np.isfinite(spectra).all():
        raise ValueError(f"Non-finite values in spectra: {path}")
    return spectra, meta


def _random_split(rows, seed, fractions=(0.8, 0.1, 0.1)):
    if len(rows) < 3:
        raise ValueError("At least three spectra are required for train/val/test.")

    permuted = np.random.default_rng(seed).permutation(rows)
    train_count = min(max(1, int(fractions[0] * len(rows))), len(rows) - 2)
    val_count = min(max(1, int(fractions[1] * len(rows))), len(rows) - train_count - 1)
    val_end = train_count + val_count
    return {
        "train": np.sort(permuted[:train_count]),
        "val": np.sort(permuted[train_count:val_end]),
        "test": np.sort(permuted[val_end:]),
    }


def make_splits(
    meta,
    mode,
    seed,
    train_years=(2015, 2016),
    val_years=(2017,),
    test_years=(2018,),
):
    """Return {train, val, test} -> row indices into the spectra array."""
    sites = meta["site"].astype(str).str.strip().to_numpy()
    years = meta["year"].astype(str).str.strip().to_numpy()

    def rows(*names):
        return np.flatnonzero(np.isin(sites, names))

    if mode == "a-only":
        selected = rows("DRIAMS-A")
        if not len(selected):
            raise ValueError("No DRIAMS-A spectra were found.")
        return _random_split(selected, seed)

    if mode == "b-only":
        selected = rows("DRIAMS-B")
        if not len(selected):
            raise ValueError("No DRIAMS-B spectra were found.")
        return _random_split(selected, seed)

    if mode == "holdout-sites":
        missing = [site for site in SITES if not len(rows(site))]
        if missing:
            raise ValueError(f"Site holdout requires data for all four sites; missing: {missing}")
        return {
            "train": rows("DRIAMS-A"),
            "val": rows("DRIAMS-C", "DRIAMS-D"),
            "test": rows("DRIAMS-B"),
        }

    if mode in ("year-split", "a-year-split"):
        site_mask = (
            (sites == "DRIAMS-A")
            if mode == "a-year-split"
            else np.ones(len(meta), dtype=bool)
        )
        train_y = [str(y).strip() for y in train_years]
        val_y = [str(y).strip() for y in val_years]
        test_y = [str(y).strip() for y in test_years]
        splits = {
            "train": np.flatnonzero(site_mask & np.isin(years, train_y)),
            "val": np.flatnonzero(site_mask & np.isin(years, val_y)),
            "test": np.flatnonzero(site_mask & np.isin(years, test_y)),
        }
        empty = [part for part, idx in splits.items() if len(idx) == 0]
        if empty:
            avail = sorted(set(years[site_mask]).tolist())
            raise ValueError(
                f"{mode} produced empty split(s) {empty}. "
                f"Available years: {avail}; requested train={train_y}, val={val_y}, test={test_y}."
            )
        return splits

    return _random_split(np.arange(len(meta)), seed)


class DRIAMSSpectra(Dataset):
    def __init__(self, spectra, meta):
        self.spectra = torch.from_numpy(spectra)
        self.meta = meta.reset_index(drop=True)

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, index: int):
        return self.spectra[index].unsqueeze(0)


def augment_pair(
    x: torch.Tensor, generator: torch.Generator | None = None, noise_level: float = 0.01
):
    # Scale noise relative to each spectrum's peak intensity.
    # Total-intensity normalized spectra have mean ~2e-4 and peaks ~8e-3;
    # a static sigma of 0.01 would swamp the entire biological signal.
    noise_std = noise_level * x.amax(dim=-1, keepdim=True).clamp_min(1e-6)

    def view():
        scale = 0.9 + 0.2 * torch.rand(
            (x.shape[0], 1, 1), device=x.device, generator=generator
        )
        noise = torch.randn(x.shape, device=x.device, generator=generator) * noise_std
        keep = torch.rand(x.shape, device=x.device, generator=generator) >= 0.02
        return (x * scale + noise).clamp_min(0) * keep

    return view(), view()


def make_loader(dataset, batch_size: int, shuffle: bool, device):
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        reserve_bytes = max(1_500_000_000, int(total_bytes * 0.35))
        cache_bytes = dataset.spectra.numel() * dataset.spectra.element_size()
        if cache_bytes <= max(0, free_bytes - reserve_bytes):
            dataset.spectra = dataset.spectra.to(device)
            print(f"Cached {len(dataset)} spectra on {device} ({cache_bytes / 1e9:.2f} GB).")
        else:
            print(f"Keeping {len(dataset)} spectra in system RAM ({cache_bytes / 1e9:.2f} GB).")
    else:
        print(f"Cached {len(dataset)} spectra in system RAM.")

    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda" and dataset.spectra.device.type == "cpu",
        drop_last=False,
    )


def run_epoch(
    model, loader, device, optimizer=None, seed: int = 0, scaler=None, noise_level: float = 0.01
):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_samples = 0
    generator = None
    if not training:
        generator = torch.Generator(device=device).manual_seed(seed)
    use_amp = device.type == "cuda"

    for spectra in loader:
        if spectra.shape[0] < 2:
            continue
        spectra = spectra.to(device, non_blocking=True)
        view_a, view_b = augment_pair(spectra, generator, noise_level=noise_level)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _, projections = model(torch.cat((view_a, view_b), dim=0))
                projection_a, projection_b = projections.chunk(2, dim=0)
            loss = barlow_twins_loss(projection_a.float(), projection_b.float())

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if scaler is not None and scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

        batch_count = spectra.shape[0]
        total_loss += loss.detach() * batch_count
        total_samples += batch_count

    if total_samples == 0:
        raise ValueError("No usable batches; each split needs at least two spectra.")
    return (total_loss / total_samples).item()


@torch.no_grad()
def encode_cached_spectra(model, dataset, batch_size: int, device):
    """Encode spectra in dataset order for label-based embedding metrics."""
    model.eval()
    embeddings = []
    spectra = dataset.spectra
    for start in range(0, len(dataset), batch_size):
        batch = spectra[start : start + batch_size].unsqueeze(1)
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            embedding = model.encode(batch)
        embeddings.append(embedding.float().cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def species_knn_metrics(train_species, train_embeddings, species, embeddings, leave_one_out=False):
    """Score species from embeddings with 1-NN; omit unlabeled spectra."""
    nan_metrics = {
        "accuracy": float("nan"),
        "balanced_accuracy": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
    }

    def clean(values):
        labels = np.char.strip(np.asarray(values, dtype=str))
        return labels, labels != ""

    train_labels, train_mask = clean(train_species)
    if train_mask.sum() < 2:
        return nan_metrics

    reference_embeddings = train_embeddings[train_mask]
    reference_labels = train_labels[train_mask]
    neighbor_count = 2 if leave_one_out else 1
    neighbors = NearestNeighbors(n_neighbors=neighbor_count, n_jobs=-1).fit(reference_embeddings)

    target_labels, target_mask = clean(species)
    if not target_mask.any():
        return nan_metrics

    target_embeddings = embeddings[target_mask]
    if leave_one_out:
        indices = neighbors.kneighbors(target_embeddings, return_distance=False)
        predictions = np.array([
            reference_labels[next(index for index in row if index != row_number)]
            for row_number, row in enumerate(indices)
        ])
    else:
        indices = neighbors.kneighbors(target_embeddings, return_distance=False)[:, 0]
        predictions = reference_labels[indices]

    truth = target_labels[target_mask]
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, average="macro", zero_division=0)),
        "recall": float(recall_score(truth, predictions, average="macro", zero_division=0)),
        "f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
    }


def save_embeddings(model, dataset, output_dir: Path, split: str, device, batch_size: int):
    vectors = encode_cached_spectra(model, dataset, batch_size, device)
    np.savez_compressed(output_dir / f"embeddings_{split}.npz", embeddings=vectors)
    dataset.meta.to_csv(output_dir / f"metadata_{split}.csv", index=False)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir) / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    spectra, meta = load_site_spectra(args.spectra)
    splits = make_splits(
        meta,
        args.split,
        args.seed,
        train_years=args.train_years,
        val_years=args.val_years,
        test_years=args.test_years,
    )

    split_summary = {
        name: {
            "spectra": len(rows),
            "sites": sorted(set(meta["site"].iloc[rows])),
            "years": sorted(int(year) for year in set(meta["year"].iloc[rows])),
        }
        for name, rows in splits.items()
    }
    (output_dir / "split.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(split_summary, indent=2))

    datasets = {
        name: DRIAMSSpectra(spectra[rows], meta.iloc[rows]) for name, rows in splits.items()
    }
    del spectra

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        print(f"Using CUDA device: {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print(f"Using device: {device}", flush=True)

    model = DRIAMSResNetEncoder(
        embedding_dim=args.embedding_dim,
        projection_dim=args.projection_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    eval_batch_size = args.eval_batch_size or args.batch_size
    train_loader = make_loader(datasets["train"], args.batch_size, True, device)
    val_loader = make_loader(datasets["val"], eval_batch_size, False, device)
    test_loader = make_loader(datasets["test"], eval_batch_size, False, device)

    train_species = datasets["train"].meta["species"].to_numpy()
    val_species = datasets["val"].meta["species"].to_numpy()
    test_species = datasets["test"].meta["species"].to_numpy()

    start_epoch = 1
    best_epoch = 0
    best_score = math.inf if args.select_metric == "loss" else -math.inf
    best_val_loss = math.inf
    best_state = None
    best_optimizer_state = None
    best_scaler_state = None
    epochs_without_improvement = 0
    full_resume = False

    if args.resume_from:
        resume_path = Path(args.resume_from).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        try:
            resume_checkpoint = torch.load(
                resume_path, map_location="cpu", weights_only=True
            )
        except TypeError:
            resume_checkpoint = torch.load(resume_path, map_location="cpu")
        model_state = resume_checkpoint.get("model_state_dict", resume_checkpoint)
        model.load_state_dict(model_state)
        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        scaler_state = resume_checkpoint.get("scaler_state_dict")
        full_resume = optimizer_state is not None and int(resume_checkpoint.get("epoch", 0)) > 0
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        if scaler_state is not None:
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        if full_resume:
            best_val_loss = float(resume_checkpoint.get("best_val_loss", math.inf))
            best_score = float(resume_checkpoint.get("best_score", best_val_loss))
            best_epoch = int(resume_checkpoint["epoch"])
            start_epoch = best_epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_optimizer_state = copy.deepcopy(optimizer_state)
            best_scaler_state = copy.deepcopy(scaler_state)
        else:
            print("Checkpoint has weights only; starting with a fresh optimizer.", flush=True)
        print(
            f"Loaded encoder from {resume_path}; starting at epoch {start_epoch}.",
            flush=True,
        )

    history_path = output_dir / "history.csv"
    append_history = bool(full_resume and history_path.exists())

    with history_path.open(
        "a" if append_history else "w", newline="", encoding="utf-8"
    ) as history_file:
        fieldnames = [
            "epoch", "train_loss", "val_loss", "test_loss",
            "train_accuracy", "train_balanced_accuracy", "train_precision", "train_recall", "train_f1",
            "val_accuracy", "val_balanced_accuracy", "val_precision", "val_recall", "val_f1",
            "test_accuracy", "test_balanced_accuracy", "test_precision", "test_recall", "test_f1",
        ]
        writer = csv.DictWriter(history_file, fieldnames=fieldnames)
        if not append_history:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            train_loss = run_epoch(
                model, train_loader, device, optimizer, args.seed + epoch, scaler,
                noise_level=args.noise_level,
            )
            val_loss = run_epoch(
                model, val_loader, device, seed=args.seed, noise_level=args.noise_level
            )
            test_epoch_loss = run_epoch(
                model, test_loader, device, seed=args.seed, noise_level=args.noise_level
            )

            train_embeddings = encode_cached_spectra(
                model, train_loader.dataset, eval_batch_size, device
            )
            val_embeddings = encode_cached_spectra(
                model, val_loader.dataset, eval_batch_size, device
            )
            test_embeddings = encode_cached_spectra(
                model, test_loader.dataset, eval_batch_size, device
            )

            train_species_metrics = species_knn_metrics(
                train_species,
                train_embeddings,
                train_species,
                train_embeddings,
                leave_one_out=True,
            )
            val_species_metrics = species_knn_metrics(
                train_species,
                train_embeddings,
                val_species,
                val_embeddings,
            )
            test_species_metrics = species_knn_metrics(
                train_species,
                train_embeddings,
                test_species,
                test_embeddings,
            )

            metrics = {
                **{f"train_{key}": value for key, value in train_species_metrics.items()},
                **{f"val_{key}": value for key, value in val_species_metrics.items()},
                **{f"test_{key}": value for key, value in test_species_metrics.items()},
            }
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "test_loss": test_epoch_loss,
                    **metrics,
                }
            )
            history_file.flush()

            print(
                f"epoch {epoch:03d}: train_loss={train_loss:.5f} "
                f"val_loss={val_loss:.5f} test_loss={test_epoch_loss:.5f}\n"
                f"  train species: acc={train_species_metrics['accuracy']:.4f} "
                f"bacc={train_species_metrics['balanced_accuracy']:.4f} "
                f"f1={train_species_metrics['f1']:.4f}\n"
                f"  val   species: acc={val_species_metrics['accuracy']:.4f} "
                f"bacc={val_species_metrics['balanced_accuracy']:.4f} "
                f"f1={val_species_metrics['f1']:.4f}\n"
                f"  test  species: acc={test_species_metrics['accuracy']:.4f} "
                f"bacc={test_species_metrics['balanced_accuracy']:.4f} "
                f"f1={test_species_metrics['f1']:.4f}",
                flush=True,
            )

            if args.select_metric == "loss":
                current_score = val_loss
                is_better = current_score < best_score
            else:
                current_score = val_species_metrics[args.select_metric]
                is_better = (not math.isnan(current_score)) and (current_score > best_score)

            if is_better:
                best_score = current_score
                best_val_loss = val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                best_epoch = epoch
                best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                best_scaler_state = copy.deepcopy(scaler.state_dict())
                epochs_without_improvement = 0
                print(
                    f"  * New best validation {args.select_metric}: {best_score:.4f} (epoch {epoch:03d})",
                    flush=True,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"Early stopping; best validation {args.select_metric}={best_score:.4f}")
                    break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": best_state,
            "optimizer_state_dict": best_optimizer_state,
            "scaler_state_dict": best_scaler_state,
            "epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "embedding_dim": args.embedding_dim,
            "projection_dim": args.projection_dim,
            "input_bins": EXPECTED_BINS,
            "select_metric": args.select_metric,
            "best_score": best_score,
            "best_val_loss": best_val_loss,
            "split": args.split,
            "seed": args.seed,
        },
        output_dir / "encoder.pt",
    )

    test_loss = run_epoch(
        model,
        test_loader,
        device,
        seed=args.seed,
        noise_level=args.noise_level,
    )
    print(f"Loaded best checkpoint (epoch {best_epoch}): best val {args.select_metric}={best_score:.4f}; test loss={test_loss:.5f}")

    for name, dataset in datasets.items():
        save_embeddings(model, dataset, output_dir, name, device, eval_batch_size)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-supervised Barlow Twins pretraining on DRIAMS spectra."
    )
    parser.add_argument(
        "--spectra",
        default="runs/site_spectra_6000.npz",
        help="Pre-binned spectra (spectra, sample_ids, species, sites, years) for DRIAMS-A through DRIAMS-D.",
    )
    parser.add_argument(
        "--split",
        choices=(
            "a-only",
            "b-only",
            "holdout-sites",
            "random-all",
            "year-split",
            "a-year-split",
        ),
        required=True,
        help="a-only/b-only: random split within one site; holdout-sites: train A, validate C+D, test B; "
        "random-all: random split across sites; year-split: temporal split by year across all sites; "
        "a-year-split: temporal split by year within DRIAMS-A.",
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
    parser.add_argument("--output-dir", default="runs/driams_pretrain")
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Continue Barlow Twins training from an encoder.pt checkpoint.",
    )
    parser.add_argument(
        "--select-metric",
        choices=("f1", "balanced_accuracy", "accuracy", "loss"),
        default="f1",
        help="Validation metric to select the best checkpoint (default: f1).",
    )
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.01,
        help="Augmentation noise std relative to each spectrum's peak intensity (default: 0.01 = 1%% of peak).",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=512,
        help="Uniform batch size for evaluation splits (Barlow loss & embedding extraction).",
    )
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--projection-dim", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Optional torch device, for example cpu or cuda.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
