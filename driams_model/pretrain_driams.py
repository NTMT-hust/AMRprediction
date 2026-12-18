from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.splits import get_fold_row_splits, load_or_create_driams_split_manifest

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset

from driams_model.spectrum_model import DRIAMSVAE, vae_loss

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


def preprocess_spectra(spectra, intensity_transform: str = "sqrt", normalization: str = "tic"):
    """Apply per-spectrum intensity transform and norm in-place before splitting."""
    if intensity_transform not in ("none", "sqrt", "log1p"):
        raise ValueError(f"Unsupported intensity transform: {intensity_transform}")
    if normalization not in ("none", "l2", "tic"):
        raise ValueError(f"Unsupported spectrum normalization: {normalization}")

    np.nan_to_num(spectra, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(spectra, 0.0, out=spectra)
    if intensity_transform == "sqrt":
        np.sqrt(spectra, out=spectra)
    elif intensity_transform == "log1p":
        np.log1p(spectra, out=spectra)

    if normalization == "tic":
        denominator = spectra.sum(axis=1, keepdims=True)
    elif normalization == "l2":
        denominator = np.sqrt(np.einsum("ij,ij->i", spectra, spectra, optimize=True))[:, None]
    else:
        return spectra
    np.divide(spectra, denominator, out=spectra, where=denominator > 0)
    return spectra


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
    k_folds: int = 5,
    fold: int = 0,
    pairs_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
):
    """Return ({train, val, test} -> row indices, manifest) using the unified isolate-level split."""
    manifest = load_or_create_driams_split_manifest(
        spectra_meta=meta,
        split_mode=mode,
        k_folds=k_folds,
        seed=seed,
        pairs_path=pairs_path,
        manifest_path=manifest_path,
    )
    return get_fold_row_splits(manifest, fold=fold), manifest


class DRIAMSSpectra(Dataset):
    def __init__(self, spectra, meta):
        self.spectra = torch.from_numpy(spectra)
        self.meta = meta.reset_index(drop=True)

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, index: int):
        return self.spectra[index].unsqueeze(0)


def _smooth_curve(batch: int, length: int, knots: int, device, generator):
    """Random smooth curve in [0, 1] of shape [batch, 1, length] (linear interpolation of random knots)."""
    coarse = torch.rand((batch, 1, knots), device=device, generator=generator)
    return F.interpolate(coarse, size=length, mode="linear", align_corners=True)


def augment_spectra(
    x: torch.Tensor,
    generator: torch.Generator | None = None,
    noise_level: float = 0.01,
    shift_bins: int = 2,
    peak_jitter: float = 0.1,
    baseline_level: float = 0.02,
    warp_level: float = 0.1,
):
    """Corrupt spectra for denoising VAE training.

    Augmentations relative to each preprocessed spectrum's peak:
      * m/z shift: per-spectrum integer shift of up to +/- `shift_bins` bins (calibration drift)
      * peak-height jitter: global scale in [1-peak_jitter, 1+peak_jitter]
      * intensity warp: smooth multiplicative curve 1 +/- `warp_level` (detector / matrix response)
      * baseline: smooth additive offset up to `baseline_level` * peak
      * Gaussian noise `noise_level` * peak and 2% peak dropout
    """
    batch, _, length = x.shape
    peak = x.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    noise_std = noise_level * peak
    positions = torch.arange(length, device=x.device)

    out = x
    if shift_bins > 0:
        shifts = torch.randint(
            -shift_bins, shift_bins + 1, (batch,), device=x.device, generator=generator
        )
        index = (positions[None, :] - shifts[:, None]).clamp(0, length - 1)
        out = torch.gather(out, 2, index[:, None, :])
    scale = 1.0 + peak_jitter * (
        2.0 * torch.rand((batch, 1, 1), device=x.device, generator=generator) - 1.0
    )
    out = out * scale
    if warp_level > 0:
        curve = _smooth_curve(batch, length, 8, x.device, generator)
        out = out * (1.0 + warp_level * (2.0 * curve - 1.0))
    if baseline_level > 0:
        level = baseline_level * torch.rand((batch, 1, 1), device=x.device, generator=generator)
        out = out + level * peak * _smooth_curve(batch, length, 6, x.device, generator)
    noise = torch.randn(x.shape, device=x.device, generator=generator) * noise_std
    keep = torch.rand(x.shape, device=x.device, generator=generator) >= 0.02
    return (out + noise).clamp_min(0) * keep


def make_loader(dataset, batch_size: int, shuffle: bool, device):
    if not len(dataset):
        raise ValueError("Each split needs at least one spectrum.")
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
    model, loader, device, optimizer=None, seed: int = 0, scaler=None, *,
    kl_weight: float, noise_level: float = 0.01, aug: dict | None = None,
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
        spectra = spectra.to(device, non_blocking=True)
        inputs = spectra
        if training:
            inputs = augment_spectra(spectra, noise_level=noise_level, **(aug or {}))

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                reconstruction, mean, log_variance = model(inputs, generator=generator)
            loss = vae_loss(
                reconstruction,
                spectra,
                mean,
                log_variance,
                kl_weight,
                input_scale=model.input_scale,
            )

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
        raise ValueError("Each split needs at least one spectrum.")
    return (total_loss / total_samples).item()


@torch.no_grad()
def encode_cached_spectra(model, dataset, batch_size: int, device):
    """Export posterior means in dataset order for metrics and downstream models."""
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


def species_knn_metrics(
    train_species, train_embeddings, species, embeddings, leave_one_out=False
):
    """Score all training-seen species from embeddings with 1-NN."""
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
    # Species absent from training cannot be predicted as a known class. Keep every
    # training-seen species, including rare ones, and omit only unseen target classes.
    keep = np.isin(truth, np.unique(reference_labels))
    if not keep.any():
        return nan_metrics
    truth, predictions = truth[keep], predictions[keep]
    labels = np.unique(truth)
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(
            recall_score(truth, predictions, labels=labels, average="macro", zero_division=0)
        ),
        "precision": float(
            precision_score(truth, predictions, labels=labels, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(truth, predictions, labels=labels, average="weighted", zero_division=0)
        ),
        "f1": float(
            f1_score(truth, predictions, labels=labels, average="weighted", zero_division=0)
        ),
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

    spectra, meta = load_site_spectra(args.spectra)
    preprocess_spectra(
        spectra,
        intensity_transform=args.intensity_transform,
        normalization=args.normalization,
    )
    print(
        f"Spectrum preprocessing: transform={args.intensity_transform}, "
        f"normalization={args.normalization}",
        flush=True,
    )
    splits, manifest = make_splits(
        meta,
        args.split,
        args.seed,
        k_folds=args.k_folds,
        fold=args.fold,
        pairs_path=args.pairs,
        manifest_path=args.split_manifest,
    )
    meta = meta.copy()
    meta["val_fold"] = np.asarray(manifest["val_fold_per_row"], dtype=np.int64)

    split_summary = {
        name: {
            "spectra": len(rows),
            "sites": sorted(set(meta["site"].iloc[rows])),
            "years": sorted(int(year) for year in set(meta["year"].iloc[rows])),
        }
        for name, rows in splits.items()
    }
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

    input_scale = float(EXPECTED_BINS if args.normalization == "tic" else math.sqrt(EXPECTED_BINS))
    model = DRIAMSVAE(
        input_bins=EXPECTED_BINS,
        embedding_dim=args.embedding_dim,
        input_scale=input_scale,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    aug = {
        "shift_bins": args.shift_bins,
        "peak_jitter": args.peak_jitter,
        "baseline_level": args.baseline_level,
        "warp_level": args.warp_level,
    }
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    eval_batch_size = args.eval_batch_size or args.batch_size
    train_loader = make_loader(datasets["train"], args.batch_size, True, device)
    val_loader = make_loader(datasets["val"], eval_batch_size, False, device)
    test_loader = make_loader(datasets["test"], eval_batch_size, False, device)

    train_species = datasets["train"].meta["species"].to_numpy()
    _clean_train = np.char.strip(np.asarray(train_species, dtype=str))
    _counts = pd.Series(_clean_train[_clean_train != ""]).value_counts()
    training_species = _counts.index.to_numpy()
    print(
        f"Species metrics use all {len(training_species)} training species "
        f"(100% of labelled train spectra); weighted F1. Unseen validation/test species are excluded.",
        flush=True,
    )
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
        if "projector.0.weight" in model_state:
            raise ValueError("This checkpoint uses Barlow Twins. Start VAE training without --resume-from.")
        saved_transform = resume_checkpoint.get("intensity_transform", "none")
        saved_normalization = resume_checkpoint.get("normalization", "none")
        if (saved_transform, saved_normalization) != (args.intensity_transform, args.normalization):
            raise ValueError(
                "Checkpoint spectrum preprocessing does not match this run "
                f"(checkpoint={saved_transform}/{saved_normalization}, "
                f"requested={args.intensity_transform}/{args.normalization}). "
                "Start a fresh run or use matching preprocessing options."
            )
        model.load_state_dict(model_state)
        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        scaler_state = resume_checkpoint.get("scaler_state_dict")
        full_resume = optimizer_state is not None and int(resume_checkpoint.get("epoch", 0)) > 0
        if full_resume and resume_checkpoint.get("kl_weight", args.kl_weight) != args.kl_weight:
            raise ValueError("Use the checkpoint's --kl-weight when resuming VAE training.")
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
            f"Loaded VAE from {resume_path}; starting at epoch {start_epoch}.",
            flush=True,
        )

    # Linear warmup followed by cosine decay to --min-lr (per-epoch schedule).
    for group in optimizer.param_groups:
        group["lr"] = args.learning_rate
    warmup = max(0, args.warmup_epochs)
    lr_floor = args.min_lr / args.learning_rate

    def lr_lambda(epochs_done: int) -> float:
        if args.lr_schedule == "none":
            return 1.0
        if warmup and epochs_done < warmup:
            return (epochs_done + 1) / warmup
        progress = (epochs_done - warmup) / max(1, args.epochs - warmup)
        return lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if full_resume:
        scheduler.last_epoch = start_epoch - 1
        optimizer.param_groups[0]["lr"] = args.learning_rate * lr_lambda(scheduler.last_epoch)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_dir / "split.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    history_path = output_dir / "history.csv"
    append_history = bool(full_resume and history_path.exists())

    with history_path.open(
        "a" if append_history else "w", newline="", encoding="utf-8"
    ) as history_file:
        fieldnames = [
            "epoch", "lr", "train_loss", "val_loss", "test_loss",
            "train_accuracy", "train_balanced_accuracy", "train_precision", "train_recall", "train_f1",
            "val_accuracy", "val_balanced_accuracy", "val_precision", "val_recall", "val_f1",
            "test_accuracy", "test_balanced_accuracy", "test_precision", "test_recall", "test_f1",
        ]
        writer = csv.DictWriter(history_file, fieldnames=fieldnames)
        if not append_history:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss = run_epoch(
                model, train_loader, device, optimizer=optimizer, scaler=scaler,
                kl_weight=args.kl_weight, noise_level=args.noise_level, aug=aug,
            )
            scheduler.step()
            val_loss = run_epoch(
                model, val_loader, device, seed=args.seed, kl_weight=args.kl_weight,
            )
            test_epoch_loss = run_epoch(
                model, test_loader, device, seed=args.seed, kl_weight=args.kl_weight,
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
                    "lr": current_lr,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "test_loss": test_epoch_loss,
                    **metrics,
                }
            )
            history_file.flush()

            print(
                f"epoch {epoch:03d}: lr={current_lr:.2e} train_loss={train_loss:.5f} "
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
            "model_type": "vae",
            "kl_weight": args.kl_weight,
            "input_bins": EXPECTED_BINS,
            "input_scale": input_scale,
            "intensity_transform": args.intensity_transform,
            "normalization": args.normalization,
            "augmentation": {
                "noise_level": args.noise_level,
                "shift_bins": args.shift_bins,
                "peak_jitter": args.peak_jitter,
                "baseline_level": args.baseline_level,
                "warp_level": args.warp_level,
                "dropout_probability": 0.02,
            },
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
        kl_weight=args.kl_weight,
    )
    print(f"Loaded best checkpoint (epoch {best_epoch}): best val {args.select_metric}={best_score:.4f}; test loss={test_loss:.5f}")

    for name, dataset in datasets.items():
        save_embeddings(model, dataset, output_dir, name, device, eval_batch_size)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Denoising variational autoencoder pretraining on DRIAMS spectra."
    )
    parser.add_argument(
        "--spectra",
        default=str(ROOT_DIR / "driams_model" / "runs" / "site_spectra_6000.npz"),
        help="Pre-binned spectra (spectra, sample_ids, species, sites, years) for DRIAMS-A through DRIAMS-D.",
    )
    parser.add_argument(
        "--split",
        choices=("a-only", "b-only", "holdout-sites", "random-all"),
        required=True,
        help="Unified isolate-level split mode (holdout-sites: train/val on DRIAMS-A via K-fold CV, test on DRIAMS-B/C/D).",
    )
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Optional path to pre-computed DRIAMS split manifest JSON from data/splits.py.",
    )
    parser.add_argument(
        "--pairs",
        default=str(ROOT_DIR / "data" / "all_pairs.csv"),
        help="Path to all_pairs.csv used when creating the stratified isolate split manifest.",
    )
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "driams_model" / "runs" / "driams_vae"))
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Continue VAE training from a VAE encoder.pt checkpoint.",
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
    parser.add_argument(
        "--intensity-transform",
        choices=("sqrt", "log1p", "none"),
        default="sqrt",
        help="Per-spectrum transform before normalization (default: sqrt).",
    )
    parser.add_argument(
        "--normalization",
        choices=("tic", "l2", "none"),
        default="tic",
        help="Per-spectrum normalization after intensity transform (default: TIC).",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=512,
        help="Batch size for VAE evaluation and embedding extraction.",
    )
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--kl-weight", type=float, default=1.0, help="Weight of the mean latent KL penalty.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW decoupled weight decay.")
    parser.add_argument(
        "--lr-schedule", choices=("cosine", "none"), default="cosine",
        help="Linear warmup then cosine decay to --min-lr (default) or constant LR.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=5, help="LR warmup epochs.")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Final cosine LR.")
    parser.add_argument("--shift-bins", type=int, default=2, help="Max absolute m/z shift (bins) during training augmentation.")
    parser.add_argument("--peak-jitter", type=float, default=0.1, help="Relative per-spectrum peak-height jitter (0.1 = +/-10%%).")
    parser.add_argument("--baseline-level", type=float, default=0.02, help="Max baseline offset as a fraction of peak.")
    parser.add_argument("--warp-level", type=float, default=0.1, help="Smooth intensity-warp amplitude.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Optional torch device, for example cpu or cuda.")
    args = parser.parse_args()
    if not math.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error("--kl-weight must be finite and nonnegative.")
    if args.shift_bins < 0:
        parser.error("--shift-bins must be nonnegative.")
    if not math.isfinite(args.peak_jitter) or not 0.0 <= args.peak_jitter < 1.0:
        parser.error("--peak-jitter must be finite and in [0, 1).")
    if not math.isfinite(args.noise_level) or args.noise_level < 0:
        parser.error("--noise-level must be finite and nonnegative.")
    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
