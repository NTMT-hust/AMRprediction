"""Measure DRIAMS latent embedding robustness to repeated spectrum perturbations.

For each spectrum, encode the clean input and several augmented views with the
trained VAE. Embedding signal power is the clean latent RMS; noise power is the
RMS change caused by the configured augmentations. This is an embedding
robustness SNR, not an instrument-calibrated SNR.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from driams_model.analyze_snr import stream_spectrum_chunks
from driams_model.pretrain_driams import augment_spectra, preprocess_spectra
from driams_model.spectrum_model import DRIAMSVAE

DEFAULT_SPECTRA = ROOT / "driams_model" / "runs" / "site_spectra_6000.npz"
DEFAULT_SPLITS_DIR = ROOT / "driams_model" / "runs" / "driams_vae" / "holdout-sites"
DEFAULT_OUTPUT_DIR = ROOT / "driams_model" / "runs" / "embedding_snr"


def _key(site: str, year: str, sample_id: str) -> tuple[str, str, str]:
    return site.strip(), str(year).strip(), sample_id.strip()


def load_split_rows(splits_dir: Path, max_spectra: int) -> tuple[dict, dict]:
    assignments = {}
    metadata = {}
    for split in ("train", "val", "test"):
        csv_path = splits_dir / f"metadata_{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split metadata: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"site", "year", "code", "species"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{csv_path} needs columns {sorted(required)}")
            for local_idx, row in enumerate(reader):
                if max_spectra and local_idx >= max_spectra:
                    break
                key = _key(row["site"], row["year"], row["code"])
                if key in assignments:
                    raise ValueError(f"Duplicate spectrum metadata key: {key}")
                assignments[key] = (split, local_idx)
                metadata[(split, local_idx)] = {
                    "site": row["site"].strip(),
                    "year": row["year"].strip(),
                    "sample_id": row["code"].strip(),
                    "species": row["species"].strip(),
                }
    return assignments, metadata


def summarize(values: list[float]) -> dict:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return {"n_valid": 0, "mean_db": None, "median_db": None, "p10_db": None, "p90_db": None}
    return {
        "n_valid": int(len(valid)),
        "mean_db": float(valid.mean()),
        "median_db": float(np.median(valid)),
        "p10_db": float(np.quantile(valid, 0.10)),
        "p90_db": float(np.quantile(valid, 0.90)),
    }


@torch.inference_mode()
def analyze(args) -> tuple[Path, Path]:
    assignments, metadata = load_split_rows(args.splits_dir, args.max_spectra)
    if not assignments:
        raise ValueError(f"No spectra found in split metadata under {args.splits_dir}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    embedding_dim = int(checkpoint.get("embedding_dim", 512))
    intensity_transform = checkpoint.get("intensity_transform", "none")
    normalization = checkpoint.get("normalization", "none")
    input_scale = float(checkpoint.get("input_scale", 6000))
    model = DRIAMSVAE(
        input_bins=6000,
        embedding_dim=embedding_dim,
        input_scale=input_scale,
    ).to(device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()

    saved_aug = checkpoint.get("augmentation", {})
    args.noise_level = args.noise_level if args.noise_level is not None else saved_aug.get("noise_level", 0.01)
    args.shift_bins = args.shift_bins if args.shift_bins is not None else saved_aug.get("shift_bins", 8)
    args.peak_jitter = args.peak_jitter if args.peak_jitter is not None else saved_aug.get("peak_jitter", 0.1)
    args.baseline_level = args.baseline_level if args.baseline_level is not None else saved_aug.get("baseline_level", 0.02)
    args.warp_level = args.warp_level if args.warp_level is not None else saved_aug.get("warp_level", 0.1)

    with np.load(args.spectra, allow_pickle=False) as archive:
        sample_ids = archive["sample_ids"].astype(str)
        sites = archive["sites"].astype(str)
        years = archive["years"].astype(str)
    if not (len(sample_ids) == len(sites) == len(years)):
        raise ValueError("Raw spectra metadata arrays have inconsistent lengths")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_spectrum_path = args.output_dir / "embedding_snr_per_spectrum.csv"
    summary_path = args.output_dir / "embedding_snr_summary.csv"
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    grouped_counts: dict[tuple[str, str], int] = defaultdict(int)
    processed = set()
    fields = [
        "split", "split_row", "raw_row", "sample_id", "site", "year", "species",
        "signal_rms", "perturbation_noise_rms", "embedding_snr_linear", "embedding_snr_db",
    ]
    generator = torch.Generator(device=device).manual_seed(args.seed)
    augment_config = {
        "noise_level": args.noise_level,
        "shift_bins": args.shift_bins,
        "peak_jitter": args.peak_jitter,
        "baseline_level": args.baseline_level,
        "warp_level": args.warp_level,
    }

    with per_spectrum_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for raw_start, spectra_chunk in stream_spectrum_chunks(args.spectra, args.chunk_rows):
            selected = []
            for offset in range(len(spectra_chunk)):
                raw_idx = raw_start + offset
                key = _key(sites[raw_idx], years[raw_idx], sample_ids[raw_idx])
                assignment = assignments.get(key)
                if assignment is not None and assignment not in processed:
                    selected.append((offset, raw_idx, assignment))
            if not selected:
                if len(processed) == len(assignments):
                    break
                continue

            for batch_start in range(0, len(selected), args.batch_size):
                batch_rows = selected[batch_start : batch_start + args.batch_size]
                x_np = np.stack([spectra_chunk[offset] for offset, _, _ in batch_rows])
                preprocess_spectra(
                    x_np,
                    intensity_transform=intensity_transform,
                    normalization=normalization,
                )
                x = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(1)
                clean_embedding = model.encode(x).float()
                squared_change = torch.zeros_like(clean_embedding)
                for _ in range(args.repeats):
                    augmented = augment_spectra(x, generator=generator, **augment_config)
                    view_embedding = model.encode(augmented).float()
                    squared_change += (view_embedding - clean_embedding).square()

                signal_rms = clean_embedding.square().mean(dim=1).sqrt()
                noise_rms = (squared_change / (args.repeats * embedding_dim)).sum(dim=1).sqrt()
                snr_linear = signal_rms / noise_rms.clamp_min(torch.finfo(torch.float32).tiny)
                snr_db = 20.0 * torch.log10(snr_linear.clamp_min(torch.finfo(torch.float32).tiny))
                result = zip(
                    signal_rms.cpu().tolist(), noise_rms.cpu().tolist(),
                    snr_linear.cpu().tolist(), snr_db.cpu().tolist(),
                )
                for (_, raw_idx, assignment), values in zip(batch_rows, result):
                    split, local_idx = assignment
                    info = metadata[(split, local_idx)]
                    signal, noise, ratio, db = values
                    keys = [("overall", "all"), ("split", split), ("site", info["site"] or "unlabeled"), ("species", info["species"] or "unlabeled")]
                    for group_key in keys:
                        grouped_counts[group_key] += 1
                        if math.isfinite(db):
                            grouped[group_key].append(db)
                    writer.writerow({
                        "split": split,
                        "split_row": local_idx,
                        "raw_row": raw_idx,
                        "sample_id": info["sample_id"],
                        "site": info["site"],
                        "year": info["year"],
                        "species": info["species"],
                        "signal_rms": signal,
                        "perturbation_noise_rms": noise,
                        "embedding_snr_linear": ratio,
                        "embedding_snr_db": db,
                    })
                    processed.add(assignment)
            output.flush()
            if len(processed) == len(assignments):
                break

    missing = len(assignments) - len(processed)
    if missing:
        raise ValueError(
            f"Matched {len(processed):,} of {len(assignments):,} split spectra to the raw archive; "
            f"{missing:,} keys were not found. Check sample IDs, site, and year."
        )

    summary_fields = ["group_type", "group", "n_spectra", "n_valid", "mean_snr_db", "median_snr_db", "p10_snr_db", "p90_snr_db"]
    with summary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=summary_fields)
        writer.writeheader()
        for (group_type, group), count in sorted(grouped_counts.items()):
            stats = summarize(grouped[(group_type, group)])
            writer.writerow({
                "group_type": group_type,
                "group": group,
                "n_spectra": count,
                "n_valid": stats["n_valid"],
                "mean_snr_db": stats["mean_db"],
                "median_snr_db": stats["median_db"],
                "p10_snr_db": stats["p10_db"],
                "p90_snr_db": stats["p90_db"],
            })
    return per_spectrum_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path, default=DEFAULT_SPECTRA)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR, help="Directory containing metadata_{train,val,test}.csv and encoder.pt")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Defaults to <splits-dir>/encoder.pt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repeats", type=int, default=5, help="Perturbed embedding views per spectrum")
    parser.add_argument("--noise-level", type=float, default=None)
    parser.add_argument("--shift-bins", type=int, default=None)
    parser.add_argument("--peak-jitter", type=float, default=None)
    parser.add_argument("--baseline-level", type=float, default=None)
    parser.add_argument("--warp-level", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-rows", type=int, default=256)
    parser.add_argument("--max-spectra", type=int, default=0, help="Limit each split to its first N spectra; 0 analyzes all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.repeats < 1 or args.batch_size < 1 or args.chunk_rows < 1 or args.max_spectra < 0:
        parser.error("repeats, batch-size, and chunk-rows must be positive; max-spectra must be nonnegative")
    args.checkpoint = args.checkpoint or (args.splits_dir / "encoder.pt")
    per_spectrum, summary = analyze(args)
    print(f"Per-spectrum embedding SNR: {per_spectrum}")
    print(f"Grouped embedding SNR summary: {summary}")


if __name__ == "__main__":
    main()
