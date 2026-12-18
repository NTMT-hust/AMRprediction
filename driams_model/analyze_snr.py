"""Estimate per-spectrum peak SNR from the binned DRIAMS spectra archive.

The peak estimate is the 99.9th percentile above the spectrum's median baseline.
Noise is estimated robustly from adjacent-bin differences as
MAD(diff) / (0.67449 * sqrt(2)), assuming locally white noise. This estimator
is intended for relative dataset quality analysis, not instrument-calibrated SNR.
Spectra are streamed from the compressed NPZ archive to limit memory use.
"""

import argparse
import csv
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "driams_model" / "runs" / "site_spectra_6000.npz"
DEFAULT_OUTPUT_DIR = ROOT / "driams_model" / "runs" / "snr_analysis"
MAD_NORMAL = 0.6744897501960817


def load_metadata(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as archive:
        metadata = {
            key: np.asarray(archive[key]).astype(str)
            for key in ("sample_ids", "sites", "years", "species")
        }
        if "spectra" not in archive.files:
            raise ValueError(f"{npz_path} has no 'spectra' array")
    return metadata


def stream_spectrum_chunks(npz_path: Path, chunk_rows: int):
    """Yield (first row index, 2D spectra chunk) from compressed spectra.npy."""
    with zipfile.ZipFile(npz_path) as archive:
        member = "spectra.npy"
        if member not in archive.namelist():
            raise ValueError(f"{npz_path} has no {member!r} entry")
        with archive.open(member, "r") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"Unsupported NPY format version: {version}")
            if len(shape) != 2:
                raise ValueError(f"Expected 2D spectra, got shape {shape}")
            if fortran_order:
                raise ValueError("Fortran-ordered spectra arrays are not supported")

            n_rows, n_bins = shape
            row_bytes = n_bins * dtype.itemsize
            for start in range(0, n_rows, chunk_rows):
                count = min(chunk_rows, n_rows - start)
                raw = stream.read(count * row_bytes)
                if len(raw) != count * row_bytes:
                    raise IOError(f"Truncated spectra data at row {start}")
                chunk = np.frombuffer(raw, dtype=dtype).reshape(count, n_bins)
                yield start, chunk


def calculate_snr(chunk: np.ndarray) -> dict[str, np.ndarray]:
    """Calculate robust baseline, noise, peak signal, and peak SNR per row."""
    x = np.asarray(chunk, dtype=np.float64)
    finite_rows = np.isfinite(x).all(axis=1)
    safe_x = np.where(np.isfinite(x), x, np.nan)

    baseline = np.nanmedian(safe_x, axis=1)
    differences = np.diff(safe_x, axis=1)
    diff_center = np.nanmedian(differences, axis=1)
    diff_mad = np.nanmedian(np.abs(differences - diff_center[:, None]), axis=1)
    noise_sigma = diff_mad / (MAD_NORMAL * math.sqrt(2.0))
    peak_level = np.nanquantile(safe_x, 0.999, axis=1)
    signal_peak = np.maximum(peak_level - baseline, 0.0)

    snr_linear = np.divide(
        signal_peak,
        noise_sigma,
        out=np.full(len(x), np.nan, dtype=np.float64),
        where=(noise_sigma > 0) & finite_rows,
    )
    snr_db = np.full(len(x), np.nan, dtype=np.float64)
    positive = np.isfinite(snr_linear) & (snr_linear > 0)
    snr_db[positive] = 20.0 * np.log10(snr_linear[positive])
    return {
        "baseline_median": baseline,
        "noise_sigma": noise_sigma,
        "signal_peak_p99_9": signal_peak,
        "snr_linear": snr_linear,
        "snr_db": snr_db,
        "finite": finite_rows,
    }


def summarize(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n_valid": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n_valid": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def analyze(npz_path: Path, output_dir: Path, chunk_rows: int) -> tuple[Path, Path]:
    metadata = load_metadata(npz_path)
    n_rows = len(metadata["sample_ids"])
    if any(len(column) != n_rows for column in metadata.values()):
        raise ValueError("Spectra metadata arrays have inconsistent lengths")

    output_dir.mkdir(parents=True, exist_ok=True)
    per_spectrum_path = output_dir / "snr_per_spectrum.csv"
    summary_path = output_dir / "snr_summary.csv"
    group_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    group_counts: dict[tuple[str, str], int] = defaultdict(int)

    fields = [
        "row_index", "sample_id", "site", "year", "species", "finite",
        "baseline_median", "noise_sigma", "signal_peak_p99_9",
        "snr_linear", "snr_db",
    ]
    with per_spectrum_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()

        for start, spectra in stream_spectrum_chunks(npz_path, chunk_rows):
            result = calculate_snr(spectra)
            for offset in range(len(spectra)):
                i = start + offset
                site = metadata["sites"][i].strip()
                species = metadata["species"][i].strip()
                snr = float(result["snr_db"][offset])
                keys = [("overall", "all"), ("site", site or "unlabeled"), ("species", species or "unlabeled")]
                for key in keys:
                    group_counts[key] += 1
                row = {
                    "row_index": i,
                    "sample_id": metadata["sample_ids"][i],
                    "site": site,
                    "year": metadata["years"][i],
                    "species": species,
                    "finite": bool(result["finite"][offset]),
                    "baseline_median": result["baseline_median"][offset],
                    "noise_sigma": result["noise_sigma"][offset],
                    "signal_peak_p99_9": result["signal_peak_p99_9"][offset],
                    "snr_linear": result["snr_linear"][offset],
                    "snr_db": snr,
                }
                writer.writerow(row)
                if math.isfinite(snr):
                    for key in keys:
                        group_values[key].append(snr)

    with summary_path.open("w", newline="", encoding="utf-8") as output:
        fields = ["group_type", "group", "n_spectra", "n_valid", "mean_snr_db", "median_snr_db", "p10_snr_db", "p90_snr_db"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for (group_type, group), total_count in sorted(group_counts.items()):
            values = group_values[(group_type, group)]
            stats = summarize(values)
            writer.writerow({
                "group_type": group_type,
                "group": group,
                "n_spectra": total_count,
                "n_valid": stats["n_valid"],
                "mean_snr_db": stats["mean"],
                "median_snr_db": stats["median"],
                "p10_snr_db": stats["p10"],
                "p90_snr_db": stats["p90"],
            })

    return per_spectrum_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input site_spectra_6000.npz")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-rows", type=int, default=256, help="Spectra to process at a time")
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")
    per_spectrum, summary = analyze(args.input, args.output_dir, args.chunk_rows)
    print(f"Per-spectrum SNR: {per_spectrum}")
    print(f"Grouped SNR summary: {summary}")


if __name__ == "__main__":
    main()
