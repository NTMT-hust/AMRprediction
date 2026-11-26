import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_TXT_PATH = Path(__file__).parent / "runs" / "shine_isolate_drug_metrics.txt"
DEFAULT_JSON_PATH = Path(__file__).parent / "runs" / "shine_isolate_drug_metrics.json"
DEFAULT_OUTPUT_PATH = Path(__file__).parent / "runs" / "result_visualization.png"
EPOCH_PATTERN = re.compile(r"^epoch\s+(\d+)")
METRIC_PATTERN = re.compile(r"^\s*(train|val|test)\s*\|\s*(.+)$")
VALUE_PATTERN = re.compile(r"([a-z0-9_]+)=([0-9.]+|nan)")


def read_history_txt(path: Path):
    epochs = {}
    current_epoch = None

    with path.open(encoding="utf-8") as history_file:
        for line in history_file:
            epoch_match = EPOCH_PATTERN.match(line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue

            metric_match = METRIC_PATTERN.match(line)
            if current_epoch is None or metric_match is None:
                continue

            split, values = metric_match.groups()
            epochs.setdefault(current_epoch, {})[split] = {
                key: float(value) for key, value in VALUE_PATTERN.findall(values)
            }

    records = [
        (epoch, metrics)
        for epoch, metrics in sorted(epochs.items())
        if all(split in metrics for split in ("train", "val", "test"))
    ]
    if not records:
        raise ValueError(f"No complete train/val/test metrics found in {path}")
    return records, None


def read_history_json(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for item in payload.get("epochs", []):
        ep = int(item["epoch"])
        metrics = {
            split: {
                k: (float("nan") if v is None else float(v))
                for k, v in item.get(split, {}).items()
            }
            for split in ("train", "val", "test")
            if split in item
        }
        if all(split in metrics for split in ("train", "val", "test")):
            metrics["running_train_loss"] = float(item.get("running_train_loss", float("nan")))
            records.append((ep, metrics))
    if not records:
        raise ValueError(f"No complete train/val/test epochs found in {path}")
    best_epoch = (payload.get("final") or {}).get("best_epoch")
    return records, best_epoch


def load_history(path: Path | None = None):
    if path is None:
        if DEFAULT_JSON_PATH.exists():
            path = DEFAULT_JSON_PATH
        else:
            path = DEFAULT_TXT_PATH
    path = Path(path)
    if not path.exists():
        alt = path.with_suffix(".json" if path.suffix == ".txt" else ".txt")
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"History file not found: {path}")

    if path.suffix.lower() == ".json":
        return read_history_json(path)
    return read_history_txt(path)


def export_history_csv(records, csv_path: Path):
    rows = []
    for epoch, metrics in records:
        row = {"epoch": epoch}
        if "running_train_loss" in metrics:
            row["running_train_loss"] = metrics["running_train_loss"]
        for split in ("train", "val", "test"):
            for k, v in metrics.get(split, {}).items():
                row[f"{split}_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def plot_shine_history(
    history_path: Path | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    csv_output_path: Path | None = None,
):
    records, best_epoch = load_history(history_path)
    epoch_numbers = [epoch for epoch, _ in records]

    if best_epoch is not None and any(ep == best_epoch for ep, _ in records):
        best_metrics = dict(records)[best_epoch]
    else:
        best_epoch, best_metrics = max(
            records, key=lambda row: row[1]["val"].get("f1", float("-inf"))
        )

    if csv_output_path is None:
        csv_output_path = Path(output_path).with_name(
            Path(output_path).stem + "_history.csv"
        )
    export_history_csv(records, Path(csv_output_path))

    has_vme_me = "vme" in records[0][1]["val"] and "me" in records[0][1]["val"]
    ncols = 3 if has_vme_me else 2
    figure, axes = plt.subplots(
        2, ncols, figsize=(5.2 * ncols, 8.5), constrained_layout=True
    )
    figure.suptitle(
        f"SHINE Training History (Best Epoch={best_epoch} | "
        f"Val F1={best_metrics['val'].get('f1', float('nan')):.4f} | "
        f"Test F1={best_metrics['test'].get('f1', float('nan')):.4f})",
        fontsize=14,
        fontweight="bold",
    )
    colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#16a34a"}

    metric_specs = [
        ("loss", "Focal Loss", axes[0, 0], None),
        ("auroc", "AUROC", axes[0, 1], (0.0, 1.02)),
        ("f1", "F1 Score", axes[1, 0], (0.0, 1.02)),
        ("accuracy", "Accuracy", axes[1, 1], (0.0, 1.02)),
    ]
    if has_vme_me:
        metric_specs.extend([
            ("vme", "VME (False Susceptible Rate)", axes[0, 2], (0.0, 1.02)),
            ("me", "ME (False Resistant Rate)", axes[1, 2], (0.0, 1.02)),
        ])

    for metric, title, axis, ylim in metric_specs:
        for split in ("train", "val", "test"):
            values = [metrics[split].get(metric, float("nan")) for _, metrics in records]
            axis.plot(
                epoch_numbers,
                values,
                label=split.capitalize(),
                color=colors[split],
                linewidth=2 if split != "test" else 1.7,
                alpha=1 if split != "test" else 0.85,
            )
        axis.axvline(best_epoch, color="#dc2626", linestyle="--", alpha=0.7)
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        if ylim is not None:
            axis.set_ylim(*ylim)
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(
        f"Saved training visualization : {output_path}\n"
        f"Saved epoch history CSV      : {csv_output_path}\n"
        f"Best checkpoint epoch        : {best_epoch} "
        f"(val F1={best_metrics['val'].get('f1', float('nan')):.4f}, "
        f"val loss={best_metrics['val'].get('loss', float('nan')):.4f})\n"
        f"Test @ best epoch            : "
        f"AUROC={best_metrics['test'].get('auroc', float('nan')):.4f}, "
        f"F1={best_metrics['test'].get('f1', float('nan')):.4f}, "
        f"Acc={best_metrics['test'].get('accuracy', float('nan')):.4f}"
        + (
            f", VME={best_metrics['test'].get('vme', float('nan')):.4f}, "
            f"ME={best_metrics['test'].get('me', float('nan')):.4f}"
            if has_vme_me
            else ""
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot SHINE training history and export epoch metrics CSV."
    )
    parser.add_argument(
        "--history",
        default=None,
        help="Path to <stem>_metrics.json or <stem>_metrics.txt.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output PNG path for training curves.",
    )
    parser.add_argument(
        "--csv-output",
        default=None,
        help="Optional CSV path to export epoch-by-epoch metrics.",
    )
    args = parser.parse_args()
    plot_shine_history(
        history_path=Path(args.history) if args.history else None,
        output_path=Path(args.output),
        csv_output_path=Path(args.csv_output) if args.csv_output else None,
    )


if __name__ == "__main__":
    main()
