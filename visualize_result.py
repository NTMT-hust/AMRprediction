import re
from pathlib import Path

import matplotlib.pyplot as plt


HISTORY_PATH = Path(__file__).parent / "runs" / "shine_isolate_drug_metrics.txt"
OUTPUT_PATH = Path(__file__).parent / "runs" / "result_visualization.png"
EPOCH_PATTERN = re.compile(r"^epoch\s+(\d+)")
METRIC_PATTERN = re.compile(r"^\s*(train|val|test)\s*\|\s*(.+)$")
VALUE_PATTERN = re.compile(r"([a-z0-9_]+)=([0-9.]+)")


def read_history(path):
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
    return records


def main():
    records = read_history(HISTORY_PATH)
    epoch_numbers = [epoch for epoch, _ in records]
    best_epoch, best_metrics = min(records, key=lambda row: row[1]["val"]["loss"])

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    figure.suptitle("SHINE training results", fontsize=16, fontweight="bold")
    colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#16a34a"}
    metric_specs = (
        ("loss", "Loss", axes[0, 0]),
        ("auroc", "AUROC", axes[0, 1]),
        ("f1", "F1 score", axes[1, 0]),
        ("accuracy", "Accuracy", axes[1, 1]),
    )

    for metric, title, axis in metric_specs:
        for split in ("train", "val", "test"):
            values = [metrics[split][metric] for _, metrics in records]
            axis.plot(
                epoch_numbers,
                values,
                label=split.capitalize(),
                color=colors[split],
                linewidth=2 if split != "test" else 1.7,
                alpha=1 if split != "test" else 0.8,
            )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)

    axes[0, 0].axvline(best_epoch, color="#dc2626", linestyle="--", alpha=0.75)
    axes[0, 0].annotate(
        f"Best validation loss: {best_metrics['val']['loss']:.4f}\n"
        f"Epoch {best_epoch}",
        xy=(best_epoch, best_metrics["val"]["loss"]),
        xytext=(10, 12),
        textcoords="offset points",
        fontsize=9,
        color="#991b1b",
    )
    axes[0, 1].set_ylim(0.5, 1.0)
    axes[1, 0].set_ylim(0.5, 1.0)
    axes[1, 1].set_ylim(0.5, 1.0)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    print(
        f"Saved visualization to {OUTPUT_PATH}\n"
        f"Best validation-loss epoch: {best_epoch} "
        f"(val loss={best_metrics['val']['loss']:.4f})\n"
        f"Best-checkpoint test AUROC={best_metrics['test']['auroc']:.4f}, "
        f"F1={best_metrics['test']['f1']:.4f}, "
        f"accuracy={best_metrics['test']['accuracy']:.4f}"
    )
    plt.show()


if __name__ == "__main__":
    main()
