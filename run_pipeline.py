"""End-to-end AMR prediction pipeline runner with hyperparameter configuration,
history logging, visualization export, and detached background execution.

Examples
--------
1. Run full pipeline in foreground with custom hyperparameters:
   python run_pipeline.py --split year-split --epochs 500 --patience 80 --learning-rate 5e-4 --edge-labels --label-mask-mode kfold

2. Launch in background (returns immediately, logs to <run_dir>/pipeline.log):
   python run_pipeline.py --split holdout-sites --epochs 1000 --background

3. Run with DRIAMS and Drug pretraining forced from scratch:
   python run_pipeline.py --split year-split --run-driams-pretrain --run-drug-pretrain --background
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from train import SPLIT_CHOICES
from visualize_result import plot_shine_history

PROJECT_ROOT = Path(__file__).resolve().parent


def plot_drug_history(csv_path: Path, png_path: Path):
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    ax.plot(df["epoch"], df["train_loss"], label="Train NT-Xent Loss", color="#2563eb", linewidth=2)
    ax.plot(df["epoch"], df["val_loss"], label="Val NT-Xent Loss", color="#f59e0b", linewidth=2)
    best_idx = df["val_loss"].idxmin()
    best_ep = int(df.loc[best_idx, "epoch"])
    best_val = float(df.loc[best_idx, "val_loss"])
    ax.axvline(best_ep, color="#dc2626", linestyle="--", alpha=0.75, label=f"Best Epoch ({best_ep})")
    ax.set_title(f"Drug GINE Contrastive Pretraining (Best Val Loss={best_val:.4f} @ Epoch {best_ep})", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("NT-Xent Loss")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_driams_history(csv_path: Path, png_path: Path):
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    fig.suptitle("DRIAMS Spectrum Barlow Twins Pretraining History", fontsize=13, fontweight="bold")
    colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#16a34a"}

    for split in ("train", "val", "test"):
        if f"{split}_loss" in df.columns:
            axes[0].plot(df["epoch"], df[f"{split}_loss"], label=split.capitalize(), color=colors[split], linewidth=2)
        if f"{split}_f1" in df.columns:
            axes[1].plot(df["epoch"], df[f"{split}_f1"], label=split.capitalize(), color=colors[split], linewidth=2)

    axes[0].set_title("Barlow Twins Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].set_title("1-NN Species Macro F1", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def resolve_spectra_path(spectra_arg: str) -> Path:
    candidates = [
        Path(spectra_arg),
        PROJECT_ROOT / spectra_arg,
        PROJECT_ROOT / "driams_model" / "runs" / "site_spectra_6000.npz",
        PROJECT_ROOT / "runs" / "site_spectra_6000.npz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return (PROJECT_ROOT / spectra_arg).resolve()


def run_step(title: str, cmd: list[str]):
    banner = f"\n{'=' * 78}\n[PIPELINE] {title}\n[COMMAND]  {' '.join(cmd)}\n{'=' * 78}"
    print(banner, flush=True)
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {returncode}")


def spawn_in_background(run_dir: Path) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "pipeline.log"
    pid_path = run_dir / "pipeline.pid"

    child_args = [
        arg for arg in sys.argv[1:] if arg not in ("--background", "-bg")
    ]
    if "--run-dir" not in child_args:
        child_args.extend(["--run-dir", str(run_dir)])

    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *child_args]

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"

    log_file = open(log_path, "w", encoding="utf-8")
    popen_kwargs = {
        "cwd": str(PROJECT_ROOT),
        "env": env,
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    pid_path.write_text(str(proc.pid), encoding="utf-8")

    print(f"[background] Pipeline launched in background!")
    print(f"  PID          : {proc.pid} (saved to {pid_path})")
    print(f"  Run folder   : {run_dir}")
    print(f"  Live log     : {log_path}")
    print(f"  Follow log   : Get-Content \"{log_path}\" -Wait -Tail 30")
    print(f"  Stop job     : Stop-Process -Id {proc.pid}")
    return proc.pid


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run full AMR prediction pipeline (Pretraining -> SHINE Training -> Visualization -> Evaluation)."
    )
    # Execution / output options
    parser.add_argument(
        "--background", "-bg", action="store_true",
        help="Detach and run the entire pipeline in the background, logging to <run_dir>/pipeline.log.",
    )
    parser.add_argument(
        "--run-name", default=None,
        help="Optional name for this run folder under runs/ (defaults to timestamp + split).",
    )
    parser.add_argument(
        "--run-dir", default=None,
        help="Explicit directory to store all checkpoints, histories, and visualizations for this run.",
    )

    # Split & data options
    parser.add_argument(
        "--split", choices=SPLIT_CHOICES, default="holdout-sites",
        help="Split strategy (default: holdout-sites).",
    )
    parser.add_argument(
        "--train-years", type=int, nargs="+", default=[2015, 2016],
        help="Train years for year-split / a-year-split (default: 2015 2016).",
    )
    parser.add_argument(
        "--val-years", type=int, nargs="+", default=[2017],
        help="Validation years for year-split / a-year-split (default: 2017).",
    )
    parser.add_argument(
        "--test-years", type=int, nargs="+", default=[2018],
        help="Test years for year-split / a-year-split (default: 2018).",
    )
    parser.add_argument(
        "--drug-split", choices=("site-unique", "none"), default="site-unique",
        help="Drug-level split for holdout-sites (default: site-unique).",
    )
    parser.add_argument("--pairs", default="data/all_pairs.csv")
    parser.add_argument("--spectra", default="driams_model/runs/site_spectra_6000.npz")
    parser.add_argument("--driams-embedding-dir", default="driams_model/runs/driams_pretrain")
    parser.add_argument("--drug-embeddings", default="drug_model/drug_embeddings_gine/drug_embeddings_all.npy")
    parser.add_argument("--drug-table", default="drug_model/drug_embeddings_gine/drug_embeddings_all.csv")

    # Stage 1A: DRIAMS Pretraining hyperparameters
    parser.add_argument(
        "--run-driams-pretrain", action="store_true",
        help="Run DRIAMS spectrum Barlow Twins pretraining before SHINE training.",
    )
    parser.add_argument("--driams-epochs", type=int, default=100)
    parser.add_argument("--driams-patience", type=int, default=30)
    parser.add_argument("--driams-batch-size", type=int, default=512)
    parser.add_argument("--driams-lr", type=float, default=1e-3)
    parser.add_argument("--driams-embedding-dim", type=int, default=512)
    parser.add_argument("--driams-noise-level", type=float, default=0.01)

    # Stage 1B: Drug GINE Pretraining hyperparameters
    parser.add_argument(
        "--run-drug-pretrain", action="store_true",
        help="Force running Drug GINE contrastive pretraining even if drug embeddings already exist.",
    )
    parser.add_argument(
        "--skip-drug-pretrain", action="store_true",
        help="Skip Drug GINE pretraining if drug embeddings already exist on disk.",
    )
    parser.add_argument("--drug-epochs", type=int, default=500)
    parser.add_argument("--drug-patience", type=int, default=100)
    parser.add_argument("--drug-batch-size", type=int, default=32)
    parser.add_argument("--drug-lr", type=float, default=3e-4)
    parser.add_argument("--drug-hidden", type=int, default=256)
    parser.add_argument("--drug-layers", type=int, default=4)
    parser.add_argument("--drug-dropout", type=float, default=0.1)
    parser.add_argument("--drug-temperature", type=float, default=0.2)

    # Stage 3: SHINE Isolate-Drug GNN hyperparameters
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=120)
    parser.add_argument("--warmup-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--edge-labels", action="store_true")
    parser.add_argument(
        "--label-mask-mode", choices=("none", "kfold", "edge", "isolate"), default="edge"
    )
    parser.add_argument("--label-mask-ratio", type=float, default=0.5)
    parser.add_argument("--label-folds", type=int, default=5)
    parser.add_argument(
        "--eval-graph", choices=("transductive", "separate"), default="transductive"
    )
    parser.add_argument(
        "--eval-hidden-edges", choices=("remove", "unknown"), default="remove"
    )

    # Stage 4: Evaluation options
    parser.add_argument(
        "--eval-splits", nargs="+", choices=("train", "val", "test"),
        default=["val", "test"],
        help="Splits to evaluate with test.py after training (default: val test).",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        run_name = args.run_name or f"{args.split}_{timestamp}"
        run_dir = PROJECT_ROOT / "runs" / "pipelines" / run_name

    if args.background:
        spawn_in_background(run_dir)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "pipeline_config.json"
    config_path.write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"[pipeline] Run directory : {run_dir}", flush=True)
    print(f"[pipeline] Saved config  : {config_path}", flush=True)

    # -----------------------------------------------------------------------
    # Stage 1A: Optional DRIAMS Spectrum Pretraining
    # -----------------------------------------------------------------------
    if args.run_driams_pretrain:
        spectra_path = resolve_spectra_path(args.spectra)
        driams_cmd = [
            sys.executable, "-u", "driams_model/pretrain_driams.py",
            "--spectra", str(spectra_path),
            "--split", args.split,
            "--output-dir", args.driams_embedding_dir,
            "--epochs", str(args.driams_epochs),
            "--patience", str(args.driams_patience),
            "--batch-size", str(args.driams_batch_size),
            "--learning-rate", str(args.driams_lr),
            "--embedding-dim", str(args.driams_embedding_dim),
            "--noise-level", str(args.driams_noise_level),
            "--seed", str(args.seed),
            "--train-years", *(str(y) for y in args.train_years),
            "--val-years", *(str(y) for y in args.val_years),
            "--test-years", *(str(y) for y in args.test_years),
        ]
        if args.device:
            driams_cmd.extend(["--device", args.device])
        run_step("Stage 1A: DRIAMS Spectrum Pretraining", driams_cmd)

    driams_hist_csv = Path(args.driams_embedding_dir) / args.split / "history.csv"
    if driams_hist_csv.exists():
        plot_driams_history(driams_hist_csv, run_dir / "driams_pretrain_history.png")

    # -----------------------------------------------------------------------
    # Stage 1B: Drug GINE Pretraining
    # -----------------------------------------------------------------------
    drug_emb_exists = Path(args.drug_embeddings).exists() and Path(args.drug_table).exists()
    should_train_drugs = args.run_drug_pretrain or (not args.skip_drug_pretrain and not drug_emb_exists)
    drug_out_dir = Path(args.drug_embeddings).parent

    if should_train_drugs:
        drug_cmd = [
            sys.executable, "-u", "drug_model/train_drug_embeddings_gine.py",
            "--output_dir", str(drug_out_dir),
            "--epochs", str(args.drug_epochs),
            "--patience", str(args.drug_patience),
            "--batch_size", str(args.drug_batch_size),
            "--lr", str(args.drug_lr),
            "--hidden", str(args.drug_hidden),
            "--layers", str(args.drug_layers),
            "--dropout", str(args.drug_dropout),
            "--temperature", str(args.drug_temperature),
            "--seed", str(args.seed),
        ]
        run_step("Stage 1B: Drug GINE Contrastive Pretraining", drug_cmd)
    else:
        print(f"[pipeline] Using existing drug embeddings: {args.drug_embeddings}", flush=True)

    drug_hist_csv = drug_out_dir / "training_history.csv"
    if drug_hist_csv.exists():
        plot_drug_history(drug_hist_csv, run_dir / "drug_pretrain_history.png")

    # -----------------------------------------------------------------------
    # Stage 2 & 3: SHINE Isolate-Drug Graph Training
    # -----------------------------------------------------------------------
    checkpoint_path = run_dir / "shine_isolate_drug.pt"
    train_cmd = [
        sys.executable, "-u", "train.py",
        "--split", args.split,
        "--driams-embedding-dir", args.driams_embedding_dir,
        "--pairs", args.pairs,
        "--drug-embeddings", args.drug_embeddings,
        "--drug-table", args.drug_table,
        "--drug-split", args.drug_split,
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--warmup-epochs", str(args.warmup_epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--hidden-channels", str(args.hidden_channels),
        "--focal-gamma", str(args.focal_gamma),
        "--label-mask-mode", args.label_mask_mode,
        "--label-mask-ratio", str(args.label_mask_ratio),
        "--label-folds", str(args.label_folds),
        "--eval-graph", args.eval_graph,
        "--eval-hidden-edges", args.eval_hidden_edges,
        "--seed", str(args.seed),
        "--output", str(checkpoint_path),
        "--train-years", *(str(y) for y in args.train_years),
        "--val-years", *(str(y) for y in args.val_years),
        "--test-years", *(str(y) for y in args.test_years),
    ]
    if args.edge_labels:
        train_cmd.append("--edge-labels")
    if args.device:
        train_cmd.extend(["--device", args.device])

    run_step("Stage 2: SHINE Isolate-Drug Training", train_cmd)

    # -----------------------------------------------------------------------
    # Stage 4: Training History Visualization & Split Evaluations
    # -----------------------------------------------------------------------
    metrics_json_path = run_dir / "shine_isolate_drug_metrics.json"
    training_curves_png = run_dir / "shine_training_curves.png"
    history_csv_path = run_dir / "shine_training_history.csv"

    plot_shine_history(
        history_path=metrics_json_path,
        output_path=training_curves_png,
        csv_output_path=history_csv_path,
    )

    eval_summaries = {}
    for eval_split in args.eval_splits:
        test_cmd = [
            sys.executable, "-u", "test.py",
            "--checkpoint", str(checkpoint_path),
            "--split", args.split,
            "--eval-split", eval_split,
            "--driams-embedding-dir", args.driams_embedding_dir,
            "--pairs", args.pairs,
            "--drug-embeddings", args.drug_embeddings,
            "--drug-table", args.drug_table,
            "--drug-split", args.drug_split,
            "--batch-size", str(args.batch_size),
            "--hidden-channels", str(args.hidden_channels),
            "--threshold", str(args.threshold),
            "--output-dir", str(run_dir),
            "--output-prefix", f"shine_{eval_split}",
            "--train-years", *(str(y) for y in args.train_years),
            "--val-years", *(str(y) for y in args.val_years),
            "--test-years", *(str(y) for y in args.test_years),
        ]
        if args.device:
            test_cmd.extend(["--device", args.device])
        run_step(f"Stage 3: Evaluation & Visualizations ({eval_split} split)", test_cmd)

        res_json = run_dir / f"shine_{eval_split}_results.json"
        if res_json.exists():
            eval_summaries[eval_split] = json.loads(
                res_json.read_text(encoding="utf-8")
            ).get("metrics", {})

    summary_path = run_dir / "pipeline_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "training_curves_png": str(training_curves_png),
                "training_history_csv": str(history_csv_path),
                "config": vars(args),
                "evaluation": eval_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n{'=' * 78}", flush=True)
    print(f"[PIPELINE COMPLETE] All artifacts saved in: {run_dir}", flush=True)
    print(f"  Checkpoint           : {checkpoint_path}", flush=True)
    print(f"  Training History CSV : {history_csv_path}", flush=True)
    print(f"  Training Curves PNG  : {training_curves_png}", flush=True)
    print(f"  Summary JSON         : {summary_path}", flush=True)
    print(f"{'=' * 78}", flush=True)


if __name__ == "__main__":
    main()
