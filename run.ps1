param(
    [switch]$Background,
    [switch]$SkipDrug,
    [switch]$SkipPretrain,
    [switch]$RandomSplit,
    [switch]$Cohort2018,
    [switch]$RawSpectra,
    [ValidateSet("peak", "l2", "log1p", "none")]
    [string]$SpectraNorm = "peak",
    [string]$RunName = "",
    [string]$LogFile = ""
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

$RunsRoot = Join-Path $PSScriptRoot "runs"
if (-not (Test-Path $RunsRoot)) {
    New-Item -ItemType Directory -Path $RunsRoot -Force | Out-Null
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$PipelineSplit = if ($Cohort2018) { "a2018-b2018-cd2018" } elseif ($RandomSplit) { "random-all" } else { "holdout-sites" }
$ModeSuffix = if ($RawSpectra) { "_raw_spectra_$SpectraNorm" } else { "" }
$SplitSuffix = if ($RandomSplit) { "_random_all" } else { "" }
$FolderSlug = if ($RunName) { $RunName } else { "run_${Timestamp}${ModeSuffix}${SplitSuffix}" }
$RunDir = Join-Path $RunsRoot $FolderSlug
New-Item -ItemType Directory -Path $RunDir -Force | Out-Null

$LatestLog = Join-Path $RunsRoot "pipeline_latest.log"
$PidFile = Join-Path $RunsRoot "pipeline.pid"
$RunnerScript = Join-Path $RunsRoot "_pipeline_runner.py"
$TargetLog = if ($LogFile) { $LogFile } else { Join-Path $RunDir "pipeline_$Timestamp.log" }

# Write the rock-solid Python pipeline orchestrator (uses FILE_SHARE_READ|WRITE on Windows, never breaks on stderr or editor file locks)
$PyRunnerCode = @'
import argparse
import datetime
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


class DualLogger:
    def __init__(self, ts_log_path: Path, latest_log_path: Path, echo_stdout: bool = True):
        self.ts_log_path = Path(ts_log_path)
        self.latest_log_path = Path(latest_log_path)
        self.echo_stdout = echo_stdout
        self.ts_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.latest_log_path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate at start of run
        self._write_raw(self.ts_log_path, "", mode="w")
        self._write_raw(self.latest_log_path, "", mode="w")

    @staticmethod
    def _write_raw(path: Path, text: str, mode: str = "a"):
        for attempt in range(5):
            try:
                with open(path, mode, encoding="utf-8", errors="replace") as f:
                    f.write(text)
                    f.flush()
                return
            except OSError:
                time.sleep(0.05 * (attempt + 1))

    def write_line(self, line: str):
        text = line.rstrip("\r\n") + "\n"
        if self.echo_stdout:
            try:
                sys.stdout.write(text)
                sys.stdout.flush()
            except Exception:
                pass
        self._write_raw(self.ts_log_path, text, mode="a")
        self._write_raw(self.latest_log_path, text, mode="a")


def run_step(title: str, cmd: list[str], logger: DualLogger, env: dict):
    logger.write_line("")
    logger.write_line(f"=== {title} ===")
    logger.write_line(f"[cmd] {' '.join(cmd)}")
    step_start = time.time()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.write_line(line)
    ret = proc.wait()
    elapsed = time.time() - step_start
    if ret != 0:
        raise RuntimeError(f"Step failed with exit code {ret} after {elapsed:.1f}s: {title}")
    logger.write_line(f"[done] {title} finished in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ts-log", required=True)
    parser.add_argument("--latest-log", required=True)
    parser.add_argument("--skip-drug", action="store_true")
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--split", choices=("holdout-sites", "a-only", "b-only", "random-all", "a2018-b2018-cd2018"), default="holdout-sites")
    parser.add_argument("--raw-spectra", action="store_true")
    parser.add_argument("--spectra-norm", default="peak")
    parser.add_argument("--quiet-console", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = DualLogger(
        Path(args.ts_log),
        Path(args.latest_log),
        echo_stdout=not args.quiet_console,
    )

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONWARNINGS"] = "ignore"
    py = sys.executable

    start_dt = datetime.datetime.now()
    start_ts = time.time()
    logger.write_line("=================================================================")
    logger.write_line(f"Starting Full Pipeline at {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.write_line(f"Python Executable : {py}")
    logger.write_line(f"Working Directory : {root}")
    logger.write_line(f"Run Output Folder : {run_dir}")
    logger.write_line(f"Timestamp Log     : {args.ts_log}")
    logger.write_line(f"Latest Log        : {args.latest_log}")
    logger.write_line("=================================================================")

    try:
        drug_emb_file = root / "drug_model" / "drug_embeddings_gine" / "drug_embeddings_all.npy"
        if args.skip_drug and drug_emb_file.is_file():
            logger.write_line(f"\n=== [1/5] Keeping Existing Drug GINE Embeddings ({drug_emb_file}) ===")
        else:
            run_step(
                "[1/5] Training Drug GINE Model From Scratch (SGD + SWA on DrugCentral, Test on DRIAMS Antibiotics)",
                [
                    py, "-u", "drug_model/train_drug_embeddings_gine.py",
                    "--train-data", "drug_model/drugcentral_name_smiles.csv",
                    "--test-data", "drug_model/drug_smiles_mapping (1).csv",
                    "--output_dir", "drug_model/drug_embeddings_gine",
                    "--epochs", "500",
                    "--patience", "100",
                ],
                logger,
                env,
            )

        run_step(
            f"[2/5] Pre-Splitting DRIAMS Isolates ({args.split}, stratified 5-fold CV)",
            [
                py, "-u", "data/splits.py",
                "--spectra", "driams_model/runs/site_spectra_6000.npz",
                "--pairs", "data/all_pairs.csv",
                "--split", args.split,
                "--k-folds", "2" if args.split == "a2018-b2018-cd2018" else "5",
                "--seed", "42",
            ],
            logger,
            env,
        )

        driams_output_dir = root / "driams_model" / "runs" / "driams_vae"
        driams_split_dir = driams_output_dir / args.split
        have_driams_embeddings = all(
            (driams_split_dir / f"{kind}_{split}.{extension}").is_file()
            for split in ("train", "val", "test")
            for kind, extension in (("embeddings", "npz"), ("metadata", "csv"))
        )
        if args.raw_spectra:
            logger.write_line("\n=== [3/5] Skipping DRIAMS Pretraining (using raw 6000-bin MALDI-TOF spectra directly in SHINE) ===")
        elif args.skip_pretrain and have_driams_embeddings:
            logger.write_line(f"\n=== [3/5] Reusing DRIAMS VAE Embeddings ({driams_split_dir}) ===")
        else:
            run_step(
                "[3/5] Pretraining DRIAMS Denoising VAE",
                [
                    py, "-u", "driams_model/pretrain_driams.py",
                    "--spectra", "driams_model/runs/site_spectra_6000.npz",
                    "--pairs", "data/all_pairs.csv",
                    "--split", args.split,
                    "--k-folds", "5",
                    "--fold", "0",
                    "--output-dir", str(driams_output_dir),
                    "--epochs", "150",
                    "--patience", "50",
                    "--lr-schedule", "cosine",
                    "--warmup-epochs", "5",
                    "--min-lr", "1e-5",
                    "--weight-decay", "1e-2",
                    "--intensity-transform", "sqrt",
                    "--normalization", "tic",
                    "--shift-bins", "2",
                    "--peak-jitter", "0.1",
                    "--baseline-level", "0.02",
                    "--warp-level", "0.1",
                ],
                logger,
                env,
            )

        shine_stem = "shine_raw_spectra" if args.raw_spectra else "shine_isolate_drug"
        shine_ckpt = str(run_dir / f"{shine_stem}.pt")
        vis_png = str(run_dir / "result_visualization.png")
        shine_cmd = [
            py, "-u", "train.py",
            "--split", args.split,
            "--driams-embedding-dir", str(driams_output_dir),
            "--drug-embeddings", "drug_model/drug_embeddings_gine/drug_embeddings_all.npy",
            "--drug-table", "drug_model/drug_embeddings_gine/drug_embeddings_all.csv",
            "--drug-split", "none",
            "--set1-mode", "unsigned",
            "--sbgnn-aggr", "gat",
            "--k-folds", "2" if args.split == "a2018-b2018-cd2018" else "5",
            "--epochs", "100",
            "--warmup-epochs", "5",
            "--patience", "15",
            "--learning-rate", "1e-3",
            "--weight-decay", "1e-3",
            "--lr-schedule", "cosine",
            "--min-lr", "1e-5",
            "--dropout", "0.3",
            "--output", shine_ckpt,
        ]
        if args.split == "a2018-b2018-cd2018":
            shine_cmd.extend(["--fold", "0"])
        if args.raw_spectra:
            shine_cmd.extend([
                "--isolate-features", "raw-spectra",
                "--spectra", "driams_model/runs/site_spectra_6000.npz",
                "--spectra-norm", args.spectra_norm,
            ])

        mode_banner = f"Raw Spectra (norm={args.spectra_norm})" if args.raw_spectra else "Pretrained DRIAMS Embeddings"
        run_step(
            f"[4/5] Training IsolateDrugSHINE ({mode_banner}, SBGNN Heterograph, Cosine LR, WD=1e-3, Dropout=0.3, 5-Fold CV)",
            shine_cmd,
            logger,
            env,
        )

        run_step(
            f"[5a/5] Running Final Test Evaluation & Per-Drug Export ({args.split}; best fold and 5-fold ensemble)",
            [
                py, "-u", "test.py",
                "--checkpoint", shine_ckpt,
                "--split", args.split,
                "--drug-split", "none",
                "--eval-split", "test",
                "--use-ensemble",
                "--output-dir", str(run_dir),
            ],
            logger,
            env,
        )

        run_step(
            "[5b/5] Generating Training Curve Visualizations",
            [
                py, "-u", "visualize_result.py",
                "--input", str(run_dir / f"{shine_stem}_metrics.txt"),
                "--output", vis_png,
            ],
            logger,
            env,
        )

        total_sec = int(time.time() - start_ts)
        hrs, rem = divmod(total_sec, 3600)
        mins, secs = divmod(rem, 60)
        logger.write_line("")
        logger.write_line("=================================================================")
        logger.write_line(f"Full Pipeline Completed Successfully in {hrs:02d}:{mins:02d}:{secs:02d}!")
        logger.write_line(f"All Run Artifacts Saved To: {run_dir}")
        logger.write_line(f"  - Pipeline Log             : {args.ts_log}")
        logger.write_line(f"  - SHINE Checkpoints        : {shine_ckpt} (& _fold1..5.pt)")
        logger.write_line(f"  - SHINE Training Metrics   : {run_dir / (shine_stem + '_metrics.txt')} & .json")
        logger.write_line(f"  - Test Predictions CSV     : {run_dir / (shine_stem + '_test_predictions.csv')}")
        logger.write_line(f"  - Test Per-Drug Metrics CSV: {run_dir / (shine_stem + '_test_per_drug_metrics.csv')}")
        logger.write_line(f"  - Test Per-Drug Folder     : {run_dir / (shine_stem + '_test_per_drug')}")
        logger.write_line(f"  - Test Per-Site Metrics CSV: {run_dir / (shine_stem + '_test_per_site_metrics.csv')}")
        logger.write_line(f"  - Test Results JSON        : {run_dir / (shine_stem + '_test_results.json')}")
        logger.write_line(f"  - Confusion Matrix PNG/CSV : {run_dir / (shine_stem + '_test_confusion_matrix.png')}")
        logger.write_line(f"  - Drug-Wise Plots PNG      : {run_dir / (shine_stem + '_test_drug_wise_metrics.png')}")
        logger.write_line(f"  - Per-Drug CM Grid PNG     : {run_dir / (shine_stem + '_test_per_drug_confusion_matrices.png')}")
        logger.write_line(f"  - Training Curves PNG      : {vis_png}")
        logger.write_line("=================================================================")
    except Exception as exc:
        logger.write_line("")
        logger.write_line("=================================================================")
        logger.write_line(f"PIPELINE FAILED: {exc}")
        logger.write_line(traceback.format_exc())
        logger.write_line("=================================================================")
        sys.exit(1)


if __name__ == "__main__":
    main()
'@

Set-Content -Path $RunnerScript -Value $PyRunnerCode -Encoding UTF8
$PythonExe = (Get-Command python -ErrorAction Stop).Source

$RunnerArgs = @(
    "-u",
    "`"$RunnerScript`"",
    "--run-dir", "`"$RunDir`"",
    "--ts-log", "`"$TargetLog`"",
    "--latest-log", "`"$LatestLog`""
)
if ($SkipDrug) { $RunnerArgs += "--skip-drug" }
if ($SkipPretrain) { $RunnerArgs += "--skip-pretrain" }
$RunnerArgs += @("--split", $PipelineSplit)
if ($RawSpectra) {
    $RunnerArgs += "--raw-spectra"
    $RunnerArgs += "--spectra-norm"
    $RunnerArgs += $SpectraNorm
}

if ($Background) {
    # Stop any previous background pipeline PID if still running so two runs never collide
    if (Test-Path $PidFile) {
        $OldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
        if ($OldPid -match "^\d+$") {
            $OldProc = Get-Process -Id ([int]$OldPid) -ErrorAction SilentlyContinue
            if ($OldProc) {
                Write-Host "Stopping previous background pipeline process (PID $OldPid)..." -ForegroundColor Yellow
                Stop-Process -Id ([int]$OldPid) -Force -ErrorAction SilentlyContinue
            }
        }
    }

    $BgArgs = $RunnerArgs + "--quiet-console"
    $Proc = Start-Process -FilePath $PythonExe `
        -ArgumentList ($BgArgs -join " ") `
        -WorkingDirectory $PSScriptRoot `
        -WindowStyle Hidden `
        -PassThru

    $Proc.Id | Set-Content -Path $PidFile -Encoding UTF8

    Write-Host "=================================================================" -ForegroundColor Green
    Write-Host "Pipeline launched in background (direct Python file logger)!" -ForegroundColor Green
    Write-Host "  PID            : $($Proc.Id) (saved to $PidFile)"
    Write-Host "  Run Folder     : $RunDir"
    Write-Host "  Timestamp Log  : $TargetLog"
    Write-Host "  Latest Log     : $LatestLog"
    Write-Host ""
    Write-Host "Monitor live logs:" -ForegroundColor Cyan
    Write-Host "  Get-Content `"$LatestLog`" -Wait -Tail 30"
    Write-Host ""
    Write-Host "Stop background job:" -ForegroundColor Yellow
    Write-Host "  Stop-Process -Id $($Proc.Id) -Force"
    Write-Host "=================================================================" -ForegroundColor Green
    exit 0
}

& $PythonExe @RunnerArgs
exit $LASTEXITCODE
