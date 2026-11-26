param(
    [ValidateSet("holdout-sites", "year-split", "a-year-split", "a-only", "b-only", "random-all")]
    [string]$Split = "holdout-sites",
    [ValidateSet("site-unique", "none")]
    [string]$DrugSplit = "site-unique",
    [int]$Epochs = 1000,
    [int]$Patience = 120,
    [int]$WarmupEpochs = 100,
    [int]$BatchSize = 512,
    [double]$LearningRate = 1e-3,
    [int]$HiddenChannels = 128,
    [double]$FocalGamma = 2.0,
    [ValidateSet("edge", "isolate", "kfold", "none")]
    [string]$LabelMaskMode = "edge",
    [double]$LabelMaskRatio = 0.5,
    [int]$LabelFolds = 5,
    [ValidateSet("transductive", "separate")]
    [string]$EvalGraph = "transductive",
    [ValidateSet("remove", "unknown")]
    [string]$EvalHiddenEdges = "remove",
    [switch]$EdgeLabels,
    [switch]$RunDrugPretrain,
    [switch]$RunDriamsPretrain,
    [switch]$Background,
    [string]$RunName = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$cmdArgs = @(
    "run_pipeline.py",
    "--split", $Split,
    "--drug-split", $DrugSplit,
    "--epochs", $Epochs,
    "--patience", $Patience,
    "--warmup-epochs", $WarmupEpochs,
    "--batch-size", $BatchSize,
    "--learning-rate", $LearningRate,
    "--hidden-channels", $HiddenChannels,
    "--focal-gamma", $FocalGamma,
    "--label-mask-mode", $LabelMaskMode,
    "--label-mask-ratio", $LabelMaskRatio,
    "--label-folds", $LabelFolds,
    "--eval-graph", $EvalGraph,
    "--eval-hidden-edges", $EvalHiddenEdges
)

if ($EdgeLabels)        { $cmdArgs += "--edge-labels" }
if ($RunDrugPretrain)   { $cmdArgs += "--run-drug-pretrain" }
if ($RunDriamsPretrain) { $cmdArgs += "--run-driams-pretrain" }
if ($Background)        { $cmdArgs += "--background" }
if ($RunName -ne "")    { $cmdArgs += @("--run-name", $RunName) }

python @cmdArgs
if ($LASTEXITCODE -ne 0) { throw "Pipeline execution failed with exit code $LASTEXITCODE" }
