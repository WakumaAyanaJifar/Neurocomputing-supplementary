# CIFAR-10 / ResNet-18 persistence experiment (Windows PowerShell launcher).
#
#   .\run_cifar.ps1 -Gpus 1 -Seeds 20
#   .\run_cifar.ps1 -Gpus 4 -Seeds 20
#   .\run_cifar.ps1 -Gpus 1 -Seeds 1 -Epochs 2 -MinAcc 0 -Device cpu
#
# If script execution is blocked:
#   powershell -ExecutionPolicy Bypass -File .\run_cifar.ps1 -Gpus 1 -Seeds 20
[CmdletBinding()]
param(
    [int]$Gpus = 1,
    [int]$Seeds = 20,
    [int]$Split = 0,
    [int]$Epochs = 60,
    [int]$Batch = 128,
    [string]$Data = ".\data",
    [string]$Out = "",
    [string]$Device = "cuda:0",
    [double]$MinAcc = 0.50,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = "results\cifar10_r18_s$Split"
}
$logDir = Join-Path $Out "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Quote-Arg([string]$s) {
    if ($s -match '\s') { return '"' + $s + '"' }
    return $s
}
function Join-Args([string[]]$items) {
    return (($items | ForEach-Object { Quote-Arg $_ }) -join ' ')
}
$minAccStr = $MinAcc.ToString([System.Globalization.CultureInfo]::InvariantCulture)

Write-Host "== checking Python and CUDA =="
& $Python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())"
if ($LASTEXITCODE -ne 0) {
    throw "Python/torch/torchvision import failed. Run: $Python -m pip install -r requirements.txt"
}

$hpFile = Join-Path $Out "scrub_hparams.json"
if (-not (Test-Path $hpFile)) {
    Write-Host "== calibrating SCRUB on seed 0 =="
    $calArgs = @(
        "cifar_persistence.py", "--mode", "calibrate",
        "--out", $Out, "--data-dir", $Data, "--split", "$Split",
        "--epochs", "$Epochs", "--batch-size", "$Batch",
        "--device", $Device, "--min-teacher-acc", $minAccStr
    )
    & $Python @calArgs 2>&1 | Tee-Object -FilePath (Join-Path $logDir "calibrate.log")
    if ($LASTEXITCODE -ne 0) { throw "calibration failed; see $logDir\calibrate.log" }
}
else {
    Write-Host "== using existing $hpFile =="
}

Write-Host "== running $Seeds seeds on $Gpus worker(s) =="
$oldCuda = $env:CUDA_VISIBLE_DEVICES
$procs = New-Object System.Collections.Generic.List[System.Diagnostics.Process]

for ($i = 0; $i -lt $Gpus; $i++) {
    $log = Join-Path $logDir "shard$i.log"
    $err = Join-Path $logDir "shard$i.err.log"
    $runArgs = @(
        "cifar_persistence.py", "--mode", "run",
        "--out", $Out, "--data-dir", $Data, "--split", "$Split",
        "--seeds", "$Seeds", "--epochs", "$Epochs", "--batch-size", "$Batch",
        "--shard-id", "$i", "--num-shards", "$Gpus",
        "--min-teacher-acc", $minAccStr
    )
    if ($Gpus -gt 1) {
        $env:CUDA_VISIBLE_DEVICES = "$i"
        $runArgs += @("--device", "cuda:0")
    }
    else {
        $runArgs += @("--device", $Device)
    }
    Write-Host ("  starting shard {0}/{1}" -f $i, $Gpus)
    $p = Start-Process -FilePath $Python -ArgumentList (Join-Args $runArgs) `
        -RedirectStandardOutput $log -RedirectStandardError $err `
        -PassThru -NoNewWindow
    $procs.Add($p)
}

if ($null -eq $oldCuda) {
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
}
else {
    $env:CUDA_VISIBLE_DEVICES = $oldCuda
}

$failed = $false
foreach ($p in $procs) {
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        Write-Host ("  shard pid {0} failed with exit {1}" -f $p.Id, $p.ExitCode)
        $failed = $true
    }
}
if ($failed) { throw "a worker failed; inspect $logDir" }

Write-Host "== analysing =="
& $Python analyze_cifar.py --dir $Out
if ($LASTEXITCODE -ne 0) { throw "analysis failed" }
Write-Host "done: $(Join-Path $Out 'table.tex')"
