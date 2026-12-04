# CPU plumbing test on synthetic CIFAR-shaped data (a few minutes).
param(
    [string]$Python = "python",
    [string]$Out = "results\smoke"
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

& $Python cifar_persistence.py --smoke --synthetic --mode all --device cpu --out $Out
if ($LASTEXITCODE -ne 0) { throw "smoke run failed" }

& $Python analyze_cifar.py --dir $Out
if ($LASTEXITCODE -ne 0) { throw "analysis failed" }
Write-Host "done: $(Join-Path $Out 'table.tex')"
