#!/usr/bin/env bash
# CPU plumbing test on synthetic CIFAR-shaped data (a few minutes).
set -euo pipefail
PY=${PY:-python3}
OUT=${OUT:-results/smoke}

$PY cifar_persistence.py --smoke --synthetic --mode all --device cpu --out "$OUT"
$PY analyze_cifar.py --dir "$OUT"
