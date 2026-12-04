#!/usr/bin/env bash
# CIFAR-10 / ResNet-18 persistence experiment: calibrate, run shards, analyse.
#
#   GPUS=1 SEEDS=20 bash run_cifar.sh
#   GPUS=4 SEEDS=20 bash run_cifar.sh
#   DEVICE=cpu GPUS=1 SEEDS=1 EPOCHS=2 bash run_cifar.sh   # CPU sanity run
#
# All settings can be overridden from the environment.
set -euo pipefail

PY=${PY:-python3}
GPUS=${GPUS:-1}
SEEDS=${SEEDS:-20}
SPLIT=${SPLIT:-0}
EPOCHS=${EPOCHS:-60}
BATCH=${BATCH:-128}
DATA=${DATA:-./data}
OUT=${OUT:-results/cifar10_r18_s${SPLIT}}
DEVICE=${DEVICE:-cuda:0}
MIN_ACC=${MIN_ACC:-0.50}

mkdir -p "$OUT/logs"

if [ ! -f "$OUT/scrub_hparams.json" ]; then
  echo "== calibrating SCRUB on seed 0 =="
  $PY cifar_persistence.py --mode calibrate \
    --out "$OUT" --data-dir "$DATA" --split "$SPLIT" \
    --epochs "$EPOCHS" --batch-size "$BATCH" \
    --device "$DEVICE" --min-teacher-acc "$MIN_ACC" \
    2>&1 | tee "$OUT/logs/calibrate.log"
else
  echo "== using existing $OUT/scrub_hparams.json =="
fi

echo "== running $SEEDS seeds on $GPUS worker(s) =="
pids=()
for ((i = 0; i < GPUS; i++)); do
  if [ "$GPUS" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$i $PY cifar_persistence.py --mode run \
      --out "$OUT" --data-dir "$DATA" --split "$SPLIT" \
      --seeds "$SEEDS" --epochs "$EPOCHS" --batch-size "$BATCH" \
      --device cuda:0 --shard-id "$i" --num-shards "$GPUS" \
      --min-teacher-acc "$MIN_ACC" \
      > "$OUT/logs/shard$i.log" 2>&1 &
  else
    $PY cifar_persistence.py --mode run \
      --out "$OUT" --data-dir "$DATA" --split "$SPLIT" \
      --seeds "$SEEDS" --epochs "$EPOCHS" --batch-size "$BATCH" \
      --device "$DEVICE" --min-teacher-acc "$MIN_ACC" \
      > "$OUT/logs/shard0.log" 2>&1 &
  fi
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    echo "a worker failed; stopping the others (inspect $OUT/logs)" >&2
    for other in "${pids[@]}"; do
      kill "$other" 2>/dev/null || true
    done
    exit 1
  fi
done

echo "== analysing =="
$PY analyze_cifar.py --dir "$OUT"
echo "done: $OUT/table.tex"
