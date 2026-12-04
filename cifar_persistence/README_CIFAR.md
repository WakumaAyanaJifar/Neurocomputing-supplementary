# CIFAR-10 / ResNet-18 persistence experiment

Server code for the reduced protocol requested in the professor's T2-3: CIFAR-10 with
ResNet-18, condition B only, covering the stale student, the exact teacher, and SCRUB,
with enough seeds to make the KS test informative.

This is the same logic as `Case G` in the paper. Every component is compared with its own
counterfactual: the same pipeline retrained on `D_r` without the forget set, with independent
seeds. Nothing is compared with a fixed 0.5 threshold.

## Protocol

| Item | Value |
|---|---|
| Data | CIFAR-10 (official 10k test set) |
| D (teacher training) | 10,000 images, 1,000 per class |
| D_f (forget set) | 1,000 images, 100 per class |
| D_r | 9,000 images |
| H (non-members) | 10,000 images from the remaining training pool |
| R (distillation pool) | 10,000 images, disjoint from D and H |
| Teacher | ResNet-18 (CIFAR stem), 60 epochs, SGD 0.1, momentum 0.9, wd 5e-4, cosine, batch 128; no augmentation by default (see below) |
| Student | ResNet-18 width 0.5, 60 epochs, Adam 1e-3, temperature 4, distilled on R only |
| SCRUB | calibrated on seed 0 over lr {0.003, 0.01} x epochs {5, 10}; selected by closest retrained forget loss subject to test accuracy within 2 pp |
| Runs per seed | original teacher, exact retrain, counterfactual retrain, SCRUB, stale student, counterfactual student = 6 |
| Seeds | 20 by default (10 matches the professor's ~60-run estimate) |

**Why 20 seeds.** At n = 10 versus 10 the 5% KS critical value is about 0.61; at n = 20 it is
about 0.43. The paper's own Fashion-MNIST result was underpowered at n = 10. Twenty seeds cost
about twice as much but make a null result interpretable. Use `SEEDS=10` if the budget is fixed.

## Install

```bash
python3 -m pip install -r requirements.txt
```

Teachers are trained **without random crop/flip by default**, so that they fit `D` closely and the membership signal is not washed out; this matches the teacher design of the paper's other data sets. Pass `--augment` for the standard CIFAR recipe. Both the component and its counterfactual use the same setting.

CIFAR-10 is downloaded to `./data` on first use. On an offline server, place the extracted
`cifar-10-batches-py/` directory under `./data` (or the official `cifar-10-python.tar.gz`, which
torchvision will unpack).

## Smoke test (CPU, a few minutes)

This checks the whole pipeline on synthetic CIFAR-shaped data. Accuracies are low on purpose:
it trains for 5 epochs on 500 images, so it is a plumbing test, not a result.

Linux / Git Bash:

```bash
bash smoke.sh
```

Windows PowerShell:

```powershell
.\smoke.ps1
```

Or run the two Python commands directly:

```bash
python3 cifar_persistence.py --smoke --synthetic --mode all --device cpu --out results/smoke
python3 analyze_cifar.py --dir results/smoke
```

Expected: six components are evaluated for two seeds, `summary.json`, `table.tex`, and
`bootstrap.csv` are written, and no traceback occurs.

## Run

### Windows (PowerShell)

The form `GPUS=1 SEEDS=20 bash run_cifar.sh` is **POSIX shell syntax**. PowerShell reads
`GPUS=1` as a command name and raises `CommandNotFoundException`; it is not a problem with the
experiment. Use the native launcher:

```powershell
.\run_cifar.ps1 -Gpus 1 -Seeds 20
.\run_cifar.ps1 -Gpus 4 -Seeds 20
```

If script execution is blocked by policy:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_cifar.ps1 -Gpus 1 -Seeds 20
```

Check that CUDA is visible before a long run:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

If it prints `False`, install the CUDA build of PyTorch, or use the CPU plumbing check:
`.\run_cifar.ps1 -Gpus 1 -Seeds 1 -Epochs 1 -MinAcc 0 -Device cpu`.
Other options: `-Python py`, `-Data D:\path\to\data`, `-Out results\run1`, `-Split 1`.

### Linux / Git Bash

Single GPU:

```bash
GPUS=1 SEEDS=20 bash run_cifar.sh
```

Four GPUs (one process per GPU; seeds are sharded automatically):

```bash
GPUS=4 SEEDS=20 bash run_cifar.sh
```

All settings can be overridden:

```bash
GPUS=8 SEEDS=20 EPOCHS=60 BATCH=128 OUT=results/cifar10_r18_s0 bash run_cifar.sh
SPLIT=1 GPUS=4 SEEDS=20 bash run_cifar.sh      # a second data split
```

The script first calibrates SCRUB on seed 0 (unless `scrub_hparams.json` exists), then runs
the shards, then analyses. To run the pieces by hand:

```bash
python3 cifar_persistence.py --mode calibrate --out results/cifar10_r18 --data-dir ./data \
    --split 0 --device cuda:0 --min-teacher-acc 0.50

python3 cifar_persistence.py --mode run --out results/cifar10_r18 --data-dir ./data \
    --split 0 --seeds 20 --device cuda:0 --shard-id 0 --num-shards 1 --min-teacher-acc 0.50

python3 analyze_cifar.py --dir results/cifar10_r18
```

## Outputs

```
results/cifar10_r18_s0/
  scrub_hparams.json       selected SCRUB setting and the calibration grid
  ckpt/<tag>/              state dictionaries, keyed by protocol and seed
  seeds/seed_0.json        per-component metrics for one seed
  seeds/seed_0_margins.npz per-example margins for T2
  summary.json             aggregated means, Adv, p, bootstrap CI
  summary.csv              same, flat
  bootstrap.csv            Adv, 95% CI, raw and Holm-adjusted p
  gaps.npz                 per-seed membership gaps
  table.tex                LaTeX table ready for the manuscript
```

`table.tex` uses the same column structure as Table 11/12 in the paper. Insert it in Section 5.7
and add one paragraph with the actual numbers. Do not write the paragraph before the run.

## What to expect

The protocol is designed to reproduce three qualitative outcomes:

1. **Stale student** should remain distinguishable from its counterfactual even though the
   teacher was exactly unlearned. This is the paper's central empirical claim.
2. **Exact teacher** is the null control: its Adv should sit in the empirical null band
   (roughly 0.1–0.4 at these sample sizes) and its TPR should be near 0.05.
3. **SCRUB** is the open question. If it matches retrained forget loss and accuracy but still
   has a high Adv, the paper's "utility-preserving unlearning can leave the teacher
   distinguishable" claim extends to CIFAR-10. If its Adv is in the null band, that is a
   qualification of the digits result, not a failure of the framework, and should be reported.

The analysis prints the exact-retraining null band explicitly; values inside it are not evidence
of persistence.

## Runtime

On one A100-40GB, roughly 8–12 GPU-hours for 20 seeds (each of the 120 model trainings is a
short CIFAR run). With four GPUs, about 2–3 hours. Ten seeds is roughly half. The SCRUB
calibration adds 4 short runs.

## Resuming and changing settings

Re-running the same command resumes: completed `seeds/seed_*.json` files are skipped and
checkpoints are loaded. Checkpoints are stored under a tag derived from the training protocol;
changing epochs, learning rates, widths, or the split creates a new tag rather than silently
reusing old weights. Use `--force` to retrain.

If a teacher falls below `--min-teacher-acc` (0.50 in the shell script), the worker retries with
a lower learning rate (0.3x, twice by default) and skips the seed if it still fails.

## Troubleshooting

- **CUDA OOM**: `BATCH=64 GPUS=1 ... bash run_cifar.sh`.
- **Teacher accuracy below 0.50**: lower `LR` (pass `--lr 0.05` directly), or check that the
  data directory contains the real CIFAR-10. The retry logic will also try a lower rate.
- **No admissible SCRUB setting**: `scrub_hparams.json` records the grid. Expand it:
  `--cal-lr 0.001 0.003 0.01 0.03 --cal-epochs 5 10 20`; the closest setting is kept with a warning.
- **Disk**: six models per seed at ResNet-18 size is a few GB for 20 seeds. Add
  `--no-save-checkpoints` to a direct `--mode run` command to keep only the seed results.
- **Different data split**: `SPLIT=1` (or 2); use a separate `OUT` directory.

## Files

- `cifar_persistence.py` — training, distillation, SCRUB, tests, checkpointing.
- `analyze_cifar.py` — aggregation, Adv/CI/Holm, LaTeX table.
- `run_cifar.sh` — calibration + sharded execution + analysis.
- `requirements.txt` — dependencies.
