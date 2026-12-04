#!/usr/bin/env python3
"""
Aggregate the CIFAR-10/ResNet-18 shards produced by cifar_persistence.py.

Computes, for every component, the same three tests as the paper:
  T1  mean average membership-inference AUC (and the counterfactual's AUC)
  T2  per-example calibrated TPR at 5% FPR against the counterfactual ensemble
  T3  two-sample KS on the membership gap across seeds (Adv), with a bootstrap CI
      and Holm correction across the table rows.

Writes summary.json, summary.csv, gaps.npz, bootstrap.csv and table.tex.

Usage:
    python analyze_cifar.py --dir results/cifar10_r18
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy.stats import ks_2samp

PAIRS = [
    ("Original (before request)", "orig", "cf"),
    ("Exact teacher (retrained)", "exact", "cf"),
    ("SCRUB teacher", "scrub", "cf"),
    ("Stale student", "stale", "cf_student"),
]


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def bootstrap_ci(a, b, n_boot: int, rng: np.random.Generator):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.empty(n_boot)
    for i in range(n_boot):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)
        out[i] = ks_stat(aa, bb)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def per_example_tpr(comp: str, ref: str, margins: list[dict], fpr=0.05) -> float:
    cf_mf = np.stack([m[f"{ref}_mf"] for m in margins])
    cf_mh = np.stack([m[f"{ref}_mh"] for m in margins])
    zf = np.concatenate([
        (m[f"{comp}_mf"] - cf_mf.mean(0)) / (cf_mf.std(0) + 1e-6) for m in margins
    ])
    zh = np.concatenate([
        (m[f"{comp}_mh"] - cf_mh.mean(0)) / (cf_mh.std(0) + 1e-6) for m in margins
    ])
    return float((zf > np.quantile(zh, 1.0 - fpr)).mean())


def load_run(run_dir: str):
    files = sorted(glob.glob(os.path.join(run_dir, "seeds", "seed_*.json")))
    if not files:
        raise SystemExit(f"no seed_*.json files under {run_dir}/seeds")
    payloads, margins = [], []
    for f in files:
        with open(f) as fh:
            payloads.append(json.load(fh))
        npz = np.load(os.path.join(run_dir, "seeds", f"seed_{payloads[-1]['seed']}_margins.npz"))
        margins.append({k: npz[k] for k in npz.files})
    order = np.argsort([p["seed"] for p in payloads])
    payloads = [payloads[i] for i in order]
    margins = [margins[i] for i in order]
    return payloads, margins


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    payloads, margins = load_run(args.dir)
    n = len(payloads)
    rng = np.random.default_rng(args.seed)
    print(f"{args.dir}: {n} seeds, split {payloads[0]['split']}")

    rows = []
    for label, comp, ref in PAIRS:
        if comp not in payloads[0]["components"] or ref not in payloads[0]["components"]:
            print(f"skip {label}: missing component")
            continue
        cms = [p["components"][comp] for p in payloads]
        rms = [p["components"][ref] for p in payloads]
        gap_a = np.array([m["gap"] for m in cms])
        gap_b = np.array([m["gap"] for m in rms])
        ks = ks_2samp(gap_a, gap_b)
        lo, hi = bootstrap_ci(gap_a, gap_b, args.n_boot, rng)
        rows.append(dict(
            label=label, comp=comp, ref=ref,
            acc=float(np.mean([m["acc"] for m in cms])),
            acc_sd=float(np.std([m["acc"] for m in cms])),
            facc=float(np.mean([m["facc"] for m in cms])),
            facc_ref=float(np.mean([m["facc"] for m in rms])),
            auc=float(np.mean([m["auc"] for m in cms])),
            auc_ref=float(np.mean([m["auc"] for m in rms])),
            tpr5=per_example_tpr(comp, ref, margins),
            gap=float(gap_a.mean()),
            adv=float(ks.statistic),
            p=float(ks.pvalue),
            ci_lo=lo, ci_hi=hi,
        ))

    p_adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, p_adj):
        r["p_holm"] = float(pa)
        r["det"] = bool(pa < args.alpha)

    rows.sort(key=lambda r: ["Original (before request)", "Exact teacher (retrained)",
                             "SCRUB teacher", "Stale student"].index(r["label"]))

    print(f"\n{'Component':28s} {'acc':>6s} {'facc':>12s} {'AUC':>12s} "
          f"{'TPR5':>5s} {'Adv':>5s} {'95% CI':>14s} {'p_holm':>8s} det")
    for r in rows:
        print(f"{r['label']:28s} {r['acc']:6.3f} "
              f"{r['facc']:.3f} ({r['facc_ref']:.3f}) "
              f"{r['auc']:.3f} ({r['auc_ref']:.3f}) "
              f"{r['tpr5']:5.2f} {r['adv']:5.2f} "
              f"[{r['ci_lo']:.2f},{r['ci_hi']:.2f}] "
              f"{r['p_holm']:8.3f} {'yes' if r['det'] else 'no'}")

    exact = next((r for r in rows if r["comp"] == "exact"), None)
    if exact:
        print(f"\nNull band (exact retraining): Adv={exact['adv']:.2f} "
              f"[{exact['ci_lo']:.2f},{exact['ci_hi']:.2f}], p={exact['p']:.3f}. "
              "Values in this band are not evidence of persistence.")

    with open(os.path.join(args.dir, "summary.json"), "w") as f:
        json.dump(dict(n_seeds=n, split=payloads[0]["split"], rows=rows), f, indent=2)

    with open(os.path.join(args.dir, "bootstrap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["component", "adv", "ci_lo", "ci_hi", "p", "p_holm", "det"])
        for r in rows:
            w.writerow([r["comp"], r["adv"], r["ci_lo"], r["ci_hi"], r["p"], r["p_holm"],
                        int(r["det"])])

    with open(os.path.join(args.dir, "summary.csv"), "w", newline="") as f:
        keys = ["label", "comp", "acc", "acc_sd", "facc", "facc_ref", "auc", "auc_ref",
                "tpr5", "gap", "adv", "ci_lo", "ci_hi", "p", "p_holm", "det"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})

    gaps = {}
    for r in rows:
        gaps[r["comp"]] = np.array([p["components"][r["comp"]]["gap"] for p in payloads])
        gaps[r["ref"]] = np.array([p["components"][r["ref"]]["gap"] for p in payloads])
    np.savez_compressed(os.path.join(args.dir, "gaps.npz"), **gaps)

    cap = (f"CIFAR-10 / ResNet-18 results ({n} seeds, split {payloads[0]['split']}). "
           "Values in parentheses belong to the component's own counterfactual. "
           "Det.: Holm-adjusted $p<0.05$.")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{{cap}}}",
        r"\label{tab:cifar}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Component} & \textbf{Test acc.} & \textbf{Forget acc. (cf)} & "
        r"\textbf{AUC, T1 (cf)} & \textbf{TPR, T2} & "
        r"$\widehat{\mathrm{Adv}}$, T3 [95\% CI] & $p_{\mathrm{Holm}}$ & \textbf{Det.} \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['label']} & {r['acc']:.3f} & {r['facc']:.3f} ({r['facc_ref']:.3f}) & "
            f"{r['auc']:.3f} ({r['auc_ref']:.3f}) & {r['tpr5']:.2f} & "
            f"{r['adv']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] & "
            f"{r['p_holm']:.3f} & {'yes' if r['det'] else 'no'} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(os.path.join(args.dir, "table.tex"), "w") as f:
        f.write("\n".join(lines))
    print(f"\nwrote {args.dir}/summary.json, summary.csv, bootstrap.csv, gaps.npz, table.tex")


if __name__ == "__main__":
    main()
