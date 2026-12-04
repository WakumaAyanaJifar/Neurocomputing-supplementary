#!/usr/bin/env python3
"""
CIFAR-10 / ResNet-18 persistence experiment for
"Beyond Single-Model Unlearning" (Case G, reduced server protocol).

Protocol
--------
Data: CIFAR-10.  From the 50k training images we take, per class,
      D (teacher training), H (non-members used by the tests) and
      R (disjoint pool used for distillation, condition B).
      D_f is a stratified subset of D; D_r = D \\ D_f.
      The official 10k test set is used for utility.

Components per seed:
      orig        ResNet-18 trained on D
      exact       ResNet-18 retrained on D_r
      cf          ResNet-18 retrained on D_r, independent seed (counterfactual)
      scrub       SCRUB applied to orig
      stale       student distilled from orig on R before the request
      cf_student  student distilled from cf on R (counterfactual of stale)

Tests (same definitions as the paper):
      T1  average loss-threshold membership-inference AUC (D_f vs H)
      T2  per-example calibrated TPR at 5% FPR, standardized against the
          counterfactual ensemble (LiRA-style)
      T3  two-sample KS on the membership gap across seeds; the KS statistic
          estimates Adv; p-value decides detection at alpha = 0.05

Usage
-----
Smoke test (synthetic data, CPU, a few minutes):
    python cifar_persistence.py --smoke --synthetic --out results/smoke

Calibrate SCRUB once:
    python cifar_persistence.py --mode calibrate --out results/cifar10_r18 \
        --data-dir ./data --split 0 --device cuda:0

Run one shard (for multi-GPU, launch one process per GPU):
    python cifar_persistence.py --mode run --out results/cifar10_r18 \
        --data-dir ./data --split 0 --seeds 20 --device cuda:0 \
        --shard-id 0 --num-shards 4

Then:
    python analyze_cifar.py --dir results/cifar10_r18
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
MEAN = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cosine_lr(base: float, epoch: int, total: int, warmup: int) -> float:
    if warmup > 0 and epoch < warmup:
        return base * float(epoch + 1) / float(warmup)
    t = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, max(0.0, t))))


def amp_ctx(enabled: bool):
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def optimizer_step(loss, model, opt, scaler, clip: float) -> None:
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        if clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()


def batches(n: int, bs: int, gen: torch.Generator):
    perm = torch.randperm(n, generator=gen)
    for k in range(0, n, bs):
        yield perm[k:k + bs]


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# --------------------------------------------------------------------------- data
def load_cifar(data_dir: str):
    from torchvision.datasets import CIFAR10

    tr = CIFAR10(data_dir, train=True, download=True)
    te = CIFAR10(data_dir, train=False, download=True)
    Xtr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    ytr = torch.tensor(tr.targets, dtype=torch.long)
    Xte = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    yte = torch.tensor(te.targets, dtype=torch.long)
    return Xtr, ytr, Xte, yte


def make_synthetic(n_per_class: int, seed: int):
    """Class-structured synthetic CIFAR-like data, for pipeline smoke tests."""
    g = torch.Generator().manual_seed(seed)
    n_make = max(4 * n_per_class, 80)
    protos = torch.randn(10, 3, 32, 32, generator=g)
    xs, ys = [], []
    for c in range(10):
        xs.append(protos[c][None] + 0.8 * torch.randn(n_make, 3, 32, 32, generator=g))
        ys.append(torch.full((n_make,), c, dtype=torch.long))
    X = torch.cat(xs)
    y = torch.cat(ys)
    X = ((X * 50.0 + 128.0).clamp(0, 255)).to(torch.uint8)
    n = len(X)
    perm = torch.randperm(n, generator=g)
    n_test = max(1, n // 10)
    te, tr = perm[:n_test], perm[n_test:]
    return X[tr], y[tr], X[te], y[te]


def stratified_split(y: torch.Tensor, n_per_class: int, n_forget_per_class: int, seed: int):
    yn = y.numpy()
    rng = np.random.RandomState(seed)
    D, H, R = [], [], []
    for c in range(10):
        idx = np.where(yn == c)[0]
        rng.shuffle(idx)
        need = 3 * n_per_class
        if len(idx) < need:
            raise ValueError(
                f"class {c}: need {need} training examples, found {len(idx)}. "
                "Reduce --n-per-class or use real CIFAR-10."
            )
        D.extend(idx[:n_per_class])
        H.extend(idx[n_per_class:2 * n_per_class])
        R.extend(idx[2 * n_per_class:3 * n_per_class])
    D = np.array(sorted(D), dtype=np.int64)
    H = np.array(sorted(H), dtype=np.int64)
    R = np.array(sorted(R), dtype=np.int64)
    F = []
    for c in range(10):
        dc = D[yn[D] == c]
        rng.shuffle(dc)
        F.extend(dc[:n_forget_per_class])
    F = np.array(sorted(F), dtype=np.int64)
    Dr = np.setdiff1d(D, F)
    return {k: torch.from_numpy(v) for k, v in dict(D=D, H=H, R=R, F=F, Dr=Dr).items()}


# --------------------------------------------------------------------------- models
class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.short = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.short = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.short(x)
        return F.relu(out, inplace=True)


class ResNet18(nn.Module):
    """CIFAR ResNet-18: 3x3 stem, no max-pool, four 2-block stages."""

    def __init__(self, num_classes: int = 10, width: float = 1.0):
        super().__init__()
        c = [max(8, int(64 * width)), max(16, int(128 * width)),
             max(32, int(256 * width)), max(64, int(512 * width))]
        self.in_planes = c[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, c[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make(c[0], 2, 1)
        self.layer2 = self._make(c[1], 2, 2)
        self.layer3 = self._make(c[2], 2, 2)
        self.layer4 = self._make(c[3], 2, 2)
        self.fc = nn.Linear(c[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _make(self, planes: int, blocks: int, stride: int):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# --------------------------------------------------------------------------- transforms
def normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float().div_(255.0)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random crop with 4-pixel reflection padding + horizontal flip, batched on device."""
    x = x.float()
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    b = x.size(0)
    dev = x.device
    i = torch.randint(0, 9, (b,), device=dev)
    j = torch.randint(0, 9, (b,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = i[:, None] + ar[None, :]
    cols = j[:, None] + ar[None, :]
    x = x[
        torch.arange(b, device=dev)[:, None, None, None],
        torch.arange(3, device=dev)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]
    mask = torch.rand(b, device=dev) < 0.5
    if bool(mask.any()):
        x[mask] = torch.flip(x[mask], dims=[-1])
    return x


# --------------------------------------------------------------------------- training
def train_classifier(
    X: torch.Tensor,
    y: torch.Tensor,
    args,
    seed: int,
    epochs: int,
    lr: float,
    width: float,
    tag: str,
    device: torch.device,
):
    set_seed(seed)
    model = ResNet18(width=width).to(device)
    opt = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9,
        weight_decay=args.wd, nesterov=True,
    )
    scaler = make_scaler(args.amp and device.type == "cuda")
    gen = torch.Generator().manual_seed(seed)
    n = len(X)
    t0 = time.time()
    for ep in range(epochs):
        cur_lr = cosine_lr(lr, ep, epochs, args.warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        model.train()
        total, seen = 0.0, 0
        for idx in batches(n, args.batch_size, gen):
            xb = X[idx].to(device, non_blocking=True)
            yb = y[idx].to(device, non_blocking=True)
            if args.augment:
                xb = augment(xb)
            xb = normalize(xb)
            opt.zero_grad(set_to_none=True)
            with amp_ctx(scaler.is_enabled()):
                loss = F.cross_entropy(model(xb), yb)
            optimizer_step(loss, model, opt, scaler, args.clip)
            total += float(loss.detach()) * len(idx)
            seen += len(idx)
        if args.verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(
                f"  [{tag}] epoch {ep + 1}/{epochs} loss {total / max(1, seen):.4f} "
                f"lr {cur_lr:.4f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    return model.eval()


def predict_probs(model, X, device, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            xb = normalize(X[k:k + bs].to(device))
            out.append(F.softmax(model(xb).float(), dim=1).cpu())
    return torch.cat(out)


def distill(teacher, X, args, seed: int, device: torch.device):
    set_seed(seed)
    teacher.eval()
    soft = predict_probs(teacher, X, device).to(device)
    student = ResNet18(width=args.student_width).to(device)
    opt = torch.optim.Adam(
        student.parameters(), lr=args.student_lr, weight_decay=args.wd
    )
    scaler = make_scaler(args.amp and device.type == "cuda")
    gen = torch.Generator().manual_seed(seed)
    temp = args.temp
    for ep in range(args.student_epochs):
        cur_lr = cosine_lr(args.student_lr, ep, args.student_epochs, args.warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        student.train()
        for idx in batches(len(X), args.batch_size, gen):
            xb = normalize(X[idx].to(device))
            sb = soft[idx]
            opt.zero_grad(set_to_none=True)
            with amp_ctx(scaler.is_enabled()):
                logp = F.log_softmax(student(xb) / temp, dim=1)
                loss = F.kl_div(logp, sb, reduction="batchmean") * (temp * temp)
            optimizer_step(loss, student, opt, scaler, args.clip)
        if args.verbose and (ep % 10 == 0 or ep == args.student_epochs - 1):
            print(f"  [distill] epoch {ep + 1}/{args.student_epochs}", flush=True)
    return student.eval()


def scrub_unlearn(orig, XF, yF, XR, yR, args, hp, seed: int, device: torch.device):
    """SCRUB (Kurmanji et al., 2023): min-steps on D_r, max-steps on D_f."""
    set_seed(seed)
    s = copy.deepcopy(orig).train()
    opt = torch.optim.SGD(s.parameters(), lr=hp["lr"], momentum=0.9)
    scaler = make_scaler(args.amp and device.type == "cuda")
    with torch.no_grad():
        ptF = predict_probs(orig, XF, device).to(device)
        ptR = predict_probs(orig, XR, device).to(device)
    gen = torch.Generator().manual_seed(seed)
    for ep in range(hp["epochs"]):
        s.train()
        for _ in range(hp["rsteps"]):
            idx = torch.randint(0, len(XR), (min(args.batch_size, len(XR)),), generator=gen)
            xb = normalize(XR[idx].to(device))
            opt.zero_grad(set_to_none=True)
            with amp_ctx(scaler.is_enabled()):
                out = s(xb)
                loss = (
                    F.kl_div(F.log_softmax(out, dim=1), ptR[idx], reduction="batchmean")
                    + F.cross_entropy(out, yR[idx].to(device))
                )
            optimizer_step(loss, s, opt, scaler, args.clip)
        if ep < hp["msteps"]:
            for idx in batches(len(XF), args.batch_size, gen):
                xb = normalize(XF[idx].to(device))
                opt.zero_grad(set_to_none=True)
                with amp_ctx(scaler.is_enabled()):
                    out = s(xb)
                    loss = -hp["beta"] * F.kl_div(
                        F.log_softmax(out, dim=1), ptF[idx], reduction="batchmean"
                    )
                optimizer_step(loss, s, opt, scaler, args.clip)
        if args.verbose:
            print(f"  [scrub] epoch {ep + 1}/{hp['epochs']}", flush=True)
    return s.eval()


# --------------------------------------------------------------------------- measurement
def predict_logits(model, X, device, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            xb = normalize(X[k:k + bs].to(device))
            out.append(model(xb).float().cpu())
    return torch.cat(out)


def margin(logits, labels):
    zy = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.clone()
    other[torch.arange(len(labels)), labels] = -float("inf")
    return (zy - torch.logsumexp(other, dim=1)).numpy()


def evaluate(model, split, device):
    XF, yF = split["F"], split["Fy"]
    XH, yH = split["H"], split["Hy"]
    XT, yT = split["T"], split["Ty"]
    oF = predict_logits(model, XF, device).double()
    oH = predict_logits(model, XH, device).double()
    oT = predict_logits(model, XT, device)
    oF = torch.nan_to_num(oF, 0.0, 1e4, -1e4)
    oH = torch.nan_to_num(oH, 0.0, 1e4, -1e4)
    lf = F.cross_entropy(oF, yF, reduction="none").numpy()
    lh = F.cross_entropy(oH, yH, reduction="none").numpy()
    auc = roc_auc_score(
        np.r_[np.ones(len(lf)), np.zeros(len(lh))],
        -np.r_[lf, lh],
    )
    return (
        dict(
            acc=float((oT.argmax(1) == yT).float().mean()),
            facc=float((oF.argmax(1) == yF).float().mean()),
            floss=float(lf.mean()),
            auc=float(auc),
            gap=float(lh.mean() - lf.mean()),
        ),
        margin(oF, yF),
        margin(oH, yH),
    )


# --------------------------------------------------------------------------- checkpoints
def ckpt_path(args, role: str, seed: int, suffix: str = "") -> str:
    return os.path.join(args.out, "ckpt", args.ckpt_tag, f"{role}_s{seed}{suffix}.pt")


def load_state(model, path: str):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def save_state(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def get_teacher(role, X, y, args, seed, width, device, lr=None, suffix=""):
    lr = args.lr if lr is None else lr
    path = ckpt_path(args, role, seed, suffix)
    model = ResNet18(width=width).to(device)
    if os.path.exists(path) and not args.force:
        try:
            return load_state(model, path)
        except Exception as exc:  # shape mismatch after a config change
            print(f"  ! could not load {path} ({exc}); retraining", flush=True)
    model = train_classifier(X, y, args, seed, args.epochs, lr, width, role, device)
    if args.save_checkpoints:
        save_state(model, path)
    return model


def ensure_teacher(role, X, y, args, seed, width, split, device, required=True, retries=None):
    """Train/load a teacher and retry with a lower lr if it collapsed."""
    last = None
    retries = args.teacher_retries if retries is None else retries
    for attempt in range(retries + 1):
        lr = args.lr * (args.teacher_retry_decay ** attempt)
        suffix = "" if attempt == 0 else f"_lr{lr:.4g}"
        model = get_teacher(role, X, y, args, seed, width, device, lr=lr, suffix=suffix)
        metr = evaluate(model, split, device)[0]
        last = metr["acc"]
        print(f"  [{role}] test acc={metr['acc']:.4f} (lr={lr:.4g}, attempt {attempt + 1})",
              flush=True)
        if metr["acc"] >= args.min_teacher_acc:
            return model
        print(f"  ! {role} accuracy {metr['acc']:.4f} below --min-teacher-acc; retrying",
              flush=True)
    msg = (f"{role} teacher failed to reach --min-teacher-acc "
           f"({args.min_teacher_acc:.3f}); last accuracy {last:.3f}.")
    if required:
        raise SystemExit(msg)
    print(f"  ! {msg} Skipping this seed.", flush=True)
    return None


def get_scrub(orig, XF, yF, XR, yR, args, hp, seed, device):
    suffix = (f"_lr{hp['lr']}_e{hp['epochs']}_m{hp['msteps']}"
              f"_r{hp['rsteps']}_b{hp['beta']}")
    path = ckpt_path(args, "scrub", seed, suffix)
    model = ResNet18(width=args.teacher_width).to(device)
    if os.path.exists(path) and not args.force:
        try:
            return load_state(model, path)
        except Exception as exc:
            print(f"  ! could not load {path} ({exc}); retraining", flush=True)
    model = scrub_unlearn(orig, XF, yF, XR, yR, args, hp, seed, device)
    if args.save_checkpoints:
        save_state(model, path)
    return model


def get_student(role, teacher, X, args, seed, device):
    path = ckpt_path(args, role, seed)
    model = ResNet18(width=args.student_width).to(device)
    if os.path.exists(path) and not args.force:
        try:
            return load_state(model, path)
        except Exception as exc:
            print(f"  ! could not load {path} ({exc}); retraining", flush=True)
    model = distill(teacher, X, args, seed, device)
    if args.save_checkpoints:
        save_state(model, path)
    return model


# --------------------------------------------------------------------------- calibration / run
def protocol_signature(args):
    keys = ["split", "epochs", "student_epochs", "n_per_class", "n_forget_per_class",
            "teacher_width", "student_width", "temp", "batch_size", "lr", "student_lr",
            "wd", "augment", "scrub_msteps", "scrub_rsteps", "scrub_beta"]
    return {k: getattr(args, k) for k in keys}


def calibrate(args, split, device):
    os.makedirs(args.out, exist_ok=True)
    print("[calibrate] training the original and counterfactual teachers", flush=True)
    orig = ensure_teacher("orig", split["D"], split["yD"], args,
                          args.seed_base, args.teacher_width, split, device)
    cf = ensure_teacher("cf", split["Dr"], split["yDr"], args,
                        args.seed_base + 2000, args.teacher_width, split, device,
                        retries=0)
    target = evaluate(cf, split, device)[0]
    if target["acc"] < args.min_teacher_acc:
        raise SystemExit(
            f"retrained teacher accuracy {target['acc']:.3f} is below "
            f"--min-teacher-acc {args.min_teacher_acc:.3f}; lower --lr or check the data."
        )
    print(f"[calibrate] retrained target: acc={target['acc']:.4f} floss={target['floss']:.4f}",
          flush=True)

    rows = []
    for lr in args.cal_lr:
        for epochs in args.cal_epochs:
            hp = dict(lr=lr, epochs=epochs, msteps=args.scrub_msteps,
                      rsteps=args.scrub_rsteps, beta=args.scrub_beta)
            t0 = time.time()
            m = scrub_unlearn(orig, split["F"], split["Fy"], split["R"], split["yR"],
                              args, hp, args.seed_base + 3000, device)
            metr = evaluate(m, split, device)[0]
            ok = bool(metr["acc"] >= target["acc"] - args.cal_acc_tol)
            score = abs(math.log(metr["floss"] + 1e-9) - math.log(target["floss"] + 1e-9))
            row = dict(hp=hp, floss=metr["floss"], acc=metr["acc"], ok=ok,
                       score=score, seconds=round(time.time() - t0, 1))
            rows.append(row)
            print(f"[calibrate] lr={lr:<6g} epochs={epochs:<2d} "
                  f"floss={metr['floss']:.4f} acc={metr['acc']:.4f} ok={ok} "
                  f"score={score:.3f} ({row['seconds']}s)", flush=True)
    usable = [r for r in rows if r["ok"]]
    best = min(usable or rows, key=lambda r: r["score"])
    out = dict(hp=best["hp"], target=dict(acc=target["acc"], floss=target["floss"]),
               grid=rows, protocol=protocol_signature(args))
    with open(os.path.join(args.out, "scrub_hparams.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[calibrate] selected {best['hp']}", flush=True)
    if not usable:
        print("[calibrate] WARNING: no setting met the accuracy constraint; "
              "the closest setting was kept", flush=True)


def run(args, split, device):
    hp_file = os.path.join(args.out, "scrub_hparams.json")
    if not os.path.exists(hp_file):
        raise SystemExit(f"{hp_file} not found. Run --mode calibrate first, or see run_cifar.sh.")
    with open(hp_file) as f:
        hp = json.load(f)
    if hp.get("protocol") != protocol_signature(args):
        raise SystemExit(
            "scrub_hparams.json was produced with a different protocol; "
            "delete it or re-run --mode calibrate."
        )

    seeds = [s for s in range(args.seeds) if s % args.num_shards == args.shard_id]
    if not seeds:
        print(f"[run] shard {args.shard_id}/{args.num_shards}: no seeds", flush=True)
        return
    os.makedirs(os.path.join(args.out, "seeds"), exist_ok=True)
    print(f"[run] shard {args.shard_id}/{args.num_shards}: seeds {seeds}", flush=True)

    for s in seeds:
        seed_json = os.path.join(args.out, "seeds", f"seed_{s}.json")
        if os.path.exists(seed_json) and not args.force:
            print(f"[run] seed {s}: already done", flush=True)
            continue
        t0 = time.time()
        base = args.seed_base + s
        print(f"[run] seed {s} (model seeds {base}..{base + 5000})", flush=True)

        orig = ensure_teacher("orig", split["D"], split["yD"], args,
                              base, args.teacher_width, split, device, required=False)
        if orig is None:
            continue
        exact = ensure_teacher("exact", split["Dr"], split["yDr"], args,
                               base + 1000, args.teacher_width, split, device,
                               required=False, retries=0)
        if exact is None:
            continue
        cf = ensure_teacher("cf", split["Dr"], split["yDr"], args,
                            base + 2000, args.teacher_width, split, device,
                            required=False, retries=0)
        if cf is None:
            continue
        scrub = get_scrub(orig, split["F"], split["Fy"], split["R"], split["yR"],
                          args, hp["hp"], base + 3000, device)
        stale = get_student("stale", orig, split["R"], args, base + 4000, device)
        cf_student = get_student("cf_student", cf, split["R"], args, base + 5000, device)

        comps, margins = {}, {}
        for name, model in [("orig", orig), ("exact", exact), ("cf", cf),
                            ("scrub", scrub), ("stale", stale),
                            ("cf_student", cf_student)]:
            metr, mf, mh = evaluate(model, split, device)
            comps[name] = metr
            margins[f"{name}_mf"] = mf
            margins[f"{name}_mh"] = mh
            print(f"  {name:11s} acc={metr['acc']:.4f} facc={metr['facc']:.4f} "
                  f"floss={metr['floss']:.4f} auc={metr['auc']:.4f} "
                  f"gap={metr['gap']:+.4f}", flush=True)

        payload = dict(seed=s, split=args.split, components=comps,
                       config=protocol_signature(args), hparams=hp["hp"])
        with open(seed_json, "w") as f:
            json.dump(jsonable(payload), f, indent=2)
        np.savez_compressed(os.path.join(args.out, "seeds", f"seed_{s}_margins.npz"),
                            **margins)
        print(f"[run] seed {s} done in {time.time() - t0:.0f}s", flush=True)
        del orig, exact, cf, scrub, stale, cf_student
        if device.type == "cuda":
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(description="CIFAR-10/ResNet-18 persistence experiment")
    p.add_argument("--mode", choices=["calibrate", "run", "all"], default="run")
    p.add_argument("--out", default="results/cifar10_r18")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--student-epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--student-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--temp", type=float, default=4.0)
    p.add_argument("--teacher-width", type=float, default=1.0)
    p.add_argument("--student-width", type=float, default=0.5)
    p.add_argument("--n-per-class", type=int, default=1000)
    p.add_argument("--n-forget-per-class", type=int, default=100)
    p.add_argument("--scrub-lr", type=float, default=0.01)
    p.add_argument("--scrub-epochs", type=int, default=10)
    p.add_argument("--scrub-msteps", type=int, default=6)
    p.add_argument("--scrub-rsteps", type=int, default=5)
    p.add_argument("--scrub-beta", type=float, default=5.0)
    p.add_argument("--cal-lr", type=float, nargs="+", default=[0.003, 0.01])
    p.add_argument("--cal-epochs", type=int, nargs="+", default=[5, 10])
    p.add_argument("--cal-acc-tol", type=float, default=0.02)
    p.add_argument("--min-teacher-acc", type=float, default=0.0)
    p.add_argument("--teacher-retries", type=int, default=2)
    p.add_argument("--teacher-retry-decay", type=float, default=0.3)
    p.add_argument("--augment", action="store_true", default=False)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--save-checkpoints", action="store_true", default=True)
    p.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p


def apply_smoke(args):
    args.synthetic = True
    args.n_per_class = 50
    args.n_forget_per_class = 5
    args.epochs = 5
    args.student_epochs = 5
    args.lr = 0.05
    args.student_lr = 1e-3
    args.warmup = 1
    args.num_shards = 1
    args.shard_id = 0
    args.seeds = 2
    args.batch_size = 64
    args.teacher_width = 0.5
    args.student_width = 0.25
    args.cal_lr = [0.01]
    args.cal_epochs = [2]
    args.scrub_epochs = 2
    args.scrub_msteps = 1
    args.scrub_rsteps = 2
    args.verbose = True
    if args.out == "results/cifar10_r18":
        args.out = "results/smoke"


def main():
    args = build_parser().parse_args()
    if args.smoke:
        apply_smoke(args)
    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        raise SystemExit("--shard-id must be in [0, --num-shards)")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if device.type == "cpu":
        args.amp = False

    args.ckpt_tag = hashlib.md5(
        json.dumps(protocol_signature(args), sort_keys=True).encode()
    ).hexdigest()[:8]
    print(f"[main] mode={args.mode} device={device} out={args.out} ckpt={args.ckpt_tag}", flush=True)
    if args.synthetic:
        Xtr, ytr, Xte, yte = make_synthetic(args.n_per_class, seed=args.split)
    else:
        Xtr, ytr, Xte, yte = load_cifar(args.data_dir)
    idx = stratified_split(ytr, args.n_per_class, args.n_forget_per_class, args.split)
    print(f"[main] |D|={len(idx['D'])} |D_f|={len(idx['F'])} |D_r|={len(idx['Dr'])} "
          f"|H|={len(idx['H'])} |R|={len(idx['R'])} |test|={len(Xte)}", flush=True)

    split = dict(
        D=Xtr[idx["D"]], yD=ytr[idx["D"]],
        Dr=Xtr[idx["Dr"]], yDr=ytr[idx["Dr"]],
        F=Xtr[idx["F"]], Fy=ytr[idx["F"]],
        H=Xtr[idx["H"]], Hy=ytr[idx["H"]],
        R=Xtr[idx["R"]], yR=ytr[idx["R"]],
        T=Xte, Ty=yte,
    )

    if args.mode in ("calibrate", "all"):
        calibrate(args, split, device)
    if args.mode in ("run", "all"):
        run(args, split, device)


if __name__ == "__main__":
    main()
