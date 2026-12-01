"""DS330 controlled SWA study: CIFAR-10 / CIFAR-style ResNet-20.

Paper: Izmailov et al., 'Averaging Weights Leads to Wider Optima and Better
Generalization'. This is an educational, reduced-scale experiment, NOT an exact
replication of the paper's larger architectures.

Training methods per seed:
  A: conventional decaying-learning-rate SGD (final checkpoint)
  B: constant-LR SGD (final checkpoint)
  C: constant-LR SWA (equal-weight checkpoint average)
  D: cyclical-LR SGD (final checkpoint)
  E: cyclical-LR SWA (equal-weight checkpoint average)

Only three continuation trajectories are trained. B/C and D/E share their
respective trajectories. Every branch starts from the SAME warmup model and
optimizer momentum state. Train/test separation is enforced by CLI subcommands.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim.swa_utils import update_bn
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
METHODS = ("A_standard_sgd", "B_constant_sgd", "C_constant_swa", "D_cyclic_sgd", "E_cyclic_swa")


class TransformSubset(Dataset):
    """One underlying image pool with independent train/eval transforms."""
    def __init__(self, base: Dataset, indices: Sequence[int], transform):
        self.base = base
        self.indices = list(map(int, indices))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.base[self.indices[i]]
        return self.transform(img), int(label)


class ShortcutA(nn.Module):
    """Original CIFAR ResNet option A: strided identity then zero-pad channels."""
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        if out_channels < in_channels or (out_channels - in_channels) % 2:
            raise ValueError("Invalid option-A shortcut channels")
        self.stride = stride
        self.pad = (out_channels - in_channels) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride != 1:
            x = x[:, :, ::self.stride, ::self.stride]
        if self.pad:
            x = F.pad(x, (0, 0, 0, 0, self.pad, self.pad))
        return x


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = nn.Identity() if stride == 1 and in_channels == channels else ShortcutA(in_channels, channels, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + self.shortcut(x))


class CIFARResNet20(nn.Module):
    """CIFAR ResNet-20: 6n+2 layers, n=3 basic blocks/stage, option A."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.stage1 = self._stage(16, n=3, stride=1)
        self.stage2 = self._stage(32, n=3, stride=2)
        self.stage3 = self._stage(64, n=3, stride=2)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        self.apply(self._initialize)

    def _stage(self, channels: int, n: int, stride: int):
        blocks = [BasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        blocks.extend(BasicBlock(channels, channels) for _ in range(n - 1))
        return nn.Sequential(*blocks)

    @staticmethod
    def _initialize(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn(self.conv(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.fc(torch.flatten(self.avg(x), 1))


@dataclass(frozen=True)
class Config:
    epochs: int = 120
    warmup_epochs: int = 90
    cycle_epochs: int = 3
    batch_size: int = 128
    initial_lr: float = 0.1
    constant_lr: float = 0.01
    cycle_high: float = 0.019
    cycle_low: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 0.0005
    val_size: int = 5000
    split_seed: int = 2026
    primary_k: int = 10
    smoke: bool = False

    def validate(self):
        if not (0 < self.warmup_epochs < self.epochs):
            raise ValueError("Need 0 < warmup_epochs < epochs")
        continuation = self.epochs - self.warmup_epochs
        if self.cycle_epochs < 1 or continuation % self.cycle_epochs != 0:
            raise ValueError("Continuation must be a whole number of cycles")
        if self.primary_k < 1 or self.primary_k > continuation // self.cycle_epochs:
            raise ValueError("primary_k exceeds number of available cycle checkpoints")
        if self.batch_size < 2 or self.cycle_low <= 0 or self.cycle_high < self.cycle_low:
            raise ValueError("Invalid batch size or cycle bounds")
        if self.constant_lr <= 0 or self.initial_lr <= 0:
            raise ValueError("Learning rates must be positive")
        if not (0 <= self.momentum < 1):
            raise ValueError("Momentum must be in [0, 1)")


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            name = "mps"
        elif torch.cuda.is_available():
            name = "cuda"
        else:
            name = "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable: check your macOS/PyTorch installation")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def epoch_seed(seed: int, epoch: int) -> int:
    # Same minibatch ordering and augmentation RNG across all continuation branches.
    return (seed * 100_003 + epoch * 1009 + 71) % (2**31 - 1)


def stratified_indices(labels: Sequence[int], val_size: int, seed: int):
    """Fixed disjoint split; class-balanced on CIFAR-10 where each class has 5000."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, y in enumerate(labels):
        groups.setdefault(int(y), []).append(i)
    classes = sorted(groups)
    n = len(labels)
    if not (0 < val_size < n):
        raise ValueError("val_size must be strictly between 0 and dataset size")
    ideal = {y: val_size * len(groups[y]) / n for y in classes}
    quota = {y: int(math.floor(ideal[y])) for y in classes}
    remaining = val_size - sum(quota.values())
    for y in sorted(classes, key=lambda c: (-(ideal[c] - quota[c]), c))[:remaining]:
        quota[y] += 1
    tr, va = [], []
    for y in classes:
        ids = np.asarray(groups[y], dtype=np.int64)
        rng.shuffle(ids)
        va.extend(ids[:quota[y]].tolist())
        tr.extend(ids[quota[y]:].tolist())
    rng.shuffle(tr)
    rng.shuffle(va)
    assert len(tr) + len(va) == n and set(tr).isdisjoint(va)
    return tr, va


def transforms_for_cifar():
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_t = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    plain_t = transforms.Compose([transforms.ToTensor(), normalize])
    return train_t, plain_t


def build_datasets(data_root: Path, cfg: Config):
    train_t, plain_t = transforms_for_cifar()
    if cfg.smoke:
        # Strictly for tests. THESE RESULTS ARE NOT SCIENTIFIC EVIDENCE.
        pool = datasets.FakeData(size=96, image_size=(3, 32, 32), num_classes=10, random_offset=2026)
        test_pool = datasets.FakeData(size=32, image_size=(3, 32, 32), num_classes=10, random_offset=9000)
        labels = [pool[i][1] for i in range(len(pool))]
        test_ds = TransformSubset(test_pool, list(range(len(test_pool))), plain_t)
    else:
        pool = datasets.CIFAR10(str(data_root), train=True, download=True, transform=None)
        test_ds = datasets.CIFAR10(str(data_root), train=False, download=True, transform=plain_t)
        labels = pool.targets
    tr, va = stratified_indices(labels, cfg.val_size, cfg.split_seed)
    return (TransformSubset(pool, tr, train_t), TransformSubset(pool, tr, plain_t), TransformSubset(pool, va, plain_t), test_ds, tr, va)


def loader(ds, batch_size: int, shuffle=False, seed=0):
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False, generator=generator)


def standard_lr(progress_epochs: float, epochs: int, initial_lr: float) -> float:
    """Appendix A.1: 0-.5B flat, .5-.9B linear to .01*initial, .9-1B flat."""
    if progress_epochs < 0.5 * epochs:
        return initial_lr
    if progress_epochs < 0.9 * epochs:
        fraction = (progress_epochs - 0.5 * epochs) / (0.4 * epochs)
        return initial_lr * (1.0 - 0.99 * fraction)
    return initial_lr * 0.01


def cyclic_lr(phase_step_zero_based: int, cycle_steps: int, high: float, low: float) -> float:
    """Paper Section 3.1: alpha=(1-t)*high+t*low; t=(i mod c +1)/c.

    Takes a zero-based phase_step so the first step in each cycle has t=1/c.
    """
    t = ((phase_step_zero_based % cycle_steps) + 1) / cycle_steps
    return (1.0 - t) * high + t * low


def train_epoch(model, optimizer, train_ds, cfg, device, seed, epoch, kind, steps_per_epoch):
    model.train()
    es = epoch_seed(seed, epoch)
    set_seed(es)
    data = loader(train_ds, cfg.batch_size, shuffle=True, seed=es)
    if len(data) != steps_per_epoch:
        raise RuntimeError("Training loader step count changed")
    total_loss, correct, total = 0.0, 0, 0
    for batch_i, (images, labels) in enumerate(data):
        global_step = (epoch - 1) * steps_per_epoch + batch_i
        if kind == "standard":
            lr = standard_lr(global_step / steps_per_epoch, cfg.epochs, cfg.initial_lr)
        elif kind == "constant":
            lr = cfg.constant_lr
        elif kind == "cyclic":
            phase_step = (epoch - cfg.warmup_epochs - 1) * steps_per_epoch + batch_i
            cycle_steps = cfg.cycle_epochs * steps_per_epoch
            lr = cyclic_lr(phase_step, cycle_steps, cfg.cycle_high, cfg.cycle_low)
        else:
            raise ValueError(f"Unknown training branch: {kind}")
        for group in optimizer.param_groups:
            group["lr"] = lr
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        bs = labels.numel()
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == labels).sum().item()
        total += bs
    return {"epoch": epoch, "branch": kind, "augmented_train_loss": total_loss / total,
            "augmented_train_accuracy": 100 * correct / total, "lr_last": lr}


def cpu_state(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def safe_torch_load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".temporary")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".temporary")
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("Cannot write empty rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".temporary")
    fields = list(rows[0].keys())
    with open(tmp, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def get_optimizer(model, cfg):
    return torch.optim.SGD(model.parameters(), lr=cfg.initial_lr, momentum=cfg.momentum,
                           weight_decay=cfg.weight_decay)


def run_phase(kind, start_epoch, end_epoch, initial_checkpoint, phase_dir, train_ds, cfg, device, seed):
    """Resumable at epoch boundaries. Epoch-scoped RNG preserves augmentation/order."""
    phase_dir.mkdir(parents=True, exist_ok=True)
    model = CIFARResNet20().to(device)
    opt = get_optimizer(model, cfg)
    latest_file = phase_dir / "latest.pt"
    if latest_file.exists():
        state = safe_torch_load(latest_file)
        completed = int(state["completed_epoch"])
        if completed < start_epoch - 1 or completed > end_epoch:
            raise ValueError("Existing latest checkpoint not valid for phase")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        total_seconds = float(state["train_seconds"])
    else:
        if initial_checkpoint is not None:
            parent = safe_torch_load(initial_checkpoint)
            model.load_state_dict(parent["model"])
            opt.load_state_dict(parent["optimizer"])
        completed = start_epoch - 1
        total_seconds = 0.0
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    for epoch in range(completed + 1, end_epoch + 1):
        t0 = time.perf_counter()
        metrics = train_epoch(model, opt, train_ds, cfg, device, seed, epoch, kind, steps_per_epoch)
        total_seconds += time.perf_counter() - t0
        snapshot = (kind == "constant" or (kind == "cyclic" and (epoch - cfg.warmup_epochs) % cfg.cycle_epochs == 0))
        if snapshot:
            atomic_torch_save(cpu_state(model), phase_dir / f"weights_epoch_{epoch:03d}.pt")
        atomic_torch_save({"completed_epoch": epoch, "model": cpu_state(model),
                           "optimizer": opt.state_dict(), "train_seconds": total_seconds}, latest_file)
        with open(phase_dir / "history.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(metrics) + "\n")
        print(f"seed={seed} {kind:8s} epoch={epoch:3d}/{end_epoch} "
              f"train_loss={metrics['augmented_train_loss']:.4f} "
              f"train_acc={metrics['augmented_train_accuracy']:.2f}% lr={metrics['lr_last']:.6f}", flush=True)
    return latest_file, total_seconds


def average_states_fast(paths: Sequence[Path]) -> dict[str, torch.Tensor]:
    """Replay the paper's equal-weight running average across saved checkpoints.

    w_avg <- (n*w_avg + w_new)/(n+1). Only trainable parameters are
    averaged, including BatchNorm gamma/beta. BN running statistics are NOT
    averaged: the newest buffers are placeholders until update_bn() runs.
    Saving small ResNet-20 epoch snapshots makes window ablations possible
    without rerunning SGD; it uses extra disk unlike fully online SWA.
    """
    if not paths:
        raise ValueError("Cannot average zero checkpoints")
    param_names = set(dict(CIFARResNet20().named_parameters()))
    average = {}
    latest = None
    for count, path in enumerate(paths):
        latest = safe_torch_load(Path(path))
        for name in param_names:
            value = latest[name].to(dtype=torch.float64)
            if count == 0:
                average[name] = value.clone()
            else:
                # Stable float64 replay of the paper's running SWA recurrence.
                average[name].mul_(count / (count + 1)).add_(value / (count + 1))
    assert latest is not None
    for name in param_names:
        latest[name] = average[name].to(dtype=latest[name].dtype)
    return latest


def recalibrate_bn(model, calibration_loader, device):
    """Official PyTorch SWA convention: new BN stats from TRAINING INPUTS ONLY.

    This does NOT update trainable parameters, and uses plain (not augmented)
    training images. All main models receive the same BN recalibration protocol.
    """
    params_before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    t0 = time.perf_counter()
    update_bn(calibration_loader, model, device=device)
    seconds = time.perf_counter() - t0
    for name, p in model.named_parameters():
        if not torch.equal(params_before[name], p.detach().cpu()):
            raise AssertionError(f"BN recalibration modified learned parameter {name}")
    return seconds


@torch.inference_mode()
def evaluate(model, data_loader, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "accuracy_pct": 100.0 * correct / total, "n": total}


def model_from_state(state, device):
    model = CIFARResNet20().to(device)
    model.load_state_dict(state)
    return model


def candidates_for_seed(seed_dir: Path, cfg: Config):
    warmup = cfg.warmup_epochs
    last = cfg.epochs
    const_dir = seed_dir / "constant"
    cyclic_dir = seed_dir / "cyclic"
    # Paper convention: constant LR checkpoints every epoch; cyclic LR at cycle minima.
    const_all_epochs = list(range(warmup + 1, last + 1))
    cycle_epochs = list(range(warmup + cfg.cycle_epochs, last + 1, cfg.cycle_epochs))
    const_all = [const_dir / f"weights_epoch_{e:03d}.pt" for e in const_all_epochs]
    cyc_all = [cyclic_dir / f"weights_epoch_{e:03d}.pt" for e in cycle_epochs]
    if not all(p.exists() for p in const_all + cyc_all):
        raise FileNotFoundError("Training snapshots incomplete")
    # Matched sampling cadence for PRIMARY constant vs cyclic SWA comparison.
    const_matched = [const_dir / f"weights_epoch_{e:03d}.pt" for e in cycle_epochs]
    return const_all, const_matched, cyc_all


def evaluate_candidates(seed_dir, cfg, train_plain, val, device, seed, times):
    cal_loader = loader(train_plain, cfg.batch_size, shuffle=False)
    train_eval_loader = loader(train_plain, cfg.batch_size, shuffle=False)
    val_loader = loader(val, cfg.batch_size, shuffle=False)
    const_all, const_matched, cyc_all = candidates_for_seed(seed_dir, cfg)
    latest = {
        "A_standard_sgd": safe_torch_load(seed_dir / "standard" / "latest.pt")["model"],
        "B_constant_sgd": safe_torch_load(seed_dir / "constant" / "latest.pt")["model"],
        "D_cyclic_sgd": safe_torch_load(seed_dir / "cyclic" / "latest.pt")["model"],
    }
    latest["C_constant_swa"] = average_states_fast(const_matched[-cfg.primary_k:])
    latest["E_cyclic_swa"] = average_states_fast(cyc_all[-cfg.primary_k:])
    results = []
    for method in METHODS:
        model = model_from_state(latest[method], device)
        bn_seconds = recalibrate_bn(model, cal_loader, device)
        train_metrics = evaluate(model, train_eval_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        atomic_torch_save(cpu_state(model), seed_dir / "evaluated_models" / f"{method}.pt")
        source = "standard" if method == METHODS[0] else ("constant" if method in METHODS[1:3] else "cyclic")
        l2_penalty = 0.5 * cfg.weight_decay * sum(p.detach().square().sum().item() for p in model.parameters())
        results.append({"seed": seed, "method": method, "train_loss": train_metrics["loss"],
                        "train_regularized_loss": train_metrics["loss"] + l2_penalty,
                        "train_accuracy_pct": train_metrics["accuracy_pct"],
                        "val_loss": val_metrics["loss"], "val_accuracy_pct": val_metrics["accuracy_pct"],
                        "bn_recalibration_seconds": bn_seconds,
                        "shared_warmup_seconds": times["warmup"],
                        "branch_training_seconds": times[source]})
        print(f"[VALIDATION] seed={seed} {method}: acc={val_metrics['accuracy_pct']:.2f}% ",
              f"loss={val_metrics['loss']:.4f}", flush=True)
    write_csv(seed_dir / "validation_main.csv", results)

    # Validation-only ablations. They do not modify main models or change k.
    ablations = []
    windows = sorted({k for k in (2, 5, 10) if k <= len(cyc_all)})
    for name, paths in (("constant_matched", const_matched), ("cyclic", cyc_all)):
        for k in windows:
            state = average_states_fast(paths[-k:])
            model = model_from_state(state, device)
            recalibrate_bn(model, cal_loader, device)
            result = evaluate(model, val_loader, device)
            ablations.append({"seed": seed, "schedule": name, "n_checkpoints": k,
                              "val_loss": result["loss"], "val_accuracy_pct": result["accuracy_pct"]})
    # Explicit paper-style constant-LR once-per-epoch collection. Additional
    # validation diagnostic only, because collection cadence differs from cyclic.
    state = average_states_fast(const_all)
    model = model_from_state(state, device)
    recalibrate_bn(model, cal_loader, device)
    result = evaluate(model, val_loader, device)
    ablations.append({"seed": seed, "schedule": "constant_every_epoch_paper_style",
                      "n_checkpoints": len(const_all), "val_loss": result["loss"],
                      "val_accuracy_pct": result["accuracy_pct"]})
    write_csv(seed_dir / "validation_ablations.csv", ablations)


def environment_info(device: torch.device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
            "numpy": np.__version__, "device": str(device),
            "model": "CIFARResNet20 option A", "parameters": sum(p.numel() for p in CIFARResNet20().parameters())}


def run_seed(seed, cfg, output_root, data_root, device):
    cfg.validate()
    set_seed(seed)
    root = output_root / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    record = {"seed": seed, "config": asdict(cfg)}
    cfg_file = root / "config.json"
    if cfg_file.exists():
        prior = json.loads(cfg_file.read_text(encoding="utf8"))
        if prior != record:
            raise ValueError(f"Configuration changed for existing run {root}; use a different output directory")
    else:
        write_json(cfg_file, record)
    write_json(root / "environment.json", environment_info(device))
    train_aug, train_plain, val, _, tr_ix, val_ix = build_datasets(data_root, cfg)
    # Check and persist split; catches data-source changes on restart.
    split_file = root / "split.json"
    split = {"train_indices": tr_ix, "validation_indices": val_ix}
    if split_file.exists() and json.loads(split_file.read_text()) != split:
        raise ValueError("Existing train/validation split does not match")
    elif not split_file.exists():
        write_json(split_file, split)
    warmup_path, warmup_seconds = run_phase("standard", 1, cfg.warmup_epochs, None,
                     root / "warmup", train_aug, cfg, device, seed)
    times = {"warmup": warmup_seconds}
    for kind in ("standard", "constant", "cyclic"):
        _, seconds = run_phase(kind, cfg.warmup_epochs + 1, cfg.epochs,
                          warmup_path, root / kind, train_aug, cfg, device, seed)
        times[kind] = seconds
    write_json(root / "training_times.json", times)
    evaluate_candidates(root, cfg, train_plain, val, device, seed, times)
    print(f"Seed {seed} completed. Held-out test has NOT been evaluated.", flush=True)


def test_seed(seed_dir: Path, cfg: Config, data_root: Path, device):
    _, _, _, test_ds, _, _ = build_datasets(data_root, cfg)
    test_loader = loader(test_ds, cfg.batch_size)
    rows = []
    for method in METHODS:
        path = seed_dir / "evaluated_models" / f"{method}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing validated/frozen model: {path}")
        model = model_from_state(safe_torch_load(path), device)
        result = evaluate(model, test_loader, device)
        seed = int(seed_dir.name.split("_")[-1])
        rows.append({"seed": seed, "method": method,
                     "test_loss": result["loss"], "test_accuracy_pct": result["accuracy_pct"]})
        print(f"[FINAL TEST] seed={seed} {method}: accuracy={result['accuracy_pct']:.2f}%")
    write_csv(seed_dir / "test_main.csv", rows)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "test"):
        p = sp.add_parser(name)
        p.add_argument("--data-root", type=Path, default=Path("data"))
        p.add_argument("--output-root", type=Path, default=Path("runs"))
        p.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
        p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
        p.add_argument("--smoke", action="store_true", help="FakeData; tests code only, NOT scientific output")
        if name == "train":
            p.add_argument("--epochs", type=int, default=120)
            p.add_argument("--warmup-epochs", type=int, default=90)
            p.add_argument("--cycle-epochs", type=int, default=3)
            p.add_argument("--batch-size", type=int, default=128)
            p.add_argument("--initial-lr", type=float, default=0.1)
            p.add_argument("--constant-lr", type=float, default=0.01)
            p.add_argument("--cycle-high", type=float, default=0.019)
            p.add_argument("--cycle-low", type=float, default=0.001)
            p.add_argument("--momentum", type=float, default=0.9)
            p.add_argument("--weight-decay", type=float, default=0.0005)
            p.add_argument("--val-size", type=int, default=5000)
            p.add_argument("--split-seed", type=int, default=2026)
            p.add_argument("--primary-k", type=int, default=10)
    return ap.parse_args()


def main():
    args = parse_args()
    device = device_from_arg(args.device)
    if args.command == "train":
        if args.smoke:
            cfg = Config(epochs=4, warmup_epochs=2, cycle_epochs=1,
                         batch_size=16, val_size=16, primary_k=2, smoke=True)
        else:
            cfg = Config(epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                         cycle_epochs=args.cycle_epochs, batch_size=args.batch_size,
                         initial_lr=args.initial_lr, constant_lr=args.constant_lr,
                         cycle_high=args.cycle_high, cycle_low=args.cycle_low,
                         momentum=args.momentum, weight_decay=args.weight_decay,
                         val_size=args.val_size, split_seed=args.split_seed,
                         primary_k=args.primary_k)
        print("Device:", device, "Parameters:", sum(p.numel() for p in CIFARResNet20().parameters()), flush=True)
        for seed in args.seeds:
            run_seed(seed, cfg, args.output_root, args.data_root, device)
    else:
        # Completely separate deliberate test stage; config loaded from each run.
        for seed in args.seeds:
            root = args.output_root / f"seed_{seed}"
            record = json.loads((root / "config.json").read_text(encoding="utf8"))
            cfg = Config(**record["config"])
            cfg.validate()
            if args.smoke != cfg.smoke:
                raise ValueError("--smoke must match the mode used in training")
            test_seed(root, cfg, args.data_root, device)


if __name__ == "__main__":
    main()
