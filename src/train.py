"""Reproducible two-phase transfer learning trainer (fixes metric-list bug from original notebook).

Key fixes over the original Colab script:
- Independent metric history per model and phase (fixes the epoch-25 spike caused by unreset lists).
- Explicit phase_transition_epoch recorded in history JSON.
- Identical epoch budget, optimizer, scheduler, and checkpointing criteria across architectures.
- Multi-seed support and full computational profiling (params, FLOPs, latency, memory, train time).
"""
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .config import ExperimentConfig
from .models import build_model, count_parameters, set_bn_eval

try:
    from thop import profile as thop_profile
    HAS_THOP = True
except ImportError:
    HAS_THOP = False


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ManifestDataset(Dataset):
    """Dataset driven by split_manifest.csv produced by dataset_audit.py."""

    def __init__(self, df: pd.DataFrame, class_to_idx: Dict[str, int], transform=None):
        self.paths = df["path"].tolist()
        self.targets = [class_to_idx[c] for c in df["class"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx], self.paths[idx]


class FolderWithPaths(datasets.ImageFolder):
    """ImageFolder excluding .ipynb_checkpoints and returning file paths for error analysis."""

    def find_classes(self, directory: str):
        classes = sorted(e.name for e in os.scandir(directory) if e.is_dir() and e.name != ".ipynb_checkpoints")
        if not classes:
            raise FileNotFoundError(f"No class folders found in {directory}")
        return classes, {c: i for i, c in enumerate(classes)}

    def __getitem__(self, idx: int):
        img, target = super().__getitem__(idx)
        path, _ = self.samples[idx]
        return img, target, path


def build_transforms(cfg: ExperimentConfig):
    if cfg.use_augmentation:
        train_tfms = transforms.Compose([
            transforms.RandomResizedCrop(cfg.img_size, scale=cfg.crop_scale, ratio=cfg.crop_ratio),
            transforms.RandomHorizontalFlip(p=cfg.hflip_prob),
            transforms.RandomRotation(degrees=cfg.rotation_degrees),
            transforms.ColorJitter(brightness=cfg.brightness_jitter, contrast=cfg.contrast_jitter),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ])
    else:
        train_tfms = transforms.Compose([
            transforms.Resize(cfg.resize_before_crop),
            transforms.CenterCrop(cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
        ])

    eval_tfms = transforms.Compose([
        transforms.Resize(cfg.resize_before_crop),
        transforms.CenterCrop(cfg.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
    ])
    return train_tfms, eval_tfms


def compute_class_weights(targets: List[int], num_classes: int) -> torch.Tensor:
    counts = Counter(targets)
    total = sum(counts.values())
    weights = [total / (num_classes * max(1, counts.get(c, 1))) for c in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    freeze_bn: bool = False,
) -> Tuple[float, float, float, np.ndarray, np.ndarray, List[str]]:
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and freeze_bn:
        model.apply(set_bn_eval)

    total_loss, correct, n = 0.0, 0, 0
    all_logits, all_labels, all_paths = [], [], []
    use_amp = is_train and device.type == "cuda"

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images)
                loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += bs
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_paths.extend(list(paths))

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    probs = torch.softmax(torch.from_numpy(logits_arr), dim=1).numpy()
    auc = float("nan")
    if probs.shape[1] == 2 and len(np.unique(labels_arr)) == 2:
        auc = float(roc_auc_score(labels_arr, probs[:, 1]))
    return total_loss / n, 100.0 * correct / n, auc, logits_arr, labels_arr, all_paths


def profile_model(model: nn.Module, img_size: int, device: torch.device, model_size_mb: float) -> Dict:
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    flops_g = None
    if HAS_THOP:
        try:
            macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
            flops_g = round((2.0 * macs) / 1e9, 4)
        except Exception:
            flops_g = None

    # Latency warmup + timing (single-image batch=1)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 50
        for _ in range(n_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    return {
        "model_size_mb": round(model_size_mb, 2),
        "flops_g": flops_g,
        "inference_latency_ms": round(latency_ms, 3),
        "peak_gpu_memory_mb": peak_mem_mb,
    }


def train_single_run(
    model_name: str,
    seed: int,
    cfg: ExperimentConfig,
    manifest_csv: Optional[Path] = None,
    sa_stage: str = "layer4",
    run_tag: Optional[str] = None,
) -> Dict:
    cfg.ensure_dirs()
    set_seed(seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tfms, eval_tfms = build_transforms(cfg)

    if manifest_csv is not None:
        df = pd.read_csv(manifest_csv)
        classes = sorted(df["class"].unique().tolist())
        class_to_idx = {c: i for i, c in enumerate(classes)}
        train_ds = ManifestDataset(df[df["assigned_split"] == "train"], class_to_idx, train_tfms)
        val_ds = ManifestDataset(df[df["assigned_split"] == "val"], class_to_idx, eval_tfms)
        test_ds = ManifestDataset(df[df["assigned_split"] == "test"], class_to_idx, eval_tfms)
    else:
        train_ds = FolderWithPaths(str(cfg.data_dir / "train"), transform=train_tfms)
        val_ds = FolderWithPaths(str(cfg.data_dir / "val"), transform=eval_tfms)
        test_ds = FolderWithPaths(str(cfg.data_dir / "test"), transform=eval_tfms)
        classes = train_ds.classes

    pos_idx = next(
        (i for i, c in enumerate(classes) if "cancer" in c.lower() and "non" not in c.lower()),
        0,
    )
    print(f"[INFO] Classes: {classes} | Positive class: '{classes[pos_idx]}' (index={pos_idx})")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"))

    class_weights = compute_class_weights(train_ds.targets, len(classes)).to(device) if cfg.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing).to(device)

    model = build_model(model_name, num_classes=len(classes), dropout=cfg.dropout, sa_kernel=cfg.sa_kernel, sa_stage=sa_stage).to(device)
    total_params, trainable_p1 = count_parameters(model)

    tag = run_tag or f"{model_name}_seed{seed}"
    ckpt_path = cfg.output_dir / f"best_{tag}.pth"
    history = {
        "model_name": model_name, "seed": seed, "sa_stage": sa_stage,
        "classes": classes, "positive_idx": pos_idx,
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": [], "lr": [],
        "phase_transition_epoch": None,
        "total_params": total_params, "trainable_phase1": trainable_p1, "trainable_phase2": None,
    }

    best_score = float("inf") if cfg.early_stopping_monitor == "val_loss" else float("-inf")
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    t_start = time.perf_counter()

    def is_improved(val_loss, val_acc, val_auc):
        val = {"val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc}[cfg.early_stopping_monitor]
        return (val < best_score) if cfg.early_stopping_monitor == "val_loss" else (val > best_score), val

    # Phase 1: Frozen backbone
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode=("min" if cfg.early_stopping_monitor == "val_loss" else "max"),
                                  factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
    bad = 0
    for epoch in range(1, cfg.epochs_phase1 + 1):
        tr_l, tr_a, _, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va_l, va_a, va_u, _, _, _ = run_epoch(model, val_loader, criterion, device)
        improved, val_metric = is_improved(va_l, va_a, va_u)
        scheduler.step(val_metric)
        history["train_loss"].append(tr_l); history["val_loss"].append(va_l)
        history["train_acc"].append(tr_a); history["val_acc"].append(va_a)
        history["val_auc"].append(va_u); history["lr"].append(optimizer.param_groups[0]["lr"])
        print(f"[{tag}][P1 {epoch:02d}/{cfg.epochs_phase1}] tr_loss={tr_l:.4f} va_loss={va_l:.4f} va_acc={va_a:.2f}% va_auc={va_u:.4f}")
        if improved:
            best_score, bad = val_metric, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= cfg.early_stopping_patience:
                print(f"  Early stopping Phase 1 at epoch {epoch}")
                break

    history["phase_transition_epoch"] = len(history["train_loss"])

    # Phase 2: Progressive fine-tuning
    if cfg.use_finetuning:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.unfreeze_for_finetune(2)
        _, trainable_p2 = count_parameters(model)
        history["trainable_phase2"] = trainable_p2
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr_phase2, weight_decay=cfg.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode=("min" if cfg.early_stopping_monitor == "val_loss" else "max"),
                                      factor=cfg.scheduler_factor, patience=cfg.scheduler_patience, min_lr=cfg.min_lr)
        bad = 0
        for epoch in range(1, cfg.epochs_phase2 + 1):
            tr_l, tr_a, _, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler, freeze_bn=cfg.freeze_bn_in_phase2)
            va_l, va_a, va_u, _, _, _ = run_epoch(model, val_loader, criterion, device)
            improved, val_metric = is_improved(va_l, va_a, va_u)
            scheduler.step(val_metric)
            history["train_loss"].append(tr_l); history["val_loss"].append(va_l)
            history["train_acc"].append(tr_a); history["val_acc"].append(va_a)
            history["val_auc"].append(va_u); history["lr"].append(optimizer.param_groups[0]["lr"])
            print(f"[{tag}][P2 {epoch:02d}/{cfg.epochs_phase2}] tr_loss={tr_l:.4f} va_loss={va_l:.4f} va_acc={va_a:.2f}% va_auc={va_u:.4f}")
            if improved:
                best_score, bad = val_metric, 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                bad += 1
                if bad >= cfg.early_stopping_patience:
                    print(f"  Early stopping Phase 2 at epoch {epoch}")
                    break

    train_duration_sec = round(time.perf_counter() - t_start, 2)
    history["train_duration_sec"] = train_duration_sec
    history["best_val_metric"] = float(best_score)

    # Independent test evaluation
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    te_l, te_a, te_u, te_logits, te_labels, te_paths = run_epoch(model, test_loader, criterion, device)
    te_probs = torch.softmax(torch.from_numpy(te_logits), dim=1).numpy()
    np.savez(
        cfg.output_dir / f"predictions_{tag}.npz",
        logits=te_logits, probs=te_probs, labels=te_labels,
        paths=np.array(te_paths), classes=np.array(classes), positive_idx=pos_idx,
    )
    model_size_mb = ckpt_path.stat().st_size / (1024 ** 2)
    profile = profile_model(model, cfg.img_size, device, model_size_mb)
    profile.update({
        "model_name": model_name, "tag": tag, "seed": seed,
        "total_params": total_params, "trainable_phase1": trainable_p1,
        "trainable_phase2": history["trainable_phase2"],
        "train_duration_sec": train_duration_sec,
        "test_loss": float(te_l), "test_acc": float(te_a), "test_auc": float(te_u),
    })

    with open(cfg.output_dir / f"history_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(cfg.output_dir / f"profile_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    print(f"[{tag}][TEST] loss={te_l:.4f} acc={te_a:.2f}% auc={te_u:.4f} time={train_duration_sec}s")
    return profile


def main():
    parser = argparse.ArgumentParser(description="Train oral cancer classification models cleanly.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/oral_cancer"))
    parser.add_argument("--manifest_csv", type=Path, default=None, help="Optional split_manifest.csv from dataset_audit.py")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+", default=["resnet50", "resnet50_sa", "densenet121", "densenet121_sa"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--sa_stage", type=str, default="layer4", choices=["layer2", "layer3", "layer4"])
    parser.add_argument("--epochs_phase1", type=int, default=30)
    parser.add_argument("--epochs_phase2", type=int, default=15)
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--no_class_weights", action="store_true")
    parser.add_argument("--no_finetune", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--freeze_bn_p2", action="store_true")
    parser.add_argument("--tag_suffix", type=str, default="")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        figures_dir=args.output_dir / "figures",
        seeds=args.seeds,
        epochs_phase1=args.epochs_phase1,
        epochs_phase2=args.epochs_phase2,
        use_augmentation=not args.no_aug,
        use_class_weights=not args.no_class_weights,
        use_finetuning=not args.no_finetune,
        dropout=args.dropout,
        freeze_bn_in_phase2=args.freeze_bn_p2,
    )
    for m in args.models:
        for s in args.seeds:
            tag = f"{m}{args.tag_suffix}_seed{s}"
            train_single_run(m, s, cfg, manifest_csv=args.manifest_csv, sa_stage=args.sa_stage, run_tag=tag)


if __name__ == "__main__":
    main()
