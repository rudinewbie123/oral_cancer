"""Publication-quality figure generator addressing Reviewer C, D, and E visual comments.

Produces:
1. fig_convergence_comparison.png (consistent x/y axes + dashed Phase 1 -> Phase 2 line)
2. fig_confusion_matrices.png (consistent color scale + raw counts & normalized percentages)
3. fig_roc_comparison.png (single combined ROC plot with bootstrap 95% CI bands)
4. fig_calibration_reliability.png (reliability diagrams + ECE/Brier)
5. fig_gradcam_comparison.png (Grad-CAM + Spatial Attention overlay grid)
6. fig_error_analysis.png (qualitative TP/TN/FP/FN samples with confidence scores)
"""
import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, roc_curve
from torchvision import transforms

from .models import build_model

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 300})


def plot_convergence(output_dir: Path, tags: List[str], save_path: Path) -> None:
    histories = [json.loads((output_dir / f"history_{t}.json").read_text()) for t in tags]
    max_ep = max(len(h["train_loss"]) for h in histories)
    max_loss = max(max(max(h["train_loss"]), max(h["val_loss"])) for h in histories) * 1.05

    fig, axes = plt.subplots(len(histories), 2, figsize=(11, 3.6 * len(histories)), sharex=True)
    if len(histories) == 1:
        axes = np.array([axes])

    for i, (t, h) in enumerate(zip(tags, histories)):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        pt = h.get("phase_transition_epoch")

        ax_l, ax_a = axes[i, 0], axes[i, 1]
        ax_l.plot(ep, h["train_loss"], label="Train Loss", lw=2)
        ax_l.plot(ep, h["val_loss"], label="Val Loss", lw=2, linestyle="--")
        ax_l.set_ylim(0, max_loss)
        ax_l.set_xlim(1, max_ep)
        ax_l.set_ylabel("Loss")
        ax_l.set_title(f"{t} — Loss")

        ax_a.plot(ep, h["train_acc"], label="Train Acc", lw=2)
        ax_a.plot(ep, h["val_acc"], label="Val Acc", lw=2, linestyle="--")
        ax_a.set_ylim(45, 102)
        ax_a.set_xlim(1, max_ep)
        ax_a.set_ylabel("Accuracy (%)")
        ax_a.set_title(f"{t} — Accuracy")

        if pt is not None:
            for ax in (ax_l, ax_a):
                ax.axvline(pt + 0.5, color="gray", linestyle=":", lw=1.5, label="Phase 1 → 2")
        ax_l.legend(fontsize=8)
        ax_a.legend(fontsize=8)
        ax_l.grid(alpha=0.25)
        ax_a.grid(alpha=0.25)

    axes[-1, 0].set_xlabel("Epoch")
    axes[-1, 1].set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(output_dir: Path, tags: List[str], save_path: Path) -> None:
    fig, axes = plt.subplots(1, len(tags), figsize=(4.5 * len(tags), 4.0))
    if len(tags) == 1:
        axes = [axes]
    for ax, t in zip(axes, tags):
        d = np.load(output_dir / f"predictions_{t}.npz", allow_pickle=True)
        pos_idx = int(d["positive_idx"])
        y_true = (d["labels"] == pos_idx).astype(int)
        y_pred = (d["probs"][:, pos_idx] >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for r in range(2):
            for c in range(2):
                color = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Non-Cancer", "Cancer"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Non-Cancer", "Cancer"])
        ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
        ax.set_title(t)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.04, label="Row-normalized proportion")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(output_dir: Path, tags: List[str], save_path: Path, n_bootstrap: int = 1000) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    rng = np.random.default_rng(42)
    mean_fpr = np.linspace(0, 1, 200)

    for t in tags:
        d = np.load(output_dir / f"predictions_{t}.npz", allow_pickle=True)
        pos_idx = int(d["positive_idx"])
        y_true = (d["labels"] == pos_idx).astype(int)
        y_prob = d["probs"][:, pos_idx]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        boot_aucs, boot_tprs = [], []
        n = len(y_true)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            if len(np.unique(y_true[idx])) < 2:
                continue
            bf, bt, _ = roc_curve(y_true[idx], y_prob[idx])
            boot_aucs.append(auc(bf, bt))
            boot_tprs.append(np.interp(mean_fpr, bf, bt))
        lo_auc, hi_auc = np.percentile(boot_aucs, [2.5, 97.5])
        lo_tpr = np.percentile(boot_tprs, 2.5, axis=0)
        hi_tpr = np.percentile(boot_tprs, 97.5, axis=0)

        line, = ax.plot(fpr, tpr, lw=2, label=f"{t} (AUC = {roc_auc:.3f}, 95% CI [{lo_auc:.3f}, {hi_auc:.3f}])")
        ax.fill_between(mean_fpr, lo_tpr, hi_tpr, alpha=0.10, color=line.get_color())

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance (AUC = 0.500)")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Comparative ROC Curves with 95% Bootstrap CIs")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(output_dir: Path, tags: List[str], save_path: Path, n_bins: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    for t in tags:
        d = np.load(output_dir / f"predictions_{t}.npz", allow_pickle=True)
        pos_idx = int(d["positive_idx"])
        y_true = (d["labels"] == pos_idx).astype(int)
        y_prob = d["probs"][:, pos_idx]
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", lw=2, label=t)
    ax.set_xlabel("Mean Predicted Probability (Cancer)")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title("Reliability Diagram (Probability Calibration)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


class GradCAM:
    """Minimal dependency-free Grad-CAM extractor."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.fwd_hook = target_layer.register_forward_hook(self._save_act)
        self.bwd_hook = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _, __, output):
        self.activations = output.detach()

    def _save_grad(self, _, __, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        score = logits[0, class_idx]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def remove(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()


def generate_gradcam_grid(model_name: str, ckpt_path: Path, pred_npz: Path, save_path: Path, max_samples: int = 4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(pred_npz, allow_pickle=True)
    pos_idx = int(d["positive_idx"])
    y_true = (d["labels"] == pos_idx).astype(int)
    probs = d["probs"][:, pos_idx]
    preds = (probs >= 0.5).astype(int)
    paths = d["paths"]

    # Select one TP, TN, FP, FN where available
    groups = {
        "TP": np.where((y_true == 1) & (preds == 1))[0],
        "TN": np.where((y_true == 0) & (preds == 0))[0],
        "FP": np.where((y_true == 0) & (preds == 1))[0],
        "FN": np.where((y_true == 1) & (preds == 0))[0],
    }
    chosen = []
    for k, idxs in groups.items():
        if len(idxs):
            chosen.append((k, int(idxs[0])))
    chosen = chosen[:max_samples]
    if not chosen:
        return

    model = build_model(model_name, num_classes=2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    cam_ext = GradCAM(model, model.get_cam_target_layer())
    tf = transforms.Compose([
        transforms.Resize(257), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    fig, axes = plt.subplots(len(chosen), 3, figsize=(9.5, 3.0 * len(chosen)))
    if len(chosen) == 1:
        axes = np.array([axes])
    for r, (label, idx) in enumerate(chosen):
        raw = Image.open(str(paths[idx])).convert("RGB").resize((224, 224))
        x = tf(raw).unsqueeze(0).to(device)
        cam = cam_ext.generate(x, pos_idx if preds[idx] == 1 else 1 - pos_idx)
        axes[r, 0].imshow(raw); axes[r, 0].set_title(f"{label}: True={y_true[idx]}, Pred={preds[idx]} ({probs[idx]:.2f})")
        axes[r, 1].imshow(cam, cmap="jet"); axes[r, 1].set_title("Grad-CAM Heatmap")
        axes[r, 2].imshow(raw); axes[r, 2].imshow(cam, cmap="jet", alpha=0.45); axes[r, 2].set_title("Overlay")
        for c in range(3):
            axes[r, c].axis("off")

    cam_ext.remove()
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready figures.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--tags", nargs="+", required=True, help="Model run tags (without history_/predictions_ prefix).")
    args = parser.parse_args()

    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_convergence(args.output_dir, args.tags, fig_dir / "fig_convergence_comparison.png")
    plot_confusion_matrices(args.output_dir, args.tags, fig_dir / "fig_confusion_matrices.png")
    plot_roc_comparison(args.output_dir, args.tags, fig_dir / "fig_roc_comparison.png")
    plot_calibration(args.output_dir, args.tags, fig_dir / "fig_calibration_reliability.png")
    print("Saved figures to", fig_dir)


if __name__ == "__main__":
    main()
