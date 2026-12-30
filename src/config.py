"""Centralized experimental configuration for reproducible oral cancer classification."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class ExperimentConfig:
    # Paths / Dataset Source
    kaggle_dataset_slug: str = "zaidpy/oral-cancer-dataset"
    data_dir: Path = Path("data/oral_cancer")
    output_dir: Path = Path("outputs")
    figures_dir: Path = Path("outputs/figures")

    # Reproducibility
    seeds: List[int] = field(default_factory=lambda: [42, 123, 2024])
    deterministic: bool = True

    # Dataset / Preprocessing (identical across all architectures)
    img_size: int = 224
    resize_before_crop: int = 257  # int(224 * 1.15) matching original notebook
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)

    # Augmentation (training split only)
    use_augmentation: bool = True
    crop_scale: Tuple[float, float] = (0.9, 1.0)
    crop_ratio: Tuple[float, float] = (0.95, 1.05)
    hflip_prob: float = 0.5
    rotation_degrees: float = 10.0
    brightness_jitter: float = 0.1
    contrast_jitter: float = 0.1

    # Model & Head
    num_classes: int = 2
    dropout: float = 0.30
    sa_kernel: int = 7
    sa_stage: str = "layer4"  # layer2 | layer3 | layer4 (for ResNet-50)

    # Optimization (identical budget across all models)
    batch_size: int = 32
    num_workers: int = 2
    epochs_phase1: int = 30
    epochs_phase2: int = 15
    lr_phase1: float = 1e-3
    lr_phase2: float = 1e-5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    use_finetuning: bool = True
    freeze_bn_in_phase2: bool = False  # Set True to compare frozen vs updated BN stats
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    min_lr: float = 1e-6
    early_stopping_patience: int = 8
    early_stopping_monitor: str = "val_loss"  # val_loss | val_acc | val_auc

    # Evaluation
    n_bootstrap: int = 2000
    n_calibration_bins: int = 10
    fn_cost_weights: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)
    positive_class_name: str = "cancer"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
