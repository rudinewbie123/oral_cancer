"""Automated experiment runner for the full reviewer-requested ablation and baseline matrix."""
import argparse
from pathlib import Path
from .config import ExperimentConfig
from .train import train_single_run


def main():
    parser = argparse.ArgumentParser(description="Run controlled ablation, placement, attention, and baseline suites.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/oral_cancer"))
    parser.add_argument("--manifest_csv", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--suite", type=str, required=True, choices=["2x2", "ablation", "placement", "attention", "baselines", "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    args = parser.parse_args()

    def base_cfg(**overrides):
        return ExperimentConfig(data_dir=args.data_dir, output_dir=args.output_dir, figures_dir=args.output_dir / "figures", seeds=args.seeds, **overrides)

    jobs = []
    if args.suite in ("2x2", "all"):
        for m in ("resnet50", "resnet50_sa", "densenet121", "densenet121_sa"):
            jobs.append((m, base_cfg(), "layer4", f"{m}_2x2"))
    if args.suite in ("ablation", "all"):
        jobs.append(("resnet50_sa", base_cfg(use_augmentation=False), "layer4", "resnet50_sa_noaug"))
        jobs.append(("resnet50_sa", base_cfg(use_class_weights=False), "layer4", "resnet50_sa_nocw"))
        jobs.append(("resnet50_sa", base_cfg(dropout=0.0), "layer4", "resnet50_sa_nodrop"))
        jobs.append(("resnet50_sa", base_cfg(use_finetuning=False), "layer4", "resnet50_sa_noft"))
        jobs.append(("densenet121", base_cfg(use_augmentation=False), "layer4", "densenet121_noaug"))
        jobs.append(("densenet121", base_cfg(use_finetuning=False), "layer4", "densenet121_noft"))
    if args.suite in ("placement", "all"):
        for stage in ("layer2", "layer3", "layer4"):
            jobs.append(("resnet50_sa", base_cfg(sa_stage=stage), stage, f"resnet50_sa_{stage}"))
    if args.suite in ("attention", "all"):
        for m in ("resnet50_se", "resnet50_eca", "resnet50_cbam"):
            jobs.append((m, base_cfg(), "layer4", m))
    if args.suite in ("baselines", "all"):
        for m in ("efficientnet_b0", "mobilenet_v3_large", "convnext_tiny"):
            jobs.append((m, base_cfg(), "layer4", m))

    for m, cfg, stage, tag_prefix in jobs:
        for s in args.seeds:
            train_single_run(m, s, cfg, manifest_csv=args.manifest_csv, sa_stage=stage, run_tag=f"{tag_prefix}_seed{s}")


if __name__ == "__main__":
    main()
