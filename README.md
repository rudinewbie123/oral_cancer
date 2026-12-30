# Oral Cancer Classification — Revision Experiment Suite

This Python project replaces the original Colab notebook (`orcal_cancer_resnet50_and_densenet.py`) with a modular, reproducible codebase addressing **all experimental, statistical, calibration, explainability, and computational-profiling comments** from Reviewers C, D, and E.

## Key Bug Fixes from the Original Notebook
1. **Epoch-25 spike / ~50-epoch curve bug (`Fig. 9`):** In the original notebook, `train_losses`, `val_losses`, `train_acc1s`, and `val_acc1s` were global lists that were **never reset** before training DenseNet-121. This caused ResNet-50's ~25 epochs and DenseNet-121's ~28 epochs to be plotted together. `src/train.py` tracks each model and phase independently and logs `phase_transition_epoch`.
2. **Misnamed `DenseNet121_SA` class:** The original `DenseNet121_SA` did not include a Spatial Attention module. `src/models.py` cleanly separates `densenet121` (baseline) and `densenet121_sa` (with Spatial Attention).
3. **Fair optimization & reproducible splitting:** Enforces identical epoch budgets, optimizer (`AdamW`), scheduler (`ReduceLROnPlateau`), preprocessing, and augmentation across all architectures, with stratified splitting and exact/near-duplicate leakage checks (`src/dataset_audit.py`).

## Quick Start

```bash
pip install -r requirements.txt

# 0. Download dataset directly from Kaggle (https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset/data)
python -m src.download_dataset --dest data/oral_cancer

# 1. Audit dataset for corrupt files, exact duplicates (MD5), near-duplicates (pHash), and build stratified 70/15/15 split
python -m src.dataset_audit --data_dir data/oral_cancer --output_dir outputs/audit --make_split --seed 42

# 2. Run controlled 2x2 comparison (ResNet-50, ResNet-50+SA, DenseNet-121, DenseNet-121+SA) across 3 seeds
python -m src.ablation --data_dir /path/to/oral_cancer --manifest_csv outputs/audit/split_manifest.csv --output_dir outputs --suite 2x2 --seeds 42 123 2024

# 3. Run ablations, attention placement (layer2/3/4), SE/ECA/CBAM, and baselines (EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny)
python -m src.ablation --data_dir /path/to/oral_cancer --manifest_csv outputs/audit/split_manifest.csv --output_dir outputs --suite ablation
python -m src.ablation --data_dir /path/to/oral_cancer --manifest_csv outputs/audit/split_manifest.csv --output_dir outputs --suite placement
python -m src.ablation --data_dir /path/to/oral_cancer --manifest_csv outputs/audit/split_manifest.csv --output_dir outputs --suite attention
python -m src.ablation --data_dir /path/to/oral_cancer --manifest_csv outputs/audit/split_manifest.csv --output_dir outputs --suite baselines

# 4. Compute bootstrap 95% CIs, McNemar's test, DeLong's test, calibration (ECE/Brier), and cost-sensitive thresholds
python -m src.evaluate --output_dir outputs --n_bootstrap 2000

# 5. Generate publication-ready figures (300 DPI)
python -m src.visualize --output_dir outputs --tags resnet50_2x2_seed42 resnet50_sa_2x2_seed42 densenet121_2x2_seed42 densenet121_sa_2x2_seed42
```

## Outputs Generated
- `outputs/audit/audit_summary.json` & `split_manifest.csv`
- `outputs/history_<tag>.json` & `profile_<tag>.json` (params, FLOPs, latency, GPU memory, train time)
- `outputs/predictions_<tag>.npz`
- `outputs/results_summary.csv`, `statistical_tests.csv`, `threshold_analysis.csv`
- `outputs/figures/fig_convergence_comparison.png`, `fig_confusion_matrices.png`, `fig_roc_comparison.png`, `fig_calibration_reliability.png`
- Grad-CAM & error analysis helper: `src.visualize.generate_gradcam_grid(...)`
