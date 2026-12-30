"""Dataset integrity audit, duplicate/near-duplicate leakage detection, and stratified splitting.

Addresses Reviewer C (4-6), D (3-5), and E (5):
- Exact duplicate detection via MD5 hash
- Near-duplicate detection via perceptual hash (pHash, Hamming distance threshold)
- Image resolution, format, color-mode, and corruption audit
- Stratified train/val/test partitioning saving explicit partition identifiers (split_manifest.csv)
"""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_images(data_dir: Path) -> pd.DataFrame:
    rows: List[Dict] = []
    for p in sorted(data_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        rel = p.relative_to(data_dir)
        parts = rel.parts
        if any(part.startswith(".") for part in parts):
            continue
        # Detect class folder robustly even if Kaggle extracts an extra wrapper folder
        if len(parts) >= 3 and parts[-3].lower() in {"train", "val", "test"}:
            split, cls_name = parts[-3].lower(), parts[-2]
        elif len(parts) >= 2:
            split, cls_name = "unsplit", parts[-2]
        else:
            continue

        # Normalize class names (e.g., "CANCER"/"NON CANCER" -> "cancer"/"non_cancer")
        norm = cls_name.strip().lower().replace("-", " ").replace("_", " ")
        if "non" in norm and "cancer" in norm:
            cls_norm = "non_cancer"
        elif "normal" in norm or "healthy" in norm:
            cls_norm = "non_cancer"
        elif "cancer" in norm:
            cls_norm = "cancer"
        else:
            cls_norm = cls_name.strip().lower().replace(" ", "_")

        row = {
            "path": str(p),
            "rel_path": str(rel),
            "split": split,
            "class": cls_norm,
            "orig_folder": cls_name,
            "ext": p.suffix.lower(),
            "size_kb": round(p.stat().st_size / 1024.0, 2),
            "md5": md5_file(p),
            "width": None,
            "height": None,
            "mode": None,
            "phash": None,
            "corrupt": False,
        }
        try:
            with Image.open(p) as img:
                row["width"], row["height"] = img.size
                row["mode"] = img.mode
                if HAS_IMAGEHASH:
                    row["phash"] = str(imagehash.phash(img.convert("RGB")))
        except Exception:
            row["corrupt"] = True
        rows.append(row)
    return pd.DataFrame(rows)


def detect_duplicates(df: pd.DataFrame, hamming_threshold: int = 6) -> Dict:
    exact_groups = df[df.duplicated("md5", keep=False)].groupby("md5")["rel_path"].apply(list).to_dict()
    exact_cross_split = []
    for h, grp in df.groupby("md5"):
        if grp["split"].nunique() > 1:
            exact_cross_split.append({"md5": h, "splits": grp["split"].tolist(), "files": grp["rel_path"].tolist()})

    near_pairs = []
    if HAS_IMAGEHASH and df["phash"].notna().all():
        hashes = [imagehash.hex_to_hash(h) for h in df["phash"]]
        paths = df["rel_path"].tolist()
        splits = df["split"].tolist()
        classes = df["class"].tolist()
        for i in range(len(hashes)):
            for j in range(i + 1, len(hashes)):
                if df.iloc[i]["md5"] == df.iloc[j]["md5"]:
                    continue
                dist = hashes[i] - hashes[j]
                if dist <= hamming_threshold:
                    near_pairs.append({
                        "file_a": paths[i], "split_a": splits[i], "class_a": classes[i],
                        "file_b": paths[j], "split_b": splits[j], "class_b": classes[j],
                        "hamming_dist": int(dist),
                        "cross_split": splits[i] != splits[j],
                    })

    return {
        "n_exact_duplicate_groups": len(exact_groups),
        "n_exact_cross_split_leakage": len(exact_cross_split),
        "exact_cross_split_examples": exact_cross_split[:20],
        "n_near_duplicate_pairs": len(near_pairs),
        "n_near_cross_split_pairs": sum(1 for x in near_pairs if x["cross_split"]),
        "near_duplicate_examples": near_pairs[:20],
    }


def create_stratified_split(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Remove corrupt and exact duplicates before creating a clean stratified train/val/test split."""
    clean = df[(~df["corrupt"])].drop_duplicates(subset="md5", keep="first").copy()
    train_r, val_r, test_r = ratios
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6, "Ratios must sum to 1.0"

    train_df, temp_df = train_test_split(
        clean, test_size=(1.0 - train_r), stratify=clean["class"], random_state=seed
    )
    rel_test = test_r / (val_r + test_r)
    val_df, test_df = train_test_split(
        temp_df, test_size=rel_test, stratify=temp_df["class"], random_state=seed
    )
    train_df["assigned_split"] = "train"
    val_df["assigned_split"] = "val"
    test_df["assigned_split"] = "test"
    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Audit oral cancer dataset and build stratified split manifest.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--make_split", action="store_true", help="Create clean stratified 70/15/15 split manifest.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hamming_threshold", type=int, default=6)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = scan_images(args.data_dir)
    if df.empty:
        raise RuntimeError(f"No images found under {args.data_dir}")

    df.to_csv(args.output_dir / "dataset_inventory.csv", index=False)
    dup_report = detect_duplicates(df, hamming_threshold=args.hamming_threshold)

    summary = {
        "total_images": int(len(df)),
        "corrupt_images": int(df["corrupt"].sum()),
        "class_counts": df["class"].value_counts().to_dict(),
        "split_counts": df.groupby(["split", "class"]).size().unstack(fill_value=0).to_dict(),
        "width_min_max": [int(df["width"].min()), int(df["width"].max())],
        "height_min_max": [int(df["height"].min()), int(df["height"].max())],
        "formats": df["ext"].value_counts().to_dict(),
        "modes": df["mode"].value_counts().to_dict(),
        "duplicates": dup_report,
    }
    with open(args.output_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if args.make_split:
        manifest = create_stratified_split(df, ratios=(0.70, 0.15, 0.15), seed=args.seed)
        manifest.to_csv(args.output_dir / "split_manifest.csv", index=False)
        print("\nClean stratified split saved to:", args.output_dir / "split_manifest.csv")
        print(manifest.groupby(["assigned_split", "class"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
