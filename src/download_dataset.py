"""Download the public Kaggle oral cancer dataset directly via kagglehub.

Source: https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset/data
Usage:
    python -m src.download_dataset --dest data/oral_cancer
"""
import argparse
import shutil
from pathlib import Path


def download_kaggle_dataset(slug: str = "zaidpy/oral-cancer-dataset", dest: Path = Path("data/oral_cancer")) -> Path:
    import kagglehub

    print(f"[INFO] Downloading Kaggle dataset: {slug}")
    cached_path = Path(kagglehub.dataset_download(slug))
    print(f"[INFO] Downloaded to cache: {cached_path}")

    dest.mkdir(parents=True, exist_ok=True)
    # Copy contents into dest only if dest is empty (avoid redundant copies on re-run)
    if not any(dest.iterdir()):
        print(f"[INFO] Copying dataset into: {dest}")
        shutil.copytree(cached_path, dest, dirs_exist_ok=True)
        return dest
    print(f"[INFO] Destination already populated, using: {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description="Download zaidpy/oral-cancer-dataset from Kaggle.")
    parser.add_argument("--slug", type=str, default="zaidpy/oral-cancer-dataset")
    parser.add_argument("--dest", type=Path, default=Path("data/oral_cancer"))
    args = parser.parse_args()

    out = download_kaggle_dataset(args.slug, args.dest)
    print(f"DATASET_DIR={out}")


if __name__ == "__main__":
    main()
