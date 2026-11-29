"""Assemble the Hugging Face Space folder and upload it.

    GLOWGUIDE_HF_TOKEN=... python deploy/huggingface/push_space.py --space mihikay/glow-guide

The Space gets the code, the Space Dockerfile, and the prebuilt tables and embeddings (built with `make data index`),
so it never has to download or embed the 1M+ reviews itself.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA_FILES = ["processed/products.parquet", "processed/reviews.parquet", "processed/ingredients.parquet",
              "processed/build_summary.json", "index/products.npy", "index/reviews.npy", "index/ingredients.npy"]


def assemble(dest: Path) -> None:
    shutil.copytree(ROOT / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "app", dest / "app", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "requirements.txt", dest)
    shutil.copy(ROOT / "LICENSE", dest)
    shutil.copy(HERE / "Dockerfile", dest)
    shutil.copy(HERE / "start.sh", dest)
    shutil.copy(HERE / "SPACE_README.md", dest / "README.md")
    for f in DATA_FILES:
        (dest / "data" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "data" / f, dest / "data" / f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="owner/name of the Space")
    ap.add_argument("--dry-run", action="store_true", help="only assemble the folder and print its size")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as t:
        dest = Path(t) / "space"
        dest.mkdir()
        assemble(dest)
        size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
        print(f"assembled {sum(1 for f in dest.rglob('*') if f.is_file())} files, {size / 1e6:.0f} MB")
        if a.dry_run:
            return
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["GLOWGUIDE_HF_TOKEN"])
        api.create_repo(a.space, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(dest), repo_id=a.space, repo_type="space",
                          commit_message="Update Glow Guide")
        print(f"uploaded: https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
