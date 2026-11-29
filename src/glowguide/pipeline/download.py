"""Download the raw data and check every file against a pinned SHA-256.

Sources
- Sephora products and reviews: "Sephora Products and Skincare Reviews" by Nady Inky on Kaggle,
  CC BY 4.0. If the Kaggle CLI is set up it is used; otherwise a public Hugging Face copy of the
  same files is used. The product file from that copy is byte-identical to the Kaggle file.
- Ingredient facts: the European Commission's CosIng database exports (inventory, Annex III
  restricted substances, Annex V preservatives), reusable with attribution under the Commission's
  reuse policy. The official site blocks scripted downloads, so a Hugging Face copy of the
  official export files (dated 13/09/2024) is used.
- Newer reviews (mostly 2024-2025): "Sephora Skincare Reviews & Sentiment" by Natasha Messier on Kaggle, MIT
  license, via a public Hugging Face copy.

Because each file is checked, the analysis always runs on exactly the same data.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from glowguide.config import settings

KAGGLE_DATASET = "nadyinky/sephora-products-and-skincare-reviews"
SEPHORA_MIRROR = "https://huggingface.co/datasets/eyachawechi/my-sephora-data/resolve/a06638d819d5a69fdf6014c5c16c77cad2c9b08f/"
RECENT_MIRROR = ("https://huggingface.co/datasets/haoxianc/natashamessier_sephora-skincare-reviews-and-sentiment/"
                 "resolve/38ca410ca3c08d04c930f8a61d1d2234199fe78b/")
RECENT_REMOTE = {"sephora_2025_reviews.csv": "sephora_data/clean_data/combined_product_review_data.csv"}
COSING_MIRROR = "https://huggingface.co/datasets/nad949/CosIng/resolve/2978cd39d1856dc05b286b138c46fe65fd85ef6d/"

FILES = {
    # name: (sha256, source)
    "product_info.csv": ("d5ddb391be522e7bfcecbba93dd61129217c1381bf14a7580c0f6097ac8da063", "sephora"),
    "reviews_0-250.csv": ("97c0e4beb282c8e85172dba7d7d08af454665a9c3cee95e446ae344639e27a82", "sephora"),
    "reviews_250-500.csv": ("a84ce0dae70025d22d16bd8488d88223e9401a448fad42b10c8446b913c26133", "sephora"),
    "reviews_500-750.csv": ("7ebed9367af4325ac3ebef6d21971932d9cb1476aa681cfc91a7fbf0e7f767d5", "sephora"),
    "reviews_750-1250.csv": ("2db1f683b8512eda6894f2ebbc3cde5b899c7a680da5bae97ff4f70c0945a6ca", "sephora"),
    "reviews_1250-end.csv": ("54d9ec2339dab3661ce2d58af883f8c8c29080918ce906b0bc0c83997d12cab0", "sephora"),
    "COSING_Ingredients-Fragrance Inventory_v2.csv": ("e414d9b336ee8117b0853991d9d75f8b0075372512b3550255a962b959acf02f", "cosing"),
    "COSING_Annex_III_v2.xls": ("f4c9a7af5b67ac17a09f1a9c4631b873758033ea9758c387742c5a646e4dcacd", "cosing"),
    "COSING_Annex_V_v2.xls": ("cbaa5dd0c5b0cd0a768e838341468d7351addbfaf4db257544f74184d10fc9a8", "cosing"),
    "sephora_2025_reviews.csv": ("eac217a3ba81fb2559088b45838da09c534cb5e74ab5108e2b841fb427f7cbc9", "recent"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _from_kaggle(name: str, tmp: Path) -> Path | None:
    if not shutil.which("kaggle"):
        return None
    r = subprocess.run(["kaggle", "datasets", "download", KAGGLE_DATASET, "-f", name, "-p", str(tmp), "--unzip"],
                       capture_output=True, text=True)
    f = tmp / name
    return f if r.returncode == 0 and f.exists() else None


def _from_url(base: str, name: str, tmp: Path, remote: str | None = None) -> Path:
    f = tmp / name
    urllib.request.urlretrieve(base + urllib.parse.quote(remote or name), f)
    return f


def fetch(name: str, dest_dir: Path) -> bool:
    expected, source = FILES[name]
    dest = dest_dir / name
    if dest.exists() and sha256(dest) == expected:
        print(f"  ok    {name}")
        return True
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        f = _from_kaggle(name, tmp) if source == "sephora" else None
        if f is None:
            base = {"sephora": SEPHORA_MIRROR, "cosing": COSING_MIRROR, "recent": RECENT_MIRROR}[source]
            f = _from_url(base, name, tmp, RECENT_REMOTE.get(name))
        got = sha256(f)
        if got != expected:
            print(f"  FAIL  {name}: checksum {got} does not match. Not using it.", file=sys.stderr)
            return False
        shutil.move(str(f), dest)
    print(f"  saved {name}")
    return True


def main() -> int:
    dest = settings.raw_dir
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading raw data to {dest}")
    ok = all([fetch(n, dest) for n in FILES])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
