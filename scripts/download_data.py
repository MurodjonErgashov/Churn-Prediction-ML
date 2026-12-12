"""Download the official KKBox churn files into data/real/raw.

Before the first run:
  1. Accept the rules: https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules
  2. Log in:           uv run kaggle auth login
Then:                  uv run python scripts/download_data.py

It can be re-run safely: files that are already in place are skipped.
"""

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

COMPETITION = "kkbox-churn-prediction-challenge"
RAW = Path(__file__).resolve().parents[1] / "data" / "real" / "raw"
# Small files first, so a login or rules problem shows up in seconds.
# user_logs is the big one (about 30 GB once extracted).
FILES = ["train", "train_v2", "members_v3", "transactions_v2", "user_logs_v2",
         "transactions", "user_logs"]
MIN_FREE_GB = 60


def extract(archive, into):
    """Unpack .zip with Python and .7z with bsdtar, which ships with macOS."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        subprocess.run(["/usr/bin/tar", "-xf", str(archive), "-C", str(into)], check=True)


def fetch(name):
    target = RAW / f"{name}.csv"
    if target.exists():
        print(f"skip      {target.name} (already there)")
        return
    # Work in a temporary folder and move at the end, so that an interrupted
    # run never leaves a half-written CSV that looks complete.
    with tempfile.TemporaryDirectory(dir=RAW.parent) as tmp:
        tmp = Path(tmp)
        print(f"download  {name}.csv.7z", flush=True)
        kaggle = Path(sys.executable).with_name("kaggle")
        done = subprocess.run([str(kaggle), "competitions", "download", "-c", COMPETITION,
                               "-f", f"{name}.csv.7z", "-p", str(tmp)])
        if done.returncode:
            sys.exit("\nDownload failed. Have you accepted the competition rules and run "
                     "'uv run kaggle auth login'? See the top of this file.")
        # Kaggle sometimes wraps the .7z in a .zip, and some archives contain
        # sub-folders, so keep unpacking until the CSV shows up.
        for _ in range(3):
            found = [p for p in tmp.rglob(f"{name}.csv") if p.is_file()]
            if found:
                break
            for a in [p for p in tmp.rglob("*") if p.suffix in (".zip", ".7z")]:
                extract(a, a.parent)
                a.unlink()
        else:
            found = [p for p in tmp.rglob(f"{name}.csv") if p.is_file()]
        if not found:
            sys.exit(f"{name}.csv was not inside the downloaded archive.")
        shutil.move(found[0], target)
        print(f"ready     {target.name} ({target.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(RAW).free / 1e9
    if free < MIN_FREE_GB and not (RAW / "user_logs.csv").exists():
        sys.exit(f"Only {free:.0f} GB free; about {MIN_FREE_GB} GB is needed.")
    for f in FILES:
        fetch(f)
    print("\nAll files ready. The notebooks will now use the real data automatically.")
