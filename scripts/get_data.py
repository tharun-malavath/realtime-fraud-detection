"""Download the IEEE-CIS Fraud Detection data into data/raw/.

The data belongs to a Kaggle competition, so you need a Kaggle account that has accepted the
competition rules (https://www.kaggle.com/c/ieee-fraud-detection/rules) and an API token
(kaggle.com -> Settings -> API -> Create New Token, saved as ~/.kaggle/kaggle.json).

    pip install kaggle
    python scripts/get_data.py

Or download the zip by hand from the competition's Data tab and unzip train_transaction.csv and
train_identity.csv into data/raw/.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NEEDED = ["train_transaction.csv", "train_identity.csv"]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if all((RAW / f).exists() for f in NEEDED):
        print("Data already in", RAW)
        return 0
    if shutil.which("kaggle") is None:
        sys.exit("Install the Kaggle CLI first (pip install kaggle), or download the files by hand (see this file's docstring).")
    for f in NEEDED:
        subprocess.run(["kaggle", "competitions", "download", "-c", "ieee-fraud-detection", "-f", f, "-p", str(RAW)], check=True)
        z = RAW / f"{f}.zip"
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(RAW)
            z.unlink()
    print("Done:", ", ".join(NEEDED), "in", RAW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
