"""Download SCANIA Component X (v3, doi:10.5878/bnh5-ka77, CC BY 4.0) training files.

Source: Lindgren et al. (2025), Swedish National Data Service; described in Kharazian et al. (2025),
Scientific Data 12:493. Only the training set has repair times per vehicle (train_tte.csv).
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "scania")
BASE = "https://api.researchdata.se/dataset/2024-34/3/file/data/"
FILES = ["train_tte.csv", "train_specifications.csv", "train_operational_readouts.csv"]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        dst = os.path.join(OUT, f)
        if not os.path.exists(dst):
            subprocess.run(["curl", "-sS", "-L", "--retry", "5", "-o", dst + ".part", BASE + f], check=True)
            os.replace(dst + ".part", dst)
        print(f, os.path.getsize(dst), flush=True)
