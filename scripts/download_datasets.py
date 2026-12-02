# Downloads the DAY dataset (UVH-26, ~14 GB subset) into data\detector\raw\uvh26\
# Usage (from the TrafficDensityAnalysis folder):  python scripts\download_datasets.py
# Re-run to resume if interrupted.
import os
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAY  = os.path.join(ROOT, "data", "detector", "raw", "uvh26")

FOLDERS = ["000"]   # each ~14 GB; 000-004 exist

snapshot_download(
    "iisc-aim/UVH-26", repo_type="dataset", revision="v1.0",
    allow_patterns=["*.json", "*.md"] + [f"UVH-26-Train/data/{f}/*" for f in FOLDERS],
    local_dir=DAY,
)
print("UVH-26 done ->", DAY)
