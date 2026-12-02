# Recreates data\congestion\labeled\{low,medium,high}\ from data\congestion\labels.csv
# (the images themselves are not in git; they come from the converted UVH-26 dataset).
# Run after scripts\convert_uvh26.py.  Only needed if you want to re-extract KNN features
# (train_knn.py works from the committed data\congestion\features.csv without images).
import os, csv, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "data", "detector", "yolo", "images")
OUT = os.path.join(ROOT, "data", "congestion", "labeled")

def main():
    where = {f: os.path.join(IMG, s, f) for s in ("train", "val", "test_day")
             if os.path.isdir(os.path.join(IMG, s)) for f in os.listdir(os.path.join(IMG, s))}
    done = missing = 0
    for r in csv.DictReader(open(os.path.join(ROOT, "data", "congestion", "labels.csv"))):
        src = where.get(r["file"])
        if src is None: missing += 1; continue
        d = os.path.join(OUT, r["label"]); os.makedirs(d, exist_ok=True)
        shutil.copy2(src, os.path.join(d, r["file"])); done += 1
    print(f"copied {done} images, {missing} not found (run convert_uvh26.py first)")

if __name__ == "__main__":
    main()
