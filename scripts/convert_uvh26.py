# Converts UVH-26 (COCO JSON + PNG) -> YOLO format with our 6 classes.
# Usage (from TrafficDensityAnalysis):  python scripts\convert_uvh26.py
#   --limit N   only convert N images (quick test)
# Output: data\detector\yolo\images\{train,val,test_day}  + labels\...
import os, json, random, argparse, shutil
from collections import Counter
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "detector", "raw", "uvh26")
OUT  = os.path.join(ROOT, "data", "detector", "yolo")

NAMES = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "bicycle"]
MAP = {  # UVH-26 category name -> our class id (missing = dropped)
    "Hatchback": 0, "Sedan": 0, "SUV": 0, "MUV": 0, "Van": 0,
    "Two-wheeler": 1,
    "Three-wheeler": 2,
    "Bus": 3, "Mini-bus": 3, "Tempo-traveller": 3,
    "Truck": 4, "LCV": 4,
    "Bicycle": 5,
}                    # "Others" dropped
SPLIT = {"train": 0.80, "val": 0.10, "test_day": 0.10}
MIN_BOX = 4          # px, drop tiny boxes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--labels", default="MV", choices=["MV", "ST"], help="consensus label set")
    args = ap.parse_args()

    coco = json.load(open(os.path.join(RAW, "UVH-26-Train", f"UVH-26-{args.labels}-Train.json")))
    cat = {c["id"]: c["name"] for c in coco["categories"]}

    # index local images (whatever data/0xx folders were downloaded)
    local = {}
    data_dir = os.path.join(RAW, "UVH-26-Train", "data")
    for sub in sorted(os.listdir(data_dir)):
        for f in os.listdir(os.path.join(data_dir, sub)):
            local[f] = os.path.join(data_dir, sub, f)

    imgs = [im for im in coco["images"] if im["file_name"] in local]
    anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    random.seed(42); random.shuffle(imgs)
    if args.limit: imgs = imgs[:args.limit]
    n = len(imgs); a = int(n * SPLIT["train"]); b = a + int(n * SPLIT["val"])
    parts = {"train": imgs[:a], "val": imgs[a:b], "test_day": imgs[b:]}

    for s in parts:
        for kind in ("images", "labels"):
            d = os.path.join(OUT, kind, s); os.makedirs(d, exist_ok=True)

    counts = {s: Counter() for s in parts}
    for s, lst in parts.items():
        for i, im in enumerate(lst, 1):
            W, H = im["width"], im["height"]
            lines = []
            for an in anns.get(im["id"], []):
                c = MAP.get(cat[an["category_id"]])
                if c is None: continue
                x, y, w, h = an["bbox"]
                x, y = max(0, x), max(0, y); w, h = min(w, W - x), min(h, H - y)
                if w < MIN_BOX or h < MIN_BOX: continue
                lines.append(f"{c} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
                counts[s][NAMES[c]] += 1
            stem = os.path.splitext(im["file_name"])[0]
            dst = os.path.join(OUT, "images", s, stem + ".jpg")
            if not os.path.exists(dst):
                Image.open(local[im["file_name"]]).convert("RGB").save(dst, quality=92)
            with open(os.path.join(OUT, "labels", s, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
            if i % 200 == 0: print(f"  {s}: {i}/{len(lst)}")
        print(f"{s}: {len(lst)} images")

    print("\nBoxes per class:")
    print(f"{'class':15}" + "".join(f"{s:>10}" for s in parts))
    for nme in NAMES:
        print(f"{nme:15}" + "".join(f"{counts[s][nme]:>10}" for s in parts))

    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test_day\n\nnames:\n")
        f.write("".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print("\nWrote", os.path.join(OUT, "data.yaml"))

if __name__ == "__main__":
    main()
