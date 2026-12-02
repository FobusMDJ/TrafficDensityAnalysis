# Evaluates on the held-out test_day split:
#   1. our fine-tuned model (6 classes)
#   2. baseline: the plain COCO-pretrained model (no fine-tuning), on the 5 shared classes
# Usage (from TrafficDensityAnalysis):
#   python scripts\evaluate_detector.py
#   python scripts\evaluate_detector.py --model models\vehicle_detector.pt --baseline yolo26s.pt --imgsz 960
# Output: runs\eval\comparison.csv  (+ Ultralytics plots in runs\eval\finetuned and runs\eval\baseline)
import os, csv, shutil, argparse
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_DIR = os.path.join(ROOT, "data", "detector", "yolo")
EVAL_DIR = os.path.join(ROOT, "runs", "eval")
NAMES = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "bicycle"]
# our class id -> COCO class id (auto_rickshaw has no COCO class)
TO_COCO = {0: 2, 1: 3, 3: 5, 4: 7, 5: 1}

def per_class(metrics, names):
    out = {}
    for i, c in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        out[names[int(c)]] = (p, r, ap50, ap)
    out["all"] = (metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map)
    return out

def build_coco_testset(coco_names, split):
    """Copy test images + rewrite labels with COCO class ids (auto_rickshaw dropped)."""
    d = os.path.join(ROOT, "data", "detector", "yolo_coco_eval")
    img_out, lbl_out = os.path.join(d, "images", split), os.path.join(d, "labels", split)
    os.makedirs(img_out, exist_ok=True); os.makedirs(lbl_out, exist_ok=True)
    src_img, src_lbl = os.path.join(YOLO_DIR, "images", split), os.path.join(YOLO_DIR, "labels", split)
    for f in os.listdir(src_img):
        dst = os.path.join(img_out, f)
        if not os.path.exists(dst): shutil.copy2(os.path.join(src_img, f), dst)
        stem = os.path.splitext(f)[0]
        lines = []
        lp = os.path.join(src_lbl, stem + ".txt")
        if os.path.exists(lp):
            for ln in open(lp):
                parts = ln.split()
                if parts and int(parts[0]) in TO_COCO:
                    lines.append(" ".join([str(TO_COCO[int(parts[0])])] + parts[1:]))
        open(os.path.join(lbl_out, stem + ".txt"), "w").write("\n".join(lines))
    yaml = os.path.join(d, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {d}\ntrain: images/{split}\nval: images/{split}\ntest: images/{split}\n\nnames:\n")
        f.write("".join(f"  {i}: {n}\n" for i, n in coco_names.items()))
    return yaml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "vehicle_detector.pt"))
    ap.add_argument("--baseline", default="yolo26s.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--split", default="test_day")
    a = ap.parse_args()

    # 1. fine-tuned
    print("\n=== Fine-tuned model on", a.split, "===")
    ft_yaml = os.path.join(EVAL_DIR, "finetuned_data.yaml"); os.makedirs(EVAL_DIR, exist_ok=True)
    with open(ft_yaml, "w") as f:
        f.write(f"path: {YOLO_DIR}\ntrain: images/train\nval: images/{a.split}\n\nnames:\n")
        f.write("".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    ft = YOLO(a.model).val(data=ft_yaml, imgsz=a.imgsz, batch=8, project=EVAL_DIR, name="finetuned",
                           exist_ok=True, plots=True)
    ft_res = per_class(ft, NAMES)

    # 2. baseline (COCO-pretrained)
    print("\n=== Baseline (COCO-pretrained, no fine-tuning) on", a.split, "===")
    base = YOLO(a.baseline)
    coco_yaml = build_coco_testset(base.names, a.split)
    bm = base.val(data=coco_yaml, imgsz=a.imgsz, batch=8, project=EVAL_DIR, name="baseline",
                  exist_ok=True, plots=True, classes=sorted(TO_COCO.values()))
    coco_to_ours = {v: NAMES[k] for k, v in TO_COCO.items()}
    b_raw = per_class(bm, base.names)
    b_res = {coco_to_ours[c]: v for c_name, v in b_raw.items()
             for c in TO_COCO.values() if base.names[c] == c_name}
    b_res["all"] = b_raw["all"]

    # 3. comparison table
    rows = []
    print(f"\n{'class':15}{'base mAP50':>12}{'ours mAP50':>12}{'base mAP50-95':>15}{'ours mAP50-95':>15}")
    for n in NAMES + ["all"]:
        b = b_res.get(n); o = ft_res.get(n)
        fmt = lambda x, i: f"{x[i]:.3f}" if x else "n/a"
        print(f"{n:15}{fmt(b,2):>12}{fmt(o,2):>12}{fmt(b,3):>15}{fmt(o,3):>15}")
        rows.append({"class": n,
                     "baseline_P": fmt(b,0), "baseline_R": fmt(b,1), "baseline_mAP50": fmt(b,2), "baseline_mAP50_95": fmt(b,3),
                     "ours_P": fmt(o,0), "ours_R": fmt(o,1), "ours_mAP50": fmt(o,2), "ours_mAP50_95": fmt(o,3)})
    out = os.path.join(EVAL_DIR, "comparison.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("\nNote: baseline 'all' averages only the 5 COCO classes; auto_rickshaw has no COCO class.")
    print("Saved", out)

if __name__ == "__main__":
    main()
