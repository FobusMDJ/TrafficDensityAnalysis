# Fine-tunes YOLO26 on our 6-class day dataset.
# Usage (from TrafficDensityAnalysis):
#   python scripts\train_detector.py --model yolo26s.pt --imgsz 960 --epochs 80 --name day_yolo26s
#   python scripts\train_detector.py --name day_yolo26s --resume   -> continue an interrupted run
import os, sys, argparse, datetime, torch
from ultralytics import YOLO

class Tee:
    """Copies everything printed on screen into a log file too."""
    def __init__(self, stream, f): self.stream, self.f = stream, f
    def write(self, s): self.stream.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.stream.flush(); self.f.flush()
    def isatty(self): return self.stream.isatty()
    def __getattr__(self, n): return getattr(self.stream, n)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "detector", "yolo", "data.yaml")
RUNS = os.path.join(ROOT, "runs")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="day_yolo26n")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    log_dir = os.path.join(RUNS, "logs"); os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = open(os.path.join(log_dir, f"{a.name}_{stamp}.log"), "a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print("Log file:", log.name)

    gpu = torch.cuda.is_available()
    print("GPU:", torch.cuda.get_device_name(0) if gpu else "none (CPU training will be very slow)")

    if a.resume:
        YOLO(os.path.join(RUNS, a.name, "weights", "last.pt")).train(resume=True)
    else:
        YOLO(a.model).train(
            data=DATA, epochs=a.epochs, imgsz=a.imgsz,
            batch=a.batch, device=0 if gpu else "cpu",
            patience=15, workers=a.workers, project=RUNS, name=a.name, exist_ok=True,
            plots=True,
        )
    best = os.path.join(RUNS, a.name, "weights", "best.pt")
    print("Best weights:", best)
    print("To use it in the app: copy it to", os.path.join(ROOT, "models", "vehicle_detector.pt"))

if __name__ == "__main__":   # required on Windows (dataloader workers spawn new processes)
    main()
