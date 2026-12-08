# Traffic Density Detection

Detects and classifies vehicles in road images, videos and a live phone camera, measures traffic density,
and classifies congestion as **Low / Medium / High**. Built for Indian urban traffic (Bengaluru CCTV data).

**Pipeline**

```
Image / video / live camera
  → YOLO26s vehicle detector (fine-tuned, 6 classes)
  → ByteTrack tracker (video / live)
  → traffic features: vehicle count, occupancy %, PCU, % heavy vehicles, speed index, queue length
  → KNN congestion classifier (Low / Medium / High)
  → Streamlit web app · live OpenCV window · CSV / JSON results
```

Vehicle classes: `car`, `motorcycle`, `auto_rickshaw`, `bus`, `truck`, `bicycle`

---

## Results

### Vehicle detector (YOLO26s, fine-tuned on UVH-26), held-out `test_day` set (500 images)

| Class | Baseline mAP50 (COCO-pretrained) | **Ours mAP50** | Baseline mAP50-95 | **Ours mAP50-95** |
|---|---|---|---|---|
| car | 0.861 | **0.936** | 0.689 | **0.845** |
| motorcycle | 0.477 | **0.918** | 0.174 | **0.728** |
| auto_rickshaw | n/a (no COCO class) | **0.925** | n/a | **0.805** |
| bus | 0.656 | **0.869** | 0.537 | **0.755** |
| truck | 0.546 | **0.841** | 0.404 | **0.692** |
| bicycle | 0.213 | **0.548** | 0.052 | **0.432** |
| **all** | 0.551 | **0.840** | 0.371 | **0.710** |

Training: 50 epochs, imgsz 960, batch 4, RTX 5070 Ti Laptop GPU (~1.5 h). Inference ≈ 2.6 ms / image.
Plots: `runs/day_yolo26s/` (training) and `runs/eval/` (baseline vs fine-tuned).

### Congestion classifier (KNN), 316 hand-labelled frames, 20 % test split

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| **KNN (k = 9, distance-weighted)** | **0.656** | **0.666** |
| SVM (RBF) | 0.594 | 0.589 |
| Random Forest | 0.562 | 0.567 |
| Logistic Regression | 0.703 | 0.710 |

KNN inputs: occupancy %, near-field occupancy %, near-field vehicle count, vehicle spacing
(chosen by cross-validation; `heavy_pct` was dropped because it does not differ between levels).
Report, confusion matrix and k-selection plot: `runs/knn/`.

---

## Project structure

```
app.py                         Streamlit web app (image / video upload)
src/
  traffic.py                   features, KNN helpers, image + video analysis
  live.py                      live stream reader + continuous analyser
  signal_model.py              stochastic model of N(t): Poisson / M/G/∞ fit, tests, simulation
scripts/
  download_datasets.py         downloads the UVH-26 subset (~17 GB)
  convert_uvh26.py             UVH-26 → YOLO format, 6 classes, train/val/test_day split
  train_detector.py            fine-tunes YOLO26
  evaluate_detector.py         fine-tuned vs COCO-pretrained baseline on test_day
  train_knn.py                 congestion features + KNN (+ SVM / RF / LR comparison)
  rebuild_congestion_labels.py recreates labelled images from labels.csv
  live_camera.py               live phone-camera mode
data/
  congestion/labels.csv        congestion labels (file, level, who labelled it)
  congestion/features.csv      extracted KNN features (lets train_knn.py run without images)
  detector/README.md           dataset notes + class mapping
models/
  vehicle_detector.pt          trained vehicle detector (YOLO26s, 6 classes)
  congestion_knn.joblib        trained KNN congestion classifier
runs/                          training curves, evaluation and KNN reports
outputs/                       (created at runtime) annotated videos, CSVs, live sessions
```

---

## Setup

Requirements: Python 3.10+, an NVIDIA GPU recommended (CPU works for inference, but training is very slow).

```powershell
git clone <this-repo>
cd TrafficDensityAnalysis
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate

# 1. PyTorch for your GPU: pick the command at https://pytorch.org (example: CUDA 12.8)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. everything else
python -m pip install -r requirements.txt
```

The trained models are included, so you can **run the app straight away**. The dataset is only needed to retrain.

---

## Usage

### Web app (images and videos)

```powershell
streamlit run app.py
```

Opens http://localhost:8501. Upload a road image or video.
- **Image:** detections, vehicle count by class, occupancy, PCU, heavy %, congestion level with probabilities.
- **Video:** annotated video, unique vehicles by class, per-window table (count, occupancy, PCU, heavy %,
  speed index, queue length, level), charts, CSV download. Results are also saved in `outputs/`.
- Optional: restrict analysis to a road polygon from the sidebar.

### Live camera in the web app

In the app's sidebar choose **Mode → Live camera**, paste the phone's stream address (e.g. `http://192.168.1.5:8080/video`)
and press **Start**. You get a live annotated preview, congestion level, count, occupancy, queue, unique vehicles,
speed index and a chart that updates every few seconds; **Snapshot** and **Record video** work as in the script.
Press **Stop** to save the session (`outputs/live/<date_time>/`) and see its summary and the N(t) signal model.
The preview is a few frames per second; for the smoothest view use the separate script below.

### Live camera (Android phone)

1. Install **IP Webcam** on the phone. Put phone and PC on the **same Wi-Fi**. Tap **Start server** and note the address.
2. Mount the phone high and angled down at the road (similar to a CCTV view).
3. Run:
   ```powershell
   python scripts\live_camera.py --source http://<phone-ip>:8080/video
   ```
   `--source 0` uses a webcam instead. `--record` starts with recording on.
4. Keys: **q** quit · **r** recording on/off · **s** snapshot.

Each session is saved to `outputs/live/<date_time>/`:
`windows.csv` (one row every 5 s), `summary.json` (unique vehicles by class, time per level),
`snapshots/` (on level change, every 5 min, and on **s**), `recording_*.mp4` (only while recording).

If it cannot connect, open the same address in the PC's browser first: if that fails, it is a network or firewall issue.

---

## Signal model: N(t) as a Poisson process

Every analysed video (web app) and every live session also gets a **stochastic signal model** of the
vehicle-count signal N(t) (vehicles in the zone), saved as `signal_model.json` + `signal_model.png`
(`outputs/<video>_signal/` or the live session folder). `src/signal_model.py`:

1. **Signal:** N(t) sampled at 1 Hz.
2. **Characterise:** mean, variance, dispersion index Var/Mean (= 1 for Poisson), autocorrelation R(τ),
   decorrelation time (R < 1/e), stationarity (Kruskal–Wallis across 4 segments), repeating cycle (ACF peak, e.g. a traffic light).
3. **Fit:** Poisson(λ̂ = mean); chi-square goodness of fit and index-of-dispersion test on decorrelated samples.
4. **Theory check (M/G/∞, Little’s law):** arrival rate (new track IDs) × mean time in view should equal mean N.
5. **Simulate:** M/G/∞ with the fitted arrival rate and observed times in view; real vs simulated N(t), histogram and R(τ).

Verdict: Poisson fits / over-dispersed (bursty, platoons) / under-dispersed (regular). Needs ≥ 50 independent
samples, so record **10+ minutes** for a reliable test; shorter clips get statistics only.

## Reproduce the training (optional)

```powershell
python scripts\download_datasets.py                   # UVH-26 subset → data/detector/raw/uvh26 (~17 GB)
python scripts\convert_uvh26.py                       # → data/detector/yolo (≈2 GB)
python scripts\train_detector.py --model yolo26s.pt --imgsz 960 --epochs 50 --name day_yolo26s
copy runs\day_yolo26s\weights\best.pt models\vehicle_detector.pt   # use the new detector
python scripts\evaluate_detector.py                   # → runs/eval/comparison.csv
python scripts\train_knn.py                           # uses data/congestion/features.csv
#   to re-extract KNN features with a new detector:
python scripts\rebuild_congestion_labels.py
python scripts\train_knn.py --refresh
```

On Windows, if `pip` reports "Fatal error in launcher", use `python -m pip ...` instead.

---

## How the features work

| Feature | How it is computed |
|---|---|
| Vehicle count | Detected vehicles whose bottom-centre is inside the zone (whole frame by default) |
| Occupancy % | Share of zone pixels covered by vehicle boxes (overlaps counted once) |
| PCU | Weighted count: car 1, motorcycle 0.5, auto 1, bus/truck 3, bicycle 0.5 |
| % heavy vehicles | Bus + truck share of vehicles |
| Speed index (video) | Median vehicle speed in the window ÷ free-flow speed (85th percentile), in body-lengths/s, so no camera calibration is needed. 1 = free flow, ~0 = stopped |
| Queue length (video) | Vehicles stopped (< 0.15 body-lengths/s) for at least 1 s |

---

## Limitations

- Trained on **daytime** Bengaluru CCTV images only: accuracy drops at night and on very different camera angles.
- Bicycles are the weakest class (few training examples, small objects).
- Congestion labels for a single still frame are subjective (the two annotators disagreed on 20 of the images both labelled),
  which caps KNN accuracy. Videos add speed and queue length for a more reliable picture.
- Most "high" training frames come from the detector's training split, so their features may be slightly optimistic.
- Speed index is relative (not km/h). In live mode it needs about a minute of warm-up.
- Tracking uses ByteTrack (built into Ultralytics) instead of DeepSORT: same tracking-by-detection approach, no separate appearance model.

---

## Data and credits

- **UVH-26** (AIM@IISc, Bengaluru Safe-City CCTV), CC BY 4.0: https://huggingface.co/datasets/iisc-aim/UVH-26
  A. Sharma et al., *The Urban Vision Hackathon Dataset and Models: Towards Image Annotations and Accurate Vision Models for Indian Traffic*, arXiv:2511.02563, 2025.
- **Ultralytics YOLO26** (pretrained COCO weights), **ByteTrack**, **scikit-learn**, **OpenCV**, **Streamlit**.
