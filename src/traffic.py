"""
Traffic intelligence core: turns detector output into the 6 checklist features.

Per frame (images and video):
    vehicle_count, occupancy_pct, pcu, heavy_pct
Per time window (video only, needs tracking):
    speed_index, queue_length
"""
import os
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "vehicle_detector.pt")
DEFAULT_KNN = os.path.join(ROOT, "models", "congestion_knn.joblib")

NAMES = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "bicycle"]
PCU = {"car": 1.0, "motorcycle": 0.5, "auto_rickshaw": 1.0, "bus": 3.0, "truck": 3.0, "bicycle": 0.5}
HEAVY = {"bus", "truck"}
FRAME_FEATURES = ["vehicle_count", "occupancy_pct", "pcu", "heavy_pct",       # checklist (shown to user)
                  "near_occupancy_pct", "near_count", "spacing"]               # extra, for the KNN
# KNN inputs: chosen by cross-validation. heavy_pct was dropped: it is ~14% at every level, so it only adds
# noise to KNN's distance. Near-field features (lower half of the frame) are more reliable than far vehicles.
KNN_FEATURES = ["occupancy_pct", "near_occupancy_pct", "near_count", "spacing"]
COLORS = {"car": (255, 128, 0), "motorcycle": (0, 200, 255), "auto_rickshaw": (0, 220, 0),
          "bus": (255, 0, 200), "truck": (0, 0, 255), "bicycle": (255, 255, 0)}
LEVEL_COLORS = {"low": (0, 180, 0), "medium": (0, 165, 255), "high": (0, 0, 230)}

# speed / queue settings
STOP_SPEED = 0.15      # body-lengths per second below which a vehicle counts as stopped
STOP_MIN_S = 1.0       # must be (nearly) stopped this long to be "in the queue"
SPEED_LOOKBACK_S = 0.5 # displacement measured over this time span


# ---------------------------------------------------------------- frame features
def zone_mask(shape, zone=None, scale=4):
    """Binary mask of the analysis zone (polygon in pixel coords), downscaled for speed."""
    h, w = shape[0] // scale, shape[1] // scale
    if zone is None:
        return np.ones((h, w), bool)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(np.asarray(zone, np.float32) / scale).astype(np.int32)], 1)
    return m.astype(bool)


def frame_features(xyxy, cls_names, shape, zone=None, zmask=None, scale=4):
    """Features of one frame from boxes (N x 4, pixels) and their class names."""
    if zmask is None:
        zmask = zone_mask(shape, zone, scale)
    keep = []
    for i, b in enumerate(xyxy):                       # vehicle belongs to zone if its bottom-centre is inside
        cx, by = int((b[0] + b[2]) / 2 / scale), int(b[3] / scale) - 1
        cx = min(max(cx, 0), zmask.shape[1] - 1); by = min(max(by, 0), zmask.shape[0] - 1)
        if zmask[by, cx]:
            keep.append(i)
    names = [cls_names[i] for i in keep]
    vmask = np.zeros_like(zmask)
    for i in keep:
        x1, y1, x2, y2 = (np.asarray(xyxy[i]) / scale).astype(int)
        vmask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
    zone_area = zmask.sum()
    n = len(names)
    half = zmask.shape[0] // 2
    near_zone = zmask[half:].sum()
    kb = np.asarray(xyxy[keep], float).reshape(-1, 4)
    near = int((kb[:, 3] > shape[0] / 2).sum()) if n else 0
    if n > 1:                                   # median nearest-neighbour gap, in vehicle body-heights
        pts = np.c_[(kb[:, 0] + kb[:, 2]) / 2, kb[:, 3]]
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
        spacing = float(min(np.median(d.min(1) / np.maximum(kb[:, 3] - kb[:, 1], 1.0)), 10.0))
    else:
        spacing = 10.0
    return {
        "vehicle_count": n,
        "occupancy_pct": 100.0 * (vmask & zmask).sum() / zone_area if zone_area else 0.0,
        "pcu": float(sum(PCU.get(c, 1.0) for c in names)),
        "heavy_pct": 100.0 * sum(c in HEAVY for c in names) / n if n else 0.0,
        "near_occupancy_pct": 100.0 * (vmask[half:] & zmask[half:]).sum() / near_zone if near_zone else 0.0,
        "near_count": near,
        "spacing": spacing,
    }, keep


def boxes_from_result(r):
    b = r.boxes
    xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
    cls = [r.names[int(c)] for c in b.cls.cpu().numpy()] if len(b) else []
    conf = b.conf.cpu().numpy() if len(b) else np.zeros(0)
    ids = b.id.cpu().numpy().astype(int) if (len(b) and b.id is not None) else None
    return xyxy, cls, conf, ids


# ---------------------------------------------------------------- KNN helpers
def load_knn(path=DEFAULT_KNN):
    import joblib
    return joblib.load(path) if os.path.exists(path) else None


def predict_level(knn, feats):
    """knn bundle = {'model': sklearn pipeline, 'features': [...]} -> (label, {label: prob})."""
    if knn is None:
        return None, {}
    x = np.array([[feats[f] for f in knn["features"]]])
    m = knn["model"]
    label = m.predict(x)[0]
    probs = dict(zip(m.classes_, m.predict_proba(x)[0])) if hasattr(m, "predict_proba") else {}
    return label, probs


# ---------------------------------------------------------------- drawing
def draw(frame, xyxy, cls_names, ids=None, zone=None, hud=None, level=None):
    if zone is not None:
        cv2.polylines(frame, [np.asarray(zone, np.int32)], True, (255, 255, 255), 2)
    for i, (b, c) in enumerate(zip(xyxy, cls_names)):
        x1, y1, x2, y2 = map(int, b)
        col = COLORS.get(c, (200, 200, 200))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        lab = c if ids is None else f"{c} #{ids[i]}"
        cv2.putText(frame, lab, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    if hud:
        lines = [f"{k}: {v}" for k, v in hud.items()]
        h = 26 * len(lines) + 12
        cv2.rectangle(frame, (0, 0), (360, h), (0, 0, 0), -1)
        for j, t in enumerate(lines):
            col = LEVEL_COLORS.get(str(level), (255, 255, 255)) if t.startswith("level") else (255, 255, 255)
            cv2.putText(frame, t, (10, 28 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return frame


# ---------------------------------------------------------------- image analysis
def analyze_image(model, img, knn=None, zone=None, conf=0.3, imgsz=960):
    r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    xyxy, cls, _, _ = boxes_from_result(r)
    feats, keep = frame_features(xyxy, cls, img.shape, zone)
    level, probs = predict_level(knn, feats)
    counts = {n: 0 for n in NAMES}
    for i in keep:
        counts[cls[i]] = counts.get(cls[i], 0) + 1
    hud = {"vehicles": feats["vehicle_count"], "occupancy": f"{feats['occupancy_pct']:.1f}%",
           "PCU": f"{feats['pcu']:.1f}", "level": level or "n/a (no KNN)"}
    out = draw(img.copy(), xyxy[keep] if len(keep) else xyxy[:0], [cls[i] for i in keep],
               zone=zone, hud=hud, level=level)
    return {"features": feats, "level": level, "probs": probs, "class_counts": counts, "annotated": out}


# ---------------------------------------------------------------- video analysis
class _Track:
    __slots__ = ("cls", "hist", "stopped_since")
    def __init__(self, c): self.cls, self.hist, self.stopped_since = c, [], None


def analyze_video(model, src, out_path=None, knn=None, zone=None, conf=0.3, imgsz=960,
                  window_s=5.0, tracker="bytetrack.yaml", progress=None, max_frames=None):
    """
    Returns dict with per-window rows, unique counts per class, free-flow speed.
    progress: optional callback(fraction)
    """
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames: total = min(total, max_frames) if total else max_frames

    writer = None
    if out_path:
        for cc in ("avc1", "mp4v"):          # avc1 plays in browsers; mp4v as fallback
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*cc), fps, (W, H))
            if writer.isOpened(): break

    zmask = zone_mask((H, W), zone)
    tracks, unique = {}, {}
    series_t, series_N, spans = [], [], {}      # for the stochastic signal model
    win_frames = max(1, int(round(window_s * fps)))
    win, rows = [], []
    model.predictor = None                   # reset tracker state between videos
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        t = idx / fps
        r = model.track(frame, persist=True, tracker=tracker, conf=conf, imgsz=imgsz, verbose=False)[0]
        xyxy, cls, _, ids = boxes_from_result(r)
        feats, keep = frame_features(xyxy, cls, frame.shape, zmask=zmask)
        series_t.append(t); series_N.append(feats["vehicle_count"])

        speeds, queued = [], []
        if ids is not None:
            for i in keep:
                tid = int(ids[i]); c = cls[i]
                sp = spans.setdefault(tid, [t, t, c]); sp[1] = t
                tr = tracks.setdefault(tid, _Track(c))
                unique.setdefault(tid, c)
                x1, y1, x2, y2 = xyxy[i]
                tr.hist.append((t, (x1 + x2) / 2, y2, max(y2 - y1, 1.0)))
                tr.hist = [h for h in tr.hist if t - h[0] <= 2.0]
                old = next((h for h in tr.hist if t - h[0] >= SPEED_LOOKBACK_S), None)
                if old is None:
                    continue
                dt = t - old[0]
                disp = np.hypot(tr.hist[-1][1] - old[1], tr.hist[-1][2] - old[2])
                v = disp / tr.hist[-1][3] / dt          # body-lengths per second
                speeds.append(v)
                if v < STOP_SPEED:
                    tr.stopped_since = tr.stopped_since if tr.stopped_since is not None else t
                    if t - tr.stopped_since >= STOP_MIN_S:
                        queued.append(y2)
                else:
                    tr.stopped_since = None

        feats["_speeds"] = speeds
        feats["queue_length"] = len(queued)
        feats["queue_extent_pct"] = 100.0 * (max(queued) - min(queued)) / H if len(queued) > 1 else 0.0
        win.append(feats)

        if writer is not None:
            lvl = rows[-1]["level"] if rows else None
            hud = {"vehicles": feats["vehicle_count"], "occupancy": f"{feats['occupancy_pct']:.1f}%",
                   "queue": feats["queue_length"], "unique so far": len(unique), "level": lvl or "..."}
            sel = np.array(keep, int)
            draw(frame, xyxy[sel] if len(sel) else xyxy[:0], [cls[i] for i in keep],
                 ids[sel] if (ids is not None and len(sel)) else None, zone, hud, lvl)
            writer.write(frame)

        idx += 1
        if len(win) >= win_frames:
            rows.append(_close_window(win, t, window_s, knn))
            win = []
        if progress and total:
            progress(min(idx / total, 1.0))

    if win:
        rows.append(_close_window(win, idx / fps, window_s, knn))
    cap.release()
    if writer is not None:
        writer.release()

    # speed index = window median speed / free-flow speed (85th percentile over the whole clip)
    all_speeds = [v for r in rows for v in r.pop("_speeds")]
    free_flow = float(np.percentile(all_speeds, 85)) if all_speeds else 0.0
    for r in rows:
        r["speed_index"] = round(min(r["median_speed"] / free_flow, 1.0), 3) if free_flow > 0 else None
    by_class = {n: 0 for n in NAMES}
    for c in unique.values():
        by_class[c] = by_class.get(c, 0) + 1
    return {"windows": rows, "unique_by_class": by_class, "unique_total": len(unique),
            "free_flow_bl_per_s": round(free_flow, 3), "fps": fps, "frames": idx,
            "series": {"t": series_t, "N": series_N}, "track_spans": [tuple(v) for v in spans.values()]}


def _close_window(win, t_end, window_s, knn):
    feats = {f: float(np.mean([w[f] for w in win])) for f in FRAME_FEATURES}
    speeds = [v for w in win for v in w["_speeds"]]
    level, probs = predict_level(knn, feats)
    row = {"t_start": round(max(t_end - window_s, 0), 2), "t_end": round(t_end, 2)}
    row.update({k: round(v, 2) for k, v in feats.items()})
    row["queue_length"] = round(float(np.mean([w["queue_length"] for w in win])), 2)
    row["queue_extent_pct"] = round(float(np.mean([w["queue_extent_pct"] for w in win])), 2)
    row["median_speed"] = float(np.median(speeds)) if speeds else 0.0
    row["_speeds"] = speeds
    row["level"] = level
    for k, v in probs.items():
        row[f"p_{k}"] = round(float(v), 3)
    return row
