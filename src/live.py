"""
Live camera mode: reads a phone/IP/webcam stream and analyses it continuously.
Reuses the detector, features and KNN from src/traffic.py (nothing there is changed).

Per session, saved to outputs/live/<YYYY-MM-DD_HH-MM-SS>/ :
    windows.csv      one row per time window (written immediately, crash-safe)
    summary.json     unique vehicles by class, time per level, start/end (updated every window)
    snapshots/       annotated JPG on every level change, every N minutes, and on demand
    recording_*.mp4  annotated video, only while recording is switched on
"""
import os, csv, json, time, threading, datetime
from collections import deque
import numpy as np
import cv2

from src.traffic import (FRAME_FEATURES, NAMES, STOP_SPEED, STOP_MIN_S, SPEED_LOOKBACK_S,
                         boxes_from_result, frame_features, zone_mask, predict_level, draw, ROOT)

LIVE_ROOT = os.path.join(ROOT, "outputs", "live")


# ------------------------------------------------------------------ stream reader
class LatestFrameReader:
    """Reads the stream on its own thread and keeps only the newest frame (no lag build-up).
    Reconnects automatically if the phone stream drops."""
    def __init__(self, source, reconnect_s=2.0):
        self.source = int(source) if str(source).isdigit() else source
        self.reconnect_s = reconnect_s
        self.frame, self.t, self.seq = None, 0.0, 0
        self.connected, self.running = False, True
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        cap = self._open()
        while self.running:
            ok, f = cap.read() if cap.isOpened() else (False, None)
            if not ok:
                self.connected = False
                cap.release(); time.sleep(self.reconnect_s); cap = self._open(); continue
            with self.lock:
                self.frame, self.t, self.seq = f, time.time(), self.seq + 1
                self.connected = True
        cap.release()

    def latest(self):
        with self.lock:
            return (None, 0.0, self.seq) if self.frame is None else (self.frame.copy(), self.t, self.seq)

    def stop(self):
        self.running = False; self.th.join(timeout=3)


# ------------------------------------------------------------------ live analyser
class _Track:
    __slots__ = ("cls", "hist", "stopped_since", "last_seen")
    def __init__(self, c): self.cls, self.hist, self.stopped_since, self.last_seen = c, [], None, 0.0


class LiveAnalyzer:
    def __init__(self, model, knn=None, window_s=5.0, conf=0.3, imgsz=960, zone=None,
                 snapshot_every_s=300, free_flow_history_s=600, tracker="bytetrack.yaml", out_root=LIVE_ROOT):
        self.model, self.knn = model, knn
        self.window_s, self.conf, self.imgsz, self.zone, self.tracker = window_s, conf, imgsz, zone, tracker
        self.snapshot_every_s, self.ff_hist_s = snapshot_every_s, free_flow_history_s
        self.dir = os.path.join(out_root, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(os.path.join(self.dir, "snapshots"), exist_ok=True)
        self.csv_path = os.path.join(self.dir, "windows.csv")
        self._csv, self._csv_writer = None, None
        self.model.predictor = None                       # fresh tracker state
        self.tracks, self.unique = {}, {}
        self.speed_hist = deque()                         # (t, speed) for rolling free-flow reference
        self.win, self.win_start = [], None
        self.rows, self.level, self.level_time = [], None, {}
        self.start = time.time(); self.last_snap = 0.0
        self.zmask, self.shape = None, None
        self.writer, self.rec_path, self.rec_fps = None, None, None
        self.recording = False
        self.fps_hist = deque(maxlen=30)
        self.last_state = {}
        self.series_t, self.series_N, self.spans = [], [], {}   # for the stochastic signal model

    # -------------------------------------------------- per frame
    def process(self, frame, t):
        if self.shape != frame.shape[:2]:
            self.shape = frame.shape[:2]; self.zmask = zone_mask(frame.shape, self.zone)
        if self.win_start is None: self.win_start = t
        self.fps_hist.append(t)

        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf,
                             imgsz=self.imgsz, verbose=False)[0]
        xyxy, cls, _, ids = boxes_from_result(r)
        feats, keep = frame_features(xyxy, cls, frame.shape, zmask=self.zmask)
        self.series_t.append(t - self.start); self.series_N.append(feats["vehicle_count"])

        speeds, queued = [], []
        if ids is not None:
            for i in keep:
                tid, c = int(ids[i]), cls[i]
                tr = self.tracks.setdefault(tid, _Track(c)); tr.last_seen = t
                sp = self.spans.setdefault(tid, [t - self.start, t - self.start, c]); sp[1] = t - self.start
                self.unique.setdefault(tid, c)
                x1, y1, x2, y2 = xyxy[i]
                tr.hist.append((t, (x1 + x2) / 2, y2, max(y2 - y1, 1.0)))
                tr.hist = [h for h in tr.hist if t - h[0] <= 2.0]
                old = next((h for h in tr.hist if t - h[0] >= SPEED_LOOKBACK_S), None)
                if old is None: continue
                v = np.hypot(tr.hist[-1][1] - old[1], tr.hist[-1][2] - old[2]) / tr.hist[-1][3] / (t - old[0])
                speeds.append(v); self.speed_hist.append((t, v))
                if v < STOP_SPEED:
                    tr.stopped_since = tr.stopped_since if tr.stopped_since is not None else t
                    if t - tr.stopped_since >= STOP_MIN_S: queued.append(y2)
                else:
                    tr.stopped_since = None
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > 5.0]:
            del self.tracks[tid]                          # forget vehicles gone for 5 s
        while self.speed_hist and t - self.speed_hist[0][0] > self.ff_hist_s:
            self.speed_hist.popleft()

        feats["_speeds"] = speeds
        feats["queue_length"] = len(queued)
        self.win.append(feats)
        if t - self.win_start >= self.window_s:
            self._close_window(t, frame, xyxy, cls, ids, keep)

        fps = (len(self.fps_hist) - 1) / (self.fps_hist[-1] - self.fps_hist[0]) if len(self.fps_hist) > 1 else 0.0
        hud = {"vehicles": feats["vehicle_count"], "occupancy": f"{feats['occupancy_pct']:.1f}%",
               "queue": feats["queue_length"], "unique": len(self.unique),
               "speed idx": self.last_state.get("speed_index", "warming up"),
               "level": self.level or "...", "fps": f"{fps:.1f}" + ("  REC" if self.recording else "")}
        sel = np.array(keep, int)
        out = draw(frame.copy(), xyxy[sel] if len(sel) else xyxy[:0], [cls[i] for i in keep],
                   ids[sel] if (ids is not None and len(sel)) else None, self.zone, hud, self.level)
        if self.recording: self._write_video(out, fps)
        self._last_annot = out
        return out

    # -------------------------------------------------- windows / saving
    def _free_flow(self):
        if len(self.speed_hist) < 50: return None        # not enough data yet (warm-up)
        return float(np.percentile([v for _, v in self.speed_hist], 85))

    def _close_window(self, t, frame, xyxy, cls, ids, keep):
        win = self.win
        feats = {f: float(np.mean([w[f] for w in win])) for f in FRAME_FEATURES}
        speeds = [v for w in win for v in w["_speeds"]]
        level, probs = predict_level(self.knn, feats)
        ff = self._free_flow()
        med = float(np.median(speeds)) if speeds else 0.0
        row = {"time": datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S"),
               "elapsed_s": round(t - self.start, 1)}
        row.update({k: round(v, 2) for k, v in feats.items()})
        row["queue_length"] = round(float(np.mean([w["queue_length"] for w in win])), 2)
        row["speed_index"] = round(min(med / ff, 1.0), 3) if ff else ""
        row["unique_so_far"] = len(self.unique)
        row["level"] = level or ""
        for k in ("low", "medium", "high"):
            row[f"p_{k}"] = round(float(probs.get(k, 0.0)), 3) if probs else ""
        self._append_csv(row)
        self.rows.append(row); self.last_state = row
        if level:
            self.level_time[level] = self.level_time.get(level, 0.0) + (t - self.win_start)
        changed = level is not None and level != self.level
        self.level = level or self.level
        self.win, self.win_start = [], t
        if changed:
            self.snapshot(f"level_{level}")
        elif t - self.last_snap >= self.snapshot_every_s:
            self.snapshot("periodic")
        self._write_summary()

    def _append_csv(self, row):
        if self._csv is None:
            self._csv = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv, fieldnames=list(row.keys()))
            self._csv_writer.writeheader()
        self._csv_writer.writerow(row); self._csv.flush()

    def snapshot(self, tag="manual"):
        img = getattr(self, "_last_annot", None)
        if img is None: return None
        p = os.path.join(self.dir, "snapshots", f"{datetime.datetime.now():%H-%M-%S}_{tag}.jpg")
        cv2.imwrite(p, img); self.last_snap = time.time()
        return p

    def _write_summary(self, final=False):
        by_class = {n: 0 for n in NAMES}
        for c in self.unique.values(): by_class[c] = by_class.get(c, 0) + 1
        s = {"started": datetime.datetime.fromtimestamp(self.start).isoformat(timespec="seconds"),
             "updated": datetime.datetime.now().isoformat(timespec="seconds"), "finished": final,
             "duration_s": round(time.time() - self.start, 1), "windows": len(self.rows),
             "unique_vehicles_total": len(self.unique), "unique_vehicles_by_class": by_class,
             "seconds_per_level": {k: round(v, 1) for k, v in self.level_time.items()},
             "settings": {"window_s": self.window_s, "conf": self.conf, "imgsz": self.imgsz}}
        with open(os.path.join(self.dir, "summary.json"), "w") as f: json.dump(s, f, indent=2)

    # -------------------------------------------------- recording switch
    def toggle_recording(self):
        self.recording = not self.recording
        if not self.recording and self.writer is not None:
            self.writer.release(); self.writer = None
        return self.recording

    def _write_video(self, frame, fps):
        if self.writer is None:
            if len(self.fps_hist) < 10 or fps <= 0: return  # wait for a stable fps estimate
            self.rec_fps = round(fps, 1)
            self.rec_path = os.path.join(self.dir, f"recording_{datetime.datetime.now():%H-%M-%S}.mp4")
            h, w = frame.shape[:2]
            for cc in ("avc1", "mp4v"):
                self.writer = cv2.VideoWriter(self.rec_path, cv2.VideoWriter_fourcc(*cc), self.rec_fps, (w, h))
                if self.writer.isOpened(): break
        self.writer.write(frame)

    def close(self):
        if self.writer is not None: self.writer.release(); self.writer = None
        if self.win:
            self._close_window(time.time(), None, None, None, None, None)
        self._write_summary(final=True)
        if self._csv: self._csv.close()
        try:                                   # stochastic signal model of N(t) for the session
            from src.signal_model import model_poisson
            self.signal_model = model_poisson(self.series_t, self.series_N, list(self.spans.values()),
                                              out_dir=self.dir, name="live session")
        except Exception as e:
            self.signal_model = {"verdict": f"signal model failed: {e}"}
        return self.dir
