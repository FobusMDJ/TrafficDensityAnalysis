# Live camera mode: phone (IP Webcam app) -> detector + tracker + KNN -> live window + files on your PC.
#
# Usage (from TrafficDensityAnalysis, in knightsight-env):
#   python scripts\live_camera.py --source http://192.168.1.5:8080/video
#   python scripts\live_camera.py --source 0                  (a webcam / DroidCam virtual webcam)
#   python scripts\live_camera.py --source <url> --record     (start with recording ON)
#
# Keys in the window:   q = quit    r = recording on/off    s = save snapshot now
# Results: outputs\live\<date_time>\  (windows.csv, summary.json, snapshots\, recording_*.mp4)
import os, sys, time, argparse
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.traffic import DEFAULT_MODEL, DEFAULT_KNN, load_knn
from src.live import LatestFrameReader, LiveAnalyzer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="stream URL (e.g. http://<phone-ip>:8080/video) or webcam index")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--knn", default=DEFAULT_KNN)
    ap.add_argument("--window", type=float, default=5.0, help="seconds per saved row")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--snap-every", type=float, default=300, help="periodic snapshot interval (s)")
    ap.add_argument("--record", action="store_true", help="start with video recording ON")
    ap.add_argument("--display-width", type=int, default=1280)
    a = ap.parse_args()

    from ultralytics import YOLO
    print("Loading models...")
    model = YOLO(a.model)
    knn = load_knn(a.knn)
    if knn is None: print("!! KNN model not found: congestion level will be blank")

    print(f"Connecting to {a.source} ...")
    reader = LatestFrameReader(a.source)
    t0 = time.time()
    while reader.latest()[0] is None:
        if time.time() - t0 > 15:
            reader.stop(); sys.exit("No frames after 15 s. Check the URL, that phone and PC are on the same "
                                    "Wi-Fi, and that the IP Webcam server is started.")
        time.sleep(0.2)

    live = LiveAnalyzer(model, knn, a.window, a.conf, a.imgsz, snapshot_every_s=a.snap_every)
    if a.record: live.toggle_recording()
    print(f"Running. Saving to {live.dir}\nKeys: q = quit, r = recording on/off, s = snapshot")

    cv2.namedWindow("Traffic Density - LIVE", cv2.WINDOW_NORMAL)
    last_seq = -1
    try:
        while True:
            frame, t, seq = reader.latest()
            if frame is None or seq == last_seq:
                if cv2.waitKey(5) & 0xFF == ord("q"): break
                continue
            last_seq = seq
            out = live.process(frame, t)
            if not reader.connected:
                cv2.putText(out, "STREAM LOST - reconnecting...", (20, out.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            h, w = out.shape[:2]
            cv2.imshow("Traffic Density - LIVE", cv2.resize(out, (a.display_width, int(h * a.display_width / w))))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"): break
            if k == ord("r"): print("Recording", "ON" if live.toggle_recording() else "OFF")
            if k == ord("s"): print("Snapshot:", live.snapshot("manual"))
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        d = live.close()
        cv2.destroyAllWindows()
        print("Session saved to", d)
        print("Signal model N(t):", getattr(live, "signal_model", {}).get("verdict", "n/a"))

if __name__ == "__main__":
    main()
