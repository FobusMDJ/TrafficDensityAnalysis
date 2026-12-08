# Traffic Density Detection: local web app
# Run:  streamlit run app.py      -> opens http://localhost:8501
import os, sys, time, json, tempfile, uuid
import numpy as np, pandas as pd, cv2, streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.traffic import (DEFAULT_MODEL, DEFAULT_KNN, NAMES, load_knn, analyze_image, analyze_video)
from src.signal_model import model_poisson

OUT_DIR = os.path.join(ROOT, "outputs"); os.makedirs(OUT_DIR, exist_ok=True)
st.set_page_config(page_title="Traffic Density Detection", layout="wide")

@st.cache_resource
def get_model(path):
    from ultralytics import YOLO
    return YOLO(path)

@st.cache_resource
def get_live_model(path):            # separate instance: live tracking never clashes with uploads
    from ultralytics import YOLO
    return YOLO(path)

@st.cache_resource
def get_knn(path):
    return load_knn(path)

LEVEL_EMOJI = {"low": "🟢 LOW", "medium": "🟠 MEDIUM", "high": "🔴 HIGH"}

# ---------------- sidebar
mode = st.sidebar.radio("Mode", ["Upload image / video", "Live camera"])
st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Detector weights", DEFAULT_MODEL)
knn_path = st.sidebar.text_input("KNN model", DEFAULT_KNN)
conf = st.sidebar.slider("Detection confidence", 0.1, 0.9, 0.3, 0.05)
imgsz = st.sidebar.select_slider("Image size", [640, 800, 960, 1280], 960)
window_s = st.sidebar.slider("Window (seconds)", 2, 30, 5)
use_zone = st.sidebar.checkbox("Analyse only a road zone (polygon)")
zone = None
if use_zone:
    txt = st.sidebar.text_area("Zone points x,y; x,y; ... (pixels of the original frame)",
                               "0,540; 1920,540; 1920,1080; 0,1080")
    try:
        zone = [[float(v) for v in p.split(",")] for p in txt.split(";") if p.strip()]
    except ValueError:
        st.sidebar.error("Bad zone format"); zone = None

st.title("Traffic Density Detection")
st.caption("YOLO26 vehicle detector (fine-tuned) → traffic features → KNN congestion level")

if not os.path.exists(model_path):
    st.error(f"Detector weights not found: {model_path}"); st.stop()
model = get_model(model_path)
knn = get_knn(knn_path)
if knn is None:
    st.warning("KNN model not found: congestion level will be blank. Train it with scripts\\train_knn.py.")


def show_signal_model(sm):
    st.markdown(f"**{sm['verdict']}**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("λ̂ (mean vehicles in view)", sm.get("mean", "–"))
    m2.metric("Variance", sm.get("variance", "–"))
    m3.metric("Dispersion Var/Mean", sm.get("dispersion_index", "–"))
    m4.metric("Chi-square p", sm.get("chi2_p", "–"))
    if "littles_law_predicted_mean" in sm:
        st.caption(f"Theory check (M/G/∞, Little’s law): arrival rate {sm['arrival_rate_per_min']}/min × "
                   f"mean time in view {sm['mean_time_in_view_s']} s = {sm['littles_law_predicted_mean']} vehicles "
                   f"predicted vs {sm['mean']} observed ({sm['littles_law_error_pct']}% difference).")
    if sm.get("plot"):
        st.image(sm["plot"], width="stretch")
    with st.expander("Full signal-model report"):
        st.json({k: v for k, v in sm.items() if k != "plot"})

def upload_page():
    up = st.file_uploader("Upload a road image or video", type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"])
    if up is None:
        st.info("Upload a file to start."); return

    ext = os.path.splitext(up.name)[1].lower()

    # ---------------- image
    if ext in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        res = analyze_image(model, img, knn, zone, conf, imgsz)
        f = res["features"]
        c1, c2 = st.columns([3, 1])
        c1.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB), width="stretch")
        with c2:
            st.subheader("Congestion")
            st.markdown(f"## {LEVEL_EMOJI.get(res['level'], 'n/a')}")
            if res["probs"]:
                st.bar_chart(pd.Series(res["probs"]).reindex(["low", "medium", "high"]))
            st.metric("Vehicles", f["vehicle_count"])
            st.metric("Occupancy", f"{f['occupancy_pct']:.1f} %")
            st.metric("PCU", f"{f['pcu']:.1f}")
            st.metric("Heavy vehicles", f"{f['heavy_pct']:.0f} %")
        st.subheader("Vehicles by class")
        st.dataframe(pd.DataFrame([res["class_counts"]]), hide_index=True)
        st.caption("Speed index and queue length need motion, so they are only computed for videos.")

    # ---------------- video
    else:
        src = os.path.join(tempfile.gettempdir(), f"tda_{uuid.uuid4().hex[:8]}{ext}")
        open(src, "wb").write(up.read())
        out_path = os.path.join(OUT_DIR, f"{os.path.splitext(up.name)[0]}_annotated.mp4")
        bar = st.progress(0.0, text="Analysing video…")
        res = analyze_video(model, src, out_path, knn, zone, conf, imgsz, window_s,
                            progress=lambda p: bar.progress(p, text=f"Analysing video… {p*100:.0f}%"))
        bar.empty()
        df = pd.DataFrame(res["windows"])
        df.to_csv(os.path.join(OUT_DIR, f"{os.path.splitext(up.name)[0]}_windows.csv"), index=False)

        c1, c2 = st.columns([3, 2])
        with c1:
            st.video(open(out_path, "rb").read())
            st.download_button("Download annotated video", open(out_path, "rb"), os.path.basename(out_path))
        with c2:
            st.subheader("Overall")
            if df["level"].notna().any():
                st.markdown(f"Most common level: **{LEVEL_EMOJI.get(df['level'].mode()[0], '')}**")
                st.write(df["level"].value_counts().rename("windows"))
            st.metric("Unique vehicles (tracked)", res["unique_total"])
            st.metric("Avg occupancy", f"{df['occupancy_pct'].mean():.1f} %")
            st.metric("Max queue (vehicles)", f"{df['queue_length'].max():.1f}")
            st.dataframe(pd.DataFrame([res["unique_by_class"]]), hide_index=True)

        st.subheader("Over time")
        df["time"] = df["t_end"]
        a, b = st.columns(2)
        a.line_chart(df.set_index("time")[["vehicle_count", "pcu"]])
        b.line_chart(df.set_index("time")[["occupancy_pct", "heavy_pct"]])
        a.line_chart(df.set_index("time")[["queue_length"]])
        if df["speed_index"].notna().any():
            b.line_chart(df.set_index("time")[["speed_index"]])
        st.dataframe(df.drop(columns=["time", "median_speed"]), hide_index=True, width="stretch")
        st.download_button("Download window table (CSV)", df.to_csv(index=False), "windows.csv")
        st.caption("Speed index = typical speed in the window ÷ free-flow speed of this clip (1 = free flow, ~0 = stopped). "
                   "Queue length = vehicles stopped for ≥1 s.")

        # ---------------- stochastic signal model of N(t)
        st.subheader("Signal model: N(t) as a Poisson process")
        sm_dir = os.path.join(OUT_DIR, f"{os.path.splitext(up.name)[0]}_signal")
        sm = model_poisson(res["series"]["t"], res["series"]["N"], res["track_spans"], out_dir=sm_dir,
                           name=os.path.splitext(up.name)[0])
        show_signal_model(sm)
        st.caption(f"Saved to {sm_dir}")
        try: os.remove(src)
        except OSError: pass

def live_page():
    from src.live import LatestFrameReader, LiveAnalyzer
    ss = st.session_state
    st.subheader("Live camera")
    st.caption("Android: open IP Webcam → Start server. Phone and PC on the same Wi-Fi. "
               "Use the address shown in the app + /video. Press Stop to finish: that saves the session and builds the signal model.")
    src = st.text_input("Stream URL (or webcam number, e.g. 0)", ss.get("live_src", "http://192.168.1.5:8080/video"))
    running = "live" in ss
    c1, c2, c3, c4 = st.columns(4)
    start = c1.button("▶ Start", disabled=running, type="primary", width="stretch")
    stop = c2.button("■ Stop", disabled=not running, width="stretch")
    snap = c3.button("Snapshot", disabled=not running, width="stretch")
    rec = c4.toggle("Record video", value=ss.get("live_rec", False))
    ss.live_rec = rec

    if start and not running:
        ss.live_src = src
        reader = LatestFrameReader(src.strip())
        with st.spinner("Connecting to the camera…"):
            t0 = time.time()
            while reader.latest()[0] is None and time.time() - t0 < 15:
                time.sleep(0.2)
        if reader.latest()[0] is None:
            reader.stop()
            st.error("No video after 15 s. Open the same address in your browser to check it; make sure phone and PC "
                     "are on the same Wi-Fi and the IP Webcam server is started.")
            return
        an = LiveAnalyzer(get_live_model(model_path), knn, window_s, conf, imgsz, zone)
        ss.live = {"reader": reader, "an": an, "seq": -1}
        ss.pop("live_done", None)
        st.rerun()

    if stop and running:
        L = ss.pop("live")
        L["reader"].stop()
        with st.spinner("Saving the session and building the signal model…"):
            d = L["an"].close()
        ss.live_done = {"dir": d, "rows": list(L["an"].rows), "sm": getattr(L["an"], "signal_model", {})}
        st.rerun()

    if "live" in ss:
        L = ss.live; an = L["an"]; reader = L["reader"]
        if snap: an.snapshot("manual")
        if rec != an.recording: an.toggle_recording()
        st.caption(f"Saving to {an.dir}")
        left, right = st.columns([3, 1])
        img_ph = left.empty()
        with right:
            level_ph = st.empty()
            mph = {k: st.empty() for k in ("Vehicles", "Occupancy", "Queue", "Unique vehicles", "Speed index", "FPS")}
            status_ph = st.empty()
        chart_ph = st.empty()
        last_ui = last_chart = last_status = 0.0
        while True:                                  # any button click interrupts this loop and reruns the page
            now = time.time()
            if now - last_status > 0.5:
                if reader.connected: status_ph.caption("● streaming" + ("  · REC" if an.recording else ""))
                else: status_ph.warning("Stream lost: reconnecting…")
                last_status = now
            frame, t, seq = reader.latest()
            if frame is None or seq == L["seq"]:
                time.sleep(0.01); continue
            L["seq"] = seq
            out = an.process(frame, t)
            if now - last_ui > 0.15:
                small = cv2.resize(out, (960, int(out.shape[0] * 960 / out.shape[1])))
                img_ph.image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), width="stretch")
                w = an.win[-1] if an.win else {}
                fps = (len(an.fps_hist) - 1) / (an.fps_hist[-1] - an.fps_hist[0]) if len(an.fps_hist) > 1 else 0
                level_ph.markdown(f"### {LEVEL_EMOJI.get(an.level, '…')}")
                mph["Vehicles"].metric("Vehicles", w.get("vehicle_count", "–"))
                mph["Occupancy"].metric("Occupancy", f"{w.get('occupancy_pct', 0):.1f} %")
                mph["Queue"].metric("Queue", w.get("queue_length", "–"))
                mph["Unique vehicles"].metric("Unique vehicles", len(an.unique))
                mph["Speed index"].metric("Speed index", an.last_state.get("speed_index", "") or "warming up")
                mph["FPS"].metric("FPS", f"{fps:.1f}")
                last_ui = now
            if now - last_chart > 2 and an.rows:
                df = pd.DataFrame(an.rows).set_index("elapsed_s")
                chart_ph.line_chart(df[["vehicle_count", "occupancy_pct", "queue_length"]])
                last_chart = now

    elif "live_done" in ss:
        D = ss.live_done
        st.success(f"Session saved to {D['dir']}")
        try: summ = json.load(open(os.path.join(D["dir"], "summary.json")))
        except Exception: summ = {}
        a, b, c = st.columns(3)
        a.metric("Duration", f"{summ.get('duration_s', 0):.0f} s")
        b.metric("Unique vehicles", summ.get("unique_vehicles_total", "–"))
        c.metric("Windows", summ.get("windows", "–"))
        if summ.get("unique_vehicles_by_class"):
            st.dataframe(pd.DataFrame([summ["unique_vehicles_by_class"]]), hide_index=True)
        if D["rows"]:
            df = pd.DataFrame(D["rows"]).set_index("elapsed_s")
            st.line_chart(df[["vehicle_count", "occupancy_pct", "queue_length"]])
            if df["level"].astype(str).str.len().gt(0).any():
                st.write(df["level"].value_counts().rename("windows per level"))
            st.dataframe(df.reset_index(), hide_index=True, width="stretch")
        st.subheader("Signal model: N(t) as a Poisson process")
        show_signal_model(D["sm"])
    else:
        st.info("Enter the stream address and press Start.")


if mode == "Live camera":
    live_page()
else:
    upload_page()
