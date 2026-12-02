# Traffic Density Detection: local web app
# Run:  streamlit run app.py      -> opens http://localhost:8501
import os, sys, tempfile, uuid
import numpy as np, pandas as pd, cv2, streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.traffic import (DEFAULT_MODEL, DEFAULT_KNN, NAMES, load_knn, analyze_image, analyze_video)

OUT_DIR = os.path.join(ROOT, "outputs"); os.makedirs(OUT_DIR, exist_ok=True)
st.set_page_config(page_title="Traffic Density Detection", layout="wide")

@st.cache_resource
def get_model(path):
    from ultralytics import YOLO
    return YOLO(path)

@st.cache_resource
def get_knn(path):
    return load_knn(path)

# ---------------- sidebar
st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Detector weights", DEFAULT_MODEL)
knn_path = st.sidebar.text_input("KNN model", DEFAULT_KNN)
conf = st.sidebar.slider("Detection confidence", 0.1, 0.9, 0.3, 0.05)
imgsz = st.sidebar.select_slider("Image size", [640, 800, 960, 1280], 960)
window_s = st.sidebar.slider("Video window (seconds)", 2, 30, 5)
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

up = st.file_uploader("Upload a road image or video", type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"])
if up is None:
    st.info("Upload a file to start."); st.stop()

ext = os.path.splitext(up.name)[1].lower()
LEVEL_EMOJI = {"low": "🟢 LOW", "medium": "🟠 MEDIUM", "high": "🔴 HIGH"}

# ---------------- image
if ext in (".jpg", ".jpeg", ".png", ".bmp"):
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    res = analyze_image(model, img, knn, zone, conf, imgsz)
    f = res["features"]
    c1, c2 = st.columns([3, 1])
    c1.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)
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
    st.dataframe(df.drop(columns=["time", "median_speed"]), hide_index=True, use_container_width=True)
    st.download_button("Download window table (CSV)", df.to_csv(index=False), "windows.csv")
    st.caption("Speed index = typical speed in the window ÷ free-flow speed of this clip (1 = free flow, ~0 = stopped). "
               "Queue length = vehicles stopped for ≥1 s.")
    try: os.remove(src)
    except OSError: pass
