# Trains the congestion-level KNN on detector features of your labelled images.
#   1. runs models\vehicle_detector.pt on every image in data\congestion\labeled\{low,medium,high}
#   2. features: vehicle_count, occupancy_pct, pcu, heavy_pct   (cached in data\congestion\features.csv)
#   3. StandardScaler + KNN, k chosen by 5-fold cross-validation
#   4. compares with SVM, Random Forest, Logistic Regression on the same split
#   5. saves models\congestion_knn.joblib  and a report in runs\knn\
# Usage:  python scripts\train_knn.py            (add --refresh to recompute features)
import os, sys, json, argparse
import numpy as np, pandas as pd, cv2, joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.traffic import DEFAULT_MODEL, DEFAULT_KNN, FRAME_FEATURES, KNN_FEATURES, boxes_from_result, frame_features

LAB = os.path.join(ROOT, "data", "congestion", "labeled")
FEAT_CSV = os.path.join(ROOT, "data", "congestion", "features.csv")
REPORT = os.path.join(ROOT, "runs", "knn")
ORDER = ["low", "medium", "high"]

def extract(model_path, imgsz, conf):
    from ultralytics import YOLO
    model = YOLO(model_path)
    rows = []
    for lv in ORDER:
        d = os.path.join(LAB, lv)
        files = [f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"{lv}: {len(files)} images")
        for f in files:
            img = cv2.imread(os.path.join(d, f))
            if img is None: continue
            r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
            xyxy, cls, _, _ = boxes_from_result(r)
            feats, _ = frame_features(xyxy, cls, img.shape)
            rows.append({"file": f, "label": lv, **feats})
    df = pd.DataFrame(rows); df.to_csv(FEAT_CSV, index=False)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    os.makedirs(REPORT, exist_ok=True); os.makedirs(os.path.dirname(DEFAULT_KNN), exist_ok=True)

    df = pd.read_csv(FEAT_CSV) if (os.path.exists(FEAT_CSV) and not a.refresh) else None
    if df is None or any(f not in df.columns for f in FRAME_FEATURES):
        df = extract(a.model, a.imgsz, a.conf)
    print("\nSamples per level:", df["label"].value_counts().to_dict())
    print(df.groupby("label")[FRAME_FEATURES].mean().reindex(ORDER).round(2).to_string())
    print("KNN uses:", KNN_FEATURES)

    X, y = df[KNN_FEATURES].to_numpy(dtype=float), df["label"].astype(str).to_numpy(dtype=object)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    knn = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                       {"kneighborsclassifier__n_neighbors": list(range(1, 32, 2)),
                        "kneighborsclassifier__weights": ["uniform", "distance"]},
                       cv=cv, scoring="f1_macro").fit(Xtr, ytr)
    k_scores = pd.DataFrame(knn.cv_results_)[["param_kneighborsclassifier__n_neighbors",
                                              "param_kneighborsclassifier__weights", "mean_test_score"]]
    k_scores.columns = ["k", "weights", "cv_f1_macro"]; k_scores.to_csv(os.path.join(REPORT, "k_search.csv"), index=False)
    print("\nBest KNN:", knn.best_params_, f"CV macro-F1 {knn.best_score_:.3f}")

    others = {
        "SVM (RBF)": GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                                  {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.1, 1]}, cv=cv, scoring="f1_macro"),
        "Random Forest": GridSearchCV(RandomForestClassifier(random_state=42),
                                      {"n_estimators": [100, 300], "max_depth": [None, 5, 10]}, cv=cv, scoring="f1_macro"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }
    results = []
    models = {"KNN": knn.best_estimator_}
    for name, m in others.items():
        m.fit(Xtr, ytr); models[name] = m.best_estimator_ if hasattr(m, "best_estimator_") else m
    for name, m in models.items():
        p = m.predict(Xte)
        results.append({"model": name, "test_accuracy": round(accuracy_score(yte, p), 3),
                        "test_macro_f1": round(f1_score(yte, p, average="macro"), 3)})
    res = pd.DataFrame(results); res.to_csv(os.path.join(REPORT, "model_comparison.csv"), index=False)
    print("\nTest set comparison:\n", res.to_string(index=False))

    best = models["KNN"]
    pred = best.predict(Xte)
    rep = classification_report(yte, pred, labels=ORDER, digits=3)
    print("\nKNN test report:\n", rep)
    with open(os.path.join(REPORT, "knn_report.txt"), "w") as f:
        f.write(f"Best params: {knn.best_params_}\nCV macro-F1: {knn.best_score_:.3f}\n\n{rep}\n\n{res.to_string(index=False)}\n")
    ConfusionMatrixDisplay.from_predictions(yte, pred, labels=ORDER, cmap="Blues")
    plt.title("KNN congestion level (test set)"); plt.savefig(os.path.join(REPORT, "knn_confusion_matrix.png"), dpi=150); plt.close()
    ks = k_scores[k_scores.weights == knn.best_params_["kneighborsclassifier__weights"]]
    plt.plot(ks.k, ks.cv_f1_macro, marker="o"); plt.xlabel("k"); plt.ylabel("CV macro-F1")
    plt.title("Choosing k"); plt.grid(alpha=.3); plt.savefig(os.path.join(REPORT, "k_vs_f1.png"), dpi=150); plt.close()

    # final model: refit best settings on ALL labelled data
    final = make_pipeline(StandardScaler(), KNeighborsClassifier(
        n_neighbors=knn.best_params_["kneighborsclassifier__n_neighbors"],
        weights=knn.best_params_["kneighborsclassifier__weights"])).fit(X, y)
    joblib.dump({"model": final, "features": KNN_FEATURES, "params": knn.best_params_}, DEFAULT_KNN)
    print("\nSaved", DEFAULT_KNN, "| report in", REPORT)

if __name__ == "__main__":
    main()
