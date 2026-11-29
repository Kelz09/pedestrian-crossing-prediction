"""Non-visual bounding-box motion and vehicle-speed baselines on PIE across prediction horizons."""

import argparse
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPLITS = {
    "train": ["set01", "set02", "set04"],
    "val": ["set05", "set06"],
    "test": ["set03"],
}

FEATURE_SETS = {
    "bbox_static": ["cx", "cy", "w", "h", "dist_center"],
    "bbox_motion": ["cx", "cy", "w", "h", "vx", "vy", "dh", "dist_center"],
    "obd_speed_only": ["spd_now", "spd_mean"],
    "bbox_motion_plus_speed": ["cx", "cy", "w", "h", "vx", "vy", "dh", "dist_center", "spd_now", "spd_mean"],
}


def load_tracks(db, set_ids):
    tracks = []
    for sid in sorted(set_ids):
        for vid in sorted(db[sid]):
            pa = db[sid][vid]["ped_annotations"]
            va = db[sid][vid]["vehicle_annotations"]
            for pid in sorted(pa):
                fids = pa[pid]["frames"]
                cp = pa[pid]["attributes"]["crossing_point"]
                end_idx = fids.index(cp)
                if end_idx + 1 < 15:
                    continue
                sub_fids = fids[: end_idx + 1]
                boxes = np.asarray(pa[pid]["bbox"][: end_idx + 1], dtype=np.float64)
                speeds = np.asarray([va[f]["OBD_speed"] for f in sub_fids], dtype=np.float64)
                y = int(pa[pid]["attributes"]["crossing"] > 0)
                tracks.append({"boxes": boxes, "speeds": speeds, "y": y})
    return tracks


def extract_features(tracks, horizon_frames, cols, window_frames=30):
    X, y = [], []
    for tr in tracks:
        end = len(tr["boxes"]) - 1 - horizon_frames
        if end < 14:
            continue
        start = max(0, end - window_frames)
        b = tr["boxes"][start : end + 1]
        s = tr["speeds"][start : end + 1]
        cx = (b[:, 0] + b[:, 2]) / 2.0 / 1920.0
        cy = (b[:, 1] + b[:, 3]) / 2.0 / 1080.0
        w = (b[:, 2] - b[:, 0]) / 1920.0
        h = (b[:, 3] - b[:, 1]) / 1080.0
        dt = max(len(b) - 1, 1) / 30.0
        vals = {
            "cx": cx[-1],
            "cy": cy[-1],
            "w": w[-1],
            "h": h[-1],
            "vx": (cx[-1] - cx[0]) / dt,
            "vy": (cy[-1] - cy[0]) / dt,
            "dh": (h[-1] - h[0]) / dt,
            "dist_center": abs(cx[-1] - 0.5),
            "spd_now": s[-1],
            "spd_mean": float(s.mean()),
        }
        X.append([vals[c] for c in cols])
        y.append(tr["y"])
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pie-db", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    with open(args.pie_db, "rb") as f:
        db = pickle.load(f)

    train_tracks = load_tracks(db, SPLITS["train"])
    test_tracks = load_tracks(db, SPLITS["test"])

    rows = []
    for h_sec in [0.0, 0.5, 1.0, 1.5, 2.0]:
        hf = int(round(h_sec * 30))
        for fname, cols in FEATURE_SETS.items():
            Xtr, ytr = extract_features(train_tracks, hf, cols)
            Xte, yte = extract_features(test_tracks, hf, cols)
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
            clf.fit(Xtr, ytr)
            preds = clf.predict(Xte)
            tn, fp, fn, tp = confusion_matrix(yte, preds).ravel()
            rows.append({
                "feature_set": fname,
                "horizon_s": -h_sec if h_sec > 0 else 0.0,
                "n_train": len(ytr),
                "n_test": len(yte),
                "n_test_pos": int(yte.sum()),
                "f1": round(float(f1_score(yte, preds)), 4),
                "precision": round(float(precision_score(yte, preds)), 4),
                "recall": round(float(recall_score(yte, preds)), 4),
                "false_negative_rate": round(float(fn / (fn + tp)), 4),
                "false_positive_rate": round(float(fp / (fp + tn)), 4),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
