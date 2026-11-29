"""Evaluate Model B v3 confusion matrix, prediction horizon (-2.0s to 0.0s), and error breakdown on PIE test set."""

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


class TemporalHead(nn.Module):
    def __init__(self, feature_dim=1280, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, features):
        _, (h_n, _) = self.lstm(features)
        return self.classifier(self.dropout(h_n[-1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a-ckpt", required=True)
    parser.add_argument("--model-b-ckpt", required=True)
    parser.add_argument("--test-single-h5", required=True)
    parser.add_argument("--test-temporal-h5", required=True)
    parser.add_argument("--test-meta-csv", required=True)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    os.makedirs(args.results_dir, exist_ok=True)

    meta_df = pd.read_csv(args.test_meta_csv)
    full2s_mask = meta_df["is_full_2s"].values.astype(bool)

    model_a = models.mobilenet_v2(weights=None)
    model_a.classifier[0] = nn.Dropout(p=0.5)
    model_a.classifier[1] = nn.Linear(model_a.last_channel, 2)
    model_a.load_state_dict(torch.load(args.model_a_ckpt, map_location="cpu"))
    model_a.eval().to(device)

    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features.eval().to(device)
    head_b = TemporalHead()
    head_b.load_state_dict(torch.load(args.model_b_ckpt, map_location="cpu"))
    head_b.eval().to(device)

    with h5py.File(args.test_single_h5, "r") as hf:
        single_imgs = hf["images"][:]
        single_lbls = hf["labels"][:]

    with h5py.File(args.test_temporal_h5, "r") as hf:
        temp_imgs = hf["images"][:]
        temp_lbls = hf["labels"][:]

    assert np.array_equal(single_lbls, temp_lbls), "Label mismatch between single and temporal HDF5!"
    assert np.array_equal(temp_lbls, meta_df["y_binary"].values), "Label mismatch with metadata CSV!"

    def eval_a(imgs_arr):
        probs, preds = [], []
        with torch.no_grad():
            for i in range(0, len(imgs_arr), 32):
                x = torch.from_numpy(imgs_arr[i : i + 32]).permute(0, 3, 1, 2).float() / 255.0
                x = normalize(x).to(device)
                out = model_a(x)
                probs.extend(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
                preds.extend(out.argmax(dim=1).cpu().numpy())
        return np.asarray(preds), np.asarray(probs)

    # Extract temporal features once across all 16 slots (batch 8 = 128 frames to avoid MPS memory spikes)
    print("Extracting Model B v3 MobileNetV2 test features...", flush=True)
    feats_list = []
    with torch.no_grad():
        for i in range(0, len(temp_imgs), 8):
            chunk = temp_imgs[i : i + 8]
            b, t, h, w, c = chunk.shape
            x = torch.from_numpy(chunk).permute(0, 1, 4, 2, 3).float() / 255.0
            x = normalize(x.reshape(b * t, c, h, w)).to(device)
            f = nn.functional.adaptive_avg_pool2d(backbone(x), 1).view(b, t, 1280)
            feats_list.append(f.cpu())
    del temp_imgs
    if device.type == "mps":
        torch.mps.empty_cache()
    feats_te = torch.cat(feats_list, dim=0).to(device)

    # 1. Model B v3 full sequence (slot 0..15) confusion matrix & metrics
    with torch.no_grad():
        out_b_full = head_b(feats_te)
        prob_b_full = torch.softmax(out_b_full, dim=1)[:, 1].cpu().numpy()
        pred_b_full = out_b_full.argmax(dim=1).cpu().numpy()

    cm_b = confusion_matrix(temp_lbls, pred_b_full)
    tn, fp, fn, tp = cm_b.ravel()
    f1_b = f1_score(temp_lbls, pred_b_full)
    p_b = precision_score(temp_lbls, pred_b_full)
    r_b = recall_score(temp_lbls, pred_b_full)
    fnr_b = fn / (fn + tp)
    fpr_b = fp / (fp + tn)
    print(f"Model B v3 exact: F1={f1_b:.4f}, P={p_b:.4f}, R={r_b:.4f}, FNR={fnr_b:.4f}, FPR={fpr_b:.4f}, CM={cm_b.tolist()}")

    pd.DataFrame([{
        "model": "Model B v3 - Fixed window (last 2.0s)",
        "f1": f1_b, "precision": p_b, "recall": r_b,
        "false_negative_rate": fnr_b, "false_positive_rate": fpr_b,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }]).to_csv(os.path.join(args.results_dir, "model_b_v3_test_metrics_full.csv"), index=False)

    # Save Model B v3 confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_b, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["not-crossing", "crossing"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["not-crossing", "crossing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Model B v3 Confusion Matrix (last 2.0 s)", fontsize=11, pad=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm_b[i, j], ha="center", va="center", color="white" if cm_b[i, j] > cm_b.max() / 2 else "black")
    plt.colorbar(im); plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "model_b_v3_confusion_matrix.png"), dpi=150)
    plt.close()

    # Save Model B v3 training curve from existing CSV
    hist_csv = os.path.join(args.results_dir, "model_b_v3_training_history.csv")
    if os.path.exists(hist_csv):
        hdf = pd.read_csv(hist_csv)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hdf["epoch"], hdf["train_f1"], label="train F1")
        ax.plot(hdf["epoch"], hdf["val_f1"], label="val F1")
        ax.set_xlabel("Epoch"); ax.set_ylabel("F1 score")
        ax.set_title("Model B v3 - Training curve")
        ax.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.results_dir, "model_b_v3_training_curve.png"), dpi=150)
        plt.close()

    # Extract single-frame crops on demand from test HDF5 to keep temp_imgs freed cleanly
    with h5py.File(args.test_temporal_h5, "r") as hf:
        t_last = hf["images"][:, 15]
    pa_ref, proba_ref = eval_a(single_imgs)
    pa_s15, _ = eval_a(t_last)
    del t_last
    print(f"Sanity check single_imgs == slot 15 predictions: {(pa_ref == pa_s15).mean():.4f} ({(pa_ref == pa_s15).sum()}/{len(pa_ref)})")

    # 2. Horizon evaluation across slots (-2.0s to 0.0s)
    slot_specs = [
        (0, -1.967, "-2.0 s"),
        (4, -1.467, "-1.5 s"),
        (8, -0.933, "-1.0 s"),
        (11, -0.533, "-0.5 s"),
        (15, 0.000, "0.0 s"),
    ]
    horizon_rows = []
    pred_cols = {"y_true": temp_lbls, "is_full_2s": full2s_mask}
    for slot_idx, exact_s, label in slot_specs:
        with h5py.File(args.test_temporal_h5, "r") as hf:
            slot_imgs = hf["images"][:, slot_idx]
        pa, proba = eval_a(slot_imgs)
        del slot_imgs
        with torch.no_grad():
            out_b = head_b(feats_te[:, : slot_idx + 1, :])
            probb = torch.softmax(out_b, dim=1)[:, 1].cpu().numpy()
            pb = out_b.argmax(dim=1).cpu().numpy()

        pred_cols[f"model_a_slot{slot_idx}_pred"] = pa
        pred_cols[f"model_a_slot{slot_idx}_prob"] = proba
        pred_cols[f"model_b_slot{slot_idx}_pred"] = pb
        pred_cols[f"model_b_slot{slot_idx}_prob"] = probb

        for subset_name, mask in [("all_717", np.ones(len(temp_lbls), dtype=bool)), ("full_2s_670", full2s_mask)]:
            yt = temp_lbls[mask]
            for mname, pr in [("Model A (single-frame)", pa[mask]), ("Model B v3 (causal prefix)", pb[mask])]:
                tn_s, fp_s, fn_s, tp_s = confusion_matrix(yt, pr).ravel()
                horizon_rows.append({
                    "subset": subset_name, "model": mname, "slot": slot_idx,
                    "nominal_horizon": label, "exact_offset_s": exact_s, "n_samples": int(mask.sum()),
                    "f1": round(float(f1_score(yt, pr)), 4),
                    "precision": round(float(precision_score(yt, pr)), 4),
                    "recall": round(float(recall_score(yt, pr)), 4),
                    "false_negative_rate": round(float(fn_s / (fn_s + tp_s)), 4),
                    "false_positive_rate": round(float(fp_s / (fp_s + tn_s)), 4),
                })

    hdf_res = pd.DataFrame(horizon_rows)
    hdf_res.to_csv(os.path.join(args.results_dir, "horizon_evaluation.csv"), index=False)
    pd.DataFrame(pred_cols).to_csv(os.path.join(args.results_dir, "test_sample_predictions.csv"), index=False)
    print("\n=== Horizon Evaluation (full_2s_670) ===")
    print(hdf_res[hdf_res["subset"] == "full_2s_670"].to_string(index=False))

    # Plot Horizon curve (including non-visual bbox_motion if available)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sub = hdf_res[hdf_res["subset"] == "full_2s_670"]
    for mname, grp in sub.groupby("model"):
        g = grp.sort_values("exact_offset_s")
        ax.plot(g["exact_offset_s"], g["f1"], marker="o", linewidth=2.2, label=mname)
    motion_csv = os.path.join(args.results_dir, "motion_baseline_horizon.csv")
    if os.path.exists(motion_csv):
        mdf = pd.read_csv(motion_csv)
        bm = mdf[mdf["feature_set"] == "bbox_motion"].sort_values("horizon_s")
        ax.plot(bm["horizon_s"], bm["f1"], marker="s", linestyle="--", linewidth=2, label="Box position + velocity (non-visual)")
        obd = mdf[mdf["feature_set"] == "obd_speed_only"].sort_values("horizon_s")
        ax.plot(obd["horizon_s"], obd["f1"], marker="^", linestyle=":", linewidth=1.8, label="Ego vehicle speed only (non-visual)")
    ax.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax.set_ylim(0.30, 1.00)
    ax.set_xlabel("Time before crossing_point (seconds)")
    ax.set_ylabel("Test F1 score")
    ax.set_title("Early prediction across horizons: visual crops vs box motion and speed", fontsize=11, pad=8)
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=8.5); plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "horizon_curve.png"), dpi=150)
    plt.close()

    # 3. Error analysis by crossing_attr (-1 vs 0 vs 1), occlusion, track_len, bbox_height
    err_rows = []
    meta_df["pred_a"] = pa_ref
    meta_df["pred_b"] = pred_b_full

    groups = [
        ("crossing_attr", "true not-crossing (0)", meta_df["crossing_attr"] == 0),
        ("crossing_attr", "crossing-irrelevant (-1)", meta_df["crossing_attr"] == -1),
        ("crossing_attr", "crossing (1)", meta_df["crossing_attr"] == 1),
        ("occlusion", "none (0)", meta_df["occlusion"] == 0),
        ("occlusion", "partial (1)", meta_df["occlusion"] == 1),
        ("occlusion", "full (2)", meta_df["occlusion"] == 2),
        ("track_len", "short (<60 frames)", meta_df["track_len"] < 60),
        ("track_len", "full (>=60 frames)", meta_df["track_len"] >= 60),
        ("bbox_height", "far/small (<200 px)", meta_df["bbox_height_px"] < 200),
        ("bbox_height", "medium (200-320 px)", (meta_df["bbox_height_px"] >= 200) & (meta_df["bbox_height_px"] <= 320)),
        ("bbox_height", "near/large (>320 px)", meta_df["bbox_height_px"] > 320),
    ]
    for gtype, gname, mask in groups:
        subm = meta_df[mask]
        yt = subm["y_binary"].values
        pa_g = subm["pred_a"].values
        pb_g = subm["pred_b"].values
        has_both = len(np.unique(yt)) == 2
        err_rows.append({
            "category": gtype, "subgroup": gname, "n": len(subm), "n_pos": int(yt.sum()),
            "model_a_acc": round(float((pa_g == yt).mean()), 4),
            "model_b_acc": round(float((pb_g == yt).mean()), 4),
            "model_a_f1": round(float(f1_score(yt, pa_g, zero_division=0)), 4) if has_both else None,
            "model_b_f1": round(float(f1_score(yt, pb_g, zero_division=0)), 4) if has_both else None,
            "model_a_pos_rate": round(float((pa_g == 1).mean()), 4),
            "model_b_pos_rate": round(float((pb_g == 1).mean()), 4),
        })
    edf = pd.DataFrame(err_rows)
    edf.to_csv(os.path.join(args.results_dir, "error_analysis.csv"), index=False)
    print("\n=== Error Analysis ===")
    print(edf.to_string(index=False))


if __name__ == "__main__":
    main()
