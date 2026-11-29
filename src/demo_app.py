"""Local MacBook M3 demo (CLI or Streamlit) comparing Model A (single-frame) and Model B v3 (temporal LSTM) on saved PIE test crops."""

import argparse
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T


class TemporalHead(nn.Module):
    def __init__(self, feature_dim=1280, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, features):
        _, (h_n, _) = self.lstm(features)
        return self.classifier(self.dropout(h_n[-1]))


def load_models(model_a_ckpt, model_b_ckpt, device):
    model_a = models.mobilenet_v2(weights=None)
    model_a.classifier[0] = nn.Dropout(p=0.5)
    model_a.classifier[1] = nn.Linear(model_a.last_channel, 2)
    model_a.load_state_dict(torch.load(model_a_ckpt, map_location="cpu"))
    model_a.eval().to(device)

    backbone_b = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features.eval().to(device)
    head_b = TemporalHead()
    head_b.load_state_dict(torch.load(model_b_ckpt, map_location="cpu"))
    head_b.eval().to(device)
    return model_a, backbone_b, head_b


def predict_single_sample(model_a, img_hwc_uint8, device, normalize):
    x = torch.from_numpy(img_hwc_uint8).permute(2, 0, 1).float() / 255.0
    x = normalize(x).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model_a(x), dim=1)[0].cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return int(probs.argmax()), float(probs[1]), ms


def predict_temporal_sample(backbone_b, head_b, seq_thwc_uint8, device, normalize):
    seq = torch.from_numpy(seq_thwc_uint8).permute(0, 3, 1, 2).float() / 255.0
    seq = normalize(seq).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        feats = nn.functional.adaptive_avg_pool2d(backbone_b(seq), 1).view(1, seq.size(0), 1280)
        probs = torch.softmax(head_b(feats), dim=1)[0].cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return int(probs.argmax()), float(probs[1]), ms


def run_cli(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    model_a, backbone_b, head_b = load_models(args.model_a_ckpt, args.model_b_ckpt, device)

    with h5py.File(args.single_h5, "r") as hf:
        img = hf["images"][args.index]
        label = int(hf["labels"][args.index])

    pred_a, prob_a, ms_a = predict_single_sample(model_a, img, device, normalize)
    print(f"Sample #{args.index} | Ground Truth: {'CROSSING' if label == 1 else 'NOT CROSSING'} | Device: {device}")
    print(f"  Model A (single-frame): pred={'CROSSING' if pred_a == 1 else 'NOT CROSSING'} (p={prob_a:.3f}, {ms_a:.2f} ms)")

    if args.temporal_h5 and os.path.exists(args.temporal_h5):
        with h5py.File(args.temporal_h5, "r") as hf:
            seq = hf["images"][args.index]
        pred_b, prob_b, ms_b = predict_temporal_sample(backbone_b, head_b, seq, device, normalize)
        print(f"  Model B v3 (16-frame 2.0s): pred={'CROSSING' if pred_b == 1 else 'NOT CROSSING'} (p={prob_b:.3f}, {ms_b:.2f} ms)")


def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="Pedestrian Crossing Prediction Demo", layout="wide")
    st.title("Delivery Fleet Safety: Pedestrian Crossing Prediction (MacBook M3)")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    model_a_ckpt = st.sidebar.text_input("Model A checkpoint", "checkpoints/model_a_mobilenetv2.pt")
    model_b_ckpt = st.sidebar.text_input("Model B v3 checkpoint", "checkpoints/model_b_v3_fixedwindow.pt")
    single_h5 = st.sidebar.text_input("Single-frame test HDF5", "data/test_crops.h5")
    temporal_h5 = st.sidebar.text_input("Temporal test HDF5 (optional)", "data/test_temporal_crops_v3.h5")

    if not os.path.exists(single_h5) or not os.path.exists(model_a_ckpt):
        st.info("Provide local checkpoint and test HDF5 paths in the sidebar to inspect saved PIE test samples.")
        return

    with h5py.File(single_h5, "r") as hf:
        n_samples = hf["images"].shape[0]
    idx = st.slider("Test pedestrian index", 0, n_samples - 1, 0)

    @st.cache_resource
    def _cached_models(a_path, b_path, dev_str):
        return load_models(a_path, b_path, torch.device(dev_str))

    model_a, backbone_b, head_b = _cached_models(model_a_ckpt, model_b_ckpt, str(device))
    with h5py.File(single_h5, "r") as hf:
        img = hf["images"][idx]
        label = int(hf["labels"][idx])

    pred_a, prob_a, ms_a = predict_single_sample(model_a, img, device, normalize)
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption=f"Last-frame crop (Ground Truth: {'Crossing' if label else 'Not crossing'})", width=260)
        st.metric("Model A (Single-Frame)", f"{'CROSSING' if pred_a else 'NOT CROSSING'} ({prob_a:.2%})", f"{ms_a:.2f} ms on {device}")
    with col2:
        if os.path.exists(temporal_h5):
            with h5py.File(temporal_h5, "r") as hf:
                seq = hf["images"][idx]
            pred_b, prob_b, ms_b = predict_temporal_sample(backbone_b, head_b, seq, device, normalize)
            st.image([seq[0], seq[5], seq[10], seq[15]], caption=["-2.0 s", "-1.3 s", "-0.7 s", "0.0 s"], width=130)
            st.metric("Model B v3 (16-Frame 2.0s)", f"{'CROSSING' if pred_b else 'NOT CROSSING'} ({prob_b:.2%})", f"{ms_b:.2f} ms on {device}")


if __name__ == "__main__":
    if "STREAMLIT_SERVER_PORT" in os.environ or os.environ.get("RUN_STREAMLIT") == "1":
        run_streamlit()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--model-a-ckpt", required=True)
        parser.add_argument("--model-b-ckpt", required=True)
        parser.add_argument("--single-h5", required=True)
        parser.add_argument("--temporal-h5", default="")
        parser.add_argument("--index", type=int, default=0)
        run_cli(parser.parse_args())
