"""Benchmark model file sizes, parameter counts, inference latency, and peak memory on Apple Silicon (MPS/CPU)."""

import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torchvision.models as models


class TemporalHead(nn.Module):
    def __init__(self, feature_dim=1280, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, features):
        _, (h_n, _) = self.lstm(features)
        return self.classifier(self.dropout(h_n[-1]))


class ModelBFull(nn.Module):
    def __init__(self, head_ckpt_path=None):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features
        self.head = TemporalHead()
        if head_ckpt_path:
            self.head.load_state_dict(torch.load(head_ckpt_path, map_location="cpu"))

    def forward(self, frames):
        b, t, c, h, w = frames.shape
        feats = self.backbone(frames.view(b * t, c, h, w))
        feats = nn.functional.adaptive_avg_pool2d(feats, 1).view(b, t, 1280)
        return self.head(feats)


def build_model_a(ckpt_path):
    m = models.mobilenet_v2(weights=None)
    m.classifier[0] = nn.Dropout(p=0.5)
    m.classifier[1] = nn.Linear(m.last_channel, 2)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return m


def _measure_single_worker(mode, ckpt_path, dev_name):
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 ** 2)
    dev = torch.device(dev_name)

    if mode == "model_a":
        model = build_model_a(ckpt_path).eval().to(dev)
        x = torch.randn(1, 3, 224, 224, device=dev)
        n_warmup, n_runs = 15, 100
        total_params = sum(p.numel() for p in model.parameters())
        ckpt_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
    elif mode == "model_b_window":
        model = ModelBFull(ckpt_path).eval().to(dev)
        x = torch.randn(1, 16, 3, 224, 224, device=dev)
        n_warmup, n_runs = 10, 40 if dev_name == "mps" else 15
        total_params = sum(p.numel() for p in model.parameters())
        tmp_path = ckpt_path + ".combined_tmp"
        torch.save(model.state_dict(), tmp_path)
        ckpt_mb = os.path.getsize(tmp_path) / (1024 ** 2)
        os.remove(tmp_path)
    elif mode == "model_b_stream":
        model = ModelBFull(ckpt_path).eval().to(dev)
        x1 = torch.randn(1, 3, 224, 224, device=dev)
        feat_buf = torch.randn(1, 16, 1280, device=dev)
        total_params = sum(p.numel() for p in model.parameters())
        ckpt_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
        with torch.no_grad():
            for _ in range(15):
                _ = nn.functional.adaptive_avg_pool2d(model.backbone(x1), 1).view(1, 1, 1280)
                _ = model.head(feat_buf)
                if dev_name == "mps":
                    torch.mps.synchronize()
            times = []
            for _ in range(80):
                t0 = time.perf_counter()
                _ = nn.functional.adaptive_avg_pool2d(model.backbone(x1), 1).view(1, 1, 1280)
                _ = model.head(feat_buf)
                if dev_name == "mps":
                    torch.mps.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        rss_peak = proc.memory_info().rss / (1024 ** 2)
        mps_alloc = torch.mps.current_allocated_memory() / (1024 ** 2) if dev_name == "mps" else 0.0
        mps_driver = torch.mps.driver_allocated_memory() / (1024 ** 2) if dev_name == "mps" else 0.0
        arr = np.asarray(times)
        return {
            "mode": mode, "device": dev_name.upper(), "total_params": total_params,
            "checkpoint_mb": round(ckpt_mb, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "rss_before_mb": round(rss_before, 1),
            "rss_peak_mb": round(rss_peak, 1),
            "rss_delta_mb": round(rss_peak - rss_before, 1),
            "mps_alloc_mb": round(mps_alloc, 2),
            "mps_driver_mb": round(mps_driver, 1),
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
            if dev_name == "mps":
                torch.mps.synchronize()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            if dev_name == "mps":
                torch.mps.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    rss_peak = proc.memory_info().rss / (1024 ** 2)
    mps_alloc = torch.mps.current_allocated_memory() / (1024 ** 2) if dev_name == "mps" else 0.0
    mps_driver = torch.mps.driver_allocated_memory() / (1024 ** 2) if dev_name == "mps" else 0.0
    arr = np.asarray(times)
    return {
        "mode": mode, "device": dev_name.upper(), "total_params": total_params,
        "checkpoint_mb": round(ckpt_mb, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "rss_before_mb": round(rss_before, 1),
        "rss_peak_mb": round(rss_peak, 1),
        "rss_delta_mb": round(rss_peak - rss_before, 1),
        "mps_alloc_mb": round(mps_alloc, 2),
        "mps_driver_mb": round(mps_driver, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a-ckpt")
    parser.add_argument("--model-b-ckpt")
    parser.add_argument("--out-csv")
    parser.add_argument("--worker-mode")
    parser.add_argument("--worker-ckpt")
    parser.add_argument("--worker-dev")
    args = parser.parse_args()

    if args.worker_mode:
        print(json.dumps(_measure_single_worker(args.worker_mode, args.worker_ckpt, args.worker_dev)))
        return

    jobs = [
        ("model_a", args.model_a_ckpt, "mps"),
        ("model_a", args.model_a_ckpt, "cpu"),
        ("model_b_window", args.model_b_ckpt, "mps"),
        ("model_b_window", args.model_b_ckpt, "cpu"),
        ("model_b_stream", args.model_b_ckpt, "mps"),
        ("model_b_stream", args.model_b_ckpt, "cpu"),
    ]
    rows = []
    for mode, ckpt, dev in jobs:
        out = subprocess.check_output(
            [sys.executable, __file__, "--worker-mode", mode, "--worker-ckpt", ckpt, "--worker-dev", dev],
            text=True,
        )
        rows.append(json.loads(out.strip()))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
