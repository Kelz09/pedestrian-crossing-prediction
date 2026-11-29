"""Generate thesis charts for MacBook M3 efficiency benchmarks and Model A/B ablation comparison."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_efficiency_benchmarks(results_dir):
    df = pd.read_csv(os.path.join(results_dir, "m3_efficiency_benchmarks.csv"))
    modes = ["model_a", "model_b_stream", "model_b_window"]
    labels = [
        "Model A\n(single frame)",
        "Model B v3\n(streaming,\n1 frame + LSTM)",
        "Model B v3\n(cold 16-frame\nwindow)",
    ]

    mps_lat = [df[(df["mode"] == m) & (df["device"] == "MPS")]["median_ms"].iloc[0] for m in modes]
    cpu_lat = [df[(df["mode"] == m) & (df["device"] == "CPU")]["median_ms"].iloc[0] for m in modes]
    rss_inc = [df[(df["mode"] == m) & (df["device"] == "MPS")]["rss_delta_mb"].iloc[0] for m in modes]
    mps_drv = [df[(df["mode"] == m) & (df["device"] == "MPS")]["mps_driver_mb"].iloc[0] for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    x = np.arange(len(modes))
    w = 0.34

    b1 = ax1.bar(x - w / 2, mps_lat, w, label="Apple M3 GPU (MPS)", color="#2b6cb0")
    b2 = ax1.bar(x + w / 2, cpu_lat, w, label="Apple M3 CPU", color="#ed8936")
    ax1.set_yscale("log")
    ax1.set_ylim(1, 1300)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Median latency (ms, log scale)")
    ax1.set_title("Inference latency per update (MacBook M3)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(list(b1) + list(b2), mps_lat + cpu_lat):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8)

    b3 = ax2.bar(x - w / 2, rss_inc, w, label="Process RAM overhead (MB)", color="#38a169")
    b4 = ax2.bar(x + w / 2, mps_drv, w, label="MPS GPU driver alloc (MB)", color="#805ad5")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Memory (MB)")
    ax2.set_ylim(0, max(mps_drv) * 1.2)
    ax2.set_title("Runtime memory footprint (MPS backend)")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)
    for bar, val in zip(list(b3) + list(b4), rss_inc + mps_drv):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 20, f"{val:.0f} MB", ha="center", va="bottom", fontsize=7.8)

    plt.tight_layout()
    out = os.path.join(results_dir, "m3_efficiency_benchmark.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def plot_backbone_ablation(results_dir):
    ms = pd.read_csv(os.path.join(results_dir, "model_a_multiseed_results.csv"))
    ma_unf = ms[ms["variant"] == "Model A (unfrozen)"]
    ma_frz = ms[ms["variant"] == "Model A v2 (frozen, BN-eval)"]
    mb_v1 = pd.read_csv(os.path.join(results_dir, "model_b_test_metrics.csv")).iloc[0]
    mb_v2 = pd.read_csv(os.path.join(results_dir, "model_b_v2_test_metrics.csv")).iloc[0]
    mb_v3 = pd.read_csv(os.path.join(results_dir, "model_b_v3_test_metrics.csv")).iloc[0]

    names = [
        "Model A v2\nFrozen 1-frame\n(3-seed mean)",
        "Model B v3\nFrozen 16-frame 2.0s\n(single run)",
        "Model B v1\nFrozen 16-frame full\n(single run)",
        "Model B v2\nUnfrozen 16-frame\n(single run)",
        "Model A\nUnfrozen 1-frame\n(3-seed mean)",
    ]
    means = [
        ma_frz["f1"].mean(),
        float(mb_v3["f1"]),
        float(mb_v1["f1"]),
        float(mb_v2["f1"]),
        ma_unf["f1"].mean(),
    ]
    errs = [ma_frz["f1"].std(ddof=1), 0.0, 0.0, 0.0, ma_unf["f1"].std(ddof=1)]
    colors = ["#718096", "#2b6cb0", "#63b3ed", "#ed8936", "#2f855a"]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(names))
    bars = ax.bar(x, means, color=colors, width=0.56)
    for xi, m, e in zip(x, means, errs):
        if e > 0:
            ax.errorbar(xi, m, yerr=e, fmt="none", ecolor="black", elinewidth=1.5, capsize=5)
    ax.set_ylim(0.55, 0.87)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.6)
    ax.set_ylabel("Test F1 score")
    ax.set_title("Controlled backbone ablation: Frozen vs Unfrozen MobileNetV2 (PIE test, n=717)")
    ax.grid(axis="y", alpha=0.3)
    for bar, m, e in zip(bars, means, errs):
        txt = f"{m:.3f}\n±{e:.3f}" if e > 0 else f"{m:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, m + e + 0.008, txt, ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out = os.path.join(results_dir, "backbone_ablation_comparison.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    rdir = "/Users/mymac/Downloads/pedestrian-crossing-prediction/results"
    plot_efficiency_benchmarks(rdir)
    plot_backbone_ablation(rdir)
