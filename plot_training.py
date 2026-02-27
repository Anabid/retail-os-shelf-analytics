"""
Visualise live training results from results.csv
Run at any point during or after training.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_CSV = "/Users/abidabrar/Downloads/im/runs/retail_os_v1/results.csv"
OUTPUT_DIR  = "/Users/abidabrar/Downloads/im/analytics"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_training(csv_path=RESULTS_CSV):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("YOLOv11n Training Progress — Retail OS", fontsize=14, fontweight="bold")

    # Losses
    for ax, col, title, color in [
        (axes[0, 0], "train/box_loss",  "Box Loss (train)",  "#e74c3c"),
        (axes[0, 1], "train/cls_loss",  "Cls Loss (train)",  "#3498db"),
        (axes[0, 2], "train/dfl_loss",  "DFL Loss (train)",  "#9b59b6"),
    ]:
        ax.plot(epochs, df[col], color=color, lw=2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.spines[["top","right"]].set_visible(False)

    # Metrics
    for ax, col, title, color in [
        (axes[1, 0], "metrics/precision(B)", "Precision", "#27ae60"),
        (axes[1, 1], "metrics/recall(B)",    "Recall",    "#e67e22"),
        (axes[1, 2], "metrics/mAP50(B)",     "mAP@0.5",   "#1abc9c"),
    ]:
        ax.plot(epochs, df[col], color=color, lw=2, marker="o", markersize=3)
        if col == "metrics/recall(B)":
            ax.axhline(0.676, color="red", linestyle="--", linewidth=1.2, label="Baseline 67.6%")
            ax.legend(fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(col.split("/")[1].split("(")[0])
        ax.set_ylim(0, max(df[col].max() * 1.15, 0.05))
        ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    out = f"{OUTPUT_DIR}/training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")

    # Quick summary
    best_idx = df["metrics/mAP50(B)"].idxmax()
    print(f"\nBest epoch so far  : {int(df.loc[best_idx,'epoch'])}")
    print(f"  Precision        : {df.loc[best_idx,'metrics/precision(B)']:.4f}")
    print(f"  Recall           : {df.loc[best_idx,'metrics/recall(B)']:.4f}")
    print(f"  mAP@0.5          : {df.loc[best_idx,'metrics/mAP50(B)']:.4f}")
    return df


if __name__ == "__main__":
    plot_training()
