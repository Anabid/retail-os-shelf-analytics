"""
Share of Shelf Analytics
========================
Treats the entire test dataset as a single representative shelf.
Runs inference on all test images, aggregates detections by SKU class,
and calculates + visualises the Percentage Share of Shelf.
"""

import os
import glob
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from ultralytics import YOLO

# ── Config ──────────────────────────────────────────────────────────────────
DATA_YAML    = "/Users/abidabrar/Downloads/im/dataset/data_abs.yaml"
TEST_IMAGES  = "/Users/abidabrar/Downloads/im/dataset/test/images"
OUTPUT_DIR   = "/Users/abidabrar/Downloads/im/analytics"
CONF_THRESH  = 0.1   # low threshold → maximise recall

CLASS_NAMES = [
    'q1','q10','q100','q103','q106','q109','q112','q115','q118','q121',
    'q13','q130','q133','q136','q142','q145','q148','q151','q157','q16',
    'q163','q169','q175','q178','q184','q187','q19','q190','q193','q196',
    'q199','q202','q211','q214','q22','q220','q229','q232','q247','q25',
    'q250','q256','q262','q265','q268','q271','q274','q280','q286','q289',
    'q291','q293','q299','q31','q34','q37','q4','q40','q46','q49','q52',
    'q55','q58','q61','q64','q67','q7','q70','q73','q76','q79','q82',
    'q88','q91','q94','q97',
]


def run_inference(weights_path: str) -> dict:
    """Run YOLO inference on all test images and return class counts."""
    model = YOLO(weights_path)
    images = sorted(glob.glob(f"{TEST_IMAGES}/*.jpg") +
                    glob.glob(f"{TEST_IMAGES}/*.png"))
    print(f"Running inference on {len(images)} test images …")

    counts = defaultdict(int)
    per_image = {}

    for img_path in images:
        results = model(img_path, conf=CONF_THRESH, verbose=False)[0]
        img_counts = defaultdict(int)
        if results.boxes is not None:
            for cls_id in results.boxes.cls.cpu().numpy().astype(int):
                counts[cls_id] += 1
                img_counts[CLASS_NAMES[cls_id]] += 1
        per_image[Path(img_path).name] = dict(img_counts)

    return dict(counts), per_image


def compute_share_of_shelf(counts: dict) -> pd.DataFrame:
    total = sum(counts.values())
    rows = []
    for cls_id, n in counts.items():
        rows.append({
            "class_id": cls_id,
            "sku": CLASS_NAMES[cls_id],
            "count": n,
            "share_pct": round(n / total * 100, 4) if total else 0,
        })
    df = pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def plot_share_of_shelf(df: pd.DataFrame, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Horizontal Bar Chart (Top-30 by count) ───────────────────────────
    top30 = df.head(30).copy()
    palette = sns.color_palette("tab20", len(top30))

    fig, ax = plt.subplots(figsize=(14, 10))
    bars = ax.barh(top30["sku"][::-1], top30["share_pct"][::-1],
                   color=palette[::-1], edgecolor="white", linewidth=0.4)
    for bar, val in zip(bars, top30["share_pct"][::-1]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of Shelf (%)", fontsize=12)
    ax.set_title("Top-30 SKUs — Percentage Share of Shelf\n(entire test set as single shelf)",
                 fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{output_dir}/share_of_shelf_bar.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir}/share_of_shelf_bar.png")

    # ── 2. Pie Chart (Top-15 + Others) ──────────────────────────────────────
    top15 = df.head(15).copy()
    others_pct = df.iloc[15:]["share_pct"].sum()
    pie_labels = list(top15["sku"]) + ["Others"]
    pie_vals   = list(top15["share_pct"]) + [others_pct]
    pie_colors = sns.color_palette("tab20", 15) + [(0.7, 0.7, 0.7)]

    fig, ax = plt.subplots(figsize=(12, 9))
    wedges, texts, autotexts = ax.pie(
        pie_vals, labels=pie_labels, colors=pie_colors,
        autopct=lambda p: f"{p:.1f}%" if p > 1.5 else "",
        startangle=140, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=0.6),
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax.set_title("Share of Shelf — Top-15 SKUs + Others\n(entire test set as single shelf)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{output_dir}/share_of_shelf_pie.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir}/share_of_shelf_pie.png")

    # ── 3. Full distribution (all SKUs with non-zero detections) ────────────
    detected = df[df["count"] > 0]
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar(detected["sku"], detected["share_pct"],
           color=sns.color_palette("viridis", len(detected)), edgecolor="white", linewidth=0.3)
    ax.set_xlabel("SKU", fontsize=11)
    ax.set_ylabel("Share of Shelf (%)", fontsize=11)
    ax.set_title("Full SKU Distribution — Percentage Share of Shelf\n(entire test set as single shelf)",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=75, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{output_dir}/share_of_shelf_full.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {output_dir}/share_of_shelf_full.png")


def save_results(df: pd.DataFrame, per_image: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(f"{output_dir}/share_of_shelf.csv", index=False)
    print(f"Saved: {output_dir}/share_of_shelf.csv")

    with open(f"{output_dir}/per_image_counts.json", "w") as f:
        json.dump(per_image, f, indent=2)
    print(f"Saved: {output_dir}/per_image_counts.json")


def main(weights_path: str):
    counts, per_image = run_inference(weights_path)

    df = compute_share_of_shelf(counts)

    print("\n=== Top-15 Share of Shelf ===")
    print(df.head(15).to_string(index=False))
    total_det = df["count"].sum()
    print(f"\nTotal detections across test set: {total_det}")
    print(f"Unique SKUs detected            : {len(df[df['count'] > 0])}")

    plot_share_of_shelf(df, OUTPUT_DIR)
    save_results(df, per_image, OUTPUT_DIR)

    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        # Try to find the best weights automatically
        candidates = sorted(
            glob.glob("/Users/abidabrar/Downloads/im/runs/retail_os_v1/weights/best.pt")
        )
        if not candidates:
            print("Usage: python share_of_shelf.py <path/to/weights.pt>")
            sys.exit(1)
        weights = candidates[0]
    else:
        weights = sys.argv[1]

    print(f"Using weights: {weights}")
    main(weights)
