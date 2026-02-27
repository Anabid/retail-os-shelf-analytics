"""
Share of Shelf — Ground-Truth Analysis
=======================================
Uses the test-set label files to compute the true SKU distribution.
This gives the theoretical "perfect model" SoS and validates the analytics pipeline.
Run this now; model-prediction SoS follows after training.
"""

import os, json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

LABELS_DIR  = "/Users/abidabrar/Downloads/im/dataset/test/labels"
OUTPUT_DIR  = "/Users/abidabrar/Downloads/im/analytics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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


def load_ground_truth():
    counts    = defaultdict(int)
    per_image = {}
    label_files = sorted(Path(LABELS_DIR).glob("*.txt"))
    print(f"Loading ground-truth labels from {len(label_files)} test images …")
    for lf in label_files:
        img_counts = defaultdict(int)
        for line in lf.read_text().strip().splitlines():
            if not line:
                continue
            cls_id = int(line.split()[0])
            counts[cls_id] += 1
            img_counts[CLASS_NAMES[cls_id]] += 1
        per_image[lf.stem] = dict(img_counts)
    return dict(counts), per_image


def compute_sos(counts):
    total = sum(counts.values())
    rows  = []
    for cls_id, n in counts.items():
        rows.append({
            "sku"      : CLASS_NAMES[cls_id],
            "class_id" : cls_id,
            "count"    : n,
            "share_pct": round(n / total * 100, 4) if total else 0,
        })
    df = (pd.DataFrame(rows)
            .sort_values("count", ascending=False)
            .reset_index(drop=True))
    df.insert(0, "rank", df.index + 1)
    return df, total


def plot_all(df, total, tag="gt"):
    # ── Horizontal bar — Top 30 ──────────────────────────────────────────────
    top30 = df.head(30)
    pal   = sns.color_palette("tab20", len(top30))

    fig, ax = plt.subplots(figsize=(14, 10))
    bars = ax.barh(top30["sku"][::-1], top30["share_pct"][::-1],
                   color=pal[::-1], edgecolor="white", lw=0.4)
    for bar, val in zip(bars, top30["share_pct"][::-1]):
        ax.text(bar.get_width() + 0.05,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of Shelf (%)", fontsize=12)
    ax.set_title(
        f"Top-30 SKUs — Percentage Share of Shelf\n"
        f"({'Ground Truth' if tag=='gt' else 'Model Predictions'}, "
        f"test set treated as single shelf, n={total} items)",
        fontsize=13, fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/sos_bar_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # ── Pie — Top 15 + Others ───────────────────────────────────────────────
    top15      = df.head(15)
    others_pct = df.iloc[15:]["share_pct"].sum()
    labels     = list(top15["sku"]) + ["Others"]
    vals       = list(top15["share_pct"]) + [others_pct]
    colors     = sns.color_palette("tab20", 15) + [(0.75, 0.75, 0.75)]

    fig, ax = plt.subplots(figsize=(12, 9))
    wedges, texts, autotexts = ax.pie(
        vals, labels=labels, colors=colors,
        autopct=lambda p: f"{p:.1f}%" if p > 1.5 else "",
        startangle=140, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=0.8),
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax.set_title(
        f"Share of Shelf — Top-15 SKUs + Others\n"
        f"({'Ground Truth' if tag=='gt' else 'Model Predictions'})",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/sos_pie_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # ── Full bar — all detected SKUs ─────────────────────────────────────────
    detected = df[df["count"] > 0]
    fig, ax  = plt.subplots(figsize=(20, 6))
    ax.bar(detected["sku"], detected["share_pct"],
           color=sns.color_palette("viridis", len(detected)),
           edgecolor="white", lw=0.3)
    ax.set_xlabel("SKU", fontsize=11)
    ax.set_ylabel("Share of Shelf (%)", fontsize=11)
    ax.set_title(
        f"Full SKU Distribution — Percentage Share of Shelf\n"
        f"({'Ground Truth' if tag=='gt' else 'Model Predictions'}, all detected SKUs)",
        fontsize=12, fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=80, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/sos_full_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    counts, per_image = load_ground_truth()
    df, total = compute_sos(counts)

    print(f"\nTotal ground-truth items in test set : {total}")
    print(f"Unique SKUs present                  : {len(df)}")
    print("\n=== Top-15 Share of Shelf (Ground Truth) ===")
    print(df.head(15)[["rank", "sku", "count", "share_pct"]].to_string(index=False))

    plot_all(df, total, tag="gt")

    df.to_csv(f"{OUTPUT_DIR}/sos_groundtruth.csv", index=False)
    with open(f"{OUTPUT_DIR}/per_image_gt.json", "w") as f:
        json.dump(per_image, f, indent=2)
    print(f"\nSaved: {OUTPUT_DIR}/sos_groundtruth.csv")
    return df


if __name__ == "__main__":
    main()
