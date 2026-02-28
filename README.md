# Retail OS — Model Optimisation & Share of Shelf Analytics

## Problem
The baseline YOLOv11 model achieves **67.6 % recall** on the retail shelf dataset, meaning ~32 % of products on the shelf are missed — leading to incorrect stock counts.

## Solution

### 1. Model Optimisation (Recall Improvement)

**Architecture:** YOLOv11s (small) fine-tuned on the Retail OS dataset (76 SKU classes, 924 training images).

#### v1 — Initial Training (69 epochs from scratch)

| Lever | Value | Reasoning |
|---|---|---|
| Confidence threshold (inference) | `0.10` (default: `0.25`) | Retains more low-confidence true positives |
| Training NMS conf | `0.001` | More predictions evaluated per epoch |
| Test-time augmentation (TTA) | Enabled | Catches objects missed at one orientation/scale |
| Epochs | 100 (early stopped at 69) | Deeper feature learning |
| Augmentation | mosaic + mixup + copy_paste | Better generalisation across cluttered shelves |
| Optimizer | AdamW, lr0=0.001 | Smoother convergence |

#### v2 — Fine-Tuning from v1 best checkpoint (50 more epochs)

| Lever | Value | Reasoning |
|---|---|---|
| Starting weights | v1 `best.pt` | Builds on 69 epochs of learning |
| LR schedule | Cosine annealing | Smoother final convergence |
| Learning rate | `lr0=0.0002` | Gentle fine-tuning (5× lower than v1) |
| Batch size | `8` | Stable T4 GPU training without OOM |
| Degrees augment | `5.0°` | Handles slightly tilted shelf images |
| Scale augment | `0.7` | More scale variation |
| Patience | `30` | More room before early stopping |

### 2. Final Results

| Configuration | Precision | Recall | mAP@0.5 | F1 |
|---|---|---|---|---|
| **Original baseline** | — | **67.6 %** | — | — |
| v2 @ conf=0.25 | 72.3 % | 76.7 % | 77.3 % | 74.4 % |
| v2 @ conf=0.10 + TTA | 75.7 % | 81.8 % | 84.0 % | 78.6 % |
| **v2 @ conf=0.07 + TTA** ✅ | **78.2 %** | **81.8 %** | **87.2 %** | **80.0 %** |

**Best inference setting: `conf=0.07` with TTA** — highest mAP@0.5 and F1 score.

### 3. Share of Shelf Analytics

Treats the **entire test set (35 images) as a single representative store shelf**.

**Formula:**
```
Share of Shelf (%) = (detections for SKU_i ÷ total detections) × 100
```

**Results summary (conf=0.07, TTA):**
- Total detections: **370** across 35 test images
- Unique SKUs detected: **38** out of 76

| Rank | SKU | Count | Share % |
|---|---|---|---|
| 1 | q214 | 45 | 12.16 % |
| 2 | q289 | 41 | 11.08 % |
| 3 | q31 | 33 | 8.92 % |
| 4 | q64 | 31 | 8.38 % |
| 5 | q293 | 29 | 7.84 % |

**Outputs:**
- `analytics/share_of_shelf.csv` — full per-SKU table (38 SKUs)
- `analytics/share_of_shelf_bar.png` — Top-30 horizontal bar chart
- `analytics/share_of_shelf_pie.png` — Top-15 pie chart
- `analytics/share_of_shelf_full.png` — Full distribution
- `analytics/eval_metrics.csv` — Precision/Recall/mAP at 4 thresholds
- `analytics/eval_comparison_v2.png` — Visual comparison chart
- `analytics/training_curve_v2.png` — Fine-tuning training curve

## Dataset

- **Source:** [Roboflow Universe — Final_try v4](https://universe.roboflow.com/project-6jait/final_try/dataset/4)
- **Classes:** 76 SKUs (q1 … q299)
- **Split:** 924 train / 40 val / 35 test images
- **Format:** YOLOv11 (640×640)

## How to Reproduce

Open `retail_os_colab_v2.ipynb` in Google Colab (T4 GPU recommended).

The notebook guides you through:
1. Installing dependencies
2. Uploading the dataset zip
3. Uploading the v1 `best.pt` checkpoint
4. Fine-tuning for 50 epochs
5. Evaluating at 4 confidence thresholds + TTA
6. Running Share of Shelf analytics
7. Downloading all results

## Project Structure

```
retail-os-shelf-analytics/
├── dataset/
│   └── data_abs.yaml              # dataset config (images via Roboflow link)
├── analytics/
│   ├── share_of_shelf.csv         # main SoS deliverable
│   ├── share_of_shelf_bar.png     # Top-30 bar chart
│   ├── share_of_shelf_pie.png     # Top-15 pie chart
│   ├── share_of_shelf_full.png    # Full SKU distribution
│   ├── eval_metrics.csv           # model evaluation table
│   ├── eval_comparison_v2.png     # visual metric comparison
│   ├── training_curve_v2.png      # fine-tuning training curve
│   └── training_results_v2.csv    # epoch-by-epoch log
├── retail_os_colab_v2.ipynb       # end-to-end Colab notebook (v2)
├── retail_os_notebook.ipynb       # original end-to-end notebook
├── train.py                       # training script
├── share_of_shelf.py              # SoS analytics script
├── requirements.txt               # dependencies
└── README.md
```
