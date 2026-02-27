# Retail OS — Model Optimisation & Share of Shelf Analytics

## Problem
The baseline YOLOv11 model achieves **67.6 % recall** on the retail shelf dataset, meaning ~32 % of products on the shelf are missed — leading to incorrect stock counts.

## Solution

### 1. Model Optimisation (Recall Improvement)

**Architecture:** YOLOv11s (small) fine-tuned on the Retail OS dataset (76 SKU classes, 924 training images).

**Strategies to improve recall:**

| Lever | Value | Reasoning |
|---|---|---|
| Confidence threshold (inference) | `0.10` (default: `0.25`) | Retains more low-confidence true positives |
| Training NMS conf | `0.001` | More predictions evaluated per epoch |
| Test-time augmentation (TTA) | Enabled | Catches objects missed at one orientation/scale |
| Epochs | 100 | Deeper feature learning |
| Augmentation | mosaic + mixup + copy_paste | Better generalisation across cluttered shelves |
| Optimizer | AdamW, lr0=0.001 | Smoother convergence |

### 2. Share of Shelf Analytics

Treats the **entire test set (35 images) as a single representative store shelf**.

**Formula:**
```
Share of Shelf (%) = (detections for SKU_i ÷ total detections) × 100
```

Outputs:
- `analytics/share_of_shelf.csv` — full per-SKU table
- `analytics/share_of_shelf_bar.png` — Top-30 horizontal bar chart
- `analytics/share_of_shelf_pie.png` — Top-15 pie chart
- `analytics/share_of_shelf_full.png` — Full distribution

## Quickstart

```bash
# Create and activate virtual environment
python3 -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Option A — Run as a Jupyter notebook (recommended)
jupyter notebook retail_os_notebook.ipynb

# Option B — Run scripts directly
python train.py                                              # train
python share_of_shelf.py runs/retail_os_v1/weights/best.pt  # analytics
```

## Dataset

- **Source:** [Roboflow Universe — Final_try v4](https://universe.roboflow.com/project-6jait/final_try/dataset/4)
- **Classes:** 76 SKUs (q1 … q299)
- **Split:** 924 train / 40 val / 35 test images
- **Format:** YOLOv11 (640×640)

## Project Structure

```
im/
├── dataset/
│   ├── train/  val/  test/      # images + labels
│   └── data_abs.yaml            # absolute-path dataset config
├── runs/retail_os_v1/
│   └── weights/best.pt          # trained model
├── analytics/
│   ├── share_of_shelf.csv
│   ├── share_of_shelf_bar.png
│   ├── share_of_shelf_pie.png
│   └── share_of_shelf_full.png
├── retail_os_notebook.ipynb     # end-to-end notebook
├── train.py
├── share_of_shelf.py
└── requirements.txt
```
