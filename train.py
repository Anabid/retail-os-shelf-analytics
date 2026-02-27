"""
Retail OS - YOLOv11 Training Script
Goal: Improve recall from 67.6% while preserving precision.

Key strategies:
1. Lower confidence threshold at inference (0.1 vs default 0.25) — biggest lever
2. Fine-tune YOLOv11n from pretrained COCO weights
3. Test-time augmentation (TTA) during evaluation
4. Evaluate across multiple conf thresholds to show Precision-Recall trade-off
"""

import os
from ultralytics import YOLO

DATA_YAML  = "/Users/abidabrar/Downloads/im/dataset/data_abs.yaml"
OUTPUT_DIR = "/Users/abidabrar/Downloads/im/runs"


def train():
    model = YOLO("yolo11n.pt")  # nano — fastest, 2.6M params

    results = model.train(
        data=DATA_YAML,
        epochs=50,
        imgsz=416,          # 416px → lower memory footprint on MPS
        batch=16,
        device="mps",       # Apple M2 GPU via Metal
        name="retail_os_v1",
        project=OUTPUT_DIR,
        exist_ok=True,
        # --- Recall-boosting: low training-NMS conf ---
        conf=0.001,
        iou=0.5,
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # Augmentation
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
        patience=15,
        workers=0,
        save=True,
        verbose=True,
    )
    return results


def evaluate(weights_path, conf=0.1, iou=0.5, augment=True):
    """Evaluate on test split with low confidence threshold to maximise recall."""
    model = YOLO(weights_path)
    metrics = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=416,
        conf=conf,
        iou=iou,
        augment=augment,
        device="mps",
        verbose=True,
        name=f"eval_conf{int(conf*100)}_tta{int(augment)}",
        project=OUTPUT_DIR,
    )
    print(f"\n=== Test Metrics (conf={conf}, TTA={augment}) ===")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")
    print(f"  mAP@0.5   : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:95: {metrics.box.map:.4f}")
    return metrics


if __name__ == "__main__":
    print("=== Training YOLOv11n on Retail OS dataset (416px, 50 epochs) ===")
    train()

    best = f"{OUTPUT_DIR}/retail_os_v1/weights/best.pt"
    print(f"\n=== Evaluating: {best} ===")
    evaluate(best, conf=0.25, augment=False)  # baseline-equivalent
    evaluate(best, conf=0.10, augment=False)  # lower threshold
    evaluate(best, conf=0.10, augment=True)   # lower threshold + TTA
