import os

# Обязательно для детерминированной работы CuBLAS на CUDA при deterministic=True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import random
import shutil
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

CLASSES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
    "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
]


def extract_val_metrics(metrics_obj) -> dict:
    """Извлекает общие и поклассовые метрики из объекта результатов Ultralytics."""
    box = metrics_obj.box
    per_class = {}
    for idx, cls_id in enumerate(box.ap_class_index):
        c_name = CLASSES[int(cls_id)]
        per_class[c_name] = {
            "precision": round(float(box.p[idx]), 4),
            "recall": round(float(box.r[idx]), 4),
            "ap50": round(float(box.ap50[idx]), 4),
            "ap50_95": round(float(box.ap[idx]), 4),
        }
    return {
        "precision_mean": round(float(box.mp), 4),
        "recall_mean": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class": per_class,
    }


def run_e0_pretrained(weights_path: str):
    """E0: прогон предобученной модели COCO на 10 тестовых изображениях без обучения."""
    print("\n=== Запуск E0: Предобученная YOLOv8n (COCO) на 10 кадрах ===")
    test_imgs = sorted(Path("data/prepared/test/images").glob("*"))
    rng = random.Random(42)
    sample_10 = rng.sample(test_imgs, min(10, len(test_imgs)))

    out_dir = Path("reports/e0_pretrained")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights_path)
    results = model.predict(
        source=[str(p) for p in sample_10],
        imgsz=640,
        conf=0.25,
        save=True,
        project="reports",
        name="e0_pretrained",
        exist_ok=True,
        verbose=False,
    )

    detected_coco_classes = {}
    for r in results:
        for cls_idx in r.boxes.cls.tolist():
            cname = model.names[int(cls_idx)]
            detected_coco_classes[cname] = detected_coco_classes.get(cname, 0) + 1

    print("Обнаруженные классы COCO на 10 строительных кадрах:", detected_coco_classes)
    return {
        "sample_images": [p.name for p in sample_10],
        "detected_coco_classes": detected_coco_classes,
    }


def main():
    weights_path = "models/yolov8n.pt" if Path("models/yolov8n.pt").exists() else "yolov8n.pt"

    # 1. Эксперимент E0
    e0_summary = run_e0_pretrained(weights_path)

    # 2. Эксперимент E1 (базовый: imgsz=640)
    print("\n=== Запуск E1: Базовое обучение YOLOv8n (imgsz=640, epochs=50) ===")
    model_e1 = YOLO(weights_path)
    model_e1.train(
        data="configs/ppe.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        seed=42,
        deterministic=True,
        project="runs/ppe",
        name="e1-opora",
        exist_ok=True,
    )
    val_e1 = model_e1.val(data="configs/ppe.yaml", split="test", imgsz=640)
    metrics_e1 = extract_val_metrics(val_e1)

    # 3. Эксперимент E2 (гипотеза: увеличение imgsz до 960 при прочих равных)
    print("\n=== Запуск E2: Гипотеза imgsz=960 (epochs=50, batch=16) ===")
    model_e2 = YOLO(weights_path)
    model_e2.train(
        data="configs/ppe.yaml",
        epochs=50,
        imgsz=960,
        batch=16,
        seed=42,
        deterministic=True,
        project="runs/ppe",
        name="e2-imgsz960",
        exist_ok=True,
    )
    val_e2 = model_e2.val(data="configs/ppe.yaml", split="test", imgsz=960)
    metrics_e2 = extract_val_metrics(val_e2)

    # Сохраняем итоговые веса лучшей модели по mAP@0.5:0.95
    if metrics_e2["mAP50_95"] >= metrics_e1["mAP50_95"]:
        best_exp = "E2 (imgsz=960)"
        best_src = Path("runs/ppe/e2-imgsz960/weights/best.pt")
        best_imgsz = 960
    else:
        best_exp = "E1 (imgsz=640)"
        best_src = Path("runs/ppe/e1-opora/weights/best.pt")
        best_imgsz = 640

    shutil.copy2(best_src, "models/best_ppe.pt")

    summary = {
        "E0_pretrained": e0_summary,
        "E1_baseline_640": metrics_e1,
        "E2_imgsz_960": metrics_e2,
        "best_experiment": best_exp,
        "best_imgsz": best_imgsz,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Сравнение E1 vs E2 на замороженной тестовой выборке ===")
    comp_df = pd.DataFrame([
        {
            "Эксперимент": "E1 (imgsz=640)",
            "Precision": metrics_e1["precision_mean"],
            "Recall": metrics_e1["recall_mean"],
            "mAP@0.5": metrics_e1["mAP50"],
            "mAP@0.5:0.95": metrics_e1["mAP50_95"],
        },
        {
            "Эксперимент": "E2 (imgsz=960)",
            "Precision": metrics_e2["precision_mean"],
            "Recall": metrics_e2["recall_mean"],
            "mAP@0.5": metrics_e2["mAP50"],
            "mAP@0.5:0.95": metrics_e2["mAP50_95"],
        },
    ])
    print(comp_df.to_string(index=False))
    print(f"\nЛучшая модель ({best_exp}) скопирована в models/best_ppe.pt")


if __name__ == "__main__":
    main()