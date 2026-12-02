import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

CLASSES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
    "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
]
CRITICAL_CLASSES = {0, 2, 3, 4}  # Hardhat, NO-Hardhat, NO-Mask, NO-Safety Vest
CONFUSED_PAIRS = {(0, 2), (2, 0), (1, 3), (3, 1), (4, 7), (7, 4), (8, 9), (9, 8)}


def compute_iou(box1, box2) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def draw_detections(image_bgr: np.ndarray, detections: list, gt_boxes: list | None = None) -> np.ndarray:
    """Отрисовывает предсказания (сплошная рамка) и эталоны (пунктир/синий) на изображении."""
    vis = image_bgr.copy()
    if gt_boxes:
        for gt in gt_boxes:
            x1, y1, x2, y2 = map(int, gt["xyxy"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(
                vis, f"GT:{gt['class_name']}", (x1, min(vis.shape[0] - 5, y2 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 140, 0), 1,
            )

    for det in detections:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        color = (0, 0, 255) if det["class_name"].startswith("NO-") else (0, 220, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        lbl = f"{det['class_name']} {det['conf']:.2f}"
        cv2.putText(vis, lbl, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
    return vis


def predict_single_image(weights_path: str, image_path: str | Path, imgsz: int = 960, conf: float = 0.25) -> list:
    """Возвращает список обнаруженных объектов в стандартизированной схеме."""
    model = YOLO(weights_path)
    results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls.item())
            detections.append({
                "cls_id": cls_id,
                "class_name": CLASSES[cls_id],
                "conf": round(float(box.conf.item()), 4),
                "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            })
    return detections


def benchmark_pipeline_stages(weights_path: str, image_paths: list[Path], imgsz: int = 960) -> dict:
    """Поэтапный замер задержки: decode -> preprocess -> inference -> NMS."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolo_wrapper = YOLO(weights_path)
    pt_model = yolo_wrapper.model.to(device).eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Прогрев GPU
    dummy = torch.zeros((1, 3, imgsz, imgsz), device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(5):
            _ = pt_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    stages = {"decode_ms": [], "preprocess_ms": [], "inference_ms": [], "postprocess_ms": [], "total_ms": []}

    with torch.no_grad():
        for img_p in image_paths:
            # 1. Декодирование
            t0 = time.perf_counter()
            img = cv2.imread(str(img_p))
            t1 = time.perf_counter()

            # 2. Препроцессинг (resize + RGB + NCHW + transfer)
            resized = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            # 3. Прямой проход нейросети
            raw_out = pt_model(tensor)
            preds_tensor = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
            if device.type == "cuda":
                torch.cuda.synchronize()
            t3 = time.perf_counter()

            # 4. Постобработка (NMS)
            _ = non_max_suppression(preds_tensor, conf_thres=0.25, iou_thres=0.45)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t4 = time.perf_counter()

            d_ms = (t1 - t0) * 1000
            p_ms = (t2 - t1) * 1000
            i_ms = (t3 - t2) * 1000
            n_ms = (t4 - t3) * 1000
            stages["decode_ms"].append(d_ms)
            stages["preprocess_ms"].append(p_ms)
            stages["inference_ms"].append(i_ms)
            stages["postprocess_ms"].append(n_ms)
            stages["total_ms"].append(d_ms + p_ms + i_ms + n_ms)

    summary = {}
    for k, vals in stages.items():
        arr = np.array(vals)
        summary[k] = {
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "mean": round(float(np.mean(arr)), 3),
        }

    median_total = summary["total_ms"]["median"]
    summary["throughput_fps_median"] = round(1000.0 / median_total, 1) if median_total > 0 else 0.0
    summary["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    summary["peak_vram_mb"] = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    )
    return summary


def load_gt_boxes(label_path: Path, w_img: int, h_img: int) -> list:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        cls_id, xc, yc, w, h = map(float, line.split())
        cls_id = int(cls_id)
        x1 = (xc - w / 2) * w_img
        y1 = (yc - h / 2) * h_img
        x2 = (xc + w / 2) * w_img
        y2 = (yc + h / 2) * h_img
        boxes.append({
            "cls_id": cls_id,
            "class_name": CLASSES[cls_id],
            "xyxy": [x1, y1, x2, y2],
            "area_ratio": w * h,
        })
    return boxes


def build_error_galleries(weights_path: str, imgsz: int = 960):
    """Анализирует предсказания на test и формирует 6 галерей ошибок."""
    test_img_dir = Path("data/prepared/test/images")
    test_lbl_dir = Path("data/prepared/test/labels")
    gallery_root = Path("reports/error_galleries")
    if gallery_root.exists():
        shutil.rmtree(gallery_root)

    categories = [
        "1_high_conf_fp",
        "2_missed_critical",
        "3_low_iou_matches",
        "4_class_confusion",
        "5_small_or_occluded",
        "6_suspected_label_errors",
    ]
    for cat in categories:
        (gallery_root / cat).mkdir(parents=True, exist_ok=True)

    model = YOLO(weights_path)
    test_images = sorted(test_img_dir.glob("*"))

    saved_counts = {cat: 0 for cat in categories}
    max_per_cat = 5
    false_alarms_violation = 0
    selected_examples_log = []

    for img_p in test_images:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        gt_boxes = load_gt_boxes(test_lbl_dir / f"{img_p.stem}.txt", w_img, h_img)

        res = model.predict(source=str(img_p), imgsz=imgsz, conf=0.25, iou=0.45, verbose=False)[0]
        preds = []
        for box in res.boxes:
            cls_id = int(box.cls.item())
            preds.append({
                "cls_id": cls_id,
                "class_name": CLASSES[cls_id],
                "conf": float(box.conf.item()),
                "xyxy": box.xyxy[0].tolist(),
            })

        matched_gt = set()
        img_triggers = set()
        trigger_notes = []

        for p in preds:
            best_iou = 0.0
            best_gt_idx = -1
            for idx_g, g in enumerate(gt_boxes):
                iou = compute_iou(p["xyxy"], g["xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx_g

            if best_iou >= 0.50 and best_gt_idx != -1:
                g = gt_boxes[best_gt_idx]
                if p["cls_id"] == g["cls_id"]:
                    matched_gt.add(best_gt_idx)
                    if best_iou < 0.65:
                        img_triggers.add("3_low_iou_matches")
                        trigger_notes.append(f"Низкий IoU={best_iou:.2f} для {p['class_name']}")
                elif (p["cls_id"], g["cls_id"]) in CONFUSED_PAIRS:
                    img_triggers.add("4_class_confusion")
                    trigger_notes.append(f"Путаница: предсказано {p['class_name']} вместо GT {g['class_name']} (conf={p['conf']:.2f})")
            else:
                if p["cls_id"] in {2, 3, 4}:
                    false_alarms_violation += 1
                if p["conf"] >= 0.75:
                    img_triggers.add("6_suspected_label_errors")
                    trigger_notes.append(f"Уверенная детекция {p['class_name']} ({p['conf']:.2f}) без рамки в GT")
                elif p["conf"] >= 0.60:
                    img_triggers.add("1_high_conf_fp")
                    trigger_notes.append(f"Ложное срабатывание FP: {p['class_name']} ({p['conf']:.2f})")

        for idx_g, g in enumerate(gt_boxes):
            if idx_g not in matched_gt:
                if g["cls_id"] in CRITICAL_CLASSES:
                    img_triggers.add("2_missed_critical")
                    trigger_notes.append(f"Пропуск критичного класса GT {g['class_name']}")
                if g["area_ratio"] < 0.005:
                    img_triggers.add("5_small_or_occluded")
                    trigger_notes.append(f"Пропуск малого объекта GT {g['class_name']} (площадь {g['area_ratio']*100:.2f}%)")

        for cat in img_triggers:
            if saved_counts[cat] < max_per_cat:
                vis = draw_detections(img, preds, gt_boxes)
                cv2.imwrite(str(gallery_root / cat / img_p.name), vis)
                saved_counts[cat] += 1
                selected_examples_log.append({
                    "category": cat,
                    "image": img_p.name,
                    "notes": "; ".join(trigger_notes[:3]),
                })

    false_alarms_per_100 = round(false_alarms_violation / max(1, len(test_images)) * 100, 2)
    return {
        "gallery_counts": saved_counts,
        "false_alarms_violation_total": false_alarms_violation,
        "false_alarms_per_100_frames": false_alarms_per_100,
        "examples_log": selected_examples_log,
    }


def copy_ultralytics_plots():
    """Копирует графики матрицы ошибок и PR-кривые в reports/figures/."""
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Ищем последнюю папку валидации test (val-2 или val)
    candidates = [Path("runs/detect/val-2"), Path("runs/detect/val"), Path("runs/detect/runs/ppe/e2-imgsz960")]
    src_dir = next((p for p in candidates if p.exists()), None)
    if src_dir is None:
        return []

    copied = []
    for fname in [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
    ]:
        f_path = src_dir / fname
        if f_path.exists():
            shutil.copy2(f_path, fig_dir / fname)
            copied.append(fname)
    return copied


def main():
    weights_path = "models/best_ppe.pt"
    imgsz = 960

    test_images = sorted(Path("data/prepared/test/images").glob("*"))
    print(f"Запуск системной оценки на {len(test_images)} тестовых изображениях (imgsz={imgsz})...")

    latency_stats = benchmark_pipeline_stages(weights_path, test_images[:120], imgsz=imgsz)
    gallery_stats = build_error_galleries(weights_path, imgsz=imgsz)
    copied_plots = copy_ultralytics_plots()

    eval_summary = {
        "latency_and_system": latency_stats,
        "error_analysis": gallery_stats,
        "copied_plots": copied_plots,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, ensure_ascii=False, indent=2)

    print("\n=== Системные задержки полного конвейера (RTX 4060 Ti, imgsz=960) ===")
    lat_df = pd.DataFrame([
        {"Стадия": k, "Медиана (мс)": v["median"], "p95 (мс)": v["p95"], "Среднее (мс)": v["mean"]}
        for k, v in latency_stats.items()
        if isinstance(v, dict)
    ])
    print(lat_df.to_string(index=False))
    print(f"Пропускная способность (медиана): {latency_stats['throughput_fps_median']} FPS")
    print(f"Пиковая видеопамять (VRAM): {latency_stats['peak_vram_mb']} МБ")
    print(f"Ложные тревоги нарушений (NO-Hardhat/NO-Vest/NO-Mask) на 100 кадров: {gallery_stats['false_alarms_per_100_frames']}")
    print("Сохранено в галереи ошибок:", gallery_stats["gallery_counts"])


if __name__ == "__main__":
    main()