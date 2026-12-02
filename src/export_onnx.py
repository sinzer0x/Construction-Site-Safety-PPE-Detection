import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from ultralytics import YOLO

from src.evaluate import compute_iou


def main():
    pt_weights = "models/best_ppe.pt"
    onnx_target = Path("models/best_ppe.onnx")
    imgsz = 960

    print("Экспорт лучшей модели YOLOv8n в формат ONNX...")
    model_pt = YOLO(pt_weights)
    exported_path = Path(model_pt.export(format="onnx", imgsz=imgsz, opset=17, simplify=True))
    if exported_path != onnx_target:
        shutil.move(str(exported_path), str(onnx_target))
    print(f"ONNX-модель сохранена: {onnx_target} ({onnx_target.stat().st_size / (1024**2):.2f} МБ)")

    test_images = sorted(Path("data/prepared/test/images").glob("*"))[:50]

    # 1. Сравнение сырых выходных тензоров (PyTorch vs ONNX Runtime)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw_pt_model = model_pt.model.to(device).eval()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    ort_session = ort.InferenceSession(str(onnx_target), providers=providers)
    input_name = ort_session.get_inputs()[0].name

    # Прогрев
    dummy_np = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    dummy_t = torch.from_numpy(dummy_np).to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = raw_pt_model(dummy_t)
            _ = ort_session.run(None, {input_name: dummy_np})

    pt_times, ort_times = [], []
    raw_max_diffs, raw_mean_diffs = [], []

    with torch.no_grad():
        for img_p in test_images:
            img = cv2.imread(str(img_p))
            resized = cv2.resize(img, (imgsz, imgsz))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            inp_np = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0
            inp_t = torch.from_numpy(inp_np).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_pt = raw_pt_model(inp_t)
            out_pt = (out_pt[0] if isinstance(out_pt, (tuple, list)) else out_pt).cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            pt_times.append((time.perf_counter() - t0) * 1000)

            t1 = time.perf_counter()
            out_ort = ort_session.run(None, {input_name: inp_np})[0]
            ort_times.append((time.perf_counter() - t1) * 1000)

            diff = np.abs(out_pt - out_ort)
            raw_max_diffs.append(float(np.max(diff)))
            raw_mean_diffs.append(float(np.mean(diff)))

    # 2. Сравнение итоговых рамок после NMS (YOLO PyTorch vs YOLO ONNX)
    model_onnx = YOLO(str(onnx_target), task="detect")
    matched_ious = []
    conf_diffs = []

    for img_p in test_images[:20]:
        r_pt = model_pt.predict(source=str(img_p), imgsz=imgsz, conf=0.25, verbose=False)[0]
        r_ox = model_onnx.predict(source=str(img_p), imgsz=imgsz, conf=0.25, verbose=False)[0]

        boxes_pt = r_pt.boxes.xyxy.cpu().numpy() if len(r_pt.boxes) else np.empty((0, 4))
        confs_pt = r_pt.boxes.conf.cpu().numpy() if len(r_pt.boxes) else np.empty((0,))
        cls_pt = r_pt.boxes.cls.cpu().numpy() if len(r_pt.boxes) else np.empty((0,))

        boxes_ox = r_ox.boxes.xyxy.cpu().numpy() if len(r_ox.boxes) else np.empty((0, 4))
        confs_ox = r_ox.boxes.conf.cpu().numpy() if len(r_ox.boxes) else np.empty((0,))
        cls_ox = r_ox.boxes.cls.cpu().numpy() if len(r_ox.boxes) else np.empty((0,))

        for b1, c1, k1 in zip(boxes_pt, confs_pt, cls_pt):
            best_iou = 0.0
            best_cdiff = 0.0
            for b2, c2, k2 in zip(boxes_ox, confs_ox, cls_ox):
                if k1 == k2:
                    iou = compute_iou(b1, b2)
                    if iou > best_iou:
                        best_iou = iou
                        best_cdiff = abs(float(c1 - c2))
            if best_iou > 0:
                matched_ious.append(best_iou)
                conf_diffs.append(best_cdiff)

    onnx_report = {
        "onnx_providers_active": ort_session.get_providers(),
        "pytorch_latency_ms": {
            "median": round(float(np.median(pt_times)), 3),
            "p95": round(float(np.percentile(pt_times, 95)), 3),
        },
        "onnx_latency_ms": {
            "median": round(float(np.median(ort_times)), 3),
            "p95": round(float(np.percentile(ort_times, 95)), 3),
        },
        "numerical_discrepancy": {
            "raw_tensor_max_abs_diff": round(float(np.max(raw_max_diffs)), 6),
            "raw_tensor_mean_abs_diff": round(float(np.mean(raw_mean_diffs)), 6),
            "post_nms_mean_iou": round(float(np.mean(matched_ious)), 6) if matched_ious else 1.0,
            "post_nms_max_conf_diff": round(float(np.max(conf_diffs)), 6) if conf_diffs else 0.0,
        },
    }
    with open("reports/onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(onnx_report, f, ensure_ascii=False, indent=2)

    print("\n=== Сравнение PyTorch (.pt) vs ONNX Runtime (.onnx) ===")
    df = pd.DataFrame([
        {"Формат": "PyTorch (.pt)", "Медиана (мс)": onnx_report["pytorch_latency_ms"]["median"], "p95 (мс)": onnx_report["pytorch_latency_ms"]["p95"]},
        {"Формат": "ONNX (.onnx)", "Медиана (мс)": onnx_report["onnx_latency_ms"]["median"], "p95 (мс)": onnx_report["onnx_latency_ms"]["p95"]},
    ])
    print(df.to_string(index=False))
    print("Численное расхождение:", onnx_report["numerical_discrepancy"])


if __name__ == "__main__":
    main()