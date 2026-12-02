from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import CLASSES, draw_detections, predict_single_image


def test_yaml_paths_and_labels_readable():
    """1. Все пути к изображениям из YAML существуют, файлы разметки читаются."""
    with open("configs/ppe.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(cfg["path"])
    for split_key in ["train", "val", "test"]:
        img_dir = root / cfg[split_key]
        lbl_dir = img_dir.parent / "labels"
        assert img_dir.exists(), f"Папка изображений не найдена: {img_dir}"
        assert lbl_dir.exists(), f"Папка разметки не найдена: {lbl_dir}"

        images = list(img_dir.glob("*"))
        assert len(images) > 0, f"Пустая выборка: {split_key}"

        sample_lbl = lbl_dir / f"{images[0].stem}.txt"
        assert sample_lbl.exists(), f"Нет файла разметки: {sample_lbl}"
        _ = sample_lbl.read_text(encoding="utf-8")


def test_label_classes_and_normalized_coords():
    """2. Номера классов входят в допустимый диапазон, нормированные координаты в [0, 1]."""
    with open("configs/ppe.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    nc = int(cfg["nc"])
    root = Path(cfg["path"])

    for split_key in ["train", "val", "test"]:
        lbl_dir = (root / cfg[split_key]).parent / "labels"
        for lbl_file in lbl_dir.glob("*.txt"):
            content = lbl_file.read_text(encoding="utf-8").strip()
            if not content:
                continue
            for line in content.splitlines():
                parts = line.split()
                assert len(parts) == 5, f"Некорректный формат строки в {lbl_file}: {line}"
                cls_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                assert 0 <= cls_id < nc, f"Класс {cls_id} вне диапазона [0, {nc - 1}]"
                assert all(0.0 <= c <= 1.0 for c in coords), f"Координаты вне [0, 1] в {lbl_file}: {coords}"


def test_no_group_or_hash_leakage_across_splits():
    """3. Между частями выборки нет пересечения идентификаторов групп и контрольных хэшей."""
    df = pd.read_csv("data/split_manifest.csv")
    splits = ["train", "val", "test"]

    groups_by_split = {s: set(df[df["split"] == s]["group_id"]) for s in splits}
    hashes_by_split = {s: set(df[df["split"] == s]["sha256"]) for s in splits}

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            assert groups_by_split[s1].isdisjoint(groups_by_split[s2]), f"Утечка групп между {s1} и {s2}"
            assert hashes_by_split[s1].isdisjoint(hashes_by_split[s2]), f"Утечка хэшей между {s1} и {s2}"


def test_visualizer_returns_expected_shape():
    """4. Визуализатор возвращает изображение ожидаемого размера."""
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_dets = [
        {"cls_id": 0, "class_name": "Hardhat", "conf": 0.91, "xyxy": [100.0, 50.0, 200.0, 150.0]},
        {"cls_id": 2, "class_name": "NO-Hardhat", "conf": 0.84, "xyxy": [300.0, 60.0, 380.0, 140.0]},
    ]
    out_img = draw_detections(dummy_img, dummy_dets)
    assert isinstance(out_img, np.ndarray)
    assert out_img.shape == (480, 640, 3)
    assert out_img.dtype == np.uint8


def test_single_image_inference_schema():
    """5. Применение модели к одному контрольному изображению выдаёт список объектов с допустимой схемой."""
    sample_img = next(Path("data/prepared/test/images").glob("*"))
    detections = predict_single_image("models/best_ppe.pt", sample_img, imgsz=960, conf=0.25)

    assert isinstance(detections, list)
    for item in detections:
        assert set(item.keys()) == {"cls_id", "class_name", "conf", "xyxy"}
        assert isinstance(item["cls_id"], int) and 0 <= item["cls_id"] < len(CLASSES)
        assert item["class_name"] == CLASSES[item["cls_id"]]
        assert isinstance(item["conf"], float) and 0.0 <= item["conf"] <= 1.0
        assert isinstance(item["xyxy"], list) and len(item["xyxy"]) == 4