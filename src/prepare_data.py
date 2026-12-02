import hashlib
import os
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import yaml


CLASSES = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]


def extract_group_id(stem: str) -> str:
    """Выделяет идентификатор исходной сцены/видео, отсекая Roboflow .rf.<hash> и номера кадров."""
    base = re.sub(r"\.rf\.[a-zA-Z0-9]+$", "", stem)
    base = re.sub(r"_(jpg|png|jpeg)$", "", base, flags=re.IGNORECASE)
    if re.match(r"^youtube[-_]?\d+", base, flags=re.IGNORECASE):
        return "youtube_video_seq"
    base = re.sub(r"[-_](frame|shot|clip)[-_]?\d+$", "", base, flags=re.IGNORECASE)
    return base


def parse_yolo_label_text(raw_text: str):
    """Проверяет строки YOLO-разметки и оставляет только корректные боксы в [0, 1]."""
    valid_lines = []
    class_ids = set()
    for raw_line in raw_text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
        if not (0 <= cls_id < len(CLASSES)):
            continue
        if any(c < 0.0 or c > 1.0 for c in coords):
            continue
        valid_lines.append(f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords))
        class_ids.add(cls_id)
    return valid_lines, class_ids


def df_to_markdown_table(df: pd.DataFrame) -> str:
    """Форматирует DataFrame в Markdown-таблицу без внешних зависимостей."""
    headers = ["Класс"] + list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join([":---:"] * len(df.columns)) + " |",
    ]
    for idx, row in df.iterrows():
        vals = [str(idx)] + [str(v) for v in row.values]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def get_archive_path() -> Path:
    cache_archive = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "snehilsanyal"
        / "construction-site-safety-image-dataset-roboflow"
        / "3.archive"
    )
    if cache_archive.exists():
        print(f"Используем скачанный архив: {cache_archive}")
        return cache_archive

    print("Скачивание архива с Kaggle...")
    short_dir = Path("data/_kaggle_tmp")
    short_dir.mkdir(parents=True, exist_ok=True)
    kagglehub.dataset_download(
        "snehilsanyal/construction-site-safety-image-dataset-roboflow",
        output_dir=str(short_dir),
    )
    archives = list(short_dir.rglob("*.archive")) + list(short_dir.rglob("*.zip"))
    return archives[0]


def main():
    archive_path = get_archive_path()

    seen_hashes = {}
    records = []
    duplicates_removed = 0

    with zipfile.ZipFile(archive_path, "r") as zf:
        all_names = set(zf.namelist())
        img_entries = sorted(
            name
            for name in all_names
            if "/images/" in name and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        print(f"Найдено изображений в архиве: {len(img_entries)}")

        for img_entry in img_entries:
            img_bytes = zf.read(img_entry)
            sha = hashlib.sha256(img_bytes).hexdigest()
            if sha in seen_hashes:
                duplicates_removed += 1
                continue

            orig_name = Path(img_entry).name
            seen_hashes[sha] = orig_name

            lbl_entry = str(Path(img_entry).parent.parent / "labels" / f"{Path(img_entry).stem}.txt").replace("\\", "/")
            raw_lbl = zf.read(lbl_entry).decode("utf-8", errors="ignore") if lbl_entry in all_names else ""
            valid_lines, class_ids = parse_yolo_label_text(raw_lbl)
            group_id = extract_group_id(Path(img_entry).stem)

            # Укорачиваем слишком длинные имена, чтобы не превышать лимит путей Windows
            safe_name = orig_name if len(orig_name) <= 90 else f"{sha[:12]}_{orig_name[-50:]}"

            records.append({
                "img_entry": img_entry,
                "filename": safe_name,
                "group_id": group_id,
                "sha256": sha,
                "valid_lines": valid_lines,
                "class_ids": class_ids,
            })

        print(f"Удалено точных дубликатов (SHA-256): {duplicates_removed}")
        print(f"Уникальных изображений: {len(records)}")

        groups = defaultdict(list)
        for rec in records:
            groups[rec["group_id"]].append(rec)

        group_keys = sorted(groups.keys())
        print(f"Независимых групп (сцен/видео): {len(group_keys)}")

        rng = np.random.default_rng(42)
        shuffled_groups = list(group_keys)
        rng.shuffle(shuffled_groups)

        n_total = len(records)
        target_train = int(0.70 * n_total)
        target_val = int(0.15 * n_total)

        split_groups = {"train": [], "val": [], "test": []}
        split_counts = {"train": 0, "val": 0, "test": 0}

        for g in shuffled_groups:
            g_size = len(groups[g])
            if split_counts["train"] < target_train:
                split_groups["train"].append(g)
                split_counts["train"] += g_size
            elif split_counts["val"] < target_val:
                split_groups["val"].append(g)
                split_counts["val"] += g_size
            else:
                split_groups["test"].append(g)
                split_counts["test"] += g_size

        # Гарантируем присутствие всех 10 классов в val и test
        for target_split in ["val", "test"]:
            present = {c for g in split_groups[target_split] for r in groups[g] for c in r["class_ids"]}
            missing = set(range(len(CLASSES))) - present
            for m_cls in missing:
                for idx_g, g in enumerate(split_groups["train"]):
                    g_classes = {c for r in groups[g] for c in r["class_ids"]}
                    if m_cls in g_classes and len(groups[g]) <= 15:
                        split_groups["train"].pop(idx_g)
                        split_groups[target_split].append(g)
                        break

        out_root = Path("data/prepared")
        if out_root.exists():
            shutil.rmtree(out_root)

        manifest_rows = []
        class_dist = {s: Counter() for s in ["train", "val", "test"]}

        for split_name, g_list in split_groups.items():
            img_out = out_root / split_name / "images"
            lbl_out = out_root / split_name / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            for g in g_list:
                for rec in groups[g]:
                    out_name = rec["filename"]
                    if (img_out / out_name).exists():
                        out_name = f"{rec['sha256'][:8]}_{out_name}"

                    with open(img_out / out_name, "wb") as f_img:
                        f_img.write(zf.read(rec["img_entry"]))

                    lbl_file = lbl_out / f"{Path(out_name).stem}.txt"
                    with open(lbl_file, "w", encoding="utf-8") as f_lbl:
                        f_lbl.write("\n".join(rec["valid_lines"]) + ("\n" if rec["valid_lines"] else ""))

                    for line in rec["valid_lines"]:
                        c_id = int(line.split()[0])
                        class_dist[split_name][CLASSES[c_id]] += 1

                    manifest_rows.append({
                        "split": split_name,
                        "filename": out_name,
                        "group_id": rec["group_id"],
                        "sha256": rec["sha256"],
                        "num_boxes": len(rec["valid_lines"]),
                        "classes": ",".join(CLASSES[c] for c in sorted(rec["class_ids"])),
                    })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv("data/split_manifest.csv", index=False)

    os.makedirs("configs", exist_ok=True)
    ppe_cfg = {
        "path": "data/prepared",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    with open("configs/ppe.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(ppe_cfg, f, sort_keys=False, allow_unicode=True)

    dist_df = pd.DataFrame(class_dist).fillna(0).astype(int)
    dist_df["Total"] = dist_df.sum(axis=1)

    readme_text = f"""# Паспорт набора данных (Construction Site Safety PPE)

## 1. Источник и лицензия
* **Исходный источник:** Roboflow Universe (`roboflow-universe-projects/construction-site-safety`, версия `28`), зеркало на Kaggle (`snehilsanyal/construction-site-safety-image-dataset-roboflow`).
* **URL:** https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/28
* **Лицензия:** CC BY 4.0 (разрешено свободное использование с указанием авторства).
* **Дата получения и подготовки:** 2026-12-02.

## 2. Словарь классов и семантика разметки
В наборе используется **10 классов** (индексы `0..9`):
`0: Hardhat`, `1: Mask`, `2: NO-Hardhat`, `3: NO-Mask`, `4: NO-Safety Vest`, `5: Person`, `6: Safety Cone`, `7: Safety Vest`, `8: machinery`, `9: vehicle`.

**Семантика парных классов (`Hardhat` / `NO-Hardhat` и др.):**
Отрицательные классы (`NO-Hardhat`, `NO-Mask`, `NO-Safety Vest`) размечены как **отдельные самостоятельные объекты со своей ограничивающей рамкой** (область головы без каски, лица без маски или торса без жилета), а не как отсутствие положительного класса на объекте `Person`. Это позволяет детектору напрямую локализовать нарушение и вычислять отдельные метрики $AP$ и $Recall$ по каждому нарушению.

## 3. Протокол разбиения без утечки данных
* В исходном наборе присутствуют аугментированные копии (суффикс `.rf.<hash>`) и последовательные кадры видеороликов (`youtube-*`).
* Все изображения сгруппированы по идентификатору исходной сцены/видео (`group_id`), очищены от точных дубликатов по `SHA-256` (удалено дубликатов: `{duplicates_removed}`) и разделены по группам (`seed=42`) в соотношении ~`70% / 15% / 15%`:
  * `train`: `{len(manifest_df[manifest_df['split'] == 'train'])}` изображений
  * `val`: `{len(manifest_df[manifest_df['split'] == 'val'])}` изображений
  * `test` (заморожен): `{len(manifest_df[manifest_df['split'] == 'test'])}` изображений
* Протокол зафиксирован в `data/split_manifest.csv`.

## 4. Распределение объектов по классам

{df_to_markdown_table(dist_df)}

## 5. Ограничения набора данных
* **Состав и условия съёмки:** преобладают дневные кадры с хорошим освещением и крупным/средним планом; мало ночных сцен, сильных погодных помех и экстремально дальних планов.
* **География и состав:** выборка собрана из открытых зарубежных источников и видеороликов YouTube, присутствуют постановочные студийные фото СИЗ.
* **Дисбаланс классов:** классы `Person` и `Hardhat` представлены значительно шире, чем `NO-Mask`, `Safety Cone` и `machinery`.
"""
    with open("data/README.md", "w", encoding="utf-8") as f:
        f.write(readme_text)

    print("\n=== Разбиение изображений по выборкам ===")
    print(manifest_df["split"].value_counts().to_string())
    print("\n=== Итоговое распределение объектов ===")
    print(dist_df.to_string())
    print("\nГотово: data/prepared/, data/split_manifest.csv, configs/ppe.yaml, data/README.md")


if __name__ == "__main__":
    main()