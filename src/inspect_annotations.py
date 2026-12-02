import json
import os
import random
from pathlib import Path
import cv2
import numpy as np

CLASSES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
    "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
]


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def main():
    rng = random.Random(42)
    img_dir = Path("data/prepared/train/images")
    lbl_dir = Path("data/prepared/train/labels")
    out_dir = Path("reports/annotation_audit")
    (out_dir / "random_30").mkdir(parents=True, exist_ok=True)
    (out_dir / "small_occluded_10").mkdir(parents=True, exist_ok=True)

    all_images = sorted(img_dir.glob("*"))
    small_occluded_candidates = []
    stats = {
        "total_checked_pool": len(all_images),
        "empty_labels": 0,
        "tiny_boxes_lt_0_5pct": 0,
        "high_overlap_pairs_iou_gt_0_7": 0,
        "border_clipped_boxes": 0,
    }

    for img_p in all_images:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        lines = lbl_p.read_text(encoding="utf-8").strip().splitlines() if lbl_p.exists() else []
        if not lines:
            stats["empty_labels"] += 1
            continue

        boxes = []
        has_small = False
        for line in lines:
            cls_id, xc, yc, w, h = map(float, line.split())
            area = w * h
            if area < 0.005:
                stats["tiny_boxes_lt_0_5pct"] += 1
                has_small = True
            x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
            if x1 <= 0.002 or y1 <= 0.002 or x2 >= 0.998 or y2 >= 0.998:
                stats["border_clipped_boxes"] += 1
            boxes.append((int(cls_id), [x1, y1, x2, y2]))

        has_overlap = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if compute_iou(boxes[i][1], boxes[j][1]) > 0.7:
                    stats["high_overlap_pairs_iou_gt_0_7"] += 1
                    has_overlap = True

        if has_small and has_overlap:
            small_occluded_candidates.append(img_p)

    random_30 = rng.sample(all_images, min(30, len(all_images)))
    hard_10 = rng.sample(small_occluded_candidates, min(10, len(small_occluded_candidates)))

    def draw_and_save(img_list, target_folder):
        saved_names = []
        for img_p in img_list:
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h_img, w_img = img.shape[:2]
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            lines = lbl_p.read_text(encoding="utf-8").strip().splitlines() if lbl_p.exists() else []
            for line in lines:
                cls_id, xc, yc, w, h = map(float, line.split())
                x1 = int((xc - w / 2) * w_img)
                y1 = int((yc - h / 2) * h_img)
                x2 = int((xc + w / 2) * w_img)
                y2 = int((yc + h / 2) * h_img)
                label = CLASSES[int(cls_id)]
                color = (0, 0, 255) if label.startswith("NO-") else (0, 200, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.imwrite(str(target_folder / img_p.name), img)
            saved_names.append(img_p.name)
        return saved_names

    r30_names = draw_and_save(random_30, out_dir / "random_30")
    h10_names = draw_and_save(hard_10, out_dir / "small_occluded_10")

    audit_summary = {
        "pool_stats": stats,
        "random_30_samples": r30_names,
        "small_occluded_10_samples": h10_names,
    }
    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, ensure_ascii=False, indent=2)

    print("=== Статистика проверки разметки (train) ===")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"Сохранено 30 случайных и 10 сложных кадров в {out_dir}")


if __name__ == "__main__":
    main()