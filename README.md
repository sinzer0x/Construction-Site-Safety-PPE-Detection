# Обнаружение СИЗ на строительной площадке с YOLOv8 (Лабораторная работа №3)

Адаптация детектора объектов **YOLOv8n** для обнаружения средств индивидуальной защиты (10 классов: каски, маски, жилеты, их отсутствие, люди, конусы, техника и транспорт) с групповым разбиением без утечки данных, системным профилированием задержек, галереей ошибок и экспортом в ONNX.

## Оборудование и окружение
* **CPU:** AMD Ryzen 7 5700X (8 ядер)
* **GPU:** NVIDIA GeForce RTX 4060 Ti (8 ГБ VRAM, CUDA 12.8)
* **ОС и стек:** Windows 10, Python 3.13.2, PyTorch `2.11.0+cu128`, Ultralytics `8.4.225`, ONNX Runtime `1.32.0`, OpenCV, Pytest.

## Структура проекта
* `configs/` — конфигурация датасета (`ppe.yaml`) и параметры экспериментов (`e1.yaml`, `e2.yaml`).
* `data/README.md` и `data/split_manifest.csv` — паспорт набора данных, семантика классов и протокол разбиения без утечки (`521` сцена/видео, `70/15/15`).
* `src/prepare_data.py` — загрузка датасета, проверка SHA-256 дубликатов, групповое разбиение `train/val/test`.
* `src/inspect_annotations.py` — аудит разметки на 30 случайных и 10 малых/перекрытых кадрах (`reports/annotation_audit/`).
* `src/train.py` — запуск экспериментов `E0` (COCO pretrained), `E1` (`imgsz=640`) и `E2` (`imgsz=960`).
* `src/evaluate.py` — поэтапный замер задержек (`decode`, `preprocess`, `inference`, `NMS`) и генерация 6 галерей ошибок (`reports/error_galleries/`).
* `src/export_onnx.py` — экспорт лучшей модели в ONNX и сравнение скорости / численного расхождения.
* `reports/lab03-report.md` — итоговый отчёт с таблицами метрик, кривыми PR/F1, разбором 12 ошибок и ответами на контрольные вопросы.
* `tests/test_ppe.py` — 5 обязательных автотестов конвейера (`pytest`).

## Команды запуска

```bash
pip install -r requirements.txt
python -m src.prepare_data
python -m src.inspect_annotations
python -m src.train
python -m src.evaluate
python -m src.export_onnx
pytest -v
```
