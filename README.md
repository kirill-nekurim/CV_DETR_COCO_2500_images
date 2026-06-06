# HW3: Fine-tuning DETR на COCO-subset

Fine-tuning `facebook/detr-resnet-50` на подмножестве COCO 2017 (10 классов) с TensorBoard, profiler trace, метриками mAP/mAP50 и error analysis.

## Классы

`person`, `bicycle`, `car`, `bus`, `truck`, `cat`, `dog`, `bottle`, `cup`, `chair`

## Структура

```
src/
  config.py              # гиперпараметры и пути
  prepare_coco_subset.py # фильтрация COCO → 10 классов
  dataset.py             # PyTorch Dataset для DETR
  train.py               # обучение + TensorBoard + profiler
  evaluate.py            # mAP / mAP50
  error_analysis.py      # ошибки классификации и локализации
  visualize.py           # отрисовка боксов
scripts/
  download_coco.py       # скачивание COCO 2017
notebooks/
  hw3_detr_colab.ipynb   # полный пайплайн для Colab GPU
```

## Локально (Mac / CPU)

### 1. Окружение

```bash
cd hw3-detr
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Скачать только аннотации (~250 MB) — этого достаточно для subset

```bash
python scripts/download_coco.py --annotations-only
```

Полный COCO (~20 GB) **не обязателен**. Для домашки нужен subset из 10 классов.

### 3. Подготовить subset (например, 25% данных)

```bash
# Только JSON-аннотации, без картинок
python -m src.prepare_coco_subset \
  --skip-image-copy \
  --train-fraction 0.05 \
  --val-fraction 0.05

# Скачать только нужные картинки (~1-3 GB вместо 20 GB)
python scripts/download_subset_images.py
```

Можно задать лимит явно:

```bash
python -m src.prepare_coco_subset \
  --skip-image-copy \
  --max-train-images 2000 \
  --max-val-images 500
python scripts/download_subset_images.py
```

Если уже скачан полный COCO локально:

```bash
python -m src.prepare_coco_subset --coco-dir data/coco --output-dir data/coco_subset
```

### 4. Проверить импорты (без обучения)

```bash
python -c "from src.train import build_model; print('OK')"
```

> **Обучение на CPU очень медленное.** Для fine-tuning используйте Colab-ноутбук.

## Google Colab (рекомендуется)

1. Загрузите проект на GitHub **или** zip-архивом в Colab.
2. Откройте `notebooks/hw3_detr_colab.ipynb`.
3. Runtime → **T4 GPU**.
4. В первой ячейке укажите `GITHUB_REPO` или загрузите проект в `/content/hw3-detr`.
5. Запустите все ячейки по порядку.
6. Скачайте `hw3_detr_artifacts.zip` и добавьте `outputs/` в репозиторий.

## Запуск отдельных этапов (на GPU-машине)

```bash
# Обучение
python -m src.train --epochs 20 --batch-size 4

# Метрики
python -m src.evaluate --checkpoint outputs/checkpoints/final

# Error analysis
python -m src.error_analysis --checkpoint outputs/checkpoints/final

# TensorBoard
tensorboard --logdir outputs/tensorboard
```

Profiler trace: `outputs/profiler/trace.json` → открыть в Chrome (`chrome://tracing`).

## Гиперпараметры по умолчанию

| Параметр | Значение |
|----------|----------|
| Модель | `facebook/detr-resnet-50` |
| Epochs | 20 |
| Batch size | 4 |
| LR (head) | 1e-5 |
| LR (backbone) | 1e-5 |
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| Score threshold | 0.5 |
| IoU threshold (error analysis) | 0.5 |

## Что сдавать

- [x] `src/` — код обучения и анализа
- [x] `README.md` — этот файл + ваши наблюдения после эксперимента
- [ ] `outputs/tensorboard/` — логи TensorBoard
- [ ] `outputs/profiler/trace.json` — trace профайлера
- [ ] `outputs/metrics/metrics_val.json` — mAP, mAP50
- [ ] `outputs/plots/losses.png` — графики loss
- [ ] `outputs/visualizations/` — примеры ошибок

## Шаблон таблицы метрик (заполнить после Colab)

| Model | Epochs | mAP | mAP50 |
|-------|--------|-----|-------|
| DETR-resnet-50 (fine-tuned) | 20 | — | — |

## Наблюдения (заполнить после эксперимента)

- Classification loss (`loss_ce`) ...
- Bbox losses (`loss_bbox`, `loss_giou`) ...
- Типичные classification errors: ...
- Типичные localization errors: ...
