# Контроль СИЗ на строительных видеозаписях

Система проверяет наличие касок, сигнальных жилетов и перчаток на видео со стационарных камер. Для каждого отслеживаемого работника и предмета она выдаёт одно из трёх решений: «надето», «отсутствует» или «не видно».

![Пример работы системы на строительной видеозаписи](demo/yt_T40KkFDvHng_24_30_v2_preview.png)

[Исходник статьи](https://github.com/Mariiiiiiiia/cv-article-latex) · [Видеозаписи с покадровой разметкой](https://huggingface.co/datasets/Mariiiiiiiia/construction-site-ppe) · [Веса моделей](https://huggingface.co/Mariiiiiiiia/detection-at-the-construction-site)

## Как работает система

Основной свёрточный детектор YOLO11m обучен на датасете Construction-PPE. Готовая модель оценки позы выделяет ключевые точки человека. По ним найденная каска сопоставляется с областью головы, жилет — с торсом, перчатки — с областями запястий. Алгоритм ByteTrack связывает наблюдения одного работника на последовательных кадрах.

Ансамбль объединяет три сигнала: экспоненциальное сглаживание, сглаживание с учётом видимости каски и оценки классификатора на основе визуальных признаков модели DINOv2. В демонстрационной конфигурации срабатывания основного детектора проверяются детектором на основе трансформера RT-DETR. Для касок и жилетов результаты голосования дополнительно перепроверяются классификатором.

## Данные и результаты

В видеодатасете восемь клипов и 47 размеченных треков работников. Шесть клипов используются для настройки, два — для тестирования. При сравнении на сохранённых предсказаниях с частотой 25 кадр/с экспоненциальное сглаживание и голосование нескольких фильтров снизили частоту ложных тревог на 55% и 57% соответственно по сравнению с покадровым решением. Покадровая полнота составила 94,2% и 95,1%.

- [Метрики сравнения методов на видео](results/video_postprocessing/metrics.csv)
- [Результаты сравнения ансамблей](results/ensembles/metrics.csv)
- [Протокол разметки в CVAT](docs/annotation_guide.md)

## Запуск на своём видео

Из корня репозитория установите зависимости:

```powershell
python -m pip install -r requirements.txt transformers
```

Загрузите файлы с Hugging Face и положите их в каталог `weights/`:

- [Свёрточный детектор YOLO11m](https://huggingface.co/Mariiiiiiiia/detection-at-the-construction-site/blob/main/experiments/07_%D1%81%D1%82%D1%80%D0%BE%D0%B9%D0%BA%D0%B0_native/ppe_cppe.pt) — `ppe_cppe.pt`.
- [Детектор на основе трансформера RT-DETR](https://huggingface.co/Mariiiiiiiia/detection-at-the-construction-site/blob/main/experiments/09_%D0%BD%D0%BE%D1%87%D1%8C/exp09/RT1_rtdetr_l_640/RT1_rtdetr_l_640.pt) — `RT1_rtdetr_l_640.pt`.
- [Классификатор на основе визуальных признаков DINOv2](https://huggingface.co/Mariiiiiiiia/detection-at-the-construction-site/blob/main/experiments/10_%D0%B3%D0%BE%D0%BB%D0%BE%D0%B2%D0%B0_dinov2/crop_head.npz) — `crop_head.npz`.

При первом запуске для загрузки готовой модели оценки позы и модели DINOv2 нужен доступ к сети.

```powershell
python scripts/run_video.py --video clip.mp4 --out annotated.mp4 `
  --detector weights/ppe_cppe.pt --reviewer-detector weights/RT1_rtdetr_l_640.pt `
  --crop-model weights/crop_head.npz `
  --postprocess E21_crop_logit_veto
```

Скрипт сохраняет видео с визуализацией, промежуточные последовательности наблюдений в `.npz` и выводит номера кадров, на которых сработали тревоги.

## Структура проекта

- [`ppe/`](ppe/) — детекция СИЗ, оценка позы, отслеживание работников, постобработка и расчёт метрик.
- [`scripts/`](scripts/) — запуск обработки видео и экспериментов.
- [`configs/`](configs/) — параметры моделей, обработки кадров и подачи тревог.
- [`experiments/`](experiments/) и [`notebooks/`](notebooks/) — ноутбуки обучения и оценки. В папках запусков сохранены журналы обучения, метрики по эпохам и графики там, где они были выгружены.
- [`results/`](results/) — таблицы результатов на видео и синтетических последовательностях.

### Ноутбуки обучения и оценки

| Ноутбук | Что делалось |
|---|---|
| [01a](experiments/01_sh17_training/I1_yolo11s_640/01a_train_yolo11s_sh17.ipynb) | Обучение свёрточного детектора YOLO11s на SH17, вход 640 пикселей. |
| [01b](experiments/01_sh17_training/I3_yolo11m_960/01b_train_yolo11m_sh17.ipynb) | Обучение свёрточного детектора YOLO11m на SH17, вход 960 пикселей. |
| [02](experiments/02_sh17_label_check/02_verify_sh17_class_order.ipynb) | Проверка соответствия числовых меток в разметке SH17 названиям классов в конфигурации детектора. |
| [03](experiments/06_construction_ppe_transfer/03_eval_cross_domain_cppe.ipynb) | Оценка переноса детектора с SH17 на Construction-PPE без дообучения. |
| [04](experiments/07_construction_ppe_training/04_train_yolo11m_cppe_native.ipynb) | Обучение свёрточного детектора YOLO11m на 11 классах Construction-PPE. |
| [05](experiments/08_construction_ppe_training_comparison/05_detector_ablations_cppe.ipynb) | Сравнение начальных весов, состава классов, аугментации и частоты предъявления редких классов на Construction-PPE. |
| [06](notebooks/06_train_roi_classifiers_and_rtdetr.ipynb) | Обучение классификаторов для областей головы, торса и рук и детектора на основе трансформера RT-DETR. |
| [07](experiments/09_roi_classifiers_and_rtdetr/09b_baselines/07_eval_dinov2_clip_features.ipynb) | Сравнение классификаторов на визуальных признаках моделей DINOv2 и CLIP. |
| [08](experiments/10_dinov2_classifier/08_train_dinov2_crop_head.ipynb) | Обучение классификатора на визуальных признаках модели DINOv2 для областей головы, торса и рук. |
