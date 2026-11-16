# P0 — отчёт: данные Slovo для дактиля

**Статус:** выполнено. Дата: 2026-11-05.

## Что сделано

1. Скачаны ключевые точки Slovo (`data/slovo_mediapipe.json`, ~1.2 ГБ).
2. Из `slovo.zip` (16 ГБ) извлечён `annotations.csv` **без скачивания архива** — по HTTP Range
   (`tools/extract_zip_member.py`).
3. Разобран формат JSON: `attachment_id → [кадры]`, кадр = `{"hand 1": 21×(x,y,z), "hand 2": ...}`.
4. Написан конвертер (`tools/slovo_to_dataset.py`): 20 400 видео → **660 дактильных клипов**
   в формате `(T, 2, 21, 3)` + маска, с метаданными.
5. Построен **signer-disjoint split** (`tools/make_split.py`, `splits.json`):
   26 исполнителей train / 4 test, все 33 буквы в test.
6. Проверки: все 660 npz валидны, кадров без рук нет, скелет визуально корректен
   (`docs/slovo_sample.png`).
7. Документация формата: `docs/slovo_format.md`.

## Ключевая находка

Официальный флаг `train` в `annotations.csv` **не разделяет исполнителей**:
92 пользователя встречаются и в train, и в test (3 448 test-видео). README заявляет
split «by user_id», но данные это не подтверждают. Для оценки на «новых исполнителях»
используем собственный split (`splits.json`), а не `train`.

## Файлы

```
data/
├── slovo_mediapipe.json     1.2 ГБ   (исходные лэндмарки)
├── annotations.csv          2.2 МБ   (метки Slovo)
└── slovo_dactyl/
    ├── *.npz                 660 шт  (клипы: hands (T,2,21,3), mask (T,2))
    ├── metadata.csv                  (класс, исполнитель, длина, путь)
    ├── labels.json                   (33 буквы)
    └── splits.json                   (signer-disjoint split)
tools/
├── extract_zip_member.py           (достать файл из удалённого zip)
├── slovo_to_dataset.py             (JSON + аннотации → датасет)
└── make_split.py                   (signer-disjoint split)
docs/
├── slovo_format.md                 (описание формата данных)
└── slovo_sample.png                (визуальная проверка скелета)
```

## Что дальше (P1)

- Каркас `train.py`: загрузка клипов, окна фиксированной длины (16/32/48 кадров),
  паддинг + маски, LSTM/GRU, top-1 accuracy, confusion matrix.
- Первый прогон на signer-disjoint split → первая цифра «точность на новых исполнителях».
- Логировать эксперименты в `docs/experiments.md`.
