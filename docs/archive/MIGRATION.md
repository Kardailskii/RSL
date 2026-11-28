# Восстановление проекта 2026-11-22

Проект собран заново из Google Drive-папки `dima ai`
(`1rIlVgYgjH51K_smDH7ZhANjIzO0sP1SO`), которая осталась от умершего ноутбука.
Прежний путь в документах: `C:\Users\user\Desktop\RSL`.

## Что было в Drive

Папка не была деревом проекта — в ней **в одном уровне** лежали:

- содержимое `ai-engine/` (плоско: `pose_hands.py`, `train*.py`, `models/`, `docs/`,
  `tools/`, `resources/`, `dataset/`, `cache/`);
- каркасы монорепо: `backend/`, `frontend/`, `browser-extension/`, `shared/`;
- `backup/` (снимки `version_2026...` + `архив_из_репозитория` + два zip от 12–13.11);
- `.backups/` (авто-снапшоты плагина, ~900 файлов) и `__pycache__/`;
- посторонние файлы: `asm/` (курсовая по ассемблеру), `Steam.lnk`, `.idea/`.

Итог обхода: **4085 файлов**. Скачано 265 файлов (~1.1 ГБ), остальное —
`.backups/`, `backup/version_*`, `__pycache__`, `asm` — оставлено в Drive.

## Что сделано

1. Проведён рекурсивный обход публичной папки (`embedfolderview` + `uc?export=download`).
2. Скачано всё, что относится к проекту; манифест — `_import/manifest.json`.
3. Структура восстановлена до монорепо:

```
RSL/
├── ai-engine/        # код, models/, docs/, dataset/, resources/, tools/, cache/
├── backend/ frontend/ browser-extension/ shared/
├── tools/backup_version.py     # служебный скрипт уровня репозитория
├── backup/           # локальные бэкапы и архив старых материалов
├── _import/          # манифест загрузки и список неудачных файлов
├── _stray/           # asm/, .idea/, Steam.lnk — к проекту не относятся
└── README.md HANDOVER.md PLAN_2_WEEKS.md WORDS.md NOTICE.md OPENCODE_SETUP.md
```

4. Из `backup/version_20261121_040133` добраны 4 файла, которых не было в корне Drive:
   `ai-engine/README.md`, `ai-engine/eval_final.txt`, `README.md`, `BACKUP_INFO.md`.
5. Из `backup/version_20261120_142246` восстановлен `ai-engine/data_metadata/`
   (22 файла, ~7,5 МБ: `labels.json`, `splits.json`, `split_signers.json`,
   `metadata.csv` для slovo_dactyl, bukva_dactyl, slovo_bg, slovo_words*,
   hand_crops) — без них сплиты и словари не воспроизвести.
6. `ai-engine/eval_final.txt` был в UTF-16LE (вывод PowerShell-редиректа) —
   перекодирован в UTF-8.

## Проверки целостности

| Проверка | Результат |
|---|---|
| 41 чекпоинт `ai-engine/models/*.pt` открываются как zip (формат torch) и содержат `data.pkl` | ✅ 41/41 |
| Все 53 `.py` файла разбираются `ast.parse` (Python 3.14.10) | ✅ 53/53 |
| Ключевые `models/*.task`, `blaze_face_short_range.tflite` на месте | ✅ |
| Полный набор моделей ансамбля (11 сетей, 5 групп) | ✅ |

Не скачались (некритично): `_stray/asm` мелочь, `.idea/inspectionProfiles`, два
старых `backup/pose_hands_*.py`.

## Что восстановлено дополнительно (23.11.2026)

**Slovo** — из `backup/deepseek_backup_20261112_084940.zip` распакован
`ai-engine/data/slovo_dactyl`: **660 клипов** (`hands.npy` + `mask.npy`),
`labels.json`, `metadata.csv`, `splits.json` (26 train / 4 test исполнителя,
signer-disjoint), плюс исходник `data/slovo_mediapipe.json` (1.2 ГБ лэндмарков)
и `data/annotations.csv`. Метаданные побайтово совпадают с каноническими из
`data_metadata/slovo_dactyl` — сплиты не разъехались.

**Остальные датасеты пересобраны скриптами проекта:**

| Датасет | Получилось | Чем |
|---|---:|---|
| `data/slovo_words` | 479 клипов / 24 слова | `tools/slovo_words_to_dataset.py --mode core` |
| `data/slovo_words_v4` | 880 клипов / 44 слова (capture2) | `rsl2/extract_words_v4.py` |
| `data/reference_words/clips` | 880 mp4 / 44 слова | `tools/slovo_fetch_reference.py --workers 8` |
| `data/raw/slovo_full_landmarks` | 8.45 ГБ / 68 parquet | `tools/download_slovo_landmarks.py` (HF) |
| `data/slovo_words_full` | 480 клипов, body 1.0, face 0.886 | `tools/import_slovo_landmarks.py --mode core` |
| `data/slovo_words_combo` | 480 клипов | `tools/combine_word_datasets.py` |
| `data/bukva/trimmed` | **3862 видео, 3.34 ГБ** | полный архив `bukva.zip` (Sbercloud OBS) |
| `data/bukva_dactyl` | **3745 клипов, 33 буквы, 155 исполнителей** | `tools/bukva_to_dataset_parallel.py` (6 процессов) |
| `data/bukva_dactyl_canon` | 2045 клипов, канонический test 303 | `metadata_full_2045.csv` + `data_metadata/bukva_dactyl` |
| `data/hand_crops` | train 1437 рук/2778 лиц, val 360/700 | `tools/build_hand_crops.py --videos 300` |

Все 13 тестов проходят — см. `TEST_REPORT.md`.

Метрика ансамбля букв после дообучения 23.11 (все 5 семейств, 11 сетей) на
каноническом протоколе (Slovo 126 + Bukva 303): **0.855 accuracy / 0.868 macro
F1**; на полном тесте Bukva + Slovo (602 клипа) — **0.872 / 0.876**.
До дообучения на тех же переизвлечённых данных было 0.848 / 0.863, а архив
HANDOVER — 0.867 / 0.884. Расхождение с архивом — из-за переизвлечённых
Bukva-лэндмарков: mediapipe 1.2.3 и OpenCV 5.1 новее тех, что стояли на
потерянном ноутбуке. T, width, height и `hand_ratio` всех 2045 канонических
клипов совпали с архивными — детекция идентична, отличаются лишь координаты
точек. Старые веса сохранены в `models/_backup_20261123/`.

## Чего всё ещё нет

- **Точного совпадения Bukva-метрики с архивом** — для него нужны те же версии
  mediapipe/OpenCV, что были на ноутбуке; requirements их не фиксировал.
- **`data/slovo_bg`** (4896 клипов фона) не восстанавливался: класс «фон» удалён
  из live-кода 19.11.2026 и не используется.
- **git-история** (было 2 коммита) потеряна — каталог `.git` в Drive не попал.
  Репозиторий инициализирован заново, история начинается с этой точки.


