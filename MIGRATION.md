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

## Чего нет

**Датасетов.** В Drive нет `ai-engine/data/` (~3 ГБ): `slovo_dactyl`, `bukva_dactyl`,
`slovo_words`, `slovo_words_full`, `slovo_words_all`, `hand_crops`, `slovo_bg`.
Буквы: 660 клипов Slovo + 2045 Bukva; слова: 480/19340 клипов.
Восстанавливаются скриптами `ai-engine/tools/` из публичных источников
(Slovo — Hugging Face, Bukva — HTTP Range) и/или заново скачиваются.

Также потеряна **git-история** (было 2 коммита) — каталог `.git` в Drive не попал.
Репозиторий инициализирован заново, история начинается с этой точки.
