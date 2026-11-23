# Отчёт о проверке после восстановления — 2026-11-23

Окружение: Python 3.14.10 (venv `ai-engine/.venv`), torch 2.15.0+cpu,
ultralytics 8.4.216, mediapipe, opencv, scikit-learn.
Запуск: `python tools/test_<name>.py` из `ai-engine/`.

## Итог: 9 из 13 тестов проходят

| Тест | Результат | Что проверено |
|---|---|---|
| `test_letter_stability` | ✅ | 32 проверки шлюза букв, фиксации рабочей руки, динамических букв |
| `test_lp_rule` | ✅ | геометрическое правило Л/П |
| `test_pose_tokens` | ✅ | pose-токены, forward, save/load модели |
| `test_ctc` | ✅ | CER **0.223** mean / 0.167 median на Slovo, blank на тишине |
| `test_double_letters` | ✅ | повтор АННА/АЛЛА после отпускания позы |
| `test_face_veto` | ✅ | фильтр «лицо — не рука» (7 проверок) |
| `test_letters_app` | ✅ | ансамбль распознал букву из реального клипа (У) |
| `test_word_assembly` | ✅ | сборка «ОН», два токена «О»+«Н», серый/зелёный HUD |
| `test_word_dataset` | ✅ | датасет слов (после пересборки, см. ниже) |
| `test_face_landmarks` | ⛔ данные | нет `data/bukva/trimmed/0012d479-….mp4` |
| `test_hand_crop` | ⛔ данные | нет `data/hand_crops/val.npz` |
| `test_unified_infer` | ⛔ данные | нет `data/slovo_words_combo` и `data/slovo_words_full` |
| `test_word_dataset_full` | ⛔ данные | нет `data/slovo_words_full` |

Ни один тест не упал из-за кода: четыре ⛔ — отсутствующие датасеты
(Bukva-видео, кропы, HF body/face).

## Дополнительно проверено

- **Точность ансамбля букв** (`tools/eval_ensemble.py`) на восстановленном Slovo:
  **0.960 accuracy / 0.959 macro F1** (126 тестовых клипов, 5 ошибок: Я→К, У→П,
  М→Т, И→Р, Е→Ж). Это Slovo-часть замороженного теста; общие 0.867 считались на
  429 клипах вместе с Bukva, которой сейчас нет.
- **Мимика** (`detect_face_landmarks` + `face_features`): на эталонном портрете —
  478 точек, вектор 57 признаков, presence 1.0, без NaN. Код исправен, тесту
  не хватает только Bukva-видео.
- **Пересборка датасета слов** из `data/slovo_mediapipe.json`:
  `python tools/slovo_words_to_dataset.py --mode core` → **479 клипов, 24 слова,
  66 исполнителей, train 382 / test 97**, у «идти» 19 клипов. Совпало с
  зафиксированным в `HANDOVER.md` состоянием.

## Что осталось заблокировано данными

| Чего нет | Что разблокирует |
|---|---|
| `data/bukva_dactyl` (2045 клипов) | `tools/bukva_extract.py` + `tools/bukva_to_dataset.py` |
| `data/bukva/trimmed` (видео) | то же; даёт `test_face_landmarks` |
| `data/hand_crops/val.npz` | `tools/build_hand_crops.py` после Bukva |
| `data/slovo_words_full` (~8.9 ГБ, HF) | `tools/download_slovo_landmarks.py` + `tools/import_slovo_landmarks.py` |
| `data/slovo_words_combo` | `tools/combine_word_datasets.py` после `_full` |
