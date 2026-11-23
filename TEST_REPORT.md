# Отчёт о проверке после восстановления — 2026-11-23

Окружение: Python 3.14.10 (venv `ai-engine/.venv`), torch 2.15.0+cpu,
ultralytics 8.4.216, mediapipe, opencv, scikit-learn, pyarrow, huggingface_hub.
Запуск: `python tools/test_<name>.py` из `ai-engine/`.

## Итог: 13 из 13 тестов проходят

| Тест | Результат | Что проверено |
|---|---|---|
| `test_letter_stability` | ✅ | 32 проверки шлюза букв, фиксации руки, динамических букв |
| `test_lp_rule` | ✅ | геометрическое правило Л/П |
| `test_pose_tokens` | ✅ | pose-токены, forward, save/load |
| `test_ctc` | ✅ | CER на буквах, blank на тишине |
| `test_double_letters` | ✅ | повтор АННА/АЛЛА |
| `test_face_landmarks` | ✅ | FaceLandmarker 478 точек + 57 признаков мимики |
| `test_face_veto` | ✅ | фильтр «лицо — не рука» |
| `test_hand_crop` | ✅ | классификатор кропов на отложенной выборке |
| `test_letters_app` | ✅ | ансамбль распознаёт букву из реального клипа |
| `test_unified_infer` | ✅ | live-путь unified word-head + gate |
| `test_word_assembly` | ✅ | сборка слов, HUD, антидубли |
| `test_word_dataset` | ✅ | датасет 24 слов (hands) |
| `test_word_dataset_full` | ✅ | датасет слов с body/face |

## Какие данные для этого восстановлены

| Датасет | Объём | Откуда |
|---|---|---|
| `data/slovo_dactyl` | 660 клипов, 30 исполнителей | старый `backup/deepseek_backup_20261112.zip` |
| `data/slovo_mediapipe.json` | 1.2 ГБ лэндмарков | тот же архив |
| `data/bukva/trimmed` | 70 видео | HF-зеркало `slpkl/bukva-trimmed` |
| `data/bukva_dactyl` | 70 клипов (буква А) | `tools/bukva_to_dataset.py` |
| `data/slovo_words` | 479 клипов, 24 слова | `tools/slovo_words_to_dataset.py` из Slovo |
| `data/raw/slovo_full_landmarks` | 8.45 ГБ, 68 parquet | HF `karinversan/slovo-full-landmarks` |
| `data/slovo_words_full` | 480 клипов, body 1.0, face 0.886 | `tools/import_slovo_landmarks.py --mode core` |
| `data/slovo_words_combo` | 480 клипов (hands+body+face) | `tools/combine_word_datasets.py` |
| `data/hand_crops` | train 335/638, val 84/156 | `tools/build_hand_crops.py --videos 70` |

Пересборка слов воспроизвела документацию один в один: 480 клипов, 24 слова,
по 20 на слово, `body_ratio 1.0`, `face_ratio 0.886`.

## Ограничения

- **Bukva неполная.** Полный архив (`bukva.zip`, 2045 клипов, 33 буквы) лежит на
  Sbercloud OBS и с текущей сети недоступен: TLS-хендшейк рвётся на всех
  российских хостах (включая `ya.ru`), а прокси Throne отправляет `.ru` напрямую.
  Поэтому сейчас 70 клипов одной буквы «А» из HF-зеркала.
  Следствие: `tools/eval_ensemble.py` на таком Bukva даёт нерепрезентативные
  метрики; для проверки 0.867 нужен полный архив.
- На восстановленном Slovo ансамбль даёт **0.960 accuracy / 0.959 macro F1**
  (126 тестовых клипов) — это Slovo-часть замороженного теста, без Bukva.
- `tools/test_face_landmarks.py` больше не привязан к одному файлу
  `0012d479-….mp4`: если его нет, тест берёт первый доступный клип Bukva, в
  котором находится лицо. Проверяемые утверждения (478 точек, 57 признаков,
  presence) не изменились.

## Как поднять окружение заново

```powershell
cd ai-engine
uv venv .venv --python 3.14
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe tools\test_letter_stability.py
```
