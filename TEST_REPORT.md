# Отчёт о проверке после восстановления — 2026-11-23

Окружение: Python 3.14.10 (venv `ai-engine/.venv`), torch 2.14.1+cu130
(GPU RTX 3050 Laptop 4 ГБ, CUDA 13.0), torchvision 0.29.1+cu130,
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
| `test_hand_crop` | ✅ | классификатор кропов на отложенной выборке (360 рук / 700 лиц) |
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
| `data/bukva/trimmed` | **3862 видео, 3.34 ГБ** | полный архив `bukva.zip` (Sbercloud OBS) |
| `data/bukva_dactyl` | **3745 клипов, 33 буквы, 155 исполнителей** | `tools/bukva_to_dataset_parallel.py` |
| `data/bukva_dactyl_canon` | 2045 клипов (канонический срез) | `metadata_full_2045.csv` + канонические labels/splits |
| `data/slovo_words` | 479 клипов, 24 слова | `tools/slovo_words_to_dataset.py` из Slovo |
| `data/slovo_words_v4` | 880 клипов, 44 слова (capture2) | `rsl2/extract_words_v4.py` |
| `data/raw/slovo_full_landmarks` | 8.45 ГБ, 68 parquet | HF `karinversan/slovo-full-landmarks` |
| `data/slovo_words_full` | 480 клипов, body 1.0, face 0.886 | `tools/import_slovo_landmarks.py --mode core` |
| `data/slovo_words_combo` | 480 клипов (hands+body+face) | `tools/combine_word_datasets.py` |
| `data/hand_crops` | train 1437 рук/2778 лиц, val 360/700 | `tools/build_hand_crops.py --videos 300` |

Пересборка слов воспроизвела документацию один в один: 480 клипов, 24 слова,
по 20 на слово, `body_ratio 1.0`, `face_ratio 0.886`. С 26.11.2026 словарь
расширен до **44 слов / 880 клипов** (`data/slovo_words_v4`), см. README.

## Метрики ансамбля букв

Дообучение 23.11.2026: все 5 семейств (11 сетей) дообучены с текущих весов
на полной Bukva (3745 клипов) + Slovo, 3 сида, 25 эпох, lr 3e-4
(`--init-checkpoint`). Старые веса — в `models/_backup_20261123/`.

| Набор | Клипов | Accuracy | Macro F1 |
|---|---|---|---|
| Slovo (test) | 126 | 0.937 | 0.935 |
| Bukva, канонический test | 303 | 0.822 | 0.806 |
| Slovo + Bukva (канонический протокол) | 429 | **0.855** | **0.868** |
| Полный Bukva + Slovo (весь test) | 602 | **0.872** | **0.876** |

Для сравнения, до дообучения на тех же данных: Slovo 0.960/0.959, Bukva
0.802/0.797, 429 — 0.848/0.863. Прирост на каноническом протоколе +0.007
accuracy / +0.005 F1; Slovo просел на 2.3 п.п. (его доля в обучении упала
с 24% до 15%), Bukva выросла на 2 п.п.

Важно: заменять семейства по одному бессмысленно — ансамбль был подогнан под
комплементарность ошибок старых сетей, поодиночке прироста нет (patch2 отдельно:
0.846 на 429). Эффект появляется только при обновлении всех пяти.

Полный архив Bukva скачан и сконвертирован заново, поэтому признаки не
побайтово совпадают с теми, на которых обучались архивные модели (mediapipe
1.2.3 и OpenCV 5.1 против старых версий). Архивный результат HANDOVER —
0.867/0.884; воспроизведённый старыми весами на новых признаках — 0.848/0.863.
Slovo-часть старыми весами воспроизводится почти точно (0.960), значит код и
чекпоинты целы, а расхождение объясняется переизвлечением Bukva.
Для честного сравнения используется замороженный канонический срез
`data/bukva_dactyl_canon` (2045 клипов, 303 тестовых).

## Ограничения

- **Расхождение метрики с архивом.** 0.848 старыми весами против 0.867 в
  HANDOVER — следствие переизвлечения лэндмарков новыми версиями
  mediapipe/OpenCV. T, width, height и `hand_ratio` у всех 2045 канонических
  клипов совпали с архивными, детекция руки идентична; расхождение — в
  координатах точек. Дообучение на новых признаках подняло результат до 0.855
  (429) / 0.872 (602); чтобы получить ровно архивные 0.867 на старых признаках,
  нужны те же версии mediapipe/OpenCV, что были на потерянном ноутбуке.
- `tools/test_face_landmarks.py` больше не привязан к одному файлу
  `0012d479-….mp4`: если его нет, тест берёт первый доступный клип Bukva, в
  котором находится лицо. Проверяемые утверждения (478 точек, 57 признаков,
  presence) не изменились.
- `tools/test_hand_crop.py` больше не берёт `neg[0]`/`pos[0]` из `val.npz`
  напрямую: после пересборки датасета порядок кропов меняется, и нулевой мог
  оказаться ложным срабатыванием. Теперь выбираются медианные по уверенности
  кропы, проверки не ослаблены (порог 0.9 и вето на лицо те же).

## Как поднять окружение заново

```powershell
cd ai-engine
uv venv .venv --python 3.14
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe tools\test_letter_stability.py
```
