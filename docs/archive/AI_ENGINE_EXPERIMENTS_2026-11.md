# ai-engine — распознавание РЖЯ (модели, пайплайны, инференс)

> Архив экспериментов. Текущие параметры запуска, веса и тесты перечислены в [инструкции ядра RSL](../../ai-engine/README.md).

**Владелец:** CV & DL / NLP (ядро проекта).

Здесь живёт вся «умная» часть: детекция скелета и кистей, признаки, классификаторы
букв и слов, сборка событий (буква/слово), NLP-слой (глоссы → русский текст),
а также сервисная обёртка для остальных модулей.

## Что внутри

```
ai-engine/
├── pose_hands.py          # приложение: камера/видео → скелет → буквы → слова → HUD
├── coords_recorder.py     # рекордер координат без видео (датасеты)
├── letter_features.py     # признаки кисти (111 значений)
├── letter_model.py        # архитектуры и загрузка классификаторов букв
├── train.py               # обучение классификатора букв
├── eval_cv.py             # кросс-валидация, метрики
├── export_models.py       # экспорт YOLO в TensorRT/ONNX
├── tools/                 # конвертеры датасетов, сплиты, тесты, бенчмарки
├── models/                # веса — ЛОКАЛЬНО, не в git (~292 МБ)
├── data/                  # датасеты Slovo/Bukva — не в git (~3 ГБ)
├── dataset/               # сессии рекордера координат — не в git
└── requirements.txt
```

## Запуск

Из любой папки (все пути считаются от `ai-engine/`):

```powershell
python -m pip install -r ai-engine/requirements.txt
python ai-engine/pose_hands.py            # камера
python ai-engine/pose_hands.py video.mp4  # видеофайл
```

Веса лежат в `ai-engine/models/` и в git не попадают — получить их у команды.
Обязательные файлы: `yolo26s-pose.pt` (поза), `yolo26_hands_robust_v2.pt` (кисти),
`hand_landmarker.task` (точки пальцев),
`blaze_face_short_range.tflite` (фильтр «лицо — не рука»),
`face_landmarker.task` (468+ точек мимики для word-head),
`letter_classifier_*.pt` (ансамбль букв), `hand_crop_classifier.pt`,
`word_pose_classifier.pt` (старые слова), `unified_pose.pt` (слова + буквы,
`--unified`), `word_gate_mlp.pt` (основной word-vs-letter gate) и
`word_gate.pt` (линейный fallback).

## Слова-жесты (44 слова)

- `models/rsl2_letters.pt` — одна модель на 33 буквы (окно 24):
  **0.860 top-1**, заменила ансамбль 11 сетей.
- `models/rsl2_letters3.pt` — 34 класса (33 буквы + «нет буквы») + z-признаки
  кисти (69): **0.860** на буквах, 48/60 чужих клипов → «нет буквы», Щ/Ш
  разделяет (Щ 0.54 против Ш 0.35). Стоит в `live2` по умолчанию.
- `rsl2/live2.py` — единый поток: сегментатор, сегмент, закрытый статикой,
  уходит в букву, закрытый паузой — в слово. Ответ буквы — среднее по трём
  окнам (`--letter-vote avg`), лучший из трёх режимов по покрытию и точности.
- Трудная пара **Ш/Щ**: базовая модель даёт 0.615 на паре, бинарный
  специалист (`rsl2/train_shch.py`) не помогает (0.56–0.64) — на 48-мерных
  канонических признаках различие почти не видно. Нужны другие признаки
  или больше данных.
- `models/rsl2_words_a45.pt` — 45 классов (44 слова + «нет жеста»): оффлайн
  0.695, live 0.614; «без рук» 63/63. `rsl2_words_a45b.pt` — с 132 негативами:
  0.705 / live 0.627. Оба ниже a44s, в live по умолчанию остаётся `a44s`
  (0.673) + гейт движения.
- `data/slovo_words`: 479 клипов, первые 24 слова (исторический набор).
- `data/slovo_words_v4`: 880 клипов, все 44 слова; признаки `capture2`
  (YOLO-поза + MediaPipe, person-locked, world landmarks). Модель
  `models/rsl2_words_a44s.pt` (окно 32): **0.750 top-1 / 0.932 top-5**
  оффлайн, live 0.673 (stride 2, conf 0.5).
- `tools/download_slovo_landmarks.py` + `tools/import_slovo_landmarks.py`:
  публичный **Slovo Full Landmarks** (Hugging Face, ~8.94 ГБ) даёт body и face
  (мимику) для слов; лицензия CC BY-SA 4.0, см. `NOTICE.md`.
- `data/slovo_words_full`: те же слова с `hands/body/face/mask`; 480 клипов,
  body 1.0, face 0.886; лицензия CC BY-SA 4.0, см. `NOTICE.md`.
- `data/slovo_words_all`: 19 340 клипов / 967 слов для pretraining
  (`train_full_words.py --all-words`). 967-way CE не сошёлся; **ArcFace**
  с resume дал loss 9.78→6.43 и val top-1 0.065. Unified fine-tune:
  word **0.839 / 0.968**, letter **0.811 / 0.944**; дистилляция +
  temporal letter-head — **0.853 / 0.942**; word-head FT — **0.847 / 0.968**.
  Итоговый `unified_pose.pt`: word 0.847, letter 0.853.
- `pose_tokens.py`: 2 кисти + body + компактная мимика; `multi_task_model.py`:
  `UnifiedPoseModel` с `body_coef_word`, `body_coef_letter`, `face_coef`;
  `train_full_words.py` — word-модель с body/face.
- `train_words.py --mode holdout`: top-1 **0.73–0.79**, top-5 **0.95–0.99**
  на старом split; на строгом HF signer-disjoint baseline — **0.585 / 0.927**.
  Body/face 0.5: 0.581 / 0.855–0.863; прироста нет. Рабочий путь к MVP —
  ArcFace pretraining + unified fine-tune (0.839).
- Запуск live: `python pose_hands.py --words` (старая модель
  `models/word_pose_classifier*.pt`) или `--words --unified`
  (`models/unified_pose.pt`, общий encoder + word-head); слово пишется
  в общий буфер. Старый ансамбль букв остаётся fallback.
- **Word-vs-letter gate** `models/word_gate_mlp.pt` отсекает дактиль от слов:
  test AUC 0.988. Offline word-spotting (буквы с body, как в live):
  без gate letter false 0.583; с gate — 0.161 при word hit 0.815.
  Live-гард по буквам (0.6 с / conf ≥ 0.90) в offline не симулируется;
  консервативная оценка — hit ~0.726, false ~0.086. Линейный `word_gate.pt` —
  fallback. Обучение: `tools/train_word_gate.py`, `tools/train_word_gate_mlp.py`;
  оценка: `tools/eval_unified_stream.py`. При переобучении `unified_pose.pt`
  gate нужно переобучить (признаки encoder меняются).
- Unified live-параметры: `min_frames=16`, `stride=2`, `stable=2`,
  `conf=0.50`, `gate=0.002`; слово не выдаётся 0.6 с после засчитанной буквы
  или при уверенной букве (`conf ≥ 0.90`). Для A/B gate отключается
  `--no-word-gate`.
- **Мимика live:** `face_landmarker.task` + 478 точек каждые 2 кадра →
  `face_features` в unified word-head. Проверка:
  `python tools/test_face_landmarks.py`.
- **Дистилляция букв:** `tools/make_letter_teacher.py` (soft-targets старого
  ансамбля) → `tools/train_letter_distill.py` (encoder/word-head заморожены).
- Тест unified-инференса без камеры: `python tools/test_unified_infer.py`.
- Полный режим `slovo_words_to_dataset.py --mode all` (967 слов) — отдельная
  долгая операция, требует согласования.

## Стабилизация букв

`letter_stabilizer.py` решает две проблемы live-ввода:

- **рабочая рука** — `LetterHandTracker` фиксирует одну руку и не переключается
  на вторую от лёгкого движения; при пропаже ждёт 4 кадра, при смене очищает окно;
- **шлюз засчитывания** — новая буква после 3 подтверждений, смена после 4,
  возврат недавней после 5; нужен margin top-1/top-2, пауза после засчитывания
  и 6 неподвижных кадров. При conf ≥ 0.85 и margin ≥ 0.20 работает быстрый путь:
  2 подтверждения, 4 неподвижных кадра, смена после 3. Во время движения буква
  только показывается.
- **динамические буквы** (Д/Ё/З/Й/Ц/Щ/Ъ/Ь) — исключение: они засчитываются
  во время движения (3 подтверждения), а `dynamic_guard` не даёт их финальной
  позе превратиться в другую букву. Реальный переход (в т.ч. Д↔Я, Ё↔Е, Й↔И)
  разрешается при заметном движении (`LETTER_GUARD_FAST_RELEASE_TOL = 0.30`).
  Статичный двойник прямо перед динамической (Ж перед Ё, Ю перед Й) в течение
  1.2 с заменяется динамической буквой.

Флаги: `--letter-hand auto|left|right`, `--no-letter-gate` (мягкий режим для A/B),
`--no-letter-fast` (только строгий путь без ускорения).
Тест без камеры: `python tools/test_letter_stability.py`.

## Коррекция имён

`name_dict.py` исправляет собранное слово по словарю имён: `ЯИМА`/`ЛИМА`/`МИМА` → `ДИМА`.
При равном расстоянии Левенштейна выбирается имя выше в `names_ru.txt`
(порядок файла = приоритет).
Словари: `resources/names_ru.txt`, `resources/common_words_ru.txt`,
`resources/entities_ru.txt` (ЮФУ, Таганрог, мероприятия, Яндекс/Сбер/ВК и др.).
Частые слова (`МАМА`, `ОН`, `ДА`) не меняются. Отключение: `--no-name-fix`.
Это исправление имён и сущностей, не полная грамматика фраз.

## CTC: offline-исследование (не в приложении)

`tools/train_ctc.py` — экспериментальная модель для непрерывного распознавания
без ручной сегментации: 33 буквы + пробел + **blank-токен** (пустой класс CTC).
Данных непрерывной речи нет, поэтому обучающие последовательности собираются
склейкой клипов отдельных букв с короткими паузами внутри слова и длинными —
между словами; CTC сам выравнивает кадры и ставит blank в паузах.

- словарь: 33 буквы (0–32), пробел (33), blank (34);
- модель: Conv1d (stride 2) + BiLSTM + линейный слой, `nn.CTCLoss`;
- результаты: **CER 0.270** на отложенных людях, точных последовательностей 28.4%,
  CER<20% у 40% последовательностей; на «тишине» декодер выдаёт пустую строку;
- `tools/test_ctc.py` — offline-проверка CER и blank.

**Live-CTC из приложения убран:** строка в HUD показывала правдоподобный, но
нестабильный результат на реальной камере, потому что модель обучена на
синтетике. Вернуть её можно только после реальных непрерывных записей,
дообучения и beam search/LM. `ctc_continuous.pt` и `train_ctc.py` остаются
для будущего исследования.

## Проверка качества и целостности

```powershell
python tools/eval_ensemble.py     # рабочий ансамбль на frozen test, матрица ошибок
python tools/check_splits.py      # поиск утечек между Slovo/Bukva
python tools/bench_loops.py       # FPS полного пайплайна на видео
```

`eval_ensemble.py` использует ровно те группы/веса/число сетей, что и приложение,
и пишет `docs/confusion_matrix.png` + строку в `docs/experiments.md`.

## Интерфейс для остальных модулей

Пока приложение работает с камерой напрямую. Для бэкенда/расширения нужен headless-режим
(функция «кадр/лэндмарки на входе → события на выходе», без окон OpenCV) и сервис
(`FastAPI`) — это следующая задача. Контракт сообщений — в `shared/`.
