# Ядро распознавания RSL

Основная точка входа для камеры и видео — [`rsl2.live2`](rsl2/live2.py). Программа выделяет жест из потока, сравнивает гипотезы слова и буквы и собирает принятые события в текст. Опциональный слой [`llm.py`](rsl2/llm.py) преобразует глоссы в русскую фразу через Ollama.

## Веса моделей

Рабочий каталог для весов — `ai-engine/models/`. Из командного комплекта нужны три файла текущего запуска. Запрашивайте согласованный набор у Дмитрия.

| Файл | Назначение |
|---|---|
| `rsl2_words_a45.pt` | 44 жеста-слова и класс «нет жеста», используется по умолчанию |
| `rsl2_letters.pt` | основной буквенный классификатор |
| `rsl2_letters4.pt` | уточнение спорных букв, загружается по умолчанию |
| `rsl2_letters3.pt` | модель с классом «нет буквы» для режима `--letter-gate` и полного тестового прогона |
| `rsl2_words_a44s.pt` | контрольная модель слов для полного тестового прогона |

`yolo26s-pose.pt` и `hand_landmarker.task` уже версионируются в репозитории. `face_landmarker.task` можно взять из командного комплекта для признаков лица. При его отсутствии захват работает без этой ветки.

## Запуск и проверка

Из каталога `ai-engine/` с настроенным окружением:

```powershell
.\.venv\Scripts\python.exe -m rsl2.live2 0
.\.venv\Scripts\python.exe -m rsl2.live2 "C:\path\to\clip.mp4" --no-preview --debug --log "$env:TEMP\rsl-replay.csv"
.\.venv\Scripts\python.exe -m rsl2.tests.run_all
```

Обычный режим стартует с автоматическим выбором между словом и буквой. Для сравнения повторите прогон с `--letter-priority`. При сравнении записей фиксируйте источник, модель, параметры, устройство и частоту обработки. Ручной прогон с камерой входит в отдельную проверку качества.

## Карта исходников

| Файл | Ответственность |
|---|---|
| [`rsl2/capture2.py`](rsl2/capture2.py) | Захват позы, кистей и, при наличии модели, признаков лица |
| [`rsl2/segment.py`](rsl2/segment.py), [`rsl2/motion_type.py`](rsl2/motion_type.py) | Границы жеста и выбор между словом, буквой и отказом |
| [`rsl2/word_live.py`](rsl2/word_live.py), [`rsl2/letter_live.py`](rsl2/letter_live.py) | Инференс двух моделей |
| [`rsl2/live2.py`](rsl2/live2.py), [`rsl2/sentence.py`](rsl2/sentence.py) | Приём результатов, буфер дактиля, сборка фразы и окно OpenCV |
| [`rsl2/recorder_app.py`](rsl2/recorder_app.py), [`rsl2/import_recordings.py`](rsl2/import_recordings.py) | Запись сессий и импорт признаков |
| [`rsl2/train_letters.py`](rsl2/train_letters.py), [`tools/eval_letters_personal.py`](tools/eval_letters_personal.py) | Обучение и отдельная проверка буквенной модели |
| [`rsl2/eval_llm.py`](rsl2/eval_llm.py), [`rsl2/tests/`](rsl2/tests/) | Оценка LLM и автоматические тесты ядра |

[`pose_hands.py`](pose_hands.py) и предыдущие эксперименты остаются доступны для воспроизведения старых результатов. Их описание находится в [архивном обзоре](../docs/archive/AI_ENGINE_EXPERIMENTS_2026-11.md).
