# Бэкап проекта RSL

- Дата: 2026-11-21 04:01
- Git commit: `c6df38458883265df268b887c2cbcfd7abdf550e` (рабочее дерево без коммита)
- Назначение: финальный unified word+letter, live-мимика, word-gate, дистилляция букв

## Что внутри

- исходники `ai-engine/`, `backend/`, `frontend/`, `browser-extension/`, `shared/`, `tools/`;
- `ai-engine/models/` — веса:
  - `unified_pose.pt` — итоговая модель: word **0.847 / 0.968**,
    letter **0.853 / 0.942** (temporal letter-head + word-FT);
  - `unified_pose_letters0811.pt` — исходный unified (letter 0.811);
  - `unified_pose_distill.pt` — letter distillation (0.841);
  - `unified_pose_distill_temporal.pt` — temporal letter-head (0.853);
  - `unified_pose_temporal_letter0853.pt` — копия перед word-FT;
  - `unified_pose_wordft.pt` — word-FT (0.847);
  - `word_gate_mlp.pt` — MLP word-vs-letter gate, AUC 0.988;
  - `word_gate.pt` — линейный gate, fallback;
  - `face_landmarker.task` — live-мимика (478 точек);
  - `word_pose_body_0.50_slovo_words_all.pt` — ArcFace pretraining, 967 слов;
  - `word_pose_classifier.pt` — старая production-модель слов;
  - ансамбль букв без изменений;
- `ai-engine/docs/`, `ai-engine/dataset/`, `ai-engine/data_metadata/`;
- корневые `HANDOVER.md`, `PLAN_2_WEEKS.md`, `README.md`, `WORDS.md`, `NOTICE.md`.

## Что не входит

- `ai-engine/data/` — npz, видео, hand_crops, slovo_mediapipe.json;
- `ai-engine/records/` — записи сессий;
- `ai-engine/cache/` — производные кэши (`unified_stream_cache.json`,
  `word_gate_features.npz`, `letter_teacher_probs.npz`,
  `letter_ensemble_clips.json`);
- `.git/`, `node_modules/`, кэши Python.

## Ключевые результаты

- Честный HF signer-disjoint baseline старых рук: 0.585 / 0.927.
- ArcFace pretraining на 967 словах: loss 9.78→6.43, val top-1 0.065.
- Unified base: word 0.839 / 0.968, letter 0.811 / 0.944.
- Letter distillation: 0.841; temporal letter-head: **0.853 / 0.942** —
  паритет 0.85 достигнут.
- Word-head FT: **0.847 / 0.968**.
- MLP gate: test AUC 0.988; offline stream с буквами с body:
  без gate — hit 0.823 / letter false 0.583; с gate — hit 0.815,
  letter false 0.161. Live-гард: консервативная оценка hit ~0.726,
  false ~0.086.
- Live: `python pose_hands.py --words --unified`; `min_frames=16`,
  `stride=2`, `stable=2`, `conf=0.50`, `gate=0.002`; face-мимика 478 точек;
  `--no-word-gate` — A/B.

## Тесты

- `tools/test_face_landmarks.py` — live-мимика.
- `tools/test_unified_infer.py` — live-путь слов + gate.
- `tools/eval_unified_stream.py` — offline word-spotting.
- `tools/train_word_gate.py`, `tools/train_word_gate_mlp.py`.
- `tools/make_letter_teacher.py`, `tools/train_letter_distill.py`.
- `tools/finetune_words_balanced.py`.

## Ограничения

- Старый ансамбль букв 0.867 пока чуть выше unified letter-head 0.853;
  он остаётся основным, unified letter-head готов к live A/B.
- Слабые слова: друг 0.20, любить 0.40, пить/да 0.60; top-5 общий 0.968.
- Live-гард оценён приблизительно; нужен прогон на камере.
