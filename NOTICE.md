# Third-party data

## Slovo: Russian Sign Language Dataset

- Authors: Alexander Kapitanov, Karina Kvanchiani, Alexander Nagaev,
  Elizaveta Petrova.
- Source: https://github.com/hukenovs/slovo
- License: Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0), see the Slovo repository `license/`.
- Used data: trimmed RGB videos / annotations / hand landmarks; the original
  `annotations.csv` and `slovo_mediapipe.json` are stored locally and are not
  redistributed in git.

## Slovo Full Landmarks

- Source: https://huggingface.co/datasets/karinversan/slovo-full-landmarks
- Derived from Slovo full videos with MediaPipe Tasks HolisticLandmarker
  (hands, pose, face, masks).
- Used to add body and facial features for words; the derived compact
  features are stored locally in `ai-engine/data/slovo_words_full`.
- The upstream Slovo license (CC BY-SA 4.0) applies to the derived data.

## MediaPipe Face Landmarker

- Source: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Part of Google MediaPipe Tasks; used for live facial features.
- License: Apache License 2.0 (MediaPipe).
- The model file is stored locally in `ai-engine/models/` and is not
  redistributed in git.

