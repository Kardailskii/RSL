# -=-=-=-=-=-=-=-=-=-= СКЕЛЕТ ТЕЛА + КИСТИ/ПАЛЬЦЫ (v4: YOLO + MediaPipe) -=-=-=-=-=-=-=-=-=-=
# Запуск:
#     python pose_hands.py              # вебкамера (0)
#     python pose_hands.py 1            # вторая камера
#     python pose_hands.py video.mp4    # видеофайл
#
# Что внутри (по секциям файла):
#   НАСТРОЙКИ   — все числа и пути в одном месте
#   ТОПОЛОГИЯ   — какие точки соединять и какими цветами рисовать
#   МОДЕЛИ      — загрузка при старте: веса и MediaPipe грузятся сразу, до камеры
#   ОСВЕТЛЕНИЕ  — дешёвая гамма для тёмного кадра
#   ГЕОМЕТРИЯ   — IoU, бокс по точкам, проверка правдоподобности скелета руки
#   ДЕТЕКЦИЯ    — YOLO-кисти, MediaPipe-точки, скелет тела
#   СГЛАЖИВАНИЕ — руки: EMA; скелет: SmoothDamp + упреждение
#   ОТРИСОВКА   — скелет, кисти, HUD
#   ЗАПИСЬ      — видео «только скелет на белом фоне» (клавиша r)
#   КООРДИНАТЫ  — запись координат для датасета/классификатора (coords_recorder.py)
#   ОСНОВНОЙ ЦИКЛ — камера, порядок шагов, клавиши
#
# Клавиши: q/Esc — выход, f — на весь экран, b — скелет, h — кисти,
#          r — старт/стоп записи: видео (белый фон) + координаты в датасет,
#          1/2/3 — режим метки: слово / предложение / дактиль,
#          l — задать метку слова/предложения в консоли.
# Запуск с меткой: python pose_hands.py --person p01 --label "ПРИВЕТ" --mode word
# Подробности формата данных — README_КООРДИНАТЫ.md.

# -=-=-=-=-=-=-=--=-=- ИМПОРТЫ -=-=-=-=-=-=-=-=-=
import collections
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

try:                       # PIL нужен для кириллицы в HUD (OpenCV её не рисует)
    from PIL import Image, ImageDraw, ImageFont
    PIL_OK = True
except Exception:          # noqa: BLE001
    PIL_OK = False
from ultralytics import YOLO

from coords_recorder import CoordRecorder, DEFAULT_DATASET_DIR
import letter_features as lf              # общие признаки для классификатора букв
import letter_stabilizer as ls            # рабочая рука + шлюз засчитывания букв
import name_dict                          # встроенный корректор имён/слов

# =-=-=-=-=-=-=-=-=-=-=-= ВЕРОЯТНОСТИ И УСКОРЕНИЕ =-=-=-=-=-=-=-=-=-=-=--=
def calibrate_probs(probs, temperature):
    """Температурная калибровка: усреднённый ансамбль «недодерживает» уверенность,
    после деления логитов на T вероятности честные и порог 0.75 достижим."""
    if temperature is None or abs(float(temperature) - 1.0) < 1e-3:
        return probs
    logits = np.log(np.clip(probs, 1e-9, 1.0)) / float(temperature)
    logits -= logits.max()
    p = np.exp(logits)
    return (p / p.sum()).astype(np.float32)


from letter_model import load_letter_model, predict_proba   # модель-классификатор букв

# =-=-=-=-=-=-=-ПУТИ=-=-=-=--==--=
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def resolve_model_path(path):
    """Подхватить скомпилированную модель рядом с .pt: .engine -> .onnx -> .pt.

    export_models.py кладёт .engine/.onnx рядом с исходным .pt; если файла нет,
    возвращается исходный путь. Это позволяет ускорять YOLO без правок кода.
    """
    base = os.path.splitext(path)[0]
    for ext in (".engine", ".onnx", ".pt"):
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return path


POSE_MODEL = resolve_model_path(os.path.join(MODELS_DIR, "yolo26s-pose.pt"))
HAND_MODEL = resolve_model_path(os.path.join(MODELS_DIR, "yolo26_hands_robust_v2.pt"))
HAND_TASK  = os.path.join(MODELS_DIR, "hand_landmarker.task")   # модель MediaPipe

# =-=-=-=-=-=-=-НАСТРОЙКИ=-=-=-=--==--=
# --- устройство (определяется в prepare_device(), при загрузке моделей) ---
DEVICE = None            # 0 = GPU, "cpu" = процессор
HALF = False             # fp16 (только для GPU)

# --- кадр и окно ---
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
WINDOW_WIDTH = 1280      # размер окна на экране (кадр растягивается)
WINDOW_HEIGHT = 720
WINDOW_NAME = "pose + hands"

# --- детектор кистей (наша YOLO-модель) ---
HANDS_IMGSZ = 320        # на 320 модель обучали
HAND_CONF = 0.25
YOLO_EVERY = 3           # раз в 3 кадра (боксы держим в памяти)
BOX_HOLD = 2             # сколько кадров помнить бокс детектора

# --- скелет тела (yolo-pose) ---
POSE_IMGSZ = 480         # 640 = ~29 мс, 480 = ~19 мс (для тела разницы почти нет)
POSE_EVERY = 2           # детекция через кадр; между ними точки ведёт фильтр
POSE_CONF = 0.30
BODY_MIN_BOX_CONF = 0.0  # 0 = фильтр выключен; 0.5 = отсечь «фантомный» скелет
BODY_MIN_POINTS = 0      # 0 = выключен; 6 = требовать >= 6 уверенных точек

# --- MediaPipe (точки пальцев) и зеркало ---
MP_MIN_HAND_CONF = 0.40
MIRROR_FRAME = True      # зеркальный кадр (селфи-вид)
# MediaPipe определяет «левая/правая», предполагая зеркальную картинку,
# поэтому на зеркальном кадре стороны меняем обратно.
MP_SWAP_HANDS = MIRROR_FRAME

# --- фильтр скелета тела ---
# SmoothDamp: плавно догоняет цель, но без постоянного отставания.
# Лаг на равномерном движении ≈ скорость * BODY_SMOOTH_TIME.
BODY_SMOOTH_TIME = 0.07  # сек: больше = плавнее (и чуть медленнее реакция)
BODY_LEAD = 0.06         # сек: упреждение по скорости (компенсация лага)
BODY_VEL_ALPHA = 0.82    # сглаживание скорости для упреждения
BODY_SNAP_LEVEL = 0.35   # резкий скачок (в долях ширины плеч) = перескок
BODY_TIMEOUT = 0.30      # сек: человек пропал дольше — скелет прячем

# --- осветление кадра ---
BRIGHTEN = True
DARK_LEVEL = 75          # ниже этой средней яркости кадр считаем тёмным
DARK_GAMMA = 0.7         # гамма (<1 = светлее)
USE_CLAHE = False        # CLAHE по LAB ~7-12 мс/кадр — по умолчанию выключен
CLAHE_CLIP = 2.0
CLAHE = True             # объект CLAHE создастся только если USE_CLAHE = True
# таблица гаммы считаем один раз при старте (иначе — на каждом тёмном кадре)
GAMMA_LUT = ((np.arange(256) / 255.0) ** DARK_GAMMA * 255).astype("uint8")

# --- сглаживание точек кисти ---
SMOOTH_STILL = 0.75      # рука стоит — тянем к прошлому сильнее
SMOOTH_MOVE = 0.25       # рука двигается — слабее (меньше отстаём)
MOTION_LEVEL = 0.06      # порог «рука двигается» (в долях ладони)
SNAP_LEVEL = 0.50        # прыжок больше половины ладони — не сглаживаем

# --- фолбэк-точки YOLO: битый flip_idx у старых весов ---
FLIP_FIX = True

# --- распознавание букв РЖЯ (дактиль) ---
# Три модели работают в ансамбле: LSTM по кисти, LSTM с положением относительно
# тела/лица и Transformer. Веса подобраны на отложенном тесте (0.2 / 0.25 / 0.55).
LETTER_ENABLED = True    # включить распознавание букв при старте (клавиша переключает)
NAME_FIX_ENABLED = True  # исправлять имена по словарю (ДИМА вместо ЛИМА/ЯИМА)
WORD_ENABLED = False     # распознавать слова-жесты (--words), если есть модель
WORD_CONF_THRESHOLD = 0.60
WORD_STABLE_WINDOWS = 3
WORD_COOLDOWN_SEC = 1.2
# unified-режим: параметры подобраны на word/letter test (см.
# tools/eval_unified_stream.py); gate отсекает дактиль.
WORD_UNIFIED_CONF = 0.50
WORD_UNIFIED_STABLE = 2
WORD_UNIFIED_STRIDE = 2
WORD_UNIFIED_MIN_FRAMES = 16
WORD_GATE_THRESHOLD = 0.002
WORD_LETTER_GUARD_SEC = 0.6   # не выдавать слово сразу после засчитанной буквы
WORD_LETTER_CONF_GUARD = 0.90  # ...или пока ансамбль букв уверен в букве
LETTER_KEY = "t"         # клавиша вкл/выкл распознавания и его HUD
LETTER_MODEL_HAND = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "models", "letter_classifier_hand.pt")   # 93 признака
LETTER_MODEL_BODY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "models", "letter_classifier_body.pt")   # 111 признаков
LETTER_MODEL_TRANSFORMER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "models", "letter_classifier_transformer.pt")
LETTER_MODEL_TRANSFORMER2 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "models", "letter_classifier_transformer_patch2.pt")
LETTER_MODEL_BODY_HARD = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "models", "letter_classifier_body_hard.pt")
# Веса подобраны на отложенном тесте: 0.30/0.10/0.30/0.30 -> 0.867
LETTER_WEIGHT_HAND = 0.285         # LSTM «только кисть»
LETTER_WEIGHT_BODY = 0.095         # LSTM «кисть + тело/лицо»
LETTER_WEIGHT_TRANSFORMER = 0.285  # Transformer (patch=1)
LETTER_WEIGHT_TRANSFORMER2 = 0.285  # Transformer (patch=2)
# дообученная body-сеть: заметно лучше различает Д (0.82 -> 0.88) без потери общей точности
LETTER_WEIGHT_BODY_HARD = 0.05
# сколько сетей из каждой группы использовать в предсказании:
LETTER_NETS_HAND = 1
LETTER_NETS_BODY = 2
LETTER_NETS_BODY_HARD = 2
LETTER_NETS_TRANSFORMER = 3
LETTER_NETS_TRANSFORMER2 = 3
LETTER_DEVICE = "cpu"    # сеть маленькая: на CPU быстрее и не занимает GPU
LETTER_EVERY = 2         # полный ансамбль раз в N кадров (быстрее реакция)
LETTER_MIN_FRAMES = 6    # первое предсказание уже с 6 кадров (~0.3 с при 20 FPS)
                         # меньше кадров = быстрее, но первые оценки шумнее
LETTER_SMOOTH = 6        # сглаживание вероятностей по последним N предсказаниям
LETTER_SMOOTH_DECAY = 0.6  # приоритет свежих предсказаний (меньше = быстрее реакция)
LETTER_TEMPERATURE = 0.75  # калибровка вероятностей (T<1 — та же шкала, но честнее)
# --- рабочая рука: не переключаемся на вторую от лёгкого движения ---
LETTER_HAND = "auto"          # auto | left | right
LETTER_HAND_LOST_FRAMES = 4   # столько кадров держим пропавшую руку, потом ищем новую
LETTER_HAND_MATCH_IOU = 0.05  # IoU бокса для «это та же рука»
LETTER_HAND_JUMP_FRAC = 0.25  # максимальный скачок запястья (доля кадра)
# --- шлюз засчитывания букв ---
LETTER_GATE_ENABLED = True
LETTER_FAST_ENABLED = True    # быстрый путь для высокоуверенных букв
LETTER_COMMIT_CONF = 0.60     # уверенность для засчитывания
LETTER_COMMIT_N = 3           # сколько предсказаний подряд для новой буквы
LETTER_FAST_CONF = 0.85       # высокоуверенная буква вводится быстрее
LETTER_FAST_MARGIN = 0.20     # отрыв top-1/top-2 для быстрого пути
LETTER_FAST_N = 2             # подтверждений на быстром пути
LETTER_FAST_STILL_FRAMES = 4  # неподвижных кадров на быстром пути
LETTER_FAST_SWITCH_N = 3      # смена буквы на быстром пути
LETTER_COMMIT_MARGIN = 0.12   # минимальный отрыв top-1 от top-2
LETTER_SWITCH_N = 4           # подтверждений для смены уже засчитанной буквы
LETTER_SWITCH_MARGIN = 0.10   # преимущество над вероятностью текущей буквы
LETTER_SWITCH_POSE_TOL = 0.06 # без заметного движения позы букву не меняем
LETTER_REACQUIRE_N = 5        # подтверждений, если буква была недавно (A->B->A)
LETTER_COOLDOWN_PREDS = 1     # пауза после любого засчитывания
LETTER_FLIP_PREDS = 12        # окно «недавно засчитанных» букв
LETTER_STILL_FRAMES = 6       # рука должна постоять ~0.2-0.3 с
LETTER_STILL_SPEED = 0.03     # порог «рука стоит» (мягче SEG_MOTION_SPEED)
LETTER_CHANGE_TOL = 0.08      # заметное изменение позы = новый жест
LETTER_CHANGE_FRAMES = 2      # столько кадров подряд для нового жеста
LETTER_MOTION_TOL = 0.03      # движение для границы слова
LETTER_STRONG_MOTION = 0.06   # сильное движение для границы слова
# --- динамические буквы: движение — часть буквы, ждать неподвижности нельзя ---
DYNAMIC_LETTERS = set("ДЁЗЙЦЪЬ")
DYNAMIC_LOOKALIKES = {
    "Д": {"Я", "Ц", "Ж"},
    "Ё": {"Е", "Ж", "Ч"},
    "З": {"Е", "Ж", "Х"},
    "Й": {"И", "Ю", "Р"},
    "Ц": {"Ч", "Д", "Ш"},
    "Щ": {"Ш", "Ц"},
    "Ъ": {"Ь"},
    "Ь": {"Ъ"},
}
LETTER_GUARD_INITIAL_FRAMES = 12  # (резерв; сейчас смотрим только пары-двойники)
LETTER_DYNAMIC_CONF = 0.60    # порог для динамической буквы
LETTER_DYNAMIC_N = 3          # подтверждений во время движения
LETTER_GUARD_RELEASE_TOL = 0.15  # поза ушла от хвоста динамической буквы
LETTER_GUARD_SETTLE_FRAMES = 40  # столько тихих кадров до фиксации финальной позы
LETTER_GUARD_FAST_RELEASE_TOL = 0.30  # быстрое переключение до фиксации базы
LETTER_DYNAMIC_PREFIX_SEC = 1.2  # статичный «двойник» прямо перед динамической — убрать

# --- сборка слов из непрерывного потока (авто, без режимов) ---
SEG_PAUSE_SEC = 1.4         # пауза = граница слова; короче — слово не рвём
SEG_MOTION_SPEED = 0.02     # ниже — рука считается неподвижной
SEG_SUPPRESS_TOL = 0.05     # пока поза та же, буква второй раз не засчитывается
# --- осознанный повтор одинаковой буквы (АННА, АЛЛА) ---
REPEAT_PAUSE_SEC = 0.45     # короткая пауза между двумя одинаковыми буквами
REPEAT_RELEASE_TOL = 0.12   # поза должна заметно уйти от засчитанной
REPEAT_RETURN_TOL = 0.10    # и вернуться обратно, прежде чем повторять
# --- пользовательская настройка скорости ввода ---
USER_SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "settings_user.json")
INPUT_SPEED = 1.0          # 1.0 — обычно; >1 — медленнее/терпимее; <1 — быстрее
INPUT_SPEED_MIN = 0.5
INPUT_SPEED_MAX = 2.5
# --- быстрое переключение букв после движения ---
LETTER_FAST_FRAMES = 12     # короткое окно во время движения (только для HUD)
# --- защита от ложной «руки» на лице ---
FACE_VETO = True            # отбрасывать YOLO-руку, попавшую на лицо (без MediaPipe)
FACE_CHECK_EVERY = 6        # как часто искать лица
FACE_LANDMARK_EVERY = 2     # как часто считать 468 точек мимики
# --- классификатор «рука / не рука» по кропу (защита от лица) ---
HAND_CROP_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models", "hand_crop_classifier.pt")
HAND_CROP_THRESHOLD = 0.38  # ниже — считаем, что это не рука (лицо/фон)
# спорные пары: Л/П, Д/Я/Ц/Ж и т.п. — требуют больше подтверждений
HARD_PAIRS = {frozenset(p) for p in (("Л", "П"), ("Д", "Я"), ("Д", "Ц"), ("Д", "Ж"),
                                     ("М", "Т"), ("Ш", "Щ"), ("И", "Й"), ("Е", "Ё"),
                                     ("Р", "Н"), ("О", "А"))}
LETTER_HARD_MARGIN = 0.15       # если топ-1 и топ-2 почти равны — буква спорная
# геометрическое правило Л/П: П — пальцы сомкнуты, Л — разведены
LP_CLOSED_TIPS = 0.45           # ниже этого расстояния (в долях ладони) — пальцы сомкнуты
LP_SPREAD_TIPS = 0.75           # выше — пальцы разведены
WORD_FINAL_HOLD_SEC = 2.0   # сколько готовое слово показываем зелёным
NO_HAND_RESET_SEC = 0.8     # рука пропала — завершаем слово
LETTER_CONF_SHOW = 0.30  # ниже этой уверенности показываем «—»
LETTER_TOP = 3           # сколько альтернатив выводить в окне

# --- точечные уточнители для пар похожих букв ---
# Отключены: проверены на отложенном тесте и не дают прироста в общем пайплайне.
# Оставлены только hard-pairs (HARD_PAIRS), которые работают через ансамбль.

# --- запись видео: только скелет на белом фоне ---
REC_ENABLED = True       # False = клавиша записи выключена совсем
REC_KEY = "r"            # клавиша старт/стоп записи
REC_DIR = "records"      # папка для видео (создаётся сама, рядом с местом запуска)
REC_BG = (255, 255, 255) # цвет фона в записи (BGR: 255,255,255 = белый)
REC_CODEC = "mp4v"       # первый кодек; если не открылся — пробуем avc1/XVID/MJPG
REC_FPS = 30.0           # запасной FPS, если камера/цикл его не сообщают
REC_FPS_MEASURED = True  # писать с реальной частотой цикла, иначе видео «ускоряется»
REC_FPS_MIN, REC_FPS_MAX = 5.0, 60.0
REC_SHOW_WHITE = True    # в окне во время записи показывать то же, что пишем

# --- запись координат: датасет для классификатора (см. README_КООРДИНАТЫ.md) ---
COORD_ENABLED = True     # False = координаты не пишутся (только видео, как раньше)
COORD_DIR = DEFAULT_DATASET_DIR   # папка датасета (создаётся сама)
COORD_PREVIEW = True     # писать превью-видео в папку сессии
COORD_PROMPT_LABEL = True  # спрашивать метку при старте, если не задана --label
COORD_MODE = "word"      # word | sentence | dactyl (клавиши 1-3)
COORD_PERSON = "p00"     # псевдоним подписывающего
COORD_SPLIT = "train"    # train | val | test (сплиты всё равно потом проверяются по людям)
COORD_DOMINANT = "right" # доминирующая рука: right | left
COORD_LABEL = ""         # метка по умолчанию ("" = спросить при записи)
COORD_LABEL_SET = ""     # "" = взять набор по режиму (rsl_words_v0 и т.п.)
COORD_NOTES = ""         # заметка к сессии
COORD_APP = {"name": "pose_hands.py", "version": "v5 + coords 1.0",
             "git_commit": "unknown"}

# =-=-=-=-=-=---=--=-ТОПОЛОГИЯ ТОЧЕК-=---=-=-=-=-==-=-=--=
# Тело: COCO-17. Рисуем только верх — ноги в вебкамере обычно за кадром.
POSE_POINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12]
BODY_MASK_POINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
POSE_LINES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),      # руки
    (5, 11), (6, 12), (11, 12),                    # торс
]

# Кисть: 21 точка MediaPipe.
# 0 запястье, 1-4 большой, 5-8 указательный, 9-12 средний, 13-16 безымянный, 17-20 мизинец.
HAND_BONES = {
    "thumb": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index": [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(0, 9), (9, 10), (10, 11), (11, 12)],
    "ring": [(0, 13), (13, 14), (14, 15), (15, 16)],
    "pinky": [(0, 17), (17, 18), (18, 19), (19, 20)],
}
PALM_BONES = [(5, 9), (9, 13), (13, 17)]
# все кости кисти одним списком — нужно маске фокуса (обход без вложенных циклов)
HAND_ALL_BONES = PALM_BONES + [b for _bones in HAND_BONES.values() for b in _bones]

# цвета BGR (OpenCV: синий-зелёный-красный)
FINGER_COLORS = {
    "thumb": (60, 140, 255),
    "index": (90, 220, 90),
    "middle": (255, 170, 60),
    "ring": (60, 210, 255),
    "pinky": (230, 110, 255),
}
PALM_COLOR = (200, 200, 200)
JOINT_COLOR = (245, 245, 245)
SRC_COLORS = {"YOLO+MP": (80, 220, 80), "MP": (230, 200, 90),
              "YOLO": (255, 180, 60), "-": (160, 160, 160)}

# палитра для записи на БЕЛОМ фоне: тёмные насыщенные цвета, иначе линии пропадают
INK_BODY = (70, 70, 70)              # кости тела — тёмно-серый
INK_BODY_JOINT = (35, 35, 35)        # уверенные точки тела — почти чёрный
INK_BODY_JOINT_WEAK = (165, 165, 165) # неуверенные точки — серое колечко
INK_PALM = (120, 120, 120)           # ладонь — серый
INK_JOINT = (75, 75, 75)             # суставы кисти
INK_FINGERS = {
    "thumb": (0, 110, 215),          # оранжевый
    "index": (40, 150, 40),          # зелёный
    "middle": (170, 40, 150),        # фиолетовый
    "ring": (200, 90, 20),           # синий
    "pinky": (160, 140, 0),          # бирюзовый
}

# битый flip_idx из официального hand-keypoints.yaml (точки 3<->4 и блоки 5..9/10..14)
BAD_FLIP_IDX = [0, 1, 2, 4, 3, 10, 11, 12, 13, 14, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 20]

# =-=-=-=-=-=-=-=-=-=-=-= МОДЕЛИ (грузятся сразу) =-=-=-=-=-=-=-=-=-=-=--=
def prepare_device():
    """Определить GPU/CPU и облегчить настройки, если GPU нет."""
    global DEVICE, HALF, POSE_EVERY, POSE_IMGSZ, HANDS_IMGSZ, YOLO_EVERY
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    HALF = DEVICE != "cpu"
    if DEVICE == "cpu":
        POSE_EVERY, POSE_IMGSZ = 3, 320
        HANDS_IMGSZ, YOLO_EVERY = 256, 3


def check_model_files():
    """Понятная ошибка, если каких-то весов нет на месте."""
    missing = [p for p in (POSE_MODEL, HAND_MODEL, HAND_TASK) if not os.path.exists(p)]
    if missing:
        raise SystemExit("Нет файлов моделей:\n  " + "\n  ".join(missing))


def half_kwargs():
    """fp16: в новых ultralytics это quantize=16, в старых half=True."""
    if not HALF:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def warm_up():
    """Первые вызовы моделей (особенно на GPU) занимают секунды — делаем заранее."""
    dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype="uint8")
    detect_hand_boxes(dummy)
    detect_mp_hands(dummy)
    detect_body(dummy)
    detect_face_landmarks(dummy)


# --- всё грузим сразу при старте ---
prepare_device()
check_model_files()
pose_model = YOLO(POSE_MODEL)
hand_model = YOLO(HAND_MODEL)

# MediaPipe грузим аккуратно: если не установлен — работаем на точках YOLO
MP_OK = False
hand_landmarker = None
mp = None
try:
    import mediapipe as mp_mod
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    mp = mp_mod
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_TASK),
        num_hands=2,
        min_hand_detection_confidence=MP_MIN_HAND_CONF,
    )
    hand_landmarker = mp_vision.HandLandmarker.create_from_options(options)
    MP_OK = True
except Exception as exc:  # noqa: BLE001
    print("[!] MediaPipe не загрузился:", exc)
    print("    работаем на точках YOLO; проверь: pip install mediapipe и HAND_TASK")

# --- классификатор букв (дактиль): три модели в ансамбле ---
hand_models = []            # LSTM без признаков тела (93)
hand_cfg = None
body_models = []            # LSTM с положением кисти относительно тела/лица (111)
body_cfg = None
trf_models = []             # Transformer patch=1 (111)
trf_cfg = None
trf2_models = []            # Transformer patch=2 (111, быстрее)
trf2_cfg = None
letter_labels = []          # 33 буквы
letter_cfg = None           # {"frames": ...}
LETTER_LAST = ("—", 0.0)    # текущая буква и уверенность (для HUD и автотестов)
LETTER_TOP3 = []            # [(буква, вероятность), ...]
LETTER_PENDING = ("", 0.0)  # кандидат, ещё НЕ засчитанный в слово
WORD_ASSEMBLER = {"tokens": [], "assembling": "", "final": ""}  # для HUD/тестов


body_hard_models = []


def load_letters():
    """Загрузить модели ансамбля; если весов нет — выключаем распознавание."""
    global letter_labels, letter_cfg, hand_models, hand_cfg, body_models, body_cfg
    global trf_models, trf_cfg, trf2_models, trf2_cfg
    global body_hard_models
    hand_models, hand_cfg = [], None
    body_models, body_cfg = [], None
    body_hard_models = []
    trf_models, trf_cfg = [], None
    trf2_models, trf2_cfg = [], None
    for path, kind in ((LETTER_MODEL_HAND, "hand"), (LETTER_MODEL_BODY, "body"),
                       (LETTER_MODEL_BODY_HARD, "body_hard"),
                       (LETTER_MODEL_TRANSFORMER, "transformer"),
                       (LETTER_MODEL_TRANSFORMER2, "transformer2")):
        if not os.path.exists(path):
            print(f"[LETTERS] модель '{kind}' не найдена:", os.path.basename(path))
            continue
        try:
            models, labels, cfg = load_letter_model(path, LETTER_DEVICE)
        except Exception as exc:  # noqa: BLE001
            print(f"[LETTERS] модель '{kind}' не загрузилась:", exc)
            continue
        if kind == "hand":
            hand_models, hand_cfg = models, cfg
        elif kind == "body":
            body_models, body_cfg = models, cfg
        elif kind == "body_hard":
            body_hard_models = models
        elif kind == "transformer":
            trf_models, trf_cfg = models, cfg
        else:
            trf2_models, trf2_cfg = models, cfg
        if not letter_labels:
            letter_labels = labels
    if not letter_labels:
        print("[LETTERS] моделей букв нет — распознавание выключено (см. train.py)")
        letter_cfg = None
        return
    letter_cfg = trf2_cfg or trf_cfg or body_cfg or hand_cfg
    print(f"[LETTERS] буквы: кисть {len(hand_models)} + тело {len(body_models)} + "
          f"тело-дообуч {len(body_hard_models)} + trf1 {len(trf_models)} + "
          f"trf2 {len(trf2_models)} сетей "
          f"(используем {LETTER_NETS_HAND}/{LETTER_NETS_BODY}/{LETTER_NETS_BODY_HARD}/"
          f"{LETTER_NETS_TRANSFORMER}/{LETTER_NETS_TRANSFORMER2}), "
          f"окно {letter_cfg['frames']} кадров")


load_letters()


# =-=-=-=-=-=-=-=-=-=-=-= ОСВЕЩЕНИЕ КАДРА =-=-=-=-=-=-=-=-=-=-=--=
def brighten(frame):
    """Осветлить ТОЛЬКО тёмный кадр и максимально дёшево.

    Яркий кадр -> возвращаем как есть (~0.1 мс).
    Тёмный кадр -> гамма по готовой таблице (cv2.LUT ~0.5 мс).
    CLAHE — опция, по умолчанию выключен (он стоил 7-12 мс на кадр).
    """
    if not BRIGHTEN:
        return frame
    # проверка яркости по каждому 8-му пикселю (в 64 раза меньше считать)
    gray = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) >= DARK_LEVEL:
        return frame
    frame = cv2.LUT(frame, GAMMA_LUT)
    if USE_CLAHE:
        global CLAHE
        if CLAHE is None:
            CLAHE = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = CLAHE.apply(l)
        frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return frame


# =-=-=-=-=-=-=-=-=-=-=-= ГЕОМЕТРИЯ =-=-=-=-=-=-=-=-=-=-=--=
def box_iou(a, b):
    """Пересечение двух боксов (IoU) — для связки детекций и сглаживания."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def points_box(kpts):
    """Бокс по 21 точке (когда руку нашёл MediaPipe, а наш детектор — нет)."""
    k = np.asarray(kpts, np.float32)[:, :2]
    return np.array([k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()])


def bone_cost(kpts):
    """Средняя длина кости в долях ладони: у перепутанных точек цифра больше."""
    k = kpts[:, :2]
    unit = math.hypot(k[9][0] - k[0][0], k[9][1] - k[0][1]) + 1e-6
    total = 0.0
    count = 0
    for bones in list(HAND_BONES.values()) + [PALM_BONES]:
        for a, b in bones:
            total += math.hypot(k[a][0] - k[b][0], k[a][1] - k[b][1])
            count += 1
    return total / count / unit


def fix_flip(kpts):
    """Для точек YOLO: переставить обратно, если веса обучены с битым flip_idx."""
    if not FLIP_FIX:
        return kpts
    swapped = kpts[BAD_FLIP_IDX]
    if bone_cost(swapped) < bone_cost(kpts) * 0.98:
        return swapped
    return kpts


def plausible(kpts, box):
    """Похож ли скелет на руку — иначе не рисуем «мессиво» из точек."""
    if kpts is None:
        return False
    k = np.asarray(kpts, np.float32)[:, :2]
    if not np.isfinite(k).all():
        return False
    palm = math.hypot(k[9][0] - k[0][0], k[9][1] - k[0][1])
    if palm < 4:                       # рука слишком далеко/мала
        return False
    cost = bone_cost(np.asarray(kpts, np.float32))
    if not (0.30 < cost < 0.95):       # кости вытянуты/сломаны — не рука
        return False
    bx1, by1, bx2, by2 = box
    margin = max(bx2 - bx1, by2 - by1) * 0.9
    if (k[:, 0].min() < bx1 - margin or k[:, 0].max() > bx2 + margin
            or k[:, 1].min() < by1 - margin or k[:, 1].max() > by2 + margin):
        return False                   # точки улетели от бокса
    return True


# =-=-=-=-=-=-=-=-=-=-=-= ДЕТЕКЦИЯ =-=-=-=-=-=-=-=-=-=-=--=
def detect_hand_boxes(frame):
    """Наш YOLO: боксы кистей + собственные точки (запасной вариант)."""
    result = hand_model(frame, imgsz=HANDS_IMGSZ, conf=HAND_CONF, iou=0.6, max_det=4,
                        verbose=False, device=DEVICE, **half_kwargs())[0]
    boxes = []
    if result.boxes is None or len(result.boxes) == 0:
        return boxes
    for i in range(len(result.boxes)):
        conf = float(result.boxes.conf[i])
        if conf < HAND_CONF:
            continue
        kpts = None
        if result.keypoints is not None and i < len(result.keypoints.data):
            kpts = fix_flip(result.keypoints.data[i].cpu().numpy())
        boxes.append({"box": result.boxes.xyxy[i].cpu().numpy(), "conf": conf, "kpts": kpts})
    return boxes












#=-==-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=----=-







def detect_mp_hands(frame):
    """MediaPipe на полном кадре: 21 точка + подпись левая/правая."""
    if not MP_OK:
        return []
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = hand_landmarker.detect(mp_image)
    hands = []
    if not result.hand_landmarks:
        return hands
    for i, landmarks in enumerate(result.hand_landmarks):
        pts = np.array([[lm.x * w, lm.y * h, 1.0] for lm in landmarks], np.float32)
        label, score = "?", 0.0
        if result.handedness and i < len(result.handedness) and result.handedness[i]:
            hand_side = result.handedness[i][0]
            label = hand_side.display_name or "?"
            score = float(hand_side.score)
        if MP_SWAP_HANDS:              # на зеркальном кадре стороны перепутаны
            if label == "Left":
                label = "RIGHT"
            elif label == "Right":
                label = "LEFT"
        hands.append({"kpts": pts, "label": label, "score": score, "box": points_box(pts)})
    return hands


def combine_hands(boxes, mp_hands, boxes_fresh=False):
    """Связать боксы нашего детектора с точками MediaPipe.

    boxes_fresh: боксы получены в ТЕКУЩЕМ кадре. «Задержанные» боксы без точек
    не рисуем — иначе на экране остаётся висящий в воздухе скелет.
    """
    hands = []
    used = set()

    # 1) руки MediaPipe -> ищем к ним ближайший бокс нашего детектора
    for mp_hand in mp_hands:
        best_i, best_iou = -1, 0.15
        for i, det in enumerate(boxes):
            if i in used:
                continue
            iou = box_iou(mp_hand["box"], det["box"])
            if iou > best_iou:
                best_i, best_iou = i, iou
        if best_i >= 0:
            used.add(best_i)
            det = boxes[best_i]
            hands.append({"box": det["box"], "conf": det["conf"], "kpts": mp_hand["kpts"],
                          "label": mp_hand["label"], "src": "YOLO+MP",
                          "score": mp_hand["score"]})
        else:
            # наш детектор не нашёл — всё равно показываем кисть по MediaPipe
            hands.append({"box": mp_hand["box"], "conf": mp_hand["score"],
                          "kpts": mp_hand["kpts"], "label": mp_hand["label"],
                          "src": "MP", "score": mp_hand["score"]})

    # 2) боксы, к которым не нашлось точек MediaPipe — пробуем точки YOLO
    for i, det in enumerate(boxes):
        if i in used or not boxes_fresh:
            continue
        if plausible(det["kpts"], det["box"]):
            hands.append({"box": det["box"], "conf": det["conf"], "kpts": det["kpts"],
                          "label": "?", "src": "YOLO", "score": det["conf"]})
        else:
            hands.append({"box": det["box"], "conf": det["conf"], "kpts": None,
                          "label": "?", "src": "-", "score": det["conf"]})
    return hands


def detect_body(frame):
    """Скелет тела. Как в 12345.py: рисуем то, что вернула модель."""
    result = pose_model(frame, imgsz=POSE_IMGSZ, conf=POSE_CONF, max_det=1,
                        verbose=False, device=DEVICE, **half_kwargs())[0]
    if result.keypoints is None or len(result.keypoints.data) == 0:
        return None
    kpts = result.keypoints.data[0].cpu().numpy()
    if BODY_MIN_BOX_CONF > 0 or BODY_MIN_POINTS > 0:
        box_conf = 0.0
        if result.boxes is not None and len(result.boxes):
            box_conf = float(result.boxes.conf[0])
        good_points = int((kpts[:, 2] > 0.5).sum())
        if box_conf < BODY_MIN_BOX_CONF or good_points < BODY_MIN_POINTS:
            return None
    return kpts


# =-=-=-=-=-=-=-=-=-=-=-= СГЛАЖИВАНИЕ РУК =-=-=-=-=-=-=-=-=-=-=--=
def smooth_points(prev, kpts):
    """EMA для кисти: стоит — сильнее, двигается — слабее (меньше отстаём)."""
    if prev is None:
        return kpts
    palm = math.hypot(kpts[9][0] - kpts[0][0], kpts[9][1] - kpts[0][1]) + 1e-6
    motion = 0.0
    for i in range(21):
        motion += math.hypot(kpts[i][0] - prev[i][0], kpts[i][1] - prev[i][1])
    motion = motion / 21 / palm
    if motion > SNAP_LEVEL:
        # резкий скачок (рука появилась в другом месте) — старый скелет не тянем
        return kpts
    alpha = SMOOTH_STILL if motion < MOTION_LEVEL else SMOOTH_MOVE
    return alpha * prev + (1.0 - alpha) * kpts


def smooth_hands(prev_hands, hands):
    """Сгладить каждую кисть относительно той же кисти в прошлом кадре."""
    if not prev_hands:
        return hands
    for hand in hands:
        if hand["kpts"] is None:
            continue
        best, best_iou = None, 0.2
        for prev in prev_hands:
            if prev["kpts"] is None:
                continue
            iou = box_iou(hand["box"], prev["box"])
            if iou > best_iou:
                best, best_iou = prev, iou
        if best is not None:
            hand["kpts"] = smooth_points(best["kpts"], hand["kpts"])
    return hands


# =-=-=-=-=-=-=-=-=-=-=-= СГЛАЖИВАНИЕ СКЕЛЕТА ТЕЛА =-=-=-=-=-=-=-=-=-=-=--=
def body_scale(kpts):
    """Масштаб тела: ширина плеч (5-6), иначе плечо-бедро, иначе 1.0."""
    if kpts[5, 2] > 0.3 and kpts[6, 2] > 0.3:
        return math.hypot(kpts[5][0] - kpts[6][0], kpts[5][1] - kpts[6][1]) + 1e-6
    if kpts[5, 2] > 0.3 and kpts[11, 2] > 0.3:
        return math.hypot(kpts[5][0] - kpts[11][0], kpts[5][1] - kpts[11][1]) + 1e-6
    return 1.0


def smooth_damp(current, target, velocity, smooth_time, dt):
    """SmoothDamp: плавно догоняет цель, но БЕЗ постоянного отставания.

    EMA всегда отстаёт от движущейся цели (лаг = скорость * alpha/(1-alpha)).
    SmoothDamp разгоняется до скорости цели, поэтому в установившемся движении
    отставания почти нет. Формула из Unity Mathf.SmoothDamp, векторно для 17 точек.
    """
    omega = 2.0 / max(smooth_time, 1e-3)
    x = omega * dt
    expo = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
    change = current - target
    temp = (velocity + omega * change) * dt
    new_velocity = (velocity - omega * temp) * expo
    new_pos = target + (change + temp) * expo
    return new_pos.astype(np.float32), new_velocity.astype(np.float32)


def follow_body(state, kpts, dt):
    """Вести нарисованный скелет за детекцией: плавно И без отставания.

    1) SmoothDamp убирает дрожание модели (остаточный лаг ~ v * BODY_SMOOTH_TIME);
    2) BODY_LEAD компенсирует этот лаг: pos + сглаженная_скорость * BODY_LEAD;
    3) BODY_VEL_ALPHA сглаживает саму скорость (иначе упреждение дрожит);
    4) резкий скачок (человек переоткрылся в другом месте) — мгновенный перескок.
    """
    target = kpts[:, :2].astype(np.float32).copy()
    conf = kpts[:, 2]

    if state["pos"] is None:
        state["pos"] = target.copy()
        state["vel"] = np.zeros_like(target)
        state["vel_disp"] = np.zeros_like(target)
    else:
        jump = np.mean(np.linalg.norm(target - state["pos"], axis=1)) / body_scale(kpts)
        if jump > BODY_SNAP_LEVEL:
            state["pos"] = target.copy()
            state["vel"][:] = 0.0
            state["vel_disp"][:] = 0.0
        else:
            # точки, которых модель не видит (conf=0), не тянем в (0,0)
            mask = conf > 0.1
            target[~mask] = state["pos"][~mask]

            state["pos"], state["vel"] = smooth_damp(
                state["pos"], target, state["vel"], BODY_SMOOTH_TIME, dt)

            # сглаженная скорость — для компенсации отставания
            state["vel_disp"] = (BODY_VEL_ALPHA * state["vel_disp"]
                                 + (1.0 - BODY_VEL_ALPHA) * state["vel"])

    out = kpts.copy()
    out[:, :2] = state["pos"] + BODY_LEAD * state["vel_disp"]
    return out


# =-=-=-=-=-=-=-=-=-=-=-= ОТРИСОВКА =-=-=-=-=-=-=-=-=-=-=--=
def draw_body(frame, kpts):
    """Скелет тела как в 12345.py: линии + точки с номерами COCO."""
    if kpts is None:
        return
    for a, b in POSE_LINES:
        if kpts[a, 2] > 0.3 and kpts[b, 2] > 0.3:
            cv2.line(frame, (int(kpts[a][0]), int(kpts[a][1])),
                     (int(kpts[b][0]), int(kpts[b][1])), (0, 200, 255), 2)
    for idx in POSE_POINTS:
        px, py, conf = kpts[idx]
        if px <= 0 or py <= 0:
            continue
        color = (0, 0, 255) if conf < 0.5 else (0, 255, 255)
        cv2.circle(frame, (int(px), int(py)), 5, color, -1)
        cv2.putText(frame, f"{idx}", (int(px) + 6, int(py) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_hand(frame, hand):
    """Тонкие кости + маленькие точки + подпись: рука, уверенность, источник."""
    box = hand["box"]
    kpts = hand["kpts"]
    x1, y1, x2, y2 = [int(v) for v in box]
    color = SRC_COLORS.get(hand["src"], SRC_COLORS["-"])

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    cv2.putText(frame, f"{hand['label']} {hand['conf']:.2f} {hand['src']}",
                (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    if kpts is None:
        return

    # толщина линий и радиус точек зависят от размера кисти (но ограничены)
    size = max(box[2] - box[0], box[3] - box[1])
    thickness = max(1, min(3, int(round(size * 0.010))))
    radius = max(1, min(4, int(round(size * 0.013))))

    for a, b in PALM_BONES:
        cv2.line(frame, (int(kpts[a][0]), int(kpts[a][1])),
                 (int(kpts[b][0]), int(kpts[b][1])), PALM_COLOR, thickness)
    for finger, bones in HAND_BONES.items():
        for a, b in bones:
            cv2.line(frame, (int(kpts[a][0]), int(kpts[a][1])),
                     (int(kpts[b][0]), int(kpts[b][1])), FINGER_COLORS[finger], thickness)
    for i in range(21):
        cv2.circle(frame, (int(kpts[i][0]), int(kpts[i][1])), radius, JOINT_COLOR, -1)
    for finger, tip in (("thumb", 4), ("index", 8), ("middle", 12), ("ring", 16), ("pinky", 20)):
        cv2.circle(frame, (int(kpts[tip][0]), int(kpts[tip][1])),
                   radius + 1, FINGER_COLORS[finger], -1)


def draw_hud(frame, fps, n_hands, points_mode, extra=None):
    """Строка состояния сверху: FPS, число рук, откуда точки."""
    text = f"FPS {fps:.1f}  hands {n_hands}  points:{points_mode}"
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if extra:
        cv2.putText(frame, extra, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)




# =-=-=-=-=-=-=-=-=-=-=-= РАСПОЗНАВАНИЕ БУКВ (ДАКТИЛЬ) =-=-=-=-=-=-=-=-=-=-=--=
FACE_POINTS = [0, 1, 2, 3, 4]      # нос, глаза, уши (COCO)


FACE_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "models", "blaze_face_short_range.tflite")
FACE_LANDMARK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "models", "face_landmarker.task")
_FACE_CASCADE = None
_FACE_DETECTOR = None
_FACE_DETECTOR_FAILED = False
_FACE_LANDMARKER = None
_FACE_LANDMARKER_FAILED = False


def get_face_cascade():
    """Haar-каскад лиц OpenCV (fallback, если MediaPipe FaceDetector недоступен)."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            path = os.path.join(cv2.data.haarcascades,
                                "haarcascade_frontalface_default.xml")
            _FACE_CASCADE = cv2.CascadeClassifier(path)
            if _FACE_CASCADE.empty():
                _FACE_CASCADE = False
        except Exception:  # noqa: BLE001
            _FACE_CASCADE = False
    return _FACE_CASCADE


def get_face_detector():
    """MediaPipe FaceDetector (надёжнее и быстрее Haar)."""
    global _FACE_DETECTOR, _FACE_DETECTOR_FAILED
    if _FACE_DETECTOR is not None or _FACE_DETECTOR_FAILED:
        return _FACE_DETECTOR
    if not (MP_OK and os.path.exists(FACE_MODEL_PATH)):
        _FACE_DETECTOR_FAILED = True
        return None
    try:
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            min_detection_confidence=0.4)
        _FACE_DETECTOR = mp_vision.FaceDetector.create_from_options(options)
    except Exception as exc:  # noqa: BLE001
        print("[!] FaceDetector не загрузился:", exc)
        _FACE_DETECTOR_FAILED = True
        _FACE_DETECTOR = None
    return _FACE_DETECTOR


def get_face_landmarker():
    """MediaPipe FaceLandmarker: 468 точек мимики для word-head."""
    global _FACE_LANDMARKER, _FACE_LANDMARKER_FAILED
    if _FACE_LANDMARKER is not None or _FACE_LANDMARKER_FAILED:
        return _FACE_LANDMARKER
    if not (MP_OK and os.path.exists(FACE_LANDMARK_PATH)):
        _FACE_LANDMARKER_FAILED = True
        return None
    try:
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=FACE_LANDMARK_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        _FACE_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(options)
    except Exception as exc:  # noqa: BLE001
        print("[!] FaceLandmarker не загрузился:", exc)
        _FACE_LANDMARKER_FAILED = True
        _FACE_LANDMARKER = None
    return _FACE_LANDMARKER


def detect_face_landmarks(frame):
    """468 точек мимики (x,y,z, 0..1) или None. Вызывать не каждый кадр."""
    landmarker = get_face_landmarker()
    if landmarker is None:
        return None
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=np.ascontiguousarray(rgb))
        result = landmarker.detect(mp_img)
        if not result.face_landmarks:
            return None
        pts = np.asarray([[p.x, p.y, p.z] for p in result.face_landmarks[0]],
                         np.float32)
        return pts if pts.shape[0] >= 468 else None
    except Exception:  # noqa: BLE001
        return None


def detect_faces(frame):
    """Быстрый поиск лиц. Возвращает список расширенных боксов (x1,y1,x2,y2)."""
    out = []
    detector = get_face_detector()
    if detector is not None:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb))
            result = detector.detect(mp_img)
            for det in result.detections:
                bb = det.bounding_box
                x, y = float(bb.origin_x), float(bb.origin_y)
                bw, bh = float(bb.width), float(bb.height)
                pad = 0.35
                out.append((x - bw * pad, y - bh * pad,
                            x + bw * (1 + pad), y + bh * (1 + pad)))
            return out
        except Exception:  # noqa: BLE001
            pass
    cascade = get_face_cascade()
    if not cascade:
        return []
    try:
        scale = 4
        small = cv2.cvtColor(frame[::scale, ::scale], cv2.COLOR_BGR2GRAY)
        boxes = cascade.detectMultiScale(small, scaleFactor=1.15, minNeighbors=4,
                                        minSize=(24, 24))
        for (x, y, bw, bh) in boxes:
            x, y, bw, bh = x * scale, y * scale, bw * scale, bh * scale
            pad = 0.35
            out.append((x - bw * pad, y - bh * pad,
                        x + bw * (1 + pad), y + bh * (1 + pad)))
    except Exception:  # noqa: BLE001
        return out
    return out


_HAND_CROP_NET = None
_HAND_CROP_FAILED = False


class HandCropNet(nn.Module):
    """CNN «рука / не рука» по кропу 64x64 (та же архитектура, что при обучении)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def get_hand_crop_net():
    """Загрузить классификатор кропов (если файла нет — вернуть None)."""
    global _HAND_CROP_NET, _HAND_CROP_FAILED
    if _HAND_CROP_NET is not None or _HAND_CROP_FAILED:
        return _HAND_CROP_NET
    if not os.path.exists(HAND_CROP_MODEL):
        _HAND_CROP_FAILED = True
        return None
    try:
        ckpt = torch.load(HAND_CROP_MODEL, map_location="cpu", weights_only=False)
        net = HandCropNet()
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _HAND_CROP_NET = net
        print(f"[HAND] классификатор кропов загружен (порог "
              f"{ckpt['config'].get('threshold', HAND_CROP_THRESHOLD):.2f})")
    except Exception as exc:  # noqa: BLE001
        print("[HAND] классификатор кропов не загрузился:", exc)
        _HAND_CROP_FAILED = True
        _HAND_CROP_NET = None
    return _HAND_CROP_NET


def hand_crop_prob(frame, box):
    """Вероятность, что в боксе рука (а не лицо/фон). None, если модели нет."""
    net = get_hand_crop_net()
    if net is None or frame is None or box is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    side = max(x2 - x1, y2 - y1) * 1.3
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    x1 = int(max(0, cx - side / 2)); y1 = int(max(0, cy - side / 2))
    x2 = int(min(w, cx + side / 2)); y2 = int(min(h, cy + side / 2))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = cv2.resize(frame[y1:y2, x1:x2], (64, 64))
    arr = crop[..., ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)[None]
    with torch.inference_mode():
        prob = float(torch.sigmoid(net(tensor))[0])
    return prob


def face_region_from_body(body):
    """Приблизительная область лица по точкам позы -> (x1, y1, x2, y2) или None."""
    if body is None:
        return None
    b = np.asarray(body, np.float32)
    if b.ndim != 2 or b.shape[0] < 5:
        return None
    pts = b[FACE_POINTS, :2]
    conf = b[FACE_POINTS, 2] if b.shape[1] > 2 else np.ones(5, np.float32)
    ok = (conf > 0.3) & np.isfinite(pts).all(axis=1)
    if ok.sum() < 2:
        return None
    xs, ys = pts[ok, 0], pts[ok, 1]
    if xs.max() - xs.min() < 5 or ys.max() - ys.min() < 5:
        return None
    cx, cy = (xs.max() + xs.min()) / 2.0, (ys.max() + ys.min()) / 2.0
    fw = max((xs.max() - xs.min()) * 2.4, 90.0)
    fh = max((ys.max() - ys.min()) * 2.8, 105.0)
    return (cx - fw / 2, cy - fh / 2, cx + fw / 2, cy + fh / 2)


def _box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_overlap_ratio(box, region):
    """Какая доля площади box попала в region (0..1)."""
    x1 = max(box[0], region[0]); y1 = max(box[1], region[1])
    x2 = min(box[2], region[2]); y2 = min(box[3], region[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return inter / area


def letter_hand_candidates(hands, body=None, faces=(), frame=None, keep_box=None):
    """Отфильтровать руки для дактиля (без выбора «лучшей»).

    `keep_box` — бокс уже зафиксированной рабочей руки. Если она подтверждена
    MediaPipe и просто оказалась у лица, не отбрасываем её face-veto: иначе
    буквы у лица (Д/Я/Ц) будут «прыгать» на вторую руку.
    """
    candidates = [h for h in hands if h.get("kpts") is not None]
    if not candidates:
        return []
    regions = []
    body_face = face_region_from_body(body)
    if body_face is not None:
        regions.append(body_face)
    if FACE_VETO:
        regions.extend(list(faces))
    if not regions:
        return candidates

    kept = []
    for h in candidates:
        box = h.get("box")
        veto = False
        if box is not None:
            cx, cy = _box_center(box)
            for region in regions:
                inside = region[0] <= cx <= region[2] and region[1] <= cy <= region[3]
                if inside and _box_overlap_ratio(box, region) > 0.35:
                    veto = True
                    break
        if veto:
            keep_locked = (keep_box is not None and box is not None
                           and box_iou(box, keep_box) > 0.05
                           and "MP" in str(h.get("src")))
            if keep_locked:
                kept.append(h)
                continue
            if h.get("src") == "YOLO":
                continue      # YOLO-рука на лице без подтверждения MediaPipe
            # даже MediaPipe иногда «видит» лицо как руку — проверяем кроп
            prob = hand_crop_prob(frame, box)
            if prob is not None and prob < HAND_CROP_THRESHOLD:
                continue
        kept.append(h)
    return kept


def pick_letter_hand(hands, body=None, faces=(), frame=None):
    """Выбрать руку для классификатора (без памяти о предыдущей).

    Оставлено для совместимости и отладки; в приложении используется
    `letter_hand_candidates()` + `LetterHandTracker`, который не переключается
    на вторую руку от лёгкого движения.
    """
    priority = {"YOLO+MP": 3, "MP": 2, "YOLO": 1, "-": 0}
    candidates = letter_hand_candidates(hands, body=body, faces=faces, frame=frame)
    if not candidates:
        return None
    return max(candidates, key=lambda h: (priority.get(h.get("src"), 0),
                                          float(h.get("conf") or h.get("score") or 0.0)))


def update_repeat_ready(cur_letter, pose_d, now_t, last_commit_t):
    """Разрешить один повтор после реального отпускания позы и паузы.

    Уверенность модели здесь не важна: повтор не должен зависеть от того,
    насколько уверенно модель видит ту же букву. Нужно, чтобы рука заметно
    ушла от засчитанной позы и прошла короткая пауза. Возвращает True, когда
    повтор разрешён; флаг остаётся до фактического повтора.
    """
    if cur_letter is None:
        return False
    return (pose_d > REPEAT_RELEASE_TOL
            and (now_t - last_commit_t) >= REPEAT_PAUSE_SEC)


def lp_geometric_override(letter_buf, labels, probs):
    """Уточнить Л/П по сомкнутости пальцев (медиана последних кадров).

    П — указательный и средний пальцы сомкнуты (tips < 0.45 ладони),
    Л — разведены (tips > 0.75). Правило срабатывает только когда модель
    даёт Л или П и есть сильные геометрические основания.
    """
    try:
        li = labels.index("Л"); pi = labels.index("П")
    except ValueError:
        return probs
    if int(np.argmax(probs)) not in (li, pi):
        return probs
    vals = []
    for f in list(letter_buf)[-24:]:
        if f[lf.BASE_DIM] > 0.5:
            x = f[:21]; y = f[21:42]
            vals.append(float(np.hypot(x[8] - x[12], y[8] - y[12])))
    if len(vals) < 3:
        return probs
    tips = float(np.median(vals))
    out = probs.astype(np.float32).copy()
    top1 = int(np.argmax(out))
    s_pair = float(out[li] + out[pi])
    if top1 == li and tips < LP_CLOSED_TIPS:
        out[li] = s_pair * 0.1
        out[pi] = s_pair * 0.9
    elif top1 == pi and tips > LP_SPREAD_TIPS:
        out[li] = s_pair * 0.9
        out[pi] = s_pair * 0.1
    return out


def draw_letters_hud(frame, letter, conf, top3=(), pending=""):
    """Показать распознанную букву справа сверху и топ-3 альтернатив.

    `letter` — верхняя буква модели; `pending` — кандидат, который ещё НЕ
    засчитан в слово (показываем отдельно, чтобы не путать с засчитанным).
    """
    _, w = frame.shape[:2]
    x = max(20, w - 150)
    active = conf >= LETTER_CONF_SHOW and letter != "—"
    color = (80, 220, 80) if active else (170, 170, 170)
    cv2.putText(frame, letter, (x, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.4, color, 4)
    cv2.putText(frame, f"{conf:.2f}", (x + 6, 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, color, 2, cv2.LINE_AA)
    if pending and pending != letter:
        cv2.putText(frame, f"…{pending}", (x, 168), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 220, 255), 2, cv2.LINE_AA)
    y0 = 200 if (pending and pending != letter) else 175
    for i, (lab, p) in enumerate(top3[:LETTER_TOP]):
        cv2.putText(frame, f"{i + 1}. {lab} {p:.2f}", (x - 30, y0 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)


# =-=-=-=-=-=-=-=-=-=-=-= НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ =-=-=-=-=-=-=-=-=-=-=--=
def load_input_speed():
    """Скорость ввода из settings_user.json (по умолчанию 1.0)."""
    try:
        with open(USER_SETTINGS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return float(np.clip(float(data.get("input_speed", 1.0)),
                             INPUT_SPEED_MIN, INPUT_SPEED_MAX))
    except Exception:  # noqa: BLE001
        return 1.0


def save_input_speed(speed):
    """Сохранить скорость ввода."""
    try:
        data = {}
        if os.path.exists(USER_SETTINGS_PATH):
            with open(USER_SETTINGS_PATH, encoding="utf-8") as f:
                data = json.load(f)
        data["input_speed"] = round(float(speed), 2)
        with open(USER_SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    except Exception as exc:  # noqa: BLE001
        print("[SETTINGS] не сохранилось:", exc)


# =-=-=-=-=-=-=-=-=-=-=-= ТЕКСТ (КИРИЛЛИЦА) И СБОРКА СЛОВ =-=-=-=-=-=-=-=-=-=-=--=
FONT_PATHS = [
    os.environ.get("RSL_FONT", ""),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arialbd.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeuib.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
_font_cache = {}
_text_cache = {}


def _font(size):
    """Шрифт нужного размера (кешируется)."""
    if size in _font_cache:
        return _font_cache[size]
    font = None
    if PIL_OK:
        for path in FONT_PATHS:
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:  # noqa: BLE001
                    pass
    _font_cache[size] = font
    return font


def render_text_rgba(text, size, color):
    """Отрисовать текст в RGBA-массив (кеш по тексту/размеру/цвету)."""
    key = (text, size, tuple(color))
    if key in _text_cache:
        return _text_cache[key]
    if not PIL_OK:
        return None
    font = _font(size)
    if font is None:
        return None
    dummy = Image.new("RGBA", (8, 8))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    pad = 6
    w = max(2, bbox[2] - bbox[0] + 2 * pad)
    h = max(2, bbox[3] - bbox[1] + 2 * pad)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), text, font=font,
                             fill=tuple(color) + (255,))
    arr = np.array(img)
    if len(_text_cache) > 96:
        _text_cache.clear()
    _text_cache[key] = arr
    return arr


def blit_text(frame, text, center=None, size=48, color=(255, 255, 255)):
    """Наложить текст на кадр (кириллица через PIL, с fallback на cv2)."""
    if not text:
        return
    arr = render_text_rgba(text, size, color)
    h, w = frame.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    if arr is None:                     # fallback: OpenCV (без гарантии кириллицы)
        cv2.putText(frame, text, (max(2, int(center[0] - len(text) * size * 0.25)),
                                  int(center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, size / 34.0, color, 2, cv2.LINE_AA)
        return
    ah, aw = arr.shape[:2]
    x = int(center[0] - aw / 2)
    y = int(center[1] - ah / 2)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + aw), min(h, y + ah)
    if x1 <= x0 or y1 <= y0:
        return
    sub = arr[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1.0 - alpha)
                           + sub[..., :3].astype(np.float32) * alpha).astype(np.uint8)


def draw_word_hud(frame, message, assembling, final_word, final_age, pending=""):
    """По центру: собираемое слово серым, готовое — зелёным; сверху — вся фраза.

    `pending` — кандидат, который ещё НЕ засчитан. Показываем его отдельно
    (жёлтым над словом), чтобы он не выглядел частью слова и не «исчезал» из него.
    """
    h, w = frame.shape[:2]
    if message:
        blit_text(frame, message, center=(w // 2, int(h * 0.24)), size=30,
                  color=(235, 235, 235))
    if assembling:
        blit_text(frame, assembling + "_", center=(w // 2, h // 2), size=110,
                  color=(165, 165, 165))
    elif pending:
        blit_text(frame, "_", center=(w // 2, h // 2), size=110,
                  color=(165, 165, 165))
    elif final_word and final_age < WORD_FINAL_HOLD_SEC:
        blit_text(frame, final_word, center=(w // 2, h // 2), size=110,
                  color=(80, 220, 80))
    if pending:
        blit_text(frame, "… " + pending, center=(w // 2, h // 2 - 88),
                  size=44, color=(0, 220, 255))


# =-=-=-=-=-=-=-=-=-=-=-= ЗАПИСЬ «ТОЛЬКО СКЕЛЕТ НА БЕЛОМ ФОНЕ» =-=-=-=-=-=-=-=-=-=-=--=
def render_skeleton_frame(shape, body=None, hands=()):
    """Кадр для записи: белый фон и ТОЛЬКО скелет — без камеры, боксов, подписей и HUD.

    shape — размер кадра камеры (h, w[, c]); разрешение записи совпадает с окном.
    """
    h, w = shape[:2]
    canvas = np.full((h, w, 3), REC_BG, dtype=np.uint8)
    if body is not None:
        draw_body_ink(canvas, body)
    for hand in hands:
        if hand.get("kpts") is not None:
            draw_hand_ink(canvas, hand)
    return canvas


def draw_body_ink(canvas, kpts):
    """Скелет тела для белого фона: линии + точки, без номеров COCO."""
    for a, b in POSE_LINES:
        if kpts[a, 2] > 0.3 and kpts[b, 2] > 0.3:
            cv2.line(canvas, (int(kpts[a][0]), int(kpts[a][1])),
                     (int(kpts[b][0]), int(kpts[b][1])), INK_BODY, 3, cv2.LINE_AA)
    for idx in POSE_POINTS:
        px, py, conf = kpts[idx]
        if px <= 0 or py <= 0:
            continue
        if conf < 0.5:
            cv2.circle(canvas, (int(px), int(py)), 4, INK_BODY_JOINT_WEAK, 1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (int(px), int(py)), 5, INK_BODY_JOINT, -1, cv2.LINE_AA)


def draw_hand_ink(canvas, hand):
    """Кисть для белого фона: только кости и суставы (без рамки и подписи)."""
    kpts = hand["kpts"]
    box = hand["box"]
    size = max(box[2] - box[0], box[3] - box[1])
    thickness = max(2, min(4, int(round(size * 0.012))))
    radius = max(2, min(5, int(round(size * 0.015))))

    for a, b in PALM_BONES:
        cv2.line(canvas, (int(kpts[a][0]), int(kpts[a][1])),
                 (int(kpts[b][0]), int(kpts[b][1])), INK_PALM, thickness + 1, cv2.LINE_AA)
    for finger, bones in HAND_BONES.items():
        for a, b in bones:
            cv2.line(canvas, (int(kpts[a][0]), int(kpts[a][1])),
                     (int(kpts[b][0]), int(kpts[b][1])), INK_FINGERS[finger],
                     thickness, cv2.LINE_AA)
    for i in range(21):
        cv2.circle(canvas, (int(kpts[i][0]), int(kpts[i][1])), radius,
                   INK_JOINT, -1, cv2.LINE_AA)
    for finger, tip in (("thumb", 4), ("index", 8), ("middle", 12), ("ring", 16), ("pinky", 20)):
        cv2.circle(canvas, (int(kpts[tip][0]), int(kpts[tip][1])),
                   radius + 1, INK_FINGERS[finger], -1, cv2.LINE_AA)


class SkeletonRecorder:
    """Пишет видео «только скелет на белом фоне»: start() -> write() -> stop().

    Белый кадр рисуем отдельно (render_skeleton_frame), поэтому камера
    в файл не попадает ни одним пикселем.
    """

    def __init__(self, out_dir=None):
        self.out_dir = out_dir or REC_DIR
        self.writer = None
        self.path = None
        self.size = None          # (ширина, высота) файла — всегда чётные
        self.fps = float(REC_FPS)
        self.frames = 0
        self.t0 = 0.0

    @property
    def active(self):
        """Идёт ли запись прямо сейчас."""
        return self.writer is not None

    def elapsed(self):
        """Сколько секунд уже пишется (0, если запись не идёт)."""
        return time.perf_counter() - self.t0 if self.active else 0.0

    def start(self, frame_shape, fps=None, out_dir=None, base_name=None):
        """Начать запись. frame_shape — форма кадра камеры (h, w, 3).

        out_dir/base_name — куда и с каким именем писать (для папки сессии
        координат пишем preview.mp4; по умолчанию — records/skeleton_<дата>.mp4).
        """
        if self.active:
            return self.path
        w, h = int(frame_shape[1]), int(frame_shape[0])
        # некоторые кодеки падают на нечётных размерах — режем по пикселю
        self.size = (max(2, w - w % 2), max(2, h - h % 2))
        self.fps = float(fps or REC_FPS)

        out_dir = out_dir or self.out_dir
        os.makedirs(out_dir, exist_ok=True)
        stem = base_name or ("skeleton_" + time.strftime("%Y%m%d_%H%M%S"))
        base = os.path.join(out_dir, stem)

        # кодеки пробуем по очереди: mp4v работает почти везде, дальше — запасные
        attempts = [(REC_CODEC, ".mp4"), ("avc1", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")]
        for codec, ext in attempts:
            path = base + ext
            n = 2
            while os.path.exists(path):        # не затираем запись, начатую в ту же секунду
                path = f"{base}_{n}{ext}"
                n += 1
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec),
                                     self.fps, self.size)
            if writer.isOpened():
                self.writer, self.path = writer, path
                break
            writer.release()
        if self.writer is None:
            raise RuntimeError("не удалось открыть VideoWriter (попробуй другой REC_CODEC)")

        self.frames = 0
        self.t0 = time.perf_counter()
        print(f"[REC] старт: {self.path}  {self.size[0]}x{self.size[1]} @ {self.fps:.1f} fps")
        return self.path

    def write(self, frame):
        """Дописать кадр (только белый фон со скелетом)."""
        if not self.active:
            return
        h, w = self.size[1], self.size[0]
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = frame[:h, :w]              # нечётный размер — обрезали 1 пиксель
        self.writer.write(np.ascontiguousarray(frame))
        self.frames += 1

    def stop(self):
        """Закрыть файл. Возвращает путь к сохранённому видео (или None)."""
        if not self.active:
            return None
        self.writer.release()
        self.writer = None
        path, seconds, frames = self.path, time.perf_counter() - self.t0, self.frames
        self.path = None
        print(f"[REC] стоп: {path}  {frames} кадров, {seconds:.1f} с")
        return path


def rec_fps_for(fps):
    """Частота записи: по реальному FPS цикла, чтобы видео шло в реальном времени."""
    if not REC_FPS_MEASURED or fps <= 0.5:
        return REC_FPS
    return min(REC_FPS_MAX, max(REC_FPS_MIN, fps))


def fps_from_times(times):
    """Средний FPS по отметкам времени последних кадров (без EMA-разгона)."""
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    return (len(times) - 1) / span if span > 1e-6 else 0.0


def draw_rec_badge(frame, frames, seconds, extra=None):
    """Красный индикатор REC. Рисуется ПОСЛЕ записи кадра, в файл не попадает."""
    cv2.circle(frame, (24, 24), 7, (0, 0, 255), -1, cv2.LINE_AA)
    text = f"REC {seconds:5.1f}s  {frames}fr"
    if extra:
        text += f"  {extra}"
    cv2.putText(frame, text, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2, cv2.LINE_AA)


# =-=-=-=-=-=-=-=-=-=-=-= ОСНОВНОЙ ЦИКЛ =-=-=-=-=-=-=-=-=-=-=--=
def open_camera(source):
    """Открыть камеру (или видеофайл) и сразу попросить нужный размер кадра."""
    if source.isdigit():
        # DSHOW — самый быстрый бэкенд для вебкамеры в Windows; на других ОС — обычный
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
        cap = cv2.VideoCapture(int(source), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # не копим очередь кадров (меньше лага)
    else:
        # видеофайл: бэкенд не навязываем, DSHOW файлы не открывает
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Не открылся источник кадров: " + source)
    return cap


def print_info(args=None):
    """Вся информация о запуске в консоль."""
    print("детектор кистей (YOLO):", HAND_MODEL)
    print("точки пальцев:         ", "MediaPipe" if MP_OK else "YOLO (MediaPipe не загрузился)")
    print("мимика:                ",
          "FaceLandmarker 478" if os.path.exists(FACE_LANDMARK_PATH) else "нет")
    print("скелет:                ", POSE_MODEL, "| imgsz:", POSE_IMGSZ,
          "| каждый", POSE_EVERY, "кадр | сглаживание:", BODY_SMOOTH_TIME, "с")
    print("устройство:            ", "GPU (device=0)" if DEVICE != "cpu" else "CPU (медленно!)")
    print("зеркало:", MIRROR_FRAME, "| подписи рук меняем:", MP_SWAP_HANDS)
    print("клавиши: q/Esc — выход, f — на весь экран, b — скелет, h — кисти, "
          "g — сброс, Backspace — удалить, [ ] — скорость, "
          "T — буквы, l — метка")
    letters_on = letter_cfg is not None and (args is None or bool(args.letters))
    letters_state = "выкл"
    if letters_on:
        letters_state = f"вкл (клавиша {LETTER_KEY.upper()})"
    print(f"буквы РЖЯ:            {letters_state} | ансамбль: кисть "
          f"{LETTER_NETS_HAND} + тело {LETTER_NETS_BODY} + тело-дообуч "
          f"{LETTER_NETS_BODY_HARD} + trf1 {LETTER_NETS_TRANSFORMER} + "
          f"trf2 {LETTER_NETS_TRANSFORMER2} сетей")
    if args is not None:
        gate_state = "вкл" if bool(args.letter_gate) else "мягкий (A/B)"
        fast_state = "вкл" if bool(args.letter_fast) else "выкл"
        print(f"рабочая рука:         {args.letter_hand} | шлюз букв: {gate_state} "
              f"| быстрый путь: {fast_state}")
        word_conf = (args.word_conf if args.word_conf is not None
                     else (WORD_UNIFIED_CONF if args.unified
                           else WORD_CONF_THRESHOLD))
        word_mode = "unified" if args.unified else "old"
        if args.unified:
            word_mode += ", gate " + ("вкл" if args.word_gate else "выкл")
        print(f"слова-жесты:          {'вкл' if bool(args.words) else 'выкл'} "
              f"(порог {word_conf:.2f}, {word_mode})")
    name_state = "вкл" if (args is None or bool(args.name_fix)) else "выкл"
    print(f"коррекция имён:       {name_state} (МИМА/ЛИМА/ЯИМА -> ДИМА)")
    print(f"запись:               клавиша {REC_KEY} — старт/стоп; "
          f"видео + координаты (если включены)")
    print("сохраняю видео в:     ", os.path.abspath(REC_DIR),
          "(с включёнными координатами превью идёт в папку сессии)")
    if args is not None:
        print("координаты:           ", "вкл" if args.coords else "выкл")
        if args.coords:
            print("датасет:              ", os.path.abspath(args.dataset))
            print("режим по умолчанию:   ", args.mode,
                  "| метка:", args.label or "(спрошу при записи)")
            print("клавиши 1-3:          ", "1 word / 2 sentence / 3 dactyl")


def ask_label(default=""):
    """Спросить метку в консоли перед записью (Enter — оставить default)."""
    if not (sys.stdin and sys.stdin.isatty()):
        return default
    try:
        if default:
            prompt = f"Метка [{default}] (Enter — оставить, q — отмена): "
        else:
            prompt = "Метка слова/предложения (q — отмена): "
        value = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return ""
    if value.lower() in ("q", "й"):
        return ""
    return value or default


def copy_hands_for_record(hands):
    """Копия рук ДО сглаживания — именно её пишем в датасет."""
    out = []
    for hand in hands:
        kpts = hand.get("kpts")
        out.append({
            "kpts": None if kpts is None else np.array(kpts, np.float32, copy=True),
            "label": hand.get("label", "?"),
            "conf": float(hand.get("conf") or hand.get("score") or 0.0),
            "score": float(hand.get("score") or hand.get("conf") or 0.0),
            "src": hand.get("src", "-"),
            "visible": bool(hand.get("visible", True)),
            "track_id": int(hand.get("track_id", -1) or -1),
            "held_ms": float(hand.get("held_ms") or 0.0),
            "world": hand.get("world"),
        })
    return out


def parse_args(argv=None):
    """Аргументы запуска: источник + параметры записи координат."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Скелет тела + кисти/пальцы; запись видео и координат в датасет",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("source", nargs="?", default="0",
                        help="0/1 = камера, иначе путь к видеофайлу")
    parser.add_argument("--person", default=COORD_PERSON,
                        help="псевдоним подписывающего (p01, p02, ...)")
    parser.add_argument("--label", default=COORD_LABEL,
                        help="метка слова/предложения; пусто = спросить при записи")
    parser.add_argument("--mode", choices=("word", "sentence", "dactyl"),
                        default=COORD_MODE, help="тип записи (клавиши 1-3 в окне)")
    parser.add_argument("--dataset", default=COORD_DIR, help="папка датасета")
    parser.add_argument("--dataset-id", default="rsl_custom_v0", help="id датасета")
    parser.add_argument("--split", choices=("train", "val", "test"),
                        default=COORD_SPLIT, help="сплит для сессии")
    parser.add_argument("--dominant-hand", choices=("right", "left"),
                        default=COORD_DOMINANT, help="доминирующая рука")
    parser.add_argument("--label-set", default=COORD_LABEL_SET,
                        help="набор меток (пусто = по режиму)")
    parser.add_argument("--notes", default=COORD_NOTES, help="заметка к сессиям")
    parser.add_argument("--coords", action=argparse.BooleanOptionalAction,
                        default=COORD_ENABLED, help="писать координаты в датасет")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction,
                        default=COORD_PREVIEW, help="писать превью-видео в папку сессии")
    parser.add_argument("--letters", action=argparse.BooleanOptionalAction,
                        default=LETTER_ENABLED, help="распознавать дактильные буквы РЖЯ")
    parser.add_argument("--ctc-hybrid", action="store_true", default=False,
                        help="непрерывный дактиль: пики CTC + ансамбль букв")
    parser.add_argument("--words", action=argparse.BooleanOptionalAction,
                        default=WORD_ENABLED,
                        help="распознавать слова-жесты (pose-модель 24 слова)")
    parser.add_argument("--unified", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="слова из unified-модели (encoder + word/letter heads)")
    parser.add_argument("--word-conf", type=float, default=None,
                        help="порог уверенности слова (unified 0.50, old 0.60)")
    parser.add_argument("--word-gate-th", type=float, default=None,
                        help="порог word-vs-letter gate (по умолчанию 0.002)")
    parser.add_argument("--word-gate", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="word-vs-letter gate (--no-word-gate для A/B)")
    parser.add_argument("--letter-hand", choices=("auto", "left", "right"),
                        default=LETTER_HAND,
                        help="какую руку считать рабочей (auto = зафиксировать первую)")
    parser.add_argument("--letter-gate", action=argparse.BooleanOptionalAction,
                        default=LETTER_GATE_ENABLED,
                        help="стабильное засчитывание букв (--no-letter-gate = мягкий режим)")
    parser.add_argument("--letter-fast", action=argparse.BooleanOptionalAction,
                        default=LETTER_FAST_ENABLED,
                        help="быстрый путь для высокоуверенных букв")
    parser.add_argument("--name-fix", action=argparse.BooleanOptionalAction,
                        default=NAME_FIX_ENABLED,
                        help="исправлять имена по словарю (ДИМА вместо ЛИМА/ЯИМА)")
    return parser.parse_args(argv)


def main(argv=None):
    global LETTER_LAST, LETTER_TOP3, LETTER_PENDING
    args = parse_args(argv)
    source = args.source

    # 1) камера и окно
    cap = open_camera(source)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
    print_info(args)

    # у видеофайла есть свой FPS — пишем с ним; у камеры берём реальный FPS цикла
    fixed_rec_fps = None
    if not source.isdigit():
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps and src_fps > 1:
            fixed_rec_fps = float(src_fps)

    # 2) прогрев: первый вызов на GPU долгий, делаем его до показа кадров
    print("прогрев моделей...")
    warm_up()
    print("готово, поехали")

    # 3) рекордер координат (отдельный модуль coords_recorder.py)
    coord = None
    if args.coords:
        try:
            coord = CoordRecorder(
                dataset_dir=args.dataset,
                person=args.person,
                dominant_hand=args.dominant_hand,
                split=args.split,
                dataset_id=args.dataset_id,
                app_info=COORD_APP,
                models={
                    "body": {"path": POSE_MODEL},
                    "hand_detector": {"path": HAND_MODEL},
                    "hand_landmarks": {"path": HAND_TASK},
                },
                processing={
                    "pose_every": POSE_EVERY,
                    "yolo_every": YOLO_EVERY,
                    "hand_conf": HAND_CONF,
                    "mp_min_hand_conf": MP_MIN_HAND_CONF,
                },
                notes=args.notes,
                mirror=MIRROR_FRAME,
                mp_swap=MP_SWAP_HANDS,
            )
        except Exception as exc:  # noqa: BLE001
            print("[COORDS] рекордер не создан:", exc)
            coord = None

    coord_mode = args.mode
    current_label = args.label
    mode_keys = {"1": "word", "2": "sentence", "3": "dactyl"}

    boxes = []
    box_hold = 0
    prev_hands = []
    body = None
    body_raw = None                                   # последняя СЫРАЯ детекция
    body_raw_t = 0.0
    body_new = False
    body_follow = {"pos": None, "vel": None, "vel_disp": None}   # состояние фильтра
    body_last_t = time.perf_counter()

    fps = 0.0
    fps_time = time.perf_counter()
    frame_times = []              # отметки времени кадров — для частоты записи
    frame_i = 0
    show_hands = True
    show_body = True
    fullscreen = False
    rec = SkeletonRecorder()
    rec_keys = {ord(REC_KEY[0]), ord(REC_KEY[0].upper())}

    # --- состояние распознавания букв ---
    show_letters = bool(args.letters) and letter_cfg is not None
    ctc_mode = bool(getattr(args, "ctc_hybrid", False))
    hybrid = None
    ctc_text = []
    ctc_last = ("—", 0.0)
    if ctc_mode:
        from ctc_live import CtcLive
        print("[CTC] загрузка гибрида (CTC + ансамбль букв)...")
        hybrid = CtcLive()
        print(f"[CTC] готово: {len(hybrid.labels)} классов, "
              f"{sum(len(g[1]) for g in hybrid.groups)} сетей")
    if not show_letters:
        LETTER_LAST = ("—", 0.0)
        LETTER_TOP3 = []
        LETTER_PENDING = ("", 0.0)
    letter_n = int(letter_cfg["frames"]) if letter_cfg is not None else 0
    gesture_buf = collections.deque(maxlen=letter_n) if letter_n else collections.deque()
    letter_hist = collections.deque(maxlen=LETTER_SMOOTH)
    hand_tracker = ls.LetterHandTracker(
        preferred=args.letter_hand,
        lost_frames=LETTER_HAND_LOST_FRAMES,
        iou_min=LETTER_HAND_MATCH_IOU,
        jump_frac=LETTER_HAND_JUMP_FRAC,
        dominant=args.dominant_hand,
    )
    if args.letter_gate:
        gate_cfg = ls.GateConfig(
            commit_conf=LETTER_COMMIT_CONF,
            commit_n=LETTER_COMMIT_N,
            fast_conf=LETTER_FAST_CONF,
            fast_margin=LETTER_FAST_MARGIN,
            fast_n=LETTER_FAST_N,
            fast_still_frames=LETTER_FAST_STILL_FRAMES,
            fast_switch_n=LETTER_FAST_SWITCH_N,
            dynamic_conf=LETTER_DYNAMIC_CONF,
            dynamic_n=LETTER_DYNAMIC_N,
            switch_n=LETTER_SWITCH_N,
            reacquire_n=LETTER_REACQUIRE_N,
            cooldown_preds=LETTER_COOLDOWN_PREDS,
            still_frames=LETTER_STILL_FRAMES,
            margin=LETTER_COMMIT_MARGIN,
            hard_margin=LETTER_HARD_MARGIN,
            switch_margin=LETTER_SWITCH_MARGIN,
            flip_preds=LETTER_FLIP_PREDS,
        )
    else:
        # мягкий режим для A/B-сравнения: почти как старое поведение
        gate_cfg = ls.GateConfig(commit_conf=0.55, commit_n=1, switch_n=1,
                                 reacquire_n=1, cooldown_preds=0, still_frames=0,
                                 margin=0.0, hard_margin=0.0, switch_margin=-1.0,
                                 flip_preds=0, dynamic_conf=0.55, dynamic_n=1,
                                 fast_conf=0.55, fast_margin=0.0, fast_n=1,
                                 fast_still_frames=0, fast_switch_n=1)
    letter_gate = ls.LetterGate(gate_cfg)
    if not args.letter_fast:
        letter_gate.cfg.fast_conf = 1.1   # никогда не включать быстрый путь
    # --- слова-жесты (24 слова, pose-модель) ---
    word_recognizer = None
    if bool(args.words):
        try:
            if bool(args.unified):
                from word_infer import UnifiedWordRecognizer as WordCls
                word_model = os.path.join(MODELS_DIR, "unified_pose.pt")
                print("[WORDS] режим: unified encoder + word/letter heads")
            else:
                from word_infer import WordRecognizer as WordCls
                word_model = os.path.join(MODELS_DIR, "word_pose_classifier.pt")
                if not os.path.exists(word_model):
                    word_model = os.path.join(MODELS_DIR, "word_pose_classifier_holdout.pt")
            if os.path.exists(word_model):
                word_conf = (args.word_conf if args.word_conf is not None
                             else (WORD_UNIFIED_CONF if args.unified
                                   else WORD_CONF_THRESHOLD))
                word_kwargs = dict(
                    window=96,
                    stride=WORD_UNIFIED_STRIDE if args.unified else 3,
                    stable_windows=(WORD_UNIFIED_STABLE if args.unified
                                    else WORD_STABLE_WINDOWS),
                    conf_threshold=word_conf,
                    cooldown_sec=WORD_COOLDOWN_SEC,
                )
                if args.unified:
                    word_kwargs.update(
                        min_frames=WORD_UNIFIED_MIN_FRAMES,
                        gate_path=None if args.word_gate else "",
                        gate_threshold=(args.word_gate_th
                                        if args.word_gate_th is not None
                                        else WORD_GATE_THRESHOLD),
                    )
                word_recognizer = WordCls(word_model, **word_kwargs)
                print("[WORDS] модель слов:", os.path.basename(word_model))
            else:
                print("[WORDS] нет", os.path.basename(word_model), "— слова выключены")
        except Exception as exc:  # noqa: BLE001
            print("[WORDS] не загрузилась:", exc)
            word_recognizer = None
    # --- сборщик слов из непрерывного потока (этап 1) ---
    word_letters = []          # засчитанные буквы текущего слова
    cur_letter = None          # текущая буква (ещё собирается)
    msg_tokens = []            # готовые слова/имена (вся фраза)
    final_word = ""            # последнее готовое слово (для зелёного HUD)
    final_ts = 0.0
    assembling = ""            # что сейчас собирается (серый HUD)
    assembler_prev_base = None
    sp_smooth = 0.0
    last_motion_t = time.perf_counter()
    last_hand_t = time.perf_counter()
    face_boxes = []            # найденные лица (для защиты от ложной руки)
    face_lms = None            # последние 468 точек мимики (для word-head)
    settled_ref = None         # «устоявшаяся» поза (для детекта изменения)
    still_frames = 0           # сколько кадров подряд рука стоит
    change_n = 0               # сколько кадров подряд поза заметно изменилась
    in_gesture = False         # идёт текущий жест (движение)
    was_present = False        # была ли рука в прошлом кадре
    dynamic_guard = False      # не даём «хвосту» динамической буквы стать другой
    dynamic_guard_base = None  # поза в конце динамической буквы
    pred_after_motion = 0      # сколько предсказаний было после движения
    suppress_base = None       # поза, на которой буква уже засчитана (антидубль)
    input_speed = load_input_speed()   # пользовательская скорость ввода ([/])
    last_commit_t = 0.0                # когда засчитана последняя буква
    blocked_letter = None      # буква из готового слова: первой не засчитывается
    repeat_ready = False       # разрешён один повтор после короткой паузы
    last_commit_base = None    # поза в момент последней засчитанной буквы

    # Ctrl+C — не теряем запись: обработчик просит цикл завершиться штатно,
    # и ниже сработает обычное сохранение сессии.
    stop_flag = {"stop": False}

    def _sigint_handler(signum, frame):
        stop_flag["stop"] = True

    try:
        import signal
        signal.signal(signal.SIGINT, _sigint_handler)
    except (ImportError, ValueError):
        pass

    def recording_active():
        """Идёт ли хоть одна запись (видео и/или координаты)."""
        return rec.active or (coord is not None and coord.active)

    while cap.isOpened():
        if stop_flag["stop"]:
            print("\n[!] Ctrl+C — завершаю и сохраняю запись")
            break
        success, frame = cap.read()
        if not success:
            break
        frame_i += 1
        if MIRROR_FRAME:
            frame = cv2.flip(frame, 1)

        img = brighten(frame)

        # 1. СКЕЛЕТ: детекция раз в POSE_EVERY кадров (дорого), а ведём КАЖДЫЙ
        #    кадр фильтром follow_body() — поэтому скелет плавный и не отстаёт.
        frame_t = time.perf_counter()
        dt = min(max(frame_t - body_last_t, 0.005), 0.1)   # защита от скачков времени
        body_last_t = frame_t
        frame_times.append(frame_t)
        if len(frame_times) > 31:                          # ~1 с истории для FPS записи
            del frame_times[0]

        body_new = False
        if (frame_i - 1) % POSE_EVERY == 0:
            body_raw = detect_body(img)
            body_raw_t = frame_t
            body_new = body_raw is not None

        if body_raw is not None and (frame_t - body_raw_t) < BODY_TIMEOUT:
            body = follow_body(body_follow, body_raw, dt)
        else:
            body = None
            body_follow["pos"] = None        # человека нет — «призрак» не держим

        # 2. наш YOLO-детектор кистей — раз в YOLO_EVERY кадров
        boxes_fresh = False
        if (frame_i - 1) % YOLO_EVERY == 0:
            new_boxes = detect_hand_boxes(img)
            if new_boxes:
                boxes = new_boxes
                boxes_fresh = True
                box_hold = BOX_HOLD
            elif box_hold > 0:
                box_hold -= 1
            else:
                boxes = []

        # 3. точки пальцев — MediaPipe каждый кадр (+ связка с боксами YOLO)
        mp_hands = detect_mp_hands(img)
        hands = combine_hands(boxes, mp_hands, boxes_fresh)

        # --- СЛОВА-ЖЕСТЫ (pose-модель 24 слова) ---
        if word_recognizer is not None:
            if frame_i % FACE_LANDMARK_EVERY == 0:
                face_lms = detect_face_landmarks(img)
            word_event = word_recognizer.update(
                hands, body=body, face=face_lms,
                width=img.shape[1], height=img.shape[0])
            if word_event:
                now_word = time.perf_counter()
                letter_busy = show_letters and (
                    (now_word - last_commit_t) < WORD_LETTER_GUARD_SEC
                    or LETTER_LAST[1] >= WORD_LETTER_CONF_GUARD)
                if letter_busy:
                    # сейчас дактиль (недавняя буква или уверенная буква) — не слово
                    word_recognizer.reset()
                    print(f"[WORDS] пропуск {word_event['word']}: "
                          f"буква {now_word - last_commit_t:.2f} с назад, "
                          f"conf {LETTER_LAST[1]:.2f}")
                else:
                    token = word_event["word"]
                    msg_tokens.append(token)
                    final_word = token
                    final_ts = now_word
                    # слово завершает текущую буквенную сборку
                    word_letters.clear()
                    cur_letter = None
                    letter_gate.reset_word()
                    gesture_buf.clear()
                    letter_hist.clear()
                    suppress_base = None
                    blocked_letter = None
                    repeat_ready = False
                    last_commit_base = None
                    still_frames = 0
                    change_n = 0
                    in_gesture = False
                    pred_after_motion = 0
                    dynamic_guard = False
                    dynamic_guard_base = None
                    last_motion_t = now_word
                    LETTER_LAST = ("—", 0.0)
                    LETTER_TOP3 = []
                    LETTER_PENDING = ("", 0.0)
                    print(f"[WORDS] {token} {word_event['conf']:.2f} | "
                          + " ".join(f"{lab}:{p:.2f}" for lab, p
                                     in word_event.get("top5", [])[:5]))
                    word_recognizer.reset()
                    WORD_ASSEMBLER.update({"tokens": list(msg_tokens),
                                           "assembling": "",
                                           "final": final_word})

        # --- НЕПРЕРЫВНЫЙ ДАКТИЛЬ: пики CTC + ансамбль букв ---
        if ctc_mode and hybrid is not None:
            if FACE_VETO and frame_i % FACE_CHECK_EVERY == 0:
                face_boxes = detect_faces(img)
            candidates = letter_hand_candidates(
                hands, body=body, faces=face_boxes, frame=img,
                keep_box=hand_tracker.locked_box)
            letter_hand, _ = hand_tracker.update(candidates, img.shape)
            if letter_hand is not None and letter_hand.get("kpts") is not None:
                hybrid.push(lf.frame_feature(letter_hand["kpts"], body=body))
            else:
                hybrid.push(np.zeros(lf.FRAME_DIM, np.float32))
            for _gp, _ch, _pp in hybrid.poll():
                ctc_text.append(_ch)
                ctc_last = (_ch, _pp)
                print(f"[CTC] {_ch} ({_pp:.2f})")

        # --- РАСПОЗНАВАНИЕ БУКВ (дактиль) ---
        # Признаки берём с СЫРЫХ точек (до сглаживания) и с зафиксированной
        # «рабочей» руки: трекер не даёт переключиться на вторую руку от движения.
        if show_letters and not ctc_mode:
            if FACE_VETO and frame_i % FACE_CHECK_EVERY == 0:
                face_boxes = detect_faces(img)
            candidates = letter_hand_candidates(
                hands, body=body, faces=face_boxes, frame=img,
                keep_box=hand_tracker.locked_box)
            letter_hand, hand_switched = hand_tracker.update(candidates, img.shape)
            if hand_switched:
                # новая рука = новый поток признаков, старую историю не смешиваем
                gesture_buf.clear()
                letter_hist.clear()
                letter_gate.reset_pending()
                still_frames = 0
                change_n = 0
                in_gesture = False
                pred_after_motion = 0
                repeat_ready = False
                dynamic_guard = False
                dynamic_guard_base = None

            if letter_hand is not None and letter_hand.get("kpts") is not None:
                gesture_buf.append(lf.frame_feature(letter_hand["kpts"], body=body))
            else:
                gesture_buf.append(np.zeros(lf.FRAME_DIM, np.float32))

            # --- движение руки: нужно для границ слов и шлюза ---
            cur = gesture_buf[-1]
            present = bool(cur[lf.BASE_DIM] > 0.5)
            base = cur[:46].copy() if present else None
            sp_now = 0.0
            if base is not None and assembler_prev_base is not None:
                sp_now = float(np.mean(np.abs(base - assembler_prev_base)))
            assembler_prev_base = base
            sp_smooth = 0.85 * sp_smooth + 0.15 * sp_now
            now_t = time.perf_counter()
            moving = sp_smooth > SEG_MOTION_SPEED

            if settled_ref is None and base is not None:
                settled_ref = base.copy()
            pose_d = 0.0
            if base is not None and settled_ref is not None:
                pose_d = float(np.mean(np.abs(base - settled_ref)))
            pose_since_commit = 0.0
            if base is not None and last_commit_base is not None:
                pose_since_commit = float(np.mean(np.abs(base - last_commit_base)))
            # повтор АННА/АЛЛА: рука реально ушла от засчитанной позы
            if cur_letter is not None:
                repeat_ready = repeat_ready or update_repeat_ready(
                    cur_letter, pose_since_commit, now_t, last_commit_t)

            # заметное изменение позы -> начался новый жест
            pose_change = present and pose_d > LETTER_CHANGE_TOL
            change_n = change_n + 1 if pose_change else 0
            hand_appeared = present and not was_present
            guard_release = False
            guard_d = 0.0
            if dynamic_guard:
                if dynamic_guard_base is not None and base is not None:
                    guard_d = float(np.mean(np.abs(base - dynamic_guard_base)))
                    guard_release = guard_d > LETTER_GUARD_RELEASE_TOL
                elif base is not None and pose_since_commit > LETTER_GUARD_FAST_RELEASE_TOL:
                    # пользователь уже ушёл в следующую букву, не дожидаясь
                    # фиксации финальной позы динамической
                    guard_release = True
            start_gesture = (hand_appeared or guard_release
                             or (change_n >= LETTER_CHANGE_FRAMES
                                 and not in_gesture
                                 and (not dynamic_guard
                                      or dynamic_guard_base is not None)))
            if start_gesture:
                in_gesture = True
                gesture_buf.clear()
                letter_hist.clear()
                letter_gate.reset_pending()
                still_frames = 0
                change_n = 0
                pred_after_motion = 0
                dynamic_guard = False
                dynamic_guard_base = None
                if base is not None:
                    settled_ref = base.copy()
                    pose_d = 0.0
                last_motion_t = now_t

            # рука стоит -> разрешаем засчитывание; двигается -> только HUD.
            # Дрожание не должно блокировать букву: если средняя поза почти не
            # меняется (pose_d мал), считаем руку стоящей даже при мелком шуме.
            quiet = ((sp_smooth <= LETTER_STILL_SPEED)
                     or (pose_d <= LETTER_CHANGE_TOL * 0.5))
            still = present and quiet and not start_gesture
            still_frames = still_frames + 1 if still else 0
            if still_frames >= LETTER_STILL_FRAMES:
                if in_gesture:
                    # жест закончился: фиксируем новую опорную позу
                    in_gesture = False
                    change_n = 0
                    if base is not None:
                        settled_ref = base.copy()
            if (dynamic_guard and dynamic_guard_base is None
                    and still_frames >= LETTER_GUARD_SETTLE_FRAMES
                    and base is not None):
                # финальная поза динамической буквы (после follow-through)
                dynamic_guard_base = base.copy()
            if moving and (pose_d > LETTER_MOTION_TOL
                           or sp_smooth > LETTER_STRONG_MOTION):
                last_motion_t = now_t
            if quiet and base is not None and settled_ref is not None:
                # устоявшаяся поза подтягивается к текущей
                settled_ref = 0.85 * settled_ref + 0.15 * base

            # если поза изменилась — снимаем подавление повторов
            if suppress_base is not None:
                if base is None:
                    suppress_base = None
                    blocked_letter = None
                else:
                    dd = float(np.mean(np.abs(base - suppress_base)))
                    if dd > SEG_SUPPRESS_TOL:
                        suppress_base = None
                        blocked_letter = None
            if present:
                last_hand_t = now_t
            elif (now_t - last_hand_t) > 0.3:
                blocked_letter = None
                suppress_base = None
                repeat_ready = False
                last_commit_base = None
            was_present = present

            # после возможного старта жеста буфер мог очиститься — считаем заново
            have = len(gesture_buf)
            presence = sum(1 for f in gesture_buf if f[lf.FRAME_DIM - 1] > 0.5)

            # Полный ансамбль (без упрощений) раз в LETTER_EVERY кадров.
            if have >= LETTER_MIN_FRAMES and presence >= have * 0.6:
                if frame_i % LETTER_EVERY == 0:
                    frames = np.stack(list(gesture_buf))
                    if still_frames >= LETTER_STILL_FRAMES or have <= LETTER_FAST_FRAMES:
                        # устоявшаяся поза: весь текущий жест (до 64 кадров)
                        pass
                    else:
                        # движение: короткое окно, только для показа
                        frames = frames[-LETTER_FAST_FRAMES:]
                    if len(frames) < letter_n:
                        frames = lf.resample(frames, letter_n)
                    pred_after_motion += 1
                    window = lf.with_velocity(frames)
                    parts = []
                    if hand_models:
                        parts.append((LETTER_WEIGHT_HAND, predict_proba(
                            hand_models[:LETTER_NETS_HAND],
                            lf.to_hand_window(window), LETTER_DEVICE)))
                    if body_models:
                        parts.append((LETTER_WEIGHT_BODY, predict_proba(
                            body_models[:LETTER_NETS_BODY], window, LETTER_DEVICE)))
                    if body_hard_models:
                        parts.append((LETTER_WEIGHT_BODY_HARD, predict_proba(
                            body_hard_models[:LETTER_NETS_BODY_HARD], window, LETTER_DEVICE)))
                    if trf_models:
                        parts.append((LETTER_WEIGHT_TRANSFORMER, predict_proba(
                            trf_models[:LETTER_NETS_TRANSFORMER], window, LETTER_DEVICE)))
                    if trf2_models:
                        parts.append((LETTER_WEIGHT_TRANSFORMER2, predict_proba(
                            trf2_models[:LETTER_NETS_TRANSFORMER2], window, LETTER_DEVICE)))
                    if parts:
                        wsum = sum(w for w, _ in parts)
                        probs = sum(w * p for w, p in parts) / wsum
                    else:
                        probs = np.zeros(len(letter_labels), np.float32)
                    probs = lp_geometric_override(gesture_buf, letter_labels, probs)
                    letter_hist.append(probs)
                if letter_hist:
                    hist = list(letter_hist)
                    w = LETTER_SMOOTH_DECAY ** np.arange(len(hist) - 1, -1, -1, dtype=np.float32)
                    avg = np.average(np.stack(hist), axis=0, weights=w)
                    avg = calibrate_probs(avg, LETTER_TEMPERATURE)
                    best_i = int(np.argmax(avg))
                    best_conf = float(avg[best_i])
                    order = np.argsort(avg)[::-1][:LETTER_TOP]
                    LETTER_LAST = (letter_labels[best_i], best_conf)
                    LETTER_TOP3 = [(letter_labels[i], float(avg[i])) for i in order]

                    lab = letter_labels[best_i]
                    margin = 1.0
                    hard_pair = False
                    if len(order) >= 2:
                        margin = float(avg[order[0]] - avg[order[1]])
                        pair = frozenset((letter_labels[order[0]],
                                          letter_labels[order[1]]))
                        hard_pair = (pair in HARD_PAIRS
                                     and margin < LETTER_HARD_MARGIN)
                    p_cur = None
                    if cur_letter is not None and cur_letter in letter_labels:
                        p_cur = float(avg[letter_labels.index(cur_letter)])
                    is_dynamic = lab in DYNAMIC_LETTERS
                    lookalikes = (DYNAMIC_LOOKALIKES.get(cur_letter, set())
                                  if cur_letter is not None else set())
                    guard_block = bool(dynamic_guard and lab in lookalikes)
                    blocked = ((suppress_base is not None)
                               or (blocked_letter is not None
                                   and lab == blocked_letter)
                               or guard_block
                               or (cur_letter is not None
                                   and lab != cur_letter
                                   and not is_dynamic
                                   and pose_since_commit < LETTER_SWITCH_POSE_TOL))
                    action = letter_gate.update(
                        label=lab, conf=best_conf, margin=margin,
                        p_current=p_cur, cur_letter=cur_letter,
                        still_frames=still_frames if present else 0,
                        hard_pair=hard_pair, blocked=blocked,
                        dynamic=is_dynamic)

                    # повтор той же буквы — после реального отпускания позы
                    if cur_letter is not None and lab == cur_letter:
                        if (repeat_ready and pose_since_commit < REPEAT_RETURN_TOL
                                and (now_t - last_commit_t) >= REPEAT_PAUSE_SEC
                                and still_frames >= LETTER_STILL_FRAMES):
                            # пользователь отпустил позу, сделал короткую паузу
                            # и снова показал ту же букву (АННА, АЛЛА)
                            word_letters.append(cur_letter)
                            letter_gate.note_commit(cur_letter)
                            last_commit_t = now_t
                            repeat_ready = False
                            last_commit_base = base.copy() if base is not None else None

                    if action == "commit":
                        if cur_letter is None:
                            cur_letter = lab
                        elif lab != cur_letter:
                            prefix = (is_dynamic
                                      and cur_letter in DYNAMIC_LOOKALIKES.get(lab, set())
                                      and (now_t - last_commit_t) <= LETTER_DYNAMIC_PREFIX_SEC)
                            if prefix:
                                # Ж/Е/Ю перед Ё/Й — это начало динамической буквы,
                                # а не отдельная буква
                                cur_letter = lab
                            else:
                                word_letters.append(cur_letter)
                                cur_letter = lab
                        last_commit_t = now_t
                        blocked_letter = None
                        repeat_ready = False
                        last_commit_base = base.copy() if base is not None else None
                        if is_dynamic:
                            # динамическая буква распознаётся во время движения;
                            # её финальная поза может выглядеть как другая буква
                            dynamic_guard = True
                            dynamic_guard_base = None
                        else:
                            # пошла обычная буква — динамический карантин не нужен
                            dynamic_guard = False
                            dynamic_guard_base = None

                    if os.environ.get("PH_DEBUG_LETTERS"):
                        print(f"  pred f{frame_i} have={have} still={still_frames} "
                              f"top={lab} {best_conf:.2f} margin={margin:.2f} "
                              f"cur={cur_letter} pend={letter_gate.pending_label}:"
                              f"{letter_gate.pending_n}/{letter_gate.last_need} "
                              f"dyn={int(is_dynamic)} guard={int(dynamic_guard)} "
                              f"gd={guard_d:.3f} move={int(moving)} act={action}")
            else:
                LETTER_LAST = ("—", 0.0)
                LETTER_TOP3 = []
                LETTER_PENDING = ("", 0.0)

            LETTER_PENDING = (letter_gate.pending_label or "",
                              float(letter_gate.pending_n))

            # --- граница слова: пауза или рука пропала ---
            hand_gone = (now_t - last_hand_t) > NO_HAND_RESET_SEC
            paused = (now_t - last_motion_t) > SEG_PAUSE_SEC * input_speed
            seen_after_motion = pred_after_motion >= 2
            if ((paused and seen_after_motion) or hand_gone) \
                    and (cur_letter is not None or word_letters):
                # последний шанс на паузе: кандидат уже накоплен, рука постояла
                if not hand_gone:
                    pending_label = letter_gate.pending_label
                    if pending_label and pending_label != cur_letter:
                        forced = letter_gate.boundary_commit(
                            cur_letter=cur_letter, label=pending_label,
                            conf=LETTER_LAST[1], still_frames=still_frames,
                            hand_gone=False)
                        if forced == "commit":
                            if cur_letter is None:
                                cur_letter = pending_label
                            else:
                                word_letters.append(cur_letter)
                                cur_letter = pending_label
                            last_commit_t = now_t
                            last_commit_base = base.copy() if base is not None else None
                if cur_letter is not None:
                    word_letters.append(cur_letter)
                token = "".join(word_letters)
                if token and NAME_FIX_ENABLED and getattr(args, "name_fix", True):
                    fixed, changed = name_dict.DEFAULT.correct(token)
                    if changed:
                        print(f"[NAMES] {token} -> {fixed}")
                        token = fixed
                if token:
                    msg_tokens.append(token)
                    final_word = token
                    final_ts = now_t
                word_letters = []
                cur_letter = None
                letter_gate.reset_word()
                # запоминаем позу и последнюю букву: не даём засчитать их повторно
                suppress_base = base.copy() if base is not None else None
                blocked_letter = token[-1] if (token and not hand_gone) else None
                repeat_ready = False
                last_commit_base = None
                last_motion_t = now_t
                pred_after_motion = 0
                dynamic_guard = False
                dynamic_guard_base = None
                LETTER_PENDING = ("", 0.0)
            # в слово попадают только засчитанные буквы; кандидат — отдельно
            assembling = "".join(word_letters) + (cur_letter or "")
            WORD_ASSEMBLER.update({"tokens": list(msg_tokens),
                                   "assembling": assembling,
                                   "final": final_word})

        # СЫРЫЕ точки кистей — до smooth_hands(); именно это пишем в датасет
        hands_raw = (copy_hands_for_record(hands)
                     if (coord is not None and coord.active) else ())

        # если кисти в кадре нет — не держим «висящий» скелет руки
        if hands:
            hands = smooth_hands(prev_hands, hands)
            prev_hands = hands
        else:
            prev_hands = []

        # координаты: тело — только в кадр свежей детекции (иначе NaN+mask=0),
        # кисти — каждый кадр, как их вернул пайплайн
        if coord is not None and coord.active:
            coord_kwargs = {
                "frame_idx": frame_i - 1,
                "body": body_raw if body_new else None,
                "hands": hands_raw,
                "brightness": float(img[::16, ::16].mean()),
            }
            if source.isdigit():
                # живая камера: реальное время кадра
                coord_kwargs["timestamp"] = frame_t
            else:
                # видеофайл: время по его FPS, а не по скорости обработки
                coord_kwargs["timestamp_ms"] = int(round(
                    (frame_i - 1) * 1000.0 / max(fixed_rec_fps or 30.0, 1.0)))
            coord.add(**coord_kwargs)


        # 4. отрисовка
        fps = 0.9 * fps + 0.1 * (1.0 / max(time.perf_counter() - fps_time, 1e-6))
        fps_time = time.perf_counter()

        rec_white = rec.active and REC_SHOW_WHITE

        coord_text = None
        if coord is not None:
            coord_text = f"coords:{'rec' if coord.active else 'on'} mode:{coord_mode}"
            if current_label:
                coord_text += f" label:{current_label}"

        if rec_white:
            # в окне ровно то же, что уходит в файл: белый фон + скелет
            img_view = render_skeleton_frame(img.shape,
                                             body if show_body else None,
                                             hands if show_hands else ())
        else:
            if show_body:
                draw_body(img, body)
            if show_hands:
                for hand in hands:
                    draw_hand(img, hand)
            draw_hud(img, fps, len(hands), "MP" if MP_OK else "YOLO", coord_text)
            if ctc_mode:
                _txt = "".join(ctc_text[-40:]) or "…"
                blit_text(img, _txt,
                          center=(img.shape[1] // 2, int(img.shape[0] * 0.16)),
                          size=34, color=(235, 235, 235))
                draw_letters_hud(img, ctc_last[0], ctc_last[1])
            if show_letters and not ctc_mode:
                # при динамической букве показываем засчитанную (а не «хвост»
                # модели, который может выглядеть как другая буква)
                if dynamic_guard and cur_letter is not None:
                    hud_letter, hud_conf = cur_letter, 1.0
                else:
                    hud_letter, hud_conf = LETTER_LAST[0], LETTER_LAST[1]
                draw_letters_hud(img, hud_letter, hud_conf, LETTER_TOP3,
                                 pending=LETTER_PENDING[0])
                cv2.putText(img, f"pause {input_speed:.1f}x  [/]", (18, img.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1, cv2.LINE_AA)
            if (show_letters and not ctc_mode) or word_recognizer is not None:
                draw_word_hud(img, " ".join(msg_tokens), assembling,
                              final_word, time.perf_counter() - final_ts,
                              pending=LETTER_PENDING[0] if show_letters else "")
            img_view = img

        # 5. запись: в файл идёт отдельный белый кадр, камера не попадает
        if rec.active:
            if rec_white:
                rec.write(img_view)          # индикатор REC ниже — уже после записи
            else:
                rec.write(render_skeleton_frame(img.shape,
                                                body if show_body else None,
                                                hands if show_hands else ()))
            badge_extra = None
            if coord is not None:
                badge_extra = f"{coord_mode}:{current_label}" if current_label else coord_mode
            draw_rec_badge(img_view, rec.frames, rec.elapsed(), badge_extra)

        cv2.imshow(WINDOW_NAME, img_view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
            if not fullscreen:
                cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
        elif key == ord("b"):
            show_body = not show_body
        elif key == ord("h"):
            show_hands = not show_hands
        elif key in (ord("g"), ord("G")):
            # ручной сброс окна распознавания и сборки слов
            now_reset = time.perf_counter()
            gesture_buf.clear()
            letter_hist.clear()
            word_letters.clear()
            msg_tokens.clear()
            cur_letter = None
            letter_gate.reset_word()
            hand_tracker.reset()
            final_word = ""
            suppress_base = None
            blocked_letter = None
            repeat_ready = False
            last_commit_base = None
            settled_ref = None
            assembler_prev_base = None
            sp_smooth = 0.0
            still_frames = 0
            change_n = 0
            in_gesture = False
            was_present = False
            dynamic_guard = False
            dynamic_guard_base = None
            pred_after_motion = 0
            last_motion_t = now_reset
            last_hand_t = now_reset
            last_commit_t = 0.0
            LETTER_LAST = ("—", 0.0)
            LETTER_TOP3 = []
            LETTER_PENDING = ("", 0.0)
            print("[WORDS] сброшено")
        elif key in (ord("["), ord("{")):
            input_speed = max(INPUT_SPEED_MIN, round(input_speed - 0.1, 2))
            save_input_speed(input_speed)
            print(f"[SPEED] {input_speed:.1f}x — быстрее (пауза {SEG_PAUSE_SEC * input_speed:.1f} с)")
        elif key in (ord("]"), ord("}")):
            input_speed = min(INPUT_SPEED_MAX, round(input_speed + 0.1, 2))
            save_input_speed(input_speed)
            print(f"[SPEED] {input_speed:.1f}x — медленнее/терпимее (пауза {SEG_PAUSE_SEC * input_speed:.1f} с)")
        elif key in (ord("0"),):
            input_speed = 1.0
            save_input_speed(input_speed)
            print("[SPEED] 1.0x — обычная скорость")
        elif key in (8, 127):
            # Backspace: убрать последнюю букву или слово
            if cur_letter is not None:
                cur_letter = None
            elif word_letters:
                word_letters.pop()
            elif msg_tokens:
                msg_tokens.pop()
                final_word = ""
            print("[WORDS] удалено")
        elif letter_cfg is not None and key in (ord(LETTER_KEY[0]), ord(LETTER_KEY[0].upper())):
            show_letters = not show_letters
            if not show_letters:
                gesture_buf.clear()
                letter_hist.clear()
                letter_gate.reset_word()
                still_frames = 0
                change_n = 0
                in_gesture = False
                was_present = False
                dynamic_guard = False
                dynamic_guard_base = None
                settled_ref = None
                assembler_prev_base = None
                sp_smooth = 0.0
                LETTER_LAST = ("—", 0.0)
                LETTER_TOP3 = []
                LETTER_PENDING = ("", 0.0)
            print("[LETTERS] распознавание букв", "включено" if show_letters else "выключено")
        elif key == ord("c") and ctc_mode:
            ctc_text.clear()
            ctc_last = ("—", 0.0)
            if hybrid is not None:
                hybrid.reset()
            print("[CTC] строка очищена")
        elif key == ord("l"):
            if coord is not None and not recording_active():
                new_label = ask_label(current_label)
                if new_label:
                    current_label = new_label
                    print("[COORDS] метка:", current_label)
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            if coord is not None:
                if recording_active():
                    print("[COORDS] режим нельзя менять во время записи")
                else:
                    coord_mode = mode_keys[chr(key)]
                    print("[COORDS] режим записи:", coord_mode)
        elif REC_ENABLED and key in rec_keys:
            if recording_active():
                # стоп: сначала видео (чтобы превью успело закрыться), потом координаты
                video_path = rec.stop() if rec.active else None
                if coord is not None and coord.active:
                    try:
                        info = coord.stop(preview_path=video_path)
                        if info:
                            print("[COORDS] сессия:", info["session_dir"],
                                  "| статус:", info["quality"]["status"])
                    except Exception as exc:  # noqa: BLE001
                        print("[COORDS] ошибка сохранения:", exc)
            else:
                session_dir = None
                coord_start_failed = False
                if coord is not None:
                    label = current_label          # --label задаёт стартовую, l меняет
                    if not label and COORD_PROMPT_LABEL:
                        label = ask_label(current_label)
                    if not label:
                        print("[COORDS] метка не задана — запись отменена "
                              "(укажи --label или введи метку в консоли)")
                        coord_start_failed = True
                    else:
                        try:
                            session_dir = coord.start(
                                img.shape, label=label, label_type=coord_mode,
                                source=source,
                                fps_nominal=(fixed_rec_fps
                                             or rec_fps_for(fps_from_times(frame_times))),
                                label_set=args.label_set or None,
                                notes=args.notes or None)
                            current_label = label
                        except Exception as exc:  # noqa: BLE001
                            print("[COORDS] не удалось начать запись:", exc)
                            coord.cancel()
                            session_dir = None
                            coord_start_failed = True
                if args.preview and REC_ENABLED and not coord_start_failed:
                    try:
                        rec.start(img.shape,
                                  fixed_rec_fps or rec_fps_for(fps_from_times(frame_times)),
                                  out_dir=session_dir,
                                  base_name="preview" if session_dir else None)
                    except RuntimeError as exc:
                        if coord is not None:
                            msg = "продолжаем только с координатами"
                        else:
                            msg = "запись не началась"
                        print("[!] видео не началось,", msg, ":", exc)
                if not recording_active():
                    print("[!] запись не началась: проверь флаги --coords/--preview")

    # освобождаем ресурсы
    video_path = None
    if rec.active:                       # вышли во время записи — файл не бросаем
        video_path = rec.stop()
    if coord is not None and coord.active:
        try:
            info = coord.stop(preview_path=video_path)
            if info:
                print("[COORDS] сессия при выходе:", info["session_dir"],
                      "| статус:", info["quality"]["status"])
        except Exception as exc:  # noqa: BLE001
            print("[COORDS] ошибка сохранения при выходе:", exc)
    if MP_OK:
        hand_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
