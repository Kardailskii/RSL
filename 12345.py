# -=-=-=-=-=-=-=--=-=- ИМПОРТЫ -=-=-=-=-=-=-=-=-=
import time
import math
import cv2
from ultralytics import YOLO

# =-=-=-=-=-=-=-ПУТИ=-=-=-=--==--=
POSE_MODEL = r"C:\Users\user\Downloads\yolo26n-pose.pt"

# Модель для точек пальцев (сейчас best.pt, позже заменим на обученную yolo26s-pose-hands.pt)
HAND_YOLO_MODEL = r"C:\Users\user\Desktop\Новая папка\runs\pose\hand_pose_project\yolo26_hands_robust_v2\weights\best.pt"

# =-=-=-=-=-=---=--=-Точки для поз (COCO 17  точек)=---=-=-=-=-==-=-=--=
POSE_POINTS = {
    0: "nose",
    5: "L_sh", 6: "R_sh",
    7: "L_el", 8: "R_el",
    9: "L_wr", 10: "R_wr",
    11: "L_hip", 12: "R_hip",
}

POSE_LINES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)
]

# Связки (локоть, запястье, название) для вычисления положения кисти
HAND_PAIRS = [
    (7, 9, "Left Hand"),   # Левая рука
    (8, 10, "Right Hand")  # Правая рука
]

# =--=-=-=-=-=-=-=--=-=-=-Настройка моделей-=-=-=-=-=-=-=-=-=-=-=-
pose_model = YOLO(POSE_MODEL)
hand_model = YOLO(HAND_YOLO_MODEL)

# -=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=-=-=-

def get_hand_crop_box(w, h, pose_px, elbow_idx, wrist_idx, shift_ratio=0.35):
    """
    Вычисляет квадратную область вокруг кисти на основе вектора (локоть -> запястье).
    """
    if wrist_idx not in pose_px:
        return None

    wx, wy, w_conf = pose_px[wrist_idx]
    if w_conf < 0.35:  # Если запястье плохо видно, не гадаем
        return None

    # Базовый ориентир масштаба — расстояние между плечами (если оба видны)
    shoulder_dist = 140.0
    if 5 in pose_px and 6 in pose_px:
        if pose_px[5][2] > 0.3 and pose_px[6][2] > 0.3:
            shoulder_dist = math.hypot(pose_px[5][0] - pose_px[6][0],
                                       pose_px[5][1] - pose_px[6][1])

    # Если виден локоть, сдвигаем центр квадрата от запястья к центру ладони
    if elbow_idx in pose_px and pose_px[elbow_idx][2] > 0.3:
        ex, ey, _ = pose_px[elbow_idx]
        vx, vy = wx - ex, wy - ey
        forearm_len = math.hypot(vx, vy)

        # Центр ладони лежит примерно на 35% дальше запястья по линии предплечья
        cx = wx + vx * shift_ratio
        cy = wy + vy * shift_ratio

        # Размер стороны квадрата берем пропорционально предплечью и плечам
        box_size = max(forearm_len * 0.95, shoulder_dist * 0.75, 110.0)
    else:
        # Если локоть за кадром, центрируемся просто по запястью
        cx, cy = wx, wy
        box_size = max(shoulder_dist * 0.8, 130.0)

    half = box_size / 2.0
    x1 = int(max(0, cx - half))
    y1 = int(max(0, cy - half))
    x2 = int(min(w, cx + half))
    y2 = int(min(h, cy + half))

    # Проверка, что кроп не схлопнулся у края экрана
    if (x2 - x1) < 30 or (y2 - y1) < 30:
        return None

    return x1, y1, x2, y2


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
fps_t = time.perf_counter()
fps = 0.0

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        h, w, _ = frame.shape
        vis = frame.copy()

        # =--=-=--=-=--==--=-==--1. ПОЗА (YOLO26n-Pose)-=-=-=-=-=--=-=---=-==---=--=
        pose_results = pose_model(frame, conf=0.3, max_det=1, verbose=False)[0]

        pose_px = {}
        if pose_results.keypoints is not None and len(pose_results.keypoints.data) > 0:
            kpts = pose_results.keypoints.data[0].cpu().numpy()
            for idx in POSE_POINTS:
                px, py, conf = kpts[idx]
                if px > 0 and py > 0:
                    pose_px[idx] = (px, py, conf)

        # Отрисовка линий скелета
        for a, b in POSE_LINES:
            if a in pose_px and b in pose_px:
                pa, pb = pose_px[a], pose_px[b]
                if pa[2] > 0.3 and pb[2] > 0.3:
                    cv2.line(vis, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 200, 255), 2)

        # Отрисовка суставов тела
        for idx, (px, py, conf) in pose_px.items():
            color = (0, 0, 255) if conf < 0.5 else (0, 255, 255)
            cv2.circle(vis, (int(px), int(py)), 5, color, -1)
            cv2.putText(vis, f"{idx}", (int(px) + 6, int(py) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # =-=-=-=-=-=-=-=-=-=-=-=-2. КИСТИ ОТ ЗАПЯСТИЙ Позы-=--=-=-=-=-=-=-=-=-=-=--=-
        for el_idx, wr_idx, hand_label in HAND_PAIRS:
            crop_coords = get_hand_crop_box(w, h, pose_px, el_idx, wr_idx)
            if crop_coords is None:
                continue

            cx1, cy1, cx2, cy2 = crop_coords
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            # Отрисовка геометрической области поиска руки (синий квадрат)
            cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (255, 0, 0), 2)
            cv2.putText(vis, hand_label, (cx1, max(15, cy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)

            # Прогоняем ТОЛЬКО вырезанный квадрат через модель рук (max_det=1 исключает дубли!)
            hand_res = hand_model(crop, conf=0.25, iou=0.3, max_det=1, verbose=False)[0]

            # Отрисовка 21 точки пальцев с пересчетом координат из кропа обратно в полный кадр
            if hand_res.keypoints is not None and len(hand_res.keypoints.data) > 0:
                hand_kpts = hand_res.keypoints.data[0].cpu().numpy()
                for kp in hand_kpts:
                    lx, ly = kp[0], kp[1]
                    kp_conf = kp[2] if len(kp) > 2 else 1.0
                    if lx > 0 and ly > 0 and kp_conf > 0.3:
                        gx = int(cx1 + lx)
                        gy = int(cy1 + ly)
                        cv2.circle(vis, (gx, gy), 3, (0, 255, 0), -1)

        # ---------- FPS (скользящее сглаживание) ----------
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6))
        fps_t = now
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("test", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()