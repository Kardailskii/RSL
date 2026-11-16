import torch
import albumentations as A
from ultralytics import YOLO


def setup_custom_albumentations(trainer):
    """
    Хук на раннем этапе (до создания даталодера), который подменяет
    стандартный пайплайн Albumentations на наш кастомный (смазы, шумы, тени).
    """
    custom_transforms = [
        # 1. Размытие в движении (критично для резких взмахов рук при жестовом языке)
        A.MotionBlur(blur_limit=(5, 15), p=0.4),

        # 2. Цифровой шум матрицы веб-камеры в условиях плохой освещенности (темноты)
        A.GaussNoise(p=0.35),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),

        # 3. Перепады света (темнота, полумрак и резкие блики / лампы на потолке)
        A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.5),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.25),

        # 4. Искажение оттенков и кривые цвета (чтобы сеть училась искать форму пальцев, а не цвет кожи)
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=40, val_shift_limit=40, p=0.4),
        A.RandomToneCurve(scale=0.2, p=0.3),

        # 5. Имитация расфокуса дешёвой оптики
        A.Defocus(radius=(2, 5), alias_blur=(0.1, 0.3), p=0.2),
        A.ImageCompression(quality_range=(50, 90), p=0.25),
    ]

    # Безопасно подменяем трансформации в тренере Ultralytics
    if hasattr(trainer, "validator") and hasattr(trainer.validator, "dataset"):
        if hasattr(trainer.validator.dataset, "albumentations"):
            trainer.validator.dataset.albumentations.transform = A.Compose(custom_transforms)

    # Также подменяем для основного тренировочного набора данных, если он уже инициализирован
    try:
        if hasattr(trainer, "train_loader") and trainer.train_loader is not None:
            if hasattr(trainer.train_loader.dataset, "albumentations"):
                trainer.train_loader.dataset.albumentations.transform = A.Compose(custom_transforms)
    except Exception:
        pass

    print("\n[INFO] Жесткий пайплайн Albumentations (темнота, смаз, шумы) успешно внедрен!\n")


def main():
    # Проверка доступности видеокарты (CUDA)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Устройство для обучения: {device}")
    if device == "cpu":
        print("ВНИМАНИЕ: Обучение на CPU займет много времени. Желательно задействовать GPU.")

    # 1. Загружаем модель (скачается или возьмет локальную yolo26s-pose.pt)
    model = YOLO(r"C:\Users\user\Downloads\yolo26s-pose.pt")

    # 2. Регистрируем колбэк на раннем этапе старта (до сборки батчей)
    model.add_callback("on_pretrain_routine_start", setup_custom_albumentations)

    # 3. Запускаем тренировку на датасете hand-keypoints (21 точка кисти)
    model.train(
        data="hand-keypoints.yaml",  # Автоматически скачается Ultralytics
        epochs=100,  # Количество эпох
        imgsz=320,  # Размер входного изображения
        batch=32,  # Размер батча (при нехватке памяти снизь до 8)
        device=device,
        workers=4,  # Количество потоков для загрузки данных
        project="hand_pose_project",
        name="yolo26_hands_robust_v2",

        # --- Встроенные тяжелые аугментации YOLO ---
        hsv_h=0.03,  # Защита от привязки к цвету кожи
        hsv_s=0.7,
        hsv_v=0.7,  # Глубокий разброс по яркости (темные комнаты)
        degrees=45.0,  # Вращение кистей под любыми углами
        translate=0.15,
        scale=0.6,  # Масштабирование (рука близко / далеко)
        fliplr=0.5,  # Зеркалирование (левая/правая рука)
        flipud=0.2,  # Переворот по вертикали
        mosaic=1.0,  # Склейка изображений для борьбы со сложным фоном
        mixup=0.15,  # Наложение полупрозрачных кадров
        erasing=0.3,  # Искусственное затирание частей пальцев (обучает достраивать скрытые суставы)
        close_mosaic=15  # Отключаем мозаику за 15 эпох до конца для филигранной точности суставов
    )


if __name__ == "__main__":
    main()