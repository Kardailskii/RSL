# -=-=-=-=-=-=-=-=-=-= D18: экспорт моделей для ускорения -=-=-=-=-=-=-=-=-=-=
# Ultralytics умеет компилировать модели: TensorRT (.engine) для NVIDIA GPU
# или ONNX (.onnx) как переносимый вариант. pose_hands.py сам подхватит
# скомпилированный файл, если он лежит рядом с .pt (см. resolve_model_path).
#
# Запуск:
#     python export_models.py                 # пробует TensorRT (fp16), иначе ONNX
#     python export_models.py --format onnx   # только ONNX
#     python export_models.py --format engine --imgsz 480
#     python export_models.py --check         # только проверить, что установлено
#
# Внимание: .engine привязан к конкретной GPU/версии TensorRT/драйверу.
# Переносить его на другую машину нельзя — экспортируйте заново.
import argparse
import importlib.util
import os

from ultralytics import YOLO

# те же пути, что в pose_hands.py (веса лежат в ai-engine/models, локально, не в git)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
POSE_MODEL = os.path.join(MODELS_DIR, "yolo26s-pose.pt")
HAND_MODEL = os.path.join(MODELS_DIR, "yolo26_hands_robust_v2.pt")

# размеры входа под задачи: тело крупнее, кисть — её же кроп 320
MODELS = (("pose", POSE_MODEL, 480), ("hand", HAND_MODEL, 320))


def installed(module):
    """Есть ли python-пакет (tensorrt / onnxruntime / onnx)."""
    return importlib.util.find_spec(module) is not None


def check_env():
    """Показать, что установлено, и подсказать команду установки."""
    print("проверка окружения для D18:")
    print("  tensorrt:   ", "есть" if installed("tensorrt") else "нет  (pip install tensorrt)")
    print("  onnx:       ", "есть" if installed("onnx") else "нет  (pip install onnx)")
    print("  onnxruntime:", "есть" if installed("onnxruntime")
          else "нет  (pip install onnxruntime-gpu)")
    print("  torch:", end=" ")
    try:
        import torch
        print(torch.__version__, "| cuda:", torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        print("не установлен")


def export(fmt, imgsz_override=None):
    """Экспортировать обе модели в выбранный формат."""
    if fmt == "engine" and not installed("tensorrt"):
        print("[!] TensorRT не установлен — переключаюсь на ONNX")
        fmt = "onnx"
    if fmt == "onnx" and not installed("onnx"):
        print("[!] Пакет onnx не установлен. Установи: pip install onnx onnxruntime-gpu")
        return 1
    for name, path, imgsz in MODELS:
        if not os.path.exists(path):
            print(f"[!] {name}: нет файла {path}")
            continue
        size = int(imgsz_override or imgsz)
        print(f"\n[{name}] экспорт {os.path.basename(path)} -> {fmt}, imgsz={size}...")
        model = YOLO(path)
        kwargs = {"format": fmt, "imgsz": size}
        if fmt == "engine":
            kwargs["half"] = True
        try:
            out = model.export(**kwargs)
            print(f"[{name}] готово: {out}")
        except Exception as exc:  # noqa: BLE001
            print(f"[{name}] не удалось: {exc}")
    print("\nПосле экспорта запусти pose_hands.py как обычно — скомпилированная "
          "модель подхватится автоматически (если не понравится, просто удали .engine/.onnx).")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Экспорт моделей YOLO для ускорения (D18)")
    parser.add_argument("--format", choices=("engine", "onnx"), default="engine",
                        help="формат: engine (TensorRT) или onnx")
    parser.add_argument("--imgsz", type=int, default=None, help="переопределить размер входа")
    parser.add_argument("--check", action="store_true", help="только проверить окружение")
    args = parser.parse_args()
    check_env()
    if args.check:
        return 0
    return export(args.format, args.imgsz)


if __name__ == "__main__":
    raise SystemExit(main())
