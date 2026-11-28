"""Переносимый рекордер РЖЯ.

Запускается без пакета rsl2 и без моделей: только OpenCV, numpy и Pillow.
Показывает примеры жестов (коллажи 2x2), отсчитывает 3-2-1 и записывает повторы,
после чего собирает zip для отправки.

Клавиши:
  q / Esc — выход с сохранением
  s       — пропустить текущий жест
  space   — пауза между повторами; во время примера — пауза просмотра
  d       — удалить последнюю запись и записать заново
"""

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

FONT_PATHS = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
CONSENT = """Согласие на использование записей

Я разрешаю использовать эти видеозаписи исключительно для обучения и проверки
модели распознавания русского жестового языка.

- Записи хранятся под псевдонимом, без имени и контактов.
- После извлечения скелета (координат кистей и тела) видео удаляется.
- В датасете остаются только координаты жестов, без изображения лица и фона.
- Записи не публикуются и не передаются третьим лицам.

Псевдоним: {name}
Дата: {date}
"""


def font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def put(img, text, org, size=28, color=(255, 255, 255), anchor="la"):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(org, text, font=font(size), fill=color, anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def fit(img, w, h):
    scale = min(w / img.shape[1], h / img.shape[0])
    nw, nh = max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))
    out = np.zeros((h, w, 3), np.uint8)
    res = cv2.resize(img, (nw, nh))
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = res
    return out


def list_refs(refs, kind):
    d = os.path.join(refs, kind)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".mp4", ".avi", ".mov")):
            out.append({"label": os.path.splitext(fn)[0], "path": os.path.join(d, fn)})
    return out


def open_camera(index, width, height):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    try:
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass
    return cap


def make_writer(path_base, fps, size):
    for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG"), (".mp4", "avc1")):
        w = cv2.VideoWriter(path_base + ext, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w, path_base + ext
        w.release()
    return None, None


HELP_LINES = (
    "Как записывать",
    "",
    "1. Покажите жест 3 раза немного по-разному:",
    "   разный темп, высота рук и амплитуда.",
    "2. Держите жест 1-1.5 секунды, затем опустите руки.",
    "3. Смотрите пример: space — пауза, чтобы разглядеть.",
    "",
    "Клавиши:",
    "  space — пауза между повторами / пауза примера",
    "  d     — удалить последнюю запись и вернуться к ней",
    "  s     — пропустить жест",
    "  q/Esc — выход с сохранением",
    "",
    "Нажмите space или Enter, чтобы начать.",
)


def startup_dialog(args):
    """Окно настройки: имя, что записываем, камера."""
    try:
        import tkinter as tk
    except Exception:
        return None

    root = tk.Tk()
    root.title("RSL Recorder — настройка")
    root.geometry("600x780")
    root.resizable(False, False)
    result = {}

    tk.Label(root, text="Запись жестов РЖЯ", font=("Segoe UI", 18, "bold")).pack(pady=(16, 4))
    tk.Label(root, text="Имя (псевдоним):", font=("Segoe UI", 11)).pack(anchor="w", padx=24, pady=(12, 2))
    name_var = tk.StringVar(value="" if args.name == "signer" else args.name)
    tk.Entry(root, textvariable=name_var, font=("Segoe UI", 12), width=32).pack(anchor="w", padx=24)

    tk.Label(root, text="Что записываем:", font=("Segoe UI", 11)).pack(anchor="w", padx=24, pady=(14, 2))
    words_var = tk.BooleanVar(value=args.mode in ("words", "all"))
    letters_var = tk.BooleanVar(value=args.mode in ("letters", "all"))
    tk.Checkbutton(root, text="СЛОВА", variable=words_var,
                   font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=32)
    tk.Checkbutton(root, text="БУКВЫ", variable=letters_var,
                   font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=32)

    tk.Label(root, text="Камера:", font=("Segoe UI", 11)).pack(anchor="w", padx=24, pady=(14, 2))
    cam_var = tk.IntVar(value=int(args.camera))
    tk.Radiobutton(root, text="0 — встроенная", variable=cam_var, value=0,
                   font=("Segoe UI", 11)).pack(anchor="w", padx=32)
    tk.Radiobutton(root, text="1 — внешняя", variable=cam_var, value=1,
                   font=("Segoe UI", 11)).pack(anchor="w", padx=32)

    tk.Label(root, text=f"Повторов на жест: {args.reps}. Показывайте жест немного по-разному.",
             font=("Segoe UI", 10), fg="#444444").pack(anchor="w", padx=24, pady=(14, 2))

    # --- существующие сессии ---
    tk.Label(root, text="Существующие сессии (двойной клик — продолжить):",
             font=("Segoe UI", 11)).pack(anchor="w", padx=24, pady=(12, 2))
    mode_ru = {"words": "слова", "letters": "буквы", "all": "слова+буквы"}
    sessions_root = os.path.dirname(args.out) if args.out else "sessions"
    box = tk.Listbox(root, height=6, font=("Consolas", 9), activestyle="dotbox")
    box.pack(fill="x", padx=24)

    def session_rows():
        rows = []
        if not os.path.isdir(sessions_root):
            return rows
        for d in sorted(os.listdir(sessions_root), reverse=True):
            p = os.path.join(sessions_root, d)
            if not os.path.isdir(p):
                continue
            sj = os.path.join(p, "session.json")
            data = {}
            if os.path.isfile(sj):
                try:
                    with open(sj, encoding="utf-8-sig") as f:
                        data = json.load(f)
                except (OSError, ValueError):
                    data = {}
            if not data:
                name, mode = d, "all"
                for m in ("words", "letters", "all"):
                    if d.endswith("_" + m):
                        name, mode = d[: -(len(m) + 1)], m
                        break
                rows.append((d, name, mode, 0, 0, True))
                continue
            mode = data.get("mode", "all")
            reps = int(data.get("reps", 3) or 3)
            n_items = len(list_refs(args.refs, "words")) if mode in ("words", "all") else 0
            n_items += len(list_refs(args.refs, "letters")) if mode in ("letters", "all") else 0
            done = data.get("done") or {}
            rows.append((d, data.get("name") or d, mode,
                         sum(len(v) for v in done.values()), n_items * reps, False))
        return rows

    def refresh():
        box.delete(0, "end")
        rows = session_rows()
        box.rows = rows
        for _d, name, mode, got, total, orphan in rows:
            prog = "нет session.json" if orphan else f"{got}/{total}"
            box.insert("end", f"{name:<14} {mode_ru.get(mode, mode):<14} {prog}")

    def delete_selected():
        from tkinter import messagebox
        sel = box.curselection()
        rows = getattr(box, "rows", [])
        if not sel or sel[0] >= len(rows):
            return
        d, name, mode, got, total, orphan = rows[sel[0]]
        note = "\n\nВ папке нет session.json — это остаток, он тоже будет удалён." if orphan else ""
        if not messagebox.askyesno(
                "Удалить сессию",
                f"Удалить сессию «{name}» ({mode_ru.get(mode, mode)})?\n"
                f"Прогресс {got}/{total} и все записи будут удалены.{note}"):
            return
        errors = []

        def onerr(func, p, exc):
            errors.append(f"{p}: {exc[1]}")

        path = os.path.join(sessions_root, d)
        shutil.rmtree(path, onerror=onerr)
        safe = d[: -(len(mode) + 1)] if d.endswith("_" + mode) else d
        removed_zips = 0
        try:
            for fn in os.listdir(sessions_root):
                if fn.startswith("session_") and fn.endswith(f"_{safe}.zip"):
                    try:
                        os.remove(os.path.join(sessions_root, fn))
                        removed_zips += 1
                    except OSError as exc:
                        errors.append(f"{fn}: {exc}")
        except OSError as exc:
            errors.append(str(exc))
        refresh()
        if errors:
            messagebox.showerror("Не удалось удалить",
                                 "Не удалось удалить:\n" + "\n".join(errors[:5]))
        else:
            tail = f"\nАрхивов удалено: {removed_zips}." if removed_zips else ""
            messagebox.showinfo("Готово", f"Сессия «{name}» удалена.{tail}")

    def use_selected(_event=None):
        sel = box.curselection()
        rows = getattr(box, "rows", [])
        if not sel or sel[0] >= len(rows):
            return
        _d, name, mode, _got, _total, _orphan = rows[sel[0]]
        name_var.set(name)
        words_var.set(mode in ("words", "all"))
        letters_var.set(mode in ("letters", "all"))

    box.bind("<Double-Button-1>", use_selected)
    row = tk.Frame(root)
    row.pack(fill="x", padx=24, pady=(4, 0))
    tk.Button(row, text="Удалить выбранную", command=delete_selected,
              font=("Segoe UI", 10), fg="#b00020").pack(side="left")
    tk.Button(row, text="Обновить", command=refresh, font=("Segoe UI", 10)).pack(side="left", padx=8)
    tk.Button(row, text="Перезаписать жесты…", command=lambda: redo_dialog(),
              font=("Segoe UI", 10), fg="#8a4b00").pack(side="left")

    err = tk.Label(root, text="", fg="#b00020", font=("Segoe UI", 10))
    err.pack(anchor="w", padx=24)

    def collect():
        name = name_var.get().strip()
        words, letters = bool(words_var.get()), bool(letters_var.get())
        if not name:
            err.config(text="Введите имя (псевдоним).")
            return None
        if not (words or letters):
            err.config(text="Выберите хотя бы одно: СЛОВА или БУКВЫ.")
            return None
        if words and letters:
            mode = "all"
        elif words:
            mode = "words"
        else:
            mode = "letters"
        return dict(name=name, mode=mode, camera=int(cam_var.get()))

    def start():
        cfg = collect()
        if cfg is None:
            return
        result.update(cfg)
        root.destroy()

    def redo_dialog():
        cfg = collect()
        if cfg is None:
            return
        kinds = []
        if cfg["mode"] in ("words", "all"):
            kinds.append("words")
        if cfg["mode"] in ("letters", "all"):
            kinds.append("letters")
        labels = []
        for k in kinds:
            labels += [it["label"] for it in list_refs(args.refs, k)]
        top = tk.Toplevel(root)
        top.title("Перезаписать выбранные")
        top.geometry("380x560")
        tk.Label(top, text="Отметьте жесты (Ctrl — несколько):",
                 font=("Segoe UI", 11)).pack(pady=(10, 4))
        frame = tk.Frame(top)
        frame.pack(fill="both", expand=True, padx=12)
        sb = tk.Scrollbar(frame, orient="vertical")
        lb = tk.Listbox(frame, selectmode="extended", exportselection=False,
                        yscrollcommand=sb.set, font=("Segoe UI", 10))
        sb.config(command=lb.yview)
        lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        for lab in labels:
            lb.insert("end", lab)

        def ok():
            sel = [lb.get(i) for i in lb.curselection()]
            if not sel:
                return
            result.update(cfg)
            result["redo"] = ",".join(sel)
            top.destroy()
            root.destroy()

        row2 = tk.Frame(top)
        row2.pack(pady=8)
        tk.Button(row2, text="Начать перезапись", command=ok,
                  font=("Segoe UI", 11, "bold"), bg="#b26a00", fg="white").pack(side="left", padx=6)
        tk.Button(row2, text="Отмена", command=top.destroy,
                  font=("Segoe UI", 10)).pack(side="left")

    def cancel():
        result.clear()
        root.destroy()

    tk.Button(root, text="Начать запись", command=start, font=("Segoe UI", 12, "bold"),
              bg="#2e7d32", fg="white", width=20, height=2).pack(pady=(16, 6))
    tk.Button(root, text="Отмена", command=cancel, font=("Segoe UI", 10)).pack()
    refresh()
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.mainloop()
    return result or None


class Recorder:
    def __init__(self, args):
        self.a = args
        self.win = "RSL Recorder"
        self.items = []
        self.kind_of = {}
        if args.mode in ("words", "all"):
            for it in list_refs(args.refs, "words"):
                self.items.append(it)
                self.kind_of[it["label"]] = "слово"
        if args.mode in ("letters", "all"):
            for it in list_refs(args.refs, "letters"):
                self.items.append(it)
                self.kind_of[it["label"]] = "буква"
        self.videos = os.path.join(args.out, "videos")
        os.makedirs(self.videos, exist_ok=True)
        self.session_path = os.path.join(args.out, "session.json")
        self.started = datetime.now().isoformat(timespec="seconds")
        self.done = self._load_done()
        redo = [s.strip() for s in str(getattr(args, "redo", "") or "").split(",") if s.strip()]
        if redo:
            keep = set(redo)
            for label in list(keep):
                for rep in self.done.pop(label, []):
                    for ext in (".mp4", ".avi"):
                        p = os.path.join(self.videos, f"{label}_{rep:02d}{ext}")
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
            self.items = [it for it in self.items if it["label"] in keep]
            self.save_session()
        self.history = []
        self.note = ("", 0.0)
        self.paused = False
        self.quit = False
        self.skip_item = False
        self.jump_to = None

    def _load_done(self):
        if not os.path.exists(self.session_path):
            return {}
        try:
            with open(self.session_path, encoding="utf-8") as f:
                return json.load(f).get("done", {})
        except Exception:
            return {}

    def save_session(self):
        data = {
            "name": self.a.name,
            "mode": self.a.mode,
            "reps": self.a.reps,
            "started": self.started,
            "updated": datetime.now().isoformat(timespec="seconds"),
            "items": [i["label"] for i in self.items],
            "done": self.done,
        }
        with open(self.session_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    def key(self):
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            self.quit = True
        elif k == ord("s"):
            return "skip"
        elif k == ord("d"):
            return "undo"
        elif k == 32:
            self.paused = not self.paused
        return None

    def delete_last(self):
        """Удалить последнюю запись и вернуть её повтор в очередь."""
        if self.history:
            label, rep, path = self.history.pop()
        else:
            best = None
            for lab, reps in self.done.items():
                for r in reps:
                    if best is None or (r, lab) > (best[1], best[0]):
                        best = (lab, r)
            if best is None:
                return "нечего удалять"
            label, rep = best
            path = None
            for ext in (".mp4", ".avi"):
                p = os.path.join(self.videos, f"{label}_{rep:02d}{ext}")
                if os.path.exists(p):
                    path = p
                    break
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        reps = [r for r in self.done.get(label, []) if r != rep]
        if reps:
            self.done[label] = reps
        else:
            self.done.pop(label, None)
        self.save_session()
        kind = self.kind_of.get(label, "жест")
        self.note = (f"удалена запись: {kind} {label.upper()}", time.time())
        for i, it in enumerate(self.items):
            if it["label"] == label:
                self.jump_to = i
                break
        return self.note[0]

    def header(self, img, idx):
        img = put(img, f"{self.a.name}", (16, 12), 22, (160, 220, 255))
        img = put(img, f"{idx + 1} / {len(self.items)}", (img.shape[1] - 16, 12), 22,
                  (200, 200, 200), anchor="ra")
        if self.paused:
            img = put(img, "ПАУЗА (space)", (img.shape[1] // 2, 60), 30, (0, 220, 255), anchor="ma")
        if self.note[0] and time.time() - self.note[1] < 2.5:
            img = put(img, self.note[0], (img.shape[1] // 2, 104), 26, (90, 255, 140), anchor="ma")
        return img

    def play_demo(self, item, idx):
        cap = cv2.VideoCapture(item["path"])
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            return
        demo_paused = False
        for play in range(self.a.plays):
            for f in frames:
                if self.quit:
                    return
                shown = False
                while not shown:
                    canvas = np.zeros((720, 1280, 3), np.uint8)
                    canvas[:, :] = (18, 20, 26)
                    canvas[60:660] = fit(f, 1280, 600)
                    canvas = self.header(canvas, idx)
                    canvas = put(canvas, f"Пример {play + 1}/{self.a.plays}: {item['label']}",
                                 (640, 16), 34, (255, 255, 255), anchor="ma")
                    if demo_paused:
                        canvas = put(canvas, "ПАУЗА ПРИМЕРА (space — дальше)",
                                     (640, 622), 26, (0, 220, 255), anchor="ma")
                    cv2.imshow(self.win, canvas)
                    k = cv2.waitKey(40) & 0xFF
                    if k in (27, ord("q")):
                        self.quit = True
                        return
                    if k == ord("s"):
                        self.skip_item = True
                        return
                    if k == ord("d"):
                        self.delete_last()
                        return
                    if k == 32:
                        demo_paused = not demo_paused
                    if not demo_paused:
                        shown = True

    def countdown(self, idx):
        for n in (3, 2, 1):
            t0 = time.time()
            while time.time() - t0 < 1.0:
                if self.quit:
                    return
                if self.key() == "skip":
                    self.skip_item = True
                    return
                ok, frame = self.cap.read()
                if not ok:
                    continue
                img = np.zeros((720, 1280, 3), np.uint8)
                img[60:660] = fit(frame, 1280, 600)
                img = self.header(img, idx)
                img = put(img, str(n), (640, 380), 220, (80, 220, 255), anchor="mm")
                cv2.imshow(self.win, img)
                cv2.waitKey(1)

    def record(self, item, rep, idx):
        base = os.path.join(self.videos, f"{item['label']}_{rep:02d}")
        writer, path = make_writer(base, 30.0, (1280, 720))
        if writer is None:
            print("[!] не удалось открыть видеописатель")
            return None
        t0 = time.time()
        while time.time() - t0 < self.a.seconds:
            if self.quit:
                break
            ok, frame = self.cap.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (1280, 720))
            writer.write(frame)
            img = frame.copy()
            img = self.header(img, idx)
            img = put(img, f"REC  {item['label']}  повтор {rep}/{self.a.reps}",
                      (640, 70), 32, (80, 80, 255), anchor="ma")
            left = max(0.0, 1.0 - (time.time() - t0) / self.a.seconds)
            cv2.rectangle(img, (40, 660), (1240, 690), (50, 50, 50), -1)
            cv2.rectangle(img, (40, 660), (40 + int(1200 * (1 - left)), 690), (0, 200, 80), -1)
            self.last_frame = img.copy()
            cv2.imshow(self.win, img)
            if self.key() == "skip":
                self.skip_item = True
                break
        writer.release()
        if self.skip_item and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
            return None
        return path

    def review(self, item, rep, idx):
        """После записи: y — сохранить, n — переснять (с повтором примеров)."""
        base = getattr(self, "last_frame", None)
        while True:
            if base is not None:
                img = cv2.resize(base, (1280, 720))
            else:
                img = np.zeros((720, 1280, 3), np.uint8)
            img = cv2.addWeighted(img, 0.45, np.zeros_like(img), 0.55, 0)
            img = put(img, "Сохранить запись?", (640, 230), 46, (255, 255, 255), anchor="ma")
            img = put(img, f"{item['label']} — повтор {rep}/{self.a.reps}",
                      (640, 310), 30, (200, 220, 255), anchor="ma")
            img = put(img, "Y — сохранить      N — переснять с примерами",
                      (640, 420), 30, (90, 255, 140), anchor="ma")
            img = put(img, "y / Enter / space — сохранить,  n — переснять,  q — выход",
                      (640, 480), 22, (170, 170, 170), anchor="ma")
            cv2.imshow(self.win, img)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("y"), 13, 32):
                return "keep"
            if k in (ord("n"), 8, 127):
                return "retry"
            if k in (27, ord("q")):
                self.quit = True
                return "quit"

    def show_help(self):
        """Инструкция по клавишам перед началом записи."""
        if getattr(self.a, "no_gui", False):
            return True
        w, h = 1280, 720
        while True:
            img = np.full((h, w, 3), 26, np.uint8)
            img = put(img, "Перед началом", (w // 2, 56), 40, (235, 235, 235), anchor="mm")
            y = 100
            step = min(38, max(26, (h - 190) // max(1, len(HELP_LINES))))
            size = min(26, max(20, step - 8))
            for line in HELP_LINES:
                if line:
                    img = put(img, line, (70, y), size, (212, 212, 212))
                y += step
            img = put(img, "space / Enter — начать,  q — выход",
                      (w // 2, h - 36), 26, (150, 225, 255), anchor="mm")
            cv2.imshow(self.win, img)
            k = cv2.waitKey(30) & 0xFF
            if k in (13, 32):
                return True
            if k in (27, ord("q")):
                self.quit = True
                return False

    def run(self):
        self.started = datetime.now().isoformat(timespec="seconds")
        self.cap = open_camera(self.a.camera, self.a.width, self.a.height)
        if self.cap is None:
            print("[!] камера не найдена")
            return 2
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, 1280, 720)
        saved = sum(len(v) for v in self.done.values())
        if saved:
            print(f"[i] продолжаю: уже записано повторов {saved}")
        try:
            if not self.show_help():
                return 0
            idx = 0
            while idx < len(self.items) and not self.quit:
                item = self.items[idx]
                reps = self.done.get(item["label"], [])
                todo = [r for r in range(1, self.a.reps + 1) if r not in reps]
                if not todo:
                    idx += 1
                    continue
                self.skip_item = False
                self.play_demo(item, idx)
                if self.jump_to is not None:
                    idx = self.jump_to
                    self.jump_to = None
                    continue
                if self.quit or self.skip_item:
                    idx += 1
                    continue
                jumped = False
                for rep in todo:
                    while self.paused and not self.quit:
                        if self.key() == "undo":
                            self.delete_last()
                            jumped = True
                            break
                        ok, frame = self.cap.read()
                        if ok:
                            img = np.zeros((720, 1280, 3), np.uint8)
                            img[60:660] = fit(frame, 1280, 600)
                            img = self.header(img, idx)
                            cv2.imshow(self.win, img)
                            cv2.waitKey(1)
                    if jumped or self.jump_to is not None:
                        break
                    self.countdown(idx)
                    if self.quit:
                        break
                    first_take = True
                    while not self.quit:
                        if not first_take:
                            self.play_demo(item, idx)
                            if self.jump_to is not None or self.skip_item or self.quit:
                                break
                            self.countdown(idx)
                            if self.quit:
                                break
                        first_take = False
                        path = self.record(item, rep, idx)
                        if path is None:
                            break
                        act = self.review(item, rep, idx)
                        if act == "keep":
                            reps = sorted(set(reps + [rep]))
                            self.done[item["label"]] = reps
                            self.save_session()
                            self.history.append((item["label"], rep, path))
                            time.sleep(0.4)
                            break
                        if os.path.exists(path):
                            try:
                                os.remove(path)
                            except OSError:
                                pass
                        if act == "quit":
                            break
                    if self.jump_to is not None:
                        break
                if self.jump_to is not None:
                    idx = self.jump_to
                    self.jump_to = None
                else:
                    idx += 1
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
        self.save_session()
        self.write_consent()
        return self.make_zip()

    def write_consent(self):
        with open(os.path.join(self.a.out, "consent.txt"), "w", encoding="utf-8") as f:
            f.write(CONSENT.format(name=self.a.name, date=datetime.now().strftime("%d.%m.%Y")))

    def make_zip(self):
        parent = os.path.dirname(os.path.abspath(self.a.out)) or "."
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.a.name) or "signer"
        zpath = os.path.join(parent, f"session_{datetime.now():%Y%m%d_%H%M}_{safe}.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _dirs, files in os.walk(self.a.out):
                for fn in files:
                    p = os.path.join(root, fn)
                    z.write(p, os.path.relpath(p, self.a.out))
        print(f"[+] готово: {zpath}")
        return 0


def check(refs, mode):
    total = 0
    for kind in ("words", "letters"):
        refs_list = list_refs(refs, kind)
        total += len(refs_list)
        print(f"{kind}: {len(refs_list)}")
        for r in refs_list[:3]:
            print("  ", r["label"], os.path.getsize(r["path"]))
    return 0 if total else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="RSL Recorder: запись жестов по примерам")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default="signer")
    ap.add_argument("--mode", default="all", choices=("words", "letters", "all"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--plays", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fresh", action="store_true",
                    help="начать заново: удалить прогресс и записи этого псевдонима")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-gui", action="store_true",
                    help="не показывать стартовое окно (имя и режим берутся из аргументов)")
    ap.add_argument("--redo", default="",
                    help="перезаписать только эти жесты (через запятую)")
    args = ap.parse_args(argv)
    if args.check:
        return check(args.refs, args.mode)
    if not args.no_gui:
        picked = startup_dialog(args)
        if picked is None:
            return 0
        args.name = picked["name"]
        args.mode = picked["mode"]
        args.camera = int(picked["camera"])
        args.redo = picked.get("redo", "")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in args.name) or "signer"
    if not args.out:
        args.out = os.path.join("sessions", f"{safe}_{args.mode}")
    if args.fresh and os.path.isdir(args.out):
        shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out, exist_ok=True)
    return Recorder(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
