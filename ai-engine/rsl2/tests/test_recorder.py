import json
import os
import tempfile
from types import SimpleNamespace

from rsl2.recorder_app import Recorder


def make_args(root):
    refs = os.path.join(root, "refs")
    os.makedirs(os.path.join(refs, "words"), exist_ok=True)
    for name in ("а", "б"):
        open(os.path.join(refs, "words", name + ".mp4"), "wb").close()
    return SimpleNamespace(mode="words", refs=refs, out=os.path.join(root, "sess"),
                           name="test", reps=1, seconds=1, plays=1, camera=0,
                           width=320, height=240)


def test_delete_last_recorded():
    with tempfile.TemporaryDirectory() as root:
        r = Recorder(make_args(root))
        path = os.path.join(r.videos, "а_01.mp4")
        open(path, "wb").close()
        r.done["а"] = [1]
        r.history.append(("а", 1, path))
        r.save_session()
        msg = r.delete_last()
        assert "удал" in msg.lower() and "а" in msg
        assert r.jump_to == 0
        assert not os.path.exists(path)
        assert r.done.get("а") in (None, [])
        data = json.load(open(r.session_path, encoding="utf-8"))
        assert data["done"].get("а") in (None, [])


def test_delete_last_after_restart():
    with tempfile.TemporaryDirectory() as root:
        ns = make_args(root)
        r = Recorder(ns)
        path = os.path.join(r.videos, "б_01.mp4")
        open(path, "wb").close()
        r.done["б"] = [1]
        r.save_session()

        r2 = Recorder(ns)
        assert r2.done == {"б": [1]}
        msg = r2.delete_last()
        assert "удал" in msg.lower()
        assert r2.jump_to == 1
        assert not os.path.exists(path)
        assert r2.done.get("б") in (None, [])


def test_progress_survives_restart():
    with tempfile.TemporaryDirectory() as root:
        ns = make_args(root)
        r = Recorder(ns)
        for name, rep in (("а", 1), ("б", 1)):
            open(os.path.join(r.videos, f"{name}_0{rep}.mp4"), "wb").close()
            r.done.setdefault(name, []).append(rep)
        r.save_session()

        r2 = Recorder(ns)
        assert r2.done == {"а": [1], "б": [1]}
