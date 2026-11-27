"""Регрессионные тесты rsl2: python -m rsl2.tests.run_all"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    name = "rstest_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    files = sorted(f for f in os.listdir(HERE)
                   if f.startswith("test_") and f.endswith(".py"))
    passed = failed = 0
    for f in files:
        path = os.path.join(HERE, f)
        try:
            mod = load(path)
            tests = [(n, getattr(mod, n)) for n in dir(mod) if n.startswith("test_")]
            for name, fn in tests:
                try:
                    fn()
                    print(f"PASS {f}::{name}")
                    passed += 1
                except Exception:
                    print(f"FAIL {f}::{name}")
                    traceback.print_exc()
                    failed += 1
        except Exception:
            print(f"FAIL {f} (import)")
            traceback.print_exc()
            failed += 1
    print(f"\nитог: {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
