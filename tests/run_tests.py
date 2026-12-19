"""Tiny test runner (pytest isn't required):  python tests/run_tests.py [name-filter]
The same files also work with pytest if you have it installed."""
import importlib
import inspect
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    passed, failed, t0 = 0, [], time.time()
    for path in sorted(HERE.glob("test_*.py")):
        mod = importlib.import_module(path.stem)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_") or flt not in f"{path.stem}.{name}":
                continue
            t = time.time()
            try:
                fn()
                passed += 1
                print(f"  ok    {path.stem}.{name}  ({time.time() - t:.1f}s)")
            except Exception:
                failed.append(f"{path.stem}.{name}")
                print(f"  FAIL  {path.stem}.{name}\n{traceback.format_exc()}")
    print(f"\n{passed} passed, {len(failed)} failed  ({time.time() - t0:.0f}s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
