"""Runs the five tests in order. Stop it whenever you like: the answers so far are kept, and it goes on from there.  python run_all.py"""
import ctypes
import importlib
import os
import time
import traceback

from common import save
from local import about

if os.name == "nt":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # keeps Windows awake until this ends

save("0_laptop", about())
for name in ("test4_worth", "test3_cost", "test1_leak", "test5_student", "test2_remember"):
    start = time.time()
    print(f"\n== {name}, {time.strftime('%H:%M')}", flush=True)
    try:
        importlib.import_module(name).main()
        print(f"== {name} done in {(time.time() - start) / 60:.0f} min", flush=True)
    except Exception:
        traceback.print_exc()
