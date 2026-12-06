"""flowkern.c, compiled on first use with the system's C compiler and loaded with ctypes: the material flow's per-step
inner loops (the traction) and the IO bridge's float arrays as JSON. The library is cached by the source's hash under
~/.cache/robot_studio/kernels; without a compiler (or STUDIO_NO_CKERNEL=1) load() is None and flow.py runs its numpy
code, which gives the same results."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SRC = Path(__file__).with_name("flowkern.c")
CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "kernels"
_lib: ctypes.CDLL | None | bool = False  # False: not tried yet
error: str = ""  # why there is none


def load() -> ctypes.CDLL | None:
    global _lib, error
    if _lib is not False:
        return _lib
    _lib = None
    if os.environ.get("STUDIO_NO_CKERNEL"):
        error = "STUDIO_NO_CKERNEL is set"
        return None
    try:
        src = SRC.read_bytes()
        so = CACHE / f"flowkern-{hashlib.sha256(src).hexdigest()[:16]}.so"
        if not so.exists():
            cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            if not cc:
                error = "no C compiler (cc, gcc or clang)"
                return None
            CACHE.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:  # built aside, renamed into place: never half a file
                out = Path(tmp) / so.name
                r = subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", str(out), str(SRC), "-lm"],
                                   capture_output=True, text=True, timeout=120)
                if r.returncode != 0:
                    error = f"{cc} failed: {r.stderr.strip()[-400:]}"
                    return None
                os.replace(out, so)
        lib = ctypes.CDLL(str(so))
    except (OSError, subprocess.SubprocessError) as e:
        error = str(e)
        return None
    P, I, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.traction.argtypes = [I, P, I, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, D, P, P, P, I, P, P, P, P, P, P, P]
    lib.traction.restype = I
    lib.json_rows.argtypes = [P, I, I, I, P, I]
    lib.json_rows.restype = I
    lib.parcels_on_json.argtypes = [P, P, I, P, I, P, P, P, P, I, P, I, P]
    lib.parcels_on_json.restype = I
    lib.parcels_on_rows.argtypes = [P, P, I, P, I, P, P, P, P, P, I, P]
    lib.parcels_on_rows.restype = I
    _lib = lib
    return lib


SLOTS = 8
TOUCH = ctypes.c_int32 * (1 + 2 * SLOTS)  # flowkern.c's Touch: n, u[SLOTS], c[SLOTS]


def json_rows(a, digits: int = 4) -> str | None:
    """A float array (n, k) or (n,) as JSON, each value rounded to `digits` decimals (as round(x, digits)); None
    without the library."""
    import numpy as np

    lib = load()
    if lib is None:
        return None
    a = np.ascontiguousarray(a, dtype=np.float64)
    rows, cols = (a.shape[0], a.shape[1]) if a.ndim == 2 else (a.shape[0], 0)
    cap = 32 * max(1, a.size) + 2 * rows + 8
    buf = ctypes.create_string_buffer(cap)
    n = lib.json_rows(a.ctypes.data, rows, cols, digits, buf, cap)
    return None if n < 0 else ctypes.string_at(buf, n).decode()
