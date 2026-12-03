"""Environment probe, run by `studio doctor` with each simulator's interpreter.

Standard library only: it must run in any venv, before anything is installed. Prints one JSON object.

    python -I probe.py [--import-torch] PACKAGE...
"""

import json
import platform
import sys
from importlib import metadata


def main(argv):
    import_torch = "--import-torch" in argv
    names = [a for a in argv if not a.startswith("--")]
    packages = {}
    for name in names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    out = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "packages": packages,
    }
    if import_torch and packages.get("torch"):
        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            out["torch"] = {
                "cuda_build": torch.version.cuda,
                "cuda_available": cuda_ok,
                "device": torch.cuda.get_device_name(0) if cuda_ok else None,
            }
        except Exception as e:  # report, never crash the probe
            out["torch"] = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
