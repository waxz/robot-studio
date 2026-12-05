"""Runs an external controller's command so that it dies with the studio (studio/external.py starts it as
`python -m studio._launch CMD...`): it sets the parent-death signal (Linux: SIGTERM when the studio dies, however it
dies), checks that the studio has not died already, then replaces itself with the command (same pid, same process
group). This replaces preexec_fn, which is unsafe in a process with threads."""

from __future__ import annotations

import os
import signal
import sys


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m studio._launch COMMAND [ARGS...]", file=sys.stderr)
        return 2
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    parent = os.environ.pop("STUDIO_PARENT_PID", "")
    if parent.isdigit() and os.getppid() != int(parent):
        return 0  # the studio died before the signal was set: do not run on without it
    try:
        os.execvp(argv[0], argv)
    except OSError as e:
        print(f"Error: could not start {argv[0]}: {e}", file=sys.stderr, flush=True)
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
