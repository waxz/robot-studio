"""IK solvers: the built-in ones and yours, all the same kind of file, run and checked the same way (the
Kinematics tab's solver menu, the 3D target, benchmarks, the arm comparison).

A solver is a Python file: studio/ik_solvers/ holds the built-in ones (numerical.py: damped least squares;
analytical.py: every exact solution) and examples; a workspace's `ik_solvers/` folder holds yours:

    NAME = "My solver"                       # shown in the menu (default: the file name)
    DESCRIPTION = "one line"                 # optional

    def solve(problem):
        q = problem.seed.copy()              # joint values in chain order (rad, m)
        ...                                  # problem.fk(q), problem.jacobian(q), problem.error(q), ...
        return q                             # one solution, a list of them, or None (no solution)

The studio verifies every returned solution with Pinocchio's forward kinematics (position and rotation error) and the
joint limits, times the call, and keeps what it printed. A file is reloaded whenever it changes on disk: edit, save,
solve again. Solvers run in the studio's process (your own code, like any script you run).

`Problem` (everything in the robot's root frame, joint vectors in chain order):
    joints, lower, upper           names, limits (arrays; +-pi where a joint has none)
    limited                        which joints have limits (clip leaves the others alone)
    seed                           the current joint values (start here)
    target                         4x4 pose to reach (the frame's)
    orientation                    False: only the position matters
    tol_pos, tol_rot               when a solution counts as reached (m, rad)
    fk(q) -> 4x4                   the frame's pose
    jacobian(q) -> 6 x n           rows vx vy vz wx wy wz at the frame's origin, root axes (Pinocchio
                                   LOCAL_WORLD_ALIGNED); matches error()
    error(q) -> 6                  [target position - position, log of the rotation error] (zeros for the rotation
                                   when orientation is False)
    axes(q) -> (points, dirs)      each joint's axis line (n x 3 each), for geometric solvers (CCD)
    clip(q) -> q                   into the limits
    random(rng) -> q               uniform within the limits
    options                        what the caller asked for: {"restarts": 0} while dragging the 3D target, ...
    info                           a dict the solver may fill (iterations, method, ...): returned with the result
    kin, frame                     the Pinocchio model (studio/kinematics.py) and the link, for solvers that need
                                   more than the helpers (the analytical one: the arm's geometry)

Built-in solvers set ID (a short name: "num", "all") and KIND = "builtin"; the examples KIND = "example".
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import sys
import time
import traceback
from pathlib import Path

import numpy as np

BUILTIN_DIR = Path(__file__).with_name("ik_solvers")
FOLDER = "ik_solvers"
_cache: dict[str, tuple[float, object]] = {}


def solver_dirs(workspaces: list[Path] | None) -> list[Path]:
    return [Path(w) / FOLDER for w in workspaces or []] + [BUILTIN_DIR]


def discover(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.py")):
            if f.name.startswith("_"):
                continue
            entry = {"id": f"file:{f.resolve()}", "file": str(f.resolve()), "builtin": d == BUILTIN_DIR,
                     "kind": "example" if d == BUILTIN_DIR else "yours", "name": f.stem, "description": "",
                     "error": None}
            try:
                meta = _read_meta(f)
                entry["name"] = meta.get("NAME", f.stem)
                entry["description"] = meta.get("DESCRIPTION", "")
                if d == BUILTIN_DIR:
                    entry["kind"] = meta.get("KIND", "example")
                    if meta.get("ID"):
                        entry["id"] = meta["ID"]
                if not meta.get("solve"):
                    entry["error"] = "no solve(problem) function"
            except (SyntaxError, ValueError, OSError) as e:  # listed with its error: fix the file
                entry["error"] = f"{type(e).__name__}: {e}"
            out.append(entry)
    return out


def _read_meta(path: Path) -> dict:
    """A solver file's NAME, DESCRIPTION, KIND, ID (plain string constants) and whether it defines solve(), read
    without running it: listing the solvers runs none of their code (a file of a project from elsewhere)."""
    import ast

    tree = ast.parse(Path(path).read_text(), filename=str(path))
    out: dict = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "solve":
            out["solve"] = True
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("NAME", "DESCRIPTION", "KIND", "ID"):
                    out[t.id] = node.value.value
    return out


def load(path: Path):
    """The module of a solver file, reloaded when the file changed."""
    path = Path(path).resolve()
    mtime = path.stat().st_mtime_ns
    hit = _cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    name = "studio_ik_" + hashlib.sha1(str(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ next to your solver files
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    _cache[str(path)] = (mtime, mod)
    return mod


class Problem:
    def __init__(self, kin, frame: str, target_root: np.ndarray, seed: dict, orientation: bool = True,
                 joints: list[str] | None = None, tol_pos: float = 1e-4, tol_rot: float = 1e-3):
        self._k, self.frame = kin, frame
        self._fid = kin.frame_id(frame)
        self.joints = [n for n in (joints or kin.chain(frame)) if n in kin.by_name]
        if not self.joints:
            raise ValueError(f"no joint moves '{frame}'")
        js = [kin.by_name[n] for n in self.joints]
        self.kin = kin
        self.limited = np.array([j["nq"] == 1 and bool(np.isfinite(j["lower"])) and j["upper"] > j["lower"] for j in js])
        self.lower = np.array([j["lower"] if lim else -np.pi for j, lim in zip(js, self.limited)])
        self.upper = np.array([j["upper"] if lim else np.pi for j, lim in zip(js, self.limited)])
        self.options: dict = {}
        self.info: dict = {}
        self.seed = np.array([float(seed.get(n, 0.0)) for n in self.joints])
        self.target = np.asarray(target_root, float)
        self.orientation = bool(orientation)
        self.tol_pos, self.tol_rot = tol_pos, tol_rot
        self._base = dict(seed)  # joints outside the chain stay as they are
        self._cols = [kin.by_name[n]["idx_v"] for n in self.joints]
        self.calls = {"fk": 0, "jacobian": 0}

    def values(self, q) -> dict:
        return {**self._base, **{n: float(v) for n, v in zip(self.joints, np.asarray(q, float))}}

    def fk(self, q) -> np.ndarray:
        self.calls["fk"] += 1
        return self._k.placement(self.frame, self.values(q))

    def jacobian(self, q) -> np.ndarray:
        self.calls["jacobian"] += 1
        pin = self._k.pin
        J = pin.computeFrameJacobian(self._k.model, self._k.data, self._k.q_of(self.values(q)), self._fid,
                                     pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return np.asarray(J).reshape(6, -1)[:, self._cols]

    def error(self, q) -> np.ndarray:
        T = self.fk(q)
        e = np.zeros(6)
        e[:3] = self.target[:3, 3] - T[:3, 3]
        if self.orientation:
            e[3:] = self._k.pin.log3(self.target[:3, :3] @ T[:3, :3].T)
        return e

    def axes(self, q) -> tuple[np.ndarray, np.ndarray]:
        k, pin = self._k, self._k.pin
        data = k.model.createData()
        pin.forwardKinematics(k.model, data, k.q_of(self.values(q)))
        pts, dirs = [], []
        for n in self.joints:
            jid = k.model.getJointId(n)
            jm = k.model.joints[jid]
            short = jm.shortname()
            local = np.asarray(jm.extract().axis, float) if "Unaligned" in short else \
                np.asarray({"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}.get(short[-1], [0, 0, 1]), float)
            pts.append(data.oMi[jid].translation.copy())
            dirs.append(data.oMi[jid].rotation @ local)
        return np.asarray(pts), np.asarray(dirs)

    def clip(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        return np.where(self.limited, np.clip(q, self.lower, self.upper), q)

    def random(self, rng) -> np.ndarray:
        return rng.uniform(self.lower, self.upper)


def _as_solutions(out, problem: Problem) -> list[np.ndarray]:
    """What solve() returned, as joint vectors: None, one vector (list, array, or {joint: value}: missing joints keep
    the seed), or a list / 2-D array of them (mixed is fine)."""
    if out is None:
        return []
    if isinstance(out, dict):
        return [np.array([float(out.get(n, problem.seed[i])) for i, n in enumerate(problem.joints)])]
    if isinstance(out, (list, tuple)) and out and not np.isscalar(out[0]):
        return [s for o in out for s in _as_solutions(o, problem)]
    arr = np.asarray(out, float)
    if arr.ndim == 1:
        return [arr]
    return [row for row in arr]


def run(path: Path, problem: Problem, label=None) -> dict:
    """Run a solver file on a problem: its solutions, each verified; the time; what it printed; its error."""
    log = io.StringIO()
    t0 = time.perf_counter()
    try:
        mod = load(path)
        with contextlib.redirect_stdout(log):
            out = mod.solve(problem)
        ms = 1000 * (time.perf_counter() - t0)
        sols = _as_solutions(out, problem)
    except Exception:
        return {"solutions": [], "ms": 1000 * (time.perf_counter() - t0), "log": log.getvalue()[-4000:],
                "error": traceback.format_exc(limit=-4)[-3000:], "calls": problem.calls}
    rows = []
    for q in sols:
        if q.shape != (len(problem.joints),):
            return {"solutions": [], "ms": ms, "log": log.getvalue()[-4000:], "calls": problem.calls,
                    "error": f"a solution has {q.size} values; the chain has {len(problem.joints)} joints "
                             f"({', '.join(problem.joints)})"}
        T = problem._k.placement(problem.frame, problem.values(q))
        pos = float(np.linalg.norm(T[:3, 3] - problem.target[:3, 3]))
        rot = float(np.linalg.norm(problem._k.pin.log3(problem.target[:3, :3] @ T[:3, :3].T)))
        reached = pos < problem.tol_pos and (not problem.orientation or rot < problem.tol_rot)
        within = bool(np.all(q >= problem.lower - 1e-9) and np.all(q <= problem.upper + 1e-9))
        values = problem.values(q)
        rows.append({"values": {n: values[n] for n in problem.joints}, "exact": reached, "within_limits": within,
                     "position_error": pos, "rotation_error": rot if problem.orientation else 0.0,
                     "label": label(values) if label else ""})
    seed = problem.seed
    rows.sort(key=lambda r: (not r["exact"], not r["within_limits"],
                             sum((r["values"][n] - seed[i]) ** 2 for i, n in enumerate(problem.joints))))
    return {"solutions": rows, "ms": ms, "log": log.getvalue()[-4000:], "error": None, "calls": problem.calls,
            "info": problem.info}


def solver_file(solver: str, dirs: list[Path] | None = None) -> Path:
    """The file of a solver id: a built-in short id ("num", "all"), "file:<path>", or a path. Only files in the
    solver folders (`dirs`, default: the built-in one) run."""
    dirs = [Path(d).resolve() for d in (dirs or [BUILTIN_DIR])]
    if not solver.startswith("file:") and "/" not in solver and not solver.endswith(".py"):
        for f in sorted(BUILTIN_DIR.glob("*.py")):
            if not f.name.startswith("_") and getattr(load(f), "ID", None) == solver:
                return f.resolve()
        raise KeyError(f"no built-in IK solver '{solver}'")
    path = Path(solver[5:] if solver.startswith("file:") else solver).resolve()
    if not any(d in path.parents for d in dirs + [BUILTIN_DIR.resolve()]):
        raise PermissionError(f"{path} is not in an ik_solvers folder")
    return path


def solve(kin, frame: str, target_root: np.ndarray, seed: dict | None = None, solver: str = "num",
          orientation: bool = True, joints: list[str] | None = None, options: dict | None = None,
          dirs: list[Path] | None = None, label=None) -> dict:
    """Any solver on one target (root frame): run() of its file. The studio calls every solver this way."""
    problem = Problem(kin, frame, target_root, seed or {}, orientation, joints)
    problem.options.update(options or {})
    out = run(solver_file(solver, dirs), problem, label)
    out["joints"] = problem.joints
    return out


TEMPLATE = (BUILTIN_DIR / "dls_example.py")
