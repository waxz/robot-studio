"""A robot program: a standalone process that moves a robot in the simulator as a robot controller moves a real one.

    ~/.venv-studio/bin/python -m studio.robot_program examples/pallet_line --robot arm

It takes tasks from the line's controller (pick, place, home, stop), plans them (IK with the studio's IK solvers on
the robot's own model, Pinocchio; smooth joint-space moves), and streams joint commands to the simulator, which
answers with the robot's state. All of it over fastmq shared memory, JSON messages (studio/robot_link.py has the
topics and the messages). Nothing of it runs in the simulator's loop: replace this file with your own program (or a
real robot's driver bridge) speaking the same topics.

Time is the simulation's: a move is planned in simulated seconds and sampled at the time of each state the
simulator sends, so it pauses with the simulation and keeps up at 4 x. The program answers every state with a
command (q, dq for that time; the simulator holds it with the velocity until the next).

A pick: above the point (by `approach`), down to it, grip, wait until the simulator reports the box held, back up.
A place: above the point, down, let go, wait until released, back up. The tool points down, turned to the box's yaw
(or that + 180 degrees, whichever turns the joints less: a box is the same turned half round). The tool's approach
axis is the tool frame's axis along the last joint (the flange's normal), pointing away from the arm.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def quintic(a: float) -> tuple[float, float]:
    """Position and speed (per unit of a) of a rest-to-rest move, a in [0, 1]."""
    a = min(max(a, 0.0), 1.0)
    return a ** 3 * (10 - 15 * a + 6 * a * a), 30 * a * a * (1 - a) ** 2


class Unreachable(Exception):
    pass


class RobotProgram:
    def __init__(self, project: str | Path, robot: str, solver: str = "num", joint_speed: float = 90.0,
                 approach: float = 0.25, verbose: bool = True):
        from studio import library as lib
        from studio import robot_link as rl
        from studio.kinematics import Kinematics, _rpy_matrix
        from studio.project import load_project, worker_payload

        path = Path(project).expanduser()
        path = path / "project.yaml" if path.is_dir() else path
        proj = load_project(path)
        el = next((e for e in proj.elements if e.id == robot and e.type == "robot"), None)
        if el is None:
            raise SystemExit(f"{path}: no robot '{robot}'")
        if el.control != "external":
            print(f"note: '{robot}' has control: {el.control}; the simulator moves it only with control: external",
                  file=sys.stderr)
        payload = worker_payload(proj, path.parent, warnings=[], library=lib.library_dirs(project_dir=path.parent))
        asset = next(e for e in payload["elements"] if e["id"] == robot)["asset"]
        self.kin = Kinematics.load(asset)
        self.root = np.eye(4)  # the robot's root in the world: where the project puts it
        self.root[:3, :3] = _rpy_matrix(np.radians(el.pose.rpy_deg))
        self.root[:3, 3] = el.pose.pos
        frames = {f.name for f in self.kin.model.frames}
        self.tool = el.tool or next((n for n in ("tool0", "tcp", "ee_link", "flange") if n in frames), None)
        if self.tool not in frames:
            raise SystemExit(f"{robot}: no tool frame '{self.tool}' in {Path(asset).name}")
        self.joints = [n for n in self.kin.chain(self.tool) if n in self.kin.by_name]
        self.lo = np.array([self.kin.by_name[n]["lower"] for n in self.joints])
        self.hi = np.array([self.kin.by_name[n]["upper"] for n in self.joints])
        self.vmax = np.radians(joint_speed)
        self.approach, self.solver, self.verbose = approach, solver, verbose
        self.name = robot
        self.state_r, self.task_r = rl.Reader(rl.topic(robot, "state")), rl.Reader(rl.topic(robot, "task"))
        self.cmd_w, self.status_w = rl.Writer(rl.topic(robot, "command")), rl.Writer(rl.topic(robot, "status"))
        self.T_axes = None  # the tool's approach / side / third axes in its frame, found at the first state
        self._restart()

    # ---- state -----------------------------------------------------------------------------------------------------
    def _restart(self) -> None:
        """A new simulation (or the first): no task, nothing queued; the reference starts where the robot is."""
        self.q = None          # the reference: joint values (chain order) and speeds
        self.dq = None
        self.grip = False
        self.home = None
        self.queue: list[dict] = []
        self.task: dict | None = None
        self.steps: list = []
        self.t_last = None
        self.status = {"id": 0, "op": "", "state": "idle", "message": "", "queue": 0}
        self._sent_status = 0.0

    def log(self, *text) -> None:
        if self.verbose:
            t = f"{self.t_last:8.2f}" if self.t_last is not None else "       -"
            print(f"[{self.name} {t}]", *text, flush=True)

    def _say(self, state: str, message: str = "", **extra) -> None:
        tid, op = (self.task or {}).get("id", self.status.get("id", 0)), (self.task or {}).get("op", self.status.get("op", ""))
        self.status = {"id": tid, "op": op, "state": state, "message": message, "queue": len(self.queue), **extra}
        self._send_status()
        if message:
            self.log(f"task {tid} {op}: {state}: {message}")

    def _send_status(self) -> None:
        self.status_w.send({**self.status, "t": self.t_last, "queue": len(self.queue)})
        self._sent_status = time.monotonic()

    # ---- kinematics --------------------------------------------------------------------------------------------------
    def _values(self, q) -> dict:
        return dict(zip(self.joints, np.asarray(q, float).tolist()))

    def _find_axes(self) -> None:
        """The tool's approach axis: the tool frame's axis along the last joint, pointing away from the arm."""
        from studio.ik_plugins import Problem

        prob = Problem(self.kin, self.tool, np.eye(4), self._values(self.q))
        pts, dirs = prob.axes(prob.seed)
        T = self.kin.placement(self.tool, self._values(self.q))
        local = T[:3, :3].T @ dirs[-1]
        i = int(np.argmax(np.abs(local)))
        a = np.zeros(3)
        a[i] = np.sign(local[i]) or 1.0
        away = T[:3, :3].T @ (T[:3, 3] - pts[-1])
        if abs(away[i]) > 1e-3:
            a[i] = np.sign(away[i])
        b = np.zeros(3)
        b[(i + 1) % 3] = 1.0
        self.T_axes = np.column_stack([a, b, np.cross(a, b)])

    def _target(self, pos, yaw: float) -> np.ndarray:
        """The tool's pose (in the robot's root frame) at a world point, pointing down, its side axis at yaw."""
        a = np.array([0.0, 0.0, -1.0])
        b = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        W = np.eye(4)
        W[:3, :3] = np.column_stack([a, b, np.cross(a, b)]) @ self.T_axes.T
        W[:3, 3] = pos
        return np.linalg.inv(self.root) @ W

    def ik(self, target_root: np.ndarray, seed) -> np.ndarray | None:
        from studio.ik_plugins import solve

        out = solve(self.kin, self.tool, target_root, seed=self._values(seed), solver=self.solver)
        if out.get("error"):
            raise RuntimeError(f"IK solver '{self.solver}': {out['error'].strip().splitlines()[-1]}")
        for row in out["solutions"]:  # sorted: exact, within the limits, nearest the seed first
            if row["exact"] and row["within_limits"]:
                return np.array([row["values"][n] for n in out["joints"]])
        return None

    def _path(self, points: list, yaw: float, seed) -> list[np.ndarray]:
        """Joint values for tool positions in turn, one orientation: yaw or yaw + 180 degrees, whichever moves the
        joints less."""
        best = None
        for flip in (0.0, np.pi):
            qs, q = [], seed
            for p in points:
                q = self.ik(self._target(p, yaw + flip), q)
                if q is None:
                    break
                qs.append(q)
            else:
                cost = float(np.max(np.abs(qs[0] - seed)))
                if best is None or cost < best[0]:
                    best = (cost, qs)
        if best is None:
            raise Unreachable(f"cannot reach {np.round(points[-1], 3).tolist()} with the tool down")
        return best[1]

    # ---- tasks -----------------------------------------------------------------------------------------------------
    def _plan(self, task: dict) -> list:
        op = task.get("op")
        if op == "home":
            return [("move", self.home.copy())]
        if op in ("pick", "place"):
            pos = np.asarray(task["pos"], float)
            up = pos + [0, 0, float(task.get("approach", self.approach))]
            q_up, q_at = self._path([up, pos], np.radians(float(task.get("yaw_deg", 0.0))), self.q)
            grip = op == "pick"
            return [("move", q_up), ("move", q_at), ("grip", grip), ("move", q_up)]
        raise ValueError(f"unknown task op '{op}' (pick, place, home, stop)")

    def _start(self, t: float) -> None:
        self.task = self.queue.pop(0)
        try:
            self.steps = self._plan(self.task)
        except (Unreachable, ValueError, KeyError, RuntimeError) as e:
            self.steps = []
            self._say("error", str(e))
            self.task = None
            return
        self.step_t0 = t
        self.step_q0 = self.q.copy()
        self._say("busy", "", step=self.steps[0][0])
        self.log(f"task {self.task['id']} {self.task['op']} started")

    def _advance(self, t: float, holding: bool) -> None:
        """Where the current step has the reference now; on to the next step when it is done."""
        while self.task is not None:
            kind, arg = self.steps[0]
            dt = t - self.step_t0
            if kind == "move":
                span = np.abs(arg - self.step_q0)
                T = max(0.2, 1.875 * float(np.max(span)) / self.vmax) if span.size else 0.2
                s, ds = quintic(dt / T)
                self.q = self.step_q0 + (arg - self.step_q0) * s
                self.dq = (arg - self.step_q0) * ds / T
                finished = dt >= T
            else:  # grip: on or off, then wait for the simulator to report it
                self.grip, self.dq = bool(arg), np.zeros_like(self.q)
                finished = holding == bool(arg) and dt > 0
                if not finished and dt > 1.0:
                    self._say("error", "nothing to grip under the tool" if arg else "the box did not let go")
                    self.task, self.steps = None, []
                    return
            if not finished:
                return
            self.steps.pop(0)
            self.step_t0, self.step_q0 = self.step_t0 + (T if kind == "move" else dt), self.q.copy()
            if kind == "move":
                self.dq = np.zeros_like(self.q)
            if not self.steps:
                self._say("done", "")
                self.log(f"task {self.task['id']} {self.task['op']} done")
                self.task = None
                return

    # ---- the loop ----------------------------------------------------------------------------------------------------
    def tick(self, timeout: float = 0.05) -> bool:
        """One state in, one command out. False when no state came (the simulation is paused or not running)."""
        st = self.state_r.latest(timeout=timeout)
        for task in self.task_r.drain():
            if task.get("op") == "stop":
                self.queue.clear()
                if self.task is not None:
                    self._say("error", "stopped")
                    self.task, self.steps = None, []
            else:
                self.queue.append(task)
        if st is None:
            if time.monotonic() - self._sent_status > 0.2:
                self._send_status()
            return False
        t = float(st["t"])
        if self.t_last is not None and t < self.t_last - 1e-6:  # the simulation started again
            self.log("the simulation restarted: tasks dropped")
            self._restart()
        q_meas = np.array([float(st["joints"].get(n, 0.0)) for n in self.joints])
        if self.q is None:
            self.q, self.dq, self.home = q_meas.copy(), np.zeros(len(self.joints)), q_meas.copy()
            if self.T_axes is None:
                self._find_axes()
        self.t_last = t
        if self.task is None and self.queue:
            self._start(t)
        if self.task is not None:
            self._advance(t, bool(st.get("holding")))
        self.cmd_w.send({"t": t, "q": self._values(self.q), "dq": self._values(self.dq), "grip": self.grip, "ack": t,
                         "status": {**self.status, "queue": len(self.queue)}})  # for the simulator's display
        if time.monotonic() - self._sent_status > 0.2:
            self._send_status()
        return True

    def run(self) -> None:
        self.log(f"tool {self.tool}, {len(self.joints)} joints, IK '{self.solver}'; waiting for the simulation "
                 f"(topics {self.state_r.name} ...)")
        self._send_status()
        while True:
            self.tick()

    def close(self) -> None:
        for ch in (self.state_r, self.task_r, self.cmd_w, self.status_w):
            ch.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="the project (folder or project.yaml)")
    ap.add_argument("--robot", required=True, help="the robot element's id (control: external)")
    ap.add_argument("--solver", default="num", help="IK solver: a built-in id (num) or file:<path> (default num)")
    ap.add_argument("--joint-speed", type=float, default=90.0, help="the fastest joint, degrees/s (default 90)")
    ap.add_argument("--approach", type=float, default=0.25, help="m above a pick or place point (default 0.25)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    prog = RobotProgram(a.project, a.robot, a.solver, a.joint_speed, a.approach, verbose=not a.quiet)
    try:
        prog.run()
    except KeyboardInterrupt:
        pass
    finally:
        prog.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
