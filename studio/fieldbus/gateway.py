"""The simulation's fieldbus on TCP: the inner controller studio:fieldbus.py on one side (fastmq shared memory, the
line's whole channel), PLCs and other programs on the other (framed TCP, studio/fieldbus/tcp.py), one port per
channel of a config file, each with its own input and output images.

    ~/.venv-studio/bin/python -m studio.fieldbus.gateway examples/fieldbus_line --config fieldbus.yaml
    (or in a project's controllers: {use: "studio:fieldbus_gateway", type: external, args: "--config fieldbus.yaml"})
    ~/.venv-studio/bin/python -m studio.fieldbus.gateway examples/fieldbus_line --write-config fieldbus.yaml
                                                           (a config with one channel of the whole line, to cut down)

Without --config: one channel, the whole line, on --port (the simulation's own layout).

From the simulator (fastmq topic <ns>_fieldbus_inputs): b"L" + the line's description (JSON: its two layouts), when it
changes and once a second; b"I" + an input image, every scan. Each channel's clients get their input image, its
fields taken from the simulation's (IO frames, node 0; the newest wins for a client that is behind). From a client:
an IO frame of its channel's output size sets the simulation's fields that channel has; the others stay where the
line has them (the outputs that hold it as it is, from its feedback at the first image, and the project's speeds);
the whole output image goes to the simulator (topic <ns>_fieldbus_outputs), applied at its next scan. LAYOUT_CHECK is
answered with the channel's layouts (1: both match), LAYOUT_JSON with their description, HOLD with the channel's
output image as the line is now.

The watchdog (a channel's `watchdog:`, 0.5 s by default, 0 off): once a client has written a channel's outputs, they go
to the safe state (devices.safe: conveyors, sorters and sources stopped, pushers home, no pulses; speeds, levels and
angles kept) when that client disconnects, or when no output image came for `watchdog` seconds of both the wall clock
and the simulation's time (a paused simulation never trips it). It is armed again by the next output image; a client
that connects again asks HOLD and gets the stopped line.

An output image is taken only from a client whose LAYOUT_CHECK on that connection matched, with the channel's node
(a channel of a config), and from one client a channel: the first that writes, until it disconnects.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from studio.fieldbus import tcp
from studio.fieldbus.tcp import ChannelSpec, Layout

LAYOUT_MSG, IMAGE_MSG = b"L", b"I"


class Router:
    """The channels' images mapped onto the simulation's (no I/O: the gateway's logic, tested on its own)."""

    def __init__(self, specs: list[ChannelSpec], speeds: dict[str, float] | None = None):
        owner: dict[str, str] = {}
        for s in specs:
            for dst in s.targets.values():
                if dst in owner:
                    raise ValueError(f"the simulation's {dst} is an output of channels {owner[dst]} and {s.name}")
                owner[dst] = s.name
        if any(s.inputs is None for s in specs) and len(specs) > 1:
            raise ValueError("a channel of the whole line is the only channel")
        self.specs = specs
        self.speeds = speeds or {}
        self.sim_in: Layout | None = None
        self.sim_out: Layout | None = None
        self.desc: dict | None = None
        self.layouts: list[tuple[Layout, Layout] | None] = [(s.inputs, s.outputs) if s.inputs is not None else None
                                                              for s in specs]
        self._ins: list[list[tuple[int, int]]] = [[] for _ in specs]   # (channel field, the simulation's field)
        self._outs: list[list[tuple[int, int]]] = [[] for _ in specs]
        self.out: list | None = None   # the simulation's output values: hold, then what the channels set
        self._t = None
        self._t_at: int | None = None

    def set_layout(self, desc: dict) -> list[str]:
        """The simulation's description: maps every channel onto it. What did not map (a message each)."""
        self.desc = desc
        self.sim_in = Layout.from_description(desc["inputs"])
        self.sim_out = Layout.from_description(desc["outputs"])
        si = {f.path: i for i, f in enumerate(self.sim_in.fields)}
        so = {f.path: i for i, f in enumerate(self.sim_out.fields)}
        self._t_at = si.get("clock/t_ns")
        notes = []
        for c, s in enumerate(self.specs):
            if s.inputs is None:  # the whole line
                self.layouts[c] = (self.sim_in, self.sim_out)
                self._ins[c] = [(i, i) for i in range(len(self.sim_in.fields))]
                self._outs[c] = [(i, i) for i in range(len(self.sim_out.fields))]
                continue
            for lay, src, sim, pairs, what in ((s.inputs, s.sources, si, self._ins, "input"),
                                               (s.outputs, s.targets, so, self._outs, "output")):
                pairs[c] = []
                for i, f in enumerate(lay.fields):
                    j = sim.get(src.get(f.path, f.path))
                    if j is None:
                        notes.append(f"channel {s.name}: its {what} {f.path} is the simulation's "
                                     f"{src.get(f.path, f.path)}, which it does not have (left 0)")
                    else:
                        pairs[c].append((i, j))
        self.out, self._t = None, None
        return notes

    def inputs(self, image: bytes) -> list[bytes | None]:
        """The simulation's input image -> each channel's (None: no layout yet)."""
        vals = self.sim_in.flat(image)
        t = vals[self._t_at] if self._t_at is not None else None
        if self.out is None or (t is not None and self._t is not None and t < self._t):
            self.out = self._hold(image)  # the first image, or the simulation started over
        self._t = t
        out = []
        for c, lay in enumerate(self.layouts):
            if lay is None:
                out.append(None)
                continue
            v = [0] * len(lay[0].fields)
            for i, j in self._ins[c]:
                v[i] = vals[j]
            out.append(lay[0].pack_flat(v))
        return out

    def outputs(self, c: int, image: bytes) -> bytes | None:
        """Channel c's output image -> the simulation's whole output image (None: not yet, or not its size)."""
        lay = self.layouts[c]
        if lay is None or self.out is None or len(image) != lay[1].size:
            return None
        vals = lay[1].flat(image)
        for i, j in self._outs[c]:
            self.out[j] = vals[i]
        return self.sim_out.pack_flat(self.out)

    def safe(self, c: int) -> bytes | None:
        """Channel c's outputs to the safe state (devices.safe): the simulation's whole output image (None: not yet)."""
        from studio.fieldbus.devices import KINDS, safe

        if self.out is None or not self._outs[c]:
            return None
        now = self.sim_out.unpack(self.sim_out.pack_flat(self.out))
        vals = self.sim_out.flat(self.sim_out.pack(
            {d: safe(KINDS[k], now.get(d, {})) if k in KINDS else now.get(d, {}) for d, k, _ in self.sim_out.devices}))
        for _i, j in self._outs[c]:
            self.out[j] = vals[j]
        return self.sim_out.pack_flat(self.out)

    def hold(self, c: int) -> bytes:
        """Channel c's output image as the line is now (empty: not known yet)."""
        lay = self.layouts[c]
        if lay is None or self.out is None:
            return b""
        v = [0] * len(lay[1].fields)
        for i, j in self._outs[c]:
            v[i] = self.out[j]
        return lay[1].pack_flat(v)

    def _hold(self, image: bytes) -> list:
        from studio.fieldbus.devices import KINDS, hold

        fb = self.sim_in.unpack(image)
        vals = {}
        for dev, kind, _ in self.sim_out.devices:
            k = KINDS.get(kind)
            if k is not None:
                vals[dev] = hold(k, fb.get(dev, {}), self.speeds.get(dev))
        return self.sim_out.flat(self.sim_out.pack(vals))


class Gateway:
    def __init__(self, specs: list[ChannelSpec], speeds: dict[str, float] | None = None, verbose: bool = True):
        from studio import robot_link as rl

        self.verbose = verbose
        self.router = Router(specs, speeds)
        self._lock = threading.Lock()
        self.stats = {"images_in": 0, "images_out": 0, "rejected": 0, "refused": 0, "watchdog": 0}
        n = len(specs)
        self._armed, self._writer = [False] * n, [None] * n  # a client wrote the channel's outputs; which one
        self._checked: list[set[int]] = [set() for _ in specs]  # the clients whose LAYOUT_CHECK matched
        self._refusals: dict[tuple[int, int], int] = {}  # (channel, client): its output images refused
        self._io_at: list[tuple[float, int | None]] = [(0.0, None)] * n  # its last image: wall clock, simulated ns
        self._sim_r = rl.Reader(rl.topic("fieldbus", "inputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY, raw=True)
        self._sim_w = rl.Writer(rl.topic("fieldbus", "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
        self.servers: list[tcp.TcpServer] = []
        try:
            for c, s in enumerate(specs):
                srv = tcp.TcpServer(s.host, s.port, on_frame=lambda f, c=c: self._from_client(c, f),
                                    on_connect=lambda conn, c=c: self._conn(c, conn),
                                    on_disconnect=lambda conn, c=c: self._gone(c, conn))
                srv.endian = s.endian
                self.servers.append(srv)
        except OSError:
            self.close()
            raise
        self.ports = [srv.port for srv in self.servers]
        self._stop = False

    @property
    def port(self) -> int:
        return self.ports[0]

    def _say(self, *a) -> None:
        if self.verbose:
            print("[fieldbus]", *a, flush=True)

    def _conn(self, c: int, conn: int) -> None:
        p = self.servers[c].peer(conn)
        self._say(f"{self.router.specs[c].name}: client {conn} connected from {p.address if p else '?'}")

    def _gone(self, c: int, conn: int) -> None:
        self._say(f"{self.router.specs[c].name}: client {conn} disconnected")
        self._checked[c].discard(conn)
        self._refusals.pop((c, conn), None)
        if self._armed[c] and self._writer[c] == conn:
            self._trip(c, f"its client {conn} disconnected")

    # ---- the watchdog ----------------------------------------------------------------------------------------------
    def _watch(self) -> None:
        now, t = time.monotonic(), self.router._t
        for c, spec in enumerate(self.router.specs):
            if not self._armed[c] or spec.watchdog <= 0:
                continue
            at, t_at = self._io_at[c]
            if t is not None and t_at is not None and t < t_at:  # the simulation started over
                self._io_at[c] = (now, t)
                continue
            wall = now - at
            sim = wall if t is None or t_at is None else (t - t_at) * 1e-9
            if wall > spec.watchdog and sim > spec.watchdog:
                self._trip(c, f"no output image for {wall:.2f} s ({sim:.2f} s simulated)")

    def _trip(self, c: int, why: str) -> None:
        spec = self.router.specs[c]
        with self._lock:
            if not self._armed[c]:
                return
            self._armed[c] = False
            img = self.router.safe(c)
            if img is not None:
                self._sim_w.send_json(img)
        self.stats["watchdog"] += 1
        msg = f"watchdog: {why}: the channel's outputs to the safe state (stopped, pushers home, sources off)"
        self._say(f"WARNING {spec.name}: {msg}")
        if self.servers[c].clients:
            self.servers[c].send(msg.encode(), tcp.TEXT, 0)

    def _refuse(self, c: int, f: tcp.Frame) -> str:
        """Why a client's output image is not taken ("": it is): its layout not checked, another node, or the channel
        written by another client that is still connected (one writer a channel; it goes when that one does)."""
        spec = self.router.specs[c]
        if f.conn not in self._checked[c]:
            return "no matching LAYOUT_CHECK on this connection yet (send it first; verdict 1)"
        if spec.inputs is not None and f.node != spec.node:
            return f"node {f.node}, the channel's is {spec.node}"
        w = self._writer[c]
        if w is not None and w != f.conn and self.servers[c].peer(w) is not None:
            return f"the channel's outputs are written by client {w} (one writer a channel)"
        return ""

    # ---- TCP -> simulator ------------------------------------------------------------------------------------------
    def _from_client(self, c: int, f: tcp.Frame) -> None:
        srv, spec = self.servers[c], self.router.specs[c]
        if f.type == tcp.IO:
            refused = self._refuse(c, f)
            if refused:
                self.stats["refused"] += 1
                k = self._refusals[(c, f.conn)] = self._refusals.get((c, f.conn), 0) + 1
                if k in (1, 10, 100) or k % 1000 == 0:  # told per connection, not every frame
                    self._say(f"{spec.name}: client {f.conn} (node {f.node}): output image refused: {refused}")
                    srv.send_to(f.conn, f"output image refused: {refused}".encode(), tcp.TEXT, latest=False)
                return
            with self._lock:
                img = self.router.outputs(c, f.payload)
                lay, ready = self.router.layouts[c], self.router.out is not None
                if img is not None:  # sent under the lock: two clients' images reach the simulation in order
                    self._sim_w.send_json(img)
                    self._armed[c], self._writer[c] = True, f.conn
                    self._io_at[c] = (time.monotonic(), self.router._t)
            if img is None:
                self.stats["rejected"] += 1
                if self.stats["rejected"] in (1, 10, 100) or self.stats["rejected"] % 1000 == 0:
                    msg = ("no image from the simulation yet" if lay is None or not ready else
                           f"an output image of {len(f.payload)} bytes, the channel's has {lay[1].size}")
                    self._say(f"{spec.name}: client {f.conn} (node {f.node}): {msg}")
                    srv.send_to(f.conn, msg.encode(), tcp.TEXT, latest=False)
                return
            self.stats["images_out"] += 1
        elif f.type == tcp.LAYOUT_CHECK:
            (fi, si, fo, so), _ = tcp.read_check(f.payload, spec.endian)
            lay = self.router.layouts[c]
            if lay is None:
                srv.send_to(f.conn, f.payload[:16] + b"\x02", tcp.LAYOUT_CHECK, latest=False)  # 2: none yet
                return
            ins, outs = lay
            ok = (fi, si, fo, so) == (ins.fingerprint, ins.size, outs.fingerprint, outs.size)
            (self._checked[c].add if ok else self._checked[c].discard)(f.conn)
            srv.send_to(f.conn, tcp.check_layouts(ins, outs, spec.endian, 1 if ok else 0), tcp.LAYOUT_CHECK, latest=False)
            self._say(f"{spec.name}: client {f.conn} (node {f.node}): layout check " + ("ok" if ok else
                      f"MISMATCH (its inputs {fi:08X}/{si} B, outputs {fo:08X}/{so} B; the channel's "
                      f"{ins.fingerprint:08X}/{ins.size} B, {outs.fingerprint:08X}/{outs.size} B)"))
        elif f.type == tcp.LAYOUT_JSON:
            lay = self.router.layouts[c]
            doc = {} if lay is None else {"name": spec.name, "inputs": lay[0].describe(), "outputs": lay[1].describe()}
            srv.send_to(f.conn, json.dumps(doc).encode(), tcp.LAYOUT_JSON, latest=False)
        elif f.type == tcp.HOLD:
            with self._lock:
                img = self.router.hold(c)
            srv.send_to(f.conn, img, tcp.HOLD, latest=False)

    # ---- simulator -> TCP --------------------------------------------------------------------------------------------
    def _layout(self, raw: bytes) -> None:
        desc = json.loads(raw)
        if desc == self.router.desc:
            return
        with self._lock:
            notes = self.router.set_layout(desc)
        r = self.router
        self._say(f"layout from the simulation: inputs {r.sim_in.size} B ({r.sim_in.fingerprint:08X}), "
                  f"outputs {r.sim_out.size} B ({r.sim_out.fingerprint:08X}), {len(desc['inputs']['devices']) - 1} devices")
        for n in notes:
            self._say("WARNING", n)

    def poll(self, timeout: float = 0.1) -> int:
        """Moves what the simulation sent: the newest image to each channel's clients. How many messages."""
        msgs = self._sim_r.drain()
        if not msgs:
            m = self._sim_r.receive(timeout)
            msgs = [m] if m is not None else []
        image = None
        for m in msgs:
            if m[:1] == LAYOUT_MSG:
                self._layout(m[1:])
            elif m[:1] == IMAGE_MSG:
                image = m[1:]
        if image is not None and self.router.sim_in is not None and len(image) == self.router.sim_in.size:
            with self._lock:
                imgs = self.router.inputs(image)
            for srv, img in zip(self.servers, imgs):
                if img is not None and srv.clients:
                    srv.send(img, tcp.IO, 0)
            self.stats["images_in"] += 1
        self._watch()
        return len(msgs)

    def run(self) -> None:
        for s, port in zip(self.router.specs, self.ports):
            lay = "the whole line" if s.inputs is None else (f"inputs {s.inputs.size} B ({s.inputs.fingerprint:08X}), "
                                                             f"outputs {s.outputs.size} B ({s.outputs.fingerprint:08X})")
            self._say(f"{s.name}: listening on {s.host}:{port}, {lay}")
        self._say("waiting for the simulation (the inner controller studio:fieldbus.py)")
        last = time.monotonic()
        while not self._stop:
            self.poll(0.1)
            if self.verbose and time.monotonic() - last > 10.0:
                last = time.monotonic()
                n = ", ".join(f"{s.name} {len(srv.clients)}" for s, srv in zip(self.router.specs, self.servers))
                self._say(f"clients: {n}; images to them {self.stats['images_in']}, "
                          f"from them {self.stats['images_out']}, rejected {self.stats['rejected']}, "
                          f"watchdog trips {self.stats['watchdog']}")

    def close(self) -> None:
        self._stop = True
        for srv in self.servers:
            srv.close()
        self._sim_r.close()
        self._sim_w.close()


def _project_file(arg: str | None) -> Path | None:
    if not arg:
        return None
    p = Path(arg).expanduser()
    return p / "project.yaml" if p.is_dir() else p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", nargs="?", help="the project (folder or project.yaml): its speeds; a relative --config "
                                               "is beside it")
    ap.add_argument("--config", help="the channels (studio/fieldbus/tcp.py: the format); without one, the whole line "
                                     "on --port")
    ap.add_argument("--host", default="127.0.0.1", help="without --config: the address to listen on (0.0.0.0: every "
                                                        "interface)")
    ap.add_argument("--port", type=int, default=5001, help="without --config: the port")
    ap.add_argument("--write-config", metavar="FILE", help="write a config with one channel of the project's whole "
                                                           "line, and exit")
    a = ap.parse_args(argv)
    proj = _project_file(a.project)

    def beside(name: str) -> Path:
        p = Path(name).expanduser()
        return p if p.is_absolute() or proj is None else proj.parent / p

    project = None
    if proj is not None and proj.exists():
        from studio.project import load_project

        project = load_project(proj)
    if a.write_config:
        from studio.fieldbus.devices import channel_of_project, config_text

        if project is None:
            ap.error("--write-config needs the project")
        out = beside(a.write_config)
        if out.exists():
            ap.error(f"{out} exists")
        out.write_text(config_text(channel_of_project(project), a.port, host=a.host))
        print(f"wrote {out}")
        return 0
    specs = tcp.channels(beside(a.config)) if a.config else [ChannelSpec("line", a.port, None, None, host=a.host)]
    speeds = None
    if project is not None:
        from studio.fieldbus.devices import project_speeds

        speeds = project_speeds(project)
    try:
        g = Gateway(specs, speeds)
    except OSError as e:
        busy = ", ".join(f"{s.name} {s.host}:{s.port}" for s in specs)
        print(f"[fieldbus] cannot listen ({busy}): {e}", file=sys.stderr, flush=True)
        return 2
    try:
        g.run()
    except KeyboardInterrupt:
        pass
    finally:
        g.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
