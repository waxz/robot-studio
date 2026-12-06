"""The simulation's fieldbus on TCP: the inner controller studio:fieldbus.py on one side (fastmq shared memory), PLCs
and other programs on the other (framed TCP, studio/fieldbus/tcp.py).

    ~/.venv-studio/bin/python -m studio.fieldbus.gateway --port 5001            (or, in a project's controllers:
                                                                                 {use: "studio:fieldbus_gateway",
                                                                                  type: external, args: "--port 5001"})

From the simulator (fastmq topic <ns>_fieldbus_inputs): b"L" + the channel's description (JSON: its two layouts),
when it changes and once a second; b"I" + an input image, every scan. Each image goes to every TCP client as an IO
frame (node 0); the newest wins for a client that is behind. From a client: an IO frame of the output layout's size
goes to the simulator (topic <ns>_fieldbus_outputs), applied at its next scan; LAYOUT_CHECK is answered (1: both
layouts match); LAYOUT_JSON with the description. The gateway itself needs no project: the simulator tells it.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

from studio.fieldbus import tcp
from studio.fieldbus.layout import Layout

LAYOUT_MSG, IMAGE_MSG = b"L", b"I"


class Gateway:
    def __init__(self, host: str = "127.0.0.1", port: int = 5001, verbose: bool = True):
        from studio import robot_link as rl

        self.verbose = verbose
        self.desc: dict | None = None
        self.inputs: Layout | None = None
        self.outputs: Layout | None = None
        self.endian = "LE"
        self._lock = threading.Lock()
        self.stats = {"images_in": 0, "images_out": 0, "rejected": 0}
        self._sim_r = rl.Reader(rl.topic("fieldbus", "inputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY, raw=True)
        self._sim_w = rl.Writer(rl.topic("fieldbus", "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
        self.server = tcp.TcpServer(host, port, on_frame=self._from_client, on_connect=self._conn, on_disconnect=self._disc)
        self.port = self.server.port
        self._stop = False

    def _say(self, *a) -> None:
        if self.verbose:
            print("[fieldbus]", *a, flush=True)

    def _conn(self, conn: int) -> None:
        p = self.server.peer(conn)
        self._say(f"client {conn} connected from {p.address if p else '?'}")

    def _disc(self, conn: int) -> None:
        self._say(f"client {conn} disconnected")

    # ---- TCP -> simulator ------------------------------------------------------------------------------------------
    def _from_client(self, f: tcp.Frame) -> None:
        with self._lock:
            outputs, desc, endian = self.outputs, self.desc, self.endian
        if f.type == tcp.IO:
            if outputs is None or len(f.payload) != outputs.size:
                self.stats["rejected"] += 1
                if self.stats["rejected"] in (1, 10, 100) or self.stats["rejected"] % 1000 == 0:
                    msg = ("no layout from the simulation yet" if outputs is None else
                           f"an output image of {len(f.payload)} bytes, the layout has {outputs.size}")
                    self._say(f"client {f.conn} (node {f.node}): {msg}")
                    self.server.send_to(f.conn, msg.encode(), tcp.TEXT, latest=False)
                return
            self._sim_w.send_json(f.payload)
            self.stats["images_out"] += 1
        elif f.type == tcp.LAYOUT_CHECK:
            (fi, si, fo, so), _ = tcp.read_check(f.payload, endian)
            if desc is None:
                self.server.send_to(f.conn, f.payload[:16] + b"\x02", tcp.LAYOUT_CHECK, latest=False)  # 2: none yet
                return
            ok = (fi, si, fo, so) == (self.inputs.fingerprint, self.inputs.size, self.outputs.fingerprint, self.outputs.size)
            self.server.send_to(f.conn, tcp.check_layouts(self.inputs, self.outputs, endian, 1 if ok else 0),
                                tcp.LAYOUT_CHECK, latest=False)  # the simulation's own values and the verdict
            self._say(f"client {f.conn} (node {f.node}): layout check " + ("ok" if ok else
                      f"MISMATCH (its inputs {fi:08X}/{si} B, outputs {fo:08X}/{so} B; the simulation's "
                      f"{self.inputs.fingerprint:08X}/{self.inputs.size} B, {self.outputs.fingerprint:08X}/{self.outputs.size} B)"))
        elif f.type == tcp.LAYOUT_JSON:
            self.server.send_to(f.conn, json.dumps(desc or {}).encode(), tcp.LAYOUT_JSON, latest=False)

    # ---- simulator -> TCP --------------------------------------------------------------------------------------------
    def _layout(self, raw: bytes) -> None:
        desc = json.loads(raw)
        if desc == self.desc:
            return
        with self._lock:
            self.desc = desc
            self.inputs = Layout.from_description(desc["inputs"])
            self.outputs = Layout.from_description(desc["outputs"])
            self.endian = self.inputs.endian
            self.server.endian = self.endian
        self._say(f"layout from the simulation: inputs {self.inputs.size} B ({self.inputs.fingerprint:08X}), "
                  f"outputs {self.outputs.size} B ({self.outputs.fingerprint:08X}), {len(desc['inputs']['devices']) - 1} devices")

    def poll(self, timeout: float = 0.1) -> int:
        """Moves what the simulation sent: the newest image to the clients. How many messages."""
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
        if image is not None and self.inputs is not None and len(image) == self.inputs.size:
            self.server.send(image, tcp.IO, 0)
            self.stats["images_in"] += 1
        return len(msgs)

    def run(self) -> None:
        self._say(f"listening on port {self.port}; waiting for the simulation (the inner controller studio:fieldbus.py)")
        last = time.monotonic()
        while not self._stop:
            self.poll(0.1)
            if self.verbose and time.monotonic() - last > 10.0:
                last = time.monotonic()
                self._say(f"{len(self.server.clients)} clients; images to them {self.stats['images_in']}, "
                          f"from them {self.stats['images_out']}, rejected {self.stats['rejected']}")

    def close(self) -> None:
        self._stop = True
        self.server.close()
        self._sim_r.close()
        self._sim_w.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", nargs="?", help="(ignored: the simulation sends the layout)")
    ap.add_argument("--host", default="127.0.0.1", help="the address to listen on (0.0.0.0: every interface)")
    ap.add_argument("--port", type=int, default=5001)
    a = ap.parse_args(argv)
    g = Gateway(a.host, a.port)
    try:
        g.run()
    except KeyboardInterrupt:
        pass
    finally:
        g.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
