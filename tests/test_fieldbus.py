"""The fieldbus (studio/fieldbus): raw I/O images, device channels, framed TCP."""

import os
import struct
import time
from pathlib import Path

import pytest

from studio.fieldbus import tcp
from studio.fieldbus.devices import KINDS, Channel, channel_of_project, channel_of_states, commands, feedback
from studio.fieldbus.layout import Layout, Spec

ROOT = Path(__file__).parents[1]


# ---- images ------------------------------------------------------------------------------------------------------------
def test_an_image_packs_bits_first_then_values_unaligned():
    lay = Layout([("b1", "Conveyor", [Spec("BIT", "run"), Spec("REAL", "speed"), Spec("BIT", "fault")]),
                  ("eye", "Sensor", [Spec("BIT", "beam", 10), Spec("DWORD", "edges")]),
                  ("lift", "Elevator", [Spec("WORD", "level"), Spec("INT", "trim"), Spec("LREAL", "x")])], "LE")
    # b1: 1 bit byte + REAL; eye: 2 bit bytes + DWORD; lift: WORD + INT + LREAL
    assert lay.size == 1 + 4 + 2 + 4 + 2 + 2 + 8
    assert [(f.path, f.byte, f.bit) for f in lay.fields[:3]] == [("b1/run", 0, 0), ("b1/fault", 0, 1), ("b1/speed", 1, None)]
    assert lay.field("eye/beam[9]").byte == 6 and lay.field("eye/beam[9]").bit == 1
    vals = {"b1": {"run": True, "speed": 0.5, "fault": False},
            "eye": {"beam": [True] + [False] * 8 + [True], "edges": 70000},
            "lift": {"level": 3, "trim": -2, "x": 1.25}}
    buf = lay.pack(vals)
    assert buf[0] == 0b01 and struct.unpack_from("<f", buf, 1)[0] == 0.5
    assert buf[5] == 0b1 and buf[6] == 0b10 and struct.unpack_from("<I", buf, 7)[0] == 70000
    assert lay.unpack(buf) == vals
    assert lay.read(buf, "eye/beam[9]") is True and lay.read(buf, "lift/x") == 1.25
    assert lay.unpack(lay.pack({}))["lift"] == {"level": 0, "trim": 0, "x": 0.0}  # missing: zero
    assert lay.pack({"lift": {"level": 99999}})[11:13] == b"\xff\xff"  # clipped to a WORD
    be = Layout(lay.devices, "BE")
    assert be.unpack(be.pack(vals)) == vals and struct.unpack_from(">f", be.pack(vals), 1)[0] == 0.5
    assert be.fingerprint == lay.fingerprint  # the same fields; the byte order is the channel's setting
    other = Layout([("b1", "Conveyor", [Spec("BIT", "run"), Spec("REAL", "speed")])])
    assert other.fingerprint != lay.fingerprint
    assert Layout.from_description(lay.describe()).fingerprint == lay.fingerprint
    assert "eye/beam[9]" in lay.table() and "REAL" in lay.table()
    with pytest.raises(ValueError):
        lay.unpack(buf[:-1])


def test_a_project_and_the_simulators_states_give_the_same_channel():
    from studio.project import load_project

    ch = channel_of_project(load_project(ROOT / "examples" / "conveyor_line" / "project.yaml"))
    kinds = [k.name for _, k, _ in ch.devices]
    assert kinds == sorted(kinds, key=list(KINDS).index)  # kind by kind, the wire order
    states = {}
    for d, k, info in ch.devices:  # what Unit.state() reports for each
        st = {"kind": {"Conveyor": "belt", "Diverter": "diverter", "Elevator": "elevator", "WheelSorter": "wheel_sorter",
                       "Source": "source", "Pallet": "pallet", "Chute": "chute", "Sensor": "ir_sensor"}[k.name]}
        if k.name == "Sensor":
            st["kind"] = "laser_banner" if d.startswith("scan") else "ir_sensor"
            st["beams"] = [False] * info["beams"]
            if info.get("top"):
                st["measured"] = None
        if k.name == "WheelSorter":
            st["steer"] = [0.0] * info["rows"]
        states[d] = st
    assert channel_of_states(dict(reversed(states.items()))).check() == ch.check()


def test_feedback_and_commands_map_to_the_simulation():
    conv, chute, ws = KINDS["Conveyor"], KINDS["Chute"], KINDS["WheelSorter"]
    assert feedback(conv, {"kind": "belt", "speed": 0.49, "set": 0.5, "run": True}) == \
        {"running": True, "moving": True, "speed": 0.49, "speed_set": 0.5}
    assert commands(conv, {"run": True, "speed": 0.5}, None) == [{"speed": 0.5, "run": True}]  # the first: all
    assert commands(conv, {"run": True, "speed": 0.5}, {"run": True, "speed": 0.5}) == []      # unchanged: nothing
    assert commands(conv, {"run": False, "speed": 0.5}, {"run": True, "speed": 0.5}) == [{"run": False}]
    assert commands(chute, {"empty": True}, {"empty": False}) == [{"empty": True}]               # a rising edge
    assert commands(chute, {"empty": True}, {"empty": True}) == []
    assert commands(ws, {"run": True, "wheel_speed": 1.0, "steer": [0.0, 30.0]},
                    {"run": True, "wheel_speed": 1.0, "steer": [0.0, 0.0]}) == [{"steer": 30.0, "row": 1}]


# ---- TCP -------------------------------------------------------------------------------------------------------------
def test_the_stream_parser_resynchronises_on_garbage_and_torn_frames():
    p = tcp.StreamParser()
    a, b = tcp.pack(b"hello", tcp.IO, 3), tcp.pack(b"", tcp.TEXT, 4)
    fake = tcp.MAGIC + bytes((1, 1)) + struct.pack("<I", 2) + b"xx" + b"NOPE"  # a header whose trailer is wrong
    stream = b"junk" + a + fake + b"\x12\x34" + b + a
    got = []
    for i in range(0, len(stream), 3):  # three bytes at a time
        got += p.feed(stream[i:i + 3])
    assert [(f.node, f.type, f.payload) for f in got] == [(3, tcp.IO, b"hello"), (4, tcp.TEXT, b""), (3, tcp.IO, b"hello")]
    assert p.skipped > 0
    assert tcp.StreamParser().feed(tcp.MAGIC + bytes((0, 1)) + struct.pack("<I", 10**9) + b"x" * 8) == []  # too long


def test_server_and_clients_exchange_images_and_check_layouts():
    ch = Channel([("belt_1", KINDS["Conveyor"], {}), ("eye_1", KINDS["Sensor"], {"beams": 1})])
    srv = tcp.TcpServer("127.0.0.1", 0)
    c1 = tcp.TcpClient("127.0.0.1", srv.port)
    c2 = tcp.TcpClient("127.0.0.1", srv.port)
    try:
        assert c1.wait_connected(5) and c2.wait_connected(5)
        t0 = time.monotonic()
        while len(srv.clients) < 2 and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        img = ch.inputs.pack({"belt_1": {"running": True, "speed": 0.5}, "eye_1": {"blocked": True, "edges": 7},
                              "clock": {"t_ns": 123, "scan": 1}})
        assert srv.send(img) == 2
        for c in (c1, c2):
            f = c.recv(timeout=5)
            assert f.type == tcp.IO and ch.inputs.unpack(f.payload)["eye_1"]["edges"] == 7
        out = ch.outputs.pack({"belt_1": {"run": False, "speed": 0.25}, "clock": {"ack_ns": 123}})
        c1.send(out, tcp.IO, node=5)
        c1.send(tcp.check_payload(ch), tcp.LAYOUT_CHECK, node=5)
        f = srv.recv(timeout=5)
        assert (f.node, f.type) == (5, tcp.IO) and ch.outputs.unpack(f.payload)["belt_1"] == {"run": False, "speed": 0.25}
        f = srv.recv(timeout=5)
        (fi, si, fo, so), verdict = tcp.read_check(f.payload)
        assert verdict is None and (fi, si, fo, so) == (ch.inputs.fingerprint, ch.inputs.size, ch.outputs.fingerprint, ch.outputs.size)
        srv.send_to(f.conn, tcp.check_payload(ch, verdict=1), tcp.LAYOUT_CHECK)
        f = c1.recv(timeout=5)
        assert f.type == tcp.LAYOUT_CHECK and tcp.read_check(f.payload)[1] == 1
        c2.close()
        t0 = time.monotonic()
        while len(srv.clients) > 1 and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        assert len(srv.clients) == 1
    finally:
        c1.close()
        c2.close()
        srv.close()


def test_a_client_reconnects_when_its_server_comes_back():
    srv = tcp.TcpServer("127.0.0.1", 0)
    port = srv.port
    c = tcp.TcpClient("127.0.0.1", port, retry=0.05)
    try:
        assert c.wait_connected(5)
        srv.close()
        t0 = time.monotonic()
        while c.connected and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        assert not c.connected
        srv = tcp.TcpServer("127.0.0.1", port)
        assert c.wait_connected(5) and c.connects == 2
        t0 = time.monotonic()
        while not srv.clients and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        srv.send(b"\x01", tcp.IO)
        assert c.recv(timeout=5).payload == b"\x01"
    finally:
        c.close()
        srv.close()


def test_a_robot_cell_as_server_and_a_plc_as_its_client():
    """The same protocol between two external programs: a robot cell serves its channel (a TCP server), a PLC starts
    a task and reads the feedback, no simulator in between."""
    ch = Channel([("arm", KINDS["Robot"], {"joints": 6})])
    state = {"busy": False, "task_done": 0, "cycles": 0}

    def robot(frame):  # the robot program: a task starts on start's rising edge, done at once here
        cmd = ch.outputs.unpack(frame.payload)["arm"]
        if cmd["start"] and not state["busy"] and cmd["task"] != state["task_done"]:
            state.update(task_done=cmd["task"], cycles=state["cycles"] + 1)
        fb = {"arm": {"ready": True, "connected": True, "task_done": state["task_done"], "cycles": state["cycles"],
                      "joints": [0.1 * i for i in range(6)], "tcp": cmd["target"]}}
        srv.send_to(frame.conn, ch.inputs.pack(fb), tcp.IO, node=1)

    srv = tcp.TcpServer("127.0.0.1", 0, on_frame=robot)
    plc = tcp.TcpClient("127.0.0.1", srv.port)
    try:
        assert plc.wait_connected(5)
        plc.send(ch.outputs.pack({"arm": {"enable": True, "start": True, "program": 1, "task": 42,
                                          "target": [0.5, 0.2, 0.9, 90.0]}}), tcp.IO, node=2)
        fb = ch.inputs.unpack(plc.recv(timeout=5).payload)["arm"]
        assert fb["task_done"] == 42 and fb["cycles"] == 1 and fb["ready"] and not fb["fault"]
        assert fb["tcp"] == pytest.approx([0.5, 0.2, 0.9, 90.0]) and fb["joints"][5] == pytest.approx(0.5)
    finally:
        plc.close()
        srv.close()


# ---- the milestone: inner controller <=(fastmq)=> gateway (TCP server) <=(TCP)=> plc_mock -------------------------------
MUJOCO_PY = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()


@pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")
def test_a_plc_over_tcp_runs_the_line(tmp_path, monkeypatch):
    """examples/conveyor_line with the inner controller studio:fieldbus.py, the gateway and plc_mock as processes
    (as the studio starts them). The PLC computes the channel from the project and passes the layout check; when
    eye_1 sees a parcel it stops belt_in through its output image; the simulator applies it and logs the round trip
    (simulated time, played at 1x: two 4 ms scans)."""
    import socket
    import subprocess
    import sys

    import fastmq

    from studio import robot_link as rl
    from studio.project import ControllerRef, load_project, worker_payload
    from studio.worker_client import WorkerClient

    ns = f"fbtest{os.getpid()}"
    monkeypatch.setenv("STUDIO_LINK_NS", ns)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    path = ROOT / "examples" / "conveyor_line" / "project.yaml"
    project = load_project(path).model_copy(update={"controllers": [ControllerRef(use="studio:fieldbus.py")]})
    prog = tmp_path / "plc.py"
    prog.write_text(
        "def step(plc):\n"
        "    if plc.inputs['eye_1']['edges'] >= 1 and 'stop' not in plc.memory:\n"
        "        plc.memory['stop'] = plc.t\n"
        "        plc.outputs['belt_in']['run'] = False\n"
        "        plc.log('eye_1 saw a parcel: belt_in stops')\n")
    env = {**os.environ, "STUDIO_LINK_NS": ns}
    gw = subprocess.Popen([sys.executable, "-m", "studio.fieldbus.gateway", "--port", str(port)], env=env, cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    plc = subprocess.Popen([sys.executable, "-m", "studio.fieldbus.plc_mock", str(path), "--port", str(port),
                            "--program", str(prog)], env=env, cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    try:
        from studio import library as lib

        with WorkerClient("mujoco", MUJOCO_PY, env=env) as w:
            w.request({"op": "build", "project": worker_payload(project, path.parent,
                                                                library=lib.library_dirs(project_dir=path.parent))},
                      timeout=120)
            stopped_at, log = None, []
            for _ in range(int(16 / 0.1)):  # 16 s of simulated time at 1x, 0.1 s a call
                r = w.request({"op": "step", "n": 50, "pace": {"wall": time.monotonic(), "speed": 1.0}})
                log = [x["text"] for c in r["flow"]["controllers"] for x in c["log"]]
                u = r["flow"]["units"]["belt_in"]
                if stopped_at is None and not u["run"]:
                    stopped_at = r["flow"]["time"]
                if stopped_at is not None and any("round trip" in x for x in log):
                    break
            assert stopped_at is not None, (log, u)
            assert u["set"] == 0.0 and not u["run"]
            assert any("a PLC's outputs arrived" in x for x in log), log
            rt = next(x for x in log if "round trip" in x)
            print(rt)
            p50 = float(rt.split("p50 ")[1].split(" ms")[0])
            assert p50 <= 12.0, rt  # two scans of 4 ms (and a little for the wall clock)
    finally:
        for p in (plc, gw):
            p.terminate()
        outs = [p.communicate(timeout=10)[0] for p in (plc, gw)]
        for k in ("inputs", "outputs"):
            fastmq.unlink(rl.topic("fieldbus", k, ns))
    assert "layout check: ok" in outs[0], outs[0]
    assert "belt_in stops" in outs[0], outs[0]
    assert "layout check ok" in outs[1], outs[1]


def test_the_fieldbus_example_runs_its_plc_program_on_images():
    """examples/fieldbus_line: the three controllers, a channel with the lift's eye, and plc.py running on images
    (a parcel at the lift's deck end lifts it; full chute_out stops the source and is emptied 5 s later)."""
    from studio.fieldbus.plc_mock import Plc, load_program
    from studio.project import load_project

    path = ROOT / "examples" / "fieldbus_line" / "project.yaml"
    project = load_project(path)
    assert [c.use for c in project.controllers] == ["studio:fieldbus.py", "studio:fieldbus_gateway", "studio:plc_mock"]
    ch = channel_of_project(project)
    assert "eye_lift/blocked" in {f.path for f in ch.inputs.fields}
    speeds = {e.id: float(e.resolved().get("speed", 0.5)) for e in project.elements if hasattr(e, "resolved")}
    plc = Plc(ch, speeds)
    mod = load_program(path.parent / "plc.py")

    def cycle(t, **fb):
        img = ch.inputs.unpack(ch.inputs.pack({**{k: dict(v) for k, v in fb.items()},
                                                "clock": {"t_ns": int(t * 1e9)}}))
        plc.inputs, plc.t = img, t
        if plc.outputs is None:
            plc.outputs = plc.hold()
            mod.reset(plc)
        mod.step(plc)
        return ch.outputs.unpack(ch.outputs.pack(plc.outputs))

    out = cycle(0.0, lift_1={"level": 0.0}, chute_out={})
    assert out["lift_1"]["level"] == 0 and out["belt_2"]["run"] and out["source_1"]["on"]
    assert out["sorter_1"]["wheel_speed"] == pytest.approx(0.6)  # the project's speed, not the starting feedback
    out = cycle(0.1, lift_1={"level": 0.0, "on_deck": 1}, eye_lift={"blocked": True})
    assert out["lift_1"]["level"] == 1 and not out["lift_1"]["run"] and not out["belt_2"]["run"]
    out = cycle(1.0, chute_out={"full": True, "count": 8})
    assert not out["source_1"]["on"] and not out["chute_out"]["empty"]
    out = cycle(6.1, chute_out={"full": True, "count": 8})
    assert out["chute_out"]["empty"]
