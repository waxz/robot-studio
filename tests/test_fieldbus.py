"""The fieldbus (studio/fieldbus): raw I/O images, device channels, framed TCP."""

import os
import struct
import time
from pathlib import Path

import pytest

from studio.fieldbus import tcp
from studio.fieldbus.devices import KINDS, Channel, channel_of_project, channel_of_states, commands, feedback
from studio.fieldbus.tcp import Layout, Spec

ROOT = Path(__file__).parents[1]


# ---- images ------------------------------------------------------------------------------------------------------------
def test_an_image_packs_bits_first_then_values_unaligned():
    """Every single BIT first (2 bits: 1 byte, not a byte per device), then each BIT array from a byte of its own
    (10 beams: 2 bytes), then the values grouped by type (BYTE, WORD, INT, DWORD, DINT, REAL, LWORD, LREAL), the clock
    last whatever its types."""
    lay = Layout([("b1", "Conveyor", [Spec("BIT", "run"), Spec("REAL", "speed"), Spec("BIT", "fault")]),
                  ("eye", "Sensor", [Spec("BIT", "beam", 10), Spec("DWORD", "edges")]),
                  ("lift", "Elevator", [Spec("WORD", "level"), Spec("INT", "trim"), Spec("LREAL", "x"), Spec("BYTE", "n")]),
                  ("clock", "Clock", [Spec("LWORD", "t_ns"), Spec("DWORD", "scan")])], "LE")
    order = [(f.path, f.byte, f.bit) for f in lay.fields]
    assert order == [("b1/run", 0, 0), ("b1/fault", 0, 1)] + [(f"eye/beam[{i}]", 1 + i // 8, i % 8) for i in range(10)] + [
        ("lift/n", 3, None), ("lift/level", 4, None), ("lift/trim", 6, None), ("eye/edges", 8, None),
        ("b1/speed", 12, None), ("lift/x", 16, None), ("clock/t_ns", 24, None), ("clock/scan", 32, None)]
    assert lay.size == 36
    vals = {"b1": {"run": True, "speed": 0.5, "fault": False},
            "eye": {"beam": [True] + [False] * 8 + [True], "edges": 70000},
            "lift": {"level": 3, "trim": -2, "x": 1.25, "n": 7}, "clock": {"t_ns": 5, "scan": 2}}
    buf = lay.pack(vals)
    assert buf[0] == 0b01 and buf[1] == 0b1 and buf[2] == 0b10 and buf[3] == 7  # run; beam[0]; beam[9] = bit 1, byte 2
    assert struct.unpack_from("<I", buf, 8)[0] == 70000 and struct.unpack_from("<f", buf, 12)[0] == 0.5
    assert lay.unpack(buf) == vals
    assert lay.read(buf, "eye/beam[9]") is True and lay.read(buf, "lift/x") == 1.25
    assert lay.unpack(lay.pack({}))["lift"] == {"level": 0, "trim": 0, "x": 0.0, "n": 0}  # missing: zero
    assert lay.pack({"lift": {"level": 99999}})[4:6] == b"\xff\xff"  # clipped to a WORD
    be = Layout(lay.devices, "BE")
    assert be.unpack(be.pack(vals)) == vals and struct.unpack_from(">f", be.pack(vals), 12)[0] == 0.5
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
                       "Source": "source", "Pallet": "pallet", "Chute": "chute", "PhotoEye": "ir_sensor",
                       "LaserBanner": "laser_banner"}[k.name]}
        if k.name == "LaserBanner":
            st["beams"] = [False] * info["beams"]
            if info.get("top"):
                st["measured"] = None
        if k.name == "WheelSorter":
            st["steer"] = [0.0] * info["rows"]
        states[d] = st
    assert channel_of_states(dict(reversed(states.items()))).check() == ch.check()
    # a photo eye: blocked and its count; a laser banner: each beam too (16, 24 or 32), and its measures when on top
    fields = {d: [f"{s.type} {s.name}" + (f"[{s.count}]" if s.count else "") for s in specs]
              for d, _k, specs in ch.inputs.devices}
    assert fields["eye_1"] == ["BIT blocked", "DWORD count"]
    assert fields["scan_1"] == ["BIT blocked", "BIT beam[24]", "DWORD count", "REAL width", "REAL length", "DWORD measured"]
    assert fields["clock"] == ["LWORD t_ns", "DWORD scan"]
    assert feedback(KINDS["PhotoEye"], {"blocked": True, "edges": 3, "beams": [True]}) == {"blocked": True, "count": 3}


def test_the_fieldbus_tab_catalog_says_what_each_signal_is():
    from studio.fieldbus import editor
    from studio.project import load_project

    cat = editor.catalog(load_project(ROOT / "examples" / "fieldbus_line" / "project.yaml"))
    by = {d["id"]: d for d in cat["devices"]}
    assert by["eye_1"]["kind"] == "PhotoEye" and by["eye_1"]["equipment"] == "ir_sensor"
    assert [s[1] for s in by["eye_1"]["inputs"]] == ["blocked", "count"] and by["eye_1"]["outputs"] == []
    assert by["banner_1"]["kind"] == "LaserBanner" and by["banner_1"]["inputs"][1][:3] == ["BIT", "beam", 16]
    assert by["clock"]["equipment"] == "" and all(s[3] for s in by["clock"]["inputs"] + by["clock"]["outputs"])
    assert all(s[3] for d in cat["devices"] for s in d["inputs"] + d["outputs"]), "every signal has a description"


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
    ch = Channel([("belt_1", KINDS["Conveyor"], {}), ("eye_1", KINDS["PhotoEye"], {})])
    srv = tcp.TcpServer("127.0.0.1", 0)
    c1 = tcp.TcpClient("127.0.0.1", srv.port)
    c2 = tcp.TcpClient("127.0.0.1", srv.port)
    try:
        assert c1.wait_connected(5) and c2.wait_connected(5)
        t0 = time.monotonic()
        while len(srv.clients) < 2 and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        img = ch.inputs.pack({"belt_1": {"running": True, "speed": 0.5}, "eye_1": {"blocked": True, "count": 7},
                              "clock": {"t_ns": 123, "scan": 1}})
        assert srv.send(img) == 2
        for c in (c1, c2):
            f = c.recv(timeout=5)
            assert f.type == tcp.IO and ch.inputs.unpack(f.payload)["eye_1"]["count"] == 7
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
from _env import MUJOCO_PY  # noqa: E402  (STUDIO_TEST_MUJOCO_PYTHON, else studio.toml's)


@pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")
@pytest.mark.parametrize("config", [False, True], ids=["whole_line", "config"])
def test_a_plc_over_tcp_runs_the_line(tmp_path, monkeypatch, config):
    """examples/conveyor_line with the inner controller studio:fieldbus.py, the gateway and plc_mock as processes
    (as the studio starts them). whole_line: no config, the PLC takes the gateway's layout (LAYOUT_JSON); config: a
    channel "plc" of the PLC's few signals and a channel "panel" on a port of its own, its own names, read here. The
    PLC passes the layout check; when eye_1 sees a parcel it stops belt_in through its output image; the simulator
    applies it and logs the round trip (simulated time, played at 1x: two 4 ms scans)."""
    import socket
    import subprocess
    import sys

    import fastmq

    from studio import robot_link as rl
    from studio.project import ControllerRef, load_project, worker_payload
    from studio.worker_client import WorkerClient

    ns = f"fbtest{os.getpid()}{int(config)}"
    monkeypatch.setenv("STUDIO_LINK_NS", ns)
    socks = [socket.socket() for _ in range(2)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    port, port2 = (s.getsockname()[1] for s in socks)
    for s in socks:
        s.close()
    path = ROOT / "examples" / "conveyor_line" / "project.yaml"
    project = load_project(path).model_copy(update={"controllers": [ControllerRef(use="studio:fieldbus.py")]})
    prog = tmp_path / "plc.py"
    prog.write_text(
        "def step(plc):\n"
        "    if plc.inputs['eye_1']['count'] >= 1 and 'stop' not in plc.memory:\n"
        "        plc.memory['stop'] = plc.t\n"
        "        plc.outputs['belt_in']['run'] = False\n"
        "        plc.log('eye_1 saw a parcel: belt_in stops')\n")
    cfg = tmp_path / "fieldbus.yaml"
    cfg.write_text(f"""channels:
  plc:
    port: {port}
    inputs:
      eye_1: [BIT blocked, DWORD count]
      clock: [LWORD t_ns, DWORD scan]
    outputs:
      belt_in: [BIT run]
      clock: [LWORD ack_ns, DWORD scan]
  panel:
    port: {port2}
    node: 7
    inputs:
      EYE: {{from: eye_1, fields: ["DWORD parcels = count"]}}
      BELT: {{from: belt_in, fields: [BIT running]}}
""")
    gw_args = ["--config", str(cfg)] if config else ["--port", str(port)]
    plc_args = ["--config", str(cfg), "--channel", "plc"] if config else ["--port", str(port)]
    env = {**os.environ, "STUDIO_LINK_NS": ns}
    gw = subprocess.Popen([sys.executable, "-m", "studio.fieldbus.gateway", str(path), *gw_args], env=env, cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    plc = subprocess.Popen([sys.executable, "-m", "studio.fieldbus.plc_mock", str(path), *plc_args,
                            "--program", str(prog)], env=env, cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    panel = tcp.channel(cfg, "panel") if config else None
    cli = tcp.TcpClient("127.0.0.1", port2) if config else None
    seen = []
    try:
        from studio import library as lib

        with WorkerClient("mujoco", MUJOCO_PY, env=env) as w:
            w.request({"op": "build", "project": worker_payload(project, path.parent,
                                                                library=lib.library_dirs(project_dir=path.parent))},
                      timeout=120)
            if cli is not None:
                assert cli.wait_connected(10)
                cli.send(tcp.check_payload(panel), tcp.LAYOUT_CHECK, 7, latest=False)
            stopped_at, log = None, []
            for _ in range(int(16 / 0.1)):  # 16 s of simulated time at 1x, 0.1 s a call
                r = w.request({"op": "step", "n": 50, "pace": {"wall": time.monotonic(), "speed": 1.0}})
                log = [x["text"] for c in r["flow"]["controllers"] for x in c["log"]]
                u = r["flow"]["units"]["belt_in"]
                if stopped_at is None and not u["run"]:
                    stopped_at = r["flow"]["time"]
                while cli is not None and (f := cli.recv(0.0)) is not None:
                    seen.append((f.type, panel.inputs.unpack(f.payload) if f.type == tcp.IO else tcp.read_check(f.payload)[1]))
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
        if cli is not None:
            cli.close()
        for p in (plc, gw):
            p.terminate()
        outs = [p.communicate(timeout=10)[0] for p in (plc, gw)]
        for k in ("inputs", "outputs"):
            fastmq.unlink(rl.topic("fieldbus", k, ns))
    assert "layout check: ok" in outs[0], outs[0]
    assert "belt_in stops" in outs[0], outs[0]
    assert "layout check ok" in outs[1], outs[1]
    assert "WARNING" not in outs[1], outs[1]
    if config:
        assert (tcp.LAYOUT_CHECK, 1) in seen, seen
        imgs = [v for t, v in seen if t == tcp.IO]
        assert imgs and imgs[-1]["EYE"]["parcels"] >= 1 and not imgs[-1]["BELT"]["running"], imgs[-1:]
        assert any(v["BELT"]["running"] for v in imgs)  # it ran before the PLC stopped it
        assert "panel: client" in outs[1] and "layout check ok" in outs[1]


def _fieldbus_line():
    from studio.project import load_project

    path = ROOT / "examples" / "fieldbus_line" / "project.yaml"
    project = load_project(path)
    ch = channel_of_project(project)
    desc = {"inputs": ch.inputs.describe(), "outputs": ch.outputs.describe()}
    return path, project, ch, desc


def test_a_channel_config_gives_each_client_its_own_images():
    """tcp.channels: a channel's fields in its order, under names of its own ({from: ...}, "= field"); the gateway's
    Router maps them onto the simulation's whole images both ways and keeps the outputs no channel has."""
    from studio.fieldbus.devices import project_speeds
    from studio.fieldbus.gateway import Router

    _, project, ch, desc = _fieldbus_line()
    specs = tcp.channels({"channels": {
        "a": {"port": 1, "inputs": {"lift_1": ["REAL level", "WORD n = on_deck"], "clock": ["LWORD t_ns"]},
              "outputs": {"lift_1": ["BIT run", "BYTE level"], "clock": ["LWORD ack_ns"]}},
        "b": {"port": 2, "inputs": {"S": {"from": "sorter_1", "fields": ["REAL steer[6]", "BIT on = running"]},
                                    "X": ["BIT gone = nowhere/at_all"]},
              "outputs": {"C": {"from": "chute_out", "fields": ["BIT empty"]}}}}})
    a, b = specs
    assert [f.path for f in a.inputs.fields] == ["lift_1/n", "lift_1/level", "clock/t_ns"] and a.inputs.size == 14
    assert b.sources["S/steer[5]"] == "sorter_1/steer[5]" and b.sources["S/on"] == "sorter_1/running"
    assert b.targets == {"C/empty": "chute_out/empty"}
    r = Router(specs, project_speeds(project))
    notes = r.set_layout(desc)
    assert len(notes) == 1 and "X/gone" in notes[0]  # a signal the simulation does not have: said, left 0
    assert r.outputs(0, a.outputs.pack({})) is None and r.hold(0) == b""  # no image from the simulation yet

    fb = {"lift_1": {"level": 0.98, "level_set": 1, "on_deck": 2, "running": False},
          "sorter_1": {"running": True, "steer": [0, 0, 0, 0, 0, -35.0], "steer_set": [0.0] * 6},
          "belt_2": {"running": False, "speed_set": 0.0}, "clock": {"t_ns": 5_000_000}}
    ia, ib = r.inputs(ch.inputs.pack(fb))
    assert a.inputs.unpack(ia) == {"lift_1": {"level": pytest.approx(0.98), "n": 2}, "clock": {"t_ns": 5_000_000}}
    assert b.inputs.unpack(ib) == {"S": {"steer": [0, 0, 0, 0, 0, -35.0], "on": True}, "X": {"gone": False}}

    # the outputs no channel has hold the line as it is: a stopped belt stays stopped, at the project's speed
    held = ch.outputs.unpack(r.outputs(1, b.outputs.pack({"C": {"empty": True}})))
    assert held["chute_out"]["empty"] and not held["belt_2"]["run"] and held["belt_2"]["speed"] == pytest.approx(0.6)
    assert held["sorter_1"]["run"] and held["sorter_1"]["wheel_speed"] == pytest.approx(0.6)
    assert held["lift_1"]["level"] == 1  # (its level set point)
    assert a.outputs.unpack(r.hold(0))["lift_1"] == {"run": False, "level": 1}  # HOLD: channel a's outputs as they are
    full = ch.outputs.unpack(r.outputs(0, a.outputs.pack({"lift_1": {"run": True, "level": 0}, "clock": {"ack_ns": 5_000_000}})))
    assert full["lift_1"]["run"] and full["lift_1"]["level"] == 0 and full["clock"]["ack_ns"] == 5_000_000
    assert full["chute_out"]["empty"]  # channel b's, kept
    assert r.outputs(0, b"\0") is None  # not its size

    with pytest.raises(ValueError, match="output of channels a and b"):
        Router(tcp.channels({"channels": {"a": {"port": 1, "outputs": {"x": ["BIT empty = chute_out/empty"]}},
                                          "b": {"port": 2, "outputs": {"chute_out": ["BIT empty"]}}}}))
    with pytest.raises(ValueError, match="the same port"):
        tcp.channels({"channels": {"a": {"port": 1}, "b": {"port": 1}}})
    with pytest.raises(ValueError, match="unknown type"):
        tcp.channels({"channels": {"a": {"port": 1, "inputs": {"x": ["FLOAT y"]}}}})


def test_a_config_of_the_whole_line_is_the_simulations_own_layout():
    from studio.fieldbus.devices import config_text

    yaml = pytest.importorskip("yaml")
    _, _, ch, _ = _fieldbus_line()
    (spec,) = tcp.channels(yaml.safe_load(config_text(ch, 5009)))
    assert spec.port == 5009 and tcp.check_payload(spec) == tcp.check_payload(ch)


def test_plc_mock_needs_only_tcp():
    import ast

    src = (ROOT / "studio" / "fieldbus" / "plc_mock.py").read_text()
    mods = {a.name if isinstance(n, ast.Import) else n.module for n in ast.walk(ast.parse(src))
            if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert {m for m in mods if m and m.startswith("studio")} == {"studio.fieldbus"}
    assert "from studio.fieldbus import tcp" in src
    tsrc = (ROOT / "studio" / "fieldbus" / "tcp.py").read_text()
    assert "import studio" not in tsrc and "from studio" not in tsrc  # tcp.py: the standard library (and yaml)


def test_the_fieldbus_example_runs_its_programs_on_their_channels():
    """examples/fieldbus_line: the gateway and two clients of fieldbus.yaml; plc.py on the channel "plc" (a parcel at
    the lift's deck end lifts it; a full chute_out stops the source), unloader.py on "unloader" (its own names: it
    empties the chute 5 s after it is full)."""
    from studio.fieldbus.devices import project_speeds
    from studio.fieldbus.gateway import Router
    from studio.fieldbus.plc_mock import Plc, load_program

    path, project, ch, desc = _fieldbus_line()
    ext = [(c.use, c.args) for c in project.controllers if c.type == "external"]
    assert ext == [("studio:fieldbus_gateway", "--config fieldbus.yaml"),
                   ("studio:plc_mock", "--config fieldbus.yaml --channel plc --program plc.py"),
                   ("studio:plc_mock", "--config fieldbus.yaml --channel unloader --program unloader.py")]
    specs = tcp.channels(path.parent / "fieldbus.yaml")
    assert [(s.name, s.port) for s in specs] == [("plc", 5001), ("unloader", 5002)]
    r = Router(specs, project_speeds(project))
    assert r.set_layout(desc) == []  # every signal is the simulation's
    plcs = [(Plc(s.inputs, s.outputs), load_program(path.parent / p)) for s, p in zip(specs, ("plc.py", "unloader.py"))]

    def cycle(t, **fb):
        imgs = r.inputs(ch.inputs.pack({**{k: dict(v) for k, v in fb.items()}, "clock": {"t_ns": int(t * 1e9)}}))
        full = None
        for c, ((plc, mod), spec, img) in enumerate(zip(plcs, specs, imgs)):
            plc.inputs, plc.t = spec.inputs.unpack(img), t
            if plc.outputs is None:
                plc.outputs = spec.outputs.unpack(r.hold(c))
                mod.reset(plc)
            mod.step(plc)
            full = r.outputs(c, spec.outputs.pack(plc.outputs))
        return ch.outputs.unpack(full)

    run = {"running": True, "speed_set": 0.6}
    out = cycle(0.0, lift_1={"level": 0.0}, chute_out={}, belt_2=run, source_1={"on": True}, sorter_1=run)
    assert out["lift_1"]["level"] == 0 and out["belt_2"]["run"] and out["source_1"]["on"]
    assert out["sorter_1"]["run"] and out["sorter_1"]["wheel_speed"] == pytest.approx(0.6)  # not on a channel: held
    out = cycle(0.1, lift_1={"level": 0.0, "on_deck": 1}, eye_lift={"blocked": True})
    assert out["lift_1"]["level"] == 1 and not out["lift_1"]["run"] and not out["belt_2"]["run"]
    out = cycle(1.0, chute_out={"full": True, "count": 8})
    assert not out["source_1"]["on"] and not out["chute_out"]["empty"]
    out = cycle(6.1, chute_out={"full": True, "count": 8})
    assert out["chute_out"]["empty"] and not out["source_1"]["on"]
    out = cycle(6.2, chute_out={"count": 0})
    assert not out["chute_out"]["empty"] and out["source_1"]["on"]


def test_the_io_map_report_checks_a_config_against_the_line(tmp_path):
    """studio/fieldbus/report.py: addresses, conversions that change a value, signals the line lacks, an output of two
    channels; the page has each channel's byte map and its PLC declarations."""
    from studio.fieldbus import report

    path, project, _, _ = _fieldbus_line()
    assert report.config_of_project(project) == "fieldbus.yaml"
    a = report.analyse(project, tcp.channels(path.parent / "fieldbus.yaml"))
    assert [i for i in a["issues"] if i[0] != "info"] == []  # the example is clean
    assert "belt_in" in a["held"] and "chute_out" not in a["held"]
    specs = tcp.channels({"channels": {
        "a": {"port": 1, "inputs": {"lift_1": ["BYTE level", "WORD n = on_deck", "BIT x = nowhere"],
                                    "chute_out": ["WORD count"]},
              "outputs": {"lift_1": ["BIT run"], "belt_2": ["BIT running"]}},
        "b": {"port": 2, "outputs": {"L": {"from": "lift_1", "fields": ["BIT run"]}}}}})
    a = report.analyse(project, specs)
    msgs = {w: (lvl, t) for lvl, w, t in a["issues"]}
    assert msgs["a inputs lift_1/level"][0] == "warn" and "rounded" in msgs["a inputs lift_1/level"][1]
    assert msgs["a inputs chute_out/count"][0] == "warn" and "clipped" in msgs["a inputs chute_out/count"][1]
    assert "a inputs lift_1/n" not in msgs  # WORD into WORD
    assert msgs["a inputs lift_1/x"][0] == "error"
    assert "other direction" in msgs["a outputs belt_2/running"][1]  # an input named as an output
    assert msgs["lift_1/run"] == ("error", "an output of channels a, b: they overwrite each other")
    rows = a["channels"][0]["inputs"]["rows"]
    assert [r["addr"] for r in rows] == ["%IX0.0", "%IB1", "%IW2", "%IW4"]
    page = report.render(a, "t", "c.yaml")
    assert page.count('class="grid alist"') == 3 and "lift_1_level" in page and "AT %QX0.0" in page
    assert report.main([str(path), "--check"]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("channels:\n  a: {port: 1, inputs: {lift_1: [BIT nope]}}\n")
    assert report.main([str(path), "--config", str(bad), "--check"]) == 1


def _run_st(text: str, image: str, values: dict, endian: str, size: int):
    """A small interpreter of the generated SerializeToBytes for one image STRUCT (studio/fieldbus/st_export.py):
    the bytes it writes for {member expression: value}, from its ST declarations (types) and statements."""
    fmt = {"BYTE": "B", "UINT": "H", "INT": "h", "UDINT": "I", "DINT": "i", "REAL": "f", "ULINT": "Q", "LREAL": "d"}
    import re

    structs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s+(\w+) : STRUCT(?:\s+//.*)?$", line)
        if m:
            cur = structs.setdefault(m.group(1), {})
        elif cur is not None and (m := re.match(r"\s+(\w+) : (?:ARRAY\[0\.\.\d+\] OF )?(\w+);(?:\s+//.*)?$", line)):
            cur[m.group(1)] = m.group(2)
        elif "END_STRUCT" in line:
            cur = None

    def st_type(expr):
        dev, field = expr.split(".")
        return structs[structs[image][dev]][field.split("[")[0]]

    start = text.index("FUNCTION SerializeToBytes")
    body = text[start:text.index("END_FUNCTION", start)]
    assert f"value : {image};" in body
    buf, o = bytearray(size), "<" if endian == "LE" else ">"
    for line in body.splitlines():
        if m := re.match(r"\s+dest\[byteIdx \+ DINT#(\d+)\] := BYTE#16#00;", line):
            buf[int(m.group(1))] = 0
        elif m := re.match(r".*SetBit\(value := dest\[byteIdx \+ DINT#(\d+)\], index := USINT#(\d), bitValue := value\.(\S+)\);", line):
            assert st_type(m.group(3)) == "BOOL"
            if values[m.group(3)]:
                buf[int(m.group(1))] |= 1 << int(m.group(2))
        elif m := re.match(r"\s+offset := Serialize\(startOffset \+ UDINT#(\d+), value\.(\S+), dest, Endianness#(\w+)\);", line):
            assert m.group(3) == ("Little" if endian == "LE" else "Big")
            struct.pack_into(o + fmt[st_type(m.group(2))], buf, int(m.group(1)), values[m.group(2)])
    return bytes(buf)


def test_the_st_export_serializes_as_the_gateway_packs(tmp_path):
    """studio/fieldbus/st_export.py, a file per channel: Outputs' SerializeToBytes (run by a small interpreter) writes
    the bytes Layout.pack makes; both DeserializeFromBytes read the same offsets; the contract's constants; it needs
    only tcp.py."""
    import ast
    import re

    from studio.fieldbus import st_export as st

    path = ROOT / "examples" / "fieldbus_line" / "fieldbus.yaml"
    chans = tcp.channels(path)
    for endian in ("LE", "BE"):
        for c in chans:
            c = tcp.ChannelSpec(c.name, c.port, tcp.Layout(c.inputs.devices, endian), tcp.Layout(c.outputs.devices, endian),
                                c.sources, c.targets, c.host, c.node, endian)
            text = st.generate(c, "fieldbus.yaml")
            assert text.count("FUNCTION SerializeToBytes") == 1 and text.count("FUNCTION DeserializeFromBytes") == 2
            for im in st.images(c):
                vals = st.sample_values(im.layout)
                if im.name == "Outputs":
                    got = _run_st(text, im.name, {e: v for (_f, e, _t), v in zip(im.fields, vals)}, endian, im.layout.size)
                    assert got == im.layout.pack_flat(vals), c.name
                fns = [m.start() for m in re.finditer("FUNCTION DeserializeFromBytes", text)]
                start = next(i for i in fns if f"value : {im.name};" in text[i:text.index("END_FUNCTION", i)])
                body = text[start:text.index("END_FUNCTION", start)]
                reads = re.findall(r"value\.(\S+) := GetBit\(source\[byteIdx \+ DINT#(\d+)\], USINT#(\d)\)", body)
                reads += [(e, b, None) for b, e in re.findall(r"Deserialize\(startOffset \+ UDINT#(\d+), source, value\.(\S+),", body)]
                assert sorted(reads) == sorted((e, str(f.byte), None if f.bit is None else str(f.bit)) for f, e, _t in im.fields)
    plc = st.generate(chans[0], "fieldbus.yaml")
    assert "INPUTS_FINGERPRINT : DWORD := DWORD#16#%08X;" % chans[0].inputs.fingerprint in plc
    assert "PORT : UINT := UINT#5001;" in plc and plc.count("NAMESPACE Fieldbus.plc") == 1 and "unloader" not in plc
    assert re.search(r"sorter_1 : WheelSorterOut;", plc) and re.search(r"steer : ARRAY\[0\.\.5\] OF REAL;\s+// bytes \d+\.\.\d+, 4 each", plc)
    unl = st.generate(chans[1], "fieldbus.yaml", "Line.Io")
    assert "NAMESPACE Line.Io" in unl and "CHUTE : ChuteIn;" in unl and re.search(r"parcels : UDINT;\s+// bytes", unl)
    vec = st.generate_vectors(chans[0], "fieldbus.yaml")
    assert "USING Fieldbus.plc;" in vec and "METHOD PUBLIC Outputs_match_the_gateway" in vec
    assert "value.sorter_1.steer[5] := REAL#" in vec

    assert st.st_name("1st belt-A") == "x1st_belt_A" and st.st_name("TO") == "TOx" and st.st_name("level") == "level"
    # IEC 61131-3 keywords in any case are renamed (a source's "on", a robot's "program" and "task"), the signal's name
    # kept in the comment; no member or member access in the file is a keyword
    assert [st.st_name(n) for n in ("on", "On", "program", "task", "step")] == ["onx", "Onx", "programx", "taskx", "stepx"]
    assert "value.source_1.onx :=" in plc
    two_in = {"e1": {"type": "PhotoEye", "fields": ["BIT blocked"]}, "e3": {"type": "PhotoEye", "fields": ["BIT blocked", "DWORD count"]}}
    # a STRUCT per device type (the config's type: PhotoEye ...), in PascalCase; devices of one type with the same
    # members share it, their places in the image's lines; no type: the device's own name
    assert re.search(r"PhotoEyeIn : STRUCT\s+// eye_2, eye_div, eye_lift, eye_3, eye_loop\n\s+blocked : BOOL;\n\s+END_STRUCT;", plc)
    assert re.search(r"eye_div : PhotoEyeIn;\s+// blocked: byte 0, bit 1", plc) and "eye_div_In" not in plc
    assert re.search(r"SourceOut : STRUCT\s+// loop_src, source_1", plc) and re.search(r"source_1 : SourceOut;\s+// on: byte 0, bit 4", plc)
    assert "lift_1 : ElevatorIn;" in plc and re.search(r"level : REAL;\s+// bytes", plc)  # one of its type: as before
    two = tcp.channels({"channels": {"a": {"port": 1, "inputs": {
        "e1": {"type": "PhotoEye", "fields": ["BIT blocked"]}, "e2": {"type": "PhotoEye", "fields": ["BIT blocked"]},
        "e3": {"type": "PhotoEye", "fields": ["BIT blocked", "DWORD count"]}, "chute_out": ["BIT full"]}}}})[0]
    t2 = st.generate(two)
    assert "e1 : PhotoEyeIn;" in t2 and "e2 : PhotoEyeIn;" in t2 and "e3 : PhotoEyeCountIn;" in t2 and "chute_out : ChuteOutIn;" in t2
    # one device type, several sets of fields (banners of 16 and 24 beams, sorters of 6 and 4 rows): each named by what
    # differs, its extra fields and its array sizes; a number only when that is not enough (a field's data type)
    var = tcp.channels({"channels": {"a": {"port": 1, "inputs": {
        "scan_a": {"type": "LaserBanner", "fields": ["BIT blocked", "BIT beam[16]"]},
        "scan_b": {"type": "LaserBanner", "fields": ["BIT blocked", "BIT beam[24]"]},
        "scan_c": {"type": "LaserBanner", "fields": ["BIT blocked", "BIT beam[24]"]},
        "w1": {"type": "Odd", "fields": ["WORD v"]}, "w2": {"type": "Odd", "fields": ["DWORD v"]}},
        "outputs": {"s1": {"type": "WheelSorter", "fields": ["BIT run", "REAL steer[6]"]},
                    "s2": {"type": "WheelSorter", "fields": ["BIT run", "REAL steer[4]"]},
                    "s3": {"type": "WheelSorter", "fields": ["REAL steer[4]"]}}}}})[0]
    tv = st.generate(var)
    assert re.search(r"LaserBanner24In : STRUCT\s+// scan_b, scan_c", tv) and "scan_a : LaserBanner16In;" in tv
    assert "s1 : WheelSorterRun6Out;" in tv and "s2 : WheelSorterRun4Out;" in tv and "s3 : WheelSorter4Out;" in tv
    assert "w1 : OddIn;" in tv and "w2 : OddIn2;" in tv
    assert re.search(r"SourceOut : STRUCT", plc) and "SourceOut2" not in plc  # one set: the plain name
    assert st.pascal("eye_2") == "Eye2" and st.pascal("PhotoEye") == "PhotoEye"
    with pytest.raises(ValueError, match="a type is a name"):
        tcp.channels({"channels": {"a": {"port": 1, "inputs": {"e": {"type": "Photo Eye", "fields": ["BIT b"]}}}}})
    assert tcp.channels({"channels": {"a": {"port": 1, "inputs": two_in}}})[0].inputs.fingerprint == \
        tcp.channels({"channels": {"a": {"port": 1, "inputs": {k: v["fields"] for k, v in two_in.items()}}}})[0].inputs.fingerprint
    code = re.sub(r"//.*", "", plc + vec)
    used = set(re.findall(r"^\s+(\w+)\s*:", code, re.M)) | set(re.findall(r"\.(\w+)", code))
    assert not {n for n in used if n.upper() in st._RESERVED} - {"value", "offset"}  # the functions' own names
    assert not re.search(r"\.on\b", code)
    clash = tcp.channels({"channels": {"a": {"port": 1, "inputs": {"Belt": ["BIT run"], "belt": ["BIT run"]}}}})
    with pytest.raises(st.ExportError, match="same ST name"):  # ST names are case-insensitive
        st.generate(clash[0])
    big = tcp.channels({"channels": {"a": {"port": 1, "inputs": {"d": ["LREAL v[600]"]}}}})
    with pytest.raises(st.ExportError, match="4096"):
        st.generate(big[0])
    out = tmp_path / "io.st"
    assert st.main([str(path), "-o", str(out)]) == 2  # two channels: which one?
    assert st.main([str(path), "--channel", "plc", "-o", str(out)]) == 0 and out.read_text() == plc
    assert st.main([str(path), "--channel", "plc", "-o", str(out), "--check"]) == 0
    out.write_text("old")
    assert st.main([str(path), "--channel", "plc", "-o", str(out), "--check"]) == 1 and out.read_text() == "old"
    src = (ROOT / "studio" / "fieldbus" / "st_export.py").read_text()
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert {m for m in mods if m and m.startswith("studio")} == {"studio.fieldbus"}


def test_the_fieldbus_tab_model_round_trips_the_config():
    import yaml

    from studio.fieldbus import editor

    path, project, _ch, _desc = _fieldbus_line()
    got = editor.load(project, path.parent)
    assert got["file"] == "fieldbus.yaml" and got["exists"] and got["wired"] and got["error"] is None
    assert {c["name"]: c["program"] for c in got["model"]["channels"]} == {"plc": "plc.py", "unloader": "unloader.py"}
    ids = [d["id"] for d in got["devices"]]
    assert "chute_out" in ids and "clock" in ids and "BIT" in got["types"]
    want = tcp.channels(yaml.safe_load((path.parent / "fieldbus.yaml").read_text()))
    text = editor.text_of_model(got["model"])
    again = tcp.channels(yaml.safe_load(text))
    assert [(c.name, c.port, c.inputs.fingerprint, c.outputs.fingerprint, c.sources, c.targets) for c in again] == \
           [(c.name, c.port, c.inputs.fingerprint, c.outputs.fingerprint, c.sources, c.targets) for c in want]
    assert "# plc_mock runs plc.py" in text
    # each device's type is kept, written, and the same in the ST from the tab and from the file
    assert [[d.get("type") for d in c["inputs"]] for c in got["model"]["channels"]][1] == ["Chute", "Clock"]
    assert "eye_div: {type: PhotoEye, fields: [BIT blocked]}" in text and "CHUTE: {from: chute_out, type: Chute, fields:" in text
    assert [[k for _d, k, _s in c.inputs.devices] for c in again] == [[k for _d, k, _s in c.inputs.devices] for c in want]
    # a device added in the tab (no type yet) gets the simulation's kind of its device
    fresh = {"channels": [{"name": "x", "port": 9, "inputs": [{"dev": "eye_2", "from": "eye_2", "fields": []},
                                                              {"dev": "MINE", "from": "belt_2", "type": "", "fields": []}],
                           "outputs": [{"dev": "robot_x", "from": "nope", "fields": []}]}]}
    editor.with_types(fresh, project)
    assert [d["type"] for d in fresh["channels"][0]["inputs"]] == ["PhotoEye", "Conveyor"]
    assert not fresh["channels"][0]["outputs"][0].get("type")  # not a device of the line: none
    # the controllers: the gateway on the file, a plc_mock per channel with a program, the rest kept
    model = got["model"]
    model["channels"][1]["program"] = ""
    ctrls = editor.controllers_for(project, model, "bus.yaml")
    uses = [c["use"] for c in ctrls]
    assert uses.count(editor.GATEWAY) == 1 and uses.count(editor.PLC_MOCK) == 1 and editor.INNER in uses
    assert ctrls[uses.index(editor.GATEWAY)]["args"] == "--config bus.yaml"
    assert "--channel plc --program plc.py" in ctrls[uses.index(editor.PLC_MOCK)]["args"]


def test_the_fieldbus_tab_saves_wires_and_generates(tmp_path):
    import shutil
    import sys

    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.fieldbus import editor
    from studio.project import load_project

    src, *_ = _fieldbus_line()
    shutil.copytree(src.parent, tmp_path / "line")
    path = tmp_path / "line" / "project.yaml"
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    try:
        got = app.fieldbus({"op": "load"})
        assert got["saved"] and [g["id"] for g in got["generators"]][:1] == ["ax"]
        # an edit, not saved: the tab's device list follows it (op catalog)
        from studio.project import Project

        doc = app.project.model_dump(mode="json")
        doc["elements"].append({"id": "eye_new", "type": "generator", "kind": "ir_sensor", "pose": {"pos": [0, 0, 0]}})
        saved_project, app.project = app.project, Project.model_validate(doc)
        ids = [d["id"] for d in app.fieldbus({"op": "catalog"})["devices"]]
        assert "eye_new" in ids and "eye_new" not in [d["id"] for d in got["devices"]]
        app.project = saved_project
        model = got["model"]
        pv = app.fieldbus({"op": "preview", "model": model, "file": "bus.yaml", "report": True})
        assert [c["name"] for c in pv["channels"]] == ["plc", "unloader"] and 'class="grid alist"' in pv["html"]
        assert not [i for i in pv["issues"] if i[0] == "error"]
        assert "error" in app.fieldbus({"op": "preview", "model": {"channels": [{"name": "x"}]}})
        # a channel of its own: the unloader's program dropped, saved under another name
        model["channels"][1]["program"] = ""
        r = app.fieldbus({"op": "save", "model": model, "file": "bus.yaml"})
        assert Path(r["path"]) == (tmp_path / "line" / "bus.yaml").resolve() and r["missing"] == [] and r["wired"]
        saved = load_project(path)
        assert editor.config_file(saved) == "bus.yaml"
        assert [c.args for c in saved.controllers if c.use == editor.PLC_MOCK] == \
               ["--config bus.yaml --channel plc --program plc.py"]
        assert editor.load(saved, path.parent)["model"]["channels"][1]["program"] == ""
        text = path.read_text()
        assert app.fieldbus({"op": "save", "model": model, "file": "bus.yaml"})["wired"] is False
        assert path.read_text() == text  # the same controllers: the project file stays as it is
        # an output with two writers is refused
        bad = editor.load(saved, path.parent)["model"]
        bad["channels"][1]["outputs"] = bad["channels"][0]["outputs"]
        with pytest.raises(ValueError):
            app.fieldbus({"op": "save", "model": bad, "file": "bus.yaml"})
        with pytest.raises(ValueError, match="which channel"):
            app.fieldbus({"op": "generate", "model": model, "file": "bus.yaml", "generator": "ax"})
        g = app.fieldbus({"op": "generate", "model": model, "file": "bus.yaml", "generator": "ax", "channel": "unloader",
                          "save": True})
        assert g["filename"] == "unloader.st" and "NAMESPACE Fieldbus.unloader" in g["text"]
        assert (tmp_path / "line" / "unloader.st").exists()
        t = app.fieldbus({"op": "generate", "model": model, "file": "bus.yaml", "generator": "ax_tests", "channel": "plc"})
        assert t["filename"] == "plc_test.st" and "path" not in t
        for name in ("../out.yaml", "project.yaml", "x.py"):
            with pytest.raises(PermissionError):
                app.fieldbus({"op": "generate", "model": model, "file": "bus.yaml", "channel": "plc", "filename": name,
                              "save": True})
    finally:
        app.external.close()
        app.server.stop()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_isolation_hides_other_elements_beams_drawings_and_parcels():
    """Isolating an element hides the other sensors' beams, the layout drawings and the parcels: nodes of their own,
    not meshes (studio/app.py _apply_visibility)."""
    import sys
    from types import SimpleNamespace

    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    path = ROOT / "examples" / "fieldbus_line" / "project.yaml"
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    try:
        app.scene = {"bodies": [{"element": "eye_1"}, {"element": "scan_1"}, {"element": "hall"}], "elements": {}}
        node = lambda: SimpleNamespace(visible=True)  # noqa: E731
        app._beam_nodes = {"eye_1": node(), "scan_1": node()}
        app._layout_nodes = {"hall": node()}
        app._parcel_node = node()
        app.isolate, app.sel = True, ("robot", "eye_1")
        app._apply_visibility()
        assert app._beam_nodes["eye_1"].visible and not app._beam_nodes["scan_1"].visible
        assert not app._layout_nodes["hall"].visible and not app._parcel_node.visible
        app.isolate = False
        app._apply_visibility()
        assert all(n.visible for n in [*app._beam_nodes.values(), app._layout_nodes["hall"], app._parcel_node])
    finally:
        app.server.stop()


def test_a_full_port_closes_its_idlest_client_and_keeps_listening(monkeypatch):
    """Past MAX_CLIENTS a new client closes the one silent longest: idle sockets cannot lock the PLC out."""
    import socket

    monkeypatch.setattr(tcp, "MAX_CLIENTS", 3)
    gone = []
    srv = tcp.TcpServer("127.0.0.1", 0, on_disconnect=gone.append)
    idle = [socket.create_connection(("127.0.0.1", srv.port)) for _ in range(3)]
    try:
        time.sleep(0.3)
        plc = tcp.TcpClient("127.0.0.1", srv.port)
        assert plc.wait_connected(5)
        deadline = time.time() + 5
        while not gone and time.time() < deadline:
            time.sleep(0.05)
        assert gone == [1]  # the first idle one
        plc.close()
    finally:
        for s in idle:
            s.close()
        srv.close()


def test_endian_is_le_or_be():
    with pytest.raises(ValueError, match="endian"):
        tcp.channels({"endian": "<script>", "channels": {"a": {"port": 5001}}})



def test_the_safe_state_stops_and_de_energizes_only_the_channels_outputs():
    """devices.safe: run, push, on and pulses off; set points, levels and angles kept (nothing moves somewhere new).
    Router.safe: only the channel's own outputs change; another channel's and the held ones stay."""
    from studio.fieldbus.devices import KINDS, project_speeds, safe
    from studio.fieldbus.gateway import Router

    assert safe(KINDS["Diverter"], {"run": True, "speed": 0.8, "push": True}) == {"run": False, "speed": 0.8, "push": False}
    assert safe(KINDS["Elevator"], {"run": True, "speed": 0.5, "level": 2}) == {"run": False, "speed": 0.5, "level": 2}
    assert safe(KINDS["Robot"], {"start": True, "hold": False, "grip": True})["hold"] is True
    assert safe(KINDS["Robot"], {"start": True, "hold": False, "grip": True})["grip"] is True  # it keeps what it holds

    _, project, ch, desc = _fieldbus_line()
    specs = tcp.channels({"channels": {
        "a": {"port": 1, "outputs": {"lift_1": ["BIT run", "WORD level"], "sorter_1": ["BIT run", "REAL steer[6]"]}},
        "b": {"port": 2, "outputs": {"C": {"from": "chute_out", "fields": ["BIT empty"]}, "src": {"from": "source_1", "fields": ["BIT on"]}}}}})
    assert specs[0].watchdog == tcp.WATCHDOG
    r = Router(specs, project_speeds(project))
    r.set_layout(desc)
    assert r.safe(0) is None  # nothing from the simulation yet
    r.inputs(ch.inputs.pack({"clock": {"t_ns": 1}}))
    a, b = specs
    r.outputs(0, a.outputs.pack({"lift_1": {"run": True, "level": 2}, "sorter_1": {"run": True, "steer": [10.0] * 6}}))
    r.outputs(1, b.outputs.pack({"C": {"empty": True}, "src": {"on": True}}))
    out = ch.outputs.unpack(r.safe(0))
    assert not out["lift_1"]["run"] and out["lift_1"]["level"] == 2
    assert not out["sorter_1"]["run"] and out["sorter_1"]["steer"] == [pytest.approx(10.0)] * 6
    assert out["chute_out"]["empty"] and out["source_1"]["on"]  # channel b's: untouched
    out = ch.outputs.unpack(r.safe(1))
    assert not out["chute_out"]["empty"] and not out["source_1"]["on"]


def test_the_watchdog_trips_when_the_plc_goes_quiet_or_away(monkeypatch):
    """Armed by a client's output image; tripped when that client disconnects, or when no image came for `watchdog`
    seconds of both the wall clock and the simulation's time (paused: never); then armed again by the next image."""
    from studio import robot_link as rl
    from studio.fieldbus.gateway import Gateway

    monkeypatch.setenv("STUDIO_LINK_NS", f"fbwd{os.getpid()}")
    _, _, ch, desc = _fieldbus_line()
    specs = tcp.channels({"channels": {"a": {"port": 0, "watchdog": 0.2, "outputs": {"belt_2": ["BIT run", "REAL speed"]}}}})
    g = Gateway(specs, verbose=False)
    sim = rl.Reader(rl.topic("fieldbus", "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY, raw=True)
    try:
        g.router.set_layout(desc)
        g.router.inputs(ch.inputs.pack({"clock": {"t_ns": 1_000_000_000}}))
        out = specs[0].outputs

        def last():
            got = sim.drain()
            return ch.outputs.unpack(got[-1])["belt_2"] if got else None

        def plc_writes(cli, run=True):
            cli.send(out.pack({"belt_2": {"run": run, "speed": 0.7}}), tcp.IO, 1)
            deadline = time.time() + 5
            while not g._armed[0] and time.time() < deadline:
                time.sleep(0.01)
            assert g._armed[0]
            assert last()["run"] is run

        cli = tcp.TcpClient("127.0.0.1", g.port)
        assert cli.wait_connected(5)
        cli.send(out.pack({"belt_2": {"run": True, "speed": 0.7}}), tcp.IO, 1)  # before its layout check: refused
        f = cli.recv(5)
        assert f.type == tcp.TEXT and b"LAYOUT_CHECK" in f.payload and not g._armed[0]
        ins_lay, out_lay = g.router.layouts[0]
        cli.send(tcp.check_layouts(ins_lay, out_lay, "LE", 0), tcp.LAYOUT_CHECK, 1, latest=False)
        assert tcp.read_check(cli.recv(5).payload)[1] == 1
        other = tcp.TcpClient("127.0.0.1", g.port)
        assert other.wait_connected(5)
        other.send(tcp.check_layouts(ins_lay, out_lay, "LE", 0), tcp.LAYOUT_CHECK, 1, latest=False)
        assert tcp.read_check(other.recv(5).payload)[1] == 1
        plc_writes(cli)
        other.send(out.pack({"belt_2": {"run": False, "speed": 0.7}}), tcp.IO, 1)  # a second writer: refused
        f = other.recv(5)
        assert f.type == tcp.TEXT and b"one writer" in f.payload and last() is None
        other.close()
        # quiet, but the simulation paused (its time stands still): no trip
        g._io_at[0] = (time.monotonic() - 5.0, g.router._t)
        g._watch()
        assert g._armed[0] and last() is None
        # quiet while it runs: tripped
        g.router.inputs(ch.inputs.pack({"clock": {"t_ns": 2_000_000_000}}))
        g._watch()
        assert not g._armed[0] and last() == {"run": False, "speed": pytest.approx(0.7)}
        assert g.stats["watchdog"] == 1
        # armed again; the client gone: tripped at once
        plc_writes(cli)
        cli.close()
        deadline = time.time() + 5
        while g._armed[0] and time.time() < deadline:
            time.sleep(0.01)
        assert not g._armed[0] and g.stats["watchdog"] == 2 and last()["run"] is False
        assert ch.outputs.unpack(g.router.sim_out.pack_flat(g.router.out))["belt_2"]["run"] is False  # HOLD: stopped
    finally:
        sim.close()
        g.close()


def test_the_gateway_gone_puts_the_plcs_outputs_to_the_safe_state():
    """The inner controller: the gateway's process ended after a PLC's outputs came: those devices stop."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("fb_inner", ROOT / "studio" / "controllers" / "fieldbus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class IO:
        def __init__(self):
            self.memory, self.sent, self.warned = {}, [], []

        def command(self, d, **c):
            self.sent.append((d, c))

        def warn(self, msg):
            self.warned.append(msg)

        error = warn

    io = IO()
    io.memory.update(kinds=[("belt_2", "Conveyor"), ("diverter_1", "Diverter"), ("clock", "Clock")], plc=True,
                     last={"belt_2": {"run": True, "speed": 0.6}, "diverter_1": {"run": True, "speed": 0.5, "push": True},
                           "clock": {"ack_ns": 5}})
    mod._safe(io)
    assert ("belt_2", {"run": False}) in io.sent and ("diverter_1", {"push": False}) in io.sent
    assert io.memory["last"]["belt_2"] == {"run": False, "speed": 0.6} and io.warned


def test_a_control_panel_on_the_fieldbus():
    """A control panel's buttons are BIT inputs and its lamps BIT outputs, named and counted as the panel has them;
    the lamps follow the PLC's outputs and go dark on the watchdog; the ST has ControlPanelIn / ControlPanelOut."""
    from studio.fieldbus import st_export as st
    from studio.fieldbus.devices import KINDS, channel_of_project, channel_of_states, commands, feedback, safe
    from studio.project import Project
    from studio.workers.shapes import panel_items, panel_layout, GENERATOR_DEFAULTS

    assert panel_items("start:green, stop:red; reset") == [("start", "green"), ("stop", "red"), ("reset", "green")]
    for bad, msg in (("a b", "letters"), ("x, X", "two buttons"), ("go:pink", "colour")):
        with pytest.raises(ValueError, match=msg):
            panel_items(bad)
    lay = panel_layout({**GENERATOR_DEFAULTS["control_panel"], "buttons": "a, b, c, d, e", "columns": 2})
    assert [b["name"] for b in lay["buttons"]] == list("abcde") and len({round(b["pos"][2], 3) for b in lay["buttons"]}) == 3
    proj = Project.model_validate({"name": "p", "elements": [
        {"id": "op_1", "type": "generator", "kind": "control_panel", "params": {"buttons": "start, stop:red", "leds": "run, fault:red"}}]})
    ch = channel_of_project(proj)
    fb = {d: [s.name for s in sp] for d, _k, sp in ch.inputs.devices}
    cmd = {d: [s.name for s in sp] for d, _k, sp in ch.outputs.devices}
    assert fb["op_1"] == ["start", "stop"] and cmd["op_1"] == ["run", "fault"]
    st_ = {"kind": "control_panel", "buttons": {"start": True, "stop": False}, "leds": {"run": False, "fault": False}}
    same = channel_of_states({"op_1": st_})
    assert (same.inputs.fingerprint, same.outputs.fingerprint) == (ch.inputs.fingerprint, ch.outputs.fingerprint)
    k = KINDS["ControlPanel"]
    assert feedback(k, st_) == {"start": True, "stop": False}
    assert commands(k, {"run": True, "fault": False}, None) == [{"led": "run", "lit": True}, {"led": "fault", "lit": False}]
    assert commands(k, {"run": True, "fault": True}, {"run": True, "fault": False}) == [{"led": "fault", "lit": True}]
    assert safe(k, {"run": True, "fault": True}) == {"run": False, "fault": False}
    cfg = tcp.channels({"channels": {"plc": {"port": 1, "inputs": {"op_1": {"type": "ControlPanel", "fields": ["BIT start", "BIT stop"]}},
                                             "outputs": {"op_1": {"type": "ControlPanel", "fields": ["BIT run", "BIT fault"]}}}}})[0]
    text = st.generate(cfg)
    assert "op_1 : ControlPanelIn;" in text and "op_1 : ControlPanelOut;" in text and "value.op_1.run" in text
