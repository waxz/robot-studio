"""Layouts (2D CAD drawings on the floor, studio/cad/dxf.py) and generated equipment (studio/workers/shapes.py):
units, origin, block references, annotation filters, walls, the worker payload, placing on a block, and every
equipment kind's parts."""

import math
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

ezdxf = pytest.importorskip("ezdxf")

from studio.cad import dxf  # noqa: E402
from studio.workers.shapes import EQUIPMENT_DEFAULTS, expand  # noqa: E402

EXAMPLE = Path(__file__).parents[1] / "examples" / "factory_layout"


def _plan(path: Path, insunits=ezdxf.units.MM, offset=(100000.0, 50000.0)) -> Path:
    """A 10 x 5 m room far from the drawing's 0,0 (as plant drawings often are), a rotated block, a dimension, a text."""
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = insunits
    ox, oy = offset
    doc.layers.add("WALL")
    doc.layers.add("EQUIP")
    blk = doc.blocks.new("BASE")
    blk.add_lwpolyline([(-300, -300), (300, -300), (300, 300), (-300, 300)], close=True)  # layer 0: takes the insert's
    msp = doc.modelspace()
    msp.add_lwpolyline([(ox, oy), (ox + 10000, oy), (ox + 10000, oy + 5000), (ox, oy + 5000)], close=True,
                       dxfattribs={"layer": "WALL"})
    msp.add_arc((ox + 5000, oy), 1000, 0, 180, dxfattribs={"layer": "WALL"})
    msp.add_blockref("BASE", (ox + 2000, oy + 1000), dxfattribs={"layer": "EQUIP", "rotation": 90})
    msp.add_linear_dim(base=(ox, oy - 800), p1=(ox, oy), p2=(ox + 10000, oy), dimstyle="EZDXF",
                       dxfattribs={"layer": "DIM"}).render()
    msp.add_text("ROOM", dxfattribs={"layer": "TEXT"}).set_placement((ox + 100, oy + 100))
    out = path / "plan.dxf"
    doc.saveas(out)
    return out


def test_read_units_origin_blocks(tmp_path):
    f = _plan(tmp_path)
    d = dxf.read(f)
    assert d.scale == 0.001 and "($INSUNITS)" in d.units
    assert d.size == pytest.approx((10.0, 5.0), abs=1e-6) and d.shift == pytest.approx((100.0, 50.0))
    assert d.segments.reshape(-1, 2).min(0) == pytest.approx([0, 0], abs=1e-6)  # lower-left corner at the pose
    assert d.inserts == [{"block": "BASE", "layer": "EQUIP", "pos": pytest.approx([2.0, 1.0]), "rot_deg": 90.0}]
    counts = d.layer_counts()
    assert counts["EQUIP"] == 4 and "0" not in counts  # the block's layer-0 square is on the insert's layer
    assert "DIM" not in counts and "TEXT" not in counts  # dimensions skipped by default, texts always
    arc = d.segments[d.layer_of == d.layers.index("WALL")]
    assert len(arc) > 4 + 10  # the arc is flattened to short pieces (5 mm chord error)
    with_dims = dxf.read(f, skip=())
    assert with_dims.layer_counts().get("DIM", 0) > 0
    assert dxf.read(f, units="m").size == pytest.approx((10000.0, 5000.0), rel=1e-6)  # units set by hand
    own = dxf.read(f, origin="drawing")
    assert own.shift == (0.0, 0.0) and own.inserts[0]["pos"] == pytest.approx([102.0, 51.0])
    assert dxf.read(f) is d  # cached until the file changes


def test_unitless_and_dwg(tmp_path):
    d = dxf.read(_plan(tmp_path, insunits=0))
    assert d.scale == 0.001 and any("no unit" in w for w in d.warnings)
    from ezdxf.addons import odafc

    if not odafc.is_installed():
        (tmp_path / "x.dwg").write_bytes(b"AC1032")
        with pytest.raises(ValueError, match="ODA File Converter"):
            dxf.read(tmp_path / "x.dwg")


def test_walls(tmp_path):
    d = dxf.read(_plan(tmp_path))
    boxes, warns = dxf.walls(d, {"WALL": 2.5, "NOPE": 1.0}, thickness=0.2)
    assert any("NOPE" in w for w in warns)
    lengths = sorted(b[0][0] for b in boxes)
    assert lengths[-1] == pytest.approx(10.0) and lengths[-2] == pytest.approx(10.0)
    for size, centre, q in boxes:
        assert size[1:] == [0.2, 2.5] and centre[2] == pytest.approx(1.25)
        assert np.linalg.norm(q) == pytest.approx(1.0)
    assert dxf.walls(d, {"WALL": 2.5}, hidden=["WALL"])[0] == []


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_example_in_the_studio(tmp_path):
    """The factory example: the layout's walls are scene bodies, its info reaches the panel, and a robot is placed on
    a ROBOT_BASE block (position and the block's rotation) as one edit."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = EXAMPLE / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        assert app.scene is not None, app.error
        st = app.state()
        lay = next(e for e in st["elements"] if e["id"] == "plan")
        assert lay["type"] == "layout" and lay["nbody"] == 20  # WALL (12 pieces) and FENCE (8) as walls
        info = lay["layout"]
        assert info["size"] == pytest.approx([24.0, 14.0]) and not info["warnings"]
        bases = next(b for b in info["blocks"] if b["name"] == "ROBOT_BASE")["inserts"]
        assert [i["world"][:2] for i in bases] == [pytest.approx([10.0, 4.3]), pytest.approx([14.0, 9.7])]
        assert "plan.dxf" in app.drawing_files()
        app.place_at_insert("abb_irb1200", "plan", bases[0]["index"])
        abb = next(e for e in app.project.elements if e.id == "abb_irb1200")
        assert abb.pose.pos == pytest.approx((10.0, 4.3, 0.0)) and abb.pose.rpy_deg[2] == pytest.approx(-90.0)
        app.undo()
        assert next(e for e in app.project.elements if e.id == "abb_irb1200").pose.pos == pytest.approx((14.0, 9.7, 0.0))
        x0, y0, x1, y1 = app._floor_extent()
        assert x0 <= -2 and x1 >= 26 and y1 >= 16  # the grid covers the hall
        with pytest.raises(ValueError):
            app.place_at_insert("plan", "plan", 0)  # a layout is not placed on itself
    finally:
        app.close()


def _parts(kind, **params):
    return expand({"id": "e", "type": "generator", "kind": kind, "params": params, "pose": {"pos": [0, 0, 0]},
                   "color": [0.5, 0.5, 0.5]})


@pytest.mark.parametrize("kind", sorted(set(EQUIPMENT_DEFAULTS) - {"curved_belt", "curved_roller", "polygon_belt", "source",
                                                                     "pallet", "chute", "ir_sensor", "laser_banner",
                                                                     "control_panel"}))
def test_equipment_kinds(kind):
    parts = _parts(kind)
    assert parts and all(p["dynamic"] is False for p in parts)
    p = EQUIPMENT_DEFAULTS[kind]
    for part in parts:  # inside the footprint, x from the start, on or above the floor
        half_z = part["size"][2] / 2 if part["type"] == "box" else 0.0
        assert part["pos"][2] - half_z >= -1e-9
        assert -0.2 <= part["pos"][0] <= p["length"] + 0.2
        assert abs(part["pos"][1]) <= p["width"] / 2 + 1.2  # a pusher stands beside its belt
    top = max(q["pos"][2] + (q["size"][0] if q["type"] == "cylinder" else q["size"][2] / 2) for q in parts
              if "roller" in q["name"] or "belt" in q["name"] or "wheel" in q["name"])
    assert top == pytest.approx(p["height"] + (p.get("levels", 1) > 1) * p.get("platform", 0) * p.get("level_height", 0), abs=0.02)


@pytest.mark.parametrize("kind", ["curved_belt", "curved_roller", "polygon_belt", "source", "pallet", "chute", "ir_sensor",
                                  "laser_banner", "control_panel"])
def test_flow_kinds_stand_on_the_floor(kind):
    parts = _parts(kind)
    assert parts
    for part in parts:
        half_z = part["size"][2] / 2 if part["type"] == "box" else 0.0
        assert part["pos"][2] - half_z >= -1e-9
    drawn = {part["collide"] for part in parts}
    assert drawn == ({False} if kind in ("source", "ir_sensor", "laser_banner") else
                     {True, False} if kind in ("curved_roller", "control_panel") else {True})  # rollers, a panel's buttons: drawn only


def test_equipment_parameters():
    rollers = [q for q in _parts("roller", length=2.0, pitch=0.1) if q["name"].split("/")[1].startswith("roller")]
    assert len(rollers) == 20 and all(q["type"] == "cylinder" and q["size"][1] == pytest.approx(0.6) for q in rollers)
    plate = lambda s: next(q for q in _parts("diverter", stroke=s) if q["name"].split("/")[1].startswith("plate"))["pos"][1]  # noqa: E731
    assert plate(1.0) - plate(0.0) == pytest.approx(0.6 + 0.05)  # side +1 pushes towards +y, to the far edge
    reach = lambda r: [q for q in _parts("diverter", stroke=1.0, reach=r) if q["name"].split("/")[1].startswith("plate")][0]["pos"][1]  # noqa: E731
    assert reach(0.2) - reach(0.0) == pytest.approx(0.2)  # reach: further past the far edge
    carriage = lambda lv: next(q for q in _parts("elevator", platform=lv) if q["name"].split("/")[1].startswith("carriage"))["pos"][2]  # noqa: E731
    assert carriage(1.0) - carriage(0.0) == pytest.approx(1.0)
    wheels = [q for q in _parts("wheel_sorter", rows=3, columns=4) if q["name"].split("/")[1].startswith("wheel")]
    assert len(wheels) == 12
    turned = expand({"id": "e", "type": "generator", "kind": "belt", "params": {"length": 2.0},
                     "pose": {"pos": [1, 2, 0], "rpy_deg": [0, 0, 90]}})
    belt = next(q for q in turned if q["name"].split("/")[1].startswith("belt"))
    assert belt["pos"][:2] == pytest.approx([1.0, 3.0])  # the start at the pose, running along the pose's x


def test_project_accepts_equipment_and_layouts():
    from studio.editing import apply_edit
    from studio.project import Project

    p = Project(name="t")
    for kind in ("belt", "roller", "diverter", "wheel_sorter", "elevator"):
        p = apply_edit(p, {"action": "add", "kind": kind})
    p = apply_edit(p, {"action": "add", "kind": "layout", "asset": "drawings/Hall 2.dxf"})
    assert [e.id for e in p.elements] == ["belt", "roller", "diverter", "wheel_sorter", "elevator", "Hall_2"]
    with pytest.raises(ValueError):
        apply_edit(p, {"action": "add", "kind": "layout"})
    assert math.isclose(p.elements[0].resolved()["height"], 0.75)
