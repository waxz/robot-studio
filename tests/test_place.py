"""Place and draw (studio/app.py: click tools in the 3D view) and side frame gaps."""

import socket
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

pytest.importorskip("ezdxf")

from studio.workers.shapes import _frame_pieces, expand  # noqa: E402

ROOT = Path(__file__).parents[1]


def test_frame_gaps():
    assert _frame_pieces(3.0, [(1.0, 1.5)]) == [(0.0, 1.0), (1.5, 3.0)]
    assert _frame_pieces(3.0, [(2.5, 3.5), (-1, 0.01)]) == [(0.01, 2.5)]
    parts = expand({"id": "b", "type": "generator", "kind": "belt", "pose": {"pos": [0, 0, 0]},
                    "params": {"length": 3.0, "openings": "left:1.0-1.5", "open_side": "right"}})
    frames = [q for q in parts if "frame" in q["name"]]
    tops = sorted(round(q["pos"][0], 3) for q in frames if q["pos"][1] > 0 and q["pos"][2] > 0.6)
    assert tops == [0.5, 2.25]  # the left frame around its gap
    assert all(q["pos"][2] < 0.65 for q in frames if q["pos"][1] < 0)  # the right side: only a rail below the belt


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_click_tools(tmp_path):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    src = ROOT / "examples" / "factory_layout"
    (tmp_path / "plan.dxf").write_bytes((src / "plan.dxf").read_bytes())
    doc = yaml.safe_load((src / "project.yaml").read_text())
    doc["elements"] = [e for e in doc["elements"] if e["type"] != "robot"]
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(doc))
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = tmp_path / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        click = lambda x, y: app._tool_click(NS(ray_origin=(x, y, 10.0), ray_direction=(0.0, 0.0, -1.0)))  # noqa: E731
        last = lambda: app.project.elements[-1]  # noqa: E731
        assert app._snap((1.52, 3.49, 10), (0, 0, -1))["point"] == pytest.approx([1.5, 3.5])  # an equipment end
        assert app._snap((5.0, 10.52, 10), (0, 0, -1))["snap"] == "on a line"
        hit = app._snap((3.03, 6.02, 10), (0, 0, -1))
        assert hit["snap"] == "grid" and hit["point"] == pytest.approx([3.05, 6.0]) and hit["raw"] == [3.03, 6.02]
        app.start_tool("conveyor", "belt")
        click(1.52, 3.49)
        click(9.0, 3.51)
        n = len(app.project.elements)
        assert app.tool["pending"]["adds"][0]["kind"] == "belt" and len(app.project.elements) == n  # a preview
        click(11.0, 3.5)  # ignored while the preview waits
        assert app.tool["points"] == [pytest.approx([9.0, 3.5])] and len(app.project.elements) == n
        app.finish_tool()  # Create (Enter)
        e = last()
        assert e.kind == "belt" and e.pose.pos[:2] == pytest.approx((1.5, 3.5)) and e.params["length"] == pytest.approx(7.5)
        assert app.tool["points"] == [pytest.approx([9.0, 3.5])]  # the next starts at its end
        app.start_tool("along", "roller")
        click(5.0, 10.52)
        click(5.0, 10.52)  # the preview, then the same line again: created
        assert last().kind == "roller" and last().params["length"] == pytest.approx(20.5)
        app.start_tool("place", "ir_sensor")
        click(4.0, 3.5)
        app.finish_tool()
        assert last().kind == "ir_sensor" and last().params["beam_height"] == pytest.approx(0.85)
        app.start_tool("curve", "curved_belt")
        for x, y in ((12, 6), (12, 5), (13, 6)):
            click(x, y)
        app.set_reverse(True)  # R: the curve the other way round
        assert app.tool["pending"]["adds"][0]["params"]["start_deg"] == 0.0
        app.set_reverse(False)
        app.finish_tool()
        assert last().params == {"radius": 1.0, "start_deg": -90.0, "end_deg": 0.0}
        app.start_tool("sketch")
        for x, y in ((2, 6), (4, 6), (4, 8)):
            click(x, y)
        assert last().type == "layout" and last().file is None and len(last().lines) == 2
        assert app._snap((4.02, 7.97, 10), (0, 0, -1))["snap"] == "endpoint"  # the sketch snaps too
        app.stop_tool()
        assert app.tool is None and app.error is None
    finally:
        app.close()


def test_polygon_belt_geometry():
    from studio.workers.shapes import prism_mesh, triangulate

    tri = expand({"id": "m", "type": "generator", "kind": "polygon_belt", "pose": {"pos": [0, 0, 0]},
                  "params": {"outline": "0,-0.25 0.873,0.25 0,0.25", "frame_edges": "1"}})
    slabs = [q for q in tri if q["type"] == "prism"]
    assert len(slabs) == 1 and slabs[0]["role"] == "surface" and len(slabs[0]["verts"]) == 3
    assert len([q for q in tri if "frame" in q["name"]]) == 1 and len([q for q in tri if "leg" in q["name"]]) == 3
    concave = [(0, 0), (2, 0), (2, 2), (1, 1), (0, 2)]
    assert len(triangulate(concave)) == 3
    parts = expand({"id": "c", "type": "generator", "kind": "polygon_belt", "pose": {"pos": [0, 0, 0]},
                    "params": {"outline": " ".join(f"{x},{y}" for x, y in concave)}})
    assert len([q for q in parts if q["type"] == "prism"]) == 3  # convex pieces for collision
    import trimesh

    m = trimesh.Trimesh(*prism_mesh(concave, 0.05))
    assert m.is_watertight and m.volume == pytest.approx(3.0 * 0.05)


def test_polygon_tool_and_builtin_collision(tmp_path):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, save_project

    path = tmp_path / "project.yaml"
    save_project(Project(name="p", elements=[{"id": "ground", "type": "ground"}]), path)
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        click = lambda x, y: app._tool_click(NS(ray_origin=(x, y, 10.0), ray_direction=(0.0, 0.0, -1.0)))  # noqa: E731
        app.start_tool("polygon", "polygon_belt")
        for x, y in ((1, 1), (2, 2), (1, 3)):
            click(x, y)
        click(1.01, 1.01)  # the first corner again: closed, a preview
        assert app.tool["pending"]["src"] and app.project.elements[-1].type == "ground"
        app.finish_tool()
        e = app.project.elements[-1]
        assert e.kind == "polygon_belt" and e.pose.pos[:2] == pytest.approx((1.0, 1.0))
        assert e.pose.rpy_deg[2] == pytest.approx(45.0)  # the first edge carries
        assert e.params["outline"].split()[1] == "1.4142,0.0000"
        assert app.scene is not None and app.error is None  # the built-in backend built the slab (and its collision)
        assert app._on_conveyor([1.3, 2.0])["id"] == e.id
        assert app._snap((2.02, 1.98, 10), (0, 0, -1))["snap"].startswith("end of")  # its corners snap
    finally:
        app.close()


def test_sketch_tools_typed_points(tmp_path):
    """The Layout tab's sketch: typed points (x,y · @dx,dy · length<angle · a radius), rectangle, circle, arc,
    snapping to intersections and centres, trim, extend, erase; snaps switched off fall back to free points."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    path = tmp_path / "project.yaml"
    save_project(Project(name="s", elements=[{"id": "ground", "type": "ground"}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        sk = lambda: next(e for e in app.project.elements if e.type == "layout")  # noqa: E731
        app.start_tool("line")
        for text in ("0,0", "@4,0", "2<90"):  # a chain: (0,0) -> (4,0) -> (4,2)
            app.tool_input(text)
        assert sk().lines == [(0, 0, 4, 0), (4, 0, pytest.approx(4), pytest.approx(2))]
        app.finish_tool()
        app.start_tool("rect")
        app.tool_input("1,-1")
        app.tool_input("2,1")
        assert len(sk().lines) == 6
        app.start_tool("circle")
        app.tool_input("6,0")
        app.tool_input("1")  # a radius
        assert sk().arcs == [(6, 0, 1, 0, 0)]
        app.start_tool("arc")
        for text in ("0,3", "1,3", "0,4"):  # centre, start, end: a quarter, counter-clockwise
            app.tool_input(text)
        assert sk().arcs[1] == (0, 3, 1, 0, 90)
        assert app._snap_point([1.02, 0.01], 0.1)["snap"] == "intersection"  # the rectangle's side crosses the line
        assert app._snap_point([6.02, 0.02], 0.1)["snap"] == "center"
        app.start_tool("trim")  # the line between the rectangle's sides: cut away
        app._tool_point(app._snap_point([1.5, 0.0], 0.05))
        assert not any(abs(y0) < 1e-9 and abs(y1) < 1e-9 and min(x0, x1) < 1.5 < max(x0, x1) for x0, y0, x1, y1 in sk().lines)
        app.start_tool("extend")  # the vertical (4,0)-(4,2) up to ... nothing ahead: says so
        app._tool_point(app._snap_point([4.0, 1.95], 0.05))
        assert "nothing" in app.tool["note"]
        n = len(sk().arcs)
        app.start_tool("erase")
        app._tool_point(app._snap_point([7.0, 0.0], 0.05))
        assert len(sk().arcs) == n - 1
        app.set_snaps(snaps=[], grid=0.5)
        assert app._snap_point([0.33, 0.27], 0.05) == {"raw": [0.33, 0.27], "radius": 0.05, "point": [0.33, 0.27], "snap": "free"}
        app.set_snaps(snaps=["grid"])
        assert app._snap_point([0.33, 0.27], 0.05)["point"] == [0.5, 0.5]
        with pytest.raises(ValueError):
            app.tool_input("nonsense")
        app.set_view("top")  # no browser: nothing to move, no error
        app.stop_tool()
    finally:
        app.close()


def test_frames_trimmed_where_conveyors_meet():
    from studio.project import Project, worker_payload

    p = Project.model_validate({"name": "t", "elements": [
        {"id": "main", "type": "generator", "kind": "belt", "params": {"length": 4.0, "width": 0.5}, "pose": {"pos": [0, 0, 0]}},
        {"id": "side", "type": "generator", "kind": "belt", "params": {"length": 1.5, "width": 0.5},
         "pose": {"pos": [0.8, 1.4, 0], "rpy_deg": [0, 0, -60]}}]})
    els = {e["id"]: e for e in worker_payload(p, ROOT)["elements"]}
    main = [q for q in expand(els["main"]) if q["name"].split("/")[1].startswith("frame") and q["pos"][1] > 0.2
            and q["pos"][2] > 0.6]
    assert len(main) == 2  # the left frame, cut where the side belt lies over it
    side = [q for q in expand(els["side"]) if q["name"].split("/")[1].startswith("frame") and q["pos"][2] > 0.6]
    assert sum(q["size"][0] for q in side) < 2 * 1.5 - 0.3  # the side belt's frames stop at the main belt


def test_sketch_manager_and_placing_from_sketch(tmp_path):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project
    from studio.workers.shapes import parse_outline

    path = tmp_path / "project.yaml"
    save_project(Project(name="m", elements=[{"id": "ground", "type": "ground"}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        el = lambda eid: next(e for e in app.project.elements if e.id == eid)  # noqa: E731
        app.start_tool("rect")
        app.tool_input("0,0")
        app.tool_input("2,1")  # four lines: (0,0)-(2,0), (2,0)-(2,1), (2,1)-(0,1), (0,1)-(0,0)
        app.start_tool("arc")
        for text in ("5,0", "6,0", "5,1"):
            app.tool_input(text)
        app.sketch_action({"new": True})  # a second sketch, now the active one
        second = app._sketch().id
        assert second != "sketch" and app._sketch().lines == []
        app.start_tool("line")
        app.tool_input("0,3")
        app.tool_input("4,3")
        assert len(el(second).lines) == 1 and len(el("sketch").lines) == 4  # drawn into the active one
        app.start_tool("select")
        app._tool_point(app._snap_point([1.0, 0.02], 0.05))
        assert app.sketch_sel == {"sketch": "sketch", "kind": "line", "index": 0} and app._sketch().id == "sketch"
        app.set_view("focus")  # frames the selected line (no browser here: no error)
        # placing from the sketch: along a line, along an arc, a polygon belt filling the rectangle
        app.start_tool("along", "belt")
        n = len(app.project.elements)
        app._tool_point(app._snap_point([2.0, 3.02], 0.05))  # a preview first: nothing added yet
        pend = app.tool["pending"]
        assert len(app.project.elements) == n and pend["adds"][0]["params"]["length"] == pytest.approx(4.0)
        assert pend["src"] == [pytest.approx([0, 3, 4, 3])]  # the sketch line it follows
        app.set_reverse(True)  # R: the preview turns round
        assert app.tool["pending"]["adds"][0]["xy"] == pytest.approx([4, 3])
        app.set_reverse(False)
        assert app.cancel_tool() and app.tool.get("pending") is None  # Esc drops it
        app._tool_point(app._snap_point([2.0, 3.02], 0.05))
        app._tool_point(app._snap_point([2.5, 2.99], 0.05))  # the same line again: created
        assert len(app.project.elements) == n + 1 and app.tool.get("pending") is None
        b = app.project.elements[-1]
        assert b.kind == "belt" and b.pose.pos[:2] == pytest.approx((0, 3)) and b.params["length"] == pytest.approx(4.0)
        app.start_tool("along", "curved_belt", reverse=True)
        app._tool_point(app._snap_point([5.0 + 0.7071, 0.7071], 0.05))
        app.finish_tool()  # Enter: create the preview
        c = app.project.elements[-1]
        assert c.kind == "curved_belt" and c.params["radius"] == pytest.approx(1.0)
        assert (c.params["start_deg"], c.params["end_deg"]) == (pytest.approx(90.0), pytest.approx(0.0))  # reversed
        app.start_tool("shape", "polygon_belt")
        app._tool_point(app._snap_point([2.0, 0.5], 0.05))  # the right edge (2,0)-(2,1): the belt carries +y
        app.finish_tool()  # Enter: create the preview
        pb = app.project.elements[-1]
        assert pb.kind == "polygon_belt" and pb.pose.rpy_deg[2] == pytest.approx(90.0)
        corners = parse_outline(pb.params["outline"])
        assert len(corners) == 4 and corners[1] == pytest.approx((1.0, 0.0))
        app.start_tool("shape", "polygon_belt", reverse=True)
        app._tool_point(app._snap_point([2.0, 0.5], 0.05))
        app.finish_tool()  # Enter: create the preview
        assert app.project.elements[-1].pose.rpy_deg[2] == pytest.approx(-90.0)
        app.start_tool("shape", "polygon_belt")
        n = len(app.project.elements)
        app._tool_point(app._snap_point([2.0, 3.0], 0.05))  # a lone line: no closed shape, nothing added
        assert len(app.project.elements) == n
        app.stop_tool()
    finally:
        app.close()


def test_toasts_reach_the_panel(tmp_path):
    """emit's event type is positional-only: a toast's kind (info, error) goes to the panel, not into the signature."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, Project(name="t"), None, port=_free_port(), verbose=False)
    q = app.subscribe()
    app.emit("toast", kind="error", text="boom")
    assert q.get_nowait() == {"type": "toast", "kind": "error", "text": "boom"}


def test_polygon_rails_stand_above_the_belt():
    parts = expand({"id": "m", "type": "generator", "kind": "polygon_belt", "pose": {"pos": [0, 0, 0]},
                    "params": {"outline": "0,-0.25 0.873,0.25 0,0.25", "frame_edges": "1", "height": 0.8, "frame": 0.1}})
    rail = next(q for q in parts if "frame" in q["name"])
    top, bottom = rail["pos"][2] + rail["size"][2] / 2, rail["pos"][2] - rail["size"][2] / 2
    assert top == pytest.approx(0.9) and bottom == pytest.approx(0.8 - 0.05)  # up from under the slab to 0.1 above


def test_tracking_pick_move_height_and_relations(tmp_path):
    """Designer: align and polar snaps, picking a sketch point, moving an element by a click, a new conveyor taking the
    height of the one it starts on, and how the equipment hangs together (the explorer's Structure)."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    path = tmp_path / "project.yaml"
    save_project(Project(name="d", elements=[
        {"id": "ground", "type": "ground"},
        {"id": "a", "type": "generator", "kind": "belt", "pose": {"pos": [0, 0, 0]}, "params": {"length": 2.0, "height": 0.9}},
        {"id": "b", "type": "generator", "kind": "belt", "pose": {"pos": [2, 0, 0]}, "params": {"length": 2.0}},
        {"id": "eye", "type": "generator", "kind": "ir_sensor", "pose": {"pos": [1, 0, 0]}},
        {"id": "bin", "type": "generator", "kind": "chute", "pose": {"pos": [4.05, 0, 0]}}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        rel = app.relations()
        assert rel["a"]["feeds"] == ["b"] and rel["b"]["fed_by"] == ["a"] and rel["b"]["feeds"] == ["bin"]
        assert rel["eye"]["on"] == ["a"] and rel["a"]["carries"] == ["eye"]
        assert app.state()["relations"]["a"]["feeds"] == ["b"]
        # tracking: off unless asked (scripts keep the plain snaps), then x lined up with a belt end, and polar 45°
        app.start_tool("line")
        app.tool_input("6,0")
        assert app._snap_point([4.02, 1.3], 0.1)["snap"] == "grid"
        app.set_snaps(snaps=list(app.SNAPS))
        hit = app._snap_point([4.02, 1.3], 0.1)
        assert hit["snap"] == "aligned x" and hit["point"] == pytest.approx([4.0, 1.3]) and hit["track"][0][0] == [4.0, 0.0]
        hit = app._snap_point([7.03, 1.0], 0.1)
        assert hit["snap"].startswith("polar 45") and hit["point"][0] - 6 == pytest.approx(hit["point"][1])
        app.tool_input("8,0")
        # pick: a line's end moved to a clicked point, then Select again with it selected
        sk = app._sketch().id
        app.start_tool("pick", target={"sketch": sk, "kind": "line", "index": 0, "which": 1})
        app._tool_point({"point": [6.0, 2.0], "snap": "typed", "raw": [6.0, 2.0], "radius": 0.05})
        assert app._sketch().lines[0] == pytest.approx((6.0, 0.0, 6.0, 2.0))
        assert app.tool["mode"] == "select" and app.sketch_sel == {"sketch": sk, "kind": "line", "index": 0}
        # move: the element to the click, its height and turn kept; the tool ends
        app.start_tool("move", target={"element": "eye"})
        app._tool_point({"point": [3.0, 0.0], "snap": "typed", "raw": [3.0, 0.0], "radius": 0.05})
        eye = next(e for e in app.project.elements if e.id == "eye")
        assert eye.pose.pos == pytest.approx([3.0, 0.0, 0.0]) and app.tool is None
        assert app.relations()["eye"]["on"] == ["b"]
        # a conveyor drawn from the raised belt takes its height; one on the floor elsewhere keeps the default
        app.start_tool("conveyor", "roller")
        app.tool_input("0.5,0")
        app.tool_input("0.5,-3")
        app.finish_tool()
        assert app.project.elements[-1].params["height"] == pytest.approx(0.9)
        app.tool_input("3,-3")  # chained on: level with the one before
        app.finish_tool()
        assert app.project.elements[-1].params["height"] == pytest.approx(0.9)
        app.start_tool("conveyor", "belt")
        app.tool_input("5,5")
        app.tool_input("7,5")
        app.finish_tool()
        assert "height" not in app.project.elements[-1].params
        with pytest.raises(ValueError):
            app.start_tool("move", target={"element": "nope"})
        app.stop_tool()
        assert app.error is None
    finally:
        app.close()


def test_controllers_list_hold_without_rebuild_and_sketch_keys(tmp_path):
    """No controller by default; old files' `controller:` becomes that file; changing the hold's gains or switching it
    off is no rebuild; the controller menu (like the IK solvers') lists the joint hold only with a robot, the
    project's step(io) files (not its helpers) and the examples. In the sketch: Esc drops the piece in progress,
    Close (C) closes a line chain; the snap marks."""
    from studio.app import StudioApp, _snap_glyph
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    old = Project.model_validate({"name": "o", "controller": "line.py"})
    assert [c.use for c in old.controllers] == ["line.py"] and "controller" not in old.model_dump()
    assert Project(name="n").controllers == [] and Project(name="n").hold() is None
    path = tmp_path / "project.yaml"
    save_project(Project(name="k", elements=[{"id": "ground", "type": "ground"}]), path)
    (tmp_path / "line.py").write_text('"""A line."""\ndef step(io):\n    pass\n')
    (tmp_path / "helper.py").write_text("X = 1\n")
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        avail = app.controllers_available()
        kinds = {c["use"]: (c["kind"], c["error"]) for c in avail["controllers"]}
        assert kinds["joint_hold"] == ("builtin", "needs a robot: it drives robot joints") and "helper.py" not in kinds
        assert kinds["line.py"] == ("project", None)
        assert avail["in_use"] == [] and not app.sim["hold"]  # nothing by default: limp
        assert next(c for c in avail["controllers"] if c["use"] == "line.py")["description"] == "A line."
        import studio.controller_plugins as cp
        import studio.project as pj

        generic = tmp_path / "generic"
        generic.mkdir()
        (generic / "counter.py").write_text('NAME = "Counter"\ndef step(io):\n    pass\n')
        old_dirs = cp.EXAMPLES_DIR, pj.CONTROLLER_EXAMPLES
        cp.EXAMPLES_DIR = pj.CONTROLLER_EXAMPLES = generic
        try:  # a generic controller that ships with the studio: listed as studio:NAME, copied into the project
            found = {c["use"]: c for c in app.controllers_available()["controllers"]}
            assert found["studio:counter.py"]["kind"] == "example" and found["studio:counter.py"]["name"] == "Counter"
            app.new_controller("studio:counter.py")
        finally:
            cp.EXAMPLES_DIR, pj.CONTROLLER_EXAMPLES = old_dirs
        assert (tmp_path / "counter.py").is_file() and [c.use for c in app.project.controllers] == ["counter.py"]
        app.edit({"action": "project", "changes": {"controllers": [{"use": "joint_hold"}]}})
        scene = app.scene
        app.edit({"action": "project", "changes": {"controllers": [{"use": "joint_hold", "params": {"kp": 50}}]}})
        assert app.scene is scene and app.sim["kp"] == 50 and app.sim["hold"]  # the same scene: no rebuild
        app.edit({"action": "project", "changes": {"controllers": [{"use": "joint_hold", "enabled": False}]}})
        assert app.scene is scene and not app.sim["hold"]
        app.undo()
        assert app.sim["hold"] and app.sim["kp"] == 50
        app.edit({"action": "project", "changes": {"controllers": [{"use": "joint_hold"}, {"use": "line.py"}]}})
        assert app.scene is not scene  # a file added: rebuilt
        # sketch keys: a triangle closed with C; Esc drops a started chain, then reports nothing left to drop
        app.start_tool("line")
        for pt in ("0,0", "2,0", "1,1.5"):
            app.tool_input(pt)
        app.finish_tool(close=True)
        lines = app._sketch().lines
        assert len(lines) == 3 and lines[-1] == pytest.approx((1.0, 1.5, 0.0, 0.0)) and app.tool["points"] == []
        app.tool_input("5,5")
        assert app.cancel_tool() and app.tool["points"] == [] and not app.cancel_tool()
        assert app._snap_point([0.01, 0.01], 0.1)["snap"] == "endpoint"  # an end, not the crossing there
        assert len(_snap_glyph("endpoint", 0, 0, 0.1)) == 4 and len(_snap_glyph("intersection", 0, 0, 0.1)) == 2
        assert _snap_glyph("grid", 0, 0, 0.1) is None
        app.stop_tool()
    finally:
        app.close()


def test_hover_calibrated_by_clicks():
    """The hover's screen-to-ray mapping is fitted to viser's clicks: with a field of view the server has wrong (as a
    zoomed view would give) and the panel's positions as they are, two clicks bring the hover onto the true rays."""
    import numpy as np

    from studio.app import StudioApp

    app = StudioApp.__new__(StudioApp)  # only the fitting, no server
    cam = NS(fov=np.radians(75.0), aspect=1.5)
    size = (1500, 1000, 1)
    true_t = np.tan(np.radians(50.0) / 2)  # what the browser really shows
    truth = lambda u, v: ((2 * u - 1) * true_t * 1.5, (2 * v - 1) * true_t)  # noqa: E731
    ax, ay = app._hover_axes(0.9, 0.2, size, cam)
    assert abs(ax - truth(0.9, 0.2)[0]) > 0.1  # the plain model: off
    app._calib_pairs = [(u, v, *truth(u, v), size) for u, v in ((0.2, 0.8), (0.85, 0.3))]
    assert app._hover_axes(0.9, 0.2, size, cam) == pytest.approx(truth(0.9, 0.2), abs=1e-9)
    app._calib_pairs = app._calib_pairs[:1]  # one click: the slope stays the model's, the offset fits
    assert app._hover_axes(0.2, 0.8, size, cam) == pytest.approx(truth(0.2, 0.8), abs=1e-9)
    assert app._hover_axes(0.5, 0.5, (800, 600, 1), cam) == pytest.approx((0.0, 0.0))  # another canvas: the model


def test_rect_directions_walls_from_sketch_and_drawing_import(tmp_path):
    """Rect at an angle and the 3-point rect; walls on sketch lines and arcs (curved walls), one undo step, also on a
    whole sketch (an old whole-sketch wall setting goes); the import dialog lists DXF files and an import from
    outside the project copies the drawing in."""
    import shutil

    from studio.app import StudioApp, _rect_corners
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    c = _rect_corners("rect", [(0, 0), (0.0, 2.0)], 45.0)  # sides at 45°: opposite corners (0,0), (0,2)
    assert c[1] == pytest.approx([1.0, 1.0]) and c[3] == pytest.approx([-1.0, 1.0])
    assert _rect_corners("rect", [(0, 0), (1.0, 1.0)], 45.0) is None  # on one side's line: no rectangle
    c3 = _rect_corners("rect3", [(0, 0), (2, 2), (0, 1)])
    assert c3[1] == pytest.approx([2, 2]) and np_side(c3[1], c3[2]) == pytest.approx(0.5 ** 0.5)
    assert _rect_corners("rect3", [(0, 0), (2, 0), (3, 0)]) is None  # no width
    path = tmp_path / "proj" / "project.yaml"
    path.parent.mkdir()
    save_project(Project(name="w", elements=[{"id": "ground", "type": "ground"}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        app.start_tool("rect3")
        for t in ("0,0", "2,0", "1"):  # the width typed: 1 m to the left of the first side
            app.tool_input(t)
        sk = app._sketch()
        assert len(sk.lines) == 4 and sk.lines[1] == pytest.approx((2, 0, 2, 1))
        app.start_tool("arc")
        for t in ("5,0", "6,0", "5,1"):
            app.tool_input(t)
        app.stop_tool()
        app.edit({"action": "update", "id": sk.id, "changes": {"walls": {"SKETCH": 2.0}}})  # the old way
        undo = len(app.undo_stack)
        n = app.walls_from_sketch(sk.id, [{"kind": "line", "index": 0}, {"kind": "arc", "index": 0}], height=1.5)
        walls = [e for e in app.project.elements if e.type == "generator"]
        assert n == 2 and [w.kind for w in walls] == ["wall", "curved_wall"] and len(app.undo_stack) == undo + 1
        assert walls[0].params["length"] == pytest.approx(2.0) and walls[1].params["radius"] == pytest.approx(1.0)
        assert app._sketch().walls == {} and app.error is None  # the whole-sketch walls went
        app.undo()
        assert not [e for e in app.project.elements if e.type == "generator"]  # one step back: both gone
        assert app.walls_from_sketch(sk.id) == 5  # all of it: 4 lines and the arc
        # the import dialog: a DXF beside the project, copied in
        src = ROOT / "examples" / "factory_layout" / "plan.dxf"
        (tmp_path / "plans").mkdir()
        shutil.copy(src, tmp_path / "plans" / "hall.dxf")
        listing = app.browse(str(tmp_path / "plans"))
        assert [f["name"] for f in listing["files"]] == ["hall.dxf"] and not listing["in_project"]
        assert "proj" in app.browse(str(tmp_path))["dirs"]
        rel = app.import_drawing(str(tmp_path / "plans" / "hall.dxf"))
        assert rel == "drawings/hall.dxf" and (path.parent / rel).is_file()
        assert app.project.elements[-1].type == "layout" and app.project.elements[-1].file == rel and app.error is None
    finally:
        app.close()


def np_side(a, b):
    import numpy as np

    return float(np.hypot(b[0] - a[0], b[1] - a[1]))


def test_paste_where_clicked_and_upload_a_drawing(tmp_path):
    """Paste: a preview of the copy where you click (R turns it a quarter), Create makes it (one undo step) and the
    tool stays for more; an uploaded drawing goes into drawings/ and becomes a layout."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    path = tmp_path / "project.yaml"
    save_project(Project(name="c", elements=[{"id": "ground", "type": "ground"},
                                             {"id": "b", "type": "generator", "kind": "belt", "pose": {"pos": [0, 0, 0]},
                                              "params": {"length": 2.0, "height": 0.9}}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        with pytest.raises(ValueError):
            app.start_tool("paste", target={"element": "nope"})
        app.start_tool("paste", target={"element": "b"})
        n, undo = len(app.project.elements), len(app.undo_stack)
        app.tool_input("3,4")
        assert app.tool["pending"]["paste"] == {"element": "b", "xy": [3.0, 4.0], "turn": 0.0}
        assert len(app.project.elements) == n  # a preview only
        app.set_reverse(True)  # R: a quarter turn
        app.finish_tool()  # Create
        c = app.project.elements[-1]
        assert c.id != "b" and c.kind == "belt" and c.params == {"length": 2.0, "height": 0.9}
        assert c.pose.pos == pytest.approx([3.0, 4.0, 0.0]) and c.pose.rpy_deg[2] == pytest.approx(90.0)
        assert len(app.undo_stack) == undo + 1 and app.tool["mode"] == "paste"  # one step; ready for another
        app.tool_input("6,4")
        app.finish_tool()
        assert len(app.project.elements) == n + 2 and app.project.elements[-1].pose.rpy_deg[2] == pytest.approx(90.0)
        assert app._element_outline("b")[0].shape == (4, 2)
        app.stop_tool()
        data = (ROOT / "examples" / "factory_layout" / "plan.dxf").read_bytes()
        rel = app.upload_drawing("hall.dxf", data)
        assert rel == "drawings/hall.dxf" and (tmp_path / rel).read_bytes() == data
        assert app.upload_drawing("hall.dxf", data) == rel  # the same file again: the same name
        assert app.upload_drawing("hall.dxf", data + b"\n") == "drawings/hall_1.dxf"  # a different one
        with pytest.raises(ValueError):
            app.upload_drawing("notes.txt", b"x")
        assert app.error is None
    finally:
        app.close()


def test_drawing_crop_and_placement(tmp_path):
    """A drawing cropped to a rectangle: pieces clipped at its edges, blocks outside left out, its lower-left corner
    the layout's origin; the dialog's preview is the whole drawing; walls only from what is kept."""
    import shutil

    import numpy as np

    from studio.app import StudioApp
    from studio.cad import dxf
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import Project, load_project, save_project

    d = dxf.Drawing("x", np.array([[[0, 0], [10, 0]], [[0, 0], [0, 10]], [[20, 20], [30, 30]]], np.float32),
                    np.zeros(3, np.int32), ["A"], {"A": (0, 0, 0)}, 1.0, "m", (0.0, 0.0), (30.0, 30.0),
                    [{"block": "B", "layer": "A", "pos": [5.0, 5.0], "rot_deg": 0.0},
                     {"block": "B", "layer": "A", "pos": [25.0, 25.0], "rot_deg": 0.0}])
    c = dxf.crop(d, [2, -1, 8, 6])
    assert c.segments.tolist() == [[[0.0, 1.0], [6.0, 1.0]]]  # x 2..8 of the first, shifted by the corner (2, -1)
    assert [i["pos"] for i in c.inserts] == [[3.0, 6.0]]  # (5, 5) less the corner; (25, 25) is outside
    assert c.size == (6.0, 7.0) and dxf.crop(d, [2, -1, 8, 6], rebase=False).inserts[0]["pos"] == [5.0, 5.0]
    with pytest.raises(ValueError):
        dxf.crop(d, [1, 1, 1, 5])
    path = tmp_path / "project.yaml"
    shutil.copy(ROOT / "examples" / "factory_layout" / "plan.dxf", tmp_path / "plan.dxf")
    save_project(Project(name="c", elements=[{"id": "ground", "type": "ground"},
                                             {"id": "plan", "type": "layout", "file": "plan.dxf", "walls": {"WALLS": 2.0}}]), path)
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        whole = app._layouts["plan"]
        prev = app.layout_preview("plan")
        assert prev["crop"] is None and prev["count"] == len(whole.segments) and prev["bounds"][2] > 10
        walls_before = app.scene["elements"]["plan"]["bodies"]
        app.edit({"action": "update", "id": "plan", "changes": {"crop": [0, 0, 8, 6], "pose": {"pos": [1, 2, 0], "rpy_deg": [0, 0, 90]}}})
        cut = app._layouts["plan"]
        assert len(cut.segments) < len(whole.segments) and cut.size == (8.0, 6.0)
        assert cut.segments.min() >= -1e-4 and cut.segments[:, :, 0].max() <= 8 + 1e-4 and cut.segments[:, :, 1].max() <= 6 + 1e-4
        assert len(app.scene["elements"]["plan"]["bodies"]) <= len(walls_before)  # walls from the kept part only
        assert app.layout_preview("plan")["count"] == len(whole.segments)  # the dialog still shows all of it
        assert app.layout_preview("plan")["crop"] == [0, 0, 8, 6]
        app.edit({"action": "update", "id": "plan", "changes": {"crop": None}})  # the whole drawing again
        assert len(app._layouts["plan"].segments) == len(whole.segments) and app.error is None
    finally:
        app.close()
