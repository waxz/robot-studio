"""Write examples/factory_layout/plan.dxf: a small factory hall drawn the way plant layouts are (millimetres, layers,
blocks), for the layout example. Run from the repository root:  python tools/make_example_layout.py

    24 x 14 m hall, double-line walls with a 4 m door (and its swing), two columns (block COL400),
    two conveyors (outlines, 800 mm wide), a fenced robot cell around both with two robot bases (block ROBOT_BASE,
    rotated to face their conveyor; the dashed circle is a 900 mm reach), a pallet place, texts and dimensions.
"""

from pathlib import Path

import ezdxf
from ezdxf import units

OUT = Path(__file__).resolve().parents[1] / "examples" / "factory_layout" / "plan.dxf"

doc = ezdxf.new("R2018", setup=True)
doc.units = units.MM
for name, color in [("WALL", 7), ("COLUMN", 8), ("DOOR", 2), ("CONVEYOR", 5), ("FENCE", 1), ("ROBOT", 3),
                    ("PALLET", 6), ("TEXT", 7), ("DIM", 4)]:
    doc.layers.add(name, color=color)

col = doc.blocks.new("COL400")
col.add_lwpolyline([(-200, -200), (200, -200), (200, 200), (-200, 200)], close=True)
col.add_line((-200, -200), (200, 200))
col.add_line((-200, 200), (200, -200))
base = doc.blocks.new("ROBOT_BASE")  # x is the robot's front
base.add_lwpolyline([(-300, -300), (300, -300), (300, 300), (-300, 300)], close=True)
base.add_line((0, 0), (450, 0))  # the front
base.add_circle((0, 0), 900, dxfattribs={"linetype": "DASHED"})

msp = doc.modelspace()
W, H, T = 24000, 14000, 300
# walls: outer and inner lines, a 4 m door in the bottom wall at x 10..14 m
for o in (0, T):
    msp.add_lwpolyline([(10000, o), (o, o), (o, H - o), (W - o, H - o), (W - o, o), (14000, o)], dxfattribs={"layer": "WALL"})
msp.add_line((10000, 0), (10000, T), dxfattribs={"layer": "WALL"})
msp.add_line((14000, 0), (14000, T), dxfattribs={"layer": "WALL"})
msp.add_arc((14000, T), 4000, 90, 180, dxfattribs={"layer": "DOOR"})
msp.add_line((14000, T), (14000, T + 4000), dxfattribs={"layer": "DOOR"})
for x in (4000, 20000):
    msp.add_blockref("COL400", (x, 7000), dxfattribs={"layer": "COLUMN"})
# conveyors: 800 mm wide, x 1.5 .. 22 m, at y 3.5 m and 10.5 m
for y in (3500, 10500):
    msp.add_lwpolyline([(1500, y - 400), (22000, y - 400), (22000, y + 400), (1500, y + 400)], close=True,
                       dxfattribs={"layer": "CONVEYOR"})
    msp.add_line((1500, y), (22000, y), dxfattribs={"layer": "CONVEYOR", "linetype": "CENTER"})
# the robot cell: a fence around both robots, open where the conveyors pass
F = dict(layer="FENCE")
msp.add_lwpolyline([(8000, 2800), (8000, 2300), (16000, 2300), (16000, 2800)], dxfattribs=F)
msp.add_lwpolyline([(8000, 4200), (8000, 9800)], dxfattribs=F)
msp.add_lwpolyline([(16000, 4200), (16000, 9800)], dxfattribs=F)
msp.add_lwpolyline([(8000, 11200), (8000, 11700), (16000, 11700), (16000, 11200)], dxfattribs=F)
msp.add_blockref("ROBOT_BASE", (10000, 4300), dxfattribs={"layer": "ROBOT", "rotation": 270})  # faces conveyor 1
msp.add_blockref("ROBOT_BASE", (14000, 9700), dxfattribs={"layer": "ROBOT", "rotation": 90})   # faces conveyor 2
# a pallet place
msp.add_lwpolyline([(18500, 5200), (19700, 5200), (19700, 6000), (18500, 6000)], close=True, dxfattribs={"layer": "PALLET"})
for text, x, y in [("CONVEYOR 1", 2000, 2600), ("CONVEYOR 2", 2000, 11300), ("ROBOT CELL", 8300, 6800),
                   ("PALLET", 18500, 6200), ("DOOR", 11000, 600)]:
    msp.add_text(text, dxfattribs={"layer": "TEXT", "height": 300}).set_placement((x, y))
msp.add_linear_dim(base=(0, -1200), p1=(0, 0), p2=(W, 0), dimstyle="EZDXF", dxfattribs={"layer": "DIM"}).render()
msp.add_linear_dim(base=(-1200, 0), p1=(0, 0), p2=(0, H), angle=90, dimstyle="EZDXF", dxfattribs={"layer": "DIM"}).render()
OUT.parent.mkdir(parents=True, exist_ok=True)
doc.saveas(OUT)
print(OUT)
