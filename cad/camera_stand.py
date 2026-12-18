"""Elf-101 camera stand: a printable overhead stand for the RDK X5 camera module,
with a cradle for the RDK X5 board on the boom (the camera ribbon is short).

    pip install manifold3d trimesh numpy
    python cad/camera_stand.py              # writes cad/camera_stand/*.stl
    python cad/camera_stand.py --segments 3 # a taller stand (prints one more segment)

Parts (all print WITHOUT supports in the orientation the STL is saved in):
  base.stl          x1  170 mm square foot with an upward peg; the long side goes under the boom
  pole_segment.stl  x2  22 mm square tube, socket at the bottom, peg on top (225 mm tall;
                        printers under 230 mm tall: --segment-length 180, camera ~40 cm)
  elbow.stl         x1  turns the pole into the horizontal boom (two sockets)
  boom.stl          x1  the boom; the camera screws to its underside at the far end
  board_plate.stl   x1  flat plate for the RDK X5; sits on top of the elbow and boom

Print: PLA or PETG, 3 walls, 20 % infill, 0.2 mm layers, brim on the pole
segments and the boom (they print standing up).

Joints: every peg (15.6 mm square) slides into a 16 mm square socket, 25 mm deep:
base peg -> segment -> segment -> elbow, and the boom's peg -> the elbow's side socket.
Square pegs stop the camera from turning. Each joint has a 3.3 mm cross hole for
an optional M3 x 25 screw (or a nail) if a joint feels loose; a wrap of tape
also works. Pole segments and the boom print standing up (peg on top): use a brim.

Camera: holes 21 mm (along the boom) x 13 mm (across), 1.7 mm pilot holes for
M2 self-tapping screws (M2 x 6-8), on 3 mm standoffs so parts on the back of the
camera board clear the boom. The lens points straight down.

With 2 segments the boom's underside sits about 42 cm above the table and the
camera is about 17 cm out from the pole: stand the foot beside the tray, at the
front corner away from the arm, so the camera hangs over the tray's centre.
"""
import argparse
import os

import numpy as np
from manifold3d import Manifold

T = 22.0        # tube outer size
WALL = 3.0
INNER = T - 2 * WALL          # 16 mm socket
CLR = 0.2                     # clearance per side
PEG = INNER - 2 * CLR         # 15.6 mm peg
PEG_L = 25.0
PIN_D = 3.3
SEG_L = 200.0                 # tube length of one pole segment (plus a 25 mm peg)
BOOM_L = 160.0
CAM_DX, CAM_DY = 21.0, 13.0   # camera hole spacing
PILOT_D = 1.7
STANDOFF_H = 3.0


def box(x0, y0, z0, x1, y1, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(d, z0, z1, x=0.0, y=0.0, n=32):
    return Manifold.cylinder(z1 - z0, d / 2, d / 2, n).translate([x, y, z0])


def cyl_x(d, x0, x1, y=0.0, z=0.0, n=32):
    return Manifold.cylinder(x1 - x0, d / 2, d / 2, n).rotate([0, 90, 0]).translate([x0, y, z])


def cyl_y(d, y0, y1, x=0.0, z=0.0, n=32):
    return Manifold.cylinder(y1 - y0, d / 2, d / 2, n).rotate([-90, 0, 0]).translate([x, y0, z])


def peg_z(z0, up=True):
    """Square peg along z starting at z0, with a 1 mm lead-in at the tip."""
    h = PEG / 2
    if up:
        main = box(-h, -h, z0, h, h, z0 + PEG_L - 1)
        tip = Manifold.batch_hull([box(-h, -h, z0 + PEG_L - 1.01, h, h, z0 + PEG_L - 1),
                                   box(-h + 1, -h + 1, z0 + PEG_L - 0.01, h - 1, h - 1, z0 + PEG_L)])
    else:
        main = box(-h, -h, z0 - PEG_L + 1, h, h, z0)
        tip = Manifold.batch_hull([box(-h, -h, z0 - PEG_L + 1, h, h, z0 - PEG_L + 1.01),
                                   box(-h + 1, -h + 1, z0 - PEG_L, h - 1, h - 1, z0 - PEG_L + 0.01)])
    return main + tip


# ----------------------------------------------------------------------------- parts
BASE_SHIFT = 30.0   # the foot reaches further out under the boom, so the stand can't tip


def base():
    s = 170.0
    r = 12.0
    corners = [Manifold.cylinder(5, r, r, 48).translate([x + BASE_SHIFT, y, 0])
               for x in (-s / 2 + r, s / 2 - r) for y in (-s / 2 + r, s / 2 - r)]
    plate = Manifold.batch_hull(corners)
    boss = box(-17, -17, 0, 17, 17, 15)
    ribs = Manifold()
    for ang in (0, 90, 180, 270):
        rib = Manifold.batch_hull([box(15, -2, 0, 16, 2, 15), box(15, -2, 0, 45, 2, 5)]).rotate([0, 0, ang])
        ribs = ribs + rib
    part = plate + boss + ribs + peg_z(15)
    part = part - cyl_x(PIN_D, -10, 10, 0, 15 + PEG_L / 2)
    for x in (BASE_SHIFT - s / 2 + 14, BASE_SHIFT + s / 2 - 14):
        for y in (-s / 2 + 14, s / 2 - 14):
            part = part - cyl_z(4.5, -1, 6, x, y)          # screw it down or add rubber feet
    return part


def pole_segment():
    h = T / 2
    tube = box(-h, -h, 0, h, h, SEG_L)
    tube = tube - box(-INNER / 2, -INNER / 2, -1, INNER / 2, INNER / 2, SEG_L - 12)   # socket + hollow
    part = tube + peg_z(SEG_L)
    part = part - cyl_x(PIN_D, -h - 1, h + 1, 0, PEG_L / 2)                 # socket cross hole
    part = part - cyl_x(PIN_D, -10, 10, 0, SEG_L + PEG_L / 2)                # peg cross hole
    return part


def elbow():
    """Two sockets: one facing down (onto the top pole segment's peg) and one facing
    sideways (for the boom's peg). Prints as saved, down-socket on the bed."""
    h = T / 2
    zc = PEG_L + 3 + h                       # height of the boom socket's centre
    body = box(-h, -h, 0, 30, h, zc + h)
    body = body - box(-INNER / 2, -INNER / 2, -1, INNER / 2, INNER / 2, PEG_L + 1)        # pole socket
    body = body - box(30 - PEG_L - 1, -INNER / 2, zc - INNER / 2, 31, INNER / 2, zc + INNER / 2)  # boom socket
    body = body - cyl_x(PIN_D, -h - 1, h + 1, 0, PEG_L / 2)
    body = body - cyl_y(PIN_D, -h - 1, h + 1, 30 - PEG_L / 2, zc)
    return body


def boom():
    """Printed standing on its camera end, peg on top. In use it lies horizontal:
    local z is the boom's length, local -x face is its underside."""
    h = T / 2
    tube = box(-h, -h, 0, h, h, BOOM_L)
    tube = tube - box(-INNER / 2, -INNER / 2, 45, INNER / 2, INNER / 2, BOOM_L - 10)   # lighten
    part = tube + peg_z(BOOM_L)
    part = part - cyl_y(PIN_D, -10, 10, 0, BOOM_L + PEG_L / 2)
    # camera on the underside (-x face), centred 20 mm from the far end
    zc = 20.0
    for dz in (-CAM_DX / 2, CAM_DX / 2):
        for dy in (-CAM_DY / 2, CAM_DY / 2):
            part = part + cyl_x(4.5, -h - STANDOFF_H, -h + 0.01, dy, zc + dz)
            part = part - cyl_x(PILOT_D, -h - STANDOFF_H - 1, -h + 9, dy, zc + dz)
    return part


def board_plate():
    """A flat 3 mm plate for the RDK X5 that sits on top of the elbow and the start of
    the boom (their tops are level). Two side walls hug the elbow and boom, and an end
    wall hooks over the back of the elbow, so it can't slide. Hold the board with two
    zip ties (or velcro); the 58 x 49 mm holes take M2.5 standoffs if your board's
    holes match. Prints as saved: plate flat on the bed, walls up. In use it is
    upside down (walls down over the elbow), board on top."""
    t = 3.0
    x0, x1 = -T / 2 - CLR - 3, 86.0          # from behind the elbow to 75 mm along the boom
    hw = 31.0                                # half width of the plate (62 mm)
    wi = T / 2 + CLR                         # walls' inner half gap
    plate = box(x0, -hw, 0, x1, hw, t)
    depth = 12.0
    walls = box(x0, wi, t, x1, wi + 3, t + depth) + box(x0, -wi - 3, t, x1, -wi, t + depth)
    walls = walls + box(x0, -wi - 3, t, x0 + 3, wi + 3, t + depth)       # end wall behind the elbow
    part = plate + walls
    cx = (x0 + x1) / 2
    for i in range(-3, 4):                                               # air slots under the board
        part = part - box(cx + i * 11 - 2.5, -hw + 9, -1, cx + i * 11 + 2.5, -wi - 5, t + 1)
        part = part - box(cx + i * 11 - 2.5, wi + 5, -1, cx + i * 11 + 2.5, hw - 9, t + 1)
    for x in (x0 + 12, x1 - 12):                                         # zip-tie slots
        for y in (-hw + 3.5, hw - 3.5):
            part = part - box(x - 2, y - 1.6, -1, x + 2, y + 1.6, t + 1)
    for dx in (-29, 29):                                                 # 58 x 49 mm holes
        for dy in (-24.5, 24.5):
            part = part - cyl_z(2.8, -1, t + 1, cx + dx, dy)
    return part


# ----------------------------------------------------------------------------- assembly
def assembly(segments=2):
    """All parts in their working positions (for the preview image)."""
    parts = [("base", base())]
    z = 15.0
    for i in range(segments):
        parts.append((f"pole{i}", pole_segment().translate([0, 0, z])))
        z += SEG_L
    parts.append(("elbow", elbow().translate([0, 0, z])))
    zc = z + PEG_L + 3 + T / 2                  # boom centre height
    # boom: local z -> -x (peg towards the elbow), local -x face -> underside
    b = boom().rotate([0, -90, 0]).translate([30 + BOOM_L, 0, zc])
    parts.append(("boom", b))
    top = zc + T / 2                            # elbow and boom tops are level here
    c = board_plate().mirror([0, 0, 1]).translate([0, 0, top + 3])
    parts.append(("cradle", c))
    return parts, zc - T / 2


def to_trimesh(m):
    import trimesh
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


def main():
    global SEG_L
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=2)
    ap.add_argument("--segment-length", type=float, default=SEG_L,
                    help="tube length per pole segment (mm); lower it if your printer is under 230 mm tall")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_stand"))
    a = ap.parse_args()
    SEG_L = a.segment_length
    os.makedirs(a.out, exist_ok=True)
    for name, fn in [("base", base), ("pole_segment", pole_segment), ("elbow", elbow),
                     ("boom", boom), ("board_plate", board_plate)]:
        tm = to_trimesh(fn())
        z0 = tm.bounds[0][2]
        tm.apply_translation([0, 0, -z0])                        # sit on the bed
        tm.export(os.path.join(a.out, f"{name}.stl"))
        e = tm.bounds[1] - tm.bounds[0]
        print(f"{name:13s} {e[0]:6.1f} x {e[1]:6.1f} x {e[2]:6.1f} mm  "
              f"{tm.volume / 1000:6.1f} cm3  watertight={tm.is_watertight}")
    _, top = assembly(a.segments)
    print(f"{a.segments} segments: boom underside about {top / 10:.0f} cm above the table, "
          f"camera about {(30 + BOOM_L - 20) / 10:.0f} cm out from the pole")


if __name__ == "__main__":
    main()
