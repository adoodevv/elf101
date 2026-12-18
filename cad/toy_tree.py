"""Elf-101's toy Christmas tree: a chunky three-tier tree with a star, lying flat.

    pip install numpy scikit-image trimesh
    python cad/toy_tree.py                   # writes cad/toy_tree.stl
    python cad/toy_tree.py --scale 0.9       # smaller

It lies flat so the overhead camera sees the whole tree outline (tiers, trunk and
star), which makes it easy to tell apart from the cat and the Milo cubes.

Sized for the ElRobot (NormaCore) parallel gripper (54 mm stroke, 22 mm wide fingers).
The packer grips across an item's short side at the middle of its box. Here that
puts the fingers over the lower two tiers, where the tree is about 25 mm wide, with
two tier tips under each jaw so it can't spin. Print it in green.

Prints flat on its back with no supports. Built as a smooth signed-distance shape,
then meshed with marching cubes, like the cat.
"""
import argparse
import os

import numpy as np

STEP = 0.25        # mm voxel size
HEIGHT = 13.0      # mm thick
EDGE_R = 3.0       # mm rounding on the top edges


# ----------------------------------------------------------------- 2D outline
def poly_sdf(p, verts):
    """Signed distance to a closed polygon (negative inside), Inigo Quilez."""
    v = np.asarray(verts, float)
    d = np.sum((p - v[0]) ** 2, axis=-1)
    s = np.ones(p.shape[:-1])
    j = len(v) - 1
    for i in range(len(v)):
        e = v[j] - v[i]
        w = p - v[i]
        b = w - e * np.clip((w @ e) / (e @ e), 0, 1)[..., None]
        d = np.minimum(d, np.sum(b * b, axis=-1))
        c1 = p[..., 1] >= v[i, 1]
        c2 = p[..., 1] < v[j, 1]
        c3 = e[0] * w[..., 1] > e[1] * w[..., 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
        j = i
    return s * np.sqrt(d)


def tier(x0, x1, half_w, top_half_w):
    """A tier: wide at x0 (its tips), narrowing to the top at x1."""
    return [(x0, -half_w), (x1, -top_half_w), (x1, top_half_w), (x0, half_w)]


def star(cx, cy, r_out, r_in, rot=0.0):
    pts = []
    for k in range(10):
        a = rot + np.pi * k / 5
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


# Tree along +x (trunk at x = 0), width along y.
OUTLINE = [
    [(0.0, -4.5), (9.0, -4.5), (9.0, 4.5), (0.0, 4.5)],    # trunk
    tier(7.0, 24.0, 14.0, 4.0),                             # bottom tier, 28 mm across
    tier(17.0, 33.0, 12.0, 3.0),                            # middle tier, 24 mm
    tier(26.5, 43.0, 9.5, 1.2),                             # top tier, 19 mm
    [(40.0, -2.2), (46.0, -2.2), (46.0, 2.2), (40.0, 2.2)], # neck holding the star on
    star(47.0, 0.0, 6.0, 2.6),                              # star, points to +x
]


def outline_sdf(p2):
    return np.min([poly_sdf(p2, v) for v in OUTLINE], axis=0)


# ----------------------------------------------------------------- 3D shape
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def tree_sdf(p):
    d2 = outline_sdf(p[..., :2])
    # extrude with rounded top edges (the part below z = 0 is cut off later)
    zc = HEIGHT / 2.0
    wx = d2 + EDGE_R
    wy = np.abs(p[..., 2] - zc) - zc + EDGE_R
    d = (np.minimum(np.maximum(wx, wy), 0.0)
         + np.sqrt(np.maximum(wx, 0) ** 2 + np.maximum(wy, 0) ** 2) - EDGE_R)
    # baubles on top of each tier, and a raised star
    for c in [(12.0, -7.0), (13.0, 6.5), (21.0, 0.0), (22.0, -6.0),
              (26.0, 5.0), (30.0, -2.5), (36.0, 2.0)]:
        b = np.linalg.norm(p - np.array([c[0], c[1], HEIGHT - 0.6]), axis=-1) - 2.2
        d = smin(d, b, 0.6)
    star_top = np.maximum(outline_star(p[..., :2]) + 1.0, np.abs(p[..., 2] - HEIGHT) - 1.6)
    d = smin(d, star_top, 0.5)
    # flat base, cut 1 mm up so the bottom edges are sharp for good bed contact
    return np.maximum(d, 1.0 - p[..., 2])


def outline_star(p2):
    return poly_sdf(p2, OUTLINE[-1])


def build(scale=1.0):
    from skimage import measure
    lo = np.array([-3.0, -18.0, -1.0]) + STEP / 2    # keep the base plane off the grid
    hi = np.array([55.0, 18.0, HEIGHT + 5.0])
    n = np.ceil((hi - lo) / STEP).astype(int) + 1
    axes = [lo[i] + STEP * np.arange(n[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sdf = tree_sdf(grid.reshape(-1, 3)).reshape(n)
    verts, faces, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(STEP,) * 3)
    verts = (verts + lo) * scale
    verts[:, 2] -= verts[:, 2].min()
    return verts, faces


def grip_check(mesh, finger_w=22.0):
    """Width under the fingers when the packer grips at the box centre."""
    v = mesh.vertices
    cx = (v[:, 0].min() + v[:, 0].max()) / 2
    under = v[np.abs(v[:, 0] - cx) <= finger_w / 2]
    return cx - v[:, 0].min(), under[:, 1].max() - under[:, 1].min()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_tree.stl"))
    a = ap.parse_args()
    import trimesh
    v, f = build(a.scale)
    m = trimesh.Trimesh(v, f, process=True)
    trimesh.repair.fix_normals(m)
    m.export(a.out)
    e = m.bounds[1] - m.bounds[0]
    cx, grip_w = grip_check(m)
    print(f"wrote {a.out}: {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm, {m.volume / 1000:.1f} cm^3, "
          f"watertight={m.is_watertight}, bodies={len(m.split(only_watertight=False))}")
    print(f"grip at {cx:.1f} mm from the trunk: {grip_w:.1f} mm across under the fingers")


if __name__ == "__main__":
    main()
