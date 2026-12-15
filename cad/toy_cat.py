"""Elf-101's toy cat: a little cat lying down, tail curled round its paws.

    pip install numpy scikit-image trimesh
    python cad/toy_cat.py                    # writes cad/toy_cat.stl
    python cad/toy_cat.py --scale 0.9        # smaller

Sized for the ElRobot (NormaCore) parallel gripper, which opens 54 mm (2 x 27 mm per
jaw) with 22 mm wide fingers. The cat is about 43 x 27 x 29 mm, so the jaws have
plenty of room around it whichever way it lands:
  - upright (the usual case: flat belly, low and wide), the arm pinches it across
    the body, 27 mm;
  - on its side, it pinches from back to belly, about 25 mm.
Both are convex enough for parallel jaws.

Prints on its belly with no supports. The ears lean back; the only real overhang is
under the chin, small enough to bridge.
Built as a smooth signed-distance shape, then meshed with marching cubes.
"""
import argparse
import os

import numpy as np

STEP = 0.25   # mm voxel size


# ----------------------------------------------------------------- SDF primitives
def ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def round_cone(p, a, b, r1, r2):
    """Capsule with different radii at a and b (Inigo Quilez)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    l2 = ba @ ba
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - y[..., None] * ba
    x2 = np.sum(xv * xv, axis=-1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
        np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1,
                 (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))
    return d


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


# ----------------------------------------------------------------- the cat
def cat_sdf(p):
    # head at +x, the cat's right side at -y
    body = ellipsoid(p, (-2.0, 0.0, 9.0), (15.0, 11.0, 9.5))
    chest = ellipsoid(p, (8.0, 0.0, 9.0), (8.0, 9.5, 8.5))
    head = ellipsoid(p, (12.5, 0.0, 17.5), (8.0, 8.8, 7.6))
    muzzle = ellipsoid(p, (19.0, 0.0, 14.8), (3.2, 4.6, 3.0))
    d = smin(body, chest, 3.0)
    d = smin(d, head, 2.5)
    d = smin(d, muzzle, 1.5)
    for s in (-1, 1):
        ear = round_cone(p, (10.5, s * 5.0, 22.0), (8.5, s * 6.2, 29.5), 3.6, 0.7)
        d = smin(d, ear, 1.2)
        paw = ellipsoid(p, (16.0, s * 4.6, 2.6), (6.0, 3.1, 2.6))
        d = smin(d, paw, 1.5)
        haunch = ellipsoid(p, (-7.0, s * 7.5, 6.0), (8.0, 4.0, 6.0))
        d = smin(d, haunch, 2.5)

    # tail: from the rump, round the cat's right side, ending at its paws
    t = np.linspace(0, 1, 14)
    ang = np.pi * (1.0 + 0.62 * t)                       # behind -> right side -> front
    pts = np.c_[-1.0 + 16.5 * np.cos(ang), 12.5 * np.sin(ang), 3.0 + 1.2 * np.sin(np.pi * t)]
    pts[:, 0] += 3.0 * t                                  # drift forwards towards the paws
    rad = 2.9 - 0.9 * t
    for i in range(len(pts) - 1):
        d = smin(d, round_cone(p, pts[i], pts[i + 1], rad[i], rad[i + 1]), 0.8)

    # carved details
    cuts = []
    for s in (-1, 1):
        cuts.append(ellipsoid(p, (19.6, s * 3.4, 19.2), (1.2, 1.5, 1.7)))        # eyes
        # inner ears: a thinner cone set forward of the ear, so it opens to the front
        cuts.append(round_cone(p, (12.6, s * 5.0, 23.0), (10.4, s * 6.1, 28.4), 1.9, 0.3))
        for dz in (0.6, -0.8):                                                     # whiskers
            cuts.append(round_cone(p, (21.0, s * 3.2, 14.8 + dz), (19.5, s * 7.5, 15.2 + 2.2 * dz),
                                   0.45, 0.35))
        cuts.append(round_cone(p, (21.9, 0.0, 13.6), (21.4, s * 1.8, 12.6), 0.42, 0.42))  # mouth
        for dy in (-1.2, 0.0, 1.2):                                                # toes
            cuts.append(round_cone(p, (21.6, s * 4.6 + dy, 0.5), (21.6, s * 4.6 + dy, 3.4), 0.35, 0.35))
    cuts.append(ellipsoid(p, (22.2, 0.0, 16.4), (0.9, 1.6, 1.0)))                 # nose
    for c in cuts:
        d = smax(d, -c, 0.3)
    # flat belly: cut 1.2 mm up so the base is wide and the edges meet the bed steeply
    return np.maximum(d, 1.2 - p[..., 2])


def build(scale=1.0):
    from skimage import measure
    lo = np.array([-22.0, -18.0, -1.0]) + STEP / 2   # keep the belly plane off the grid
    hi = np.array([27.0, 18.0, 34.0])
    n = np.ceil((hi - lo) / STEP).astype(int) + 1
    axes = [lo[i] + STEP * np.arange(n[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sdf = cat_sdf(grid.reshape(-1, 3)).reshape(n)
    verts, faces, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(STEP,) * 3)
    verts = (verts + lo) * scale
    verts[:, 2] -= verts[:, 2].min()
    return verts, faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_cat.stl"))
    a = ap.parse_args()
    import trimesh
    v, f = build(a.scale)
    m = trimesh.Trimesh(v, f, process=True)
    trimesh.repair.fix_normals(m)
    m.export(a.out)
    e = m.bounds[1] - m.bounds[0]
    print(f"wrote {a.out}: {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm, {m.volume / 1000:.1f} cm^3, "
          f"watertight={m.is_watertight}")


if __name__ == "__main__":
    main()
