"""Which way is a toy lying? Finds its long axis from its colour in the camera picture.

The detector's boxes are upright, so a toy lying diagonally has a nearly square box that
says nothing about its direction. The toys are one bright colour on a white tray, so the
pixels inside the box with the toy's own hue give its outline, and the outline's long axis
gives the direction. The jaws then close across that axis, at the middle of its length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Outline:
    u: float            # grip point, pixels: middle of the toy's length and width
    v: float
    axis_deg: float     # long axis in the image, 0 = along +u, 90 = along +v
    length: float       # pixels along the long axis
    width: float        # pixels across it, where the jaws close


def outline(image, box, pad: int = 4, hue_tol: int = 9, min_sat: int = 60,
            min_ratio: float = 1.2, max_length: float | None = None,
            max_width: float | None = None) -> Outline | None:
    """`image`: BGR array the box was detected in. `box`: (u, v, w, h) in pixels.
    `max_length`, `max_width` (pixels): the biggest this toy can look. Two touching toys of
    the same colour make one outline that is too big, so it is cut at its narrow places.
    None when the outline isn't clear or isn't longer than it is wide."""
    import cv2
    h, w = image.shape[:2]
    u0, v0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    u1, v1 = min(w, int(box[0] + box[2]) + pad), min(h, int(box[1] + box[3]) + pad)
    if u1 - u0 < 12 or v1 - v0 < 12:
        return None
    hsv = cv2.cvtColor(cv2.GaussianBlur(image[v0:v1, u0:u1], (3, 3), 0), cv2.COLOR_BGR2HSV)
    hue, sat = hsv[..., 0].astype(int), hsv[..., 1]

    # the toy's own hue, from the coloured pixels around the middle of the box
    ch, cw = hue.shape
    mid = (slice(ch // 3, ch - ch // 3), slice(cw // 3, cw - cw // 3))
    own = hue[mid][sat[mid] >= max(min_sat, 90)]
    if own.size < 20:
        return None
    ang = own * (2 * math.pi / 180)              # OpenCV hue is 0..179: average it as an angle
    h0 = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2 % 180
    dh = np.abs((hue - h0 + 90) % 180 - 90)
    mask = ((dh <= hue_tol) & (sat >= min_sat)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for cut in (0, 5, 9, 13, 17, 21, 25):
        o = _measure(mask, cut, box, (u0, v0), min_ratio)
        if o and (not max_length or o.length <= max_length) and (not max_width or o.width <= max_width):
            return o
    return None


def _measure(mask, cut: int, box, origin, min_ratio: float) -> Outline | None:
    """Outline of the piece of `mask` nearest the box centre, after erasing necks thinner
    than `cut` pixels."""
    import cv2
    ch, cw = mask.shape
    if cut:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cut, cut))
        core = cv2.erode(mask, k)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(core)
    else:
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= (0.04 if cut else 0.12) * box[2] * box[3]]
    if not big:
        return None
    c = np.array([cw / 2, ch / 2])
    keep = min(big, key=lambda i: np.linalg.norm(cent[i] - c))
    piece = (lab == keep).astype(np.uint8)
    if cut:                                      # grow the piece back to its real edge
        piece = cv2.dilate(piece, k) & mask
    vv, uu = np.nonzero(piece)
    p = np.c_[uu, vv].astype(float)
    m = p.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((p - m).T))
    a, b = vecs[:, 1], vecs[:, 0]                # along, across
    s, t = (p - m) @ a, (p - m) @ b
    s0, s1 = np.percentile(s, [0.5, 99.5])
    length = s1 - s0
    mid_s = (s0 + s1) / 2
    slab = t[np.abs(s - mid_s) < 0.2 * length]   # the part the 22 mm fingers cover
    if slab.size < 10:
        return None
    t0, t1 = np.percentile(slab, [1, 99])
    width = t1 - t0
    if length < min_ratio * max(width, 1.0):
        return None
    g = m + a * mid_s + b * (t0 + t1) / 2 + list(origin)
    return Outline(float(g[0]), float(g[1]), math.degrees(math.atan2(a[1], a[0])) % 180,
                   float(length), float(width))
