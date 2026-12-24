"""Reads D-Robotics ai_msgs/PerceptionTargets messages (duck-typed, so no ROS needed
to test). dnn_node_example puts the class name in each Roi's `type`; the
mono2d_body_detection node publishes body/head/face/hand boxes the same way, every
frame, with an empty target list when nobody is in view."""
from __future__ import annotations

from .packer import Detection


def detections(msg, classes=None) -> list[Detection]:
    out = []
    for target in msg.targets:
        for roi in target.rois:
            label = roi.type or target.type
            if classes and label not in classes:
                continue
            r = roi.rect
            out.append(Detection(label, float(roi.confidence), float(r.x_offset), float(r.y_offset),
                                 float(r.width), float(r.height)))
    return out


def hand_present(msg, types=("hand",), min_conf: float = 0.0, min_px: float = 0.0,
                 zones=(), zone_conf: float = 0.0) -> bool:
    """True if any Roi's type matches one of `types` (case-insensitive substring).
    Leave min_conf at 0 for mono2d_body_detection, which doesn't fill in confidence.
    `min_px`: ignore boxes thinner than this. The board pads the picture to a square before the
    item model sees it, and a "hand" found in that blank strip comes out as a flat line on the
    picture's edge.
    `zones`: [x0, y0, x1, y1] pixel boxes around the hampers. A box that lies completely inside one
    needs `zone_conf`: a toy in the shade of a brown box can look like fingers. A hand that also
    reaches anywhere else counts from `min_conf`."""
    want = [t.lower() for t in types]
    for target in msg.targets:
        for roi in target.rois:
            kind = (roi.type or "").lower()
            thin = min(float(roi.rect.width), float(roi.rect.height)) < min_px if min_px else False
            x, y, w_, h_ = (float(v) for v in (roi.rect.x_offset, roi.rect.y_offset, roi.rect.width, roi.rect.height))
            inside = any(x >= z[0] - 8 and y >= z[1] - 8 and x + w_ <= z[2] + 8 and y + h_ <= z[3] + 8 for z in zones)
            need = max(min_conf, zone_conf) if inside else min_conf
            if any(w in kind for w in want) and float(roi.confidence) >= need and not thin:
                return True
    return False
