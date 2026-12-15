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


def hand_present(msg, types=("hand",)) -> bool:
    """True if any Roi's type matches one of `types` (case-insensitive substring).
    Confidence is ignored on purpose: mono2d_body_detection leaves it at 0."""
    want = [t.lower() for t in types]
    for target in msg.targets:
        for roi in target.rois:
            kind = (roi.type or "").lower()
            if any(w in kind for w in want):
                return True
    return False
