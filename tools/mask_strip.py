"""Stops a detector from seeing things in the blank strip under the picture. Runs on a laptop.

    pip install onnx
    python tools/mask_strip.py elf_items_toys.onnx fixed/elf_items_toys.onnx     # then compile fixed/

dnn_node_example fits the 960x544 camera picture into the model's 640x640 input at the top and
leaves the bottom 277 rows as zero bytes. In NV12 that is a colour no photo contains, and one of
our models read the strip as a hand. This adds two steps to the front of the model: keep the
picture's 363 rows, then fill the rest with the grey Ultralytics pads with in training. Both run
on the BPU. Use calibration images with the same layout (picture at the top, grey below).
"""
import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("onnx_in")
ap.add_argument("onnx_out")
ap.add_argument("--rows", type=int, default=363, help="rows of the model input the picture fills")
a = ap.parse_args()

m = onnx.load(a.onnx_in)
g = m.graph
name = g.input[0].name
height = g.input[0].type.tensor_type.shape.dim[2].dim_value
for n in g.node:
    for k, v in enumerate(n.input):
        if v == name:
            n.input[k] = "picture_grey"


def const(n, v, t):
    return numpy_helper.from_array(np.array(v, dtype=t), n)


g.initializer.extend([
    const("strip_start", [0], np.int64), const("strip_end", [a.rows], np.int64), const("strip_axis", [2], np.int64),
    const("strip_pads", [0, 0, 0, 0, 0, 0, height - a.rows, 0], np.int64),
    const("strip_grey", 114 / 255, np.float32)])
g.node.insert(0, helper.make_node("Pad", ["picture_only", "strip_pads", "strip_grey"], ["picture_grey"],
                                  name="strip_pad", mode="constant"))
g.node.insert(0, helper.make_node("Slice", [name, "strip_start", "strip_end", "strip_axis"], ["picture_only"],
                                  name="strip_cut"))
onnx.checker.check_model(m)
onnx.save(m, a.onnx_out)
print("saved", a.onnx_out)
