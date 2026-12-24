# Dataset and model workflow

1. **Capture** photos on the board with `python3 tools/capture_rdk.py --out data/NAME`, with the camera already in its final place. Change the layout and lighting each time, turn the toys every way, and include hands reaching in. Include the arm in every position it works in and hampers from empty to full: a model that hasn't seen them takes them for hands. Keep one whole session apart for testing (in the zip's `test/` folder). We used 409 photos, and 136 more for testing.
2. **Label** in YOLO format, classes in this order: `sweet, cat, tree, hand`.
3. **Train** YOLO11n in Colab with `notebooks/train_item_detector.ipynb` (free T4 GPU). It also tests the model and exports the ONNX.
4. **Mask and compile** for the BPU: see [models/README.md](../models/README.md).

## Arm and camera tools

| Tool | Where | What |
|---|---|---|
| `capture_rdk.py` | board | training photos from the RDK camera, at the size Elf-101 runs it |
| `arm_check.py` | laptop or board | read joints, check the kinematics, test the gripper, teach `rest` and hamper poses |
| `auto_calibrate.py` | board | the arm sets a cube down at 9 spots and makes the pixel → table map itself |
| `jaw_offset.py` | board | the arm turns its wrist over one spot and measures where its jaws really close |
| `calibrate_table.py` | board | the same map, made by hand |
| `mask_strip.py` | laptop | stops the item model from seeing things in the blank strip under the picture |
| `report.py` | anywhere | turns run logs into the results tables |
| `sim_packing.py` | anywhere | the full packing loop with a simulated arm |

Details in [docs/ARM_SETUP.md](../docs/ARM_SETUP.md).
