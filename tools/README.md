# Dataset and model workflow

1. **Capture** ~100 images of the real items in the tray with the RDK camera, on the board:
   `python3 tools/capture_rdk.py` (see the comments at the top of the file). Mix the items
   differently each time, change the lighting, include partly hidden items. The camera must
   already be in its final position above the tray. (`capture_images.py` does the same with
   a USB webcam on a laptop.)
2. **Label** with Label Studio or Roboflow, YOLO format, classes in this order:
   `sweet, biscuit, toy`. Hold back 50 images as the test set.
3. **Train** YOLO11n (or YOLOv8n) at 640×640 with Ultralytics, on the laptop or a free Colab GPU.
4. **Export** ONNX (opset 11), then convert to a BPU `.bin` (nv12 input) with the RDK X5
   toolchain, using ~50 calibration images from the training set.
5. **Measure** accuracy on the 50 test images; the target is ≥ 90%.

## Arm and camera tools

| Tool | Where | What |
|---|---|---|
| `capture_rdk.py` | board | training photos from the RDK camera, at the size Elf-101 runs it |
| `arm_check.py` | laptop or board | read joints, check the kinematics, test the gripper, teach `rest` and hamper poses |
| `calibrate_table.py` | board | pixel → table calibration from the item detector's own boxes |
| `sim_packing.py` | anywhere | the full packing loop with a simulated arm |

Details in [docs/ARM_SETUP.md](../docs/ARM_SETUP.md).
