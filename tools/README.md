# Dataset and model workflow (laptop, before the board arrives)

1. **Capture** ~200 images of the real items in the tray: `python tools/capture_images.py`.
   Mix the items differently each time, change the lighting, include partly hidden items.
   Mount the camera roughly where the stereo camera will sit (above the tray, looking down).
2. **Label** with Label Studio or Roboflow, YOLO format, classes in this order:
   `sweet, biscuit, toy`. Hold back 50 images as the test set.
3. **Train** YOLO11n (or YOLOv8n) at 640×640 with Ultralytics, on the laptop or a free Colab GPU.
4. **Export** ONNX (opset 11), then convert to a BPU `.bin` (nv12 input) with the RDK X5
   toolchain, using ~50 calibration images from the training set.
5. **Measure** accuracy on the 50 test images; the target is ≥ 90%.

## Arm and camera tools

| Tool | Where | What |
|---|---|---|
| `arm_check.py` | laptop or board | read joints, check the kinematics, test the gripper, teach `rest` and hamper poses |
| `calibrate_table.py` | board | pixel → table calibration from the item detector's own boxes |
| `sim_packing.py` | anywhere | the full packing loop with a simulated arm |

Details in [docs/ARM_SETUP.md](../docs/ARM_SETUP.md).
