# Benchmarks

Measured on an RDK X5 4 GB, RDK OS 3.5.0, with a heatsink and fan. Camera: 960×544 at 30 FPS.

## AI models on the BPU

| Model | Input | Runtime | Alone | Both running |
|---|---|---|---|---|
| Items: YOLO11n, 4 classes (`elf_items_toys_bayese_640x640_nv12.bin`) | 640×640 NV12 | `dnn_node_example` (hobot_dnn), BPU | TODO ms, TODO FPS | TODO FPS |
| Hands: D-Robotics `multitask_body_head_face_hand_kps_960x544.hbm` | 960×544 NV12 | `mono2d_body_detection`, BPU | TODO ms, TODO FPS | TODO FPS |
| For comparison: stock YOLO11m, Model Zoo | 640×640 NV12 | `hrt_model_exec perf`, 1 thread | 40.4 ms, 24.7 FPS | |

CPU TODO %, BPU TODO %, TODO °C with both models, the web view and the arm running.

Proof of the BPU path: [`evidence/stage3_models.txt`](evidence/stage3_models.txt) (both nodes' start-up logs and `hrt_model_exec perf`).

## Finding the items

The item model was trained on 201 photos taken with the robot's own camera (`notebooks/train_item_detector.ipynb`). On photos of the real tray:

| | Items | Found and named correctly |
|---|---|---|
| Milo cubes | 1239 | 1223 (98.7 %) |
| Toy cats | 125 | 124 |
| Toy trees | 135 | 134 |
| Hands | 84 | 84 |

No item was given another item's name. **Most of these photos were also used for training**, so this shows that the model learned the items, not how it does on new scenes. The pick test below is the real test.

## Picking and packing

20-pick test, TODO date, real arm, items spread by hand:

TODO table from `python3 tools/report.py`

First full run, Dec 22, cubes only: **9 of 9 packed, no misses**, 3 min 6 s, 20.2 s per cube.

## Hand pause

| | Result | Target |
|---|---|---|
| Camera to detection message | 67 ms median, 98 ms worst (195 detections) | |
| Detection message to arm held | 13 ms median, 170 ms worst (6 stops) | |
| Together, worst case | 268 ms | under 300 ms |
| Stops when a hand reaches in | TODO of TODO | |

The timings are from the run logs of Dec 22. That day D-Robotics' hand model, looking straight down, often saw a hand for only a frame at a time, and the arm carried on. Since Dec 23 our own model knows hands too, and both must report a clear workspace.

## Against the targets set before building

| Target | Result |
|---|---|
| Item detection at 15 FPS or more with both models running | TODO |
| 90 % of items found and named | See the caveat above |
| 80 % successful picks over 20 | TODO |
| Arm still within 300 ms of a hand entering | 268 ms worst case |
| Stop button within 200 ms | Not built: the arm's power switch is the emergency stop |

## Repeat it

```bash
hrt_model_exec perf --model_file models/elf_items_toys_bayese_640x640_nv12.bin --thread_num 1 --frame_count 300
ros2 topic hz /hobot_dnn_detection            # while everything runs
ros2 topic hz /hobot_mono2d_body_detection
hrut_somstatus                                # temperature and BPU load
python3 tools/report.py                       # picks and hand timing of the newest run
```
