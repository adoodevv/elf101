# Benchmarks

Measured on an RDK X5 4 GB, RDK OS 3.5.0, with a heatsink and fan. Camera: 960×544 at 30 FPS.

## AI models on the BPU

| Model | Input | Alone, 1 thread | Alone, 2 threads | Both at once, flat out | Live, both running |
|---|---|---|---|---|---|
| Items: our YOLO11n, 4 classes | 640×640 NV12 | 12.8 ms, 77.7 FPS | 160.9 FPS | 12.9 ms, 77.2 FPS | **30.4 FPS** |
| Hands: D-Robotics `multitask_body_head_face_hand_kps_960x544.hbm` | 960×544 NV12 | 14.0 ms, 71.4 FPS | 126.5 FPS | 16.3 ms, 61.3 FPS | **30.5 FPS** |
| For comparison: stock YOLO11m, Model Zoo | 640×640 NV12 | 40.4 ms, 24.7 FPS | 31.3 FPS | | |

"Live" is the whole vision pipeline, and the camera's 30 FPS is what limits it. From camera frame to item detection takes 61 ms on average.

While both models and the web view run:

| | |
|---|---|
| BPU load | 29 % (one reading) |
| CPU | about 1.2 of the 8 cores (`example` 44 %, `mono2d_body_detection` 33 %, codec 11 %, camera, web view and launch 6 % each) |
| Temperature | BPU 59.6 °C, CPU 59.5 °C, with heatsink and fan |

The packing node and the arm were not running for that reading.

Proof of the BPU path: [`evidence/stage3_models.txt`](evidence/stage3_models.txt) (`hrt_model_exec perf`, both nodes' logs, and the board's load and temperature).

## Finding the items

The item model was trained on 409 photos taken with the robot's own camera (`notebooks/train_item_detector.ipynb`): items in the tray and in the hampers, the arm in every working position, and hands from all sides. It was then tested on photos from **two sessions it never trained on**:

| | Photos | Result, score limit 0.6 |
|---|---|---|
| Items found and named | 111 photos of a full packing run, 1010 items | **1002 (99.2 %)**, none given another item's name, 9 extra boxes |
| of those, items in the tray | 700 | 694 (99.1 %) |
| Hands found | 17 photos with a hand in clear view | **17**, lowest score 0.85 |
| False hands | 183 photos without a hand, 177 of them from a full run | **0**, highest score 0.29 |

The robot uses a limit of 0.5 for hands, and 0.75 for a hand that lies completely inside a hamper. That second limit is there because converting the model to 8 bits for the BPU costs some accuracy: a cat lying in the shade of a hamper scored up to 0.68 as a hand after conversion and at most 0.13 before, over the same recording. Real hands in the test photos score 0.8 or more after conversion. A hand that only just shows at the edge of the picture, in the shade of a hamper, was not found (1 photo). The item labels were made with the previous model and checked against the picture, so a few may be wrong. The table is for the model before conversion.

**Why it was retrained.** The first version had seen no photos of the arm above the hampers and hardly any of filled ones. On the robot it kept taking both for a hand, and the arm stopped for nothing. On the same 177 photos it saw 14 false hands.

## Picking and packing

Dec 24, real arm, two runs with 12 items each (6 cubes, 3 cats, 3 trees), laid out by hand:

| Item | Attempts | Packed | Success |
|---|---|---|---|
| Milo cubes | 12 | 11 | 92 % |
| Cats | 5 | 5 | 100 % |
| Trees | 4 | 4 | 100 % |
| **All** | **21** | **20** | **95 %** |

The one miss was picked up on the second try. Four more items, two in each run, lay too close to the tray wall for the jaws: the robot didn't try them, and asked for them to be nudged inwards. The first run took 21.2 s per attempt. After its reach calculation was made 12 times faster, the second took **13.0 s**.

Our own model's hand detection was switched off for these two runs, because the version before retraining still took the arm for a hand.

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
| Item detection at 15 FPS or more with both models running | 30.4 FPS |
| 90 % of items found and named | 99.2 % |
| 80 % successful picks over 20 | 95 % (20 of 21) |
| Arm still within 300 ms of a hand entering | 268 ms worst case |
| Stop button within 200 ms | Not built: pulling out the arm's power adapter is the emergency stop |

## Repeat it

```bash
hrt_model_exec perf --model_file models/elf_items_toys_bayese_640x640_nv12.bin --thread_num 1 --frame_count 300
ros2 topic hz /hobot_dnn_detection            # while everything runs
ros2 topic hz /hobot_mono2d_body_detection
hrut_somstatus                                # temperature and BPU load
python3 tools/report.py                       # picks and hand timing of the newest run
```
