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

**Final run, Dec 24: 9 of 9 packed, no misses, in 2 min 1 s** (13.4 s per item), with the hand pause on. 3 cubes, 3 cats and 3 trees into 3 hampers.

All 8 runs of Dec 24 after the grip height for cats was corrected, with every attempt counted:

| Item | Attempts | Packed | Success |
|---|---|---|---|
| Milo cubes | 33 | 31 | 94 % |
| Cats | 14 | 14 | 100 % |
| Trees | 11 | 11 | 100 % |
| **All** | **58** | **56** | **97 %** |

Both missed cubes were tried again. Not counted: items too close to the tray wall for the jaws. The robot leaves those and asks for them to be nudged inwards. That happened to 2 of 12 items in each of two runs.

What made it faster, seconds per attempt: 21.2 before the reach calculation was made 12 times faster, 13.0 after, on trays of 12 items. Going straight from a hamper to the next item, instead of folding to rest first, had already saved a few seconds per item.

First full run, Dec 22, cubes only: 9 of 9 in 3 min 6 s, 20.2 s per cube.

## Hand pause

In the last two runs, with the software and model in this repository:

| | Result | Target |
|---|---|---|
| Stops when a hand reached in while the arm was moving | **3 of 3**, and it carried on by itself each time | |
| Camera to detection message | 64 ms or less (median per run), 80 ms worst | |
| Detection message to arm held | 8 ms or less (median per run), 19 ms worst, 8 stops | |
| Together, worst case | 99 ms | under 300 ms |

The other 5 stops had no hand: the item model flickered for a few frames, and the arm paused for about 2 s and carried on. The arm travels at up to 0.47 m/s, so it can move about 5 cm in 99 ms.

## Against the targets set before building

| Target | Result |
|---|---|
| Item detection at 15 FPS or more with both models running | 30.4 FPS |
| 90 % of items found and named | 99.2 % |
| 80 % successful picks over 20 | 97 % (56 of 58) |
| Arm still within 300 ms of a hand entering | 99 ms worst case |
| Stop button within 200 ms | Not built: pulling out the arm's power adapter is the emergency stop |

## Repeat it

```bash
hrt_model_exec perf --model_file models/elf_items_toys_bayese_640x640_nv12.bin --thread_num 1 --frame_count 300
ros2 topic hz /hobot_dnn_detection            # while everything runs
ros2 topic hz /hobot_mono2d_body_detection
hrut_somstatus                                # temperature and BPU load
python3 tools/report.py                       # picks and hand timing of the newest run
```
