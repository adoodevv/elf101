# Architecture

One camera, two AI models and one arm, all on an RDK X5. Nothing runs off the board.

## Data flow

```mermaid
flowchart LR
  cam["RDK camera<br/>960×544, 30 FPS"] --> item["Item model (YOLO11n)<br/>sweet, cat, tree, hand · BPU"]
  cam --> body["D-Robotics hand model<br/>BPU"]
  item -- boxes --> loc["Locate<br/>pixel → table, toy direction"]
  cam -- picture --> loc
  loc --> plan["Packing planner<br/>+ hamper ledger"]
  plan --> arm["Arm motion<br/>IK, sag correction"]
  arm --> so101["SO-101 arm<br/>USB serial, 50 Hz"]
  item -- hand? --> gate["Motion gate"]
  body -- hand? --> gate
  gate -- "checked before every servo command" --> arm
  so101 -- "gripper width: held or empty?" --> plan
```

## ROS 2 graph

| Node | Package | Subscribes | Publishes |
|---|---|---|---|
| `mipi_cam` | D-Robotics, unchanged | | `/hbmem_img` (NV12, zero-copy) |
| `item_detector` | D-Robotics `dnn_node_example`, our model | `/hbmem_img` | `/hobot_dnn_detection` (`ai_msgs/PerceptionTargets`) |
| `hand_detector` | D-Robotics `mono2d_body_detection`, unchanged | `/hbmem_img` | `/hobot_mono2d_body_detection` (`ai_msgs/PerceptionTargets`) |
| `hobot_codec` | D-Robotics, unchanged | `/hbmem_img` | `/image` (JPEG) |
| `websocket` | D-Robotics, unchanged | `/image`, `/hobot_dnn_detection` | web view on port 8000 |
| `elf_node` | ours, Python | both detection topics, `/image` | `/elf/status`, `/elf/hampers`, `/elf/workspace_clear` |

Services on `elf_node` (all `std_srvs/Trigger`): `/elf/start`, `/elf/pause`, `/elf/reset_ledger`, `/elf/reset_stop`.

## Where the work runs

| Work | Runs on |
|---|---|
| Item model and hand model, both at 30 FPS | BPU |
| Finding which way a toy lies, planning, ledger, inverse kinematics, servo control | CPU (Python) |
| JPEG for the web view | hardware codec |

## Timing between the two models

Both models read the same camera frames but finish at different times, so neither waits for the other. Each result is stamped when it arrives, and the motion gate opens only while **both** reports are under 200 ms old and **both** say the workspace is clear. A slow, stalled or crashed model therefore stops the arm, the same as a hand does. The arm moves again after 2 s of clear reports.

Every pick is planned from a new picture, so an item that was nudged is seen where it is now. After a drop the arm waits over the hamper, where it hides nothing of the tray, and goes straight from there to the next item (`motion.look_from_hamper`). It folds to rest only after a miss, when paused or when it is finished. `elf_node` uses only detections and pictures that arrived after the arm was out of the way.

## From a box to a grip

1. **Position.** The table height is fixed, so a homography turns a pixel into a point on the table, and a tilted plane gives the height there. No depth camera is needed.
2. **Direction.** Boxes are always upright, so they can't show which way a toy lies. `elf_core/orient.py` takes the toy's own colour inside its box, finds the outline's long axis and closes the jaws across it. Two toys of one colour that touch are cut apart at the narrow place between them.
3. **Room for the fingers.** Near a tray wall the jaws turn or open less so that no finger hits it. If nothing fits, the item is left and `/elf/status` asks for it to be nudged inwards.
4. **The wrist.** The jaws don't close exactly on the wrist's turning axis. The offset is measured once and cancelled for every wrist angle.
5. **Sag.** The arm bends under its own weight. After each move the joint error is read back and corrected until the tip is within a few millimetres.
6. **Check.** Jaws that close fully are empty: the item counts as missed and is tried again 3 mm lower. After two misses at one spot, the spot is skipped until the tray changes.

## Calibration

| What | Tool | How |
|---|---|---|
| Camera to table | `tools/auto_calibrate.py` | The arm sets one cube down at 9 spots it knows and looks at each |
| Jaw offset, wrist zero | `tools/jaw_offset.py` | The arm sets one cube down on one spot with the wrist turned six ways |
| Rest and hamper poses | `tools/arm_check.py` | Moved by hand, then saved |

The first two need redoing if the camera, tray or arm moves. Steps are in [ARM_SETUP.md](ARM_SETUP.md).

## Safety

1. **Hand pause.** The gate above is checked before every servo command, 50 times a second. It watches the whole picture, not only the tray, because the arm also swings over the hampers. Our own model needs a higher score for a hand completely inside a hamper (`hand_guard.hamper_px`), where a toy in the shade can look like fingers.
2. **Limits.** Joint speed is capped at 90°/s (25°/s near the table), the tip has a lowest height just under the table, and targets outside the tray are refused.
3. **Stopping by hand.** `/elf/pause` stops after the current item. **The emergency stop is pulling out the arm's power adapter: keep the plug within reach.** The arm goes limp and drops, so keep hands from under it.

`elf_node` also supports a latching stop button on a GPIO pin. It is **not wired on our robot** (`estop.enabled` is `false`), and the node says so when it starts.

Safe shutdown: `Ctrl+C` returns the arm to its rest pose and only then releases torque. If it can't get there safely, it keeps torque on rather than dropping.

## Known issues

- The camera map assumes a flat tray at a fixed height, and calibration is lost if the tripod is knocked.
- Items may touch, but not lie on top of each other.
- Toys need a colour that differs from the white tray, because their direction is read from colour.
- The hand pause is an aid on a small, slow arm. It is not a certified safety system.
