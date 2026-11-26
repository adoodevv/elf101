# Architecture

## Data flow

```mermaid
flowchart LR
  cam["Stereo camera<br/>(MIPI CSI)"] --> det["Item detector<br/>YOLO on BPU"]
  cam --> hand["Hand guard<br/>hand detection on BPU"]
  cam --> depth["Stereo depth"]
  det --> loc["Locator<br/>2D box + depth → 3D point"]
  depth --> loc
  ui["Web page<br/>recipe, counts, start/stop"] <--> pack["Packing planner<br/>+ hamper ledger"]
  loc --> pack
  pack --> ik["Grasp + IK"]
  ik --> arm["Arm driver<br/>SO-101 over USB serial"]
  hand -- "hand in workspace → pause" --> arm
  estop["GPIO stop button"] --> arm
  arm -- "placed / failed" --> pack
```

## Modules

| Module | Input | Output | Failure modes and handling |
|---|---|---|---|
| Camera | Stereo sensor | Left/right images | Camera drops out → stop motion, show "camera lost" |
| Item detector | Left image | Boxes, item type, confidence | Low confidence → skip the item; if nothing is usable, ask for the tray to be spread out |
| Hand guard | Left image | Hand boxes; "workspace clear" flag | Model or camera stalls → treat as "hand present" (fail safe) |
| Stereo depth | Image pair | Depth map | Missing depth at the box → median over a patch; fall back to the known tray height |
| Locator | Boxes + depth + camera-to-arm calibration | 3D points in the arm frame | Point outside the tray area → reject |
| Packing planner | Located items + recipe + ledger | Next (item, hamper) pair | Nothing in the tray is needed → report what's missing and wait |
| Hamper ledger | Placement results | Counts per hamper, hampers possible | Saved to disk after every placement, so a restart loses nothing |
| Grasp + IK | Target point | Joint waypoints | Unreachable → report, skip the item |
| Arm driver | Joint waypoints | Servo commands, joint feedback, grasp check | Empty grasp (gripper closed fully) → retry once, then skip; servo error → hold and stop |
| E-stop | GPIO button | Stop signal | Independent of the planner; latched until reset by hand |

## Compute allocation

| Work | Where it runs | Why |
|---|---|---|
| Item detection (YOLO fine-tuned on the hamper items) | **BPU** | Heaviest workload |
| Hand detection | **BPU** | Second concurrent model; the BPU keeps it fast without slowing the arm loop. First choice is the TogetheROS hand/body detector from the RDK ecosystem, to be confirmed at Stage 1 |
| Stereo depth | BPU or CPU, decided from measured speed at Stage 1 | Only needed inside item boxes, so a CPU fallback is cheap |
| Locator, planner, ledger, IK | CPU | Light maths, a few times per pick |
| Arm driver | CPU | Serial I/O at about 50 Hz |
| Web page | CPU | Light |

Nothing runs off the board.

## ROS 2 graph

| Node | Publishes | Subscribes | Rate |
|---|---|---|---|
| `camera_node` | `/stereo/left`, `/stereo/right` | | 30 Hz |
| `item_detector_node` | `/items/detections` (`vision_msgs/Detection2DArray`) | `/stereo/left` | ≥ 15 Hz |
| `hand_guard_node` | `/workspace_clear` (`std_msgs/Bool`) | `/stereo/left` | ≥ 10 Hz |
| `depth_node` | `/stereo/depth` | `/stereo/left`, `/stereo/right` | ≥ 10 Hz |
| `locator_node` | `/items` (labelled 3D points) | `/items/detections`, `/stereo/depth` | ≥ 10 Hz |
| `packing_node` | `/hampers` (ledger as JSON), calls `/pick_place` | `/items`, `/packing/command` | on demand |
| `arm_node` | `/joint_states`; `/pick_place` action server | `/estop`, `/workspace_clear` | 50 Hz |
| `estop_node` | `/estop` | GPIO | 100 Hz |
| `web_node` | `/packing/command` | `/hampers` | on demand |

```mermaid
flowchart LR
  camera_node --> item_detector_node
  camera_node --> hand_guard_node
  camera_node --> depth_node
  item_detector_node -- /items/detections --> locator_node
  depth_node -- /stereo/depth --> locator_node
  locator_node -- /items --> packing_node
  packing_node -- /pick_place --> arm_node
  hand_guard_node -- /workspace_clear --> arm_node
  estop_node -- /estop --> arm_node
  web_node -- /packing/command --> packing_node
  packing_node -- /hampers --> web_node
```

## Safety

Three layers, each independent of the one above it:

1. **Hand pause.** The arm driver only moves while `/workspace_clear` is true and fresh (under 200 ms old). A hand, a stalled camera or a stalled model all stop motion; motion resumes 1 s after the workspace is clear.
2. **Software limits.** Joint speed is capped and every target is checked against the tray and hamper zones before the arm moves.
3. **Stop button.** The GPIO button is read by its own node and checked by the arm driver before every servo command. A press latches until reset by hand.

Safe shutdown: the arm returns to its rest pose, then torque is released.
