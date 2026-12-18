# Elf-101

**A Christmas hamper packing helper: an SO-101 arm with an RDK X5 as its brain.** Volunteers pour donated items into a tray; Elf-101 identifies each one, packs it into the hamper that still needs it, and keeps a live count so every family's hamper matches the recipe. It pauses whenever a hand enters its workspace, so people can keep working beside it.

Built for **Xmas Robots 2026** and the **Robotics Dream Keeper Challenge, Winter 2026** by D-Robotics. The RDK X5 board is sponsored by D-Robotics.

> Status: **Stage 1 done (Dec 15), Stage 3 in progress.** The board arrived on Dec 14 and runs RDK OS 3.5.0 with the camera and YOLO on the BPU ([Stage 1 evidence](docs/evidence/)). Deadline: Dec 23. Progress is tracked in [ROADMAP.md](ROADMAP.md).

## How RDK is used

| RDK X5 capability | What Elf-101 uses it for |
|---|---|
| BPU (10 TOPS) | Two models at once: YOLO fine-tuned on the hamper items, and a hand detector that pauses the arm |
| MIPI camera + shared-memory image pipeline | One camera feeds both models with zero-copy frames; with a fixed table height, a calibrated pixel-to-table mapping tells the arm where to reach |
| 8x Cortex-A55 CPU | Packing planner and hamper ledger, inverse kinematics, servo control for the SO-101, the web page |
| ROS 2 (TogetheROS.Bot) | The camera, detector, planner and arm talk over ROS 2 topics and actions |
| GPIO | A latching stop button, checked before every servo command (hardware backup: a switch in the servo power line) |

## Documents

- [Proposal](docs/PROPOSAL.md): the user, their problem, measurable goals, what's new
- [Architecture](docs/ARCHITECTURE.md): data flow, modules, compute allocation, ROS 2 graph
- [Engineering plan](docs/ENGINEERING_PLAN.md): bill of materials, risks, repository layout
- [Roadmap](ROADMAP.md): stages and dates
- [Dataset and model workflow](tools/README.md)
- [Arm, camera and packing loop: setup and runbook](docs/ARM_SETUP.md)

## Code

| Path | What |
|---|---|
| `elf_core/` | Plain Python, tested on a laptop: hamper ledger, packing planner, hand-pause gate, SO-101 kinematics, camera-to-table model, arm motion and the packing loop |
| `elf_hw/` | The SO-101 through LeRobot's `SO101Follower` (reuses the existing calibration) and the GPIO stop button |
| `src/elf101_ros/` | ROS 2 package: `elf_node` and the launch file that starts the camera, both BPU detectors and the node |
| `models/` | `dnn_node_example` config and class list for the item detector (the `.bin` isn't committed) |
| `notebooks/train_item_detector.ipynb` | Colab: train YOLO11n, test against the 90 % target, compile the BPU `.bin` |
| `tools/` | Photo capture, arm check and pose teaching, camera calibration, simulated packing run |
| `cad/` | The toy cat (`toy_cat.stl`) and the script that generates it |

## Hardware

- D-Robotics RDK X5, 4 GB (sponsored) with the RDK X5 camera module, plus a heatsink and fan (it reached 91 °C without them)
- SO-101 robot arm (follower) with Feetech STS3215 servos and the ElRobot (NormaCore) parallel gripper
- Momentary push button on a GPIO pin as an emergency stop
- Hamper items the gripper handles well: wrapped Milo cubes and two 3D-printed toys, a cat and a Christmas tree (`cad/`); 3 small boxes as hampers and a tray

## Run the core logic tests

The ledger, packing planner and hand-pause gate are plain Python and run on any laptop:

```bash
pip install pytest
python -m pytest tests
```

## License

MIT. See [LICENSE](LICENSE).
