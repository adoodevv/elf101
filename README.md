# Elf-101

**A Christmas hamper packing helper: an SO-101 arm with an RDK X5 as its brain.** Volunteers pour donated items into a tray; Elf-101 identifies each one, packs it into the hamper that still needs it, and keeps a live count so every family's hamper matches the recipe. It pauses whenever a hand enters its workspace, so people can keep working beside it.

Built for **Xmas Robots 2026** and the **Robotics Dream Keeper Challenge, Winter 2026** by D-Robotics. The RDK X5 board is sponsored by D-Robotics.

> Status: **Stage 2 (design)**. The board cleared Ghana customs on Dec 11 and is on its way; the dataset, model and arm code are being built on a laptop until it arrives. Deadline: Dec 23. Progress is tracked in [ROADMAP.md](ROADMAP.md).

## How RDK is used

| RDK X5 capability | What Elf-101 uses it for |
|---|---|
| BPU (10 TOPS) | Two models at once: YOLO fine-tuned on the hamper items, and a hand detector that pauses the arm |
| Dual MIPI CSI / stereo camera | Depth for each detected object, so the arm knows where to reach without a hand-measured table height |
| 8x Cortex-A55 CPU | Packing planner and hamper ledger, inverse kinematics, servo control for the SO-101, the web page |
| ROS 2 (TogetheROS.Bot) | The camera, detector, planner and arm talk over ROS 2 topics and actions |
| GPIO | A physical emergency-stop button that cuts arm motion with no software in the way |

## Documents

- [Proposal](docs/PROPOSAL.md): the user, their problem, measurable goals, what's new
- [Architecture](docs/ARCHITECTURE.md): data flow, modules, compute allocation, ROS 2 graph
- [Engineering plan](docs/ENGINEERING_PLAN.md): bill of materials, risks, repository layout
- [Roadmap](ROADMAP.md): stages and dates
- [Dataset and model workflow](tools/README.md)

## Hardware

- D-Robotics RDK X5 (sponsored) with the RDK stereo camera module
- SO-101 robot arm (follower) with Feetech STS3215 servos
- Momentary push button on a GPIO pin as an emergency stop
- Small hamper items the gripper handles well: wrapped sweets, small biscuit packs and a 3D-printed toy cat; 3 small baskets and a tray

## Run the core logic tests

The ledger, packing planner and hand-pause gate are plain Python and run on any laptop:

```bash
pip install pytest
python -m pytest tests
```

## License

MIT. See [LICENSE](LICENSE).
