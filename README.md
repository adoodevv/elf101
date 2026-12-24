# Elf-101

**A robot elf that packs Christmas hampers, with an RDK X5 as its only computer.** Tip sweets and small toys into the tray. Elf-101 finds each one, picks it up and packs it into the hamper that still needs it, until every hamper matches the recipe. It stops when a hand reaches in.

[![Watch the Elf-101 video](docs/images/video_thumbnail.jpg)](https://youtu.be/13fqi3oU7iI)

**[Watch the video](https://youtu.be/13fqi3oU7iI)** (3 min 23 s): how it works, a live hand-stop test and the final run, bloopers included.

Built for the **D-Robotics Robotics Dream Keeper Challenge, Winter 2026** (Fun Robotics) and **Xmas Robots 2026**. The RDK X5 is sponsored by D-Robotics.

- **Two AI models at once on the BPU,** both at 30 FPS: our own YOLO11n for the items and hands, and D-Robotics' hand model.
- **No depth camera, no cloud, no laptop.** One camera above the tray is enough.
- **It calibrates itself:** the arm sets a cube down, looks at where it landed, and works out its own errors.
- **Results:** the final run packed 9 of 9 in 2 minutes, and 56 of 58 picks (97 %) worked across the day. All the numbers are in [BENCHMARKS.md](docs/BENCHMARKS.md).

## Hardware

| Part | Notes |
|---|---|
| D-Robotics RDK X5, 4 GB | with a heatsink and fan (it reached 91 °C without them) |
| RDK X5 camera module | about 45 cm above the tray, looking straight down |
| SO-101 follower arm | Feetech STS3215 servos, ElRobot (NormaCore) parallel gripper |
| Arm power adapter | **pulling it out is the emergency stop: keep the plug within reach** |
| White tray, 3 small boxes | taped down |
| Milo cubes, 3D-printed cats and trees | `cad/toy_cat.stl`, `cad/toy_tree.stl` |

## Quick start

On an RDK X5 with RDK OS 3.5.0 (Ubuntu 22.04, TogetheROS Humble, Python 3.10):

```bash
pip3 install 'lerobot[feetech]==0.4.4'
git clone https://github.com/adoodevv/elf101.git ~/elf101 && cd ~/elf101
source /opt/tros/humble/setup.bash
colcon build --packages-select elf101_ros && source install/setup.bash
```

**See it think without an arm.** The camera and both models are real, the arm is simulated:

```bash
ros2 launch elf101_ros elf101.launch.py arm_backend:=sim
```

Open `http://<board address>:8000` for the live view.

**With the arm.** Calibrate the SO-101 with the official [LeRobot guide](https://huggingface.co/docs/lerobot/so101), teach the poses and calibrate the camera ([ARM_SETUP.md](docs/ARM_SETUP.md)), then:

```bash
ros2 launch elf101_ros elf101.launch.py
```

and in a second terminal:

```bash
cd ~/elf101 && source /opt/tros/humble/setup.bash && source install/setup.bash
ros2 service call /elf/reset_ledger std_srvs/srv/Trigger   # empty hampers, new count
ros2 service call /elf/start std_srvs/srv/Trigger
ros2 topic echo /elf/status                                # what it is doing and what is missing
```

## Stop

| To | Do |
|---|---|
| Pause it | Reach over the tray. It carries on 2 s after your hand leaves |
| Stop after this item | `ros2 service call /elf/pause std_srvs/srv/Trigger` |
| Shut down | `Ctrl+C` in the launch terminal. The arm folds to rest, then goes limp |
| **Emergency** | **Pull out the arm's power adapter. The arm drops, so keep hands from under it** |

## Recover

| What you see | Do |
|---|---|
| The arm stopped in mid-air | Support it, run `python3 tools/arm_check.py`, type `hold`, then `go rest` |
| It waits although the tray is clear | `ros2 topic echo /elf/workspace_clear` and look for a `hand` box in the web view. No messages at all means a detector stopped: restart the launch |
| It asks for items to be nudged inwards | They are too close to the wall for the jaws |
| It lands beside items | The camera, tray or arm moved: calibrate again |
| It says the hampers are full, but they are empty | `/elf/reset_ledger` |
| No arm on `/dev/ttyACM0` | `lerobot-find-port`, then set `arm.port` in `config/elf.json` |

## Change what it packs

`config/recipe.json` sets the number of hampers and what goes in each. New items need photos, labels and training: see [tools/README.md](tools/README.md).

## Documents

- [Architecture](docs/ARCHITECTURE.md): data flow, ROS 2 interfaces, timing, safety, known issues
- [Benchmarks](docs/BENCHMARKS.md): both models, the pick test, the hand pause
- [Setup and calibration](docs/ARM_SETUP.md)
- [Models](models/README.md) and [training](tools/README.md)
- [Proposal](docs/PROPOSAL.md), [engineering plan](docs/ENGINEERING_PLAN.md) and [roadmap](ROADMAP.md): the plan from before the board arrived. Some of it changed, and the architecture page is what was built.

## Code

| Path | What |
|---|---|
| `elf_core/` | Plain Python, tested on a laptop: hamper ledger, planner, motion gate, kinematics, camera map, toy direction, arm motion |
| `elf_hw/` | The SO-101 through LeRobot's `SO101Follower`, and an optional stop button |
| `src/elf101_ros/` | The ROS 2 node and launch file |
| `tools/`, `notebooks/`, `cad/` | Calibration, training, reports, and the printable toys |

Tests need no robot: `pip install pytest numpy opencv-python && python -m pytest tests`

## License

MIT. See [LICENSE](LICENSE).
