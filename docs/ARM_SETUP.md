# Arm, camera and packing loop: setup and runbook

Everything here uses the SO-101 calibration you already made with the official
Hugging Face guide (`lerobot-calibrate`). Nothing recalibrates the motors.

## What runs where

| Piece | Code | Needs |
|---|---|---|
| Kinematics, ledger, planner, motion gate, packing loop | `elf_core/` | numpy only; tested on the laptop |
| SO-101 driver | `elf_hw/so101.py` (LeRobot `SO101Follower`) | LeRobot, the arm |
| Stop button | `elf_hw/estop.py` (Hobot.GPIO) | the RDK X5 |
| ROS 2 node + launch | `src/elf101_ros/` | TogetheROS (Humble) on the RDK X5 |

The four ROS 2 nodes: `mipi_cam`, `dnn_node_example` (items), `mono2d_body_detection`
(hands) are D-Robotics' C++ nodes, unchanged; `elf_node` is ours (Python). The camera
runs at 960×544, the size the hand model expects.

## 1. Laptop checks (before the board arrives)

```bash
cd ~/Documents/projects/elf101
python -m pytest tests                 # ledger, planner, gate, IK, packing loop on a simulated arm
python tools/sim_packing.py --miss 0.2 # a full simulated run with the real recipe
```

With the arm plugged into the laptop (`conda activate lerobot`):

```bash
python tools/arm_check.py              # port /dev/ttyACM0, id my_follower from config/elf.json
```

Torque starts off. Commands: `p` print, `free`/`hold` torque, `save NAME`, `go NAME`,
`grip PCT`, `reach X Y Z [YAW]`, `q`. There is **no hand guard** in this tool.

### 1a. Check the kinematics (2 minutes)

LeRobot's degrees feed straight into the SO-101 URDF (`so101_new_calib.urdf`), the same
way LeRobot's own kinematics examples use them. Check it on your arm:

1. `reach 0.20 0 0.05`, then `reach 0.25 0 0.05`: the fingertips should move **5 cm
   straight forward**, at the same height, pointing down.
2. `reach 0.20 0.05 0.05`: 5 cm to the **arm's left** (+y).
3. If a move goes the wrong way or the gripper isn't vertical, stop and tell me which
   joint looks off.

The tool point is the URDF's stock-gripper point; the ElRobot gripper's fingertips sit
elsewhere. That's fine: the camera calibration (step 3) touches the table with the
fingertips and records this same tool point, so the offset cancels out as long as the
gripper points down. Only set `arm.tcp` if you want `p` to print true fingertip positions.

### 1b. Gripper

1. The ElRobot (NormaCore) gripper opens 54 mm in total (27 mm per jaw). `grip 100`
   and `grip 0`: check which % gives which opening on yours.
2. `open_pct`: enough to clear the biggest item by ~15 mm (not always 100: a wide
   opening hits neighbouring items).
3. `grip 0` on nothing and note the %; then on the toy cat and note the %. Set
   `empty_margin_pct` between the two (from `close_pct`).
4. `reach 0.20 0 0.03 0` then `grip 0`: if the jaws close **left–right** instead of
   **front–back**, set `arm.jaw_yaw_offset_deg` to 90.

### 1c. Teach the poses

Move the arm by hand (torque off), then `save`:

- `rest`: folded, **out of the camera's view**, and stable with torque off (the node
  releases torque at rest on shutdown).
- `hamper_0`, `hamper_1`, `hamper_2`: jaws ~5 cm above the middle of each basket.

`go rest`, `go hamper_0` ... to check them with torque on.

### 1d. Where the tray can go

Top-down picks (gripper vertical at the item, up to 20° lean 5–7 cm above it) are
reachable in this area, for a table level with the bottom of the arm's base. Metres from
the URDF base origin, which sits about 4 cm behind the shoulder-pan axis; +x forward,
+y to the arm's left:

| x (forward) | y range |
|---|---|
| 0.14 – 0.20 | −0.24 … +0.24 |
| 0.20 – 0.24 | −0.20 … +0.20 |
| 0.24 – 0.28 | −0.16 … +0.16 |
| 0.28 – 0.30 | −0.14 … +0.14 |

Closer than 0.13 m the wrist runs out of travel. A 12 × 24 cm tray from x = 0.15 to 0.27
fits comfortably; the hampers go to the sides, where the taught poses put them.
`tools/calibrate_table.py` checks the tray corners and centre against this after
calibrating and warns about any spot the arm can't reach.

## 2. RDK X5 setup

```bash
# Python 3.10 + ROS 2 Humble on the board: LeRobot 0.4.4 is the newest release that
# supports Python 3.10, and has the same SO101Follower API as today's release.
pip3 install 'lerobot[feetech]==0.4.4'
sudo usermod -aG dialout $USER            # serial access; log out and back in

# reuse the laptop's calibration (LeRobot >= 0.4 looks in robots/so_follower/)
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower
scp laptop:~/.cache/huggingface/lerobot/calibration/robots/so*_follower/my_follower.json \
    ~/.cache/huggingface/lerobot/calibration/robots/so_follower/

git clone https://github.com/adoodevv/elf101.git ~/elf101
cd ~/elf101 && source /opt/tros/humble/setup.bash
colcon build --packages-select elf101_ros && source install/setup.bash
# models/elf_items_toys_bayese_640x640_nv12.bin comes with the repository
```

Check the port with `lerobot-find-port` (official guide) and update `arm.port` in
`config/elf.json` if it isn't `/dev/ttyACM0`. Copy over the poses you taught on the
laptop (they're in `config/elf.json`), or teach them again on the board with
`python3 tools/arm_check.py`.

**Stop button (optional, not wired on our robot: `estop.enabled` is `false`):** momentary button from pin 37 to GND (pin 39), 10 kΩ from pin 37 to
3.3 V (pin 1); `pressed_level: 0`. A normally-closed button with `pressed_level: 1`
also stops the arm if a wire comes loose. This is a software stop (next 20 ms tick); a
switch in the servo power line is the no-software backup.

## 3. Camera calibration (fixed table height)

The arm calibrates the camera itself. Tape down the tray, then:

```bash
ros2 launch elf101_ros elf101.launch.py packing:=false     # terminal 1: camera + both detectors
python3 tools/auto_calibrate.py                             # terminal 2, tray and hampers empty
python3 tools/jaw_offset.py                                 # then the jaw offset and wrist zero
```

Both ask for one Milo cube between the open jaws, then set it down and look at it by themselves:
at 9 spots for the camera map (`config/table_calib.json`, aim for under 3 mm RMS), and on one spot
with the wrist turned six ways for the jaws (`arm.jaw_*` and `arm.map_shift_*` in
`config/elf.json`). There is **no hand guard** in these tools. Redo both if the camera, tray or
arm moves. `tray.floor_px` in `config/elf.json` holds the corners of the tray floor in camera
pixels: read them off a photo again if the tray or camera moves.

### By hand instead

```bash
ros2 launch elf101_ros elf101.launch.py packing:=false     # camera + both detectors
python3 tools/calibrate_table.py --points 6                 # in a second terminal
```

Points 1–4 go on the tray corners, in order round the tray; 5–6 anywhere inside. For each:
item down and hands clear → Enter; item away, fingertips on the table at that spot,
gripper vertical → Enter. Aim for an RMS error under 5 mm. Writes
`config/table_calib.json`. Redo it if the camera or the arm moves.

## 4. Run

```bash
ros2 launch elf101_ros elf101.launch.py arm_backend:=sim   # first: vision + planning, arm simulated
ros2 launch elf101_ros elf101.launch.py                    # then the real arm
ros2 service call /elf/start std_srvs/srv/Trigger
ros2 topic echo /elf/status
```

| Service | Does |
|---|---|
| `/elf/start` | start packing |
| `/elf/pause` | stop after the current item |
| `/elf/reset_stop` | clear a stop-button press (refused while the button is still held) |
| `/elf/reset_ledger` | zero the counts for a new set of hampers (only while paused) |

`/elf/hampers` publishes the ledger as JSON (counts, missing items, hampers possible
from what's in the tray) for the live counts page.

### Safety behaviour

- Before every servo command the gate is checked. A hand in the image, or hand-detector
  data older than 200 ms, holds the arm where it is; it carries on 2 s after the
  workspace is clear. Both hand models must report it clear.
- The stop button, if one is wired, aborts the current move and latches until `/elf/reset_stop`.
- LeRobot's own clamp (`max_relative_target`, 20° per command) backs up the smooth moves.
- On shutdown the arm goes to `rest` and releases torque; if it can't get there safely it
  keeps torque on so it doesn't drop.

## 5. Measuring the proposal's numbers

Each run writes `logs/run-<time>.jsonl`. `python3 tools/report.py` turns the newest one into the
tables in [BENCHMARKS.md](BENCHMARKS.md). The entries:

- `hand_in` → `arm_paused`: `ms_after_hand_msg` is the time from the hand detection
  arriving to the arm holding still (add the camera + model delay, from `image_stamp`,
  for the full figure; confirm with video frame counts for the 300 ms target).
- `stop_button` → `arm_paused`: the stop latency (200 ms target).
- `cycle` entries: every pick with item, hamper, result (`packed`, `missed`,
  `dropped`, `unreachable`) and seconds: pick success rate and items per minute.
- FPS of both models: `hrt_model_exec perf` and the nodes' own `input fps / out fps` logs.
