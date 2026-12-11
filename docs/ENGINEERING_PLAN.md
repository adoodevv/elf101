# Engineering plan

## Bill of materials

| Item | Qty | Source | Interface / power | Cost (USD) |
|---|---|---|---|---|
| RDK X5 dev kit | 1 | Sponsored by D-Robotics | 5 V USB-C | Sponsored |
| RDK stereo camera module | 1 | Sponsored by D-Robotics | MIPI CSI | Sponsored |
| SO-101 follower arm (6× Feetech STS3215) with gripper mod | 1 | Already owned | Servo bus board over USB serial | Owned |
| Servo power supply | 1 | Already owned | Matches the servo version | Owned |
| microSD card, 32 GB+ | 1 | Local | | ~8 |
| Momentary push button + jumper wires | 1 | Local | GPIO input with pull-up | ~2 |
| Camera mount (3D printed) | 1 | Printed at Mind2Matter | Holds the stereo camera above the table | ~3 |
| Hamper items: wrapped sweets (~15), small biscuit packs (~8) | 2 types | Local market | Small and light enough for the gripper; tested on the gripper before buying in bulk | ~5–8 |
| Toy cats, 3D printed (~8) | 1 type | Printed at Mind2Matter | Small, one per hamper | ~2 filament |
| Small baskets or boxes as hampers | 3–4 | Local, or cardboard | | 0–5 |
| Input tray | 1 | Printed or cardboard | | 0–3 |
| Status LED or buzzer (optional) | 1 | Local | GPIO | ~1 |
| USB speaker (stretch goal) | 1 | Local | USB or 3.5 mm | ~5–8 |
| **Total extra spend** | | | | **~20–40** |

The food items are donated to a real hamper drive after the build.

## Roadmap

The board cleared Ghana customs on Dec 11 and is in transit. D-Robotics extended this project's deadline to **Dec 23** (PR submitted and Xmas Showcase on Dec 23), so everything that doesn't need the board is done first.

| Dates | Milestone |
|---|---|
| Until the board arrives | Test items in the gripper, buy them, print toy cats; ~100–200 photos; label; fine-tune YOLO on the laptop; export ONNX. Arm driver (LeRobot SO-101 API) and packing loop tested on the laptop |
| Board + 2 days | Stage 1: flash, SSH, camera, item model on the BPU |
| +3 days | Hand guard on the BPU alongside item detection; camera-to-arm calibration; arm driven from the X5; full packing loop |
| +2 days | 20-pick evaluation, benchmarks, live counts page |
| By Dec 21 | Demo video (3–7 min), 30 s Xmas Robots video, results in the README, final docs, PR |
| Dec 23 | Stage 3 + Xmas Robots submission; Xmas Showcase meeting |

## Top risks

| # | Risk | Trigger | Mitigation | Fallback |
|---|---|---|---|---|
| 1 | Board arrives late | No delivery by Dec 16 | Everything except on-board runs is built and tested on the laptop first | Ask D-Robotics about the deadline; reduce to item detection + packing without depth (fixed tray height) |
| 2 | Hand model unavailable or slow on the BPU | No working model by Dec 10 | Try the TogetheROS body/hand detector first, then a YOLO hand model converted with the toolchain | Detect "anything that isn't an item" entering the workspace via frame difference on the CPU |
| 3 | Item detection misses or mixes up items | < 90% on the test set | Train on photos of the actual items under the real lighting | Merge confusable classes; colour check inside the box |
| 4 | Items slip in the gripper | < 80% pick success | Items chosen to suit the gripper; grasp from straight above, slow close | Drop the item type that fails; the toy can be redesigned with a flat grip area |
| 5 | Servo driver issues on the X5 (aarch64) | Arm won't move from the board | Driver uses only pyserial and the Feetech protocol | Keep the arm on the laptop (breaks "all on board"; last resort) |

## Repository layout

```
elf101/
├── elf_core/            # pure Python, no ROS: ledger, planner, hand-guard logic (tested on the laptop)
├── tools/               # image capture, dataset split, model export
├── src/                 # ROS 2 packages (camera, detectors, locator, packing, arm, web)
├── launch/
├── models/              # conversion scripts and configs (no large binaries in git)
├── config/              # recipe, calibration, workspace zones
├── docs/                # proposal, architecture, plan, results
└── tests/
```
