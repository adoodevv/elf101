# Models

`elf_items_toys_bayese_640x640_nv12.bin` is the item detector Elf-101 runs on the RDK X5's BPU: YOLO11n at 640×640, NV12 input, classes `sweet, cat, tree, hand`. It is committed so the project runs without training anything. Older models stay out of git.

It was made in three steps:

1. **Train** in Colab with `notebooks/train_item_detector.ipynb`, which exports the ONNX.
2. **Mask the blank strip:** `python tools/mask_strip.py elf_items_toys.onnx fixed/elf_items_toys.onnx`. The picture fills only the top 363 of the model's 640 rows, and the board leaves the rest as zero bytes. Our model read that strip as a hand.
3. **Compile** the fixed ONNX with the RDK Model Zoo's `mapper.py` and 50 calibration photos laid out the same way (picture at the top, grey below).

`elf_items_toys_workconfig.json` is the `dnn_node_example` config, and the launch file turns its relative paths into absolute ones.

- `dnn_Parser: "ultralytics_yolo"` reads the Model Zoo `.bin` as it comes.
- `score_threshold` is a normal score between 0 and 1. The parser converts it itself, so a negative value lets every box through. `elf_node` then applies `items.min_conf` (0.6) from `config/elf.json`.
- If the node says `ultralytics_yolo` is an invalid parser, update TogetheROS: `sudo apt update && sudo apt upgrade`.
- The `.list` file must keep the training class order.
