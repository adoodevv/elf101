# Models

Binaries are not committed (`*.bin`, `*.onnx`, `*.pt` are in `.gitignore`). Put the
compiled item detector here as:

    models/elf_items_bayese_640x640_nv12.bin

It comes out of `notebooks/train_item_detector.ipynb` (train → RDK Model Zoo export →
`mapper.py`, all on Colab's x86 machine).

`elf_items_workconfig.json` is the `dnn_node_example` config. The launch file turns its
relative paths into absolute ones, so the node can start from any directory.

- `dnn_Parser: "ultralytics_yolo"` reads the Model Zoo `.bin` as it comes (six float
  outputs: `[cls, box] × 3` strides, DFL with `reg_max` 16).
- `score_threshold` is a normal score between 0 and 1 (the parser converts it to a logit
  itself, so a negative value becomes NaN and lets every box through). `elf_node` then
  applies `items.min_conf` (0.6) from `config/elf.json`.
- If the `dnn_node_example` on your board image says `ultralytics_yolo` is an invalid
  parser, update TogetheROS (`sudo apt update && sudo apt upgrade`), or use
  `"dnn_Parser": "yolov8"`, which needs the bbox outputs' dequantize nodes removed with
  `hb_model_modifier` (see the notebook's last cell).
- `elf_items.list` must keep the training class order: sweet, cat, tree.
