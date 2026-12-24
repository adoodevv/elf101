"""Builds train_item_detector.ipynb from the cells below (keeps the notebook diff-able).

    python notebooks/make_notebook.py
"""
import os

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Elf-101 item detector: train, test, compile for the RDK X5

Runs top to bottom on **Google Colab with a GPU** (Runtime → Change runtime type → T4 GPU).

1. Load your labelled photos (YOLO format zip from Roboflow or Label Studio)
2. Split into train / val / test
3. Fine-tune YOLO11n at 640×640 on `sweet`, `cat`, `tree`, `hand`
4. Measure against the proposal's target: **≥ 90 % of items found and named** on the test images
5. Export ONNX the RDK Model Zoo way (6 outputs, `[cls, box] × 3`)
6. Compile to a BPU `.bin` with the RDK X5 toolchain (`hb_mapper`, x86 only, so Colab works)
7. Save `elf_items_bayese_640x640_nv12.bin` to Drive → copy to `~/elf101/models/` on the board

Class order matters: **sweet = 0, cat = 1, tree = 2, hand = 3** (same as `models/elf_items_toys.list`)."""),
md("## 0. Settings"),
code("""# Where your labelled dataset zip is (upload it to Drive first)
DATASET_ZIP = "/content/drive/MyDrive/elf101/elf_items_final_yolo.zip"
OUT_DIR     = "/content/drive/MyDrive/elf101/model"     # results are copied here

CLASSES   = ["sweet", "cat", "tree", "hand"]
NAME      = "elf_items_final"   # file name of the exported model
COMPILE   = False   # True = also compile the .bin here (downloads several GB first)
TEST_FRACTION, VAL_FRACTION = 0.2, 0.15   # of all images; ~100 photos -> ~20 test, ~15 val
# Carry on from the last model when Drive has it: quicker than starting from stock YOLO
MODEL     = "/content/drive/MyDrive/elf101/model/elf_items_toys.pt"
EPOCHS, IMGSZ, BATCH = 80, 640, 16
MIN_CONF  = 0.6        # the same threshold elf_node uses (config/elf.json items.min_conf)
SEED      = 101
# The tray in the image (x0, y0, x1, y1 as fractions). The packer only picks from the tray, so
# the test also scores it separately from cubes already lying in the (often dark) hampers.
TRAY_BOX  = (0.335, 0.095, 0.70, 0.735)"""),
code("""from google.colab import drive
drive.mount("/content/drive")
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install ultralytics onnx"""),
md("""## 1. Load the dataset

Accepts any YOLO-format export: Roboflow (`train/valid/test/images|labels` + `data.yaml`) or
Label Studio (`images/`, `labels/`, `classes.txt`). All image/label pairs are pooled and
re-split here, and class ids are remapped by **name** to the order above, so the export's
own order doesn't matter."""),
code("""import glob, os, random, shutil, zipfile, yaml
from pathlib import Path

RAW = Path("/content/raw"); DS = Path("/content/elf_items")
shutil.rmtree(RAW, ignore_errors=True); shutil.rmtree(DS, ignore_errors=True)
zipfile.ZipFile(DATASET_ZIP).extractall(RAW)

# class names as the export numbered them
names = None
for y in RAW.rglob("data.yaml"):
    n = yaml.safe_load(open(y))["names"]
    names = list(n.values()) if isinstance(n, dict) else list(n)
for c in RAW.rglob("classes.txt"):
    names = [l.strip() for l in open(c) if l.strip()]
assert names, "no data.yaml or classes.txt in the zip"
remap = {}
for i, n in enumerate(names):
    key = n.strip().lower().rstrip("s")              # 'sweets' -> 'sweet'
    match = [c for c in CLASSES if c == key or c.startswith(key) or key.startswith(c)]
    assert match, f"class '{n}' in the export isn't one of {CLASSES}"
    remap[i] = CLASSES.index(match[0])
print("export classes:", names, "-> remap", remap)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
pairs = []
for img in RAW.rglob("*"):
    if img.suffix.lower() not in IMG_EXT:
        continue
    cands = [img.parent.parent / "labels" / (img.stem + ".txt"), img.with_suffix(".txt")]
    lab = next((c for c in cands if c.exists()), None)
    if lab is None:
        print("no label, skipped:", img.name); continue
    pairs.append((img, lab))
print(len(pairs), "labelled images")"""),
code("""random.seed(SEED)
random.shuffle(pairs)
# Photos in a test/ folder come from sessions the model never trains on. Test on those: random
# test photos have near-twins among the training ones, which makes any model look good.
held = [p for p in pairs if "test" in p[0].relative_to(RAW).parts]
pairs = held + [p for p in pairs if p not in held]
n_test = len(held) or max(1, round(len(pairs) * TEST_FRACTION)); n_val = max(1, round(len(pairs) * VAL_FRACTION))
splits = {"test": pairs[:n_test], "val": pairs[n_test:n_test + n_val], "train": pairs[n_test + n_val:]}
counts = {s: {c: 0 for c in CLASSES} for s in splits}
for split, items in splits.items():
    (DS / "images" / split).mkdir(parents=True); (DS / "labels" / split).mkdir(parents=True)
    for i, (img, lab) in enumerate(items):
        stem = f"{split}_{i:04d}"
        shutil.copy(img, DS / "images" / split / (stem + img.suffix.lower()))
        lines = []
        for l in open(lab):
            p = l.split()
            if len(p) == 5:
                cls = remap[int(p[0])]; counts[split][CLASSES[cls]] += 1
                lines.append(" ".join([str(cls)] + p[1:]))
        (DS / "labels" / split / (stem + ".txt")).write_text("\\n".join(lines) + "\\n")
# Hands reach in from every side and toys lie every way round, but the photos show only some of
# that: add training copies of the hand and toy photos turned by 90 degrees each way.
import cv2
TURN, turned = {CLASSES.index(c) for c in ("hand", "cat", "tree")}, 0
for lab in sorted((DS / "labels" / "train").glob("*.txt")):
    rows = [list(map(float, l.split())) for l in open(lab) if l.strip()]
    seen = {int(r[0]) for r in rows}
    if not seen & TURN or (CLASSES.index("hand") not in seen and random.random() > 0.25):
        continue                     # every hand photo, and a quarter of the rest
    img = cv2.imread(str(next((DS / "images" / "train").glob(lab.stem + ".*"))))
    for tag, code_, f in (("cw", cv2.ROTATE_90_CLOCKWISE, lambda x, y: (1 - y, x)),
                          ("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE, lambda x, y: (y, 1 - x))):
        cv2.imwrite(str(DS / "images" / "train" / f"{lab.stem}_{tag}.jpg"), cv2.rotate(img, code_))
        with open(DS / "labels" / "train" / f"{lab.stem}_{tag}.txt", "w") as o:
            for c, x, y, w, h in rows:
                nx, ny = f(x, y)
                o.write(f"{int(c)} {nx:.6f} {ny:.6f} {h:.6f} {w:.6f}\\n")
        turned += 1
print("turned copies added:", turned)
yaml.safe_dump({"path": str(DS), "train": "images/train", "val": "images/val", "test": "images/test",
                "names": {i: c for i, c in enumerate(CLASSES)}}, open(DS / "data.yaml", "w"))
for s in splits:
    print(f"{s:5s} {len(splits[s]):4d} images  objects: {counts[s]}")"""),
md("""## 2. Train

The camera looks straight down, so vertical flips are as realistic as horizontal ones.
Everything else is Ultralytics' default augmentation."""),
code("""from ultralytics import YOLO
model = YOLO(MODEL if os.path.exists(MODEL) else "yolo11n.pt")
print("starting from", MODEL if os.path.exists(MODEL) else "stock yolo11n.pt")
model.train(data=str(DS / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=20, cache=True,
            flipud=0.5, fliplr=0.5, seed=SEED, project="/content/runs", name="elf_items", exist_ok=True)
BEST = "/content/runs/elf_items/weights/best.pt"
print(BEST)"""),
md("""## 3. Test against the proposal target

Standard mAP on the held-out test split, then the proposal's metric: an item counts as
**found and named** when a detection with confidence ≥ `MIN_CONF` overlaps it with IoU ≥ 0.5
and has the right class. Also reported: wrong-class detections and extra boxes on nothing."""),
code("""import numpy as np
best = YOLO(BEST)
m = best.val(data=str(DS / "data.yaml"), split="test", imgsz=IMGSZ, conf=0.001, plots=True,
             project="/content/runs", name="elf_items_test", exist_ok=True)
print(f"test mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}")

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

false_hands = []
found = total = wrong_class = extra = tray_found = tray_total = 0
per_class = {c: [0, 0] for c in CLASSES}
for img in sorted((DS / "images" / "test").iterdir()):
    r = best.predict(str(img), imgsz=IMGSZ, conf=MIN_CONF, verbose=False)[0]
    h, w = r.orig_shape
    gts = []
    for l in open(DS / "labels" / "test" / (img.stem + ".txt")):
        p = l.split()
        if len(p) == 5:
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            gts.append((c, [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]))
    if CLASSES.index("hand") in r.boxes.cls.int().tolist() and not any(g[0] == CLASSES.index("hand") for g in gts):
        false_hands.append(img.name)
    dets = [(int(c), b.tolist()) for c, b in zip(r.boxes.cls, r.boxes.xyxy)]
    used = set()
    for c, g in gts:
        total += 1; per_class[CLASSES[c]][1] += 1
        gx, gy = (g[0] + g[2]) / 2 / w, (g[1] + g[3]) / 2 / h
        in_tray = TRAY_BOX[0] < gx < TRAY_BOX[2] and TRAY_BOX[1] < gy < TRAY_BOX[3]
        tray_total += in_tray
        best_j, best_iou = None, 0.5
        for j, (dc, db) in enumerate(dets):
            if j not in used and iou(g, db) >= best_iou:
                best_j, best_iou = j, iou(g, db)
        if best_j is None:
            continue
        used.add(best_j)
        if dets[best_j][0] == c:
            found += 1; per_class[CLASSES[c]][0] += 1; tray_found += in_tray
        else:
            wrong_class += 1
    extra += len(dets) - len(used)

rate = found / max(total, 1)
tray_rate = tray_found / max(tray_total, 1)
print(f"in the tray:     {tray_found}/{tray_total} = {tray_rate:.1%}  (this is what the arm picks from)")
print(f"found and named: {found}/{total} = {rate:.1%}  (target >= 90%)  -> {'PASS' if rate >= 0.9 else 'BELOW TARGET'}")
print(f"wrong class: {wrong_class}   boxes on nothing: {extra}")
print(f"photos without a hand where it saw one: {len(false_hands)}  {false_hands[:8]}  (must be 0)")
for c, (f, t) in per_class.items():
    print(f"  {c:8s} {f}/{t}")"""),
md("""If a class is below target: add photos of it in the poses it fails in (look at
`/content/runs/elf_items_test/confusion_matrix.png`), relabel, retrain. Mixed up
classes can also be merged in `CLASSES` as a last resort (engineering plan, risk 3)."""),
md("""## 4. Export ONNX for the BPU (RDK Model Zoo)

The Model Zoo's `export_monkey_patch.py` swaps YOLO's detection head for one that outputs
the raw class and box maps per stride, in NHWC. The decoding (sigmoid, DFL, NMS) then
runs after the BPU, inside `dnn_node_example`'s `ultralytics_yolo` parser."""),
code("""!git clone -q --depth 1 -b rdk_x5 https://github.com/D-Robotics/rdk_model_zoo.git /content/rdk_model_zoo
CONV = "/content/rdk_model_zoo/samples/vision/ultralytics_yolo/conversion"
WORK = Path("/content/export"); WORK.mkdir(exist_ok=True)
shutil.copy(BEST, WORK / f"{NAME}.pt")
!cd {WORK} && python {CONV}/export_monkey_patch.py --pt {NAME}.pt
import onnx
om = onnx.load(str(WORK / f"{NAME}.onnx"))
shapes = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in om.graph.output]
print(shapes)
assert shapes == [[1, s, s, k] for s in (80, 40, 20) for k in (len(CLASSES), 64)], "unexpected outputs: check the Ultralytics version"
os.makedirs(OUT_DIR, exist_ok=True)
for f in [WORK / f"{NAME}.onnx", WORK / f"{NAME}.pt"]:
    shutil.copy(f, OUT_DIR)
open(f"{OUT_DIR}/test_result_{NAME}.txt", "w").write("\\n".join(f"{c}: {f}/{t}" for c, (f, t) in per_class.items()) + f"\\nboxes on nothing: {extra}\\n")
print("SAVED TO DRIVE:", OUT_DIR, "-> download", f"{NAME}.onnx")
"""),
md("""## 5. Compile to a `.bin` with the RDK X5 toolchain

`hb_mapper` needs Python 3.10 on x86 Linux. Colab's Python is newer, so `uv` makes a
separate 3.10 environment for it. Calibration uses 50 training images."""),
code("""assert COMPILE, "Stopping here on purpose: the ONNX is saved in Drive. Set COMPILE = True to compile here too."
!pip -q install uv
!uv venv -q -p 3.10 /content/rdkenv
!uv pip install -q -p /content/rdkenv/bin/python rdkx5-yolo-mapper
CAL = WORK / "cal_images"; shutil.rmtree(CAL, ignore_errors=True); CAL.mkdir()
train_imgs = sorted((DS / "images" / "train").iterdir())
for p in random.Random(SEED).sample(train_imgs, min(50, len(train_imgs))):
    shutil.copy(p, CAL / p.name)
!cd {WORK} && PATH=/content/rdkenv/bin:$PATH python {CONV}/mapper.py --onnx {NAME}.onnx --cal-images cal_images --cal-sample-num 50 --output-dir {WORK}
!ls -la {WORK}/*.bin"""),
code("""BIN = WORK / f"{NAME}_bayese_640x640_nv12.bin"
assert BIN.exists(), "mapper didn't produce the .bin: read the hb_mapper log above"
!PATH=/content/rdkenv/bin:$PATH hb_model_info {BIN} | tail -30
os.makedirs(OUT_DIR, exist_ok=True)
for f in [BIN, WORK / f"{NAME}.onnx", Path(BEST)]:
    shutil.copy(f, OUT_DIR)
shutil.copytree("/content/runs/elf_items_test", f"{OUT_DIR}/test_report", dirs_exist_ok=True)
open(f"{OUT_DIR}/test_result.txt", "w").write(
    f"found and named {found}/{total} = {rate:.1%}, in the tray {tray_found}/{tray_total} = {tray_rate:.1%}, wrong class {wrong_class}, extra {extra}, "
    f"mAP50 {m.box.map50:.3f}\\n")
print("saved to", OUT_DIR)"""),
md("""## 6. On the board

```bash
cp elf_items_bayese_640x640_nv12.bin ~/elf101/models/
hrt_model_exec perf --model_file ~/elf101/models/elf_items_bayese_640x640_nv12.bin --thread_num 1   # FPS for the README
ros2 launch elf101_ros elf101.launch.py packing:=false     # then open http://<board-ip>:8000
```

**Fallback** if the board's `dnn_node_example` rejects `ultralytics_yolo`: use the older
`yolov8` parser, which wants the three box outputs left as int32. Remove their
dequantize nodes (names are in the `hb_mapper` log, the outputs with 64 channels), then
launch with `item_parser:=yolov8`:"""),
code("""# Fallback only: list the dequantize nodes, then remove the three box ones.
!PATH=/content/rdkenv/bin:$PATH hb_model_modifier {BIN} 2>&1 | grep -i dequant | head -20
# !cd {WORK} && PATH=/content/rdkenv/bin:$PATH hb_model_modifier elf_items_bayese_640x640_nv12.bin \\
#     -r "<box output 1>_HzDequantize" -r "<box output 2>_HzDequantize" -r "<box output 3>_HzDequantize"
# The result is *_modified.bin: rename it to elf_items_bayese_640x640_nv12.bin on the board."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_item_detector.ipynb")
nbf.write(nb, out)
print("wrote", out)
