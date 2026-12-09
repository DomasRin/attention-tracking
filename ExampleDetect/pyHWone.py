"""
Pretrained COCO YOLOv8s baseline on your test images.
Produces comparison figures in the same style as train_resnet.py.
"""

import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from ultralytics import YOLO

# ---------- Config ----------
IMAGE_DIR  = "test/images"
OUT_DIR    = Path("runs/detect/pretrained")
CONF       = 0.25
CSV_OUT    = "pretrained_detections.csv"

# COCO class names that act as stand-ins for the missing classes
TIN_CAN_SUBSTITUTES = {"cup", "bottle", "bowl", "wine glass"}
MANUAL_CLASSES = ["spoon", "tin_can", "pen"]

# ---------- 1. Load pretrained model and run inference ----------
model = YOLO("yolov8s.pt")
results = model.predict(
    source=IMAGE_DIR,
    save=True,
    save_txt=True,
    save_conf=True,
    conf=CONF,
    project="runs/detect",
    name="pretrained",
    exist_ok=True,
    verbose=False,
)

# ---------- 2. Collect detections per image ----------
# For each image we record which the classes were "hit".
# spoon  -> spoon
# tin_can -> any of the substitutes
# pen     -> probably never (absent from COCO)
per_image = []  # list of dicts
rows = []       # CSV rows

for r in results:
    img_name = Path(r.path).name
    names = r.names
    hits = {"spoon": 0, "tin_can": 0, "pen": 0}
    dets = []

    if r.boxes is not None and len(r.boxes) > 0:
        for cls_id, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            cname = names[int(cls_id)]
            dets.append((cname, float(conf)))
            if cname == "spoon":
                hits["spoon"] += 1
                rows.append([img_name, cname, f"{conf:.3f}", "spoon_hit"])
            elif cname in TIN_CAN_SUBSTITUTES:
                hits["tin_can"] += 1
                rows.append([img_name, cname, f"{conf:.3f}", "tin_can_substitute"])
            else:
                rows.append([img_name, cname, f"{conf:.3f}", "other"])

    per_image.append({"name": img_name, "hits": hits, "dets": dets})

# ---------- 3. CSV ----------
with open(CSV_OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "detected_class", "confidence", "category"])
    w.writerows(rows)
print(f"Saved CSV: {CSV_OUT}")

# ---------- 4. Detection summary matrix ----------
# rows = images, cols = manual 3 classes, value = number of detections.
mat = np.zeros((len(per_image), len(MANUAL_CLASSES)), dtype=int)
for i, entry in enumerate(per_image):
    for j, c in enumerate(MANUAL_CLASSES):
        mat[i, j] = entry["hits"][c]

plt.figure(figsize=(6, max(4, len(per_image) * 0.35)))
sns.heatmap(
    mat, annot=True, fmt="d", cmap="Blues",
    xticklabels=MANUAL_CLASSES,
    yticklabels=[e["name"] for e in per_image],
)
plt.xlabel("Your class")
plt.ylabel("Image")
plt.title("Pretrained YOLOv8s detections per image\n(0 = class absent or not detected)")
plt.tight_layout()
plt.savefig("pretrained_confusion_matrix.png", dpi=150)
plt.close()
print("Saved pretrained_confusion_matrix.png")

# ---------- 5. Comparison grid ----------
# Show each test image once with the pretrained model's top detections.
# cell shows the first image where that class was detected (or 'none') with confidence.
# If no image has a hit for a class, the cell is left blank with a note.

# Re-run predict with plotting enabled to get annotated arrays
annotated = model.predict(
    source=IMAGE_DIR, conf=CONF, verbose=False,
    project="runs/detect", name="pretrained_annot", exist_ok=True,
)

# Map original image name -> annotated BGR array
ann_map = {}
for r in annotated:
    ann_map[Path(r.path).name] = r.plot()  # BGR numpy

n_cols = len(MANUAL_CLASSES)
n_rows = 3  # up to 3 example images per class
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
if n_rows == 1:
    axes = np.array([axes])
if n_cols == 1:
    axes = axes.reshape(-1, 1)

for j, cname in enumerate(MANUAL_CLASSES):
    # images where this class was hit
    hit_entries = [e for e in per_image if e["hits"][cname] > 0][:n_rows]
    for i in range(n_rows):
        ax = axes[i, j]
        ax.axis("off")
        if i < len(hit_entries):
            e = hit_entries[i]
            img = ann_map.get(e["name"])
            if img is not None:
                # BGR -> RGB
                ax.imshow(img[:, :, ::-1])
                # best confidence for this class in this image
                best = max(
                    (c for n, c in e["dets"] if
                     (cname == "spoon" and n == "spoon") or
                     (cname == "tin_can" and n in TIN_CAN_SUBSTITUTES)),
                    default=0.0,
                )
                ax.set_title(f"{e['name']}\n{cname}: {e['hits'][cname]} det (max {best:.2f})",
                             fontsize=8, color="green")
            else:
                ax.set_title(f"{e['name']}\n(no annotated array)", fontsize=8)
        else:
            if j == 0 or True:
                ax.set_title(f"{cname}\nno additional example", fontsize=8, color="red")

plt.suptitle("Pretrained YOLOv8s — detections by class (baseline)", fontsize=11)
plt.tight_layout()
plt.savefig("pretrained_examples.png", dpi=150)
plt.close()
print("Saved pretrained_examples.png")

# ---------- 6. Summary print ----------
print("\n================ SUMMARY ================")
for cname in MANUAL_CLASSES:
    total = sum(e["hits"][cname] for e in per_image)
    imgs_with = sum(1 for e in per_image if e["hits"][cname] > 0)
    print(f"{cname:8s}: {total} detections across {imgs_with}/{len(per_image)} images")
print("pen      : 0 by construction (class absent from COCO)")
print("=========================================")