# pip install ultralytics
from ultralytics import YOLO

# Load pretrained COCO weights
model = YOLO("yolov8s.pt")

# Train — replace the data path with your actual data.yaml path
results = model.train(
    data="data.yaml",
    epochs=5,
    imgsz=640,
    batch=16,
    name="spoon_can_pen"
)

# Training outputs go to runs/detect/spoon_can_pen/
# Best weights: runs/detect/spoon_can_pen/weights/best.pt