from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

model = YOLO(str(PROJECT_ROOT / "yolo26n.pt"))

COCO_TO_BDD = {
    0: "person",
    1: "bike",
    2: "car",
    3: "motor",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light"
}

results = model.predict(
    source=r"D:\AI20K\YOLO-PreAnnotation-Pipeline\data\raw\bdd100k\images\100k\val\b1c9c847-3bda4659.jpg",
    classes=list(COCO_TO_BDD.keys()),
    conf=0.25,
    imgsz=640,
    save=True,
    project=str(PROJECT_ROOT / "outputs" / "inference"),
    name="smoke_test",
    exist_ok=False,
)
