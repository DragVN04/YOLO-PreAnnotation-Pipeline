from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

model = YOLO(str(PROJECT_ROOT / "yolo26n.pt"))

results = model.predict(
    source=r"D:\AI20K\YOLO-PreAnnotation-Pipeline\data\raw\bdd100k\images\100k\val\b1c66a42-6f7d68ca.jpg",
    conf=0.5,
    imgsz=640,
    save=True,
    project=str(PROJECT_ROOT / "outputs" / "inference"),
    name="smoke_test",
    exist_ok=False,
)
