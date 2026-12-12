"""
Train YOLOv8 on DeepPCB dataset.
Run prepare_yolo.py first, then: python train.py
"""
from ultralytics import YOLO
from pathlib import Path

YAML = Path("../yolo_dataset/pcb.yaml")
EPOCHS = 50
IMGSZ  = 640
BATCH  = 16

if __name__ == "__main__":
    if not YAML.exists():
        raise FileNotFoundError("Run prepare_yolo.py first to generate the dataset.")

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project="../runs",
        name="pcb_defect",
        exist_ok=True,
    )
    print("Training complete. Best weights: ../runs/pcb_defect/weights/best.pt")
