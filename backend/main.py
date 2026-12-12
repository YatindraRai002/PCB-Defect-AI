"""
FastAPI backend for PCB defect detection.
"""
import io
import base64
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

WEIGHTS = Path("runs/runs/pcb_defect/weights/best.pt")
CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
COLORS  = [
    (255, 80,  80),
    (80,  80,  255),
    (80,  255, 80),
    (255, 200, 0),
    (200, 0,   255),
    (0,   200, 255),
]

app = FastAPI(title="PCB Defect Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

def get_model():
    global model
    if model is None:
        if not WEIGHTS.exists():
            return None
        model = YOLO(str(WEIGHTS))
    return model


def run_inference(img_bytes: bytes):
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image.")

    m = get_model()
    detections = []

    if m is None:
        # Mock mode — fixed fake boxes for UI testing
        h, w = img.shape[:2]
        mock = [
            (0, 0.91, [50,  50,  120, 110]),
            (2, 0.87, [200, 150, 280, 210]),
            (5, 0.76, [350, 300, 410, 360]),
        ]
        for cls_id, conf, (x1, y1, x2, y2) in mock:
            x1 = min(x1, w-2); x2 = min(x2, w-1)
            y1 = min(y1, h-2); y2 = min(y2, h-1)
            label = CLASSES[cls_id]
            color = COLORS[cls_id]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf:.2f} [MOCK]"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(img, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            detections.append({"class": label, "confidence": conf, "bbox": [x1, y1, x2, y2]})
    else:
        results = m(img, verbose=False, conf=0.1, iou=0.3)[0]
        for box in results.boxes:
            cls_id  = int(box.cls[0])
            conf    = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label   = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
            color   = COLORS[cls_id % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(img, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            detections.append({"class": label, "confidence": round(conf, 4), "bbox": [x1, y1, x2, y2]})

    _, buf = cv2.imencode(".jpg", img)
    img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return {"detections": detections, "image": img_b64}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/detect")
async def detect_file(file: UploadFile = File(...)):
    img_bytes = await file.read()
    return run_inference(img_bytes)


class UrlRequest(BaseModel):
    url: str


@app.post("/detect-url")
def detect_url(req: UrlRequest):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        request = urllib.request.Request(req.url, headers=headers)
        with urllib.request.urlopen(request, timeout=10) as resp:
            img_bytes = resp.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {e}")
    return run_inference(img_bytes)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
