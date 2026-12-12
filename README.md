# DeepPCB Defect Detector

DeepPCB Defect Detector is an end-to-end PCB visual inspection system that detects six printed circuit board defect types. It uses YOLOv8 for object detection, FastAPI for inference, and a responsive browser interface for uploading images or submitting image URLs.

The project includes dataset preparation scripts, YOLO training configuration and weights, a live detection API, an interactive detector page, and model performance charts.

## Detected Defects

| Class | Defect |
|---|---|
| 0 | Open |
| 1 | Short |
| 2 | Mouse bite |
| 3 | Spur |
| 4 | Copper |
| 5 | Pin-hole |

## Dataset

This project is based on the **DeepPCB dataset**, provided by the project's dataset source:

- **Dataset link:** <https://github.com/tangsanli5201>

The repository currently contains a prepared YOLO dataset:

- Training: 1,000 images
- Validation: 500 images
- Image size: 640 x 640
- Format: YOLO bounding-box text labels
- Dataset configuration: [yolo_dataset/pcb.yaml](yolo_dataset/pcb.yaml)

The original dataset layout is converted with [backend/prepare_yolo.py](backend/prepare_yolo.py). It reads DeepPCB annotations and copies the test PCB images into the YOLO image directories.

## Features

- Detect defects from a local image upload
- Detect defects from an image URL
- Draw bounding boxes and confidence labels on detected defects
- View detection counts by defect class
- Switch between file upload and URL modes in the frontend
- Review training and validation charts
- Run with a trained YOLO model or automatically use a UI mock if weights are unavailable

## Project Structure

```text
DeepPCB/
├── backend/
│   ├── main.py                 # FastAPI inference API
│   ├── prepare_yolo.py         # Converts DeepPCB annotations to YOLO format
│   ├── train.py                # YOLOv8 training script
│   ├── requirements.txt        # Backend dependencies
│   └── runs/runs/pcb_defect/   # Training results and model weights
├── frontend/
│   ├── index.html              # PCB defect detector interface
│   └── performance.html        # Model performance charts
├── yolo_dataset/
│   ├── images/train/           # Training images
│   ├── images/val/             # Validation images
│   ├── labels/train/           # YOLO training labels
│   ├── labels/val/             # YOLO validation labels
│   └── pcb.yaml                # YOLO dataset configuration
├── evaluation/                 # DeepPCB evaluation scripts and ground truth
└── fig/                        # Project reference images
```

## Requirements

- Python 3.9 or later
- pip
- A modern web browser

Python dependencies are listed in [backend/requirements.txt](backend/requirements.txt):

- Ultralytics YOLO
- FastAPI
- Uvicorn
- OpenCV
- NumPy
- python-multipart

## Installation

Clone the repository:

```powershell
git clone https://github.com/tangsanli5201/DeepPCB.git
cd DeepPCB
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

## Run the Detector

Start the FastAPI server from the backend directory:

```powershell
cd backend
python main.py
```

The API will be available at:

- UI/API host: <http://127.0.0.1:8000>
- Health endpoint: <http://127.0.0.1:8000/health>
- API documentation: <http://127.0.0.1:8000/docs>

The backend loads weights from:

```text
backend/runs/runs/pcb_defect/weights/best.pt
```

If the weights are missing, the backend returns clearly marked mock detections so that the interface can still be tested.

Serve the frontend from the repository root:

```powershell
python -m http.server 5500 --directory frontend
```

Open <http://127.0.0.1:5500/index.html>.

The browser interface sends detection requests to `http://127.0.0.1:8000`.

## API

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### Detect From an Upload

```http
POST /detect
Content-Type: multipart/form-data
```

The `file` field must contain an image.

### Detect From a URL

```http
POST /detect-url
Content-Type: application/json
```

```json
{
  "url": "https://example.com/pcb-image.jpg"
}
```

Both detection endpoints return a JPEG image encoded as a Base64 string and a list of detections:

```json
{
  "detections": [
    {
      "class": "open",
      "confidence": 0.91,
      "bbox": [50, 50, 120, 110]
    }
  ],
  "image": "BASE64_ENCODED_JPEG"
}
```

## Prepare and Train

The dataset preparation script expects the original dataset to be located at `../PCBData` relative to `backend/`.

From the backend directory:

```powershell
cd backend
python prepare_yolo.py
python train.py
```

Training uses YOLOv8 Nano for 50 epochs with:

- Image size: 640
- Batch size: 16
- Dataset: `yolo_dataset/pcb.yaml`

The expected best weight output is:

```text
backend/runs/runs/pcb_defect/weights/best.pt
```

## Model Performance

The latest training run includes:

- Precision-recall curve
- F1 curve
- Confusion matrix
- Training and validation metrics
- Training label distribution

Open [frontend/performance.html](frontend/performance.html) after serving the frontend, or navigate to the **Model Performance** page from the detector UI.

The saved training run includes 50 epochs of metrics in [backend/runs/runs/pcb_defect/results.csv](backend/runs/runs/pcb_defect/results.csv).

## Evaluation

The [evaluation/](evaluation/) directory contains scripts and instructions for running the supplied DeepPCB evaluation workflow. Ground truth is provided in `evaluation/gt.zip`, and results can be checked with the standalone evaluation script as described in [evaluation/readme.txt](evaluation/readme.txt).

## Usage Tips

- Use a clear, well-lit PCB image for the best visual inspection results.
- The URL endpoint requires direct access to a publicly reachable image URL.
- Detection confidence can vary when the image differs substantially from the training data.
- Keep the backend running while using the frontend.

## License

No project license is currently included in this repository. Review the dataset source and applicable upstream licenses before commercial use or redistribution.
