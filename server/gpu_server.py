"""
GPU Inference Server for CafeAnalytics & Computer Vision Projects.
Runs on NVIDIA A100 GPU server with FastAPI and Ultralytics YOLO.
Exposes endpoints for high-speed remote detection.
"""

import io
import time
from typing import List, Optional

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

app = FastAPI(
    title="GPU Inference API",
    description="High-performance A100 GPU inference for object detection and tracking.",
    version="0.2.0",
)

# Enable CORS for external access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Initializing GPU Inference Server on device: {DEVICE}")

# Load YOLO model onto the A100 GPU
MODEL_NAME = "yolo11l.pt"
print(f"Loading {MODEL_NAME} onto {DEVICE}...")
model = YOLO(MODEL_NAME).to(DEVICE)
print("Model ready for inference.")


@app.get("/")
def home():
    return {
        "status": "online",
        "service": "GPU Inference API",
        "device": DEVICE,
        "model": MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
    }


@app.get("/gpu-status")
def gpu_status():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        alloc = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
        reserved = round(torch.cuda.memory_reserved(0) / (1024**2), 2)
        total = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2)
        return {
            "status": "active",
            "gpu_name": gpu_name,
            "memory_allocated_mb": alloc,
            "memory_reserved_mb": reserved,
            "memory_total_mb": total,
            "memory_free_mb": total - alloc,
        }
    return {
        "status": "cpu_only",
        "message": "NVIDIA CUDA is not available on this host.",
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.28, ge=0.01, le=1.0),
    imgsz: int = Query(1280),
    classes: Optional[str] = Query("0"),  # 0 = person
):
    """
    Run YOLO object detection on uploaded image/frame using the A100 GPU.
    Returns detected bounding boxes in [x1, y1, x2, y2] format with confidence scores.
    """
    try:
        start_time = time.perf_counter()
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        target_classes = [int(c.strip()) for c in classes.split(",") if c.strip().isdigit()]

        results = model.predict(
            image,
            conf=confidence,
            imgsz=imgsz,
            classes=target_classes if target_classes else [0],
            device=DEVICE,
            quantize=True if "cuda" in DEVICE else False,
            verbose=False,
        )

        boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for b in results[0].boxes:
                xyxy = b.xyxy[0].tolist()
                conf = float(b.conf[0])
                cls = int(b.cls[0])
                boxes.append({
                    "bbox": [round(float(c), 2) for c in xyxy],
                    "confidence": round(conf, 4),
                    "class_id": cls,
                    "label": model.names.get(cls, "person"),
                })

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return {
            "status": "success",
            "latency_ms": elapsed_ms,
            "detections": boxes,
            "count": len(boxes),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("gpu_server:app", host="0.0.0.0", port=8000, reload=False)
