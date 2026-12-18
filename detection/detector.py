import os
import time
import cv2
import requests
from pathlib import Path
from typing import List, Optional

import numpy as np
from config import Config, get_config
from detection.detections import Detections
from utils.logger import get_logger

logger = get_logger(__name__)


def resolve_device(requested: str) -> str:
    requested = (requested or "auto").lower()
    if requested != "auto":
        if "cuda" in requested:
            try:
                import torch
                if not torch.cuda.is_available():
                    logger.warning("CUDA device '%s' requested but not available locally; falling back to CPU.", requested)
                    return "cpu"
            except Exception:
                return "cpu"
        return requested
    try:
        # pyrefly: ignore [missing-import]
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        logger.debug("Torch unavailable during device resolution; using CPU.")
    return "cpu"


class YOLODetector:
    def __init__(self, config: Optional[Config] = None, autoload: bool = True) -> None:
        self.config = config or get_config()
        self.det_cfg = self.config.detection
        self.device: str = resolve_device(self.det_cfg.device)
        self._model = None
        self._class_names: dict[int, str] = dict(self.det_cfg.class_names)
        
        # Remote GPU configuration
        self.remote_endpoint: Optional[str] = (
            self.det_cfg.remote_endpoint
            or os.environ.get("GPU_ENDPOINT_URL")
            or os.environ.get("CAFE_DETECTION_REMOTE_ENDPOINT")
        )
        if self.remote_endpoint:
            self.remote_endpoint = self.remote_endpoint.strip()
            if not self.remote_endpoint.endswith("/detect") and not self.remote_endpoint.endswith("/predict"):
                self.remote_endpoint = self.remote_endpoint.rstrip("/") + "/detect"
            logger.info("YOLODetector configured with Remote GPU Endpoint: %s", self.remote_endpoint)

        self._session: Optional[requests.Session] = None
        self._remote_failed_count: int = 0

        if autoload and not self.remote_endpoint:
            self.load()


    def _resolve_weights(self) -> str:
        local = self.config.model_file
        if local.exists():
            logger.info("Using local weights: %s", local)
            return str(local)
        logger.info(
            "Local weights %s not found; ultralytics will resolve/download %r.",
            local,
            self.det_cfg.model_path,
        )
        return self.det_cfg.model_path

    def load(self) -> "YOLODetector":
        if self._model is not None:
            return self
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for detection. Install it with "
                "`pip install ultralytics`."
            ) from exc

        weights = self._resolve_weights()
        logger.info("Loading YOLO model %r on device=%s ...", weights, self.device)
        model = YOLO(weights)
        try:
            model.to(self.device)
        except Exception:
            logger.warning("Could not move model to %s; falling back to CPU.", self.device)
            self.device = "cpu"
            model.to("cpu")

        self._model = model
        model_names = getattr(model, "names", None)
        if isinstance(model_names, dict):
            merged = {int(k): str(v) for k, v in model_names.items()}
            merged.update(self._class_names)
            self._class_names = merged

        self._cache_downloaded_weights(weights)
        logger.info("Model loaded (%d classes).", len(self._class_names))
        return self

    def _cache_downloaded_weights(self, weights: str) -> None:
        target = self.config.model_file
        if target.exists():
            return
        candidate = Path(weights)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate.name
        if candidate.exists() and candidate.resolve() != target.resolve():
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                candidate.replace(target)
                logger.info("Cached weights to %s", target)
            except OSError as exc:
                logger.debug("Could not cache weights to models/: %s", exc)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._class_names)


    def _run_inference(self, frame: np.ndarray, persist: bool, use_tracker: bool):
        assert self._model is not None
        classes: List[int] = self.det_cfg.target_classes if (self.det_cfg.target_classes is not None and len(self.det_cfg.target_classes) > 0) else [0]
        common = dict(
            conf=self.det_cfg.confidence,
            iou=self.det_cfg.iou,
            imgsz=self.det_cfg.image_size,
            max_det=self.det_cfg.max_detections,
            classes=classes,
            device=self.device,
            verbose=False,
        )
        if self.det_cfg.quantize_precision or ("cuda" in str(self.device).lower() and self.device != "cpu"):
            common["quantize"] = True
        if use_tracker:
            tracker_cfg = f"{self.config.tracking.tracker}.yaml"
            return self._model.track(frame, persist=persist, tracker=tracker_cfg, **common)
        return self._model.predict(frame, **common)

    def _get_session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=10,
                pool_maxsize=20,
                max_retries=1,
            )
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)
        return self._session

    def check_remote_health(self) -> bool:
        """Pings the remote GPU server home or status endpoint to verify connectivity."""
        if not self.remote_endpoint:
            return False
        try:
            base_url = self.remote_endpoint.rsplit("/", 1)[0]
            session = self._get_session()
            resp = session.get(f"{base_url}/", timeout=3.0)
            if resp.status_code == 200:
                logger.info("Remote GPU server ping successful: %s", resp.json())
                return True
        except Exception as exc:
            logger.warning("Remote GPU health check failed: %s", exc)
        return False

    def _predict_remote(self, frame: np.ndarray) -> Optional[Detections]:
        if not self.remote_endpoint:
            return None
        try:
            success, encoded_img = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not success:
                logger.warning("Failed to encode frame for remote GPU inference.")
                return None

            session = self._get_session()
            timeout = getattr(self.det_cfg, "remote_timeout", 6.0)
            files = {"file": ("frame.jpg", encoded_img.tobytes(), "image/jpeg")}
            params = {
                "confidence": float(self.det_cfg.confidence),
                "conf": float(self.det_cfg.confidence),
                "iou": float(getattr(self.det_cfg, "iou", 0.45)),
                "imgsz": int(self.det_cfg.image_size),
            }

            resp = session.post(self.remote_endpoint, files=files, params=params, timeout=timeout)
            if resp.status_code != 200:
                if self._remote_failed_count < 3:
                    logger.warning("Remote GPU returned HTTP %s: %s", resp.status_code, resp.text[:200])
                    self._remote_failed_count += 1
                return None

            data = resp.json()
            if self._remote_failed_count > 0:
                logger.info("Remote GPU inference connection restored.")
            self._remote_failed_count = 0

            xyxy_list = []
            conf_list = []
            cls_list = []

            # Format A: Columnar layout {"boxes": [...], "conf": [...], "class_id": [...]}
            if "boxes" in data and isinstance(data["boxes"], list):
                raw_boxes = data["boxes"]
                raw_confs = data.get("conf", data.get("confidence", []))
                raw_classes = data.get("class_id", data.get("classes", []))
                for i, b in enumerate(raw_boxes):
                    if isinstance(b, (list, tuple)) and len(b) >= 4:
                        xyxy_list.append([float(c) for c in b[:4]])
                        c_val = float(raw_confs[i]) if (isinstance(raw_confs, (list, tuple)) and i < len(raw_confs)) else 1.0
                        cls_val = int(raw_classes[i]) if (isinstance(raw_classes, (list, tuple)) and i < len(raw_classes)) else 0
                        conf_list.append(c_val)
                        cls_list.append(cls_val)
            else:
                # Format B: List of detections / objects
                boxes_raw = data.get("detections", data.get("predictions", []))
                if isinstance(boxes_raw, list):
                    for item in boxes_raw:
                        if isinstance(item, dict):
                            bbox = item.get("bbox") or item.get("box") or item.get("xyxy")
                            conf = float(item.get("confidence", item.get("conf", 1.0)))
                            cls_id = int(item.get("class_id", item.get("class", 0)))
                        elif isinstance(item, (list, tuple)) and len(item) >= 4:
                            bbox = item[:4]
                            conf = float(item[4]) if len(item) > 4 else 1.0
                            cls_id = int(item[5]) if len(item) > 5 else 0
                        else:
                            continue

                        if bbox and len(bbox) == 4:
                            xyxy_list.append([float(c) for c in bbox])
                            conf_list.append(conf)
                            cls_list.append(cls_id)

            if not xyxy_list:
                return Detections.empty(class_names=self._class_names)

            return Detections.filter_human_boxes(
                np.array(xyxy_list, dtype=np.float32),
                np.array(conf_list, dtype=np.float32),
                np.array(cls_list, dtype=np.int32),
                class_names=self._class_names,
                min_aspect_ratio=float(getattr(self.det_cfg, "min_aspect_ratio", 0.45)),
                max_aspect_ratio=float(getattr(self.det_cfg, "max_aspect_ratio", 4.2)),
                min_height_px=int(getattr(self.det_cfg, "min_height_px", 24)),
                min_area_px=int(getattr(self.det_cfg, "min_area_px", 500)),
            )
        except Exception as exc:
            if self._remote_failed_count < 3:
                logger.warning("Remote GPU inference request failed (%s). Falling back to local model.", exc)
                self._remote_failed_count += 1
            return None

    def predict(self, frame: np.ndarray) -> Detections:
        if self.remote_endpoint:
            remote_res = self._predict_remote(frame)
            if remote_res is not None:
                return remote_res

        if self._model is None:
            self.load()
        results = self._run_inference(frame, persist=False, use_tracker=False)
        result = results[0]
        return Detections.from_ultralytics(
            result,
            class_names=self._class_names,
            min_aspect_ratio=float(getattr(self.det_cfg, "min_aspect_ratio", 0.45)),
            max_aspect_ratio=float(getattr(self.det_cfg, "max_aspect_ratio", 4.2)),
            min_height_px=int(getattr(self.det_cfg, "min_height_px", 24)),
            min_area_px=int(getattr(self.det_cfg, "min_area_px", 500)),
        )

    def predict_tracked(self, frame: np.ndarray, persist: bool = True) -> Detections:
        if self.remote_endpoint:
            remote_res = self._predict_remote(frame)
            if remote_res is not None:
                return remote_res

        if self._model is None:
            self.load()
        results = self._run_inference(frame, persist=persist, use_tracker=True)
        result = results[0]
        return Detections.from_ultralytics(
            result,
            class_names=self._class_names,
            min_aspect_ratio=float(getattr(self.det_cfg, "min_aspect_ratio", 0.45)),
            max_aspect_ratio=float(getattr(self.det_cfg, "max_aspect_ratio", 4.2)),
            min_height_px=int(getattr(self.det_cfg, "min_height_px", 24)),
            min_area_px=int(getattr(self.det_cfg, "min_area_px", 500)),
        )


    def warmup(self, image_size: Optional[int] = None) -> float:
        size = image_size or self.det_cfg.image_size
        blank = np.zeros((size, size, 3), dtype=np.uint8)
        start = time.perf_counter()
        self.predict(blank)
        elapsed = time.perf_counter() - start
        logger.info("Warmup complete in %.3fs (device=%s).", elapsed, self.device)
        return elapsed
