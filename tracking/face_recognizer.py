from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import Config, get_config
from utils.logger import get_logger

logger = get_logger(__name__)

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)


@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in image coordinates
    score: float
    raw_face: np.ndarray  # 15-element YuNet row in image coordinates
    embedding: Optional[np.ndarray] = None  # Unit-normalized 128-D SFace embedding
    aligned_face: Optional[np.ndarray] = None


@dataclass
class EnrolledEmployee:
    employee_code: str
    name: str
    role: str = "sales_person"
    department: Optional[str] = None
    embeddings: List[np.ndarray] = field(default_factory=list)
    face_image_path: Optional[str] = None
    sample_images: List[str] = field(default_factory=list)
    is_active: bool = True
    last_seen: Optional[datetime] = None


@dataclass
class EmployeeMatch:
    employee_code: str
    name: str
    role: str
    department: Optional[str]
    similarity: float
    face_box: Tuple[int, int, int, int]
    embedding: np.ndarray


def _normalize_embedding(vec: np.ndarray) -> np.ndarray:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm > 1e-6:
        return flat / norm
    return flat


class FaceRecognizer:
    """
    Thread-safe face detection and facial identity embedding extractor powered by
    OpenCV YuNet (detection + 5-point landmarks) and SFace (128-D recognition embeddings).
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        self.fcfg = self.config.face_recognition
        self._yunet: Optional[Any] = None
        self._sface: Optional[Any] = None
        self._det_lock = threading.Lock()
        self._rec_lock = threading.Lock()
        self._init_models()

    def _download_if_missing(self, path: Path, url: str, label: str) -> bool:
        if path.exists() and path.stat().st_size > 1024:
            return True
        if not self.fcfg.auto_download_model:
            return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading %s model to %s ...", label, path)
            urllib.request.urlretrieve(url, str(path))
            return path.exists() and path.stat().st_size > 1024
        except Exception as exc:
            logger.warning("Failed to download %s model (%s): %s", label, url, exc)
            return False

    def _init_models(self) -> None:
        if not self.fcfg.enabled:
            logger.info("Face recognition disabled in config.")
            return

        det_path = self.config.face_detector_file
        rec_path = self.config.face_recognizer_file

        self._download_if_missing(det_path, YUNET_MODEL_URL, "YuNet face detector")
        self._download_if_missing(rec_path, SFACE_MODEL_URL, "SFace face recognizer")

        try:
            if det_path.exists() and hasattr(cv2, "FaceDetectorYN"):
                self._yunet = cv2.FaceDetectorYN.create(
                    model=str(det_path),
                    config="",
                    input_size=(320, 320),
                    score_threshold=float(self.fcfg.detection_score_threshold),
                    nms_threshold=0.3,
                    top_k=5000,
                )
                logger.info("YuNet face detector loaded from %s", det_path.name)
            else:
                logger.warning("YuNet model unavailable at %s", det_path)
        except Exception as exc:
            logger.warning("Failed to initialize YuNet detector: %s", exc)
            self._yunet = None

        try:
            if rec_path.exists() and hasattr(cv2, "FaceRecognizerSF"):
                self._sface = cv2.FaceRecognizerSF.create(
                    model=str(rec_path),
                    config="",
                )
                logger.info("SFace face recognizer loaded from %s", rec_path.name)
            else:
                logger.warning("SFace model unavailable at %s", rec_path)
        except Exception as exc:
            logger.warning("Failed to initialize SFace recognizer: %s", exc)
            self._sface = None

    @property
    def is_ready(self) -> bool:
        return bool(self.fcfg.enabled and self._yunet is not None and self._sface is not None)

    @property
    def has_detector(self) -> bool:
        return bool(self.fcfg.enabled and self._yunet is not None)

    @property
    def status_label(self) -> str:
        if not self.fcfg.enabled:
            return "Disabled"
        if self._yunet is not None and self._sface is not None:
            return "YuNet + SFace Ready"
        if self._yunet is not None:
            return "YuNet Detector Only (SFace missing)"
        return "Models Unavailable"

    def detect_faces(
        self,
        image: np.ndarray,
        min_score: Optional[float] = None,
        extract_embeddings: bool = True,
        upscale_small: bool = True,
    ) -> List[FaceDetection]:
        if not self.has_detector or image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        if h < 16 or w < 16:
            return []

        score_thr = float(min_score if min_score is not None else self.fcfg.detection_score_threshold)

        # Upscale small CCTV crops so YuNet can resolve smaller distant faces
        scale = 1.0
        work_img = image
        if upscale_small and min(h, w) < 120:
            scale = min(2.5, 160.0 / float(max(1, min(h, w))))
            if scale > 1.05:
                new_w = max(24, int(round(w * scale)))
                new_h = max(24, int(round(h * scale)))
                work_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        wh, ww = work_img.shape[:2]
        if wh < 20 or ww < 20:
            return []

        with self._det_lock:
            try:
                self._yunet.setInputSize((ww, wh))
                self._yunet.setScoreThreshold(score_thr)
                _, raw_faces = self._yunet.detect(work_img)
            except Exception as exc:
                logger.debug("YuNet detect error: %s", exc)
                return []

        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: List[FaceDetection] = []
        min_face_px = max(12, int(self.fcfg.min_face_size))

        for row in raw_faces:
            score = float(row[14]) if len(row) > 14 else float(row[4])
            if score < score_thr:
                continue

            orig_row = row.astype(np.float32).copy()
            if scale != 1.0:
                orig_row[:14] /= float(scale)

            fx, fy, fw, fh = (
                float(orig_row[0]),
                float(orig_row[1]),
                float(orig_row[2]),
                float(orig_row[3]),
            )
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w, int(round(fx + fw)))
            y2 = min(h, int(round(fy + fh)))

            if (x2 - x1) < min_face_px and (y2 - y1) < min_face_px:
                # Allow slightly smaller boxes if upscaled detection was confident
                if (x2 - x1) < 14 or (y2 - y1) < 14:
                    continue

            embedding: Optional[np.ndarray] = None
            aligned: Optional[np.ndarray] = None
            if extract_embeddings and self._sface is not None:
                with self._rec_lock:
                    try:
                        aligned = self._sface.alignCrop(work_img, row)
                        feat = self._sface.feature(aligned)
                        embedding = _normalize_embedding(feat)
                    except Exception as exc:
                        logger.debug("SFace extraction error: %s", exc)

            results.append(
                FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    score=score,
                    raw_face=orig_row,
                    embedding=embedding,
                    aligned_face=aligned,
                )
            )

        results.sort(key=lambda f: (f.score, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])), reverse=True)
        return results

    def extract_best_face(
        self,
        crop: np.ndarray,
        head_fraction: Optional[float] = 0.55,
        min_score: Optional[float] = None,
    ) -> Optional[FaceDetection]:
        """
        Extracts the highest-quality face + SFace embedding from a person crop or portrait image.
        Checks the head region first on full-body crops for speed and accuracy, with full-crop fallback.
        """
        if not self.has_detector or crop is None or crop.size == 0:
            return None

        h, w = crop.shape[:2]
        if head_fraction is not None and h > w * 1.15 and h >= 60:
            head_h = max(24, int(h * head_fraction))
            head_crop = crop[0:head_h, :]
            faces = self.detect_faces(head_crop, min_score=min_score, extract_embeddings=True)
            if faces:
                return faces[0]

        faces = self.detect_faces(crop, min_score=min_score, extract_embeddings=True)
        return faces[0] if faces else None

    @staticmethod
    def compute_similarity(emb1: Optional[np.ndarray], emb2: Optional[np.ndarray]) -> float:
        if emb1 is None or emb2 is None:
            return 0.0
        v1 = _normalize_embedding(emb1)
        v2 = _normalize_embedding(emb2)
        if v1.size == 0 or v2.size == 0 or v1.shape != v2.shape:
            return 0.0
        return float(np.clip(np.dot(v1, v2), -1.0, 1.0))

    @classmethod
    def compute_best_similarity(
        cls, emb: Optional[np.ndarray], templates: Sequence[np.ndarray]
    ) -> float:
        if emb is None or not templates:
            return 0.0
        best = -1.0
        v1 = _normalize_embedding(emb)
        for tmpl in templates:
            v2 = _normalize_embedding(tmpl)
            if v2.shape == v1.shape:
                sim = float(np.dot(v1, v2))
                if sim > best:
                    best = sim
        return max(0.0, min(1.0, best))


class EmployeeFaceRegistry:
    """
    Persistent registry of enrolled employees (Sales Agents / Staff) and their facial embeddings.
    Matches detected faces in live streams or recorded videos back to enrolled employees.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        db: Optional[Any] = None,
        recognizer: Optional[FaceRecognizer] = None,
    ) -> None:
        self.config = config or get_config()
        self.db = db
        self.recognizer = recognizer or FaceRecognizer(self.config)
        self._lock = threading.RLock()
        self._employees: Dict[str, EnrolledEmployee] = {}
        self.employees_dir = self.config.paths.employees
        self.employees_dir.mkdir(parents=True, exist_ok=True)
        if self.db is not None:
            self.reload()

    def reload(self) -> int:
        if self.db is None:
            return len(self._employees)
        rows = self.db.get_employees(active_only=False)
        loaded: Dict[str, EnrolledEmployee] = {}
        for row in rows:
            embs = [
                _normalize_embedding(np.asarray(e, dtype=np.float32))
                for e in (row.embeddings or [])
                if e
            ]
            loaded[row.employee_code] = EnrolledEmployee(
                employee_code=row.employee_code,
                name=row.name,
                role=row.role or "sales_person",
                department=row.department,
                embeddings=embs,
                face_image_path=row.face_image_path,
                sample_images=list(row.sample_images or []),
                is_active=bool(row.is_active),
                last_seen=row.last_seen,
            )
        with self._lock:
            self._employees = loaded
        logger.info("Loaded %d enrolled employee(s) into FaceRegistry.", len(loaded))
        return len(loaded)

    def list_employees(self, active_only: bool = False) -> List[EnrolledEmployee]:
        with self._lock:
            emps = list(self._employees.values())
        if active_only:
            emps = [e for e in emps if e.is_active]
        return sorted(emps, key=lambda e: e.employee_code)

    def get_employee(self, employee_code: str) -> Optional[EnrolledEmployee]:
        with self._lock:
            return self._employees.get(employee_code)

    def next_employee_code(self) -> str:
        if self.db is not None:
            return self.db.next_employee_code()
        with self._lock:
            codes = list(self._employees.keys())
        max_num = 0
        for code in codes:
            if code.upper().startswith("EMP-"):
                tail = code.split("-", 1)[1]
                if tail.isdigit():
                    max_num = max(max_num, int(tail))
        return f"EMP-{max_num + 1:03d}"

    def _save_face_crop(
        self, image: np.ndarray, face: Optional[FaceDetection], employee_code: str, suffix: str = ""
    ) -> str:
        h, w = image.shape[:2]
        if face is not None:
            x1, y1, x2, y2 = face.bbox
            pad_x = int((x2 - x1) * 0.25)
            pad_y = int((y2 - y1) * 0.25)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            crop = image[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                crop = image
        else:
            crop = image
        filename = f"{employee_code}{suffix}.jpg"
        path = self.employees_dir / filename
        cv2.imwrite(str(path), crop)
        return str(path)

    def enroll_employee(
        self,
        employee_code: str,
        name: str,
        image: np.ndarray,
        role: str = "sales_person",
        department: Optional[str] = None,
        append_sample: bool = False,
        min_score: float = 0.40,
    ) -> Tuple[bool, str, Optional[FaceDetection]]:
        employee_code = employee_code.strip().upper()
        name = name.strip()
        if not employee_code or not name:
            return False, "Employee code and name are required.", None
        if not self.recognizer.is_ready:
            return False, f"Face recognition engine not ready ({self.recognizer.status_label}).", None
        if image is None or image.size == 0:
            return False, "Invalid or empty image provided.", None

        faces = self.recognizer.detect_faces(
            image, min_score=min_score, extract_embeddings=True, upscale_small=True
        )
        if not faces or faces[0].embedding is None:
            return (
                False,
                "No clear face detected in this photo. Please upload or capture a clear front-facing photo.",
                None,
            )

        best_face = faces[0]
        emb = best_face.embedding
        ts_suffix = f"_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}" if append_sample else ""
        img_path = self._save_face_crop(image, best_face, employee_code, suffix=ts_suffix)

        with self._lock:
            existing = self._employees.get(employee_code)
            if append_sample and existing is not None:
                embs = list(existing.embeddings) + [emb]
                embs = embs[-10:]
                samples = list(existing.sample_images) + [img_path]
                samples = samples[-10:]
                primary_path = existing.face_image_path or img_path
                emp_obj = EnrolledEmployee(
                    employee_code=employee_code,
                    name=name or existing.name,
                    role=role or existing.role,
                    department=department if department is not None else existing.department,
                    embeddings=embs,
                    face_image_path=primary_path,
                    sample_images=samples,
                    is_active=True,
                    last_seen=existing.last_seen,
                )
            else:
                emp_obj = EnrolledEmployee(
                    employee_code=employee_code,
                    name=name,
                    role=role,
                    department=department,
                    embeddings=[emb],
                    face_image_path=img_path,
                    sample_images=[img_path],
                    is_active=True,
                )
            self._employees[employee_code] = emp_obj

        if self.db is not None:
            self.db.upsert_employee(
                employee_code=employee_code,
                name=emp_obj.name,
                role=emp_obj.role,
                department=emp_obj.department,
                embeddings=[e.tolist() for e in emp_obj.embeddings],
                face_image_path=emp_obj.face_image_path,
                sample_images=emp_obj.sample_images,
                is_active=True,
            )

        logger.info(
            "Enrolled employee %s (%s, role=%s, samples=%d, face_score=%.2f).",
            employee_code,
            emp_obj.name,
            emp_obj.role,
            len(emp_obj.embeddings),
            best_face.score,
        )
        return (
            True,
            f"Enrolled {emp_obj.name} ({employee_code}) · {len(emp_obj.embeddings)} face sample(s) · Det conf {best_face.score:.0%}",
            best_face,
        )

    def enroll_from_embeddings(
        self,
        employee_code: str,
        name: str,
        embeddings: Sequence[np.ndarray],
        role: str = "sales_person",
        department: Optional[str] = None,
        source_image: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        employee_code = employee_code.strip().upper()
        name = name.strip()
        clean_embs = [_normalize_embedding(e) for e in embeddings if e is not None and e.size > 0]
        if not employee_code or not name:
            return False, "Employee code and name are required."
        if not clean_embs:
            if source_image is not None:
                ok, msg, _ = self.enroll_employee(
                    employee_code=employee_code,
                    name=name,
                    image=source_image,
                    role=role,
                    department=department,
                )
                return ok, msg
            return False, "No face embedding captured for this person yet."

        img_path = None
        if source_image is not None and source_image.size > 0:
            img_path = self._save_face_crop(source_image, None, employee_code)

        with self._lock:
            emp_obj = EnrolledEmployee(
                employee_code=employee_code,
                name=name,
                role=role,
                department=department,
                embeddings=list(clean_embs[-10:]),
                face_image_path=img_path,
                sample_images=[img_path] if img_path else [],
                is_active=True,
            )
            self._employees[employee_code] = emp_obj

        if self.db is not None:
            self.db.upsert_employee(
                employee_code=employee_code,
                name=name,
                role=role,
                department=department,
                embeddings=[e.tolist() for e in emp_obj.embeddings],
                face_image_path=img_path,
                sample_images=emp_obj.sample_images,
                is_active=True,
            )
        return True, f"Enrolled {name} ({employee_code}) using {len(emp_obj.embeddings)} captured face embedding(s)."

    def update_employee_metadata(
        self,
        employee_code: str,
        name: str,
        role: str,
        department: Optional[str] = None,
        is_active: bool = True,
    ) -> bool:
        with self._lock:
            emp = self._employees.get(employee_code)
            if emp is None:
                return False
            emp.name = name.strip() or emp.name
            emp.role = role
            emp.department = department
            emp.is_active = is_active
        if self.db is not None:
            self.db.upsert_employee(
                employee_code=employee_code,
                name=emp.name,
                role=emp.role,
                department=emp.department,
                is_active=is_active,
            )
        return True

    def remove_employee(self, employee_code: str) -> bool:
        with self._lock:
            existed = self._employees.pop(employee_code, None) is not None
        if self.db is not None:
            existed = self.db.delete_employee(employee_code) or existed
        return existed

    def match_embedding(
        self,
        embedding: Optional[np.ndarray],
        face_box: Tuple[int, int, int, int] = (0, 0, 0, 0),
        threshold: Optional[float] = None,
    ) -> Optional[EmployeeMatch]:
        if embedding is None or embedding.size == 0:
            return None
        thr = float(
            threshold
            if threshold is not None
            else self.config.face_recognition.employee_cosine_threshold
        )

        with self._lock:
            candidates = [e for e in self._employees.values() if e.is_active and e.embeddings]

        best_emp: Optional[EnrolledEmployee] = None
        best_sim = -1.0
        for emp in candidates:
            sim = self.recognizer.compute_best_similarity(embedding, emp.embeddings)
            if sim > best_sim:
                best_sim = sim
                best_emp = emp

        if best_emp is not None and best_sim >= thr:
            return EmployeeMatch(
                employee_code=best_emp.employee_code,
                name=best_emp.name,
                role=best_emp.role,
                department=best_emp.department,
                similarity=best_sim,
                face_box=face_box,
                embedding=embedding,
            )
        return None

    def identify_crop(
        self,
        crop: np.ndarray,
        threshold: Optional[float] = None,
        head_fraction: Optional[float] = 0.55,
    ) -> Tuple[Optional[FaceDetection], Optional[EmployeeMatch]]:
        face = self.recognizer.extract_best_face(crop, head_fraction=head_fraction)
        if face is None or face.embedding is None:
            return face, None
        match = self.match_embedding(face.embedding, face_box=face.bbox, threshold=threshold)
        return face, match
