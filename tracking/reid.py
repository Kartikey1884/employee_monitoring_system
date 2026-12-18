from __future__ import annotations
# pyrefly: ignore [missing-import]
import torch
import base64
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
# pyrefly: ignore [missing-import]
import torchvision.models as models
# pyrefly: ignore [missing-import]
import torchvision.transforms as transforms 

import cv2
import numpy as np

from config import Config, get_config
from tracking.face_recognizer import EmployeeFaceRegistry, EmployeeMatch, FaceDetection, FaceRecognizer
from utils.logger import get_logger
from utils.timeutils import utcnow

logger = get_logger(__name__)


from tracking.llm_person_profiler import LLMPersonProfiler, PersonSemanticProfile, LLMReIDDecision


@dataclass
class ClothingSignature:
    upper_hist: np.ndarray  # HSV color histogram of upper body (shirt/top)
    lower_hist: np.ndarray  # HSV color histogram of lower body (pants/bottom)
    full_color: np.ndarray  # Full body color feature
    deep_embedding: np.ndarray  # Deep neural feature
    composite: np.ndarray  # Full combined normalized vector


@dataclass
class GlobalPerson:
    global_id: str
    person_number: int
    display_name: str
    role: str = "visitor"  # "visitor" or "sales_person"
    embedding: Optional[np.ndarray] = None  # Primary representative embedding
    embeddings: List[np.ndarray] = field(default_factory=list)  # Multi-view memory bank (up to 12 templates)
    face_embedding: Optional[np.ndarray] = None  # Representative 128-D SFace embedding
    face_embeddings: List[np.ndarray] = field(default_factory=list)  # Multi-view face templates
    employee_code: Optional[str] = None  # Matched enrolled employee ID (e.g. EMP-001)
    face_confidence: float = 0.0
    face_box_last: Optional[Tuple[int, int, int, int]] = None  # Latest face bbox in frame coords
    clothing_signatures: List[ClothingSignature] = field(default_factory=list)  # Clothing memory bank
    semantic_profile: Optional[PersonSemanticProfile] = None  # LLM extracted persona and clothing profile
    llm_reasoning: str = ""  # Latest LLM decision reasoning
    first_seen: datetime = field(default_factory=utcnow)
    last_seen: datetime = field(default_factory=utcnow)
    total_dwell_seconds: float = 0.0
    visit_count: int = 1
    is_active: bool = True
    current_track_id: Optional[int] = None
    created_track_id: Optional[int] = None
    last_active_timestamp: Optional[datetime] = None
    thumbnail_path: Optional[str] = None
    thumbnail_base64: Optional[str] = None
    thumbnail_quality: float = 0.0
    frames_tracked: int = 0

    def add_feature_template(self, signature: ClothingSignature, max_templates: int = 12) -> None:
        """Adds an appearance template to the person's memory bank."""
        self.clothing_signatures.append(signature)
        self.embeddings.append(signature.composite)
        if len(self.clothing_signatures) > max_templates:
            self.clothing_signatures.pop(0)
        if len(self.embeddings) > max_templates:
            self.embeddings.pop(0)

        # Update representative embedding with running average
        if self.embedding is None:
            self.embedding = signature.composite.copy()
        else:
            updated = 0.85 * self.embedding + 0.15 * signature.composite
            norm = np.linalg.norm(updated)
            if norm > 1e-6:
                self.embedding = updated / norm

    def add_face_embedding(self, embedding: Optional[np.ndarray], max_templates: int = 8) -> None:
        """Adds a normalized facial embedding to the person's facial memory bank."""
        if embedding is None or embedding.size == 0:
            return
        flat = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(flat))
        if norm <= 1e-6:
            return
        unit = flat / norm
        self.face_embeddings.append(unit)
        if len(self.face_embeddings) > max_templates:
            self.face_embeddings.pop(0)

        if self.face_embedding is None:
            self.face_embedding = unit.copy()
        else:
            updated = 0.80 * self.face_embedding + 0.20 * unit
            u_norm = float(np.linalg.norm(updated))
            if u_norm > 1e-6:
                self.face_embedding = updated / u_norm

    def update_dwell(self, current_ts: datetime) -> None:
        if self.last_active_timestamp is not None:
            delta = (current_ts - self.last_active_timestamp).total_seconds()
            if 0.0 < delta < 10.0:  # Valid continuous step
                self.total_dwell_seconds += delta
        self.last_active_timestamp = current_ts
        self.last_seen = current_ts
        self.is_active = True
        self.frames_tracked += 1

    def mark_left(self) -> None:
        self.is_active = False
        self.current_track_id = None
        self.last_active_timestamp = None

    def to_dict(self) -> dict:
        return {
            "global_id": self.global_id,
            "person_number": self.person_number,
            "display_name": self.display_name,
            "role": self.role,
            "employee_code": self.employee_code,
            "face_confidence": round(self.face_confidence, 3),
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "total_dwell_seconds": round(self.total_dwell_seconds, 1),
            "visit_count": self.visit_count,
            "is_active": self.is_active,
            "current_track_id": self.current_track_id,
            "thumbnail_path": self.thumbnail_path,
            "ai_persona": self.semantic_profile.persona_summary if self.semantic_profile else "Visitor",
            "semantic_profile": self.semantic_profile.to_dict() if self.semantic_profile else None,
            "llm_reasoning": self.llm_reasoning,
        }


def _compute_crop_quality(crop: np.ndarray) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    h, w = crop.shape[:2]
    if h < 35 or w < 25:
        return 0.0
    aspect = h / max(w, 1)
    # Give higher scores to full-body standing/sitting aspect ratios (> 1.4)
    aspect_score = min(aspect / 1.8, 1.0) if aspect >= 1.0 else (aspect * 0.4)
    size_score = min((h * w) / (180 * 70), 1.0)
    return float(size_score * 0.6 + aspect_score * 0.4)


class ReIDFeatureExtractor:
    """Extracts discriminative multi-region clothing & deep appearance embeddings from person image crops."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        self.reid_cfg = self.config.reid
        self._torch_model = None
        self._torch_transforms = None
        self._device = "cpu"
        try:
            
            if torch.cuda.is_available() and getattr(self.config.detection, "device", "auto") != "cpu":
                self._device = "cuda:0"
        except Exception:
            self._device = "cpu"
        self._init_model()

    def _init_model(self) -> None:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=weights)
            model.classifier = torch.nn.Identity()
            model.eval()
            try:
                model.to(self._device)
            except Exception:
                self._device = "cpu"
                model.to("cpu")
            self._torch_model = model
            self._torch_transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((128, 64)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            logger.info("ReID PyTorch MobileNetV3 feature extractor loaded on %s.", self._device)
        except Exception as exc:
            logger.warning(
                "Could not initialize PyTorch ReID model (%s). Using spatial clothing color descriptor.",
                exc,
            )
            self._torch_model = None

    def _calc_hsv_hist(self, region: np.ndarray) -> np.ndarray:
        if region is None or region.size == 0:
            return np.zeros(32, dtype=np.float32)
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256])
        part = np.concatenate([h_hist.flatten(), s_hist.flatten(), v_hist.flatten()])
        norm = np.linalg.norm(part)
        return (part / norm) if norm > 1e-6 else np.zeros(32, dtype=np.float32)

    def extract_signature(self, crop: np.ndarray) -> Optional[ClothingSignature]:
        """Extracts complete clothing and appearance signature from a person crop."""
        if crop is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
            return None

        h, w = crop.shape[:2]
        
        # Center-weighted regions to minimize background noise
        x_min, x_max = int(w * 0.10), int(w * 0.90)
        if x_max <= x_min:
            x_min, x_max = 0, w

        # Upper Body (Shirt / Top): 12% to 52% height
        # Lower Body (Pants / Jeans / Bottom): 52% to 92% height
        upper_region = crop[int(h * 0.12) : int(h * 0.52), x_min:x_max]
        lower_region = crop[int(h * 0.52) : int(h * 0.92), x_min:x_max]
        full_region = crop[:, x_min:x_max]

        upper_hist = self._calc_hsv_hist(upper_region)
        lower_hist = self._calc_hsv_hist(lower_region)
        full_color = self._calc_hsv_hist(full_region)

        # Deep appearance feature from MobileNetV3
        deep_feat = np.zeros(576, dtype=np.float32)
        if self._torch_model is not None:
            try:
                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                tensor = self._torch_transforms(rgb_crop).unsqueeze(0).to(self._device)
                with torch.no_grad():
                    deep_raw = self._torch_model(tensor).cpu().numpy().flatten()
                norm = np.linalg.norm(deep_raw)
                if norm > 1e-6:
                    deep_feat = deep_raw / norm
            except Exception as exc:
                logger.debug("Torch feature inference exception: %s", exc)

        # Build composite feature: Upper Clothing (35%) + Lower Clothing (35%) + Deep Features (30%)
        composite = np.concatenate([
            upper_hist * 0.6,
            lower_hist * 0.6,
            full_color * 0.3,
            deep_feat * 0.45,
        ]).astype(np.float32)
        norm = np.linalg.norm(composite)
        if norm > 1e-6:
            composite = composite / norm

        return ClothingSignature(
            upper_hist=upper_hist,
            lower_hist=lower_hist,
            full_color=full_color,
            deep_embedding=deep_feat,
            composite=composite,
        )

    def extract(self, crop: np.ndarray) -> np.ndarray:
        sig = self.extract_signature(crop)
        if sig is None:
            return np.zeros(672, dtype=np.float32)
        return sig.composite

    @staticmethod
    def compute_similarity(sig1: ClothingSignature, sig2: ClothingSignature) -> float:
        """Computes a multi-parameter clothing and appearance similarity score."""
        upper_sim = float(np.dot(sig1.upper_hist, sig2.upper_hist))
        lower_sim = float(np.dot(sig1.lower_hist, sig2.lower_hist))
        full_color_sim = float(np.dot(sig1.full_color, sig2.full_color))
        deep_sim = float(np.dot(sig1.deep_embedding, sig2.deep_embedding)) if (
            np.linalg.norm(sig1.deep_embedding) > 0 and np.linalg.norm(sig2.deep_embedding) > 0
        ) else full_color_sim

        # Weighted multi-parameter score:
        # - Upper clothing match: 35%
        # - Lower clothing match: 35%
        # - Deep appearance / body shape match: 20%
        # - Full color palette match: 10%
        score = (0.35 * upper_sim) + (0.35 * lower_sim) + (0.20 * deep_sim) + (0.10 * full_color_sim)
        return max(0.0, min(1.0, score))


class PersonGallery:
    """Maintains unique registered persons with multi-view appearance memory banks and ReID."""

    def __init__(
        self,
        config: Optional[Config] = None,
        db: Optional[Any] = None,
        face_recognizer: Optional[FaceRecognizer] = None,
        employee_registry: Optional[EmployeeFaceRegistry] = None,
    ) -> None:
        self.config = config or get_config()
        self.db = db
        self.reid_cfg = self.config.reid
        self.face_cfg = self.config.face_recognition
        self.extractor = ReIDFeatureExtractor(self.config)
        self.similarity_threshold = self.reid_cfg.similarity_threshold
        self.momentum = self.reid_cfg.momentum

        self.face_recognizer = face_recognizer or FaceRecognizer(self.config)
        self.employee_registry = employee_registry or EmployeeFaceRegistry(
            self.config, db=self.db, recognizer=self.face_recognizer
        )

        self._persons: Dict[str, GlobalPerson] = {}
        self._track_to_global: Dict[int, str] = {}
        self._next_person_idx: int = 1
        self._sales_persons: set[str] = set()

        self.profiler = LLMPersonProfiler(self.config)
        self.llm_decisions: List[LLMReIDDecision] = []
        self.thumbnails_dir = self.config.paths.thumbnails
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    def reload_employees(self) -> int:
        count = self.employee_registry.reload()
        # Re-check active/existing gallery persons against updated employee registry
        for person in list(self._persons.values()):
            if person.face_embeddings:
                match = self.employee_registry.match_embedding(person.face_embeddings[-1])
                if match is not None:
                    self._apply_employee_match(person, match, utcnow())
        return count

    def _apply_employee_match(
        self,
        person: GlobalPerson,
        emp_match: EmployeeMatch,
        timestamp: datetime,
    ) -> None:
        person.employee_code = emp_match.employee_code
        person.display_name = emp_match.name
        person.face_confidence = max(person.face_confidence, float(emp_match.similarity))
        if self.face_cfg.auto_classify_employee:
            person.role = emp_match.role or "sales_person"
            if person.role == "sales_person":
                self._sales_persons.add(person.global_id)
        if person.semantic_profile is not None:
            person.semantic_profile.suggested_role = person.role

    def _find_person_by_employee_code(self, employee_code: str) -> Optional[GlobalPerson]:
        for person in self._persons.values():
            if person.employee_code == employee_code:
                return person
        return None

    def _merge_into_existing_person(
        self,
        target: GlobalPerson,
        source: GlobalPerson,
        track_id: int,
        timestamp: datetime,
    ) -> GlobalPerson:
        if target.global_id == source.global_id:
            return target

        # Only merge & remove `source` if `source` was provisionally created solely for this track.
        # If `source` is an already-established earlier person that this track was briefly mis-matched to
        # (e.g. while facing away), detach this track without deleting `source`'s history.
        is_provisional_for_track = (
            source.created_track_id == track_id and source.visit_count <= 1
        )
        if is_provisional_for_track:
            for sig in source.clothing_signatures:
                target.add_feature_template(sig)
            for femb in source.face_embeddings:
                target.add_face_embedding(femb, max_templates=self.face_cfg.max_embeddings_per_person)
            target.total_dwell_seconds += source.total_dwell_seconds
            target.frames_tracked += source.frames_tracked
            if source.first_seen < target.first_seen:
                target.first_seen = source.first_seen
            self._persons.pop(source.global_id, None)
            self._sales_persons.discard(source.global_id)
            logger.info(
                "Merged provisional %s into recognized employee %s (%s) on Track #%d.",
                source.global_id,
                target.global_id,
                target.employee_code,
                track_id,
            )
        else:
            source.mark_left()
            logger.info(
                "Rebound Track #%d from %s to recognized employee %s (%s).",
                track_id,
                source.global_id,
                target.global_id,
                target.employee_code,
            )

        if (timestamp - target.last_seen).total_seconds() >= 20.0:
            target.visit_count += 1
        target.is_active = True
        target.current_track_id = track_id
        target.face_box_last = source.face_box_last
        target.update_dwell(timestamp)
        self._track_to_global[track_id] = target.global_id
        return target

    @staticmethod
    def _face_box_to_frame(
        face_det: Optional[FaceDetection], x1: int, y1: int
    ) -> Optional[Tuple[int, int, int, int]]:
        if face_det is None:
            return None
        fx1, fy1, fx2, fy2 = face_det.bbox
        return (x1 + fx1, y1 + fy1, x1 + fx2, y1 + fy2)

    def designate_sales_person(self, global_id: str, is_sales: bool = True, name: Optional[str] = None) -> None:
        person = self._persons.get(global_id)
        if person is not None:
            if is_sales:
                person.role = "sales_person"
                if name:
                    person.display_name = name
                self._sales_persons.add(global_id)
            else:
                person.role = "visitor"
                if name:
                    person.display_name = name
                self._sales_persons.discard(global_id)
            logger.info("Person %s role updated to %s (%s).", global_id, person.role, person.display_name)

    def set_person_name(self, global_id: str, name: str) -> None:
        person = self._persons.get(global_id)
        if person is not None:
            person.display_name = name

    def get_person(self, global_id: str) -> Optional[GlobalPerson]:
        return self._persons.get(global_id)

    def get_by_track(self, track_id: int) -> Optional[GlobalPerson]:
        gid = self._track_to_global.get(track_id)
        return self._persons.get(gid) if gid else None

    def get_all_persons(self, min_dwell_seconds: float = 2.5, min_frames: int = 10) -> List[GlobalPerson]:
        valid = []
        for p in self._persons.values():
            if p.role in ("sales_person", "staff") or p.employee_code is not None:
                valid.append(p)
                continue
            # Exclude non-human / TV screen video detections (horses, animals, posters)
            if p.semantic_profile and (
                not p.semantic_profile.is_human
                or p.semantic_profile.is_tv_or_animal
                or p.semantic_profile.suggested_role == "non_human"
            ):
                continue
            # Exclude transient sub-second detections
            if p.total_dwell_seconds >= min_dwell_seconds or p.frames_tracked >= min_frames:
                valid.append(p)
        return valid

    def active_visitors_count(self) -> int:
        return sum(1 for p in self.get_all_persons() if p.is_active and p.role == "visitor")

    def active_sales_count(self) -> int:
        return sum(1 for p in self._persons.values() if p.is_active and p.role == "sales_person")

    def total_unique_visitors_count(self) -> int:
        return sum(1 for p in self.get_all_persons() if p.role == "visitor")

    def total_unique_sales_count(self) -> int:
        return sum(1 for p in self._persons.values() if p.role == "sales_person")

    def purge_person(self, global_id: str) -> None:
        """Purges an invalid / non-human person entity from the gallery and track map."""
        p = self._persons.pop(global_id, None)
        if p and p.current_track_id:
            self._track_to_global.pop(p.current_track_id, None)
        logger.info("🗑️ Purged non-human / invalid entity %s from gallery.", global_id)

    def get_llm_decisions(self) -> List[LLMReIDDecision]:
        return list(self.llm_decisions)

    def _save_thumbnail(self, crop: np.ndarray, global_id: str) -> Tuple[Optional[str], Optional[str]]:
        if not self.reid_cfg.save_thumbnails or crop.size == 0:
            return None, None
        try:
            filename = f"{global_id}.jpg"
            filepath = self.thumbnails_dir / filename
            cv2.imwrite(str(filepath), crop)

            _, buf = cv2.imencode(".jpg", cv2.resize(crop, (96, 128)))
            b64_str = base64.b64encode(buf).decode("utf-8")
            return str(filepath), b64_str
        except Exception as exc:
            logger.warning("Could not save thumbnail for %s: %s", global_id, exc)
            return None, None

    def match_or_create(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        track_id: int,
        timestamp: datetime,
        active_frame_track_ids: Optional[set[int]] = None,
    ) -> Tuple[GlobalPerson, bool, float]:
        """
        Matches a detected person crop against registered gallery persons using
        multi-region clothing feature matching and Multimodal LLM decision arbitration.
        Prevents duplicate person creation by accurately tracking ID handovers and full-body Re-ID.
        Returns: (GlobalPerson, is_new_visitor, similarity_score)
        """
        # If this track ID is already mapped and active, retrieve it directly
        if track_id in self._track_to_global:
            gid = self._track_to_global[track_id]
            person = self._persons.get(gid)
            if person is not None:
                person.update_dwell(timestamp)
                person.current_track_id = track_id
                return person, False, 1.0

        # Extract crop from frame
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]

        crop_h, crop_w = crop.shape[:2]
        if crop_h < self.reid_cfg.crop_min_size or crop_w < self.reid_cfg.crop_min_size:
            current_signature = None
        else:
            current_signature = self.extractor.extract_signature(crop)

        # Extract immediate visual persona profile (instant 2ms)
        current_profile = self.profiler._extract_local_vision_profile(crop, f"Track-{track_id}")

        # Active tracks present on other bounding boxes in THIS exact frame
        active_ids = active_frame_track_ids or set()
        current_face: Optional[FaceDetection] = None
        emp_match: Optional[EmployeeMatch] = None
        face_box_frame: Optional[Tuple[int, int, int, int]] = None

        # REJECT NON-HUMAN CROPS (Animals on TV, posters, non-human artifacts)
        if current_profile and (
            not current_profile.is_human
            or current_profile.is_tv_or_animal
            or current_profile.suggested_role == "non_human"
        ):
            logger.info("🚫 Rejected non-human / TV animal detection for Track #%d.", track_id)
            dummy = GlobalPerson(
                global_id=f"TEMP-{track_id}",
                person_number=0,
                display_name="Non-human",
                role="non_human",
                face_embedding=None,
                face_embeddings=[],
                face_confidence=0.0,
                face_box_last=None,
                semantic_profile=current_profile,
                first_seen=timestamp,
                last_seen=timestamp,
                is_active=False,
            )
            return dummy, False, 0.0

        # Face detection & Employee Recognition check
        if self.face_cfg.enabled and self.face_recognizer.is_ready and crop.size > 0:
            current_face, emp_match = self.employee_registry.identify_crop(crop)
            face_box_frame = self._face_box_to_frame(current_face, x1, y1)

        if emp_match is not None:
            existing_emp = self._find_person_by_employee_code(emp_match.employee_code)
            if existing_emp is not None and not (
                existing_emp.current_track_id is not None
                and existing_emp.current_track_id != track_id
                and existing_emp.is_active
                and existing_emp.current_track_id in active_ids
            ):
                was_inactive = not existing_emp.is_active
                time_since_seen = (
                    (timestamp - existing_emp.last_seen).total_seconds()
                    if existing_emp.last_seen
                    else 999.0
                )
                if current_signature is not None:
                    existing_emp.add_feature_template(current_signature)
                if current_face is not None and current_face.embedding is not None:
                    existing_emp.add_face_embedding(
                        current_face.embedding, max_templates=self.face_cfg.max_embeddings_per_person
                    )
                existing_emp.face_box_last = face_box_frame
                self._apply_employee_match(existing_emp, emp_match, timestamp)
                reason = (
                    f"Face Recognition matched enrolled employee {emp_match.name} "
                    f"({emp_match.employee_code}) at {emp_match.similarity:.0%} similarity."
                )
                existing_emp.llm_reasoning = reason
                if was_inactive and time_since_seen >= 20.0:
                    existing_emp.visit_count += 1
                existing_emp.is_active = True
                existing_emp.current_track_id = track_id
                existing_emp.update_dwell(timestamp)
                self._track_to_global[track_id] = existing_emp.global_id
                self.llm_decisions.append(
                    LLMReIDDecision(
                        timestamp=timestamp,
                        track_id=track_id,
                        decision="MATCH",
                        matched_global_id=existing_emp.global_id,
                        confidence=emp_match.similarity,
                        reasoning=reason,
                        persona_summary=current_profile.persona_summary,
                        engine="face_recognition:yunet+sface",
                    )
                )
                if len(self.llm_decisions) > 50:
                    self.llm_decisions.pop(0)
                return existing_emp, False, emp_match.similarity

            # First sighting of this enrolled employee in the current session
            gid = f"P-{self._next_person_idx:03d}"
            self._next_person_idx += 1
            thumb_path, thumb_b64 = self._save_thumbnail(crop, gid)
            crop_q = _compute_crop_quality(crop)
            reason = (
                f"Face Recognition identified enrolled employee {emp_match.name} "
                f"({emp_match.employee_code}) at {emp_match.similarity:.0%} similarity."
            )
            person = GlobalPerson(
                global_id=gid,
                person_number=self._next_person_idx - 1,
                display_name=emp_match.name,
                role=emp_match.role if self.face_cfg.auto_classify_employee else "visitor",
                employee_code=emp_match.employee_code,
                face_confidence=emp_match.similarity,
                face_box_last=face_box_frame,
                embedding=current_signature.composite if current_signature else None,
                semantic_profile=current_profile,
                llm_reasoning=reason,
                first_seen=timestamp,
                last_seen=timestamp,
                total_dwell_seconds=0.0,
                visit_count=1,
                is_active=True,
                current_track_id=track_id,
                created_track_id=track_id,
                last_active_timestamp=timestamp,
                thumbnail_path=thumb_path,
                thumbnail_base64=thumb_b64,
                thumbnail_quality=crop_q,
            )
            if current_signature is not None:
                person.add_feature_template(current_signature)
            if current_face is not None and current_face.embedding is not None:
                person.add_face_embedding(
                    current_face.embedding, max_templates=self.face_cfg.max_embeddings_per_person
                )
            self._apply_employee_match(person, emp_match, timestamp)
            self._persons[gid] = person
            self._track_to_global[track_id] = gid
            self.llm_decisions.append(
                LLMReIDDecision(
                    timestamp=timestamp,
                    track_id=track_id,
                    decision="NEW_PERSON",
                    matched_global_id=gid,
                    confidence=emp_match.similarity,
                    reasoning=reason,
                    persona_summary=current_profile.persona_summary,
                    engine="face_recognition:yunet+sface",
                )
            )
            if len(self.llm_decisions) > 50:
                self.llm_decisions.pop(0)
            logger.info(
                "Face Recognition identified employee %s (%s) as %s on Track #%d (sim=%.2f).",
                emp_match.name,
                emp_match.employee_code,
                gid,
                track_id,
                emp_match.similarity,
            )
            return person, True, emp_match.similarity

        candidate_matches: List[Tuple[GlobalPerson, float]] = []

        if len(self._persons) > 0 and (current_signature is not None or (current_face is not None and current_face.embedding is not None)):
            for person in self._persons.values():
                # PHYSICAL EXCLUSION: If person is actively detected on another bounding box in this CURRENT frame
                if person.current_track_id is not None and person.current_track_id != track_id:
                    if person.is_active and person.current_track_id in active_ids:
                        continue

                body_sim = 0.0
                if current_signature is not None:
                    if person.clothing_signatures:
                        for stored_sig in person.clothing_signatures:
                            s = self.extractor.compute_similarity(current_signature, stored_sig)
                            if s > body_sim:
                                body_sim = s
                    elif person.embedding is not None:
                        body_sim = float(np.dot(current_signature.composite, person.embedding))

                person_sim = body_sim
                if current_face is not None and current_face.embedding is not None and person.face_embeddings:
                    face_sim = self.face_recognizer.compute_best_similarity(
                        current_face.embedding, person.face_embeddings
                    )
                    if face_sim >= self.face_cfg.cosine_threshold:
                        w_face = float(self.face_cfg.reid_face_weight)
                        blended = (1.0 - w_face) * body_sim + w_face * min(1.0, face_sim + 0.25)
                        face_boost = min(1.0, face_sim + 0.35)
                        person_sim = max(body_sim, blended, face_boost)
                    elif face_sim < 0.18 and body_sim < 0.85:
                        # Different face clearly visible -> reduce clothing-only match confidence
                        person_sim = body_sim * 0.72

                # Allow eligible candidate if similarity is plausible
                if person_sim >= 0.38:
                    candidate_matches.append((person, person_sim))

        # Sort candidate matches by highest similarity first
        candidate_matches.sort(key=lambda x: x[1], reverse=True)

        # LLM / Deterministic Re-ID Decision Arbiter
        reid_decision = self.profiler.decide_reid_match(
            crop=crop,
            track_id=track_id,
            current_profile=current_profile,
            candidates=candidate_matches,
        )
        self.llm_decisions.append(reid_decision)
        if len(self.llm_decisions) > 50:
            self.llm_decisions.pop(0)

        # Apply Re-ID Match Decision
        if reid_decision.decision == "MATCH" and reid_decision.matched_global_id in self._persons:
            person = self._persons[reid_decision.matched_global_id]
            was_inactive = not person.is_active
            time_since_seen = (timestamp - person.last_seen).total_seconds() if person.last_seen else 999.0

            if current_signature is not None:
                person.add_feature_template(current_signature)
            if current_face is not None and current_face.embedding is not None:
                person.add_face_embedding(
                    current_face.embedding, max_templates=self.face_cfg.max_embeddings_per_person
                )
            person.face_box_last = face_box_frame

            # Only update profile if current crop is higher quality
            crop_q = _compute_crop_quality(crop)
            if crop_q >= person.thumbnail_quality:
                person.semantic_profile = current_profile

            person.llm_reasoning = reid_decision.reasoning

            # Only increment visit count if person was actually away for > 20s (e.g. left into interior room)
            if was_inactive and time_since_seen >= 20.0:
                person.visit_count += 1
                logger.info(
                    "🤖 LLM Matched Returning Visitor %s (Role: %s): %s",
                    person.global_id,
                    person.role,
                    reid_decision.reasoning,
                )

            person.is_active = True
            person.current_track_id = track_id
            person.update_dwell(timestamp)
            self._track_to_global[track_id] = person.global_id

            def _on_async_profiled(gp, prof):
                if not prof.is_human or prof.is_tv_or_animal or prof.suggested_role == "non_human":
                    self.purge_person(gp.global_id)

            if crop is not None and crop.size > 0 and crop_q > person.thumbnail_quality:
                self.profiler.profile_person_async(crop, person, callback=_on_async_profiled)
            return person, False, reid_decision.confidence

        # New unique person entered for the first time
        gid = f"P-{self._next_person_idx:03d}"
        self._next_person_idx += 1

        thumb_path, thumb_b64 = self._save_thumbnail(crop, gid)
        crop_q = _compute_crop_quality(crop)
        person = GlobalPerson(
            global_id=gid,
            person_number=self._next_person_idx - 1,
            display_name=f"Visitor #{self._next_person_idx - 1}",
            role="visitor",
            embedding=current_signature.composite if current_signature else None,
            face_embedding=current_face.embedding if current_face is not None else None,
            face_embeddings=[current_face.embedding] if (current_face is not None and current_face.embedding is not None) else [],
            face_confidence=0.0,
            face_box_last=face_box_frame,
            semantic_profile=current_profile,
            llm_reasoning=reid_decision.reasoning,
            first_seen=timestamp,
            last_seen=timestamp,
            total_dwell_seconds=0.0,
            visit_count=1,
            is_active=True,
            current_track_id=track_id,
            created_track_id=track_id,
            last_active_timestamp=timestamp,
            thumbnail_path=thumb_path,
            thumbnail_base64=thumb_b64,
            thumbnail_quality=crop_q,
        )
        if current_signature is not None:
            person.add_feature_template(current_signature)

        self._persons[gid] = person
        self._track_to_global[track_id] = gid

        def _on_async_new_profiled(gp, prof):
            if not prof.is_human or prof.is_tv_or_animal or prof.suggested_role == "non_human":
                self.purge_person(gp.global_id)

        if crop is not None and crop.size > 0:
            self.profiler.profile_person_async(crop, person, callback=_on_async_new_profiled)

        logger.info(
            "🤖 NEW Person registered: %s (Track ID: %d, LLM: %s)",
            gid,
            track_id,
            reid_decision.reasoning,
        )
        return person, True, 1.0

    def update_active_person_appearance(
        self,
        frame: np.ndarray,
        box: Tuple[float, float, float, float],
        track_id: int,
        timestamp: Optional[datetime] = None,
        active_frame_track_ids: Optional[set[int]] = None,
    ) -> Optional[GlobalPerson]:
        """
        Periodically captures additional viewpoints/poses, runs late face recognition
        for persons who entered facing away, and dynamically upgrades thumbnails/profiles.
        """
        gid = self._track_to_global.get(track_id)
        if not gid:
            return None
        person = self._persons.get(gid)
        if not person:
            return None

        person.frames_tracked += 1
        if timestamp is not None:
            person.update_dwell(timestamp)

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]

        if crop.size > 0 and crop.shape[0] >= self.reid_cfg.crop_min_size and crop.shape[1] >= self.reid_cfg.crop_min_size:
            current_q = _compute_crop_quality(crop)

            # Periodic Face Recognition check (frequent while unidentified or few face samples)
            interval = max(1, int(self.face_cfg.process_interval_frames))
            check_interval = interval if (person.employee_code is None or len(person.face_embeddings) < 3) else (interval * 3)
            if self.face_cfg.enabled and self.face_recognizer.is_ready and (person.frames_tracked % check_interval == 0):
                face_det, emp_match = self.employee_registry.identify_crop(crop)
                person.face_box_last = self._face_box_to_frame(face_det, x1, y1)
                if face_det is not None and face_det.embedding is not None:
                    person.add_face_embedding(
                        face_det.embedding, max_templates=self.face_cfg.max_embeddings_per_person
                    )
                    if emp_match is not None:
                        active_ids = active_frame_track_ids or set()
                        existing_emp = self._find_person_by_employee_code(emp_match.employee_code)
                        if (
                            existing_emp is not None
                            and existing_emp.global_id != person.global_id
                            and not (
                                existing_emp.current_track_id is not None
                                and existing_emp.current_track_id != track_id
                                and existing_emp.is_active
                                and existing_emp.current_track_id in active_ids
                            )
                        ):
                            person = self._merge_into_existing_person(
                                existing_emp, person, track_id, timestamp or utcnow()
                            )
                            gid = person.global_id

                        was_unrecognized = person.employee_code != emp_match.employee_code
                        self._apply_employee_match(person, emp_match, timestamp or utcnow())
                        if was_unrecognized:
                            reason = (
                                f"Face Recognition identified enrolled employee {emp_match.name} "
                                f"({emp_match.employee_code}) at {emp_match.similarity:.0%} similarity."
                            )
                            person.llm_reasoning = reason
                            self.llm_decisions.append(
                                LLMReIDDecision(
                                    timestamp=timestamp or utcnow(),
                                    track_id=track_id,
                                    decision="MATCH",
                                    matched_global_id=person.global_id,
                                    confidence=emp_match.similarity,
                                    reasoning=reason,
                                    persona_summary=person.semantic_profile.persona_summary if person.semantic_profile else emp_match.name,
                                    engine="face_recognition:yunet+sface",
                                )
                            )
                            if len(self.llm_decisions) > 50:
                                self.llm_decisions.pop(0)
                            logger.info(
                                "Late Face Recognition identified %s as employee %s (%s, sim=%.2f).",
                                gid,
                                emp_match.name,
                                emp_match.employee_code,
                                emp_match.similarity,
                            )

            # Upgrade thumbnail and profile if current view is significantly clearer/fuller
            if current_q > (person.thumbnail_quality + 0.12) or (person.thumbnail_quality < 0.45 and current_q > 0.50):
                thumb_path, thumb_b64 = self._save_thumbnail(crop, gid)
                if thumb_path:
                    person.thumbnail_path = thumb_path
                    person.thumbnail_base64 = thumb_b64
                    person.thumbnail_quality = current_q
                    upgraded_profile = self.profiler._extract_local_vision_profile(crop, gid)
                    if person.role in ("sales_person", "staff"):
                        upgraded_profile.suggested_role = person.role
                    person.semantic_profile = upgraded_profile
                    self.profiler.profile_person_async(crop, person)
                    logger.debug("📸 Upgraded thumbnail and profile for %s (Quality: %.2f)", gid, current_q)

            # Update feature memory bank every ~15 frames
            if person.frames_tracked % 15 == 0:
                sig = self.extractor.extract_signature(crop)
                if sig is not None:
                    person.add_feature_template(sig)
        return person

    def on_track_lost(self, track_id: int) -> None:
        gid = self._track_to_global.pop(track_id, None)
        if gid:
            person = self._persons.get(gid)
            if person is not None and (person.current_track_id == track_id or person.current_track_id is None):
                person.mark_left()
                logger.debug("Person %s marked inactive/left (Track %d lost).", gid, track_id)

    def reset(self) -> None:
        self._persons.clear()
        self._track_to_global.clear()
        self._next_person_idx = 1
        self._sales_persons.clear()
        if self.db is not None:
            self.employee_registry.reload()
        logger.info("PersonGallery reset.")
