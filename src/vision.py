import math
import re
from typing import Dict, List, Optional, Tuple

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

from src.models import PlateReadResult, VehicleDetection


VEHICLE_CLASSES = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
}

COLOR_TABLE = {
    "black": np.array([20, 20, 20]),
    "white": np.array([240, 240, 240]),
    "gray": np.array([128, 128, 128]),
    "red": np.array([60, 60, 200]),
    "blue": np.array([200, 80, 60]),
    "green": np.array([60, 150, 60]),
    "yellow": np.array([50, 200, 200]),
    "silver": np.array([180, 180, 190]),
    "brown": np.array([70, 100, 140]),
}


class CentroidTracker:
    def __init__(self) -> None:
        self._next_id = 1
        self._previous_centroids: Dict[int, Tuple[int, int]] = {}

    def assign_ids(self, bboxes: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        assignments: Dict[int, Tuple[int, int, int, int]] = {}
        used_ids = set()

        for bbox in bboxes:
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2

            best_id = None
            best_dist = float("inf")
            for track_id, old_centroid in self._previous_centroids.items():
                if track_id in used_ids:
                    continue
                dist = math.dist((cx, cy), old_centroid)
                if dist < best_dist and dist < 90:
                    best_dist = dist
                    best_id = track_id

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1

            assignments[best_id] = bbox
            used_ids.add(best_id)

        self._previous_centroids = {
            track_id: ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
            for track_id, bbox in assignments.items()
        }
        return assignments


class VisionEngine:
    def __init__(self, vehicle_model_path: str, plate_model_path: str) -> None:
        self.vehicle_model = YOLO(vehicle_model_path)
        self.plate_model = YOLO(plate_model_path)
        self.ocr_reader = easyocr.Reader(["en"], gpu=False)
        self.tracker = CentroidTracker()

    def detect_vehicles(self, frame: np.ndarray) -> List[VehicleDetection]:
        result = self.vehicle_model.predict(frame, verbose=False, conf=0.35)[0]

        raw_bboxes: List[Tuple[int, int, int, int]] = []
        labels: List[Tuple[str, float]] = []

        for box in result.boxes:
            class_idx = int(box.cls.item())
            class_name = result.names[class_idx]
            if class_name not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = (int(x1), int(y1), int(x2), int(y2))
            raw_bboxes.append(bbox)
            labels.append((class_name, float(box.conf.item())))

        assignments = self.tracker.assign_ids(raw_bboxes)

        vehicles: List[VehicleDetection] = []
        for idx, (track_id, bbox) in enumerate(assignments.items()):
            x1, y1, x2, y2 = bbox
            crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
            color_name = self._estimate_color(crop)
            class_name, confidence = labels[idx]
            vehicles.append(
                VehicleDetection(
                    track_id=track_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox,
                    model_name=class_name,
                    color_name=color_name,
                )
            )
        return vehicles

    def read_license_plate(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> PlateReadResult:
        x1, y1, x2, y2 = bbox
        vehicle_crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        if vehicle_crop.size == 0:
            return PlateReadResult(False, False, None, 0.0)

        plate_crop = None
        try:
            plate_pred = self.plate_model.predict(vehicle_crop, verbose=False, conf=0.25)[0]
            if len(plate_pred.boxes) > 0:
                best_box = max(plate_pred.boxes, key=lambda b: float(b.conf.item()))
                px1, py1, px2, py2 = best_box.xyxy[0].tolist()
                plate_crop = vehicle_crop[int(py1):int(py2), int(px1):int(px2)]
        except Exception:
            plate_crop = None

        # Fallback: run OCR on vehicle crop when no plate box is found.
        ocr_targets = []
        if plate_crop is not None and plate_crop.size != 0:
            ocr_targets.append(plate_crop)
        ocr_targets.append(vehicle_crop)

        best_plate_text = None
        best_conf = 0.0
        visible = plate_crop is not None and plate_crop.size != 0

        for target in ocr_targets:
            texts = self.ocr_reader.readtext(target)
            for item in texts:
                candidate = self._extract_plate_like_text(str(item[1]))
                confidence = float(item[2])
                if candidate and confidence > best_conf:
                    best_plate_text = candidate
                    best_conf = confidence

        if best_plate_text:
            return PlateReadResult(True, True, best_plate_text, best_conf)

        return PlateReadResult(visible, False, None, best_conf)

    @staticmethod
    def _extract_plate_like_text(text: str) -> Optional[str]:
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(cleaned) < 6:
            return None

        # Accept common mixed alphanumeric patterns used by plates.
        if re.search(r"[A-Z]", cleaned) and re.search(r"[0-9]", cleaned):
            return cleaned[:12]
        return None

    def _estimate_color(self, crop: np.ndarray) -> str:
        if crop.size == 0:
            return "unknown"

        avg_color = crop.reshape(-1, 3).mean(axis=0)
        best_name = "unknown"
        best_dist = float("inf")
        for color_name, color_value in COLOR_TABLE.items():
            dist = np.linalg.norm(avg_color - color_value)
            if dist < best_dist:
                best_dist = dist
                best_name = color_name
        return best_name

    @staticmethod
    def draw_box(frame: np.ndarray, vehicle: VehicleDetection, tag: str) -> None:
        x1, y1, x2, y2 = vehicle.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 220, 120), 2)
        cv2.putText(
            frame,
            tag,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (10, 220, 120),
            2,
            cv2.LINE_AA,
        )
