from datetime import datetime
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2

from src.config import AppConfig
from src.database import TrafficDB
from src.models import PlateReadResult
from src.violations import ViolationEngine
from src.vision import VisionEngine


class TrafficViolationPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.db = TrafficDB(config.db_path)
        self.vision = VisionEngine(config.vehicle_model_path, config.plate_model_path)
        self.violation_engine = ViolationEngine(config.speed_limit_kmph)

        self._previous_positions: Dict[int, Tuple[int, int]] = {}
        self._previous_frame_id: Dict[int, int] = {}
        self._issued_fine_violations_by_track: Dict[int, Set[str]] = {}
        self._issued_alert_tokens_by_track: Dict[int, Set[str]] = {}

    def process(self, source: str) -> None:
        capture = cv2.VideoCapture(0 if source == "0" else source)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open input source: {source}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 25.0

        writer: Optional[cv2.VideoWriter] = None
        if self.config.save_output_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            writer = cv2.VideoWriter(self.config.output_video_path, fourcc, fps, (width, height))

        frame_id = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame_id += 1
            self._process_frame(frame, frame_id, fps)

            if writer is not None:
                writer.write(frame)

            cv2.imshow("Traffic Violation Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    def _process_frame(self, frame, frame_id: int, fps: float) -> None:
        vehicles = self.vision.detect_vehicles(frame)
        red_light_state = self._get_red_light_state(frame_id)

        height, width = frame.shape[:2]
        stop_line_y = int(height * 0.65)
        lane_x_min = int(width * 0.20)
        lane_x_max = int(width * 0.80)

        cv2.line(frame, (0, stop_line_y), (width, stop_line_y), (0, 0, 255), 2)
        cv2.putText(
            frame,
            f"Signal: {red_light_state}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255) if red_light_state == "RED" else (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        for vehicle in vehicles:
            cx = (vehicle.bbox[0] + vehicle.bbox[2]) // 2
            cy = (vehicle.bbox[1] + vehicle.bbox[3]) // 2

            speed = self._estimate_speed(vehicle.track_id, (cx, cy), frame_id, fps)
            vehicle.estimated_speed_kmph = speed
            vehicle.crossed_stop_line = self._crossed_stop_line(vehicle.track_id, cy, stop_line_y)
            vehicle.in_allowed_lane = lane_x_min <= cx <= lane_x_max

            violation_ids = self.violation_engine.detect(vehicle, red_light_state)
            plate_result = self.vision.read_license_plate(frame, vehicle.bbox)
            plate_result = self._apply_demo_plate_override(vehicle.track_id, plate_result)

            if not plate_result.visible or not plate_result.readable:
                new_alert_violation_ids = self._get_new_alert_violation_ids(vehicle.track_id, violation_ids)
                if new_alert_violation_ids is not None:
                    self._handle_alert(frame, frame_id, vehicle, new_alert_violation_ids)
                    decision = "ALERT"
                else:
                    decision = "ALERT_DUP_IGNORED"
            elif violation_ids:
                new_fine_violation_ids = self._get_new_fine_violation_ids(vehicle.track_id, violation_ids)
                if new_fine_violation_ids:
                    self._handle_fine(frame_id, plate_result.plate_text or "UNKNOWN", vehicle, new_fine_violation_ids)
                    decision = f"FINE: {','.join(new_fine_violation_ids)}"
                else:
                    decision = "FINE_DUP_IGNORED"
            else:
                decision = "NO_ACTION"

            plate_tag = plate_result.plate_text if plate_result.plate_text else "plate-unreadable"
            tag = (
                f"ID {vehicle.track_id} {vehicle.model_name}/{vehicle.color_name} "
                f"{speed:.1f}kmh {plate_tag} {decision}"
            )
            self.vision.draw_box(frame, vehicle, tag)

    @staticmethod
    def _apply_demo_plate_override(track_id: int, plate_result: PlateReadResult) -> PlateReadResult:
        force_demo_plate = os.getenv("FORCE_DEMO_PLATE", "0").strip().lower() in {"1", "true", "yes"}
        if not force_demo_plate:
            return plate_result

        if plate_result.readable and plate_result.plate_text:
            return plate_result

        demo_plate = f"DEMO{track_id:04d}"
        return PlateReadResult(visible=True, readable=True, plate_text=demo_plate, confidence=1.0)

    def _estimate_speed(
        self,
        track_id: int,
        position: Tuple[int, int],
        frame_id: int,
        fps: float,
        meter_per_pixel: float = 0.05,
    ) -> float:
        if track_id not in self._previous_positions:
            self._previous_positions[track_id] = position
            self._previous_frame_id[track_id] = frame_id
            return 0.0

        prev_pos = self._previous_positions[track_id]
        prev_frame = self._previous_frame_id[track_id]

        dx = position[0] - prev_pos[0]
        dy = position[1] - prev_pos[1]
        pixel_distance = (dx * dx + dy * dy) ** 0.5

        delta_frames = max(1, frame_id - prev_frame)
        dt = delta_frames / fps

        meters = pixel_distance * meter_per_pixel
        speed_mps = meters / max(0.001, dt)
        speed_kmph = speed_mps * 3.6

        self._previous_positions[track_id] = position
        self._previous_frame_id[track_id] = frame_id
        return speed_kmph

    def _crossed_stop_line(self, track_id: int, current_y: int, stop_line_y: int) -> bool:
        previous = self._previous_positions.get(track_id)
        if not previous:
            return False
        previous_y = previous[1]
        return previous_y < stop_line_y <= current_y

    @staticmethod
    def _get_red_light_state(frame_id: int) -> str:
        # Demo signal cycle: 120 frames RED, then 180 frames GREEN.
        return "RED" if frame_id % 300 < 120 else "GREEN"

    def _handle_alert(self, frame, frame_id, vehicle, violation_ids) -> None:
        Path("outputs").mkdir(parents=True, exist_ok=True)
        image_path = f"outputs/alert_{frame_id}_{vehicle.track_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        x1, y1, x2, y2 = vehicle.bbox
        crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        if crop.size != 0:
            cv2.imwrite(image_path, crop)

        reason = "NUMBER_PLATE_NOT_READABLE"
        self.db.create_alert(
            camera_location=self.config.camera_location,
            model_name=vehicle.model_name,
            vehicle_color=vehicle.color_name,
            reason=reason,
            violation_ids=violation_ids,
            frame_id=frame_id,
            image_path=image_path,
        )

    def _handle_fine(self, frame_id, plate_number, vehicle, violation_ids) -> None:
        record = self.db.get_vehicle_by_plate(plate_number)

        if record:
            owner_name = record["owner_name"]
            serial_no = record["vehicle_serial_no"]
            model_name = record["model_name"]
            vehicle_color = record["vehicle_color"]
        else:
            owner_name = "UNKNOWN_OWNER"
            serial_no = "UNREGISTERED"
            model_name = vehicle.model_name
            vehicle_color = vehicle.color_name

        self.db.create_fine(
            plate_number=plate_number,
            owner_name=owner_name,
            vehicle_serial_no=serial_no,
            model_name=model_name,
            vehicle_color=vehicle_color,
            camera_location=self.config.camera_location,
            violation_ids=violation_ids,
            frame_id=frame_id,
        )

    def _get_new_fine_violation_ids(self, track_id: int, violation_ids: List[str]) -> List[str]:
        issued = self._issued_fine_violations_by_track.setdefault(track_id, set())
        new_ids = [vid for vid in violation_ids if vid not in issued]
        if new_ids:
            issued.update(new_ids)
        return new_ids

    def _get_new_alert_violation_ids(self, track_id: int, violation_ids: List[str]) -> Optional[List[str]]:
        # Ensure unreadable-plate alert is inserted once per track, and once for each new violation type.
        tokens = violation_ids if violation_ids else ["UNREADABLE_PLATE"]
        issued = self._issued_alert_tokens_by_track.setdefault(track_id, set())
        new_tokens = [token for token in tokens if token not in issued]
        if not new_tokens:
            return None

        issued.update(tokens)
        return violation_ids
