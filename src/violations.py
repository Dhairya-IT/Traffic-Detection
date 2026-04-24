from typing import List

from src.models import VehicleDetection


class ViolationEngine:
    def __init__(self, speed_limit_kmph: float) -> None:
        self.speed_limit_kmph = speed_limit_kmph

    def detect(self, vehicle: VehicleDetection, red_light_state: str = "GREEN") -> List[str]:
        violation_ids: List[str] = []

        if red_light_state == "RED" and vehicle.crossed_stop_line:
            violation_ids.append("RED_LIGHT")

        if vehicle.estimated_speed_kmph > self.speed_limit_kmph:
            violation_ids.append("SPEEDING")

        if not vehicle.in_allowed_lane:
            violation_ids.append("WRONG_LANE")

        return violation_ids
