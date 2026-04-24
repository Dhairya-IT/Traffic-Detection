from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class VehicleDetection:
    track_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    model_name: str
    color_name: str
    estimated_speed_kmph: float = 0.0
    crossed_stop_line: bool = False
    in_allowed_lane: bool = True


@dataclass
class PlateReadResult:
    visible: bool
    readable: bool
    plate_text: Optional[str]
    confidence: float


@dataclass
class ViolationEvent:
    vehicle_track_id: int
    violation_ids: List[str]


@dataclass
class EnforcementDecision:
    action: str
    reason: str
    plate_text: Optional[str]
    violation_ids: List[str]
