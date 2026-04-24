from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    vehicle_model_path: str = "yolov8n.pt"
    plate_model_path: str = "weights/license_plate_yolov8n.pt"
    db_path: str = "data/traffic_enforcement.db"
    camera_location: str = "Camera-A / Main Junction"
    speed_limit_kmph: float = 60.0
    input_source: str = "0"
    output_video_path: str = "outputs/annotated_output.mp4"
    save_output_video: bool = True

    @staticmethod
    def ensure_paths() -> None:
        Path("data").mkdir(parents=True, exist_ok=True)
        Path("outputs").mkdir(parents=True, exist_ok=True)
        Path("weights").mkdir(parents=True, exist_ok=True)
