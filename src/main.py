import argparse

from src.config import AppConfig
from src.pipeline import TrafficViolationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Traffic violation detection with YOLO")
    parser.add_argument(
        "--source",
        default="0",
        help="Video source. Use 0 for webcam, or a video file path.",
    )
    parser.add_argument(
        "--camera-location",
        default="Camera-A / Main Junction",
        help="Human-readable camera location used in alerts and fines.",
    )
    parser.add_argument(
        "--vehicle-model",
        default="yolov8n.pt",
        help="YOLO model path for vehicle detection.",
    )
    parser.add_argument(
        "--plate-model",
        default="weights/license_plate_yolov8n.pt",
        help="YOLO model path for number plate detection.",
    )
    parser.add_argument(
        "--db-path",
        default="data/traffic_enforcement.db",
        help="SQLite database path.",
    )
    parser.add_argument(
        "--speed-limit",
        default=60.0,
        type=float,
        help="Speed limit in km/h for SPEEDING violation.",
    )
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="Disable writing annotated output video.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    AppConfig.ensure_paths()

    config = AppConfig(
        vehicle_model_path=args.vehicle_model,
        plate_model_path=args.plate_model,
        db_path=args.db_path,
        camera_location=args.camera_location,
        speed_limit_kmph=args.speed_limit,
        input_source=args.source,
        save_output_video=not args.no_save_video,
    )

    pipeline = TrafficViolationPipeline(config)
    pipeline.process(source=config.input_source)


if __name__ == "__main__":
    main()
