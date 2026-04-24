# Traffic Violation Detection with YOLO

This project implements your requested workflow:

1. Detect object and check if it is a vehicle.
2. If vehicle, evaluate violations.
3. Check number plate visibility and readability.
4. If plate is unreadable, create an alert containing:
   - car model
   - car color
   - camera location
   - any violations committed
5. If plate is readable and violations are present, create a fine in database with:
   - vehicle serial number
   - car model
   - car color
   - owner name
   - violation IDs
6. If plate is readable and no violations are committed, no action is taken.

## Features

- YOLO vehicle detection (COCO classes)
- YOLO number-plate detection (separate weights)
- OCR for plate reading using EasyOCR
- Violation engine (red light, speeding, wrong lane)
- SQLite database for:
  - vehicle registry
  - violation types
  - fines
  - alerts
- Annotated live stream/video output

## Project Structure

```
Traffic Detection/
  data/
  outputs/
  weights/
  src/
    config.py
    database.py
    main.py
    models.py
    pipeline.py
    seed_registry.py
    violations.py
    vision.py
  requirements.txt
  README.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Model Files

- Vehicle model defaults to `yolov8n.pt` (downloaded automatically by Ultralytics).
- Place your number plate detection model at `weights/license_plate_yolov8n.pt` or pass a custom path using `--plate-model`.

If you do not yet have a number plate YOLO model, train one or use a publicly available ANPR plate detector and convert as needed.

## Usage

Seed sample registry records:

```bash
python -m src.seed_registry
```

Run webcam:

```bash
python -m src.main --source 0 --camera-location "Camera-12 / Ring Road"
```

Run video file:

```bash
python -m src.main --source "data/test_video.mp4" --camera-location "Camera-7 / Highway"
```

Optional flags:

- `--vehicle-model yolov8n.pt`
- `--plate-model weights/license_plate_yolov8n.pt`
- `--db-path data/traffic_enforcement.db`
- `--speed-limit 60`
- `--no-save-video`

## GPU Training and Evaluation (YOLO Darknet Family)

Run end-to-end training + validation + metrics export:

```bash
python -m src.train_and_evaluate_yolo --data coco128.yaml --model yolov8n.pt --epochs 20 --imgsz 640 --batch 16 --device 0 --project runs_traffic --name vehicle_darknet
```

Re-run evaluation only using saved best weights:

```bash
python -m src.train_and_evaluate_yolo --data coco128.yaml --imgsz 640 --batch 16 --device 0 --project runs_traffic --name vehicle_darknet --classes 2,3,5,7 --skip-train --weights runs_traffic/vehicle_darknet/weights/best.pt
```

Generated artifacts:

- `outputs/training_metrics.json`
- `outputs/confusion_matrix_matplotlib.png`
- `runs_traffic/vehicle_darknet/results.csv`
- `runs_traffic/vehicle_darknet/confusion_matrix.png`

## Full Command Runbook

From project root (`Traffic Detection`), run these in order:

1. Create and activate environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Seed sample vehicle registry:

```bash
python -m src.seed_registry
```

3. Train YOLO on GPU (20 epochs):

```bash
python -m src.train_and_evaluate_yolo --data coco128.yaml --model yolov8n.pt --epochs 20 --imgsz 640 --batch 16 --device 0 --project runs_traffic --name vehicle_darknet
```

4. Evaluation-only rerun on saved best weights (optional):

```bash
python -m src.train_and_evaluate_yolo --data coco128.yaml --imgsz 640 --batch 16 --device 0 --project runs_traffic --name vehicle_darknet --classes 2,3,5,7 --skip-train --weights runs_traffic/vehicle_darknet/weights/best.pt
```

5. See confusion matrix and metrics:

- Matplotlib confusion matrix image: `outputs/confusion_matrix_matplotlib.png`
- Metrics JSON (F1/precision/recall/mAP): `outputs/training_metrics.json`

6. Run violation detection on sample video:

```bash
python -m src.main --source "data/test_video.mp4" --camera-location "Camera-7 / Highway"
```

7. Run live webcam demo:

```bash
python -m src.main --source 0 --camera-location "Camera-12 / Ring Road"
```

## Database Tables

- `vehicle_registry`: plate number, owner, model, color, serial number
- `violation_types`: violation code, description, fine amount
- `fines`: generated fines when plate is readable and violations exist
- `alerts`: generated alerts when plate is not readable

## Current Violation Logic

- `RED_LIGHT`: vehicle crosses stop line while signal is red
- `SPEEDING`: estimated speed greater than configured limit
- `WRONG_LANE`: vehicle center point outside configured lane band

Note: speed, stop-line, lane checks are baseline heuristics and should be calibrated per camera angle.

## Similar GitHub Projects to Reference

- https://github.com/ultralytics/ultralytics
- https://github.com/mikel-brostrom/yolo_tracking
- https://github.com/openalpr/openalpr
- https://github.com/abewley/sort

These are useful references for detection, tracking, ANPR integration, and multi-object pipelines.

## Next Improvements

- Replace heuristic signal/lane logic with camera-calibrated zones
- Use DeepSORT/ByteTrack for better tracking stability
- Add owner registry sync from official transport records
- Add REST API and dashboard for enforcement teams
- Add email/SMS notification service for alerts
