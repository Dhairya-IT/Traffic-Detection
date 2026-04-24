import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO


VEHICLE_CLASS_IDS = [2, 3, 5, 7]
DEFAULT_CLASS_NAMES = ["car", "motorcycle", "bus", "truck"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO (Darknet-family backbone) on vehicle classes and evaluate metrics."
    )
    parser.add_argument("--data", default="coco128.yaml", help="YOLO data YAML.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO base weights.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--project", default="runs_traffic", help="Output project directory.")
    parser.add_argument("--name", default="vehicle_darknet", help="Run name.")
    parser.add_argument(
        "--device",
        default="0",
        help="Training device, e.g. '0' for GPU 0 or 'cpu'.",
    )
    parser.add_argument(
        "--classes",
        default=",".join(str(x) for x in VEHICLE_CLASS_IDS),
        help="Comma-separated class IDs to train on.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and run only validation/report generation.",
    )
    parser.add_argument(
        "--weights",
        default="",
        help="Path to trained weights for --skip-train mode.",
    )
    return parser.parse_args()


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _compute_macro_metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    cls_cm = cm.astype(float)

    tp = np.diag(cls_cm).astype(float)
    fp = cls_cm.sum(axis=1) - tp
    fn = cls_cm.sum(axis=0) - tp

    precision_per_class = np.array([_safe_div(tp[i], tp[i] + fp[i]) for i in range(len(tp))])
    recall_per_class = np.array([_safe_div(tp[i], tp[i] + fn[i]) for i in range(len(tp))])
    f1_per_class = np.array(
        [
            _safe_div(2 * precision_per_class[i] * recall_per_class[i], precision_per_class[i] + recall_per_class[i])
            for i in range(len(tp))
        ]
    )

    macro_precision = float(np.mean(precision_per_class)) if len(precision_per_class) else 0.0
    macro_recall = float(np.mean(recall_per_class)) if len(recall_per_class) else 0.0
    macro_f1 = float(np.mean(f1_per_class)) if len(f1_per_class) else 0.0

    total_cls = float(cls_cm.sum())
    accuracy = float(tp.sum() / total_cls) if total_cls else 0.0

    return {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "class_accuracy": accuracy,
    }


def _compute_macro_metrics_from_full_cm(full_cm: np.ndarray, class_ids: List[int]) -> Dict[str, float]:
    tp_list = []
    fp_list = []
    fn_list = []

    for cid in class_ids:
        tp = float(full_cm[cid, cid])
        fp = float(full_cm[cid, :].sum() - tp)
        fn = float(full_cm[:, cid].sum() - tp)
        tp_list.append(tp)
        fp_list.append(fp)
        fn_list.append(fn)

    precision_per_class = [
        _safe_div(tp_list[i], tp_list[i] + fp_list[i]) for i in range(len(class_ids))
    ]
    recall_per_class = [
        _safe_div(tp_list[i], tp_list[i] + fn_list[i]) for i in range(len(class_ids))
    ]
    f1_per_class = [
        _safe_div(2 * precision_per_class[i] * recall_per_class[i], precision_per_class[i] + recall_per_class[i])
        for i in range(len(class_ids))
    ]

    macro_precision = float(np.mean(precision_per_class)) if precision_per_class else 0.0
    macro_recall = float(np.mean(recall_per_class)) if recall_per_class else 0.0
    macro_f1 = float(np.mean(f1_per_class)) if f1_per_class else 0.0

    tp_sum = float(np.sum(tp_list))
    fp_sum = float(np.sum(fp_list))
    fn_sum = float(np.sum(fn_list))
    accuracy = _safe_div(tp_sum, tp_sum + fp_sum + fn_sum)

    return {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "class_accuracy": accuracy,
    }


def _plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: Path) -> None:
    cls_cm = cm.astype(float)

    plt.figure(figsize=(10, 8))
    plt.imshow(cls_cm, interpolation="nearest", cmap="Blues")
    plt.title("Vehicle Detection Confusion Matrix")
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("True Class")
    plt.ylabel("Predicted Class")

    threshold = cls_cm.max() * 0.6 if cls_cm.size else 0.0
    for i in range(cls_cm.shape[0]):
        for j in range(cls_cm.shape[1]):
            val = int(cls_cm[i, j])
            color = "white" if val > threshold else "black"
            plt.text(j, i, str(val), ha="center", va="center", color=color)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    args = parse_args()
    class_ids = [int(x.strip()) for x in args.classes.split(",") if x.strip()]

    if args.device != "cpu" and not torch.cuda.is_available():
        print("CUDA is not available in PyTorch. Falling back to CPU.")
        args.device = "cpu"

    print(f"Using device: {args.device}")

    run_dir = Path(args.project) / args.name
    best_weights = run_dir / "weights" / "best.pt"

    if args.skip_train:
        if args.weights:
            best_weights = Path(args.weights)
        print("Skipping training. Running validation/report only.")
    else:
        print("Starting training. If dataset is missing, Ultralytics will auto-download it.")

        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            classes=class_ids,
            project=args.project,
            name=args.name,
            workers=2,
            exist_ok=True,
        )
        print(f"Training finished. Best weights: {best_weights}")

    print("Running validation for final metrics...")

    best_model = YOLO(str(best_weights))
    metrics = best_model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        classes=class_ids,
        project=args.project,
        name=f"{args.name}_val",
        split="val",
        exist_ok=True,
    )

    det_precision = float(metrics.box.mp)
    det_recall = float(metrics.box.mr)
    det_f1 = _safe_div(2 * det_precision * det_recall, det_precision + det_recall)
    det_map50 = float(metrics.box.map50)
    det_map5095 = float(metrics.box.map)

    full_cm = metrics.confusion_matrix.matrix.astype(float)

    names_map = getattr(metrics, "names", None)
    if isinstance(names_map, dict) and names_map:
        class_names = [names_map.get(cid, f"class_{cid}") for cid in class_ids]
    else:
        class_names = DEFAULT_CLASS_NAMES[: len(class_ids)]

    selected_cm = full_cm[np.ix_(class_ids, class_ids)]
    macro = _compute_macro_metrics_from_full_cm(full_cm, class_ids)

    report = {
        "device": args.device,
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "class_ids": class_ids,
        "class_names": class_names,
        "metrics": {
            "detection_precision": det_precision,
            "detection_recall": det_recall,
            "detection_f1": det_f1,
            "mAP50": det_map50,
            "mAP50_95": det_map5095,
            "macro_precision_from_cm": macro["macro_precision"],
            "macro_recall_from_cm": macro["macro_recall"],
            "macro_f1_from_cm": macro["macro_f1"],
            "class_accuracy_from_cm": macro["class_accuracy"],
        },
    }

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    report_path = outputs_dir / "training_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cm_plot_path = outputs_dir / "confusion_matrix_matplotlib.png"
    _plot_confusion_matrix(selected_cm, class_names, cm_plot_path)

    print("Saved metrics report to:", report_path)
    print("Saved confusion matrix plot to:", cm_plot_path)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
