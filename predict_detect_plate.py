from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run plate detection with a trained YOLOv8 model.")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/model_detect_plate/weights/best.pt",
        help="Path to trained weights.",
    )
    parser.add_argument("--source", type=str, required=True, help="Image, video path, folder, URL, or camera index.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--save", action="store_true", help="Save predicted images/videos.")
    parser.add_argument("--show", action="store_true", help="Display prediction windows.")
    parser.add_argument("--name", type=str, default="predict_plate", help="Run name under runs/detect/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    model = YOLO(str(weights))
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=args.save,
        show=args.show,
        name=args.name,
    )


if __name__ == "__main__":
    main()
