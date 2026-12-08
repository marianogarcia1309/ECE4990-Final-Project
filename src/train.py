"""Train one of the three project configurations."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--loss", choices=("ciou", "diou"), default="ciou")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    # The patch must occur before constructing the YOLO model.
    if args.loss == "diou":
        from patch_diou import enable

        enable()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=30,
        imgsz=640,
        batch=8,
        device=args.device,
        seed=42,
        deterministic=True,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
