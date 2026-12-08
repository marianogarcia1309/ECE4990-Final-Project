"""Create a one-class Person YOLO dataset from a multi-class YOLO dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def filter_label_file(source: Path, destination: Path) -> int:
    """Keep class 0 labels and rewrite them to class 0."""
    kept = []
    if source.exists():
        for line in source.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 5 and fields[0] == "0":
                kept.append("0 " + " ".join(fields[1:5]))
    destination.write_text("\n".join(kept) + ("\n" if kept else ""))
    return len(kept)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="YOLO dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Person-only output root")
    args = parser.parse_args()

    if not (args.source / "images").is_dir():
        raise FileNotFoundError(f"Expected {args.source / 'images'}")
    if not (args.source / "labels").is_dir():
        raise FileNotFoundError(f"Expected {args.source / 'labels'}")

    totals = {"images": 0, "persons": 0, "backgrounds": 0}
    for split in ("train", "val", "test"):
        source_images = args.source / "images" / split
        source_labels = args.source / "labels" / split
        output_images = args.output / "images" / split
        output_labels = args.output / "labels" / split
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)
        if not source_images.is_dir():
            print(f"Skipping missing split: {source_images}")
            continue

        for image in sorted(source_images.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(image, output_images / image.name)
            label_source = source_labels / f"{image.stem}.txt"
            person_count = filter_label_file(label_source, output_labels / f"{image.stem}.txt")
            totals["images"] += 1
            totals["persons"] += person_count
            totals["backgrounds"] += int(person_count == 0)

    dataset_yaml = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "Person"},
    }
    (args.output / "hit_uav_person.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))
    print(f"Created: {args.output.resolve()}")
    print(totals)


if __name__ == "__main__":
    main()
