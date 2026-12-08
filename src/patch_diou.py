"""Enable or restore DIoU in the installed Ultralytics loss implementation.

This is intentionally guarded because the exact source text can change between
Ultralytics releases. The project was run with Ultralytics 8.4.230.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
from pathlib import Path


OLD = "xywh=False, CIoU=True"
NEW = "xywh=False, DIoU=True"


def loss_path() -> Path:
    import ultralytics

    return Path(ultralytics.__file__).parent / "utils" / "loss.py"


def enable() -> Path:
    path = loss_path()
    backup = path.with_suffix(".py.ciou_backup")
    text = path.read_text()
    if NEW in text:
        print(f"DIoU is already enabled in {path}")
        return path
    if OLD not in text:
        raise RuntimeError(
            f"Expected '{OLD}' in {path}, but it was not found. "
            "Check the Ultralytics version before modifying the loss."
        )
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text.replace(OLD, NEW, 1))
    import ultralytics.utils.loss as loss_module

    importlib.reload(loss_module)
    print(f"DIoU enabled successfully: {path}")
    return path


def restore() -> Path:
    path = loss_path()
    backup = path.with_suffix(".py.ciou_backup")
    if not backup.exists():
        raise FileNotFoundError(f"No backup found at {backup}")
    shutil.copy2(backup, path)
    import ultralytics.utils.loss as loss_module

    importlib.reload(loss_module)
    print(f"Original CIoU loss restored: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("enable", "restore"))
    args = parser.parse_args()
    (enable if args.action == "enable" else restore)()
