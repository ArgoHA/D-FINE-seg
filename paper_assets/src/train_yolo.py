"""Train and export the YOLO26 baselines for the TACO / VisDrone benchmarks.

Ultralytics (AGPL-3.0) is not a D-FINE-seg dependency; run with it overlaid:
    uv run --with ultralytics==8.4.6 --with "opencv-python<5" python paper_assets/src/train_yolo.py \
        --data /abs/taco/data/yolo_data/dataset.yaml --project /abs/taco --task segment --sizes s

Weights land in <project>/runs/<task>/<size>/weights/ (best.pt and the TensorRT best.engine).
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

BATCH = {"n": 24, "s": 24, "m": 12, "l": 10, "x": 8}  # batch sizes used for the published runs


def run(size: str, task: str, data: str, project: Path, epochs: int, export: bool) -> None:
    model = YOLO(f"yolo26{size}-seg.pt" if task == "segment" else f"yolo26{size}.pt")
    model.train(
        data=data,
        epochs=epochs,
        imgsz=640,
        batch=BATCH[size],
        name=size,
        project=project / "runs" / task,
        exist_ok=True,
    )
    if export:
        best = YOLO(project / "runs" / task / size / "weights" / "best.pt")
        best.export(format="engine", half=True, dynamic=False, batch=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="YOLO dataset yaml, e.g. VisDrone.yaml")
    ap.add_argument("--project", type=Path, required=True, help="project root (train.root)")
    ap.add_argument("--task", choices=("detect", "segment"), required=True)
    ap.add_argument("--sizes", default="n,s,m,l,x", help="comma-separated model sizes")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--no-export", action="store_true", help="skip the TensorRT FP16 export")
    args = ap.parse_args()
    for size in args.sizes.split(","):
        run(size, args.task, args.data, args.project, args.epochs, not args.no_export)


if __name__ == "__main__":
    main()
