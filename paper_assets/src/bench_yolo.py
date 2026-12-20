"""Bench a YOLO26 model the way `dfine bench` benches D-FINE-seg: same split, Validator, timer.

    uv run --with ultralytics==8.4.6 --with "opencv-python<5" python -m paper_assets.src.bench_yolo \
        -cd paper_assets/presets -cn taco train.root=/abs/taco model_name=s

Weights default to <train.root>/runs/<task>/<model_name>/weights/best.engine (train_yolo.py);
`+yolo_weights=/abs/best.pt` benches another file. Writes bench_metrics.csv next to weights/.
"""

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from tabulate import tabulate

from dfine_seg.config.resolve import CONFIG_NAME, config_dir
from dfine_seg.dl.bench import BenchLoader, test_model
from paper_assets.src.yolo_model import YOLOModel


def yolo_weights(cfg: DictConfig) -> Path:
    if cfg.get("yolo_weights"):
        return Path(cfg.yolo_weights)
    return Path(cfg.train.root) / "runs" / cfg.task / cfg.model_name / "weights" / "best.engine"


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    weights = yolo_weights(cfg)
    conf = float(cfg.get("yolo_conf", 0.25))
    device = "0" if cfg.train.device == "cuda" else cfg.train.device  # Ultralytics device syntax
    model = YOLOModel(weights, cfg.task, conf, imgsz=cfg.train.img_size[0], device=device)

    data_path = Path(cfg.train.data_path)
    val_loader, test_loader = BenchLoader(
        root_path=data_path,
        img_size=tuple(cfg.train.img_size),
        batch_size=1,
        num_workers=0,
        cfg=cfg,
    ).build_dataloaders()
    loader = test_loader if test_loader is not None else val_loader  # VisDrone: test-dev

    name = f"YOLO26{'-seg' if cfg.task == 'segment' else ''} {cfg.model_name.upper()}"
    metrics = test_model(
        loader,
        data_path,
        Path(cfg.train.bench_img_path),
        model,
        name,
        conf_thresh=conf,
        iou_thresh=0.5,
        to_visualize=False,
        processed_size=tuple(cfg.train.img_size),
        keep_ratio=cfg.train.keep_ratio,
        device=cfg.train.device,
        label_to_name=cfg.train.label_to_name,
        compute_maps=False,
        to_draw_gt=False,
    )
    df = pd.DataFrame.from_dict({name: metrics}, orient="index").round(3)
    df.to_csv(weights.parent.parent / "bench_metrics.csv")
    print("\n" + tabulate(df, headers="keys", tablefmt="pretty"))


if __name__ == "__main__":
    main()
