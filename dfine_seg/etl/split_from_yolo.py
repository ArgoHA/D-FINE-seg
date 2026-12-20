from pathlib import Path

import hydra
from omegaconf import DictConfig

from dfine_seg.config.resolve import CONFIG_NAME, config_dir


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    """Write train/val(/test).csv for train.data_path from a YOLO images/{train,val,test} layout."""
    data_path = Path(cfg.train.data_path)
    # Hydra `+key=` addition, so the source dir isn't baked in:
    #   python -m dfine_seg.etl.split_from_yolo +yolo_data_path=/abs/yolo_data
    if not cfg.get("yolo_data_path"):
        raise ValueError("pass the YOLO dataset dir: `+yolo_data_path=/abs/path`")
    yolo_data_path = Path(cfg.yolo_data_path)

    data_path.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        if split == "test" and not (yolo_data_path / "images" / split).is_dir():
            continue
        f_paths = sorted(
            x.name
            for x in (yolo_data_path / "images" / split).iterdir()
            if not x.name.startswith(".")
        )
        with open(data_path / f"{split}.csv", "w") as f:
            for f_path in f_paths:
                f.write(f_path + "\n")


if __name__ == "__main__":
    main()
