"""YOLO26 behind the D-FINE-seg inference interface, so both run through the same bench.

Kept out of the dfine_seg package: Ultralytics is AGPL-3.0 and not a dependency. Inference uses
Ultralytics' own predictor (its pre- and postprocessing, masks at the original resolution).
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from ultralytics import YOLO


class YOLOModel:
    def __init__(
        self,
        model_path: str | Path,
        task: str,  # detect | segment; a .engine file name does not tell Ultralytics which
        conf_thresh: float = 0.25,  # Ultralytics' default operating point
        imgsz: int = 640,
        half: bool = True,  # .pt weights only; an engine keeps its build precision
        device: Optional[str] = None,
    ) -> None:
        self.model = YOLO(str(model_path), task=task)
        self.task = task
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.half = half and device != "cpu"  # Ultralytics would run FP16 on CPU, ~20x slower
        self.device = device

    def __call__(self, img: np.ndarray, bgr: bool = True) -> List[Dict[str, torch.Tensor]]:
        if not bgr:
            img = np.ascontiguousarray(img[..., ::-1])  # Ultralytics expects BGR arrays
        res = self.model.predict(
            img,
            conf=self.conf_thresh,
            imgsz=self.imgsz,
            half=self.half,
            device=self.device,
            retina_masks=True,  # masks at the original image size
            verbose=False,
        )[0]
        out = {
            "boxes": res.boxes.xyxy.float(),
            "scores": res.boxes.conf.float(),
            "labels": res.boxes.cls.long(),
        }
        if self.task == "segment":
            if res.masks is None:
                out["masks"] = torch.zeros((0, *img.shape[:2]), dtype=torch.uint8)
            else:
                out["masks"] = res.masks.data.to(torch.uint8)
        return [out]
