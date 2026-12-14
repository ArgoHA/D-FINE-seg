import gc
import platform
import time
from pathlib import Path
from shutil import rmtree
from typing import Dict, Tuple

import cv2
import hydra
import numpy as np
import pandas as pd
import torch
from loguru import logger
from omegaconf import DictConfig
from tabulate import tabulate
from torch.utils.data import DataLoader
from tqdm import tqdm

from dfine_seg.config.resolve import CONFIG_NAME, config_dir
from dfine_seg.dl.dataset import Loader, read_image_hwc
from dfine_seg.dl.utils import (
    encode_sample_masks_to_rle,
    get_latest_experiment_name,
    kpts_meta,
    poly_abs_to_mask,
    process_boxes,
    process_kpts,
    tiling_meta,
    visualize,
    visualize_sem_seg,
)
from dfine_seg.dl.validator import SemSegValidator, Validator
from dfine_seg.infer.tiler import Tiler

IS_MACOS = platform.system() == "Darwin"


class BenchLoader(Loader):
    def build_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        val_loader = self._build_dataloader_impl(self._make_dataset("val", mode="bench"))

        test_loader = None
        if len(self.splits["test"]):
            test_loader = self._build_dataloader_impl(self._make_dataset("test", mode="bench"))

        return val_loader, test_loader


def test_model_sem_seg(
    test_loader: DataLoader,
    data_path: Path,
    output_path: Path,
    model,
    name: str,
    num_classes: int,
    ignore_index: int,
    label_to_name: Dict[int, str],
    to_visualize: bool,
    max_vis: int = 20,
):
    """mIoU/pixel_acc at original resolution (same protocol as training eval) + latency."""
    logger.info(f"Testing {name} model")
    validator = SemSegValidator(num_classes, label_to_name, ignore_index)
    latency = []

    if to_visualize:
        output_path = output_path / name
        output_path.mkdir(exist_ok=True, parents=True)

    # Warmup iterations
    first_batch = next(iter(test_loader))
    warmup_path = first_batch[2][0]
    warmup_img = read_image_hwc(data_path / "images" / warmup_path)
    warmup_is_npy = Path(warmup_path).suffix.lower() == ".npy"
    for _ in range(10):
        _ = model(warmup_img, bgr=not warmup_is_npy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    n_vis = 0
    for _, _, img_paths in tqdm(test_loader, total=len(test_loader)):
        for img_path in img_paths:
            img = read_image_hwc(data_path / "images" / img_path)
            is_npy = Path(img_path).suffix.lower() == ".npy"

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = model(img, bgr=not is_npy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency.append((time.perf_counter() - t0) * 1000)

            pred_map = preds[0]["sem_seg"].cpu()
            mask_path = data_path / "labels" / f"{Path(img_path).stem}.png"
            gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                raise FileNotFoundError(f"Can't read GT mask {mask_path}")
            validator.update(pred_map, torch.from_numpy(gt))

            if to_visualize and n_vis < max_vis:
                visualize_sem_seg(
                    img_path,
                    gt,
                    pred_map.numpy(),
                    dataset_path=data_path / "images",
                    path_to_save=output_path,
                    n_classes=num_classes,
                    ignore_index=ignore_index,
                )
                n_vis += 1

    metrics = validator.compute_metrics()
    metrics["latency"] = round(np.mean(latency[1:]), 2)
    return metrics


def test_model(
    test_loader: DataLoader,
    data_path: Path,
    output_path: Path,
    model,
    name: str,
    conf_thresh: float,
    iou_thresh: float,
    to_visualize: bool,
    processed_size: Tuple[int, int],
    keep_ratio: bool,
    device: str,
    label_to_name: Dict[int, str],
    compute_maps: bool,
    to_draw_gt: bool,
    kpts_meta: Dict = None,
):
    logger.info(f"Testing {name} model")
    latency = []
    batch = 0
    all_gt = []
    all_preds = []

    if to_visualize:
        output_path = output_path / name
        output_path.mkdir(exist_ok=True, parents=True)

    # Warmup iterations
    first_batch = next(iter(test_loader))
    warmup_path = first_batch[2][0]
    warmup_img = read_image_hwc(data_path / "images" / warmup_path)
    warmup_is_npy = Path(warmup_path).suffix.lower() == ".npy"
    for _ in range(10):
        _ = model(warmup_img, bgr=not warmup_is_npy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for _, targets, img_paths in tqdm(test_loader, total=len(test_loader)):
        for img_path, target in zip(img_paths, targets):
            img = read_image_hwc(data_path / "images" / img_path)
            is_npy = Path(img_path).suffix.lower() == ".npy"

            # laod GT
            gt_boxes = process_boxes(
                target["boxes"][None],
                processed_size,
                target["orig_size"][None],
                keep_ratio,
                device,
            )[batch].cpu()

            gt_labels = target["labels"]

            if "masks" in target:
                # GT masks rasterized from original-resolution polygons (see audit A2);
                # `polys` is empty for background images and the detection task.
                polys = target.get("polys")
                H0 = int(target["orig_size"][0])
                W0 = int(target["orig_size"][1])
                if polys:
                    gt_masks = torch.from_numpy(
                        np.stack([poly_abs_to_mask(parts, H0, W0) for parts in polys], axis=0)
                    ).to(torch.uint8)
                else:
                    gt_masks = torch.zeros((0, H0, W0), dtype=torch.uint8)

            gt_dict = {"boxes": gt_boxes, "labels": gt_labels.int()}
            if "masks" in target:
                gt_dict["masks"] = gt_masks
            if kpts_meta:
                kp = process_kpts(
                    target["kpts"][None], processed_size, target["orig_size"][None], keep_ratio
                )[0]
                kp[kp[..., 2] == 0, :2] = 0
                gt_dict["kpts"], gt_dict["areas"] = kp, target.get("areas")
            all_gt.append(gt_dict)

            # inference with CUDA synchronization for accurate timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model_preds = model(img, bgr=not is_npy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency.append((time.perf_counter() - t0) * 1000)

            # prepare preds
            pred_dict = {
                "boxes": model_preds[batch]["boxes"].cpu(),
                "labels": model_preds[batch]["labels"].cpu(),
                "scores": model_preds[batch]["scores"].cpu(),
            }
            if "masks" in model_preds[batch]:
                pred_dict["masks"] = model_preds[batch]["masks"].cpu()
            if "kpts" in model_preds[batch]:
                pred_dict["kpts"] = model_preds[batch]["kpts"].float().cpu()

            all_preds.append(pred_dict)

            gt_to_vis = [gt_dict]
            if not to_draw_gt:
                gt_to_vis = [{"boxes": [], "labels": []}]

            if to_visualize:
                visualize(
                    img_paths,
                    gt_to_vis,
                    [pred_dict],
                    dataset_path=data_path / "images",
                    path_to_save=output_path,
                    label_to_name=label_to_name,
                    kpts_meta=kpts_meta,
                )

            # RLE-encode masks (no-op for detect) so whole-dataset accumulation stays small
            encode_sample_masks_to_rle(gt_dict)
            encode_sample_masks_to_rle(pred_dict)

    validator = Validator(
        all_gt,
        all_preds,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        label_to_name=label_to_name,
        compute_maps=compute_maps,  # as inference done with a conf threshold, mAPs don't make much sense
        kpts_meta=kpts_meta,
    )

    metrics = validator.compute_metrics(extended=False)
    metrics["latency"] = round(np.mean(latency[1:]), 1)
    return metrics


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig):
    torch.multiprocessing.set_sharing_strategy("file_system")

    conf_thresh = cfg.train.conf_thresh
    iou_thresh = 0.5
    compute_maps = False
    to_visualize = cfg.get("bench", {}).get("save_images", True)
    to_draw_gt = True
    nms = True

    # upd this to skip some formats even if they exist; overridable via bench.formats (research loop)
    # litert omitted: paused (litert-torch caps torch<2.13); add it back by name to bench it
    formats_to_bench = cfg.get("bench", {}).get(
        "formats", ["torch", "tensorrt", "onnx", "openvino", "coreml"]
    )

    ov_half = cfg.export.half
    if IS_MACOS:
        ov_half = False

    cfg.exp = get_latest_experiment_name(cfg.exp, cfg.train.path_to_save)
    models_path = Path(cfg.train.path_to_save)

    if "torch" in formats_to_bench:
        from dfine_seg.infer.torch_model import TorchModel

        torch_model = TorchModel(
            model_name=cfg.model_name,
            model_path=models_path / "model.pt",
            n_outputs=len(cfg.train.label_to_name),
            input_width=cfg.train.img_size[1],
            input_height=cfg.train.img_size[0],
            conf_thresh=conf_thresh,
            rect=cfg.export.dynamic_input,
            keep_ratio=cfg.train.keep_ratio,
            apply_nms=nms,
            channels=cfg.train.in_channels,
            task=cfg.task,
            # like-for-like latency with exported graphs that carry the probs output
            sem_seg_probs=cfg.task == "sem_seg" and cfg.export.get("sem_seg_probs", False),
        )

    if IS_MACOS:
        coreml_path = models_path / "model.mlpackage"
        if coreml_path.exists() and "coreml" in formats_to_bench:
            from dfine_seg.infer.coreml_model import CoreMLModel

            coreml_model = CoreMLModel(
                model_path=coreml_path,
                conf_thresh=conf_thresh,
                rect=False,
                keep_ratio=cfg.train.keep_ratio,
                apply_nms=nms,
            )
        coreml_int8_path = models_path / "model_int8.mlpackage"
        if coreml_int8_path.exists() and "coreml" in formats_to_bench:
            coreml_int8_model = CoreMLModel(
                model_path=coreml_int8_path,
                conf_thresh=conf_thresh,
                rect=False,
                keep_ratio=cfg.train.keep_ratio,
                apply_nms=nms,
            )
    else:
        trt_path = models_path / "model.engine"
        trt_int8_path = models_path / "model_int8.engine"
        if "tensorrt" in formats_to_bench and (trt_path.exists() or trt_int8_path.exists()):
            from dfine_seg.infer.trt_model import TRTModel
        if trt_path.exists() and "tensorrt" in formats_to_bench:
            trt_model = TRTModel(
                model_path=trt_path,
                conf_thresh=conf_thresh,
                rect=False,
                keep_ratio=cfg.train.keep_ratio,
                apply_nms=nms,
            )
        if trt_int8_path.exists() and "tensorrt" in formats_to_bench:
            trt_int8_model = TRTModel(
                model_path=trt_int8_path,
                conf_thresh=conf_thresh,
                rect=False,
                keep_ratio=cfg.train.keep_ratio,
                apply_nms=nms,
            )

    ov_path = models_path / "model.xml"
    if ov_path.exists() and "openvino" in formats_to_bench:
        from dfine_seg.infer.ov_model import OVModel

        ov_model = OVModel(
            model_path=ov_path,
            conf_thresh=conf_thresh,
            rect=cfg.export.dynamic_input,
            half=ov_half,
            keep_ratio=cfg.train.keep_ratio,
            max_batch_size=1,
            apply_nms=nms,
        )

    onnx_path = models_path / "model.onnx"
    if onnx_path.exists() and "onnx" in formats_to_bench:
        from dfine_seg.infer.onnx_model import ONNXModel

        onnx_model = ONNXModel(
            model_path=onnx_path,
            conf_thresh=conf_thresh,
            rect=False,
            keep_ratio=cfg.train.keep_ratio,
            apply_nms=nms,
        )

    ov_int8_path = models_path / "model_int8.xml"
    if ov_int8_path.exists() and "openvino" in formats_to_bench:
        ov_int8_model = OVModel(
            model_path=ov_int8_path,
            conf_thresh=conf_thresh,
            rect=cfg.export.dynamic_input,
            half=ov_half,
            keep_ratio=cfg.train.keep_ratio,
            max_batch_size=1,
            apply_nms=nms,
        )

    litert_path = models_path / "model.tflite"
    if litert_path.exists() and "litert" in formats_to_bench:
        from dfine_seg.infer.litert_model import LiteRTModel

        litert_model = LiteRTModel(
            model_path=litert_path,
            n_outputs=len(cfg.train.label_to_name),
            conf_thresh=conf_thresh,
            rect=False,
            keep_ratio=cfg.train.keep_ratio,
            apply_nms=nms,
        )

    litert_int8_path = models_path / "model_int8.tflite"
    if litert_int8_path.exists() and "litert" in formats_to_bench:
        litert_int8_model = LiteRTModel(
            model_path=litert_int8_path,
            n_outputs=len(cfg.train.label_to_name),
            conf_thresh=conf_thresh,
            rect=False,
            keep_ratio=cfg.train.keep_ratio,
            apply_nms=nms,
        )

    data_path = Path(cfg.train.data_path)
    val_loader, test_loader = BenchLoader(
        root_path=data_path,
        img_size=tuple(cfg.train.img_size),
        batch_size=1,
        num_workers=0,  # no concurrent decoder thread contending with the timed inference call
        cfg=cfg,
        debug_img_processing=False,
    ).build_dataloaders()

    loader_to_use = test_loader if test_loader is not None else val_loader
    logger.info(
        f"Using {'test' if test_loader is not None else 'validation'}"
        f" set with {len(loader_to_use.dataset)} samples for benchmarking"
    )

    output_path = Path(cfg.train.bench_img_path)
    if to_visualize and output_path.exists():
        rmtree(output_path)

    all_metrics = {}
    models = {}
    if "torch" in formats_to_bench:
        models["PyTorch"] = torch_model
    if onnx_path.exists() and "onnx" in formats_to_bench:
        models["ONNX"] = onnx_model
    if ov_path.exists() and "openvino" in formats_to_bench:
        models["OpenVINO"] = ov_model
    if ov_int8_path.exists() and "openvino" in formats_to_bench:
        models["OpenVINO INT8"] = ov_int8_model
    if litert_path.exists() and "litert" in formats_to_bench:
        models["LiteRT"] = litert_model
    if litert_int8_path.exists() and "litert" in formats_to_bench:
        models["LiteRT INT8"] = litert_int8_model
    if IS_MACOS:
        if coreml_path.exists() and "coreml" in formats_to_bench:
            models["CoreML"] = coreml_model
        if coreml_int8_path.exists() and "coreml" in formats_to_bench:
            models["CoreML INT8"] = coreml_int8_model
    else:
        if trt_path.exists() and "tensorrt" in formats_to_bench:
            models["TensorRT"] = trt_model
        if trt_int8_path.exists() and "tensorrt" in formats_to_bench:
            models["TensorRT INT8"] = trt_int8_model

    for model_name in list(models.keys()):
        model = models.pop(model_name)  # drop ref so backend frees after its run
        if tiling := tiling_meta(cfg):  # full images in, tiles merged back
            model = Tiler(model, **tiling)
        if cfg.task == "sem_seg":
            all_metrics[model_name] = test_model_sem_seg(
                loader_to_use,
                data_path,
                Path(cfg.train.bench_img_path),
                model,
                model_name,
                num_classes=len(cfg.train.label_to_name),
                ignore_index=int(cfg.train.sem_seg.ignore_index),
                label_to_name=cfg.train.label_to_name,
                to_visualize=to_visualize,
            )
        else:
            all_metrics[model_name] = test_model(
                loader_to_use,
                data_path,
                Path(cfg.train.bench_img_path),
                model,
                model_name,
                conf_thresh,
                iou_thresh,
                to_visualize=to_visualize,
                processed_size=tuple(cfg.train.img_size),
                keep_ratio=cfg.train.keep_ratio,
                device=cfg.train.device,
                label_to_name=cfg.train.label_to_name,
                compute_maps=compute_maps,
                to_draw_gt=to_draw_gt,
                kpts_meta=kpts_meta(cfg),
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = pd.DataFrame.from_dict(all_metrics, orient="index").round(3)
    metrics.to_csv(Path(cfg.train.path_to_save) / "bench_metrics.csv")
    tabulated_data = tabulate(metrics, headers="keys", tablefmt="pretty", showindex=True)
    print("\n" + tabulated_data)


if __name__ == "__main__":
    main()
