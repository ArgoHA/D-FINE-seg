import threading
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
from numpy.typing import NDArray
from torchvision.ops import nms


class ONNXModel:
    def __init__(
        self,
        model_path: str,
        conf_thresh: float | List[float] = 0.5,
        binarize_masks: bool = True,
        mask_threshold: float = 0.5,
        rect: bool = False,
        keep_ratio: bool = False,
        device: str | None = None,
        apply_nms: bool = True,
        nms_iou_thresh: float = 0.7,
        labels_to_use: List[int] = None,  # empty -> keep all classes; else keep only these ids
        input_width: int = None,  # for dynamic-H/W graphs; None -> ONNX img_size metadata
        input_height: int = None,
    ):
        self.model_path = model_path
        self.input_width = input_width
        self.input_height = input_height
        self.rect = rect
        self.keep_ratio = keep_ratio
        self.binarize_masks = binarize_masks
        self.mask_threshold = mask_threshold
        self.np_dtype = np.float32
        # resize output, reused across calls: a fresh array each call is returned to the OS and
        # page-faulted back in on the next (+2.7 ms per image at 1600x2848 on TRT). One buffer
        # per thread: this wrapper may be called from several threads at once.
        self._local = threading.local()

        self.device = device or "cpu"
        self.apply_nms = apply_nms
        self.nms_iou_thresh = nms_iou_thresh
        self.labels_to_use = labels_to_use or []

        self._load_model()
        self._read_model_metadata()

        # No class count anywhere: the fused graph emits labels, and a per-class list carries
        # its own length.
        if np.ndim(conf_thresh) == 0 and not 0.0 <= conf_thresh <= 1.0:
            # Catches the old `Model(path, n_outputs)` positional call, which would otherwise
            # land the class count in conf_thresh and silently return nothing.
            raise ValueError(
                f"conf_thresh must be in [0, 1], got {conf_thresh!r}. The n_outputs argument "
                "was removed - this wrapper reads everything it needs from the graph."
            )
        self.conf_thresh = self._prep_conf(conf_thresh)

        self._test_pred()

    @staticmethod
    def _prep_conf(conf_thresh: float | List[float]) -> float | torch.Tensor:
        """One float, or a per-class tensor on the CPU, where the numpy-backed scores live."""
        if np.ndim(conf_thresh):
            return torch.as_tensor(conf_thresh, dtype=torch.float32, device="cpu")
        return float(conf_thresh)

    def _load_model(self) -> None:
        providers = ["CUDAExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
        provider_options = (
            [{"cudnn_conv_algo_search": "DEFAULT"}] if self.device == "cuda" else [{}]
        )
        # Pad_Fusion turns the stem's zero-pad into MaxPool padding, which is -inf: a wrong border
        self.model = ort.InferenceSession(
            self.model_path,
            providers=providers,
            provider_options=provider_options,
            disabled_optimizers=["Pad_Fusion"],
        )
        print(f"ONNX model loaded: {self.model_path} on {self.device}")

    def _read_model_metadata(self):
        """Auto-read input_size, channel count, and detect graph type from the ONNX model."""
        inp = self.model.get_inputs()[0]
        self.channels = int(inp.shape[1])
        # images per call (Tiler batches tiles by it): the graph's batch, 8 if dynamic
        self.max_batch_size = inp.shape[0] if isinstance(inp.shape[0], int) else 8
        h, w = inp.shape[2], inp.shape[3]
        # sem_seg graph = label map [+ probs]; fused detection graphs have >= 3 outputs
        self.output_names = [o.name for o in self.model.get_outputs()]
        self.sem_seg = len(self.output_names) <= 2
        self.has_masks = "masks" in self.output_names
        self.has_kpts = "kpts" in self.output_names
        explicit = (self.input_height, self.input_width)
        if (explicit[0] is None) != (explicit[1] is None):
            raise ValueError("Pass both input_height and input_width, or neither.")
        if isinstance(h, int) and isinstance(w, int):
            if explicit[0] is not None and explicit != (h, w):
                raise ValueError(
                    f"{self.model_path} is a static {h}x{w} graph, it cannot run at "
                    f"{explicit[0]}x{explicit[1]}. Re-export with export.dynamic_input=true."
                )
            self.input_size = (h, w)  # (H, W)
        else:
            # Dynamic H/W: explicit args, else the img_size our export writes into the metadata
            if explicit[0] is not None:
                self.input_size = explicit
            else:
                meta = self.model.get_modelmeta().custom_metadata_map
                self.input_size = tuple(map(int, meta["img_size"].split("x")))

    def _test_pred(self) -> None:
        dummy = np.random.randint(0, 255, size=(1100, 1000, self.channels), dtype=np.uint8)
        proc, proc_sz, orig_sz = self._prepare_inputs(dummy)
        out = self._predict(proc)
        self._postprocess(out, proc_sz, orig_sz)

    @staticmethod
    def rescale_boxes(boxes, processed_sizes, orig_sizes, keep_ratio):
        """Rescale absolute xyxy boxes from input-size space to original image size."""
        out = boxes.clone()
        for i in range(boxes.shape[0]):
            if keep_ratio:
                out[i] = scale_boxes_ratio_kept(out[i], processed_sizes[i], orig_sizes[i])
            else:
                out[i] = scale_boxes(out[i], orig_sizes[i], processed_sizes[i])
        return out

    @staticmethod
    def rescale_kpts(kpts, processed_sizes, orig_sizes, keep_ratio):
        """[B, K, N, 4] keypoints, x/y absolute in input-size space -> original image size.
        Not clipped: a point may lie outside the image."""
        out = kpts.clone()
        for i in range(kpts.shape[0]):
            proc_h, proc_w = processed_sizes[i]
            h0, w0 = orig_sizes[i]
            if keep_ratio:
                gain = min(proc_h / h0, proc_w / w0)
                out[i, ..., 0] = (out[i, ..., 0] - round((proc_w - w0 * gain) / 2 - 0.1)) / gain
                out[i, ..., 1] = (out[i, ..., 1] - round((proc_h - h0 * gain) / 2 - 0.1)) / gain
            else:
                out[i, ..., 0] *= w0 / proc_w
                out[i, ..., 1] *= h0 / proc_h
        return out

    @staticmethod
    def process_masks(
        pred_masks,  # Tensor [B, Q, Hm, Wm] or [Q, Hm, Wm]
        processed_size,  # (H, W) of network input (after your A.Compose)
        orig_sizes,  # sequence of B (H, W) pairs - keep it on the host, it is only read there
        keep_ratio: bool,
    ) -> List[torch.Tensor]:
        """Resize masks to original size (half on CUDA), handling letterbox padding if needed."""
        single = pred_masks.dim() == 3  # [Q,Hm,Wm]
        if single:
            pred_masks = pred_masks.unsqueeze(0)  # -> [1,Q,Hm,Wm]

        B, Q, Hm, Wm = pred_masks.shape
        proc_h, proc_w = int(processed_size[0]), int(processed_size[1])

        out = []
        for b in range(B):
            H0, W0 = int(orig_sizes[b][0]), int(orig_sizes[b][1])
            m = pred_masks[b]  # [Q, Hm, Wm]

            if keep_ratio:
                # Compute same gain/pad as in scale_boxes_ratio_kept
                gain = min(proc_h / H0, proc_w / W0)
                padw = round((proc_w - W0 * gain) / 2 - 0.1)
                padh = round((proc_h - H0 * gain) / 2 - 0.1)

                # Calculate crop region in mask space (scaled from processed_size to mask_size)
                scale_h, scale_w = Hm / proc_h, Wm / proc_w
                y1 = int(max(padh, 0) * scale_h)
                y2 = int((proc_h - max(padh, 0)) * scale_h)
                x1 = int(max(padw, 0) * scale_w)
                x2 = int((proc_w - max(padw, 0)) * scale_w)
                m = m[:, y1:y2, x1:x2]  # [Q, cropped_h, cropped_w]

            # Single resize directly to original size, in fp16 on GPU: this is the largest
            # tensor in postprocess ([Q, H0, W0]) and it is only compared against a
            # threshold afterwards. No clamp - bilinear of values already in [0,1] is a
            # convex combination, so it cannot leave [0,1].
            if m.is_cuda:  # on CPU, half interpolate is ~1.7x slower than float
                m = m.half()
            m = torch.nn.functional.interpolate(
                m.unsqueeze(0), size=(H0, W0), mode="bilinear", align_corners=False
            ).squeeze(0)  # [Q, H0, W0]
            out.append(m)

        return [out[0]] if single else out

    def _compute_nearest_size(self, shape, target_size, stride=32) -> Tuple[int, int]:
        """Get nearest size that is divisible by 32"""
        scale = target_size / max(shape)
        new_shape = [int(round(dim * scale)) for dim in shape]
        return [max(stride, int(np.ceil(dim / stride) * stride)) for dim in new_shape]

    def _preprocess(self, img: NDArray, stride: int = 32, bgr: bool = True) -> torch.tensor:
        if not self.keep_ratio:  # simple resize
            # into this thread's reused buffer (cv2 reallocates it on a shape or dtype change)
            self._local.resized = cv2.resize(
                img,
                (self.input_size[1], self.input_size[0]),
                dst=getattr(self._local, "resized", None),
                interpolation=cv2.INTER_LINEAR,
            )
            img = self._local.resized
        elif self.rect:  # keep ratio and cut paddings
            target_height, target_width = self._compute_nearest_size(
                img.shape[:2], max(*self.input_size)
            )
            img = letterbox(img, (target_height, target_width), stride=stride, auto=False)[0]
        else:  # keep ratio adding paddings
            img = letterbox(
                img, (self.input_size[0], self.input_size[1]), stride=stride, auto=False
            )[0]

        # 3ch BGR (cv2.imread) needs a swap; 3ch .npy is RGB already; >3ch is RGB+extras.
        if self.channels == 3 and bgr:
            img = img[:, :, ::-1].transpose(2, 0, 1)
        else:
            img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img, dtype=self.np_dtype)
        img /= 255.0
        return img

    def _prepare_inputs(self, inputs, bgr: bool = True):
        original_sizes = []
        processed_sizes = []

        if isinstance(inputs, np.ndarray) and inputs.ndim == 3:  # single image
            processed_inputs = self._preprocess(inputs, bgr=bgr)[None]
            original_sizes.append((inputs.shape[0], inputs.shape[1]))
            processed_sizes.append((processed_inputs[0].shape[1], processed_inputs[0].shape[2]))

        elif isinstance(inputs, (list, np.ndarray)):  # batch: BHWC or a list of HWC arrays
            processed_inputs = np.zeros(
                (len(inputs), self.channels, self.input_size[0], self.input_size[1]),
                dtype=self.np_dtype,
            )
            for idx, image in enumerate(inputs):
                processed_inputs[idx] = self._preprocess(image, bgr=bgr)
                original_sizes.append((image.shape[0], image.shape[1]))
                processed_sizes.append(
                    (processed_inputs[idx].shape[1], processed_inputs[idx].shape[2])
                )
        return processed_inputs, processed_sizes, original_sizes

    def _predict(self, inputs: NDArray) -> List[NDArray]:
        ort_inputs = {self.model.get_inputs()[0].name: inputs.astype(self.np_dtype)}
        return self.model.run(None, ort_inputs)

    def _postprocess_sem_seg(
        self, outputs, processed_sizes, original_sizes
    ) -> List[Dict[str, torch.Tensor]]:
        """Engine (fused graph): 1/4 logits -> bilinear upsample to model input size -> argmax.
        Here: per-image NEAREST resize of the label map to original size (letterbox pads cropped
        first).
        """
        maps = np.asarray(outputs[0])  # [B, H, W] int
        # export.sem_seg_probs: [B, C, H/4, W/4] softmax
        probs = np.asarray(outputs[1], dtype=np.float32) if len(outputs) > 1 else None
        if self.labels_to_use:  # ids not requested -> 255 (ignore/void, not class 0)
            maps = np.where(np.isin(maps, self.labels_to_use), maps, 255)
        results = []
        for b in range(maps.shape[0]):
            m = maps[b].astype(np.uint8)
            H0, W0 = int(original_sizes[b][0]), int(original_sizes[b][1])
            if self.keep_ratio:
                proc_h, proc_w = int(processed_sizes[b][0]), int(processed_sizes[b][1])
                gain = min(proc_h / H0, proc_w / W0)
                padw = round((proc_w - W0 * gain) / 2 - 0.1)
                padh = round((proc_h - H0 * gain) / 2 - 0.1)
                m = m[max(padh, 0) : proc_h - max(padh, 0), max(padw, 0) : proc_w - max(padw, 0)]
            m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_NEAREST_EXACT)
            res = {"sem_seg": torch.from_numpy(m)}
            if probs is not None:
                tf = sem_seg_probs_transform(
                    (H0, W0), processed_sizes[b], probs.shape[2:], self.keep_ratio
                )
                res["sem_seg_probs"] = torch.from_numpy(probs[b])
                res["sem_seg_probs_tf"] = torch.from_numpy(tf)
            results.append(res)
        return results

    def _postprocess(
        self,
        outputs: List[NDArray],
        processed_sizes: List[Tuple[int, int]],
        original_sizes: List[Tuple[int, int]],
        conf_thresh: float | List[float] | None = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """Confidence filtering + box rescaling + mask resize."""
        if self.sem_seg:
            return self._postprocess_sem_seg(outputs, processed_sizes, original_sizes)
        labels = torch.from_numpy(outputs[0])  # [B, K]
        boxes = torch.from_numpy(outputs[1])  # [B, K, 4], absolute xyxy in input_size space
        scores = torch.from_numpy(outputs[2])  # [B, K]
        named = dict(zip(self.output_names, outputs))
        pred_masks = torch.from_numpy(named["masks"]) if self.has_masks else None  # [B,K,Hm,Wm]
        kpts = None
        if self.has_kpts:  # [B, K, N, 4]
            kpts = torch.from_numpy(named["kpts"]).float()
            kpts = self.rescale_kpts(kpts, processed_sizes, original_sizes, self.keep_ratio)
        B = labels.shape[0]

        boxes = self.rescale_boxes(boxes, processed_sizes, original_sizes, self.keep_ratio)

        conf_thresh = self.conf_thresh if conf_thresh is None else self._prep_conf(conf_thresh)
        # inverted (crossed FDR edges) or zero-area boxes are not detections
        box_ok = (boxes[..., 2:] > boxes[..., :2]).all(-1)  # [B, K]

        results = []
        for b in range(B):
            sb, lb, bb = scores[b], labels[b], boxes[b]

            conf_keep = sb >= (conf_thresh if type(conf_thresh) is float else conf_thresh[lb])
            conf_keep &= box_ok[b]
            if self.labels_to_use:  # restrict to requested class ids
                lbl_set = torch.as_tensor(self.labels_to_use, device=lb.device, dtype=lb.dtype)
                conf_keep &= torch.isin(lb, lbl_set)
            # index once and reuse: boolean indexing would re-run nonzero (and re-sync) per tensor
            keep_indices = torch.nonzero(conf_keep, as_tuple=True)[0]
            sb, lb, bb = sb[keep_indices], lb[keep_indices], bb[keep_indices]

            if self.apply_nms and bb.numel() > 0:
                nms_keep = nms(bb, sb, self.nms_iou_thresh)
                sb, lb, bb = sb[nms_keep], lb[nms_keep], bb[nms_keep]
                keep_indices = keep_indices[nms_keep]

            out = {"labels": lb, "boxes": bb, "scores": sb}
            if kpts is not None:
                out["kpts"] = kpts[b][keep_indices]

            if pred_masks is not None and lb.numel() > 0:
                mb = pred_masks[b][keep_indices]  # [N, Hm, Wm]
                # resize to original size (list of length 1)
                masks_list = self.process_masks(
                    mb.unsqueeze(0),
                    processed_size=processed_sizes[b],
                    orig_sizes=[original_sizes[b]],  # host-side (H, W)
                    keep_ratio=self.keep_ratio,
                )
                out["masks"] = masks_list[0]  # [K, H, W]
                if self.binarize_masks:
                    # torch bool is one byte holding 0/1, so reinterpreting it as uint8 is
                    # free; .to(uint8) would copy a tensor the size of the source image.
                    out["masks"] = (out["masks"] >= self.mask_threshold).view(torch.uint8)
                else:
                    out["masks"] = out["masks"].float()
                # clean up masks outside of the corresponding bbox
                out["masks"] = cleanup_masks(out["masks"], out["boxes"])
            elif pred_masks is not None:  # nothing kept: an empty [0, H, W], not a missing key
                dtype = torch.uint8 if self.binarize_masks else torch.float32
                out["masks"] = out["labels"].new_zeros((0, *original_sizes[b]), dtype=dtype)

            results.append(out)
        return results

    def __call__(
        self,
        inputs: NDArray[np.uint8],
        bgr: bool = True,
        conf_thresh: float | List[float] | None = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Input image as ndarray (BGR, HWC) or BHWC. Pass ``bgr=False`` for
        3-channel inputs already in RGB order (e.g., ``.npy`` read via
        ``read_image_hwc``); ignored for >3 channels.
        ``conf_thresh`` (one float or a per-class list) overrides the constructor's value for
        this call only; ignored for sem_seg.
        Output:
            List of batch size length. Each element is a dict {"labels", "boxes", "scores"}
            labels: torch.Tensor of shape (N,), dtype int64
            boxes: torch.Tensor of shape (N, 4), dtype float32, abs values
            scores: torch.Tensor of shape (N,), dtype float32
            masks (segment): torch.Tensor of shape (N, H, W), dtype uint8 0/1 (float32 probs
                with binarize_masks=False). Present even when N = 0: shape (0, H, W)
            kpts (kpts models): torch.Tensor of shape (N, K, 4), dtype float32: x, y (abs),
                presence score, visible score. All K points are returned
            sem_seg models instead return {"sem_seg": uint8 (H, W) dense label map} per image,
            + "sem_seg_probs" float32 (C, h, w): softmax at 1/4 of the model input, letterbox
            pads included, and "sem_seg_probs_tf" float32 (3, 3) mapping original-image
            pixels to probs pixels, when exported with export.sem_seg_probs.
        """
        processed_inputs, processed_sizes, original_sizes = self._prepare_inputs(inputs, bgr=bgr)
        preds = self._predict(processed_inputs)
        return self._postprocess(preds, processed_sizes, original_sizes, conf_thresh)

    @staticmethod
    def mask2poly(masks: np.ndarray, img_shape: Tuple[int, int]) -> List[np.ndarray]:
        """
        Convert binary masks to normalized polygon coordinates for YOLO segmentation format.

        Args:
            masks: Binary masks array of shape [N, H, W] where N is number of instances
            img_shape: Tuple of (height, width) of the original image

        Returns:
            List of normalized polygon coordinates, each as array of shape [num_points, 2]
            with values in range [0, 1]. Returns empty array for invalid masks.
        """
        h, w = img_shape[:2]
        polys = []

        for mask in masks:
            if not isinstance(mask, np.ndarray):
                mask = mask.numpy()
            mask = (mask > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # Get the largest contour
                contour = max(contours, key=cv2.contourArea)
                contour = contour.reshape(-1, 2)
                if len(contour) >= 3:  # Need at least 3 points for a valid polygon
                    # Normalize coordinates
                    norm_contour = contour.astype(np.float32)
                    norm_contour[:, 0] /= w
                    norm_contour[:, 1] /= h
                    polys.append(norm_contour)
                else:
                    polys.append(np.array([]))
            else:
                polys.append(np.array([]))

        return polys


def sem_seg_probs_transform(orig_hw, proc_hw, probs_hw, keep_ratio: bool) -> NDArray:
    """3x3 affine mapping an original-image pixel (x, y, 1) to sem_seg_probs pixel coords,
    integers at pixel centers (cv2 / align_corners=False convention). Mirrors preprocessing:
    stretch resize, or letterbox (resize to round(W0 * r) x round(H0 * r), pad floor(dw / 2)
    left / top), then the model's 1/4 scale. Compose with camera intrinsics as K' = tf @ K.
    """
    (H0, W0), (H, W), (h, w) = orig_hw, proc_hw, probs_hw
    if keep_ratio:
        r = min(H / H0, W / W0)
        new_w, new_h = int(round(W0 * r)), int(round(H0 * r))
        left, top = (W - new_w) // 2, (H - new_h) // 2
    else:
        new_w, new_h, left, top = W, H, 0, 0
    # orig -> input: (x + 0.5) * new_w / W0 - 0.5 + left; input -> probs: (x + 0.5) * w / W - 0.5
    sx, sy = new_w / W0 * w / W, new_h / H0 * h / H
    tx = (0.5 * new_w / W0 + left) * w / W - 0.5
    ty = (0.5 * new_h / H0 + top) * h / H - 0.5
    return np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1]], dtype=np.float32)


def letterbox(
    im,
    new_shape=(640, 640),
    color=None,
    auto=True,
    scale_fill=False,
    scaleup=True,
    stride=32,
):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    if color is None:
        c = im.shape[2] if im.ndim == 3 else 1
        color = tuple([114] * c)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # initial uniform width, height ratios (may be updated below)
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scale_fill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(np.floor(dh)), int(np.ceil(dh))
    left, right = int(np.floor(dw)), int(np.ceil(dw))
    im = cv2.copyMakeBorder(
        im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )  # add border
    return im, ratio, (dw, dh)


def clip_boxes(boxes, shape):
    # Clip boxes (xyxy) to image shape (height, width)
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[..., 0].clamp_(0, shape[1])  # x1
        boxes[..., 1].clamp_(0, shape[0])  # y1
        boxes[..., 2].clamp_(0, shape[1])  # x2
        boxes[..., 3].clamp_(0, shape[0])  # y2
    else:  # np.array (faster grouped)
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])  # y1, y2


def scale_boxes_ratio_kept(boxes, img1_shape, img0_shape, ratio_pad=None, padding=True):
    # Rescale boxes (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(
            img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1]
        )  # gain  = old / new
        pad = (
            round((img1_shape[1] - img0_shape[1] * gain) / 2 - 0.1),
            round((img1_shape[0] - img0_shape[0] * gain) / 2 - 0.1),
        )  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    if padding:
        boxes[..., [0, 2]] -= pad[0]  # x padding
        boxes[..., [1, 3]] -= pad[1]  # y padding
    boxes[..., :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes


def scale_boxes(boxes, orig_shape, resized_shape):
    scale_x = orig_shape[1] / resized_shape[1]
    scale_y = orig_shape[0] / resized_shape[0]
    boxes[:, 0] *= scale_x
    boxes[:, 2] *= scale_x
    boxes[:, 1] *= scale_y
    boxes[:, 3] *= scale_y
    return boxes


def cleanup_masks(masks: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Zero each mask outside its own bbox, in place.

    The box test separates into a column term (N,1,W) and a row term (N,H,1), so it is
    applied as two broadcast multiplies. Building the full (N,H,W) `inside` indicator
    instead costs several extra tensors that size at the *original* image resolution.
    """
    N, H, W = masks.shape
    device, dtype = masks.device, masks.dtype

    ys = torch.arange(H, device=device)[None, :, None]  # (1, H, 1)
    xs = torch.arange(W, device=device)[None, None, :]  # (1, 1, W)

    x1, y1, x2, y2 = boxes.T  # each (N,)
    in_x = ((xs >= x1[:, None, None]) & (xs < x2[:, None, None])).to(dtype)  # (N, 1, W)
    in_y = ((ys >= y1[:, None, None]) & (ys < y2[:, None, None])).to(dtype)  # (N, H, 1)
    return masks.mul_(in_x).mul_(in_y)
