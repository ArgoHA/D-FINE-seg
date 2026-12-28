from typing import Dict, List, Tuple

import cv2
import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F  # noqa: N812
from loguru import logger
from numpy.typing import NDArray
from torchvision.ops import nms


class TRTModel:
    def __init__(
        self,
        model_path: str,
        conf_thresh: float | List[float] = 0.5,
        binarize_masks: bool = True,
        mask_threshold: float = 0.5,
        rect: bool = False,
        keep_ratio: bool = False,
        device: str = None,
        apply_nms: bool = True,
        nms_iou_thresh: float = 0.7,
        labels_to_use: List[int] = None,  # empty -> keep all classes; else keep only these ids
        use_cuda_graph: bool = True,
    ) -> None:
        self.model_path = model_path
        self.rect = rect
        self.keep_ratio = keep_ratio
        self.binarize_masks = binarize_masks
        self.mask_threshold = mask_threshold
        self.np_dtype = np.float32
        # resize output, reused across calls: a fresh array each call is returned to the OS and
        # page-faulted back in on the next (+2.7 ms per image at 1600x2848 on TRT)
        self._resized = None
        self.apply_nms = apply_nms
        self.nms_iou_thresh = nms_iou_thresh
        self.labels_to_use = labels_to_use or []
        self.use_cuda_graph = use_cuda_graph

        assert not rect, "rect=True is not supported by the current TRTModel implementation"

        if not device:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._load_model()
        self._read_engine_metadata()
        self._stream = torch.cuda.Stream(device=self.device) if self.device == "cuda" else None
        self._setup_io_buffers()

        self.conf_thresh = self._prep_conf(conf_thresh)

        self._graphs: Dict[int, "torch.cuda.CUDAGraph"] = {}
        self._test_pred()

        if self.device == "cuda" and self.use_cuda_graph:
            self._capture_graphs()

    def _prep_conf(self, conf_thresh: float | List[float]) -> float | torch.Tensor:
        """One float, or a per-class tensor on the model's device (built once, not per image)."""
        if np.ndim(conf_thresh):
            return torch.as_tensor(conf_thresh, dtype=torch.float32, device=self.device)
        return float(conf_thresh)

    def _load_model(self):
        self.TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        # kept alive with the engine (context managers on TensorRT objects are deprecated)
        self._runtime = trt.Runtime(self.TRT_LOGGER)
        with open(self.model_path, "rb") as f:
            self.engine = self._runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(
                f"TensorRT {trt.__version__} could not load {self.model_path}. An engine runs only "
                "on the TensorRT version and GPU that built it: re-export it here."
            )
        self.context = self.engine.create_execution_context()

    def _read_engine_metadata(self):
        """Auto-read channels + input_size and detect mask presence from the engine."""
        inp_name = self.engine.get_tensor_name(0)
        inp_shape = tuple(self.engine.get_tensor_shape(inp_name))
        self.channels = int(inp_shape[1])
        self.input_size = (inp_shape[2], inp_shape[3])  # (H, W)

        # engine output tensors (same order as the buffers in _setup_io_buffers)
        self.output_names = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)
        # sem_seg engine = label map [+ probs]; fused detection engines have >= 3 outputs
        self.sem_seg = len(self.output_names) <= 2
        self.has_masks = "masks" in self.output_names
        self.has_kpts = "kpts" in self.output_names

    @staticmethod
    def _torch_dtype_from_trt(trt_dtype):
        if trt_dtype == trt.float32:
            return torch.float32
        elif trt_dtype == trt.float16:
            return torch.float16
        elif trt_dtype == trt.int32:
            return torch.int32
        elif trt_dtype == trt.int64:
            return torch.int64
        elif trt_dtype == trt.int8:
            return torch.int8
        else:
            raise TypeError(f"Unsupported TensorRT data type: {trt_dtype}")

    @property
    def max_batch_size(self) -> int:  # the engine profile's max batch (Tiler batches tiles by it)
        return self._max_batch

    def _setup_io_buffers(self):
        """Pre-allocate persistent IO tensors and bind them to the execution context.

        Static-shape engines: allocate at the engine's nominal shape and bind once.
        Dynamic-shape engines (e.g. exported with max_batch_size>1): allocate at
        the optimization profile's max so a single buffer accommodates any valid
        batch; the actual run shape is set on the context per call in `_predict`.
        """
        self._outputs: List[torch.Tensor] = []
        self._input_tensor: torch.Tensor | None = None
        self._input_dtype = torch.float32
        self._is_dynamic = False
        self._max_batch = 1
        self._input_name = ""

        # Pass 1: input. Resolve dynamic dims via the optimization profile so we
        # can allocate a max-sized buffer and set the context's input shape
        # (required before output shapes can be queried in pass 2).
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
                continue
            shape = list(self.engine.get_tensor_shape(name))
            dtype = self._torch_dtype_from_trt(self.engine.get_tensor_dtype(name))

            if any(d < 0 for d in shape):
                self._is_dynamic = True
                _, _, max_shape = self.engine.get_tensor_profile_shape(name, 0)
                max_shape = list(max_shape)
                shape = [m if d < 0 else d for d, m in zip(shape, max_shape)]
            self._max_batch = shape[0]
            self._input_name = name

            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            self.context.set_tensor_address(name, tensor.data_ptr())
            self.context.set_input_shape(name, tuple(shape))
            self._input_tensor = tensor
            self._input_dtype = dtype

        # Pass 2: outputs. With the input shape set, the context resolves each
        # output's concrete (max) shape - use it directly instead of the
        # engine's possibly-symbolic shape.
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
                continue
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self._torch_dtype_from_trt(self.engine.get_tensor_dtype(name))
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            self.context.set_tensor_address(name, tensor.data_ptr())
            self._outputs.append(tensor)

        # Pinned host + uint8 GPU staging buffer for fast preprocessing.
        H, W = self.input_size
        if self.device == "cuda":
            self._cpu_pinned_hwc = torch.empty(
                (self._max_batch, H, W, self.channels), dtype=torch.uint8, pin_memory=True
            )
            self._gpu_hwc = torch.empty(
                (self._max_batch, H, W, self.channels), dtype=torch.uint8, device=self.device
            )
            # recorded at the end of every __call__: the pinned buffer is free again once it fires
            self._call_done = torch.cuda.Event()
            # views made once (per-call slicing costs ~10 us): per slot, the pinned array; per
            # batch size b, the [:b] pinned, uint8 GPU (as NCHW) and engine input tensors
            self._pinned_np = [t.numpy() for t in self._cpu_pinned_hwc]
            self._staging = [None] + [
                (
                    self._cpu_pinned_hwc[:b],
                    self._gpu_hwc[:b],
                    self._gpu_hwc[:b].permute(0, 3, 1, 2),
                    self._input_tensor[:b],
                )
                for b in range(1, self._max_batch + 1)
            ]

    def _capture_graphs(self) -> None:
        """Capture one CUDA graph per batch size, 1..max_batch, up front.

        A graph bakes in the shapes set at capture, so it may only be replayed at
        that batch - a dynamic engine needs one per batch rather than none at all.
        Capture must happen here, at construction: torch captures with
        cudaStreamCaptureModeGlobal, so capturing lazily on first use aborts
        (cudaErrorStreamCaptureInvalidated) as soon as any other thread touches
        CUDA, and takes that thread's calls down with it.
        """
        for batch in range(1, self._max_batch + 1):
            if self._is_dynamic:
                shape = (batch,) + tuple(self._input_tensor.shape[1:])
                self.context.set_input_shape(self._input_name, shape)
            try:
                self._stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._stream):
                    # Warmup so cudnn/cublas/etc. pick algos before capture.
                    for _ in range(3):
                        self.context.execute_async_v3(self._stream.cuda_stream)
                self._stream.synchronize()
                torch.cuda.current_stream().wait_stream(self._stream)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._stream):
                    self.context.execute_async_v3(self._stream.cuda_stream)
                self._graphs[batch] = graph
            except Exception as e:
                # Some kernels may not be capturable; fall back to plain async exec.
                logger.warning(f"CUDA graph capture failed at batch {batch}, using async exec: {e}")

    def _test_pred(self) -> None:
        random_image = np.random.randint(0, 255, size=(1100, 1000, self.channels), dtype=np.uint8)
        self(random_image)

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
        """
        Returns list of length B with masks resized to original image sizes:
        Each item: [Q, H_orig, W_orig] in [0,1], half on CUDA / float on CPU (not thresholded).
        - Handles letterbox padding removal if keep_ratio=True.
        - Works for both batched and single-image inputs.
        """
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

        if single:
            return [out[0]]
        return out

    def _compute_nearest_size(self, shape, target_size, stride=32) -> Tuple[int, int]:
        """Get nearest size that is divisible by 32"""
        scale = target_size / max(shape)
        new_shape = [int(round(dim * scale)) for dim in shape]
        return [max(stride, int(np.ceil(dim / stride) * stride)) for dim in new_shape]

    def _preprocess_to_pinned(self, img: NDArray, bgr: bool = True, slot: int = 0) -> None:
        """Resize into the pinned HWC uint8 buffer. 3ch BGR path also does
        BGR->RGB (cv2 source); 3ch RGB (.npy) and >3ch (np.load, RGB+extras)
        skip the swap."""
        H, W = self.input_size
        if not self.keep_ratio:
            self._resized = cv2.resize(
                img, (W, H), dst=self._resized, interpolation=cv2.INTER_LINEAR
            )
            resized = self._resized
        elif self.rect:
            target_height, target_width = self._compute_nearest_size(img.shape[:2], max(H, W))
            resized = letterbox(img, (target_height, target_width), stride=32, auto=False)[0]
        else:
            resized = letterbox(img, (H, W), stride=32, auto=False)[0]

        # The previous call's copy out of the pinned buffer is asynchronous and may still be
        # queued (sem_seg postprocess never syncs): overwriting the buffer before it ran would
        # feed that call this image. No cost when the previous call has already finished.
        self._call_done.synchronize()
        dst = self._pinned_np[slot]
        if self.channels == 3 and bgr:
            cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=dst)
        else:
            np.copyto(dst, resized)

    def _preprocess(self, img: NDArray, stride: int = 32, bgr: bool = True) -> NDArray:
        """CPU-only preprocess used by the batched fall-back path."""
        if not self.keep_ratio:  # simple resize
            # into a buffer reused across calls (cv2 reallocates it on a shape or dtype change)
            self._resized = cv2.resize(
                img,
                (self.input_size[1], self.input_size[0]),
                dst=self._resized,
                interpolation=cv2.INTER_LINEAR,
            )
            img = self._resized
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
            img = img[..., ::-1].transpose(2, 0, 1)
        else:
            img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img, dtype=self.np_dtype)
        img /= 255.0
        return img

    def _prepare_inputs(self, inputs, bgr: bool = True):
        # Fast path (an image, or a batch that fits the engine): uint8 into pinned memory, then
        # H2D and the fp32 cast on the GPU, avoiding the np->torch->pin->H2D->fp32 round-trip.
        imgs = [inputs] if isinstance(inputs, np.ndarray) and inputs.ndim == 3 else inputs
        if (
            self.device == "cuda"
            and isinstance(inputs, (np.ndarray, list))
            and len(imgs) <= self._max_batch
        ):
            B, (H, W) = len(imgs), self.input_size
            for i, img in enumerate(imgs):
                self._preprocess_to_pinned(img, bgr=bgr, slot=i)
            pinned, gpu, gpu_nchw, inp = self._staging[B]
            gpu.copy_(pinned, non_blocking=True)
            # HWC uint8 view -> CHW; copy_ does the cast to fp32 into the engine input.
            inp.copy_(gpu_nchw, non_blocking=True)
            inp.div_(255.0)
            return self._input_tensor, [(H, W)] * B, [img.shape[:2] for img in imgs]

        # Generic / batched / CPU path: keep original behavior.
        original_sizes: List[Tuple[int, int]] = []
        processed_sizes: List[Tuple[int, int]] = []

        if isinstance(inputs, np.ndarray) and inputs.ndim == 3:  # single image, CPU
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
        else:
            raise TypeError(f"Unsupported input type: {type(inputs)}")

        tensor = torch.from_numpy(processed_inputs)
        if self.device == "cuda":
            tensor = tensor.pin_memory().to(self.device, non_blocking=True)
        else:
            tensor = tensor.to(self.device)
        return tensor, processed_sizes, original_sizes

    def _predict(self, img: torch.Tensor, actual_batch: int | None = None) -> List[torch.Tensor]:
        # `actual_batch` is the real run-time batch (== len(processed_sizes)).
        # Falling back to img.shape[0] is wrong for the single-image fast path
        # on dynamic engines, where img is the max-sized persistent buffer.
        if actual_batch is None:
            actual_batch = img.shape[0]

        # Fast path: if `img` is the persistent input buffer we already wrote in
        # _prepare_inputs, just (graph-)replay or async-execute.
        if img is self._input_tensor:
            if self._is_dynamic:
                run_shape = (actual_batch,) + tuple(self._input_tensor.shape[1:])
                self.context.set_input_shape(self._input_name, run_shape)
            graph = self._graphs.get(actual_batch)
            if graph is not None:
                graph.replay()
            else:
                stream_handle = self._stream.cuda_stream if self.device == "cuda" else 0
                self.context.execute_async_v3(stream_handle)
            return self._slice_outputs(actual_batch)

        # Generic path: the caller passed a freshly built tensor (e.g. batched
        # numpy fall-back). Copy into the persistent input and run.
        img = img.contiguous()
        rebound = img.shape != tuple(self._input_tensor.shape)
        if rebound:
            self.context.set_input_shape(self._input_name, tuple(img.shape))
            self.context.set_tensor_address(self._input_name, img.data_ptr())
            input_buf = img
        else:
            if self._is_dynamic:
                # Buffer matches img shape, but the context may still hold a
                # smaller batch from a prior call - re-assert it.
                self.context.set_input_shape(self._input_name, tuple(img.shape))
            self._input_tensor.copy_(img, non_blocking=True)
            input_buf = self._input_tensor

        if self.device == "cuda":
            self.context.execute_async_v3(self._stream.cuda_stream)
        else:
            self.context.execute_v2([input_buf.data_ptr()] + [o.data_ptr() for o in self._outputs])

        # Restore the persistent-input binding so subsequent fast-path calls work.
        if rebound:
            self.context.set_tensor_address(self._input_name, self._input_tensor.data_ptr())
        return self._slice_outputs(actual_batch)

    def _slice_outputs(self, batch: int) -> List[torch.Tensor]:
        # Outputs are sized at max batch; trim views to the actual run batch so
        # downstream postprocessing doesn't iterate empty rows. Cheap (no copy).
        return [o[:batch] for o in self._outputs]

    def _postprocess_sem_seg(
        self, outputs, processed_sizes, original_sizes
    ) -> List[Dict[str, torch.Tensor]]:
        """Engine (fused graph): 1/4 logits -> bilinear upsample to model input size -> argmax.
        Here: per-image NEAREST resize of the label map to original size (letterbox pads cropped
        first), on device.
        """
        maps = outputs[0]  # [B, H, W] int32
        probs = outputs[1] if len(outputs) > 1 else None  # export.sem_seg_probs: [B, C, h, w]
        if self.labels_to_use:  # ids not requested -> 255 (ignore/void, not class 0)
            lbl_set = torch.as_tensor(self.labels_to_use, device=maps.device, dtype=maps.dtype)
            maps = torch.where(torch.isin(maps, lbl_set), maps, 255)
        results = []
        for b in range(maps.shape[0]):
            m = maps[b][None, None].float()  # [1, 1, H, W]
            H0, W0 = int(original_sizes[b][0]), int(original_sizes[b][1])
            if self.keep_ratio:
                proc_h, proc_w = int(processed_sizes[b][0]), int(processed_sizes[b][1])
                gain = min(proc_h / H0, proc_w / W0)
                padw = round((proc_w - W0 * gain) / 2 - 0.1)
                padh = round((proc_h - H0 * gain) / 2 - 0.1)
                m = m[
                    ..., max(padh, 0) : proc_h - max(padh, 0), max(padw, 0) : proc_w - max(padw, 0)
                ]
            m = F.interpolate(m, size=(H0, W0), mode="nearest-exact")[0, 0]
            res = {"sem_seg": m.to(torch.uint8)}
            if probs is not None:
                tf = sem_seg_probs_transform(
                    (H0, W0), processed_sizes[b], probs.shape[2:], self.keep_ratio
                )
                # copy: the engine reuses its output buffer
                res["sem_seg_probs"] = probs[b].to(torch.float32, copy=True)
                res["sem_seg_probs_tf"] = torch.from_numpy(tf)
            results.append(res)
        return results

    def _postprocess(
        self,
        outputs: List[torch.Tensor],
        processed_sizes: List[Tuple[int, int]],
        original_sizes: List[Tuple[int, int]],
        conf_thresh: float | List[float] | None = None,
    ) -> List[Dict[str, NDArray]]:
        """
        returns List with BS length. Each element is a dict {"labels", "boxes", "scores"}
        """
        if self.sem_seg:
            return self._postprocess_sem_seg(outputs, processed_sizes, original_sizes)
        labels = outputs[0]  # [B, K]
        boxes = outputs[1]  # [B, K, 4], absolute xyxy in input_size space
        scores = outputs[2]  # [B, K]
        named = dict(zip(self.output_names, outputs))
        pred_masks = named["masks"] if self.has_masks else None  # [B, K, Hm, Wm]
        kpts = None
        if self.has_kpts:  # [B, K, N, 4]
            kpts = named["kpts"].float()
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
                mb = pred_masks[b][keep_indices]  # [K, Hm, Wm] - already gathered for top-K
                # resize to original size (list of length 1)
                masks_list = self.process_masks(
                    mb.unsqueeze(0),
                    processed_size=processed_sizes[b],  # (Hin, Win)
                    orig_sizes=[original_sizes[b]],  # host-side (H, W)
                    keep_ratio=self.keep_ratio,
                )
                out["masks"] = masks_list[0]  # [K, H, W], half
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
            List of BS length. Each element is a dict {"labels", "boxes", "scores"}, device = GPU
            labels: torch.Tensor of shape (N,), dtype int64
            boxes: torch.Tensor of shape (N, 4), dtype float32, abs values
            scores: torch.Tensor of shape (N,), dtype float32
            masks (segment): torch.Tensor of shape (N, H, W), dtype uint8 0/1 (float32 probs
                with binarize_masks=False). Present even when N = 0: shape (0, H, W)
            kpts (kpts engines): torch.Tensor of shape (N, K, 4), dtype float32: x, y (abs),
                presence score, visible score. All K points are returned
            sem_seg engines instead return {"sem_seg": uint8 (H, W) dense label map} per image,
            + "sem_seg_probs" float32 (C, h, w): softmax at 1/4 of the model input, letterbox
            pads included, and "sem_seg_probs_tf" float32 (3, 3) mapping original-image
            pixels to probs pixels, when exported with export.sem_seg_probs.
        """
        # Run all GPU work on the model's dedicated stream so TRT can avoid the
        # extra default-stream synchronisations triggered by enqueueV3, then have
        # the default stream wait so subsequent .cpu() copies stay ordered.
        with torch.cuda.stream(self._stream):
            processed_inputs, processed_sizes, original_sizes = self._prepare_inputs(
                inputs, bgr=bgr
            )
            preds = self._predict(processed_inputs, actual_batch=len(processed_sizes))
            results = self._postprocess(preds, processed_sizes, original_sizes, conf_thresh)
        # wait_stream(), with the event kept: the next call waits on it before reusing the
        # pinned buffer (an event recorded right after the copy costs 0.04 ms per call)
        self._call_done.record(self._stream)
        torch.cuda.default_stream(self.device).wait_event(self._call_done)
        return results

    def gpu_run(
        self,
        rgb_chw: "torch.Tensor | List[torch.Tensor]",
        original_sizes: List[Tuple[int, int]] | None = None,
        input_ready: torch.cuda.Event | None = None,
        conf_thresh: float | List[float] | None = None,
    ) -> Tuple[List[Dict[str, torch.Tensor]], torch.cuda.Event]:
        """GPU-resident entry point. Same output contract as ``__call__`` but the
        caller hands over already-on-device RGB CHW uint8 tensors (no cv2,
        no BGR swap, no pinned-host H2D round-trip).

        Resize + cast + /255 run on the model's private stream directly into
        the persistent engine input buffer; ``_predict`` then takes its fast
        path (input buffer reused -> CUDA-graph replay on static engines, plain
        async exec otherwise) and ``_postprocess`` runs on the same stream.

        Args:
            rgb_chw: one of -
                - ``[3, H, W]`` uint8 RGB CUDA tensor (single image)
                - ``[B, 3, H, W]`` uint8 RGB CUDA tensor (equal-size batch)
                - list of ``[3, H_i, W_i]`` tensors (heterogeneous batch - each
                  image is resized independently before being stacked)
            original_sizes: per-element ``(H, W)`` used for postprocess (boxes
                rescaled into this space, masks resized to it). Defaults to
                each input's own resolution; pass smaller values to get
                coarser masks without paying for a full-res upsample.
            input_ready: optional CUDA event the caller recorded on its stream
                after writing the inputs. ``gpu_run`` inserts a non-blocking
                wait on the model stream so it can't read stale data.
            conf_thresh: per-call override, same as in ``__call__``.

        Returns:
            ``(results, done_event)``. ``results`` is the usual list of B
            ``{labels, boxes, scores, optional masks or kpts}`` dicts. ``done_event``
            is recorded on ``self._stream`` after postprocess - wait on it
            from your own stream (``my_stream.wait_event(done_event)``)
            before reading the result tensors. Postprocess syncs once per image
            (``torch.nonzero``); a per-call ``conf_thresh`` list adds one H2D copy
            (pass a CUDA tensor to skip it).

        Constraints: CUDA-only; ``keep_ratio=False`` engines only (no letterbox
        path); batch must fit the engine's max profile.
        """
        assert self.device == "cuda", "gpu_run requires a CUDA-resident model"
        assert not self.keep_ratio, "gpu_run only supports keep_ratio=False engines (no letterbox)"

        # Normalize to a list of [3, H_i, W_i] tensors so the resize step can
        # handle a heterogeneous-size batch (different clips at different
        # output resolutions converge to the same engine input here).
        if isinstance(rgb_chw, torch.Tensor):
            if rgb_chw.dim() == 3:
                chw_list = [rgb_chw]
            elif rgb_chw.dim() == 4:
                chw_list = [rgb_chw[i] for i in range(rgb_chw.shape[0])]
            else:
                raise ValueError(f"rgb_chw tensor must be 3-D or 4-D, got {rgb_chw.dim()}-D")
        else:
            chw_list = list(rgb_chw)

        B = len(chw_list)
        assert 1 <= B <= self._max_batch, f"batch {B} not in [1, {self._max_batch}] (engine max)"
        Hin, Win = self.input_size

        if original_sizes is None:
            original_sizes = [tuple(t.shape[-2:]) for t in chw_list]
        processed_sizes = [(Hin, Win)] * B

        with torch.cuda.stream(self._stream):
            if input_ready is not None:
                self._stream.wait_event(input_ready)
            # Per-input resize on the model stream (F.interpolate needs float).
            # Heterogeneous sizes => one interpolate call each; if all inputs
            # already match (Hin, Win) we still pay the cast - fine in practice
            # since the input cast happens regardless.
            resized = [
                F.interpolate(
                    t.unsqueeze(0).float(),
                    size=(Hin, Win),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                for t in chw_list
            ]
            batch = torch.stack(resized, dim=0).div_(255.0)
            # Drop into the persistent input buffer to take _predict's fast
            # path (`img is self._input_tensor`). For B < _max_batch the tail
            # rows are left stale and _slice_outputs trims results to [:B];
            # dynamic engines additionally re-set the input shape per call.
            self._input_tensor[:B].copy_(batch, non_blocking=True)
            preds = self._predict(self._input_tensor, actual_batch=B)
            results = self._postprocess(preds, processed_sizes, original_sizes, conf_thresh)
            done = torch.cuda.Event()
            done.record(self._stream)
        return results, done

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
