import re
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from loguru import logger

from .dist_utils import is_main_process

HF_REPO_ID = "ArgoSA/D-FINE-seg"
# Released checkpoint filenames that may be auto-downloaded from HF. _COCO_FILENAME_RE is
# the COCO-family subset of _FILENAME_RE - extend _COCO_RELEASES for a new COCO release and
# _FILENAME_RE's alternatives for anything carrying its own meta (e.g. `dfine_sem_*_cityscapes`).
_SIZE = r"(n|s|m|l|x)"
_COCO_RELEASES = (rf"seg_{_SIZE}_coco", rf"{_SIZE}_coco", r"(s|m|l|x)_obj2coco")  # no n obj2coco
_CITYSCAPES_RELEASES = (rf"sem_{_SIZE}_cityscapes",)
# COCO person keypoints: carries its own meta (one class, point names), so not COCO-family
_KPTS_RELEASES = (r"kpts_(n|s|m|l|x)_coco",)
_FILENAME_RE = re.compile(
    rf"^dfine_(?:{'|'.join(_COCO_RELEASES + _CITYSCAPES_RELEASES + _KPTS_RELEASES)})\.pt$"
)
# The COCO-family subset: these releases are COCO models, so a bare (meta-less) state_dict
# loaded by path still gets the bundled COCO names - `dfine_sem_*` is Cityscapes and is not.
_COCO_FILENAME_RE = re.compile(rf"^dfine_(?:{'|'.join(_COCO_RELEASES)})\.pt$")

obj365_ids = [
    0,
    46,
    5,
    58,
    114,
    55,
    116,
    65,
    21,
    40,
    176,
    127,
    249,
    24,
    56,
    139,
    92,
    78,
    99,
    96,
    144,
    295,
    178,
    180,
    38,
    39,
    13,
    43,
    120,
    219,
    148,
    173,
    165,
    154,
    137,
    113,
    145,
    146,
    204,
    8,
    35,
    10,
    88,
    84,
    93,
    26,
    112,
    82,
    265,
    104,
    141,
    152,
    234,
    143,
    150,
    97,
    2,
    50,
    25,
    75,
    98,
    153,
    37,
    73,
    115,
    132,
    106,
    61,
    163,
    134,
    277,
    81,
    133,
    18,
    94,
    30,
    169,
    70,
    328,
    226,
]


def map_class_weights(cur_tensor, pretrain_tensor):
    """Map class weights from pretrain model to current model based on class IDs."""
    if pretrain_tensor.size() == cur_tensor.size():
        return pretrain_tensor

    # Remap only between Objects365 and COCO heads. Any other class-count change (e.g. COCO ->
    # custom dataset) returns the pretrained tensor as is, and matched_state drops the mismatch.
    n_coco, min_obj365 = len(obj365_ids), max(obj365_ids) + 2
    adjusted_tensor = cur_tensor.clone()
    adjusted_tensor.requires_grad = False

    if cur_tensor.shape[0] == n_coco and pretrain_tensor.shape[0] >= min_obj365:
        for coco_id, obj_id in enumerate(obj365_ids):
            adjusted_tensor[coco_id] = pretrain_tensor[obj_id + 1]
    elif pretrain_tensor.shape[0] == n_coco and cur_tensor.shape[0] >= min_obj365:
        for coco_id, obj_id in enumerate(obj365_ids):
            adjusted_tensor[obj_id + 1] = pretrain_tensor[coco_id]
    else:
        return pretrain_tensor

    return adjusted_tensor


def adjust_head_parameters(cur_state_dict, pretrain_state_dict):
    """Adjust head parameters between datasets."""
    # List of parameters to adjust
    if (
        pretrain_state_dict["decoder.denoising_class_embed.weight"].size()
        != cur_state_dict["decoder.denoising_class_embed.weight"].size()
    ):
        del pretrain_state_dict["decoder.denoising_class_embed.weight"]

    head_param_names = ["decoder.enc_score_head.weight", "decoder.enc_score_head.bias"]
    for i in range(8):
        head_param_names.append(f"decoder.dec_score_head.{i}.weight")
        head_param_names.append(f"decoder.dec_score_head.{i}.bias")

    adjusted_params = []

    for param_name in head_param_names:
        if param_name in cur_state_dict and param_name in pretrain_state_dict:
            cur_tensor = cur_state_dict[param_name]
            pretrain_tensor = pretrain_state_dict[param_name]
            adjusted_tensor = map_class_weights(cur_tensor, pretrain_tensor)
            if adjusted_tensor is not None:
                pretrain_state_dict[param_name] = adjusted_tensor
                adjusted_params.append(param_name)
            else:
                print(f"Cannot adjust parameter '{param_name}' due to size mismatch.")

    return pretrain_state_dict


def matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
    missed_list = []
    unmatched_list = []
    matched_state = {}
    for k, v in state.items():
        if k in params:
            if v.shape == params[k].shape:
                matched_state[k] = params[k]
            else:
                unmatched_list.append(k)
        else:
            missed_list.append(k)

    return matched_state, {"missed": missed_list, "unmatched": unmatched_list}


def unwrap_checkpoint(state: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Split any checkpoint format into (state_dict, meta).

    `save_checkpoint` writes {"model": sd, "meta": {...}}; "ema" is the legacy upstream
    format and the COCO-family releases are bare state_dicts - both yield an empty meta.
    The Cityscapes sem-seg releases carry meta (task, label_to_name, img_size).
    """
    if "ema" in state:
        return state["ema"]["module"], {}
    if "model" in state:
        return state["model"], state.get("meta") or {}
    return state, {}


def save_checkpoint(
    path: str | Path, state_dict: Dict[str, torch.Tensor], meta: Dict[str, Any]
) -> None:
    """Write the envelope `unwrap_checkpoint` reads.

    `meta` must be plain python - every loader here passes `weights_only=True`, which
    accepts dict/list/str/int/bool but rejects an OmegaConf node.
    """
    torch.save({"model": state_dict, "meta": meta}, path)


STEM_CONV_KEY = "backbone.stem.stem1.conv.weight"


def inflate_stem_weight(pretrained_w: torch.Tensor, target_in_ch: int) -> torch.Tensor:
    """Expand a 3-channel stem conv weight to ``target_in_ch`` channels.

    First 3 channels copied verbatim; extras initialized to the mean of the
    pretrained RGB filters (the standard inflation trick for RGB->RGB+X).
    """
    out, in_ch, kh, kw = pretrained_w.shape
    if in_ch != 3 or target_in_ch <= 3:
        raise ValueError(
            f"inflate_stem_weight expects pretrained in_ch=3 and target>3, "
            f"got pretrained in_ch={in_ch}, target={target_in_ch}"
        )
    extra = target_in_ch - 3
    mean_w = pretrained_w.mean(dim=1, keepdim=True).expand(-1, extra, -1, -1)
    return torch.cat([pretrained_w, mean_w], dim=1).contiguous()


def maybe_inflate_stem(
    model_state: Dict[str, torch.Tensor],
    pretrain_state: Dict[str, torch.Tensor],
) -> None:
    """If the stem shape differs only on input channels (pretrained=3, model>3),
    replace the pretrained tensor in-place with the inflated version."""
    if STEM_CONV_KEY not in model_state or STEM_CONV_KEY not in pretrain_state:
        return
    target_shape = model_state[STEM_CONV_KEY].shape
    src = pretrain_state[STEM_CONV_KEY]
    if src.shape == target_shape:
        return
    if (
        src.dim() == 4
        and src.shape[0] == target_shape[0]
        and src.shape[2:] == target_shape[2:]
        and src.shape[1] == 3
        and target_shape[1] > 3
    ):
        pretrain_state[STEM_CONV_KEY] = inflate_stem_weight(src, target_shape[1])
        if is_main_process():
            logger.info(
                f"Inflated pretrained stem weight from 3 to {target_shape[1]} input channels "
                f"(extra channels initialized to RGB mean)."
            )


def load_tuning_state(model, path: str):
    """Load model for tuning and adjust mismatched head parameters"""
    if path.startswith("http"):
        state = torch.hub.load_state_dict_from_url(path, map_location="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)

    pretrain_state_dict = unwrap_checkpoint(state)[0]
    maybe_inflate_stem(model.state_dict(), pretrain_state_dict)

    # Adjust head parameters between datasets. KeyError = one side has no detection heads
    # (sem_seg checkpoint or model): nothing to adjust, matched_state drops the mismatched
    # sem heads on class-count change. Real tensor bugs must not be swallowed here.
    try:
        adjusted_state_dict = adjust_head_parameters(model.state_dict(), pretrain_state_dict)
        stat, infos = matched_state(model.state_dict(), adjusted_state_dict)
    except KeyError:
        stat, infos = matched_state(model.state_dict(), pretrain_state_dict)

    model.load_state_dict(stat, strict=False)
    if is_main_process():
        logger.info(f"Pretrained weigts from {path}, {infos}")
    return model


def ensure_pretrained(path: str | Path) -> str:
    """Resolve a pretrained checkpoint path, fetching from HF if missing.

    If the file already exists, returns the path unchanged. If it's missing and
    the filename matches a released checkpoint (`_FILENAME_RE`: COCO
    detection/instance-seg/keypoints, Cityscapes sem-seg), it's downloaded from
    `HF_REPO_ID` into the same directory. For non-standard filenames (e.g.
    user-supplied fine-tuning checkpoints), returns the path as-is so the
    caller raises FileNotFoundError as before.
    """
    p = Path(path)
    if p.exists():
        return str(p)

    if not _FILENAME_RE.match(p.name):
        return str(p)

    p.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Pretrained weights not found at {p}; downloading from {HF_REPO_ID}")
    return _hf_download(p.name, local_dir=str(p.parent), hint=str(p))


def pretrained_from_hub(filename: str) -> str:
    """Path to a released checkpoint in the shared HF cache, downloading it on first use.

    `ensure_pretrained` puts weights in a project directory; this is for the Python API,
    which has no project directory - and a `local_dir` download bypasses the shared cache,
    so that path re-downloads once per working directory.
    """
    return _hf_download(filename, local_dir=None, hint=filename)


def _hf_download(filename: str, local_dir: str | None, hint: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required to auto-download pretrained weights. "
            f"Install with `pip install huggingface_hub` or place the file at {hint} manually."
        ) from e
    kwargs = {"local_dir": local_dir} if local_dir else {}
    # The Hub counts downloads against the repo's query file (config.json by default);
    # fetch it with every weight, or .pt requests never move the public counter.
    try:
        hf_hub_download(repo_id=HF_REPO_ID, filename="config.json", **kwargs)
    except Exception:
        logger.debug(f"No config.json in {HF_REPO_ID}; download counter may stay at 0")
    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename, **kwargs)
