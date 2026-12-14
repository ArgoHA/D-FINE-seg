"""D-FINE-seg: detection + instance segmentation + semantic segmentation.

```python
from dfine_seg import load_model, read_image, Visualizer

model = load_model("s")                       # COCO detection weights, auto-downloaded
img = read_image("path/to/image.jpg")
out = model(img)[0]
print(out["boxes"], out["scores"], [model.names[int(i)] for i in out["labels"]])
drawn = Visualizer(model)(img, out)           # annotated BGR copy, any task
tiled = Tiler(model, size=640)                # same contract, for big images / small objects

from dfine_seg import export
export("runs/exp/model.pt", ["tensorrt"])     # {"tensorrt": Path("runs/exp/model.engine")}
```

`load_model` returns the same inference wrapper you would build by hand
(`TorchModel`, `TRTModel`, …), so its output contract is the wrapper's own.
"""

from typing import TYPE_CHECKING

from dfine_seg.api.loader import SIZES, TASKS, load_model, pretrained_path, read_image
from dfine_seg.infer.tiler import Tiler
from dfine_seg.viz import Visualizer

if TYPE_CHECKING:
    from dfine_seg.dl.export import export as export

__all__ = [
    "load_model",
    "read_image",
    "pretrained_path",
    "Visualizer",
    "Tiler",
    "SIZES",
    "TASKS",
    "__version__",
]


def __getattr__(name: str):
    # export() lives with the training stack (Hydra, pandas), which `import dfine_seg` must not
    # load, so it is imported on first use.
    if name == "export":
        from dfine_seg.dl.export import export

        return export
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


try:  # installed distribution
    from importlib.metadata import version

    __version__ = version("dfine-seg")
except Exception:  # running from a source tree without an install
    __version__ = "0.0.0.dev0"
