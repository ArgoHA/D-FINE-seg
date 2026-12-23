# Reproducing the TACO and VisDrone benchmarks

These steps reproduce the TACO (detection and instance segmentation) and VisDrone (detection) comparisons with YOLO26 in [docs/benchmarks.md](../../docs/benchmarks.md): F1-score, IoU, precision and recall at a fixed confidence threshold, end-to-end latency, and COCO-style APs. The [preprint](https://arxiv.org/abs/2602.23043) reports the TACO part; its tables were measured with an earlier version of the inference code (no NMS, TensorRT 10.10), and docs/benchmarks.md holds the current numbers.

The presets in [paper_assets/presets/](../presets) pin the recipe the published checkpoints were trained with (AdamW, FP16 mixed precision, the per-size batch sizes and learning rates, mosaic 0.8, 50 epochs on TACO and 75 on VisDrone) on top of the repository's `config.yaml`. Those checkpoints were trained in January-February 2026 (TACO segmentation N in May); the training code has changed since, so a retrained model lands near the published numbers rather than exactly on them, and runs differ by seed noise. Latency depends on the GPU and the TensorRT version (published: RTX 5070 Ti, TensorRT FP16, batch 1).

## Setup

Run every command from the repository root.

```bash
git clone https://github.com/ArgoHA/D-FINE-seg && cd D-FINE-seg
uv sync --extra export --extra trt
```

YOLO26 needs [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0 and not a D-FINE-seg dependency. The commands below add it to a temporary environment on top of the project one with `uv run --with`; the OpenCV pin keeps the project's OpenCV major version. Define this shell function (bash or zsh) first:

```bash
ultra() { uv run --with ultralytics==8.4.6 --with 'opencv-python<5' "$@"; }
```

## TACO

1. Download [TACO](https://datasetninja.com/taco#download) (Supervisely format: one `<image>.jpg.json` annotation per image) and set `ROOT=/abs/path/to/taco`, the project root for data and outputs (`train.root`).
2. Convert the polygon annotations to YOLO polygon labels. Classes are numbered alphabetically (59 classes with instances), which is the order in the presets.

   ```bash
   uv run python paper_assets/src/taco_to_yolo.py --input_dir <annotations dir> --output_dir $ROOT/raw_labels
   ```

3. Split by batch, so images of one batch never end up in both train and val. `--val_batches batch_5,batch_9` reproduces the published split (1288 train / 212 val images); without it, `--val_ratio 0.15 --seed 42` draws a new split.

   ```bash
   uv run python paper_assets/src/split_by_batch.py --images_dir <images dir> --labels_dir $ROOT/raw_labels \
       --output_dir $ROOT/data/yolo_data --val_batches batch_5,batch_9 --copy
   ```

4. Build the D-FINE-seg dataset: the same images and labels in one folder, plus `train.csv` and `val.csv`.

   ```bash
   mkdir -p $ROOT/data/dataset/images $ROOT/data/dataset/labels
   cp $ROOT/data/yolo_data/images/*/* $ROOT/data/dataset/images/
   cp $ROOT/data/yolo_data/labels/{train,val}/*.txt $ROOT/data/dataset/labels/
   uv run python -m dfine_seg.etl.split_from_yolo -cd paper_assets/presets -cn taco \
       train.root=$ROOT +yolo_data_path=$ROOT/data/yolo_data
   ```

5. The detection models are trained on box labels: convert the polygons for both layouts.

   ```bash
   uv run python -m dfine_seg.etl.polys2bbox $ROOT/data/dataset/labels -o $ROOT/data/dataset_det/labels
   ln -s ../dataset/images $ROOT/data/dataset_det/images
   cp $ROOT/data/dataset/{train,val}.csv $ROOT/data/dataset_det/

   for split in train val; do
     uv run python -m dfine_seg.etl.polys2bbox $ROOT/data/yolo_data/labels/$split -o $ROOT/data/yolo_data_det/labels/$split
   done
   ln -s ../yolo_data/images $ROOT/data/yolo_data_det/images
   sed "s#yolo_data#yolo_data_det#" $ROOT/data/yolo_data/dataset.yaml > $ROOT/data/yolo_data_det/dataset.yaml
   ```

   You end up with the same images and labels in two layouts, one per framework, each with a box-label twin:

   ```
   data/
   ├── dataset/          images/  labels/  train.csv  val.csv        (D-FINE-seg, polygons)
   ├── dataset_det/      images/  labels/  train.csv  val.csv        (D-FINE-seg, boxes)
   ├── yolo_data/        images/{train,val}  labels/{train,val}  dataset.yaml   (YOLO, polygons)
   └── yolo_data_det/    images/{train,val}  labels/{train,val}  dataset.yaml   (YOLO, boxes)
   ```

6. Train, export (ONNX, TensorRT FP16) and bench D-FINE-seg. `dfine main` runs train, export and bench for one model; the `taco` preset is instance segmentation, `taco_det` is detection.

   ```bash
   for s in n s m l x; do
     uv run dfine main -cd paper_assets/presets -cn taco train.root=$ROOT model_name=$s
     uv run dfine main -cd paper_assets/presets -cn taco_det train.root=$ROOT model_name=$s
   done
   ```

   Metrics: `$ROOT/output/models/{seg,det}_<size>_<date>/bench_metrics.csv`, row `TensorRT`.

7. Train, export and bench YOLO26 (100 epochs, 640x640, TensorRT FP16). `bench_yolo` runs the YOLO26 engine through the D-FINE-seg bench: same split, same matching and metrics, same end-to-end timer, Ultralytics' own pre- and postprocessing.

   ```bash
   ultra python paper_assets/src/train_yolo.py --data $ROOT/data/yolo_data/dataset.yaml --project $ROOT --task segment
   ultra python paper_assets/src/train_yolo.py --data $ROOT/data/yolo_data_det/dataset.yaml --project $ROOT --task detect
   for s in n s m l x; do
     ultra python -m paper_assets.src.bench_yolo -cd paper_assets/presets -cn taco train.root=$ROOT model_name=$s
     ultra python -m paper_assets.src.bench_yolo -cd paper_assets/presets -cn taco_det train.root=$ROOT model_name=$s
   done
   ```

   Metrics: `$ROOT/runs/{segment,detect}/<size>/bench_metrics.csv`.

8. COCO-style APs of both models: confidence threshold 0.01, at most 100 detections per image, and D-FINE-seg without NMS, as in the published tables (NMS removes the other-class hypotheses of a box, which AP rewards).

   ```bash
   for s in n s m l x; do
     ultra python -m paper_assets.src.compute_coco_ap -cd paper_assets/presets -cn taco train.root=$ROOT model_name=$s
     ultra python -m paper_assets.src.compute_coco_ap -cd paper_assets/presets -cn taco_det train.root=$ROOT model_name=$s
   done
   ```

   Results: printed, and saved to `coco_ap_results.csv` in the D-FINE-seg run dir.

## VisDrone

The original splits are kept (VisDrone2019-DET train / val / test-dev); metrics are reported on test-dev.

1. Download VisDrone and convert it to YOLO labels with Ultralytics' dataset config (about 2.3 GB). It prints where the dataset landed; set `VD` to that path and `ROOT=/abs/path/to/visdrone`.

   ```bash
   ultra python -c "from ultralytics.data.utils import check_det_dataset; print(check_det_dataset('VisDrone.yaml')['path'])"
   ```

2. Build the D-FINE-seg dataset (`train.csv`, `val.csv` and `test.csv`; `dfine bench` uses `test.csv` when it exists):

   ```bash
   mkdir -p $ROOT/data/dataset/images $ROOT/data/dataset/labels
   cp $VD/images/*/* $ROOT/data/dataset/images/
   cp $VD/labels/{train,val,test}/*.txt $ROOT/data/dataset/labels/
   uv run python -m dfine_seg.etl.split_from_yolo -cd paper_assets/presets -cn visdrone \
       train.root=$ROOT +yolo_data_path=$VD
   ```

3. Train, export and bench both models, then the APs:

   ```bash
   ultra python paper_assets/src/train_yolo.py --data VisDrone.yaml --project $ROOT --task detect
   for s in n s m l x; do
     uv run dfine main -cd paper_assets/presets -cn visdrone train.root=$ROOT model_name=$s
     ultra python -m paper_assets.src.bench_yolo -cd paper_assets/presets -cn visdrone train.root=$ROOT model_name=$s
     ultra python -m paper_assets.src.compute_coco_ap -cd paper_assets/presets -cn visdrone train.root=$ROOT model_name=$s
   done
   ```

## Figures

`plot_comparison.py` draws F1-score against latency from a CSV with the columns `model` (`D-FINE-seg S`, `YOLO26 S`, ...), `f1` and `latency`, copied from the `bench_metrics.csv` files:

```bash
uv run python paper_assets/src/plot_comparison.py results.csv --task segment --dataset TACO
```

## Without a GPU

TensorRT needs an NVIDIA GPU. The accuracy metrics can be checked on CPU from trained checkpoints, without the latency: bench the PyTorch model and the YOLO26 `.pt` weights instead of the engines. The segmentation AP is the slow part on CPU (about 40 minutes for S, with up to 300 full-resolution masks per image in memory).

```bash
uv run dfine bench -cd paper_assets/presets -cn taco train.root=$ROOT model_name=s train.device=cpu 'bench.formats=[torch]'
ultra python -m paper_assets.src.bench_yolo -cd paper_assets/presets -cn taco train.root=$ROOT model_name=s \
    train.device=cpu +yolo_weights=$ROOT/runs/segment/s/weights/best.pt
ultra python -m paper_assets.src.compute_coco_ap -cd paper_assets/presets -cn taco train.root=$ROOT model_name=s \
    train.device=cpu +dfine_weights=<run dir>/model.pt +yolo_weights=$ROOT/runs/segment/s/weights/best.pt
```
