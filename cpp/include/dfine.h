// D-FINE-seg inference core: TensorRT engine + fused pre/postprocess CUDA kernels.
// No video codecs, no drawing - embed this in robotics/drone software and read the results.
//
//   DfineModel  one deserialized engine, shared and read-only once opened.
//   DfineSlot   one execution slot: its own TRT context, CUDA graph and buffers. Create one
//               per thread for concurrency, or two-three per thread to pipeline (submit frame
//               N+1 while your code still reads frame N).
//
// Results stay in DEVICE memory and are never copied to the host for you - if you only need
// boxes, dfine_copy_dets() is ~8 KB; masks stay on the GPU unless you ask for them. Same rule
// for resolution: masks come back on the engine's own grid, and dfine_upsample_masks() is
// opt-in, because a full-res upsample the caller does not want is pure waste. Keypoints are
// small and already in image pixels; dfine_copy_kpts() brings them over when you want them.
//
// Engines must be exported with keep_ratio=False (the preprocess kernel squishes, it has no
// letterbox path), which is also what dfine export produces by default.
#ifndef DFINE_H
#define DFINE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DFINE_MAX_DET 300  // engine top-K ceiling; dfine_info() reports the engine's actual K
// Default slot count for dfine_infer_tiled: where throughput stopped growing on an RTX 5070 Ti with
// the S model at 640x640 (dfine_bench --slots 1,2,4,8). Re-measure for another GPU or model.
#define DFINE_TILED_SLOTS 4

typedef enum { DFINE_DETECT = 0, DFINE_SEGMENT = 1, DFINE_SEM_SEG = 2, DFINE_KPTS = 3 } DfineTask;
typedef enum { DFINE_RGB8 = 0, DFINE_BGR8 = 1 } DfineFormat;  // uint8 HWC, 3 channels

typedef enum {
  DFINE_OK = 0,
  DFINE_ERR_ARG = -1,      // bad argument (null, out of range, wrong task)
  DFINE_ERR_CUDA = -2,     // a CUDA call failed
  DFINE_ERR_ENGINE = -3,   // engine load / execution failure
} DfineStatus;

// Detections after conf threshold, class filter and class-agnostic NMS.
// boxes are xyxy in the pixel space of the image you passed to infer.
typedef struct {
  int count;
  float boxes[DFINE_MAX_DET * 4];
  int labels[DFINE_MAX_DET];
  float scores[DFINE_MAX_DET];
  int src[DFINE_MAX_DET];  // row of dfine_masks() holding instance i's mask
} DfineDets;

typedef struct {
  int in_w, in_h, in_c;   // engine input
  int max_det;            // engine top-K
  int mask_h, mask_w;     // DFINE_SEGMENT: per-instance mask grid
  int sem_h, sem_w;       // DFINE_SEM_SEG: label-map size
  DfineTask task;         // follows the engine, not a setting
  int num_kpts;           // DFINE_KPTS: points per detection (0 otherwise)
} DfineInfo;

typedef struct DfineModel DfineModel;
typedef struct DfineSlot DfineSlot;

// ---- lifecycle -------------------------------------------------------------------------
// Opens `engine_path` on CUDA device `device`. NULL on failure (see dfine_last_error).
DfineModel* dfine_open(const char* engine_path, int device);
void dfine_close(DfineModel* m);
const DfineInfo* dfine_info(const DfineModel* m);
// Last error on the calling thread; valid until this thread's next failing call.
const char* dfine_last_error(void);

// ---- tuning (applies to subsequent infer calls) -----------------------------------------
void dfine_set_conf(DfineModel* m, float conf);
void dfine_set_nms_iou(DfineModel* m, float iou);
// Keep only these class ids (0-63). NULL/n=0 restores "all classes".
DfineStatus dfine_set_classes(DfineModel* m, const int* ids, int n);

// ---- execution slots --------------------------------------------------------------------
// Creating a slot captures a CUDA graph; do it before the threads that will use slots start
// issuing other CUDA work. Slots are NOT thread-safe individually - one slot, one user.
DfineSlot* dfine_slot_create(const DfineModel* m);
void dfine_slot_destroy(DfineSlot* s);

// ---- inference ---------------------------------------------------------------------------
// img: uint8 HWC 3-channel, `pitch` bytes per row (0 = w * 3).
// on_device: 1 if `img` is a device pointer, 0 for host memory (staged through the slot).
//
// Async: queues preprocess + engine + postprocess on `stream` and returns. Read the results
// only after dfine_event(s) has fired; they stay valid until the next infer into this slot.
DfineStatus dfine_infer_async(DfineModel* m, DfineSlot* s, const void* img, int w, int h,
                              int pitch, DfineFormat fmt, int on_device, cudaStream_t stream);
// Blocking convenience: infer_async on the slot's own stream, sync, and (if `dets` is
// non-NULL, not sem_seg) copy the detections out. This is the "just give me the
// answer" path - it costs one sync per frame, so prefer the async form when throughput matters.
DfineStatus dfine_infer(DfineModel* m, DfineSlot* s, const void* img, int w, int h, int pitch,
                        DfineFormat fmt, int on_device, DfineDets* dets);

// ---- tiled inference (SAHI-style: small objects in frames much larger than the input) ------
// Same grid and merge as the Python `Tiler(model, size, overlap)` (dfine_seg/infer/tiler.py).
//
// Tiles of (tile_w, tile_h) source pixels covering a w x h image: per side the fewest tiles
// whose neighbours share at least `overlap` of a tile, spread evenly from edge to edge; a side
// no longer than the tile gets one tile spanning it. Writes up to `cap` windows as
// (x0, y0, x1, y1), row-major, and returns the tile count (xyxy = NULL, cap = 0 only counts);
// DFINE_ERR_ARG unless sizes > 0 and 0 <= overlap < 1. `overlap` is a double so the tile step
// rounds exactly as in Python.
int dfine_tile_grid(int w, int h, int tile_w, int tile_h, double overlap, int* xyxy, int cap);
// Blocking. Runs the tiles of dfine_tile_grid() spread over `n_slots` distinct slots of the model
// (tile t on slots[t % n_slots], each on its own stream, so tiles overlap on the GPU;
// DFINE_TILED_SLOTS is the default to start from, 1 runs them one by one; batch 1; conf, NMS and
// class filter apply per tile) and merges the tiles into frame pixels, like the Python `Tiler`
// over a TRTModel. The result does not depend on the slot count:
//   detect / segment / kpts: a box within 2 px of an inner tile edge (not the frame border) is
//     "cut". Whole detections are kept before cut ones, each by descending score; against an
//     already kept one of the same class from another tile, a whole detection is dropped at
//     IoU > 0.5, a cut one when the kept box covers > 0.5 of it. So an object seen whole by some
//     tile keeps that copy. At most DFINE_MAX_DET survivors (the highest-scoring), whole ones
//     first. One host sync per tile, while the other slots keep running.
//     dets: required host output (src[i] = -1: no dfine_masks row).
//     kpts: optional host buffer of DFINE_MAX_DET * num_kpts * 4 floats (kpts engines only),
//       row i = detection i, laid out as dfine_kpts.
//     segment: masks stay on the device; dfine_upsample_masks() on slots[0] at the frame size
//       then gives mask i = detection i, upsampled to its tile and zero outside it.
//   sem_seg: sem is a DEVICE buffer of w * h int32 (dets and kpts must be NULL) receiving the
//     frame's label map: each tile's map NEAREST-resized to the tile, overlaps cut at their
//     midline. No sync per tile.
// dfine_dets, dfine_kpts, dfine_masks and dfine_sem of each slot hold its last tile afterwards.
DfineStatus dfine_infer_tiled(DfineModel* m, DfineSlot* const* slots, int n_slots,
                              const void* img, int w, int h, int pitch, DfineFormat fmt,
                              int on_device, int tile_w, int tile_h, double overlap,
                              DfineDets* dets, float* kpts, int32_t* sem);

// ---- results (DEVICE pointers, valid once dfine_event has fired) --------------------------
const DfineDets* dfine_dets(const DfineSlot* s);   // detect, segment, kpts
const float* dfine_masks(const DfineSlot* s);      // segment: [max_det, mask_h, mask_w] fp32
const int32_t* dfine_sem(const DfineSlot* s);      // sem_seg: [sem_h, sem_w] int32
// kpts: [max_det, num_kpts, 4] fp32, row i = detection i of dfine_dets (first `count` rows
// valid): x, y in the pixel space of the image you passed, presence, visible (sigmoid scores).
// All points are kept - threshold presence yourself, e.g. kpts[..., 2] >= 0.5.
const float* dfine_kpts(const DfineSlot* s);
cudaEvent_t dfine_event(const DfineSlot* s);       // recorded after postprocess

// ---- opt-in transfers / work -------------------------------------------------------------
// Detections to host (~8 KB). Waits for the slot's work on `stream`, then copies and syncs.
DfineStatus dfine_copy_dets(const DfineSlot* s, DfineDets* dst, cudaStream_t stream);
// Keypoints of the first n detections to host: dst holds n * num_kpts * 4 floats (n = the
// count from dfine_copy_dets / dfine_infer). Waits for the slot's work on `stream`, copies, syncs.
DfineStatus dfine_copy_kpts(const DfineSlot* s, float* dst, int n, cudaStream_t stream);
// Per-instance masks upsampled to (h, w) and binarized at `thresh`, cropped to each box:
// dst is a device buffer of at least cap * h * w bytes, written as uint8 [min(count, cap), h, w].
// Mirrors TRTModel.process_masks + cleanup_masks (fp16 bilinear, >= threshold, box crop).
// After dfine_infer_tiled, (h, w) must be the frame size and each mask covers only its tile.
DfineStatus dfine_upsample_masks(const DfineModel* m, const DfineSlot* s, uint8_t* dst, int cap,
                                 int h, int w, float thresh, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // DFINE_H
