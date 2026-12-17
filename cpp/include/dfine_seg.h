// D-FINE-seg inference core: TensorRT engine + fused pre/postprocess CUDA kernels.
// No video codecs, no drawing, no ROS - embed this in robotics/drone software and read the results.
//
//   DfineSegModel  one deserialized engine, shared and read-only once opened.
//   DfineSegSlot   one execution slot: its own TRT context, CUDA graphs and buffers. Create one
//               per thread for concurrency, or two-three per thread to pipeline (submit frame
//               N+1 while your code still reads frame N).
//   DfineSegImage  a frame: RGB / BGR / YUYV / NV12, in host or device memory.
//
// Results stay in DEVICE memory and are never copied to the host for you - if you only need
// boxes, dfine_seg_copy_dets() is ~8 KB; masks stay on the GPU unless you ask for them. Same rule
// for resolution: masks come back on the engine's own grid, and dfine_seg_crop_masks() /
// dfine_seg_upsample_masks() are opt-in. Keypoints are small and already in image pixels;
// dfine_seg_copy_kpts() brings them over. The dfine_seg_write_* calls write results straight into
// memory you own, e.g. the data of a message registered with dfine_seg_host_register(), so a
// zero-copy consumer never copies at all.
//
// keep_ratio=True is not supported yet: the preprocess kernel stretches the image to the engine
// input, with no letterbox. Use models trained with keep_ratio=False (the default).
#ifndef DFINE_SEG_H
#define DFINE_SEG_H

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DFINE_SEG_MAX_DET 300  // engine top-K ceiling; dfine_seg_info() reports the engine's actual K
// Default slot count for dfine_seg_infer_tiled: where throughput stopped growing on an RTX 5070 Ti with
// the S model at 640x640 (dfine_seg_bench --slots 1,2,4,8). Re-measure for another GPU or model.
#define DFINE_SEG_TILED_SLOTS 4

typedef enum { DFINE_SEG_DETECT = 0, DFINE_SEG_SEGMENT = 1, DFINE_SEG_SEM_SEG = 2, DFINE_SEG_KPTS = 3 } DfineSegTask;

typedef enum {
  DFINE_SEG_RGB8 = 0,  // uint8 HWC, 3 channels
  DFINE_SEG_BGR8 = 1,  // uint8 HWC, 3 channels (OpenCV's order)
  DFINE_SEG_YUYV = 2,  // packed 4:2:2, Y0 U Y1 V (YUY2): BT.601 limited range with OpenCV's
                   // COLOR_YUV2RGB_YUY2 coefficients, each pixel rounded to uint8 RGB. Even width.
  DFINE_SEG_NV12 = 3,  // Y plane + interleaved UV plane, limited range, BT.601 or BT.709 (bt709),
                   // nearest chroma, truncated to uint8 RGB like PyNvVideoCodec. Even w and h.
} DfineSegFormat;

// How the frame is resized to the engine input (bilinear, half-pixel centers, like
// F.interpolate(mode="bilinear", align_corners=False) and cv2.INTER_LINEAR).
typedef enum {
  // Round to uint8 after the resize, then / 255: the resize training uses (albumentations on
  // uint8 images) and the Python wrapper's model(img) path. torch-exact:
  // round(F.interpolate(rgb.float())) / 255; within 1 level of cv2.resize's fixed point.
  DFINE_SEG_RESIZE_U8 = 0,
  // Keep the float result: bit-exact with TRTModel.gpu_run (F.interpolate(rgb.float()) / 255).
  DFINE_SEG_RESIZE_FLOAT = 1,
} DfineSegResize;

typedef struct {
  const void* data;  // RGB8 / BGR8 / YUYV: the pixels. NV12: the Y plane
  const void* uv;    // NV12 only: the UV plane; NULL = right after the Y plane (data + pitch * h)
  int w, h;          // pixels
  int pitch;         // bytes per row (both NV12 planes); 0 = tight (w * 3, w * 2, w)
  DfineSegFormat fmt;
  int on_device;     // 1: a device pointer, or the device alias of mapped host memory
                     // (dfine_seg_host_alloc / dfine_seg_host_register); 0: host memory, staged
  int bt709;         // NV12: 1 = BT.709, 0 = BT.601. Must be 0 for the other formats
} DfineSegImage;
// YUYV needs an even width and 4-byte aligned data and pitch; NV12 an even width and height.

typedef enum {
  DFINE_SEG_OK = 0,
  DFINE_SEG_ERR_ARG = -1,      // bad argument (null, out of range, wrong task)
  DFINE_SEG_ERR_CUDA = -2,     // a CUDA call failed
  DFINE_SEG_ERR_ENGINE = -3,   // engine load / execution failure
} DfineSegStatus;

// Detections after conf threshold, class filter and class-agnostic NMS.
// boxes are xyxy in the pixel space of the image you passed to infer.
typedef struct {
  int count;
  float boxes[DFINE_SEG_MAX_DET * 4];
  int labels[DFINE_SEG_MAX_DET];
  float scores[DFINE_SEG_MAX_DET];
  int src[DFINE_SEG_MAX_DET];  // row of dfine_seg_masks() holding instance i's mask
} DfineSegDets;

typedef struct {
  int in_w, in_h, in_c;           // engine input
  int max_det;                    // engine top-K
  int mask_h, mask_w;             // DFINE_SEG_SEGMENT: per-instance mask grid
  int sem_h, sem_w;               // DFINE_SEG_SEM_SEG: label-map size
  int probs_c, probs_h, probs_w;  // DFINE_SEG_SEM_SEG exported with sem_seg_probs: softmax [C, h, w]
                                  // at 1/4 of the input (all 0 without it)
  DfineSegTask task;                 // follows the engine, not a setting
  int num_kpts;                   // DFINE_SEG_KPTS: points per detection (0 otherwise)
} DfineSegInfo;

// One cropped mask of dfine_seg_crop_masks: h rows of w bytes (0/1) at dst + offset, covering
// columns [x, x + w) and rows [y, y + h) of the image. w = h = 0: empty box, or did not fit.
typedef struct {
  int x, y, w, h;
  size_t offset;
} DfineSegMaskCrop;

typedef struct DfineSegModel DfineSegModel;
typedef struct DfineSegSlot DfineSegSlot;

// ---- lifecycle -------------------------------------------------------------------------
// Opens `engine_path` on CUDA device `device`. NULL on failure (see dfine_seg_last_error).
DfineSegModel* dfine_seg_open(const char* engine_path, int device);
void dfine_seg_close(DfineSegModel* m);
const DfineSegInfo* dfine_seg_info(const DfineSegModel* m);
// Last error on the calling thread; valid until this thread's next failing call.
const char* dfine_seg_last_error(void);

// ---- tuning (applies to subsequent infer calls) -----------------------------------------
void dfine_seg_set_conf(DfineSegModel* m, float conf);
void dfine_seg_set_nms_iou(DfineSegModel* m, float iou);
// Keep only these class ids (0-63). NULL/n=0 restores "all classes". sem_seg engines: other
// classes' pixels become 255 (dfine_seg_sem, dfine_seg_write_sem); the probs keep every class.
DfineSegStatus dfine_seg_set_classes(DfineSegModel* m, const int* ids, int n);
// DFINE_SEG_RESIZE_U8 (default) or DFINE_SEG_RESIZE_FLOAT, for later infer calls. A registered input's
// graph is captured in one mode and replayed only while the model is in that mode.
DfineSegStatus dfine_seg_set_resize(DfineSegModel* m, DfineSegResize mode);

// ---- execution slots --------------------------------------------------------------------
// Creating a slot captures a CUDA graph; do it before the threads that will use slots start
// issuing other CUDA work. Slots are NOT thread-safe individually - one slot, one user.
DfineSegSlot* dfine_seg_slot_create(const DfineSegModel* m);
void dfine_seg_slot_destroy(DfineSegSlot* s);
// For a fixed input buffer (a camera's, say): captures preprocess + engine for exactly this
// image (pointer, size, pitch, format), in the model's current resize mode, into one CUDA
// graph. dfine_seg_infer_async then replays it whenever it gets an identical DfineSegImage in that
// mode, instead of launching the two. on_device must be 1. Like slot creation, it captures:
// call it before other threads use the GPU. Registering the same image twice is a no-op. It
// waits for this slot's last infer (on whatever stream that ran) before it touches the slot.
DfineSegStatus dfine_seg_slot_register(DfineSegSlot* s, const DfineSegImage* img);

// ---- inference ---------------------------------------------------------------------------
// Async: queues preprocess + engine + postprocess on `stream` and returns. Read the results
// after dfine_seg_event(s) has fired, or with work queued after this call on the same `stream`;
// they stay valid until the next infer into this slot.
// Host images are staged through the slot (pinned host memory makes that properly async).
DfineSegStatus dfine_seg_infer_async(DfineSegModel* m, DfineSegSlot* s, const DfineSegImage* img,
                              cudaStream_t stream);
// Blocking convenience: infer_async on the slot's own stream - ordered after work queued on
// the legacy default stream or a blocking stream (a cudaMemcpy of the frame, say); work on
// your own non-blocking streams you must sync first - then sync, and (if `dets` is
// non-NULL, not sem_seg) copy the detections out. This is the "just give me the
// answer" path - it costs one sync per frame, so prefer the async form when throughput matters.
DfineSegStatus dfine_seg_infer(DfineSegModel* m, DfineSegSlot* s, const DfineSegImage* img, DfineSegDets* dets);

// ---- tiled inference (SAHI-style: small objects in frames much larger than the input) ------
// Same grid and merge as the Python `Tiler(model, size, overlap)` (dfine_seg/infer/tiler.py).
//
// Tiles of (tile_w, tile_h) source pixels covering a w x h image: per side the fewest tiles
// whose neighbours share at least `overlap` of a tile, spread evenly from edge to edge; a side
// no longer than the tile gets one tile spanning it. Writes up to `cap` windows as
// (x0, y0, x1, y1), row-major, and returns the tile count (xyxy = NULL, cap = 0 only counts);
// DFINE_SEG_ERR_ARG unless sizes > 0 and 0 <= overlap < 1. `overlap` is a double so the tile step
// rounds exactly as in Python.
int dfine_seg_tile_grid(int w, int h, int tile_w, int tile_h, double overlap, int* xyxy, int cap);
// Blocking. RGB8 / BGR8 images only. Runs the tiles of dfine_seg_tile_grid() spread over `n_slots`
// distinct slots of the model (tile t on slots[t % n_slots], each on its own stream, so tiles
// overlap on the GPU; DFINE_SEG_TILED_SLOTS is the default to start from, 1 runs them one by one;
// batch 1; conf, NMS and class filter apply per tile) and merges the tiles into frame pixels,
// like the Python `Tiler` over a TRTModel. The result does not depend on the slot count:
//   detect / segment / kpts: a box within 2 px of an inner tile edge (not the frame border) is
//     "cut". Whole detections are kept before cut ones, each by descending score; against an
//     already kept one of the same class from another tile, a whole detection is dropped at
//     IoU > 0.5, a cut one when the kept box covers > 0.5 of it. So an object seen whole by some
//     tile keeps that copy. At most DFINE_SEG_MAX_DET survivors (the highest-scoring), whole ones
//     first. One host sync per tile, while the other slots keep running.
//     dets: required host output (src[i] = -1: no dfine_seg_masks row).
//     kpts: optional host buffer of DFINE_SEG_MAX_DET * num_kpts * 4 floats (kpts engines only),
//       row i = detection i, laid out as dfine_seg_kpts.
//     segment: masks stay on the device; dfine_seg_upsample_masks() on slots[0] at the frame size
//       then gives mask i = detection i, upsampled to its tile and zero outside it.
//   sem_seg: sem is a DEVICE buffer of w * h int32 (dets and kpts must be NULL) receiving the
//     frame's label map: each tile's map NEAREST-resized to the tile, overlaps cut at their
//     midline. No sync per tile.
// dfine_seg_dets, dfine_seg_kpts, dfine_seg_masks and dfine_seg_sem of each slot hold its last tile afterwards.
DfineSegStatus dfine_seg_infer_tiled(DfineSegModel* m, DfineSegSlot* const* slots, int n_slots,
                              const DfineSegImage* img, int tile_w, int tile_h, double overlap,
                              DfineSegDets* dets, float* kpts, int32_t* sem);

// ---- results (DEVICE pointers, valid once dfine_seg_event has fired) --------------------------
const DfineSegDets* dfine_seg_dets(const DfineSegSlot* s);   // detect, segment, kpts
const float* dfine_seg_masks(const DfineSegSlot* s);      // segment: [max_det, mask_h, mask_w] fp32
const int32_t* dfine_seg_sem(const DfineSegSlot* s);      // sem_seg: [sem_h, sem_w] int32
const float* dfine_seg_sem_probs(const DfineSegSlot* s);  // sem_seg + probs: [probs_c, probs_h, probs_w]
// kpts: [max_det, num_kpts, 4] fp32, row i = detection i of dfine_seg_dets (first `count` rows
// valid): x, y in the pixel space of the image you passed, presence, visible (sigmoid scores).
// All points are kept - threshold presence yourself, e.g. kpts[..., 2] >= 0.5.
const float* dfine_seg_kpts(const DfineSegSlot* s);
const float* dfine_seg_input(const DfineSegSlot* s);      // the engine input [3, in_h, in_w] fp32
cudaEvent_t dfine_seg_event(const DfineSegSlot* s);       // recorded after postprocess

// ---- opt-in transfers / work -------------------------------------------------------------
// Each one waits for the slot's last infer (its event) on `stream`, then queues its work there.
//
// Detections to host (~8 KB). Copies and syncs.
DfineSegStatus dfine_seg_copy_dets(const DfineSegSlot* s, DfineSegDets* dst, cudaStream_t stream);
// Keypoints of the first n detections to host: dst holds n * num_kpts * 4 floats (n = the
// count from dfine_seg_copy_dets / dfine_seg_infer). Copies and syncs.
DfineSegStatus dfine_seg_copy_kpts(const DfineSegSlot* s, float* dst, int n, cudaStream_t stream);
// sem_seg label map as uint8 [sem_h, sem_w] into dst (device or mapped host memory). Ids
// above 255 wrap; read dfine_seg_sem for those. Async: sync `stream` before reading dst.
DfineSegStatus dfine_seg_write_sem(const DfineSegSlot* s, uint8_t* dst, cudaStream_t stream);
// sem_seg_probs into dst (probs_c * probs_h * probs_w floats, device or mapped host memory):
// hwc = 0 keeps the engine's [C, h, w]; hwc = 1 writes [h, w, C], a pixel's probs together
// (an image message's layout). Async.
DfineSegStatus dfine_seg_write_sem_probs(const DfineSegSlot* s, float* dst, int hwc, cudaStream_t stream);
// Per-instance masks upsampled to (h, w) and binarized at `thresh`, cropped to each box:
// dst is a device buffer of at least cap * h * w bytes, written as uint8 [min(count, cap), h, w].
// Mirrors TRTModel.process_masks + cleanup_masks (fp16 bilinear, >= threshold, box crop).
// After dfine_seg_infer_tiled, (h, w) must be the frame size and each mask covers only its tile.
DfineSegStatus dfine_seg_upsample_masks(const DfineSegModel* m, const DfineSegSlot* s, uint8_t* dst, int cap,
                                 int h, int w, float thresh, cudaStream_t stream);
// The same masks at the image size, but each cropped to the pixels its box covers - the only
// ones dfine_seg_upsample_masks can set - and packed into dst (cap bytes, device or mapped host
// memory): crops[i] says where mask i went. Crop i equals rows [y, y + h) x columns [x, x + w)
// of dfine_seg_upsample_masks' mask i, bit for bit. Bytes instead of count * h * w: a 1920x1200
// mask is 2.3 MB, its box usually a few percent of that.
// dets: this slot's detections on the host (dfine_seg_copy_dets / dfine_seg_infer), the first n used;
// crops: n entries. Masks are packed in order until cap runs out; the rest get w = h = 0.
// Returns how many entries of crops were filled in order - a box covering no pixel counts,
// with w = h = 0 - or a DfineSegStatus (< 0). Async: sync before reading.
// Not after dfine_seg_infer_tiled (use dfine_seg_upsample_masks there).
int dfine_seg_crop_masks(const DfineSegModel* m, DfineSegSlot* s, const DfineSegDets* dets, int n, float thresh,
                     uint8_t* dst, size_t cap, DfineSegMaskCrop* crops, cudaStream_t stream);
// An image converted to uint8 RGB [h, w, 3] (`pitch` bytes per row, 0 = w * 3) at any size,
// resized exactly like DFINE_SEG_RESIZE_U8 - at the engine's input size, this is the image the model
// saw. For previews and debug overlays. img must be on the device; dst is device or mapped
// host memory. Async.
DfineSegStatus dfine_seg_resize_rgb(const DfineSegImage* img, uint8_t* dst, int w, int h, int pitch,
                             cudaStream_t stream);

// ---- host memory the GPU reads and writes in place -----------------------------------------
// On Jetson (integrated GPU) this is the zero-copy path: a camera driver writes into such
// pages and the GPU reads them; the GPU writes results into them and the CPU reads them, with
// no copies. On a discrete GPU it works too, over PCIe. `dev` receives the GPU address.
// Page-aligned, zeroed, pinned and mapped (what V4L2 USERPTR wants). Free with dfine_seg_host_free.
DfineSegStatus dfine_seg_host_alloc(size_t bytes, void** host, void** dev);
void dfine_seg_host_free(void* host, size_t bytes);
// Pins and maps memory someone else owns (a message's data vector, say).
DfineSegStatus dfine_seg_host_register(void* p, size_t bytes, void** dev);
void dfine_seg_host_unregister(void* p);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // DFINE_SEG_H
