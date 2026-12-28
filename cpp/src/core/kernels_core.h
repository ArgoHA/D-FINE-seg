#pragma once
// Task kernels with no video dependency: image -> engine input, engine output -> detections,
// engine masks -> per-instance binary masks, label maps / probs -> caller memory. Raw device
// pointers + a stream, so they compose with whatever the caller is already doing on the GPU.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "dfine_seg.h"

using Dets = DfineSegDets;
constexpr int kMaxDet = DFINE_SEG_MAX_DET;

// A frame for the preprocess kernels: DfineSegImage with the defaults resolved (tight pitch, the
// NV12 UV plane), on the device.
struct SrcImage {
  const uint8_t* data = nullptr;
  const uint8_t* uv = nullptr;  // NV12
  int w = 0, h = 0, pitch = 0;
  DfineSegFormat fmt = DFINE_SEG_RGB8;
  bool bt709 = false;
};

// Frame -> uint8 RGB per source pixel (per format, see DfineSegFormat) -> bilinear to (out_h, out_w)
// like F.interpolate(align_corners=False). round: round to uint8 after the resize
// (DFINE_SEG_RESIZE_U8). Writes either or both of: dst, float CHW RGB/255 (the engine input), and
// rgb, uint8 HWC with rgb_pitch bytes per row (the rounded values; with round = false, truncated).
// Stretch resize, no letterbox (models trained with keep_ratio=False).
void preprocess(const SrcImage& src, int out_h, int out_w, bool round, float* dst, uint8_t* rgb,
                int rgb_pitch, cudaStream_t s);

// conf threshold + class filter + class-agnostic greedy NMS over the engine's score-sorted
// top-K. Boxes are scaled by (sx, sy) on the way out - pass the image/engine-input ratio to get
// boxes in image pixels, or 1,1 to keep them in engine-input space. class_mask=0 keeps all.
// kpts engines: `kpts` is the engine's [K, nk, 4] output; the survivors' points land in
// kpts_out [count, nk, 4] (row i = detection i), x/y scaled by (sx, sy) like the boxes.
void postprocess(const void* labels, bool labels_i64, const float* boxes, const float* scores,
                 int k, float conf, uint64_t class_mask, float nms_iou, float sx, float sy,
                 Dets* out, cudaStream_t s, const float* kpts = nullptr, int nk = 0,
                 float* kpts_out = nullptr);

// Engine masks [K, mh0, mw0] -> uint8 [min(count, cap), h, w], bilinear-upsampled in fp16,
// thresholded and zeroed outside each instance's own box. Mirrors TRTModel.process_masks +
// cleanup_masks. (bsx, bsy) scale boxes from their current space into the (w, h) grid.
// win (tiled results, else null): per instance its tile (x0, y0, tw, th) in the (w, h) grid;
// the mask is upsampled to that tile, boxes are in tile pixels, and it is zero outside.
void upsample_masks(const Dets* dets, const float* masks, int mh0, int mw0, int cap, int h, int w,
                    float bsx, float bsy, float thresh, uint8_t* dst, cudaStream_t s,
                    const int4* win = nullptr);

// One instance's crop for crop_masks: engine mask row `src`, the pixels [x, x + w) x [y, y + h)
// of the (img_h, img_w) grid, packed at dst + off.
struct CropJob {
  int x, y, w, h, src, pad;
  long long off;
};
// The same per-pixel values as upsample_masks at (img_h, img_w) (boxes already in that grid),
// for the n jobs (a device array); `total` = the sum of w * h.
void crop_masks(const CropJob* jobs, int n, long long total, const float* masks, int mh0, int mw0,
                int img_h, int img_w, float thresh, uint8_t* dst, cudaStream_t s);

// dst rows 0..n-1 = engine mask rows dets->src[0..n-1] ([plane] floats each).
void gather_masks(const Dets* dets, const float* masks, int plane, int n, float* dst,
                  cudaStream_t s);

// Label map (sh, sw) -> NEAREST-resized to a (th, tw) tile at (ox, oy) of a frame `dst_w` wide,
// like F.interpolate(mode="nearest-exact"); only the frame rectangle [x0, x1) x [y0, y1) is written.
void paste_sem(const int32_t* sem, int sh, int sw, int th, int tw, int ox, int oy, int x0, int y0,
               int x1, int y1, int32_t* dst, int dst_w, cudaStream_t s);

// int32 label map [n] -> uint8 [n] (ids & 255). Coalesced, wide stores: cheap even when dst is
// mapped host memory, where narrow or strided stores are slow (Jetson's I/O-coherent path).
void sem_to_u8(const int32_t* sem, uint8_t* dst, int n, cudaStream_t s);
// In place: labels not in class_mask (bit l keeps label l) -> 255, as Python's labels_to_use.
void sem_keep(int32_t* sem, int n, uint64_t class_mask, cudaStream_t s);
// [c, plane] (CHW) -> [plane, c] (HWC), one thread per output value (coalesced stores).
void chw_to_hwc(const float* src, float* dst, int c, int plane, cudaStream_t s);
