#pragma once
// Video-path CUDA kernels: everything stays NV12 until the encoder. These only resize and paint
// the output frame; the model input (NV12 -> RGB -> engine size), the engine and the
// postprocess are the core's, behind dfine_seg.h. Detections are the core's DfineSegDets, read on the
// device (dfine_seg_dets), with boxes in source-frame pixels.
#include <cuda_runtime.h>
#include <dfine_seg.h>

#include <cstdint>

struct Nv12View {  // one NV12 frame: Y plane + interleaved UV plane, same pitch
  uint8_t* y;
  uint8_t* uv;
  int pitch;  // bytes per row
  int w, h;   // visible size (even)
};

// NV12 bilinear resize (luma and chroma planes independently); memcpy when sizes match.
void nv12_resize(const Nv12View& src, const Nv12View& dst, cudaStream_t s);
// Box outlines blended into an NV12 frame; boxes scaled by (sx, sy) into frame pixels.
// palette: [n_classes][3] Y,U,V on device.
void draw_boxes(const Nv12View& frame, const DfineSegDets* dets, float sx, float sy,
                const uint8_t* palette, int n_classes, int thick, float alpha, cudaStream_t s);
// Instance masks (dfine_seg_masks: [max_det, mh0, mw0]) -> owner map [mh, mw] (0 = background,
// else 1 + index into dets, first covering instance wins); boxes scaled by (bsx, bsy) into the
// map. The rendering-side counterpart of dfine_seg_upsample_masks (same pixels, threshold 0.5): one
// map instead of N per-instance masks, which is what the overlay needs and a fraction of the
// memory.
void mask_owners(const DfineSegDets* dets, const float* masks, int mh0, int mw0, int mh, int mw,
                 float bsx, float bsy, uint16_t* owner, cudaStream_t s);
// Annotator._draw_masks: body fill + contour (3x3 neighbourhood spans two ids) blended into the
// frame, owner map nearest-resampled to the frame size.
void draw_masks(const Nv12View& frame, const DfineSegDets* dets, const uint16_t* owner, int mh, int mw,
                const uint8_t* palette, int n_classes, float body_alpha, float edge_alpha,
                cudaStream_t s);
// Annotator._draw_sem_seg: dense label map [ih, iw] int32 nearest-resampled onto the frame and
// blended with `alpha`; ids outside class_mask (0 = all) count as ignore and stay unblended.
void draw_sem_seg(const Nv12View& frame, const int32_t* map, int ih, int iw, const uint8_t* palette,
                  int n_classes, uint64_t class_mask, float alpha, cudaStream_t s);
