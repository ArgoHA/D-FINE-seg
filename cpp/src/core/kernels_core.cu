#include "kernels_core.h"

#include <cuda_fp16.h>

#include "kernel_util.cuh"

namespace {

// Bit-exact with torch's CUDA upsample_bilinear2d + div_(255), the same contraction pattern as
// the NV12 path: nvcc folds each `w0*a + w1*b` into fma(w0, a, w1*b), and the scalar division
// is a multiply by the float reciprocal.
__global__ void k_preprocess_image(const uint8_t* src, int sp, int sw, int sh, int swap_rb,
                                   float* dst, int in_h, int in_w) {
  int dx = blockIdx.x * blockDim.x + threadIdx.x;
  int dy = blockIdx.y * blockDim.y + threadIdx.y;
  if (dx >= in_w || dy >= in_h) return;
  int x0, x1, y0, y1;
  float lx, ly;
  dfine_src_index(dx, (float)sw / in_w, sw, x0, x1, lx);
  dfine_src_index(dy, (float)sh / in_h, sh, y0, y1, ly);
  const float h0 = 1.f - ly, h1 = ly, w0 = 1.f - lx, w1 = lx, inv = 1.0f / 255.0f;
  const int plane = in_h * in_w, o = dy * in_w + dx;
  for (int c = 0; c < 3; ++c) {
    const int sc = swap_rb ? 2 - c : c;
    auto p = [&](int yy, int xx) { return (float)src[yy * sp + xx * 3 + sc]; };
    float i0 = fmaf(w0, p(y0, x0), __fmul_rn(w1, p(y0, x1)));
    float i1 = fmaf(w0, p(y1, x0), __fmul_rn(w1, p(y1, x1)));
    dst[o + c * plane] = __fmul_rn(fmaf(h0, i0, __fmul_rn(h1, i1)), inv);
  }
}

__device__ __forceinline__ float iou(const float* a, const float* b) {
  float x1 = fmaxf(a[0], b[0]), y1 = fmaxf(a[1], b[1]);
  float x2 = fminf(a[2], b[2]), y2 = fminf(a[3], b[3]);
  float inter = fmaxf(x2 - x1, 0.f) * fmaxf(y2 - y1, 0.f);
  float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / ua;
}

// One block. Candidates are already score-descending (TopK); valid ones are compacted in
// order, then greedy NMS runs over the (small) compacted set with one sync per survivor.
// NMS runs in engine-input space; (sx, sy) is applied only to the boxes written out, so the
// suppression result does not depend on the caller's output scale. Keypoints (kout != null)
// follow the survivors, x/y scaled like the boxes, as in TRTModel.rescale_kpts.
template <typename L>
__global__ void k_postprocess(const L* labels, const float* boxes, const float* scores, int k,
                              float conf, uint64_t class_mask, float thr, float sx, float sy,
                              Dets* out, const float4* kin, int nk, float4* kout) {
  __shared__ int idx[kMaxDet];
  __shared__ float sb[kMaxDet * 4];
  __shared__ int sup[kMaxDet];
  __shared__ int n;
  int t = threadIdx.x;
  if (t == 0) {
    n = 0;
    for (int i = 0; i < k; ++i) {
      long long l = (long long)labels[i];
      const float* b = boxes + i * 4;  // inverted (crossed FDR edges) or zero-area: not a detection
      bool ok = scores[i] >= conf && b[2] > b[0] && b[3] > b[1] &&
                (class_mask == 0 || (l >= 0 && l < 64 && ((class_mask >> l) & 1)));
      if (ok) idx[n++] = i;
    }
  }
  __syncthreads();
  int m = n;
  if (t < m) {
    for (int c = 0; c < 4; ++c) sb[t * 4 + c] = boxes[idx[t] * 4 + c];
    sup[t] = 0;
  }
  __syncthreads();
  for (int i = 0; i < m; ++i) {
    if (sup[i]) continue;  // uniform across the block: sup[i] is final before iteration i
    if (t > i && t < m && !sup[t] && iou(sb + i * 4, sb + t * 4) > thr) sup[t] = 1;
    __syncthreads();
  }
  if (t == 0) {
    int c = 0;
    for (int i = 0; i < m; ++i) {
      if (sup[i]) continue;
      for (int j = 0; j < 4; ++j) out->boxes[c * 4 + j] = sb[i * 4 + j] * ((j & 1) ? sy : sx);
      out->labels[c] = (int)labels[idx[i]];
      out->scores[c] = scores[idx[i]];
      out->src[c] = idx[i];
      ++c;
    }
    out->count = c;
  }
  if (kout) {  // uniform across the block
    __syncthreads();  // count/src from thread 0 above
    const int n = out->count * nk;
    for (int e = t; e < n; e += blockDim.x) {
      const int row = e / nk;
      float4 v = kin[(size_t)out->src[row] * nk + (e - row * nk)];
      v.x *= sx;
      v.y *= sy;
      kout[e] = v;
    }
  }
}

// One thread per output pixel per instance (instance on blockIdx.z). The fp16 round trips
// mirror process_masks: masks.half(), float accumulation, half output vs the threshold.
// win (tiled results): instance i is upsampled to its tile window (x, y, w, h) instead of the
// whole grid, with its box in tile pixels, and is zero outside the window (merge_tiles).
__global__ void k_upsample_masks(const Dets* d, const float* masks, int mh0, int mw0, int cap,
                                 int h, int w, float bsx, float bsy, float thresh, uint8_t* dst,
                                 const int4* win) {
  const int i = blockIdx.z;
  const int cnt = d->count < cap ? d->count : cap;
  if (i >= cnt) return;
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int4 r = win ? win[i] : make_int4(0, 0, w, h);
  const int tx = x - r.x, ty = y - r.y;
  const float bx1 = d->boxes[i * 4] * bsx, by1 = d->boxes[i * 4 + 1] * bsy;
  const float bx2 = d->boxes[i * 4 + 2] * bsx, by2 = d->boxes[i * 4 + 3] * bsy;
  uint8_t v = 0;
  if (tx >= 0 && tx < r.z && ty >= 0 && ty < r.w && (float)tx >= bx1 && (float)tx < bx2 &&
      (float)ty >= by1 && (float)ty < by2) {  // cleanup_masks
    int x0, x1, y0, y1;
    float lx, ly;
    dfine_src_index(tx, (float)mw0 / r.z, mw0, x0, x1, lx);
    dfine_src_index(ty, (float)mh0 / r.w, mh0, y0, y1, ly);
    const float* m = masks + (size_t)d->src[i] * mh0 * mw0;
    auto hf = [&](int yy, int xx) { return __half2float(__float2half_rn(m[yy * mw0 + xx])); };
    const float w0 = 1.f - lx, h0 = 1.f - ly;
    float i0 = fmaf(w0, hf(y0, x0), __fmul_rn(lx, hf(y0, x1)));
    float i1 = fmaf(w0, hf(y1, x0), __fmul_rn(lx, hf(y1, x1)));
    v = __half2float(__float2half_rn(fmaf(h0, i0, __fmul_rn(ly, i1)))) >= thresh ? 1 : 0;
  }
  dst[((size_t)i * h + y) * w + x] = v;
}

// Row i of dst = engine mask row d->src[i], for the first n detections.
__global__ void k_gather_masks(const Dets* d, const float* masks, int plane, float* dst) {
  const int i = blockIdx.y, p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < plane) dst[(size_t)i * plane + p] = masks[(size_t)d->src[i] * plane + p];
}

// F.interpolate(mode="nearest") of the (sh, sw) label map to a (th, tw) tile at (ox, oy) of the
// frame, written only over the frame rectangle [x0, x1) x [y0, y1).
__global__ void k_paste_sem(const int32_t* sem, int sh, int sw, int th, int tw, int ox, int oy,
                            int x0, int y0, int x1, int y1, int32_t* dst, int dst_w) {
  const int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
  const int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= x1 || y >= y1) return;
  const int sx = min((int)floorf((x - ox) * ((float)sw / tw)), sw - 1);
  const int sy = min((int)floorf((y - oy) * ((float)sh / th)), sh - 1);
  dst[(size_t)y * dst_w + x] = sem[sy * sw + sx];
}

}  // namespace

void preprocess_image(const uint8_t* src, int sp, int sw, int sh, int swap_rb, float* dst,
                      int in_h, int in_w, cudaStream_t s) {
  dim3 blk(32, 8), grd((in_w + 31) / 32, (in_h + 7) / 8);
  k_preprocess_image<<<grd, blk, 0, s>>>(src, sp, sw, sh, swap_rb, dst, in_h, in_w);
}

void postprocess(const void* labels, bool labels_i64, const float* boxes, const float* scores,
                 int k, float conf, uint64_t class_mask, float nms_iou, float sx, float sy,
                 Dets* out, cudaStream_t s, const float* kpts, int nk, float* kpts_out) {
  const float4* ki = (const float4*)kpts;
  float4* ko = kpts && kpts_out && nk > 0 ? (float4*)kpts_out : nullptr;
  if (labels_i64)
    k_postprocess<long long><<<1, kMaxDet, 0, s>>>((const long long*)labels, boxes, scores, k, conf,
                                                   class_mask, nms_iou, sx, sy, out, ki, nk, ko);
  else
    k_postprocess<int><<<1, kMaxDet, 0, s>>>((const int*)labels, boxes, scores, k, conf, class_mask,
                                             nms_iou, sx, sy, out, ki, nk, ko);
}

void upsample_masks(const Dets* dets, const float* masks, int mh0, int mw0, int cap, int h, int w,
                    float bsx, float bsy, float thresh, uint8_t* dst, cudaStream_t s,
                    const int4* win) {
  dim3 blk(32, 8), grd((w + 31) / 32, (h + 7) / 8, cap);
  k_upsample_masks<<<grd, blk, 0, s>>>(dets, masks, mh0, mw0, cap, h, w, bsx, bsy, thresh, dst,
                                       win);
}

void gather_masks(const Dets* dets, const float* masks, int plane, int n, float* dst,
                  cudaStream_t s) {
  if (n > 0) k_gather_masks<<<dim3((plane + 255) / 256, n), 256, 0, s>>>(dets, masks, plane, dst);
}

void paste_sem(const int32_t* sem, int sh, int sw, int th, int tw, int ox, int oy, int x0, int y0,
               int x1, int y1, int32_t* dst, int dst_w, cudaStream_t s) {
  dim3 blk(32, 8), grd((x1 - x0 + 31) / 32, (y1 - y0 + 7) / 8);
  k_paste_sem<<<grd, blk, 0, s>>>(sem, sh, sw, th, tw, ox, oy, x0, y0, x1, y1, dst, dst_w);
}
