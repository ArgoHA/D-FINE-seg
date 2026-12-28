#include "kernels_core.h"

#include <cuda_fp16.h>

#include "kernel_util.cuh"

namespace {

// ---- sources: one pixel of the frame as uint8 RGB values (in floats) ----------------------

struct RgbSrc {  // RGB8 / BGR8
  const uint8_t* p;
  int pitch, swap;
  __device__ __forceinline__ float3 at(int x, int y) const {
    const uint8_t* q = p + (size_t)y * pitch + x * 3;
    return swap ? make_float3(q[2], q[1], q[0]) : make_float3(q[0], q[1], q[2]);
  }
};

// YUYV, rounded like cv2.cvtColor(COLOR_YUV2RGB_YUY2). The FMA placement copies the PTX that
// torch.compile/Triton generated for the rover's cam_infer.py prep (bit-identical with it):
//   R = fma(Y', 1.163999, V'*1.595999); G = fma(U', -0.391, fma(Y', 1.163999, -(V'*0.813)));
//   B = fma(Y', 1.163999, U'*2.017999), Y' = max(Y-16, 0), U' = U-128, V' = V-128.
// Intrinsics so nvcc cannot re-contract differently.
struct YuyvSrc {
  const uint8_t* p;
  int pitch;
  __device__ __forceinline__ float3 at(int x, int y) const {
    const uint32_t pair = __ldg(reinterpret_cast<const uint32_t*>(p + (size_t)y * pitch) + (x >> 1));
    const float yy = __int2float_rn((x & 1) ? (pair >> 16) & 0xff : pair & 0xff);
    const float u = __int2float_rn(int((pair >> 8) & 0xff) - 128);
    const float v = __int2float_rn(int(pair >> 24) - 128);
    const float ym = fmaxf(__fadd_rn(yy, -16.f), 0.f);
    const float R = __fmaf_rn(ym, 1.163999f, __fmul_rn(v, 1.595999f));
    const float G = __fmaf_rn(u, -0.391f, __fmaf_rn(ym, 1.163999f, -__fmul_rn(v, 0.813f)));
    const float B = __fmaf_rn(ym, 1.163999f, __fmul_rn(u, 2.017999f));
    return make_float3(fminf(fmaxf(rintf(R), 0.f), 255.f),  // rintf: half to even, as torch.round
                       fminf(fmaxf(rintf(G), 0.f), 255.f), fminf(fmaxf(rintf(B), 0.f), 255.f));
  }
};

// NV12, bit-exact with PyNvVideoCodec's RGB output (verified on 8.4M decoded pixels): limited
// range, 255/219 luma and 255/224 chroma gain, coefficients derived from kr/kb in float
// (evaluating them in double instead is 1 ulp off on the G coefficient), nearest chroma,
// truncating cast. __fmul_rn/__fadd_rn block FMA contraction, which the reference does not use.
struct Nv12Src {
  const uint8_t *y, *uv;
  int pitch;
  bool bt709;
  __device__ __forceinline__ float3 at(int x, int yy) const {
    const float kr = bt709 ? 0.2126f : 0.299f, kb = bt709 ? 0.0722f : 0.114f, c = 255.f / 224.f;
    const float rv = 2.f * (1.f - kr) * c, bu = 2.f * (1.f - kb) * c;
    const float gu = -2.f * kb * (1.f - kb) / (1.f - kr - kb) * c;
    const float gv = -2.f * kr * (1.f - kr) / (1.f - kr - kb) * c;
    const float fy = __fmul_rn(255.f / 219.f, (float)y[(size_t)yy * pitch + x] - 16.f);
    const uint8_t* q = uv + (size_t)(yy >> 1) * pitch + (x & ~1);
    const float fu = (float)q[0] - 128.f, fv = (float)q[1] - 128.f;
    const float r = __fadd_rn(fy, __fmul_rn(rv, fv));
    const float g = __fadd_rn(__fadd_rn(fy, __fmul_rn(gu, fu)), __fmul_rn(gv, fv));
    const float b = __fadd_rn(fy, __fmul_rn(bu, fu));
    return make_float3(dfine_seg_clamp_u8(r), dfine_seg_clamp_u8(g), dfine_seg_clamp_u8(b));
  }
};

// One thread per output pixel. The resize is bit-exact with torch's CUDA upsample_bilinear2d:
// nvcc folds each `w0*a + w1*b` into fma(w0, a, w1*b) (same for the outer sum), and / 255 is a
// multiply by the float reciprocal (x.div_(255.)). kRound adds torch.round (rintf, half to even)
// before it. Each source pixel is converted to uint8 RGB first, so this is resize(rgb(frame)).
template <class Src, bool kRound>
__global__ void k_preprocess(Src src, int sw, int sh, float* dst, uint8_t* rgb, int rgb_pitch,
                             int out_h, int out_w) {
  const int dx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dy = blockIdx.y * blockDim.y + threadIdx.y;
  if (dx >= out_w || dy >= out_h) return;
  int x0, x1, y0, y1;
  float lx, ly;
  dfine_seg_src_index(dx, (float)sw / out_w, sw, x0, x1, lx);
  dfine_seg_src_index(dy, (float)sh / out_h, sh, y0, y1, ly);
  const float3 a = src.at(x0, y0), b = src.at(x1, y0), c = src.at(x0, y1), d = src.at(x1, y1);
  const float h0 = 1.f - ly, h1 = ly, w0 = 1.f - lx, w1 = lx, inv = 1.0f / 255.0f;
  auto lerp = [&](float p00, float p01, float p10, float p11) {
    const float i0 = fmaf(w0, p00, __fmul_rn(w1, p01)), i1 = fmaf(w0, p10, __fmul_rn(w1, p11));
    const float v = fmaf(h0, i0, __fmul_rn(h1, i1));
    return kRound ? fminf(fmaxf(rintf(v), 0.f), 255.f) : v;
  };
  const float v[3] = {lerp(a.x, b.x, c.x, d.x), lerp(a.y, b.y, c.y, d.y), lerp(a.z, b.z, c.z, d.z)};
  const size_t plane = (size_t)out_h * out_w, o = (size_t)dy * out_w + dx;
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
    if (dst) dst[o + ch * plane] = __fmul_rn(v[ch], inv);
    if (rgb) rgb[(size_t)dy * rgb_pitch + dx * 3 + ch] = dfine_seg_clamp_u8(v[ch]);
  }
}

template <class Src>
void launch_preprocess(const Src& src, int sw, int sh, int out_h, int out_w, bool round,
                       float* dst, uint8_t* rgb, int rgb_pitch, cudaStream_t s) {
  const dim3 blk(32, 8), grd((out_w + 31) / 32, (out_h + 7) / 8);
  if (round)
    k_preprocess<Src, true><<<grd, blk, 0, s>>>(src, sw, sh, dst, rgb, rgb_pitch, out_h, out_w);
  else
    k_preprocess<Src, false><<<grd, blk, 0, s>>>(src, sw, sh, dst, rgb, rgb_pitch, out_h, out_w);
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

// One pixel (tx, ty) of mask m [mh0, mw0] upsampled to a (gh, gw) grid, binarized. The fp16
// round trips mirror process_masks: masks.half(), float accumulation, half output vs the
// threshold. Shared by the dense and the cropped kernels, so their pixels are identical.
__device__ __forceinline__ uint8_t mask_px(const float* m, int mh0, int mw0, int gh, int gw,
                                           int tx, int ty, float thresh) {
  int x0, x1, y0, y1;
  float lx, ly;
  dfine_seg_src_index(tx, (float)mw0 / gw, mw0, x0, x1, lx);
  dfine_seg_src_index(ty, (float)mh0 / gh, mh0, y0, y1, ly);
  auto hf = [&](int yy, int xx) { return __half2float(__float2half_rn(m[yy * mw0 + xx])); };
  const float w0 = 1.f - lx, h0 = 1.f - ly;
  float i0 = fmaf(w0, hf(y0, x0), __fmul_rn(lx, hf(y0, x1)));
  float i1 = fmaf(w0, hf(y1, x0), __fmul_rn(lx, hf(y1, x1)));
  return __half2float(__float2half_rn(fmaf(h0, i0, __fmul_rn(ly, i1)))) >= thresh ? 1 : 0;
}

// One thread per output pixel per instance (instance on blockIdx.z).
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
      (float)ty >= by1 && (float)ty < by2)  // cleanup_masks
    v = mask_px(masks + (size_t)d->src[i] * mh0 * mw0, mh0, mw0, r.w, r.z, tx, ty, thresh);
  dst[((size_t)i * h + y) * w + x] = v;
}

// One thread per packed output byte: binary search for its job (n <= kMaxDet, offsets
// ascending), then the same pixel as k_upsample_masks. Consecutive threads write consecutive
// bytes, so the stores coalesce (mapped host memory included).
__global__ void k_crop_masks(const CropJob* jobs, int n, long long total, const float* masks,
                             int mh0, int mw0, int gh, int gw, float thresh, uint8_t* dst) {
  const long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  int lo = 0, hi = n - 1;  // last job with off <= g
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (jobs[mid].off <= g) lo = mid;
    else hi = mid - 1;
  }
  const CropJob j = jobs[lo];
  const int local = (int)(g - j.off), ry = local / j.w, rx = local - ry * j.w;
  dst[g] = mask_px(masks + (size_t)j.src * mh0 * mw0, mh0, mw0, gh, gw, j.x + rx, j.y + ry, thresh);
}

// 16 labels per thread: four int4 loads, one 16-byte store.
__global__ void k_sem_u8_16(const int4* __restrict__ sem, uint4* __restrict__ lab, int n16) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int4 v = sem[i * 4 + k];
    w[k] = uint32_t(v.x & 255) | uint32_t(v.y & 255) << 8 | uint32_t(v.z & 255) << 16 |
           uint32_t(v.w & 255) << 24;
  }
  lab[i] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Not 16-byte aligned (or n % 16): 4 labels per thread when 4-aligned, else one.
__global__ void k_sem_u8_4(const int4* __restrict__ sem, uchar4* __restrict__ lab, int n4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const int4 v = sem[i];
  lab[i] = make_uchar4(v.x, v.y, v.z, v.w);
}

__global__ void k_sem_u8_1(const int32_t* __restrict__ sem, uint8_t* __restrict__ lab, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) lab[i] = uint8_t(sem[i]);
}

__global__ void k_sem_keep(int32_t* __restrict__ sem, int n, uint64_t class_mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int l = sem[i];
  if (!(l >= 0 && l < 64 && ((class_mask >> l) & 1))) sem[i] = 255;
}

// CHW -> HWC with one thread per output value: coalesced stores, gathered (cached) loads.
// Measured on the Orin Nano (6 x 120 x 192 into mapped host memory): 15 us, against 140 us
// for a thread per pixel writing its 6 values (strided stores).
__global__ void k_chw_to_hwc(const float* __restrict__ src, float* __restrict__ dst, int c,
                             int plane) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= c * plane) return;
  const int px = j / c, k = j - px * c;
  dst[j] = src[(size_t)k * plane + px];
}

// Row i of dst = engine mask row d->src[i], for the first n detections.
__global__ void k_gather_masks(const Dets* d, const float* masks, int plane, float* dst) {
  const int i = blockIdx.y, p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < plane) dst[(size_t)i * plane + p] = masks[(size_t)d->src[i] * plane + p];
}

// F.interpolate(mode="nearest-exact") of the (sh, sw) label map to a (th, tw) tile at (ox, oy) of the
// frame, written only over the frame rectangle [x0, x1) x [y0, y1).
__global__ void k_paste_sem(const int32_t* sem, int sh, int sw, int th, int tw, int ox, int oy,
                            int x0, int y0, int x1, int y1, int32_t* dst, int dst_w) {
  const int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
  const int y = y0 + blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= x1 || y >= y1) return;
  const int sx = min((int)floorf((x - ox + 0.5f) * ((float)sw / tw)), sw - 1);
  const int sy = min((int)floorf((y - oy + 0.5f) * ((float)sh / th)), sh - 1);
  dst[(size_t)y * dst_w + x] = sem[sy * sw + sx];
}

}  // namespace

void preprocess(const SrcImage& src, int out_h, int out_w, bool round, float* dst, uint8_t* rgb,
                int rgb_pitch, cudaStream_t s) {
  switch (src.fmt) {
    case DFINE_SEG_RGB8:
    case DFINE_SEG_BGR8:
      launch_preprocess(RgbSrc{src.data, src.pitch, src.fmt == DFINE_SEG_BGR8}, src.w, src.h, out_h,
                        out_w, round, dst, rgb, rgb_pitch, s);
      break;
    case DFINE_SEG_YUYV:
      launch_preprocess(YuyvSrc{src.data, src.pitch}, src.w, src.h, out_h, out_w, round, dst, rgb,
                        rgb_pitch, s);
      break;
    case DFINE_SEG_NV12:
      launch_preprocess(Nv12Src{src.data, src.uv, src.pitch, src.bt709}, src.w, src.h, out_h,
                        out_w, round, dst, rgb, rgb_pitch, s);
      break;
  }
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

void crop_masks(const CropJob* jobs, int n, long long total, const float* masks, int mh0, int mw0,
                int img_h, int img_w, float thresh, uint8_t* dst, cudaStream_t s) {
  if (n <= 0 || total <= 0) return;
  const long long blocks = (total + 255) / 256;
  k_crop_masks<<<(unsigned)blocks, 256, 0, s>>>(jobs, n, total, masks, mh0, mw0, img_h, img_w,
                                                thresh, dst);
}

void sem_to_u8(const int32_t* sem, uint8_t* dst, int n, cudaStream_t s) {
  if (n <= 0) return;
  const uintptr_t a = reinterpret_cast<uintptr_t>(dst);
  if (n % 16 == 0 && a % 16 == 0) {
    const int n16 = n / 16;
    k_sem_u8_16<<<(n16 + 255) / 256, 256, 0, s>>>(reinterpret_cast<const int4*>(sem),
                                                  reinterpret_cast<uint4*>(dst), n16);
  } else if (n % 4 == 0 && a % 4 == 0) {
    const int n4 = n / 4;
    k_sem_u8_4<<<(n4 + 255) / 256, 256, 0, s>>>(reinterpret_cast<const int4*>(sem),
                                                reinterpret_cast<uchar4*>(dst), n4);
  } else {
    k_sem_u8_1<<<(n + 255) / 256, 256, 0, s>>>(sem, dst, n);
  }
}

void sem_keep(int32_t* sem, int n, uint64_t class_mask, cudaStream_t s) {
  if (n > 0) k_sem_keep<<<(n + 255) / 256, 256, 0, s>>>(sem, n, class_mask);
}

void chw_to_hwc(const float* src, float* dst, int c, int plane, cudaStream_t s) {
  const int total = c * plane;
  if (total > 0) k_chw_to_hwc<<<(total + 255) / 256, 256, 0, s>>>(src, dst, c, plane);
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
