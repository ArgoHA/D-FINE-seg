// C API over the engine + core kernels. A model is one deserialized engine shared read-only;
// a slot is one execution context (own CUDA graphs, own buffers), which is what makes
// concurrency and pipelining the caller's choice rather than ours.
#include "dfine_seg.h"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <new>
#include <numeric>
#include <string>
#include <vector>

#include "common.h"
#include "engine.h"
#include "kernels_core.h"

namespace {
thread_local std::string g_err;
void set_err(const std::string& e) { g_err = e; }
DfineSegStatus bad_arg(const char* fn) {
  set_err(std::string("bad argument to ") + fn);
  return DFINE_SEG_ERR_ARG;
}

// Guards the C boundary: no exception may cross it, every failure leaves a readable message.
template <typename F>
DfineSegStatus guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    set_err(e.what());
    return DFINE_SEG_ERR_CUDA;
  }
}

int tight_pitch(const DfineSegImage& im) {
  switch (im.fmt) {
    case DFINE_SEG_RGB8:
    case DFINE_SEG_BGR8: return im.w * 3;
    case DFINE_SEG_YUYV: return im.w * 2;
    case DFINE_SEG_NV12: return im.w;
  }
  return 0;
}

// Why an image can't be used, or "" if it can.
std::string check_image(const DfineSegImage* im) {
  if (!im || !im->data) return "image or its data is NULL";
  if (im->w <= 0 || im->h <= 0) return "image size must be > 0";
  if (im->fmt < DFINE_SEG_RGB8 || im->fmt > DFINE_SEG_NV12) return "unknown image format";
  if (im->bt709 && im->fmt != DFINE_SEG_NV12) return "bt709 is for NV12 images only";
  if (im->fmt == DFINE_SEG_YUYV && im->w % 2) return "YUYV needs an even width";
  if (im->fmt == DFINE_SEG_NV12 && (im->w % 2 || im->h % 2)) return "NV12 needs an even width and height";
  if (im->pitch < 0 || (im->pitch && im->pitch < tight_pitch(*im))) return "pitch is smaller than a row";
  const int pitch = im->pitch ? im->pitch : tight_pitch(*im);
  if (im->fmt == DFINE_SEG_YUYV && ((uintptr_t)im->data % 4 || pitch % 4))
    return "YUYV data and pitch must be 4-byte aligned";
  return "";
}

// The image with its defaults resolved, for the kernels (data must be device-accessible).
SrcImage to_src(const DfineSegImage& im) {
  SrcImage s;
  s.data = (const uint8_t*)im.data;
  s.w = im.w;
  s.h = im.h;
  s.fmt = im.fmt;
  s.bt709 = im.bt709 != 0;
  s.pitch = im.pitch ? im.pitch : tight_pitch(im);
  if (im.fmt == DFINE_SEG_NV12) s.uv = im.uv ? (const uint8_t*)im.uv : s.data + (size_t)s.pitch * im.h;
  return s;
}

bool same_src(const SrcImage& a, const SrcImage& b) {
  return a.data == b.data && a.uv == b.uv && a.w == b.w && a.h == b.h && a.pitch == b.pitch &&
         a.fmt == b.fmt && a.bt709 == b.bt709;
}
}  // namespace

struct DfineSegModel {
  TrtEngine engine;
  DfineSegInfo info{};
  int device = 0;
  float conf = 0.5f, nms_iou = 0.7f;
  uint64_t class_mask = 0;  // 0 = every class
  DfineSegResize resize = DFINE_SEG_RESIZE_U8;
  explicit DfineSegModel(const std::string& p) : engine(p) {}
};

struct DfineSegSlot {
  const DfineSegModel* m = nullptr;
  cudaStream_t stream = nullptr;  // used for graph capture and by the blocking path
  cudaEvent_t done = nullptr;
  cudaEvent_t prior = nullptr;  // blocking calls: the caller's default-stream work, see after_prior
  TrtContext* ctx = nullptr;
  Dets* dets = nullptr;       // device
  float* kpts = nullptr;      // device, kpts engines: [max_det, n_kpts, 4] in image pixels
  uint8_t* stage = nullptr;   // device staging for host input
  size_t stage_cap = 0;
  int img_w = 0, img_h = 0;   // last infer, for box/mask scaling
  // dfine_seg_slot_register: preprocess + engine captured for one input buffer.
  struct Registered {
    SrcImage src;
    DfineSegResize resize;
    cudaGraphExec_t graph;
  };
  std::vector<Registered> regs;
  CropJob* jobs = nullptr;    // device, dfine_seg_crop_masks: kMaxDet entries
  cudaEvent_t jobs_free = nullptr;  // recorded after the last kernel that read `jobs`
  // Last call was dfine_seg_infer_tiled on a segment engine: the merged instances (boxes in tile
  // pixels, src = row of tmasks), their tile windows, and every tile's candidate masks.
  bool tiled = false;
  Dets* tdets = nullptr;
  int4* twin = nullptr;
  float* tmasks = nullptr;
  size_t tmasks_rows = 0;
  ~DfineSegSlot() {
    if (stream) cudaStreamSynchronize(stream);
    for (auto& r : regs) cudaGraphExecDestroy(r.graph);
    if (ctx) delete ctx;
    if (dets) cudaFree(dets);
    if (kpts) cudaFree(kpts);
    if (stage) cudaFree(stage);
    if (jobs) cudaFree(jobs);
    if (tdets) cudaFree(tdets);
    if (twin) cudaFree(twin);
    if (tmasks) cudaFree(tmasks);
    if (done) cudaEventDestroy(done);
    if (prior) cudaEventDestroy(prior);
    if (jobs_free) cudaEventDestroy(jobs_free);
    if (stream) cudaStreamDestroy(stream);
  }
  const Registered* find(const SrcImage& src, DfineSegResize mode) const {
    for (const auto& r : regs)
      if (r.resize == mode && same_src(r.src, src)) return &r;
    return nullptr;
  }
};

namespace {
// Copies a host image into the slot's device staging buffer (tight rows, NV12's UV plane right
// after Y) and returns it as a device image.
SrcImage stage(DfineSegSlot* s, const DfineSegImage& im, cudaStream_t stream) {
  const SrcImage h = to_src(im);  // host pointers
  const size_t row = (size_t)tight_pitch(im);
  const size_t rows = im.fmt == DFINE_SEG_NV12 ? (size_t)im.h * 3 / 2 : (size_t)im.h;
  const size_t need = row * rows;
  if (need > s->stage_cap) {
    if (s->stage) CK(cudaFree(s->stage));
    s->stage = nullptr;
    s->stage_cap = 0;
    CK(cudaMalloc(&s->stage, need));
    s->stage_cap = need;
  }
  CK(cudaMemcpy2DAsync(s->stage, row, h.data, (size_t)h.pitch, row, im.h, cudaMemcpyHostToDevice,
                       stream));
  if (im.fmt == DFINE_SEG_NV12)
    CK(cudaMemcpy2DAsync(s->stage + row * im.h, row, h.uv, (size_t)h.pitch, row, im.h / 2,
                         cudaMemcpyHostToDevice, stream));
  SrcImage d = h;
  d.data = s->stage;
  d.pitch = (int)row;
  d.uv = im.fmt == DFINE_SEG_NV12 ? s->stage + row * im.h : nullptr;
  return d;
}
}  // namespace

const char* dfine_seg_last_error(void) { return g_err.empty() ? "" : g_err.c_str(); }

DfineSegModel* dfine_seg_open(const char* engine_path, int device) {
  if (!engine_path) {
    set_err("engine_path is NULL");
    return nullptr;
  }
  try {
    CK(cudaSetDevice(device));
    auto* m = new DfineSegModel(engine_path);
    const TrtEngine& e = m->engine;
    m->device = device;
    m->info.in_w = e.in_w;
    m->info.in_h = e.in_h;
    m->info.in_c = e.in_c;
    m->info.max_det = e.k;
    m->info.mask_h = e.mask_h;
    m->info.mask_w = e.mask_w;
    m->info.sem_h = e.sem_h;
    m->info.sem_w = e.sem_w;
    m->info.probs_c = e.probs_c;
    m->info.probs_h = e.probs_h;
    m->info.probs_w = e.probs_w;
    m->info.num_kpts = e.n_kpts;
    m->info.task = e.sem_seg     ? DFINE_SEG_SEM_SEG
                   : e.has_masks ? DFINE_SEG_SEGMENT
                   : e.n_kpts    ? DFINE_SEG_KPTS
                                 : DFINE_SEG_DETECT;
    if (e.k > DFINE_SEG_MAX_DET) {
      delete m;
      set_err("engine top-K exceeds DFINE_SEG_MAX_DET");
      return nullptr;
    }
    return m;
  } catch (const std::exception& ex) {
    set_err(ex.what());
    return nullptr;
  }
}

void dfine_seg_close(DfineSegModel* m) { delete m; }

const DfineSegInfo* dfine_seg_info(const DfineSegModel* m) { return m ? &m->info : nullptr; }

void dfine_seg_set_conf(DfineSegModel* m, float conf) {
  if (m) m->conf = conf;
}
void dfine_seg_set_nms_iou(DfineSegModel* m, float iou) {
  if (m) m->nms_iou = iou;
}

DfineSegStatus dfine_seg_set_classes(DfineSegModel* m, const int* ids, int n) {
  if (!m) return bad_arg(__func__);
  uint64_t mask = 0;
  for (int i = 0; i < n && ids; ++i) {
    if (ids[i] < 0 || ids[i] >= 64) {
      set_err("class id out of range (0-63)");
      return DFINE_SEG_ERR_ARG;
    }
    mask |= 1ULL << ids[i];
  }
  m->class_mask = mask;
  return DFINE_SEG_OK;
}

DfineSegStatus dfine_seg_set_resize(DfineSegModel* m, DfineSegResize mode) {
  if (!m || (mode != DFINE_SEG_RESIZE_U8 && mode != DFINE_SEG_RESIZE_FLOAT)) {
    set_err("bad argument to dfine_seg_set_resize");
    return DFINE_SEG_ERR_ARG;
  }
  m->resize = mode;
  return DFINE_SEG_OK;
}

DfineSegSlot* dfine_seg_slot_create(const DfineSegModel* m) {
  if (!m) {
    set_err("model is NULL");
    return nullptr;
  }
  auto* s = new (std::nothrow) DfineSegSlot();
  if (!s) return nullptr;
  s->m = m;
  try {
    CK(cudaSetDevice(m->device));
    CK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s->prior, cudaEventDisableTiming));
    CK(cudaMalloc(&s->dets, sizeof(Dets)));
    CK(cudaMemset(s->dets, 0, sizeof(Dets)));
    if (m->engine.n_kpts) {
      const size_t kb = (size_t)m->engine.k * m->engine.n_kpts * 4 * sizeof(float);
      CK(cudaMalloc(&s->kpts, kb));
      CK(cudaMemset(s->kpts, 0, kb));
    }
    // Capture happens here, not on the hot path: the graph bakes in the buffer addresses.
    s->ctx = new TrtContext(const_cast<TrtEngine&>(m->engine), s->stream);
    return s;
  } catch (const std::exception& ex) {
    set_err(ex.what());
    delete s;
    return nullptr;
  }
}

void dfine_seg_slot_destroy(DfineSegSlot* s) { delete s; }

DfineSegStatus dfine_seg_slot_register(DfineSegSlot* s, const DfineSegImage* img) {
  if (!s) {
    set_err("slot is NULL");
    return DFINE_SEG_ERR_ARG;
  }
  const std::string bad = check_image(img);
  if (!bad.empty() || !img->on_device) {
    set_err(bad.empty() ? "dfine_seg_slot_register needs a device image (on_device = 1)" : bad);
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    const DfineSegModel* m = s->m;
    const TrtEngine& e = m->engine;
    const SrcImage src = to_src(*img);
    if (s->find(src, m->resize)) return DFINE_SEG_OK;
    const bool round = m->resize == DFINE_SEG_RESIZE_U8;
    CK(cudaStreamWaitEvent(s->stream, s->done, 0));  // an infer still in flight uses ctx->input
    // the kernel's first launch (module load) outside the capture
    preprocess(src, e.in_h, e.in_w, round, s->ctx->input, nullptr, 0, s->stream);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s->stream));
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeThreadLocal));
    try {
      preprocess(src, e.in_h, e.in_w, round, s->ctx->input, nullptr, 0, s->stream);
      s->ctx->enqueue(s->stream);
    } catch (...) {
      cudaStreamEndCapture(s->stream, &g);  // never leave the stream capturing
      if (g) cudaGraphDestroy(g);
      throw;
    }
    CK(cudaStreamEndCapture(s->stream, &g));
    cudaGraphExec_t ge = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&ge, g, 0);
    cudaGraphDestroy(g);
    CK(ie);
    s->regs.push_back({src, m->resize, ge});
    CK(cudaGraphUpload(ge, s->stream));  // not on the first real frame
    CK(cudaStreamSynchronize(s->stream));
    return DFINE_SEG_OK;
  });
}

const DfineSegDets* dfine_seg_dets(const DfineSegSlot* s) { return s ? s->dets : nullptr; }
const float* dfine_seg_masks(const DfineSegSlot* s) { return s && s->ctx ? s->ctx->masks : nullptr; }
const int32_t* dfine_seg_sem(const DfineSegSlot* s) { return s && s->ctx ? s->ctx->sem : nullptr; }
const float* dfine_seg_sem_probs(const DfineSegSlot* s) { return s && s->ctx ? s->ctx->probs : nullptr; }
const float* dfine_seg_kpts(const DfineSegSlot* s) { return s ? s->kpts : nullptr; }
const float* dfine_seg_input(const DfineSegSlot* s) { return s && s->ctx ? s->ctx->input : nullptr; }
cudaEvent_t dfine_seg_event(const DfineSegSlot* s) { return s ? s->done : nullptr; }

DfineSegStatus dfine_seg_infer_async(DfineSegModel* m, DfineSegSlot* s, const DfineSegImage* img,
                              cudaStream_t stream) {
  if (!m || !s) {
    set_err("bad argument to dfine_seg_infer_async");
    return DFINE_SEG_ERR_ARG;
  }
  if (s->m != m) {
    set_err("slot belongs to a different model");
    return DFINE_SEG_ERR_ARG;
  }
  const std::string bad = check_image(img);
  if (!bad.empty()) {
    set_err(bad);
    return DFINE_SEG_ERR_ARG;
  }
  s->tiled = false;
  return guard([&]() -> DfineSegStatus {
    const TrtEngine& e = m->engine;
    const DfineSegSlot::Registered* r = img->on_device ? s->find(to_src(*img), m->resize) : nullptr;
    if (r) {
      CK(cudaGraphLaunch(r->graph, stream));
    } else {
      const SrcImage src = img->on_device ? to_src(*img) : stage(s, *img, stream);
      preprocess(src, e.in_h, e.in_w, m->resize == DFINE_SEG_RESIZE_U8, s->ctx->input, nullptr, 0,
                 stream);
      CK(cudaGetLastError());
      s->ctx->run(stream);
    }
    if (!e.sem_seg)
      postprocess(s->ctx->labels, e.labels_i64, s->ctx->boxes, s->ctx->scores, e.k, m->conf,
                  m->class_mask, m->nms_iou, (float)img->w / e.in_w, (float)img->h / e.in_h,
                  s->dets, stream, s->ctx->kpts, e.n_kpts, s->kpts);
    else if (m->class_mask)  // the probs keep every class, as in Python
      sem_keep(s->ctx->sem, e.sem_h * e.sem_w, m->class_mask, stream);
    s->img_w = img->w;
    s->img_h = img->h;
    CK(cudaEventRecord(s->done, stream));
    return DFINE_SEG_OK;
  });
}

namespace {
// The blocking calls run on the slot's own non-blocking stream. Order them after the work the
// caller queued on the legacy default stream or any blocking stream (cudaMemcpy of the frame,
// say), as a caller of a blocking function expects: recording on the legacy stream waits for
// all of those.
DfineSegStatus after_prior(DfineSegSlot* s) {
  return guard([&]() -> DfineSegStatus {
    CK(cudaEventRecord(s->prior, cudaStreamLegacy));
    CK(cudaStreamWaitEvent(s->stream, s->prior, 0));
    return DFINE_SEG_OK;
  });
}
}  // namespace

DfineSegStatus dfine_seg_infer(DfineSegModel* m, DfineSegSlot* s, const DfineSegImage* img, DfineSegDets* dets) {
  if (s) {
    const DfineSegStatus pst = after_prior(s);
    if (pst != DFINE_SEG_OK) return pst;
  }
  DfineSegStatus st = dfine_seg_infer_async(m, s, img, s ? s->stream : nullptr);
  if (st != DFINE_SEG_OK) return st;
  return guard([&]() -> DfineSegStatus {
    if (dets && m->engine.sem_seg) {
      set_err("sem_seg engines have no detections (use dfine_seg_sem)");
      return DFINE_SEG_ERR_ARG;
    }
    if (dets) {
      CK(cudaMemcpyAsync(dets, s->dets, sizeof(Dets), cudaMemcpyDeviceToHost, s->stream));
    }
    CK(cudaStreamSynchronize(s->stream));
    return DFINE_SEG_OK;
  });
}

namespace {
// Tile starts along one axis, as Python tile_windows(): the fewest tiles whose neighbours share
// at least `overlap` of a tile, spread evenly from 0 to length - tile.
struct TileAxis {
  int tile, span, step, n;
  TileAxis(int length, int t, double overlap)
      : tile(std::min(t, length)),
        span(length - tile),
        step(std::max(1, (int)(tile * (1 - overlap) + 0.5))),
        n((span + step - 1) / step + 1) {}
  int start(int k) const { return n == 1 ? 0 : (int)((long long)k * span / (n - 1)); }
  // Tile k owns [own(k), own(k + 1)) of a stitched sem_seg map: as in merge_tiles(), each
  // overlap is cut at its midline.
  int own(int k) const {
    return k == 0 ? 0 : k == n ? span + tile : (start(k - 1) + tile + start(k)) / 2;
  }
};

// Grows the slot's candidate-mask staging to at least `rows`, keeping the first `kept` rows.
void reserve_tile_masks(DfineSegSlot* s, size_t rows, size_t kept, size_t plane) {
  if (rows <= s->tmasks_rows) return;
  rows = std::max(rows, 2 * s->tmasks_rows);
  float* p = nullptr;
  CK(cudaMalloc(&p, rows * plane * sizeof(float)));
  if (kept)
    CK(cudaMemcpyAsync(p, s->tmasks, kept * plane * sizeof(float), cudaMemcpyDeviceToDevice,
                       s->stream));
  CK(cudaStreamSynchronize(s->stream));
  if (s->tmasks) CK(cudaFree(s->tmasks));
  s->tmasks = p;
  s->tmasks_rows = rows;
}
}  // namespace

int dfine_seg_tile_grid(int w, int h, int tile_w, int tile_h, double overlap, int* xyxy, int cap) {
  if (w <= 0 || h <= 0 || tile_w <= 0 || tile_h <= 0 || !(overlap >= 0 && overlap < 1) ||
      cap < 0 || (cap > 0 && !xyxy)) {
    set_err("bad argument to dfine_seg_tile_grid (sizes > 0, 0 <= overlap < 1)");
    return DFINE_SEG_ERR_ARG;
  }
  const TileAxis ax(w, tile_w, overlap), ay(h, tile_h, overlap);
  if ((long long)ax.n * ay.n > INT_MAX) {
    set_err("too many tiles");
    return DFINE_SEG_ERR_ARG;
  }
  const int n = ax.n * ay.n;
  for (int i = 0; i < std::min(n, cap); ++i) {
    const int x = ax.start(i % ax.n), y = ay.start(i / ax.n);
    int* o = xyxy + 4 * i;
    o[0] = x;
    o[1] = y;
    o[2] = x + ax.tile;
    o[3] = y + ay.tile;
  }
  return n;
}

DfineSegStatus dfine_seg_infer_tiled(DfineSegModel* m, DfineSegSlot* const* slots, int n_slots,
                              const DfineSegImage* img, int tile_w, int tile_h, double overlap,
                              DfineSegDets* dets, float* kpts, int32_t* sem) {
  if (!m || !slots || n_slots < 1 || !std::all_of(slots, slots + n_slots, [](auto* p) {
        return p != nullptr;
      })) {
    set_err("bad argument to dfine_seg_infer_tiled");
    return DFINE_SEG_ERR_ARG;
  }
  const std::string bad = check_image(img);
  if (!bad.empty() || (img->fmt != DFINE_SEG_RGB8 && img->fmt != DFINE_SEG_BGR8)) {
    set_err(bad.empty() ? "dfine_seg_infer_tiled takes RGB8 / BGR8 images only" : bad);
    return DFINE_SEG_ERR_ARG;
  }
  const int w = img->w, h = img->h, pitch = img->pitch ? img->pitch : w * 3;
  for (int i = 1; i < n_slots; ++i)
    if (std::find(slots, slots + i, slots[i]) != slots + i) {
      set_err("dfine_seg_infer_tiled needs distinct slots");  // a slot's next tile overwrites its last
      return DFINE_SEG_ERR_ARG;
    }
  for (int i = 0; i < n_slots; ++i) {
    const DfineSegStatus pst = after_prior(slots[i]);
    if (pst != DFINE_SEG_OK) return pst;
  }
  DfineSegSlot* s = slots[0];  // holds the merged result (dfine_seg_upsample_masks reads it)
  const TrtEngine& e = m->engine;
  if (e.sem_seg ? (!sem || dets || kpts) : (!dets || sem)) {
    set_err(e.sem_seg ? "sem_seg engines take `sem` only (no dets / kpts)"
                      : "`dets` is required and `sem` is for sem_seg engines only");
    return DFINE_SEG_ERR_ARG;
  }
  if (kpts && !e.n_kpts) {
    set_err("engine has no keypoints (kpts engines only)");
    return DFINE_SEG_ERR_ARG;
  }
  const int n = dfine_seg_tile_grid(w, h, tile_w, tile_h, overlap, nullptr, 0);
  if (n < 0) return (DfineSegStatus)n;
  const int ns = std::min(n_slots, n);
  const TileAxis ax(w, tile_w, overlap), ay(h, tile_h, overlap);
  auto x0_of = [&](int t) { return ax.start(t % ax.n); };
  auto y0_of = [&](int t) { return ay.start(t / ax.n); };
  // A tile is a sub-rectangle of the frame: offset pointer, the frame's pitch.
  auto tile_img = [&](int t) {
    DfineSegImage ti = *img;
    ti.data = (const uint8_t*)img->data + (size_t)y0_of(t) * pitch + (size_t)x0_of(t) * 3;
    ti.w = ax.tile;
    ti.h = ay.tile;
    ti.pitch = pitch;
    return ti;
  };
  // Tile t runs on slot t % ns, on that slot's stream, so up to ns tiles are in flight. Whatever
  // reads a slot's outputs is queued (or done) before the slot's next tile overwrites them.
  auto launch = [&](int t) {
    DfineSegSlot* st = slots[t % ns];
    const DfineSegImage ti = tile_img(t);
    return dfine_seg_infer_async(m, st, &ti, st->stream);
  };
  auto sync_all = [&]() {
    for (int k = 0; k < ns; ++k) CK(cudaStreamSynchronize(slots[k]->stream));
  };

  if (e.sem_seg)
    return guard([&]() -> DfineSegStatus {
      // No sync per tile: each map is pasted on its slot's stream before that slot's next tile;
      // tiles own disjoint parts of `sem`, so slots paste concurrently.
      for (int t = 0; t < n; ++t) {
        const int kx = t % ax.n, ky = t / ax.n;
        DfineSegSlot* st = slots[t % ns];
        DfineSegStatus r = launch(t);
        if (r != DFINE_SEG_OK) return r;
        paste_sem(st->ctx->sem, e.sem_h, e.sem_w, ay.tile, ax.tile, x0_of(t), y0_of(t),
                  ax.own(kx), ay.own(ky), ax.own(kx + 1), ay.own(ky + 1), sem, w, st->stream);
      }
      sync_all();
      return DFINE_SEG_OK;
    });

  const size_t plane = (size_t)e.mask_h * e.mask_w;  // segment engines
  return guard([&]() -> DfineSegStatus {
    struct Det {
      float box[4], tbox[4], score;  // box in frame pixels, tbox in its tile's
      int label, tile;
      bool cut;  // within 2 px of an inner edge of its tile: the object may go on beyond it
    };
    std::vector<Det> all;  // row i = row i of all_kp and of the staged masks (s->tmasks)
    const size_t kp_row = (size_t)e.n_kpts * 4;
    std::vector<float> all_kp;  // still in tile pixels
    DfineSegDets td;
    for (int t = 0; t < ns; ++t) {
      DfineSegStatus r = launch(t);
      if (r != DFINE_SEG_OK) return r;
    }
    for (int t = 0; t < n; ++t) {  // collect in tile order: the merge is the same for any ns
      const int x0 = x0_of(t), y0 = y0_of(t);
      DfineSegSlot* st = slots[t % ns];
      DfineSegStatus r = dfine_seg_copy_dets(st, &td, st->stream);
      if (r == DFINE_SEG_OK && kpts && td.count) {
        all_kp.resize((all.size() + td.count) * kp_row);
        r = dfine_seg_copy_kpts(st, &all_kp[all.size() * kp_row], td.count, st->stream);
      }
      if (r != DFINE_SEG_OK) return r;
      if (e.has_masks && td.count) {  // stage the masks before the slot's next tile
        if (all.size() + td.count > s->tmasks_rows) sync_all();  // in-flight gathers write there
        reserve_tile_masks(s, all.size() + td.count, all.size(), plane);
        gather_masks(st->dets, st->ctx->masks, (int)plane, td.count,
                     s->tmasks + all.size() * plane, st->stream);
      }
      if (t + ns < n && (r = launch(t + ns)) != DFINE_SEG_OK) return r;
      const int x1 = x0 + ax.tile, y1 = y0 + ay.tile;
      for (int i = 0; i < td.count; ++i) {
        const float* b = &td.boxes[i * 4];
        Det d{{b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0},
              {b[0], b[1], b[2], b[3]},
              td.scores[i],
              td.labels[i],
              t,
              false};
        // as in Python, from the frame-pixel box (same float rounding)
        d.cut = (x0 != 0 && d.box[0] - x0 <= 2.f) || (y0 != 0 && d.box[1] - y0 <= 2.f) ||
                (x1 != w && x1 - d.box[2] <= 2.f) || (y1 != h && y1 - d.box[3] <= 2.f);
        all.push_back(d);
      }
    }

    if (e.has_masks) sync_all();  // every gather landed before the masks are read

    // Python merge_tiles(): whole detections before cut ones, each by score, greedy; only a
    // kept detection suppresses, and only a same-class one from another tile: a whole one at
    // IoU > 0.5, a cut one when the kept box covers > 0.5 of it.
    std::vector<int> order(all.size()), keep;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return all[a].cut != all[b].cut ? !all[a].cut : all[a].score > all[b].score;
    });
    for (int j : order) {
      const float* bj = all[j].box;
      const float aj = std::max((bj[2] - bj[0]) * (bj[3] - bj[1]), 1e-6f);
      bool dup = false;
      for (int i : keep) {
        if (all[i].label != all[j].label || all[i].tile == all[j].tile) continue;
        const float* bi = all[i].box;
        const float iw = std::max(0.f, std::min(bi[2], bj[2]) - std::max(bi[0], bj[0]));
        const float ih = std::max(0.f, std::min(bi[3], bj[3]) - std::max(bi[1], bj[1]));
        const float ai = std::max((bi[2] - bi[0]) * (bi[3] - bi[1]), 1e-6f);
        const float inter = iw * ih;
        if ((all[j].cut ? inter / aj : inter / (ai + aj - inter)) > 0.5f) {
          dup = true;
          break;
        }
      }
      if (!dup) keep.push_back(j);
    }
    if ((int)keep.size() > DFINE_SEG_MAX_DET) {  // over the cap: drop the lowest scores, not cut ones
      std::vector<int> rank(keep.size());
      std::iota(rank.begin(), rank.end(), 0);
      std::stable_sort(rank.begin(), rank.end(),
                       [&](int a, int b) { return all[keep[a]].score > all[keep[b]].score; });
      std::vector<char> top(keep.size(), 0);
      for (int r = 0; r < DFINE_SEG_MAX_DET; ++r) top[rank[r]] = 1;
      std::vector<int> kept;
      for (size_t r = 0; r < keep.size(); ++r)
        if (top[r]) kept.push_back(keep[r]);
      keep.swap(kept);
    }

    dets->count = (int)keep.size();
    for (int r = 0; r < dets->count; ++r) {
      const Det& d = all[keep[r]];
      std::copy(d.box, d.box + 4, &dets->boxes[r * 4]);
      dets->scores[r] = d.score;
      dets->labels[r] = d.label;
      dets->src[r] = -1;
      if (!kpts) continue;
      const float* p = &all_kp[keep[r] * kp_row];
      float* q = kpts + r * kp_row;
      for (size_t k = 0; k < kp_row; k += 4) {
        q[k] = p[k] + x0_of(d.tile);
        q[k + 1] = p[k + 1] + y0_of(d.tile);
        q[k + 2] = p[k + 2];
        q[k + 3] = p[k + 3];
      }
    }

    if (e.has_masks) {  // what dfine_seg_upsample_masks needs: boxes in tile pixels, staged rows
      DfineSegDets md{};
      std::vector<int4> win(dets->count);
      md.count = dets->count;
      for (int r = 0; r < md.count; ++r) {
        const Det& d = all[keep[r]];
        std::copy(d.tbox, d.tbox + 4, &md.boxes[r * 4]);
        md.src[r] = keep[r];
        win[r] = make_int4(x0_of(d.tile), y0_of(d.tile), ax.tile, ay.tile);
      }
      if (!s->tdets) CK(cudaMalloc(&s->tdets, sizeof(Dets)));
      if (!s->twin) CK(cudaMalloc(&s->twin, kMaxDet * sizeof(int4)));
      CK(cudaMemcpyAsync(s->tdets, &md, sizeof(Dets), cudaMemcpyHostToDevice, s->stream));
      if (md.count)
        CK(cudaMemcpyAsync(s->twin, win.data(), win.size() * sizeof(int4),
                           cudaMemcpyHostToDevice, s->stream));
      CK(cudaStreamSynchronize(s->stream));
      s->tiled = true;
      s->img_w = w;
      s->img_h = h;
    }
    return DFINE_SEG_OK;
  });
}

DfineSegStatus dfine_seg_copy_dets(const DfineSegSlot* s, DfineSegDets* dst, cudaStream_t stream) {
  if (!s || !dst) return bad_arg(__func__);
  if (s->m->engine.sem_seg) {
    set_err("sem_seg engines have no detections (use dfine_seg_sem)");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    CK(cudaMemcpyAsync(dst, s->dets, sizeof(Dets), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return DFINE_SEG_OK;
  });
}

DfineSegStatus dfine_seg_copy_kpts(const DfineSegSlot* s, float* dst, int n, cudaStream_t stream) {
  if (!s || !dst || n < 0) return bad_arg(__func__);
  if (!s->kpts) {
    set_err("engine has no keypoints (kpts engines only)");
    return DFINE_SEG_ERR_ARG;
  }
  if (n > s->m->engine.k) {
    set_err("n exceeds the engine top-K");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    CK(cudaMemcpyAsync(dst, s->kpts, (size_t)n * s->m->engine.n_kpts * 4 * sizeof(float),
                       cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return DFINE_SEG_OK;
  });
}

DfineSegStatus dfine_seg_upsample_masks(const DfineSegModel* m, const DfineSegSlot* s, uint8_t* dst, int cap,
                                 int h, int w, float thresh, cudaStream_t stream) {
  if (!m || !s || !dst || cap <= 0 || h <= 0 || w <= 0) return bad_arg(__func__);
  if (!m->engine.has_masks) {
    set_err("engine has no masks (segment engines only)");
    return DFINE_SEG_ERR_ARG;
  }
  if (s->img_w <= 0) {
    set_err("no inference has run on this slot yet");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    if (s->tiled) {  // instances sit in their tile windows: frame grid only
      if (w != s->img_w || h != s->img_h) {
        set_err("after dfine_seg_infer_tiled, masks come at the frame size only");
        return DFINE_SEG_ERR_ARG;
      }
      upsample_masks(s->tdets, s->tmasks, m->engine.mask_h, m->engine.mask_w, cap, h, w, 1.f, 1.f,
                     thresh, dst, stream, s->twin);
      return DFINE_SEG_OK;
    }
    // Boxes are in image space; scale them into the (w, h) mask grid the caller asked for.
    upsample_masks(s->dets, s->ctx->masks, m->engine.mask_h, m->engine.mask_w, cap, h, w,
                   (float)w / s->img_w, (float)h / s->img_h, thresh, dst, stream);
    return DFINE_SEG_OK;
  });
}

DfineSegStatus dfine_seg_write_sem(const DfineSegSlot* s, uint8_t* dst, cudaStream_t stream) {
  if (!s || !dst) return bad_arg(__func__);
  const TrtEngine& e = s->m->engine;
  if (!e.sem_seg) {
    set_err("no label map (sem_seg engines only)");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    sem_to_u8(s->ctx->sem, dst, e.sem_h * e.sem_w, stream);
    CK(cudaGetLastError());
    return DFINE_SEG_OK;
  });
}

DfineSegStatus dfine_seg_write_sem_probs(const DfineSegSlot* s, float* dst, int hwc, cudaStream_t stream) {
  if (!s || !dst) return bad_arg(__func__);
  const TrtEngine& e = s->m->engine;
  if (!s->ctx->probs) {
    set_err("engine has no sem_seg_probs output (export with sem_seg_probs=True)");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    const int plane = e.probs_h * e.probs_w;
    if (hwc)
      chw_to_hwc(s->ctx->probs, dst, e.probs_c, plane, stream);
    else
      CK(cudaMemcpyAsync(dst, s->ctx->probs, (size_t)e.probs_c * plane * sizeof(float),
                         cudaMemcpyDefault, stream));
    CK(cudaGetLastError());
    return DFINE_SEG_OK;
  });
}

int dfine_seg_crop_masks(const DfineSegModel* m, DfineSegSlot* s, const DfineSegDets* dets, int n, float thresh,
                     uint8_t* dst, size_t cap, DfineSegMaskCrop* crops, cudaStream_t stream) {
  if (!m || !s || !dets || n < 0 || (n > 0 && !crops) || (cap > 0 && !dst)) {
    set_err("bad argument to dfine_seg_crop_masks");
    return DFINE_SEG_ERR_ARG;
  }
  const TrtEngine& e = m->engine;
  if (s->m != m || !e.has_masks) {
    set_err(s->m != m ? "slot belongs to a different model" : "engine has no masks (segment engines only)");
    return DFINE_SEG_ERR_ARG;
  }
  if (s->tiled || s->img_w <= 0) {
    set_err(s->tiled ? "dfine_seg_crop_masks: not after dfine_seg_infer_tiled (use dfine_seg_upsample_masks)"
                     : "no inference has run on this slot yet");
    return DFINE_SEG_ERR_ARG;
  }
  if (dets->count < 0 || dets->count > e.k) {
    set_err("dets->count out of range: pass this slot's own detections");
    return DFINE_SEG_ERR_ARG;
  }
  n = std::min(n, dets->count);
  const int W = s->img_w, H = s->img_h;
  // A pixel (x, y) of upsample_masks' mask is set only when x >= x1 && x < x2 (floats, x an
  // integer), i.e. x in [ceil(x1), ceil(x2)), within the image; same for y.
  auto span = [](float a, float b, int lim, int& lo) {
    lo = (int)std::min<double>(std::max<double>(std::ceil((double)a), 0.0), lim);
    const int hi = (int)std::min<double>(std::max<double>(std::ceil((double)b), 0.0), lim);
    return std::max(hi - lo, 0);
  };
  std::vector<CropJob> jobs;
  jobs.reserve(n);
  long long off = 0;
  int done = 0;
  for (; done < n; ++done) {
    const float* b = &dets->boxes[done * 4];
    int x0 = 0, y0 = 0;
    const int w = span(b[0], b[2], W, x0), h = span(b[1], b[3], H, y0);
    const long long bytes = (long long)w * h;
    if ((size_t)(off + bytes) > cap) break;
    const int src = dets->src[done];
    if (src < 0 || src >= e.k) {
      set_err("dets->src out of range: pass this slot's own detections");
      return DFINE_SEG_ERR_ARG;
    }
    crops[done] = {x0, y0, bytes ? w : 0, bytes ? h : 0, (size_t)off};
    if (bytes) jobs.push_back({x0, y0, w, h, src, 0, off});
    off += bytes;
  }
  for (int i = done; i < n; ++i) crops[i] = {0, 0, 0, 0, (size_t)off};
  const DfineSegStatus st = guard([&]() -> DfineSegStatus {
    if (jobs.empty()) return DFINE_SEG_OK;
    if (!s->jobs) {
      CK(cudaMalloc(&s->jobs, kMaxDet * sizeof(CropJob)));
      CK(cudaEventCreateWithFlags(&s->jobs_free, cudaEventDisableTiming));
    }
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    CK(cudaStreamWaitEvent(stream, s->jobs_free, 0));  // a crop on another stream may still read them
    // pageable source: staged before this returns, so `jobs` may go right after
    CK(cudaMemcpyAsync(s->jobs, jobs.data(), jobs.size() * sizeof(CropJob),
                       cudaMemcpyHostToDevice, stream));
    crop_masks(s->jobs, (int)jobs.size(), off, s->ctx->masks, e.mask_h, e.mask_w, H, W, thresh,
               dst, stream);
    CK(cudaGetLastError());
    CK(cudaEventRecord(s->jobs_free, stream));
    return DFINE_SEG_OK;
  });
  return st == DFINE_SEG_OK ? done : st;
}

DfineSegStatus dfine_seg_resize_rgb(const DfineSegImage* img, uint8_t* dst, int w, int h, int pitch,
                             cudaStream_t stream) {
  const std::string bad = check_image(img);
  if (!bad.empty() || !img->on_device || !dst || w <= 0 || h <= 0 || pitch < 0 ||
      (pitch && pitch < w * 3)) {
    set_err(!bad.empty() ? bad
            : !img->on_device ? "dfine_seg_resize_rgb needs a device image (on_device = 1)"
                              : "bad output of dfine_seg_resize_rgb");
    return DFINE_SEG_ERR_ARG;
  }
  return guard([&]() -> DfineSegStatus {
    preprocess(to_src(*img), h, w, true, nullptr, dst, pitch ? pitch : w * 3, stream);
    CK(cudaGetLastError());
    return DFINE_SEG_OK;
  });
}

namespace {
size_t page_round(size_t bytes) {
  const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  return (bytes + page - 1) / page * page;
}
}  // namespace

DfineSegStatus dfine_seg_host_alloc(size_t bytes, void** host, void** dev) {
  if (!bytes || !host || !dev) return bad_arg(__func__);
  *host = *dev = nullptr;
  const size_t len = page_round(bytes);
  // Fresh anonymous pages: page-aligned (V4L2 USERPTR wants that), zeroed, populated now.
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
                 -1, 0);
  if (p == MAP_FAILED) {
    set_err(std::string("mmap: ") + strerror(errno));
    return DFINE_SEG_ERR_CUDA;
  }
  const DfineSegStatus st = dfine_seg_host_register(p, len, dev);
  if (st != DFINE_SEG_OK) {
    munmap(p, len);
    return st;
  }
  *host = p;
  return DFINE_SEG_OK;
}

void dfine_seg_host_free(void* host, size_t bytes) {
  if (!host) return;
  cudaHostUnregister(host);
  munmap(host, page_round(bytes));
}

DfineSegStatus dfine_seg_host_register(void* p, size_t bytes, void** dev) {
  if (!p || !bytes || !dev) return bad_arg(__func__);
  *dev = nullptr;
  // Integrated GPUs (Jetson): the GPU address differs from the CPU one, and pageable memory is
  // not GPU-visible, so the pages are registered. Orin is I/O coherent: the CPU side stays cached.
  cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterMapped);
  if (e != cudaSuccess) {
    set_err(std::string("cudaHostRegister: ") + cudaGetErrorString(e));
    return DFINE_SEG_ERR_CUDA;
  }
  e = cudaHostGetDevicePointer(dev, p, 0);
  if (e != cudaSuccess) {
    cudaHostUnregister(p);
    set_err(std::string("cudaHostGetDevicePointer: ") + cudaGetErrorString(e));
    return DFINE_SEG_ERR_CUDA;
  }
  return DFINE_SEG_OK;
}

void dfine_seg_host_unregister(void* p) {
  if (p) cudaHostUnregister(p);
}
