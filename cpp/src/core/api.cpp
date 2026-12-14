// C API over the engine + core kernels. A model is one deserialized engine shared read-only;
// a slot is one execution context (own CUDA graph, own buffers), which is what makes
// concurrency and pipelining the caller's choice rather than ours.
#include "dfine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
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

// Guards the C boundary: no exception may cross it, every failure leaves a readable message.
template <typename F>
DfineStatus guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    set_err(e.what());
    return DFINE_ERR_CUDA;
  }
}
}  // namespace

struct DfineModel {
  TrtEngine engine;
  DfineInfo info{};
  int device = 0;
  float conf = 0.5f, nms_iou = 0.7f;
  uint64_t class_mask = 0;  // 0 = every class
  explicit DfineModel(const std::string& p) : engine(p) {}
};

struct DfineSlot {
  const DfineModel* m = nullptr;
  cudaStream_t stream = nullptr;  // used for graph capture and by the blocking path
  cudaEvent_t done = nullptr;
  TrtContext* ctx = nullptr;
  Dets* dets = nullptr;       // device
  float* kpts = nullptr;      // device, kpts engines: [max_det, n_kpts, 4] in image pixels
  uint8_t* stage = nullptr;   // device staging for host input
  size_t stage_cap = 0;
  int img_w = 0, img_h = 0;   // last infer, for box/mask scaling
  // Last call was dfine_infer_tiled on a segment engine: the merged instances (boxes in tile
  // pixels, src = row of tmasks), their tile windows, and every tile's candidate masks.
  bool tiled = false;
  Dets* tdets = nullptr;
  int4* twin = nullptr;
  float* tmasks = nullptr;
  size_t tmasks_rows = 0;
  ~DfineSlot() {
    if (ctx) delete ctx;
    if (dets) cudaFree(dets);
    if (kpts) cudaFree(kpts);
    if (stage) cudaFree(stage);
    if (tdets) cudaFree(tdets);
    if (twin) cudaFree(twin);
    if (tmasks) cudaFree(tmasks);
    if (done) cudaEventDestroy(done);
    if (stream) cudaStreamDestroy(stream);
  }
};

const char* dfine_last_error(void) { return g_err.empty() ? "" : g_err.c_str(); }

DfineModel* dfine_open(const char* engine_path, int device) {
  if (!engine_path) {
    set_err("engine_path is NULL");
    return nullptr;
  }
  try {
    CK(cudaSetDevice(device));
    auto* m = new DfineModel(engine_path);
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
    m->info.num_kpts = e.n_kpts;
    m->info.task = e.sem_seg     ? DFINE_SEM_SEG
                   : e.has_masks ? DFINE_SEGMENT
                   : e.n_kpts    ? DFINE_KPTS
                                 : DFINE_DETECT;
    if (e.k > DFINE_MAX_DET) {
      delete m;
      set_err("engine top-K exceeds DFINE_MAX_DET");
      return nullptr;
    }
    return m;
  } catch (const std::exception& ex) {
    set_err(ex.what());
    return nullptr;
  }
}

void dfine_close(DfineModel* m) { delete m; }

const DfineInfo* dfine_info(const DfineModel* m) { return m ? &m->info : nullptr; }

void dfine_set_conf(DfineModel* m, float conf) {
  if (m) m->conf = conf;
}
void dfine_set_nms_iou(DfineModel* m, float iou) {
  if (m) m->nms_iou = iou;
}

DfineStatus dfine_set_classes(DfineModel* m, const int* ids, int n) {
  if (!m) return DFINE_ERR_ARG;
  uint64_t mask = 0;
  for (int i = 0; i < n && ids; ++i) {
    if (ids[i] < 0 || ids[i] >= 64) {
      set_err("class id out of range (0-63)");
      return DFINE_ERR_ARG;
    }
    mask |= 1ULL << ids[i];
  }
  m->class_mask = mask;
  return DFINE_OK;
}

DfineSlot* dfine_slot_create(const DfineModel* m) {
  if (!m) {
    set_err("model is NULL");
    return nullptr;
  }
  auto* s = new (std::nothrow) DfineSlot();
  if (!s) return nullptr;
  s->m = m;
  try {
    CK(cudaSetDevice(m->device));
    CK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming));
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

void dfine_slot_destroy(DfineSlot* s) { delete s; }

const DfineDets* dfine_dets(const DfineSlot* s) { return s ? s->dets : nullptr; }
const float* dfine_masks(const DfineSlot* s) { return s && s->ctx ? s->ctx->masks : nullptr; }
const int32_t* dfine_sem(const DfineSlot* s) { return s && s->ctx ? s->ctx->sem : nullptr; }
const float* dfine_kpts(const DfineSlot* s) { return s ? s->kpts : nullptr; }
cudaEvent_t dfine_event(const DfineSlot* s) { return s ? s->done : nullptr; }

DfineStatus dfine_infer_async(DfineModel* m, DfineSlot* s, const void* img, int w, int h,
                              int pitch, DfineFormat fmt, int on_device, cudaStream_t stream) {
  if (!m || !s || !img || w <= 0 || h <= 0) {
    set_err("bad argument to dfine_infer_async");
    return DFINE_ERR_ARG;
  }
  if (s->m != m) {
    set_err("slot belongs to a different model");
    return DFINE_ERR_ARG;
  }
  if (pitch <= 0) pitch = w * 3;
  s->tiled = false;
  return guard([&]() -> DfineStatus {
    const uint8_t* src = (const uint8_t*)img;
    int src_pitch = pitch;
    if (!on_device) {  // stage through device memory; pinned host makes this properly async
      size_t need = (size_t)w * h * 3;
      if (need > s->stage_cap) {
        if (s->stage) CK(cudaFree(s->stage));
        s->stage = nullptr;
        s->stage_cap = 0;
        CK(cudaMalloc(&s->stage, need));
        s->stage_cap = need;
      }
      CK(cudaMemcpy2DAsync(s->stage, (size_t)w * 3, img, (size_t)pitch, (size_t)w * 3, h,
                           cudaMemcpyHostToDevice, stream));
      src = s->stage;
      src_pitch = w * 3;
    }
    const TrtEngine& e = m->engine;
    preprocess_image(src, src_pitch, w, h, fmt == DFINE_BGR8, s->ctx->input, e.in_h, e.in_w,
                     stream);
    s->ctx->run(stream);
    if (!e.sem_seg)
      postprocess(s->ctx->labels, e.labels_i64, s->ctx->boxes, s->ctx->scores, e.k, m->conf,
                  m->class_mask, m->nms_iou, (float)w / e.in_w, (float)h / e.in_h, s->dets,
                  stream, s->ctx->kpts, e.n_kpts, s->kpts);
    s->img_w = w;
    s->img_h = h;
    CK(cudaEventRecord(s->done, stream));
    return DFINE_OK;
  });
}

DfineStatus dfine_infer(DfineModel* m, DfineSlot* s, const void* img, int w, int h, int pitch,
                        DfineFormat fmt, int on_device, DfineDets* dets) {
  DfineStatus st = dfine_infer_async(m, s, img, w, h, pitch, fmt, on_device, s ? s->stream : nullptr);
  if (st != DFINE_OK) return st;
  return guard([&]() -> DfineStatus {
    if (dets && m->engine.sem_seg) {
      set_err("sem_seg engines have no detections (use dfine_sem)");
      return DFINE_ERR_ARG;
    }
    if (dets) {
      CK(cudaMemcpyAsync(dets, s->dets, sizeof(Dets), cudaMemcpyDeviceToHost, s->stream));
    }
    CK(cudaStreamSynchronize(s->stream));
    return DFINE_OK;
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
void reserve_tile_masks(DfineSlot* s, size_t rows, size_t kept, size_t plane) {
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

int dfine_tile_grid(int w, int h, int tile_w, int tile_h, double overlap, int* xyxy, int cap) {
  if (w <= 0 || h <= 0 || tile_w <= 0 || tile_h <= 0 || !(overlap >= 0 && overlap < 1) ||
      cap < 0 || (cap > 0 && !xyxy)) {
    set_err("bad argument to dfine_tile_grid (sizes > 0, 0 <= overlap < 1)");
    return DFINE_ERR_ARG;
  }
  const TileAxis ax(w, tile_w, overlap), ay(h, tile_h, overlap);
  if ((long long)ax.n * ay.n > INT_MAX) {
    set_err("too many tiles");
    return DFINE_ERR_ARG;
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

DfineStatus dfine_infer_tiled(DfineModel* m, DfineSlot* const* slots, int n_slots,
                              const void* img, int w, int h, int pitch, DfineFormat fmt,
                              int on_device, int tile_w, int tile_h, double overlap,
                              DfineDets* dets, float* kpts, int32_t* sem) {
  if (!m || !slots || n_slots < 1 || !img || !std::all_of(slots, slots + n_slots, [](auto* p) {
        return p != nullptr;
      })) {
    set_err("bad argument to dfine_infer_tiled");
    return DFINE_ERR_ARG;
  }
  for (int i = 1; i < n_slots; ++i)
    if (std::find(slots, slots + i, slots[i]) != slots + i) {
      set_err("dfine_infer_tiled needs distinct slots");  // a slot's next tile overwrites its last
      return DFINE_ERR_ARG;
    }
  DfineSlot* s = slots[0];  // holds the merged result (dfine_upsample_masks reads it)
  const TrtEngine& e = m->engine;
  if (e.sem_seg ? (!sem || dets || kpts) : (!dets || sem)) {
    set_err(e.sem_seg ? "sem_seg engines take `sem` only (no dets / kpts)"
                      : "`dets` is required and `sem` is for sem_seg engines only");
    return DFINE_ERR_ARG;
  }
  if (kpts && !e.n_kpts) {
    set_err("engine has no keypoints (kpts engines only)");
    return DFINE_ERR_ARG;
  }
  const int n = dfine_tile_grid(w, h, tile_w, tile_h, overlap, nullptr, 0);
  if (n < 0) return (DfineStatus)n;
  const int ns = std::min(n_slots, n);
  if (pitch <= 0) pitch = w * 3;
  const TileAxis ax(w, tile_w, overlap), ay(h, tile_h, overlap);
  auto x0_of = [&](int t) { return ax.start(t % ax.n); };
  auto y0_of = [&](int t) { return ay.start(t / ax.n); };
  // A tile is a sub-rectangle of the frame: offset pointer, the frame's pitch.
  auto tile_px = [&](int t) {
    return (const uint8_t*)img + (size_t)y0_of(t) * pitch + (size_t)x0_of(t) * 3;
  };
  // Tile t runs on slot t % ns, on that slot's stream, so up to ns tiles are in flight. Whatever
  // reads a slot's outputs is queued (or done) before the slot's next tile overwrites them.
  auto launch = [&](int t) {
    DfineSlot* st = slots[t % ns];
    return dfine_infer_async(m, st, tile_px(t), ax.tile, ay.tile, pitch, fmt, on_device,
                             st->stream);
  };
  auto sync_all = [&]() {
    for (int k = 0; k < ns; ++k) CK(cudaStreamSynchronize(slots[k]->stream));
  };

  if (e.sem_seg)
    return guard([&]() -> DfineStatus {
      // No sync per tile: each map is pasted on its slot's stream before that slot's next tile;
      // tiles own disjoint parts of `sem`, so slots paste concurrently.
      for (int t = 0; t < n; ++t) {
        const int kx = t % ax.n, ky = t / ax.n;
        DfineSlot* st = slots[t % ns];
        DfineStatus r = launch(t);
        if (r != DFINE_OK) return r;
        paste_sem(st->ctx->sem, e.sem_h, e.sem_w, ay.tile, ax.tile, x0_of(t), y0_of(t),
                  ax.own(kx), ay.own(ky), ax.own(kx + 1), ay.own(ky + 1), sem, w, st->stream);
      }
      sync_all();
      return DFINE_OK;
    });

  const size_t plane = (size_t)e.mask_h * e.mask_w;  // segment engines
  return guard([&]() -> DfineStatus {
    struct Det {
      float box[4], tbox[4], score;  // box in frame pixels, tbox in its tile's
      int label, tile;
      bool cut;  // within 2 px of an inner edge of its tile: the object may go on beyond it
    };
    std::vector<Det> all;  // row i = row i of all_kp and of the staged masks (s->tmasks)
    const size_t kp_row = (size_t)e.n_kpts * 4;
    std::vector<float> all_kp;  // still in tile pixels
    DfineDets td;
    for (int t = 0; t < ns; ++t) {
      DfineStatus r = launch(t);
      if (r != DFINE_OK) return r;
    }
    for (int t = 0; t < n; ++t) {  // collect in tile order: the merge is the same for any ns
      const int x0 = x0_of(t), y0 = y0_of(t);
      DfineSlot* st = slots[t % ns];
      DfineStatus r = dfine_copy_dets(st, &td, st->stream);
      if (r == DFINE_OK && kpts && td.count) {
        all_kp.resize((all.size() + td.count) * kp_row);
        r = dfine_copy_kpts(st, &all_kp[all.size() * kp_row], td.count, st->stream);
      }
      if (r != DFINE_OK) return r;
      if (e.has_masks && td.count) {  // stage the masks before the slot's next tile
        if (all.size() + td.count > s->tmasks_rows) sync_all();  // in-flight gathers write there
        reserve_tile_masks(s, all.size() + td.count, all.size(), plane);
        gather_masks(st->dets, st->ctx->masks, (int)plane, td.count,
                     s->tmasks + all.size() * plane, st->stream);
      }
      if (t + ns < n && (r = launch(t + ns)) != DFINE_OK) return r;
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
    if ((int)keep.size() > DFINE_MAX_DET) {  // over the cap: drop the lowest scores, not cut ones
      std::vector<int> rank(keep.size());
      std::iota(rank.begin(), rank.end(), 0);
      std::stable_sort(rank.begin(), rank.end(),
                       [&](int a, int b) { return all[keep[a]].score > all[keep[b]].score; });
      std::vector<char> top(keep.size(), 0);
      for (int r = 0; r < DFINE_MAX_DET; ++r) top[rank[r]] = 1;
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

    if (e.has_masks) {  // what dfine_upsample_masks needs: boxes in tile pixels, staged rows
      DfineDets md{};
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
    return DFINE_OK;
  });
}

DfineStatus dfine_copy_dets(const DfineSlot* s, DfineDets* dst, cudaStream_t stream) {
  if (!s || !dst) return DFINE_ERR_ARG;
  if (s->m->engine.sem_seg) {
    set_err("sem_seg engines have no detections (use dfine_sem)");
    return DFINE_ERR_ARG;
  }
  return guard([&]() -> DfineStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    CK(cudaMemcpyAsync(dst, s->dets, sizeof(Dets), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return DFINE_OK;
  });
}

DfineStatus dfine_copy_kpts(const DfineSlot* s, float* dst, int n, cudaStream_t stream) {
  if (!s || !dst || n < 0) return DFINE_ERR_ARG;
  if (!s->kpts) {
    set_err("engine has no keypoints (kpts engines only)");
    return DFINE_ERR_ARG;
  }
  if (n > s->m->engine.k) {
    set_err("n exceeds the engine top-K");
    return DFINE_ERR_ARG;
  }
  return guard([&]() -> DfineStatus {
    CK(cudaStreamWaitEvent(stream, s->done, 0));
    CK(cudaMemcpyAsync(dst, s->kpts, (size_t)n * s->m->engine.n_kpts * 4 * sizeof(float),
                       cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return DFINE_OK;
  });
}

DfineStatus dfine_upsample_masks(const DfineModel* m, const DfineSlot* s, uint8_t* dst, int cap,
                                 int h, int w, float thresh, cudaStream_t stream) {
  if (!m || !s || !dst || cap <= 0 || h <= 0 || w <= 0) return DFINE_ERR_ARG;
  if (!m->engine.has_masks) {
    set_err("engine has no masks (segment engines only)");
    return DFINE_ERR_ARG;
  }
  if (s->img_w <= 0) {
    set_err("no inference has run on this slot yet");
    return DFINE_ERR_ARG;
  }
  return guard([&]() -> DfineStatus {
    if (s->tiled) {  // instances sit in their tile windows: frame grid only
      if (w != s->img_w || h != s->img_h) {
        set_err("after dfine_infer_tiled, masks come at the frame size only");
        return DFINE_ERR_ARG;
      }
      upsample_masks(s->tdets, s->tmasks, m->engine.mask_h, m->engine.mask_w, cap, h, w, 1.f, 1.f,
                     thresh, dst, stream, s->twin);
      return DFINE_OK;
    }
    // Boxes are in image space; scale them into the (w, h) mask grid the caller asked for.
    upsample_masks(s->dets, s->ctx->masks, m->engine.mask_h, m->engine.mask_w, cap, h, w,
                   (float)w / s->img_w, (float)h / s->img_h, thresh, dst, stream);
    return DFINE_OK;
  });
}
