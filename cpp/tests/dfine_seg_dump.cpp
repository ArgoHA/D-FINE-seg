// Parity dump tool: runs an engine over raw frames through the public C API and writes every
// result as .npy, for cpp/tests/parity.py to compare against the Python wrappers (or against
// another build's dump).
//
//   dfine_seg_dump ENGINE OUT_DIR MANIFEST [--conf 0.05] [--nms-iou F] [--mask-thresh 0.5]
//              [--fmt rgb|bgr] [--device-input] [--no-masks] [--limit N]
//              [--resize float|u8] [--dump-input] [--masks dense|crop] [--crop-cap BYTES]
//              [--classes 0,2]
//
// MANIFEST is the text file parity.py writes: one "name w h file" line per frame, where `file`
// (relative to the manifest's folder) holds h * w * 3 bytes of RGB, HWC. --fmt bgr swaps the
// channels on the host and feeds the core BGR, to exercise its swap path. --classes sets
// dfine_seg_set_classes (Python's labels_to_use).
//
// Per frame `name`, in OUT_DIR:
//   name.boxes.npy  f4 [N, 4]   xyxy, image pixels      (detect / segment / kpts)
//   name.labels.npy i4 [N]
//   name.scores.npy f4 [N]
//   name.kpts.npy   f4 [N, K, 4]                         (kpts)
//   name.mask_nruns.npy i8 [N], name.mask_runs.npy u4 [R] (segment) masks at the image size,
//       row-major run lengths, each mask's runs alternating 0/1 starting with a (maybe empty)
//       run of zeros; mask i owns runs [sum(nruns[:i]), sum(nruns[:i+1]))
//   name.sem.npy    i4 [sem_h, sem_w]                    (sem_seg, the engine grid)
//   name.input.npy  f4 [C, in_h, in_w]                   (--dump-input: the engine input)
// plus OUT_DIR/info.json (engine info, options, mask sanity counters).
//
// --masks crop (new API): the dumped masks are dfine_seg_crop_masks' crops pasted into zeroed
// frames; every frame also runs dfine_seg_upsample_masks and info.json counts the pixels where the
// two differ (crop_vs_dense_px, must be 0), crops outside the image, bytes written past the
// packed crops (guard_px) and border statistics. --crop-cap packs into fewer bytes than
// needed, to test the "did not fit" path (those masks are dumped empty). --crop-edges repeats
// the check per frame with synthetic boxes crossing / touching / missing the image (see
// crop_edges); it does not change the dump.
//
// Everything that touches dfine_seg.h is in the "API adapter" blocks below: open_engine,
// infer_frame, close_engine. build_dump.sh compiles the old one (main's API, -DDFINE_SEG_OLD_API)
// when the tree has no dfine_seg.h.
#ifdef DFINE_SEG_OLD_API
// main's API, from before the rename to dfine_seg: the names this file uses map onto it.
#include <dfine.h>
#define DFINE_SEG_BGR8 DFINE_BGR8
#define DFINE_SEG_KPTS DFINE_KPTS
#define DFINE_SEG_OK DFINE_OK
#define DFINE_SEG_RGB8 DFINE_RGB8
#define DFINE_SEG_SEGMENT DFINE_SEGMENT
#define DFINE_SEG_SEM_SEG DFINE_SEM_SEG
#define DfineSegDets DfineDets
#define DfineSegFormat DfineFormat
#define DfineSegInfo DfineInfo
#define DfineSegModel DfineModel
#define DfineSegSlot DfineSlot
#define dfine_seg_close dfine_close
#define dfine_seg_copy_kpts dfine_copy_kpts
#define dfine_seg_dets dfine_dets
#define dfine_seg_infer dfine_infer
#define dfine_seg_info dfine_info
#define dfine_seg_last_error dfine_last_error
#define dfine_seg_open dfine_open
#define dfine_seg_sem dfine_sem
#define dfine_seg_set_classes dfine_set_classes
#define dfine_seg_set_conf dfine_set_conf
#define dfine_seg_set_nms_iou dfine_set_nms_iou
#define dfine_seg_slot_create dfine_slot_create
#define dfine_seg_slot_destroy dfine_slot_destroy
#define dfine_seg_upsample_masks dfine_upsample_masks
#else
#include <dfine_seg.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Opts {
  float conf = 0.05f;
  float nms_iou = -1.f;  // < 0: leave the core's default
  float mask_thresh = 0.5f;
  bool bgr = false;
  bool device_input = false;
  bool masks = true;
  int limit = -1;
  bool resize_u8 = false;  // the core's default is U8; float is main's behaviour
  bool dump_input = false;
  bool crop = false;   // --masks crop
  size_t crop_cap = 0;  // 0: enough for every mask
  bool crop_edges = false;
  std::vector<int> classes;  // empty: all
};

struct Frame {
  std::string name;
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // as fed to the core: RGB, or BGR with --fmt bgr
};

struct EngineInfo {
  std::string task;  // detect | segment | sem_seg | kpts
  int in_w = 0, in_h = 0, in_c = 3, max_det = 0, num_kpts = 0;
  int mask_h = 0, mask_w = 0, sem_h = 0, sem_w = 0;
};

// --masks crop checks, summed over the run.
struct CropStats {
  long long masks = 0;          // masks dfine_seg_crop_masks wrote
  long long unwritten = 0;      // masks that did not fit the cap (w = h = 0 expected)
  long long bad_unwritten = 0;  // ... that still reported a non-empty crop
  long long empty = 0;          // written masks with a zero-area crop
  long long diff_px = 0;        // pasted crop != dfine_seg_upsample_masks
  long long outside = 0;        // crops reaching outside the image
  long long guard_px = 0;       // bytes changed after the packed crops
  long long nonbinary = 0;      // crop bytes other than 0 / 1
  long long crop_bytes = 0, dense_bytes = 0;
  long long box_cross = 0;  // boxes with a corner outside the image
  long long crop_touch = 0;  // crops touching an image border
};

// One frame's results on the host, independent of the API that produced them.
struct FrameOut {
  int count = 0;
  std::vector<float> boxes;     // [count, 4]
  std::vector<int32_t> labels;  // [count]
  std::vector<float> scores;    // [count]
  std::vector<float> kpts;      // [count, num_kpts, 4]
  std::vector<uint8_t> masks;   // [count, h, w], image size
  std::vector<int32_t> sem;     // [sem_h, sem_w]
  std::vector<float> input;     // [in_c, in_h, in_w] with --dump-input
};

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void dev_reserve(uint8_t** p, size_t* cap, size_t need) {
  if (need <= *cap) return;
  if (*p) check_cuda(cudaFree(*p), "cudaFree");
  *p = nullptr;
  *cap = 0;
  check_cuda(cudaMalloc(p, need), "cudaMalloc");
  *cap = need;
}

struct Engine {
  DfineSegModel* m = nullptr;
  DfineSegSlot* s = nullptr;
  EngineInfo info;
  uint8_t* dmask = nullptr;  // device: [count, h, w] upsampled masks
  size_t dmask_cap = 0;
  uint8_t* dcrop = nullptr;  // device: packed crops + guard
  size_t dcrop_cap = 0;
  uint8_t* dimg = nullptr;  // device copy of the frame for --device-input
  size_t dimg_cap = 0;
  CropStats crop, edge;  // --masks crop, --crop-edges
};

void fill_info(const DfineSegInfo* i, EngineInfo& o) {
  o.task = i->task == DFINE_SEG_SEM_SEG   ? "sem_seg"
           : i->task == DFINE_SEG_SEGMENT ? "segment"
           : i->task == DFINE_SEG_KPTS    ? "kpts"
                                      : "detect";
  o.in_w = i->in_w;
  o.in_h = i->in_h;
  o.in_c = i->in_c;
  o.max_det = i->max_det;
  o.num_kpts = i->num_kpts;
  o.mask_h = i->mask_h;
  o.mask_w = i->mask_w;
  o.sem_h = i->sem_h;
  o.sem_w = i->sem_w;
}

void copy_dets(const DfineSegDets& d, FrameOut& out) {
  const int n = out.count = d.count;
  out.boxes.assign(d.boxes, d.boxes + 4 * n);
  out.labels.assign(d.labels, d.labels + n);
  out.scores.assign(d.scores, d.scores + n);
}

void close_engine(Engine& e) {
  if (e.dmask) cudaFree(e.dmask);
  if (e.dcrop) cudaFree(e.dcrop);
  if (e.dimg) cudaFree(e.dimg);
  if (e.s) dfine_seg_slot_destroy(e.s);
  if (e.m) dfine_seg_close(e.m);
  e = Engine{};
}

[[noreturn]] void api_fail(const char* what) {
  throw std::runtime_error(std::string(what) + ": " + dfine_seg_last_error());
}

void set_classes(Engine& e, const Opts& o) {
  if (!o.classes.empty() &&
      dfine_seg_set_classes(e.m, o.classes.data(), int(o.classes.size())) != DFINE_SEG_OK)
    api_fail("dfine_seg_set_classes");
}

#ifdef DFINE_SEG_OLD_API
// =============================== API adapter: main's API ===================================
void open_engine(const std::string& path, const Opts& o, Engine& e) {
  if (o.resize_u8 || o.dump_input || o.crop || o.crop_edges)
    throw std::runtime_error("--resize u8, --dump-input, --masks crop, --crop-edges: new API");
  e.m = dfine_seg_open(path.c_str(), 0);
  if (!e.m) api_fail("dfine_seg_open");
  fill_info(dfine_seg_info(e.m), e.info);
  dfine_seg_set_conf(e.m, o.conf);
  if (o.nms_iou >= 0) dfine_seg_set_nms_iou(e.m, o.nms_iou);
  set_classes(e, o);
  e.s = dfine_seg_slot_create(e.m);
  if (!e.s) api_fail("dfine_seg_slot_create");
}

// The whole inference call for one frame: infer, then bring every result to the host.
void infer_frame(Engine& e, const Frame& f, const Opts& o, FrameOut& out) {
  const void* img = f.px.data();
  if (o.device_input) {
    dev_reserve(&e.dimg, &e.dimg_cap, f.px.size());
    check_cuda(cudaMemcpy(e.dimg, f.px.data(), f.px.size(), cudaMemcpyHostToDevice), "H2D frame");
    // main's dfine_seg_infer runs on the slot's non-blocking stream without waiting for the legacy
    // stream, and a pageable cudaMemcpy may return before its DMA lands: sync, or the core
    // reads a stale frame.
    check_cuda(cudaDeviceSynchronize(), "sync H2D frame");
    img = e.dimg;
  }
  const DfineSegFormat fmt = o.bgr ? DFINE_SEG_BGR8 : DFINE_SEG_RGB8;
  const bool sem = e.info.task == "sem_seg";
  DfineSegDets d;
  if (dfine_seg_infer(e.m, e.s, img, f.w, f.h, 0, fmt, o.device_input ? 1 : 0, sem ? nullptr : &d))
    api_fail("dfine_seg_infer");

  out = FrameOut{};
  if (sem) {
    out.sem.resize((size_t)e.info.sem_h * e.info.sem_w);
    check_cuda(cudaMemcpy(out.sem.data(), dfine_seg_sem(e.s), out.sem.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "D2H sem");
    return;
  }
  copy_dets(d, out);
  const int n = d.count;
  if (e.info.task == "kpts") {
    out.kpts.resize((size_t)n * e.info.num_kpts * 4);
    if (n && dfine_seg_copy_kpts(e.s, out.kpts.data(), n, 0) != DFINE_SEG_OK) api_fail("dfine_seg_copy_kpts");
  }
  if (e.info.task == "segment" && o.masks && n) {
    const size_t plane = (size_t)f.h * f.w;
    dev_reserve(&e.dmask, &e.dmask_cap, (size_t)n * plane);
    if (dfine_seg_upsample_masks(e.m, e.s, e.dmask, n, f.h, f.w, o.mask_thresh, 0) != DFINE_SEG_OK)
      api_fail("dfine_seg_upsample_masks");
    out.masks.resize((size_t)n * plane);
    check_cuda(cudaMemcpy(out.masks.data(), e.dmask, out.masks.size(), cudaMemcpyDeviceToHost),
               "D2H masks");  // legacy default stream: ordered after the upsample on stream 0
  }
}
// ============================= end API adapter: main's API =================================
#else
// ================================ API adapter: new API =====================================
void open_engine(const std::string& path, const Opts& o, Engine& e) {
  e.m = dfine_seg_open(path.c_str(), 0);
  if (!e.m) api_fail("dfine_seg_open");
  fill_info(dfine_seg_info(e.m), e.info);
  dfine_seg_set_conf(e.m, o.conf);
  if (o.nms_iou >= 0) dfine_seg_set_nms_iou(e.m, o.nms_iou);
  if (dfine_seg_set_resize(e.m, o.resize_u8 ? DFINE_SEG_RESIZE_U8 : DFINE_SEG_RESIZE_FLOAT) != DFINE_SEG_OK)
    api_fail("dfine_seg_set_resize");
  set_classes(e, o);
  e.s = dfine_seg_slot_create(e.m);
  if (!e.s) api_fail("dfine_seg_slot_create");
}

// dfine_seg_upsample_masks of the slot's first n detections at the frame size, to the host.
std::vector<uint8_t> dense_masks(Engine& e, const Frame& f, const Opts& o, int n) {
  const size_t plane = (size_t)f.h * f.w;
  dev_reserve(&e.dmask, &e.dmask_cap, (size_t)n * plane);
  if (dfine_seg_upsample_masks(e.m, e.s, e.dmask, n, f.h, f.w, o.mask_thresh, 0) != DFINE_SEG_OK)
    api_fail("dfine_seg_upsample_masks");
  std::vector<uint8_t> out((size_t)n * plane);
  check_cuda(cudaMemcpy(out.data(), e.dmask, out.size(), cudaMemcpyDeviceToHost),
             "D2H masks");  // legacy default stream: ordered after the upsample on stream 0
  return out;
}

// dfine_seg_crop_masks for `d` (this slot's detections on the host), pasted into zeroed frames and
// checked against `dense`, the same detections' dfine_seg_upsample_masks. Returns the pasted masks.
std::vector<uint8_t> crop_paste_check(Engine& e, const Frame& f, const Opts& o,
                                      const DfineSegDets& d, const std::vector<uint8_t>& dense,
                                      size_t cap_bytes, CropStats& st) {
  const int n = d.count, W = f.w, H = f.h;
  const size_t plane = (size_t)W * H;
  // a bound on the packed bytes: per box the pixel span [floor(x1), ceil(x2)] within the image
  size_t need = 0;
  for (int i = 0; i < n; ++i) {
    const float* b = &d.boxes[i * 4];
    auto len = [](float a, float c, int lim) {
      const double lo = std::max(0.0, std::floor((double)a));
      const double hi = std::min((double)lim, std::ceil((double)c));
      return hi > lo ? (size_t)(hi - lo) + 1 : (size_t)0;
    };
    need += len(b[0], b[2], W) * len(b[1], b[3], H);
    st.box_cross += b[0] < 0 || b[1] < 0 || b[2] > W || b[3] > H;
  }
  const size_t cap = cap_bytes ? cap_bytes : need, guard = 4096;
  dev_reserve(&e.dcrop, &e.dcrop_cap, cap + guard);
  check_cuda(cudaMemset(e.dcrop, 0xAB, cap + guard), "memset crops");
  std::vector<DfineSegMaskCrop> crops(n);
  const int written =
      dfine_seg_crop_masks(e.m, e.s, &d, n, o.mask_thresh, e.dcrop, cap, crops.data(), 0);
  if (written < 0) api_fail("dfine_seg_crop_masks");
  std::vector<uint8_t> packed(cap + guard);
  check_cuda(cudaMemcpy(packed.data(), e.dcrop, packed.size(), cudaMemcpyDeviceToHost),
             "D2H crops");  // legacy default stream: ordered after the crop on stream 0
  if (!cap_bytes && written != n)
    throw std::runtime_error("dfine_seg_crop_masks wrote " + std::to_string(written) + " of " +
                             std::to_string(n) + " masks with a cap of " + std::to_string(cap));
  std::vector<uint8_t> pasted((size_t)n * plane, 0);
  size_t end = 0;  // end of the packed crops
  for (int i = 0; i < n; ++i) {
    const DfineSegMaskCrop& c = crops[i];
    if (i >= written) {
      ++st.unwritten;
      st.bad_unwritten += c.w != 0 || c.h != 0;
      continue;
    }
    ++st.masks;
    if (c.x < 0 || c.y < 0 || c.w < 0 || c.h < 0 || c.x + c.w > W || c.y + c.h > H) {
      ++st.outside;
      continue;
    }
    if (!c.w || !c.h) {
      ++st.empty;
      continue;
    }
    st.crop_touch += c.x == 0 || c.y == 0 || c.x + c.w == W || c.y + c.h == H;
    st.crop_bytes += (long long)c.w * c.h;
    end = std::max(end, c.offset + (size_t)c.w * c.h);
    for (int r = 0; r < c.h; ++r) {
      const uint8_t* src = &packed[c.offset + (size_t)r * c.w];
      for (int x = 0; x < c.w; ++x) st.nonbinary += src[x] > 1;
      std::memcpy(&pasted[i * plane + (size_t)(c.y + r) * W + c.x], src, c.w);
    }
  }
  for (size_t k = end; k < packed.size(); ++k) st.guard_px += packed[k] != 0xAB;
  for (int i = 0; i < written; ++i) {
    st.dense_bytes += plane;
    const uint8_t *a = &pasted[i * plane], *b = &dense[i * plane];
    for (size_t k = 0; k < plane; ++k) st.diff_px += (a[k] != 0) != (b[k] != 0);
  }
  return pasted;
}

// --crop-edges: the frame's masks again under synthetic boxes that cross, touch or miss the
// image, or have no area (exported engines clamp boxes to the image, so real ones never
// cross). They are written into the slot's device detections, so dfine_seg_upsample_masks sees
// the same boxes as dfine_seg_crop_masks: test-only, the API hands that pointer out const.
void crop_edges(Engine& e, const Frame& f, const Opts& o, const DfineSegDets& d) {
  DfineSegDets t = d;
  const float W = (float)f.w, H = (float)f.h;
  for (int i = 0; i < t.count; ++i) {
    float* b = &t.boxes[i * 4];
    switch (i % 7) {
      case 0: b[0] = -13.4f; b[1] = -0.6f; b[2] = W + 7.6f; b[3] = H + 0.4f; break;  // all four
      case 1: b[0] = -2.f; b[1] = -1.f; break;                       // integer, left / top
      case 2: b[2] = W + 0.5f; b[3] = H; break;                      // right; touches bottom
      case 3:                                                        // integer edges inside
        b[0] = std::floor(b[0]); b[1] = std::floor(b[1]);
        b[2] = std::ceil(b[2]); b[3] = std::ceil(b[3]);
        break;
      case 4: b[0] = W + 3.f; b[2] = W + 30.f; break;                // right of the image
      case 5: b[1] = -40.f; b[3] = -0.25f; break;                    // above the image
      case 6: b[2] = b[0]; break;                                    // zero width
    }
  }
  check_cuda(cudaMemcpy(const_cast<DfineSegDets*>(dfine_seg_dets(e.s)), &t, sizeof(t),
                        cudaMemcpyHostToDevice),
             "H2D synthetic dets");
  const std::vector<uint8_t> dense = dense_masks(e, f, o, t.count);
  crop_paste_check(e, f, o, t, dense, 0, e.edge);
}

// The whole inference call for one frame: infer, then bring every result to the host.
void infer_frame(Engine& e, const Frame& f, const Opts& o, FrameOut& out) {
  DfineSegImage img{};
  img.data = f.px.data();
  img.w = f.w;
  img.h = f.h;
  img.fmt = o.bgr ? DFINE_SEG_BGR8 : DFINE_SEG_RGB8;
  if (o.device_input) {  // no sync: the blocking dfine_seg_infer waits for the legacy stream
    dev_reserve(&e.dimg, &e.dimg_cap, f.px.size());
    check_cuda(cudaMemcpy(e.dimg, f.px.data(), f.px.size(), cudaMemcpyHostToDevice), "H2D frame");
    img.data = e.dimg;
    img.on_device = 1;
  }
  const bool sem = e.info.task == "sem_seg";
  DfineSegDets d;
  if (dfine_seg_infer(e.m, e.s, &img, sem ? nullptr : &d) != DFINE_SEG_OK) api_fail("dfine_seg_infer");

  out = FrameOut{};
  if (o.dump_input) {
    out.input.resize((size_t)e.info.in_c * e.info.in_h * e.info.in_w);
    check_cuda(cudaMemcpy(out.input.data(), dfine_seg_input(e.s), out.input.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "D2H input");
  }
  if (sem) {
    out.sem.resize((size_t)e.info.sem_h * e.info.sem_w);
    check_cuda(cudaMemcpy(out.sem.data(), dfine_seg_sem(e.s), out.sem.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "D2H sem");
    return;
  }
  copy_dets(d, out);
  const int n = d.count;
  if (e.info.task == "kpts") {
    out.kpts.resize((size_t)n * e.info.num_kpts * 4);
    if (n && dfine_seg_copy_kpts(e.s, out.kpts.data(), n, 0) != DFINE_SEG_OK) api_fail("dfine_seg_copy_kpts");
  }
  if (e.info.task == "segment" && o.masks && n) {
    out.masks = dense_masks(e, f, o, n);
    if (o.crop) out.masks = crop_paste_check(e, f, o, d, out.masks, o.crop_cap, e.crop);
    if (o.crop_edges) crop_edges(e, f, o, d);  // last: it overwrites the slot's detections
  }
}
// ============================== end API adapter: new API ===================================
#endif

// Minimal .npy (format 1.0) writer.
void write_npy(const std::string& path, const char* descr, const std::vector<size_t>& shape,
               const void* data, size_t nbytes) {
  std::ostringstream sh;
  sh << "(";
  for (size_t i = 0; i < shape.size(); ++i) sh << (i ? ", " : "") << shape[i];
  sh << (shape.size() == 1 ? ",)" : ")");
  std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " +
                    sh.str() + ", }";
  const size_t pre = 10;  // magic(6) + version(2) + header_len(2)
  hdr.append(64 - (pre + hdr.size() + 1) % 64, ' ');
  hdr.push_back('\n');
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  f.write(magic, 8);
  const uint16_t hl = (uint16_t)hdr.size();
  f.write((const char*)&hl, 2);  // little-endian host (x86 / aarch64)
  f.write(hdr.data(), hdr.size());
  f.write((const char*)data, nbytes);
  if (!f) throw std::runtime_error("short write " + path);
}

// Run lengths of one mask: alternating 0/1 runs starting with zeros; nonzero counts as 1.
void rle(const uint8_t* m, size_t n, std::vector<uint32_t>& runs, size_t& nonbinary) {
  uint8_t cur = 0;
  uint32_t run = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint8_t v = m[i] != 0;
    nonbinary += m[i] > 1;
    if (v != cur) {
      runs.push_back(run);
      run = 0;
      cur = v;
    }
    ++run;
  }
  runs.push_back(run);
}

std::vector<Frame> read_manifest(const std::string& path, const Opts& o) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  const size_t slash = path.find_last_of('/');
  const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
  std::vector<Frame> frames;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (o.limit >= 0 && (int)frames.size() >= o.limit) break;
    std::istringstream ls(line);
    Frame fr;
    std::string file;
    if (!(ls >> fr.name >> fr.w >> fr.h >> file)) throw std::runtime_error("bad line: " + line);
    if (file[0] != '/') file = dir + "/" + file;
    std::ifstream px(file, std::ios::binary);
    fr.px.resize((size_t)fr.w * fr.h * 3);
    px.read((char*)fr.px.data(), fr.px.size());
    if (!px || px.peek() != EOF)
      throw std::runtime_error(file + ": expected " + std::to_string(fr.px.size()) + " bytes");
    if (o.bgr)
      for (size_t i = 0; i < fr.px.size(); i += 3) std::swap(fr.px[i], fr.px[i + 2]);
    frames.push_back(std::move(fr));
  }
  return frames;
}

void dump_frame(const std::string& dir, const Frame& f, const EngineInfo& info, const FrameOut& r,
                size_t& nonbinary, long long& n_dets) {
  const std::string p = dir + "/" + f.name;
  if (!r.input.empty())
    write_npy(p + ".input.npy", "<f4", {(size_t)info.in_c, (size_t)info.in_h, (size_t)info.in_w},
              r.input.data(), r.input.size() * 4);
  if (info.task == "sem_seg") {
    write_npy(p + ".sem.npy", "<i4", {(size_t)info.sem_h, (size_t)info.sem_w}, r.sem.data(),
              r.sem.size() * 4);
    return;
  }
  const size_t n = r.count;
  n_dets += n;
  write_npy(p + ".boxes.npy", "<f4", {n, 4}, r.boxes.data(), n * 16);
  write_npy(p + ".labels.npy", "<i4", {n}, r.labels.data(), n * 4);
  write_npy(p + ".scores.npy", "<f4", {n}, r.scores.data(), n * 4);
  if (info.task == "kpts")
    write_npy(p + ".kpts.npy", "<f4", {n, (size_t)info.num_kpts, 4}, r.kpts.data(),
              r.kpts.size() * 4);
  if (info.task == "segment" && (r.masks.size() || !n)) {
    const size_t plane = (size_t)f.w * f.h;
    std::vector<int64_t> nruns(n);
    std::vector<uint32_t> runs;
    for (size_t i = 0; i < n; ++i) {
      const size_t before = runs.size();
      rle(&r.masks[i * plane], plane, runs, nonbinary);
      nruns[i] = (int64_t)(runs.size() - before);
    }
    write_npy(p + ".mask_nruns.npy", "<i8", {n}, nruns.data(), n * 8);
    write_npy(p + ".mask_runs.npy", "<u4", {runs.size()}, runs.data(), runs.size() * 4);
  }
}

int usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s ENGINE OUT_DIR MANIFEST [--conf 0.05] [--nms-iou F] "
               "[--mask-thresh 0.5] [--fmt rgb|bgr] [--device-input] [--no-masks] [--limit N] "
               "[--resize float|u8] [--dump-input] [--masks dense|crop] [--crop-cap BYTES] "
               "[--crop-edges] [--classes 0,2]\n",
               argv0);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return usage(argv[0]);
  const std::string engine_path = argv[1], out_dir = argv[2], manifest = argv[3];
  Opts o;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    try {
      if (a == "--conf") o.conf = std::stof(next());
      else if (a == "--nms-iou") o.nms_iou = std::stof(next());
      else if (a == "--mask-thresh") o.mask_thresh = std::stof(next());
      else if (a == "--fmt") {
        const std::string v = next();
        if (v != "rgb" && v != "bgr") return usage(argv[0]);
        o.bgr = v == "bgr";
      } else if (a == "--device-input") o.device_input = true;
      else if (a == "--no-masks") o.masks = false;
      else if (a == "--limit") o.limit = std::stoi(next());
      else if (a == "--resize") {
        const std::string v = next();
        if (v != "float" && v != "u8") return usage(argv[0]);
        o.resize_u8 = v == "u8";
      } else if (a == "--dump-input") o.dump_input = true;
      else if (a == "--masks") {
        const std::string v = next();
        if (v != "dense" && v != "crop") return usage(argv[0]);
        o.crop = v == "crop";
      } else if (a == "--crop-cap") o.crop_cap = std::stoull(next());
      else if (a == "--crop-edges") o.crop_edges = true;
      else if (a == "--classes") {
        std::stringstream ss(next());
        for (std::string id; std::getline(ss, id, ',');) o.classes.push_back(std::stoi(id));
      }
      else return usage(argv[0]);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s: %s\n", a.c_str(), e.what());
      return usage(argv[0]);
    }
  }
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::fprintf(stderr, "cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
    return 1;
  }

  Engine e;
  try {
    const std::vector<Frame> frames = read_manifest(manifest, o);
    open_engine(engine_path, o, e);
    size_t nonbinary = 0;
    long long n_dets = 0;
    FrameOut r;
    for (const Frame& f : frames) {
      infer_frame(e, f, o, r);
      dump_frame(out_dir, f, e.info, r, nonbinary, n_dets);
    }
    const EngineInfo& i = e.info;
    auto crop_json = [](const CropStats& c, size_t cap) {
      std::ostringstream js;
      js << "{\"cap\": " << cap << ", \"masks\": " << c.masks << ", \"unwritten\": " << c.unwritten
         << ", \"bad_unwritten\": " << c.bad_unwritten << ", \"empty\": " << c.empty
         << ", \"crop_vs_dense_px\": " << c.diff_px << ", \"outside\": " << c.outside
         << ", \"guard_px\": " << c.guard_px << ", \"nonbinary\": " << c.nonbinary
         << ", \"crop_bytes\": " << c.crop_bytes << ", \"dense_bytes\": " << c.dense_bytes
         << ", \"box_cross\": " << c.box_cross << ", \"crop_touch\": " << c.crop_touch << "}";
      return js.str();
    };
    std::ofstream js(out_dir + "/info.json");
    js << "{\n  \"source\": \"dfine_seg_dump\",\n  \"engine\": \"" << engine_path << "\",\n"
#ifdef DFINE_SEG_OLD_API
       << "  \"api\": \"old\",\n"
#else
       << "  \"api\": \"new\",\n"
#endif
       << "  \"task\": \"" << i.task << "\",\n  \"in_w\": " << i.in_w << ", \"in_h\": " << i.in_h
       << ", \"in_c\": " << i.in_c << ", \"max_det\": " << i.max_det
       << ", \"num_kpts\": " << i.num_kpts << ",\n  \"mask_h\": " << i.mask_h
       << ", \"mask_w\": " << i.mask_w << ", \"sem_h\": " << i.sem_h << ", \"sem_w\": " << i.sem_w
       << ",\n  \"conf\": " << o.conf << ", \"nms_iou\": " << o.nms_iou
       << ", \"mask_thresh\": " << o.mask_thresh << ", \"fmt\": \"" << (o.bgr ? "bgr" : "rgb")
       << "\", \"device_input\": " << (o.device_input ? "true" : "false") << ", \"resize\": \""
       << (o.resize_u8 ? "u8" : "float") << "\", \"masks\": \""
       << (!o.masks ? "none" : o.crop ? "crop" : "dense") << "\", \"classes\": [";
    for (size_t k = 0; k < o.classes.size(); ++k) js << (k ? ", " : "") << o.classes[k];
    js << "],\n  \"frames\": " << frames.size()
       << ", \"dets\": " << n_dets << ", \"mask_nonbinary_px\": " << nonbinary;
    if (o.crop) js << ",\n  \"crop\": " << crop_json(e.crop, o.crop_cap);
    if (o.crop_edges) js << ",\n  \"crop_edges\": " << crop_json(e.edge, 0);
    js << "\n}\n";
    std::printf("%s: %s, %zu frames, %lld detections -> %s\n", engine_path.c_str(),
                i.task.c_str(), frames.size(), n_dets, out_dir.c_str());
    if (nonbinary)
      std::fprintf(stderr, "warning: %zu mask pixels were neither 0 nor 1\n", nonbinary);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    close_engine(e);
    return 1;
  }
  close_engine(e);
  return 0;
}
