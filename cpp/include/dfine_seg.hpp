// Header-only C++ wrapper over dfine_seg.h: ownership (RAII) and DfineSegStatus -> exceptions, nothing
// else. Every call maps to one C call of the same name; see dfine_seg.h for what they do.
//
//   dfine_seg::Model model("model.engine");
//   dfine_seg::Slot slot(model);                       // the model must outlive its slots
//   DfineSegDets dets = slot.infer(dfine_seg::image(rgb, w, h, DFINE_SEG_RGB8));
#pragma once
#include <dfine_seg.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dfine_seg {

struct Error : std::runtime_error {
  DfineSegStatus status;
  Error(DfineSegStatus st, const std::string& what) : std::runtime_error(what), status(st) {}
};

inline void check(int st, const char* call) {
  if (st < 0) throw Error(DfineSegStatus(st), std::string(call) + ": " + dfine_seg_last_error());
}

// A DfineSegImage. on_device: the pointer is device memory or mapped host memory's device alias.
inline DfineSegImage image(const void* data, int w, int h, DfineSegFormat fmt, bool on_device = false,
                        int pitch = 0) {
  DfineSegImage im{};
  im.data = data;
  im.w = w;
  im.h = h;
  im.fmt = fmt;
  im.on_device = on_device ? 1 : 0;
  im.pitch = pitch;
  return im;
}

class Model {
 public:
  explicit Model(const std::string& engine, int device = 0) : m_(dfine_seg_open(engine.c_str(), device)) {
    if (!m_) throw Error(DFINE_SEG_ERR_ENGINE, "dfine_seg_open(" + engine + "): " + dfine_seg_last_error());
  }
  DfineSegModel* get() const { return m_.get(); }
  const DfineSegInfo& info() const { return *dfine_seg_info(m_.get()); }
  void set_conf(float conf) { dfine_seg_set_conf(get(), conf); }
  void set_nms_iou(float iou) { dfine_seg_set_nms_iou(get(), iou); }
  void set_classes(const std::vector<int>& ids) {
    check(dfine_seg_set_classes(get(), ids.data(), int(ids.size())), "dfine_seg_set_classes");
  }
  void set_resize(DfineSegResize mode) { check(dfine_seg_set_resize(get(), mode), "dfine_seg_set_resize"); }

 private:
  struct Close {
    void operator()(DfineSegModel* m) const { dfine_seg_close(m); }
  };
  std::unique_ptr<DfineSegModel, Close> m_;
};

class Slot {
 public:
  explicit Slot(const Model& m) : m_(m.get()), s_(dfine_seg_slot_create(m.get())) {
    if (!s_) throw Error(DFINE_SEG_ERR_CUDA, std::string("dfine_seg_slot_create: ") + dfine_seg_last_error());
  }
  DfineSegSlot* get() const { return s_.get(); }

  void register_input(const DfineSegImage& img) {
    check(dfine_seg_slot_register(get(), &img), "dfine_seg_slot_register");
  }
  void infer_async(const DfineSegImage& img, cudaStream_t stream) {
    check(dfine_seg_infer_async(m_, get(), &img, stream), "dfine_seg_infer_async");
  }
  // Blocking; the detections (count 0 for sem_seg).
  DfineSegDets infer(const DfineSegImage& img) {
    DfineSegDets d{};
    const bool sem = dfine_seg_info(m_)->task == DFINE_SEG_SEM_SEG;
    check(dfine_seg_infer(m_, get(), &img, sem ? nullptr : &d), "dfine_seg_infer");
    return d;
  }

  const DfineSegDets* dets() const { return dfine_seg_dets(get()); }
  const float* masks() const { return dfine_seg_masks(get()); }
  const int32_t* sem() const { return dfine_seg_sem(get()); }
  const float* sem_probs() const { return dfine_seg_sem_probs(get()); }
  const float* kpts() const { return dfine_seg_kpts(get()); }
  const float* input() const { return dfine_seg_input(get()); }
  cudaEvent_t event() const { return dfine_seg_event(get()); }

  void copy_dets(DfineSegDets& dst, cudaStream_t stream) {
    check(dfine_seg_copy_dets(get(), &dst, stream), "dfine_seg_copy_dets");
  }
  void copy_kpts(float* dst, int n, cudaStream_t stream) {
    check(dfine_seg_copy_kpts(get(), dst, n, stream), "dfine_seg_copy_kpts");
  }
  void write_sem(uint8_t* dst, cudaStream_t stream) {
    check(dfine_seg_write_sem(get(), dst, stream), "dfine_seg_write_sem");
  }
  void write_sem_probs(float* dst, bool hwc, cudaStream_t stream) {
    check(dfine_seg_write_sem_probs(get(), dst, hwc ? 1 : 0, stream), "dfine_seg_write_sem_probs");
  }
  void upsample_masks(uint8_t* dst, int cap, int h, int w, float thresh, cudaStream_t stream) {
    check(dfine_seg_upsample_masks(m_, get(), dst, cap, h, w, thresh, stream), "dfine_seg_upsample_masks");
  }
  // Returns how many of the n masks were written (crops has n entries).
  int crop_masks(const DfineSegDets& dets, int n, float thresh, uint8_t* dst, size_t cap,
                 DfineSegMaskCrop* crops, cudaStream_t stream) {
    const int r = dfine_seg_crop_masks(m_, get(), &dets, n, thresh, dst, cap, crops, stream);
    check(r, "dfine_seg_crop_masks");
    return r;
  }

 private:
  struct Destroy {
    void operator()(DfineSegSlot* s) const { dfine_seg_slot_destroy(s); }
  };
  DfineSegModel* m_;  // not owned
  std::unique_ptr<DfineSegSlot, Destroy> s_;
};

// Page-aligned host memory the GPU reads and writes in place (dfine_seg_host_alloc).
class HostBuffer {
 public:
  HostBuffer() = default;
  explicit HostBuffer(size_t bytes) : bytes_(bytes) {
    check(dfine_seg_host_alloc(bytes, &host_, &dev_), "dfine_seg_host_alloc");
  }
  ~HostBuffer() { dfine_seg_host_free(host_, bytes_); }
  HostBuffer(HostBuffer&& o) noexcept { *this = std::move(o); }
  HostBuffer& operator=(HostBuffer&& o) noexcept {
    if (this != &o) {
      dfine_seg_host_free(host_, bytes_);
      host_ = std::exchange(o.host_, nullptr);
      dev_ = std::exchange(o.dev_, nullptr);
      bytes_ = std::exchange(o.bytes_, 0);
    }
    return *this;
  }
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;

  uint8_t* host() const { return static_cast<uint8_t*>(host_); }
  uint8_t* dev() const { return static_cast<uint8_t*>(dev_); }
  size_t size() const { return bytes_; }

 private:
  void *host_ = nullptr, *dev_ = nullptr;
  size_t bytes_ = 0;
};

// Pins and maps memory owned elsewhere (a message's data vector) for as long as it lives.
// The memory must outlive the registration and not move (no vector reallocation meanwhile).
class HostRegistration {
 public:
  HostRegistration() = default;
  HostRegistration(void* p, size_t bytes) : p_(p) {
    check(dfine_seg_host_register(p, bytes, &dev_), "dfine_seg_host_register");
  }
  ~HostRegistration() { dfine_seg_host_unregister(p_); }
  HostRegistration(HostRegistration&& o) noexcept { *this = std::move(o); }
  HostRegistration& operator=(HostRegistration&& o) noexcept {
    if (this != &o) {
      dfine_seg_host_unregister(p_);
      p_ = std::exchange(o.p_, nullptr);
      dev_ = std::exchange(o.dev_, nullptr);
    }
    return *this;
  }
  HostRegistration(const HostRegistration&) = delete;
  HostRegistration& operator=(const HostRegistration&) = delete;

  void* dev() const { return dev_; }

 private:
  void *p_ = nullptr, *dev_ = nullptr;
};

}  // namespace dfine_seg
