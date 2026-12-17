// V4L2 YUYV capture into caller-owned USERPTR buffers. With buffers from dfine_seg_host_alloc
// (page-aligned, GPU-mapped), the driver writes each frame straight into pages the GPU reads in
// place: no CPU copy, no upload. Always hands out the newest frame, so a slow consumer never
// reads a stale one. Linux only; no CUDA dependency.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dfine_seg {

struct CameraFrame {
  int index = -1;         // which of the caller's buffers holds it
  int64_t stamp_ns = 0;   // CLOCK_MONOTONIC: the driver's timestamp (start of exposure on uvcvideo,
                          // see ts_flags()), or the dequeue time if the driver's clock isn't monotonic
  uint32_t sequence = 0;  // driver frame counter
  int drained = 0;        // older ready frames given back unused to return this newest one
  int bad = 0;            // frames flagged as errors or short, skipped since the previous one
};

class V4l2Camera {
 public:
  struct Buffer {
    void* p = nullptr;  // page-aligned
    size_t len = 0;     // at least the driver's sizeimage: w * h * 2 for most UVC cameras
  };

  V4l2Camera() = default;
  ~V4l2Camera() { close(); }
  V4l2Camera(const V4l2Camera&) = delete;
  V4l2Camera& operator=(const V4l2Camera&) = delete;

  // YUYV at w x h and fps, with `bufs` as the USERPTR buffers. Queues them all and starts
  // streaming. Throws std::runtime_error.
  void open(const std::string& dev, int w, int h, int fps, const std::vector<Buffer>& bufs);
  bool is_open() const { return fd_ >= 0; }

  // Waits up to timeout_ms for a frame. Returns the newest complete frame and gives older ready
  // ones back to the driver; false on timeout. Throws on device errors (e.g. unplugged).
  bool grab(CameraFrame& f, int timeout_ms);
  void requeue(int index);  // the frame's buffer goes back to the driver
  void close();

  const std::string& card() const { return card_; }
  int fps_num() const { return fps_num_; }
  int fps_den() const { return fps_den_; }
  uint32_t buffer_count() const { return nbuf_; }
  uint32_t ts_flags() const { return ts_flags_; }  // V4L2_BUF_FLAG_TIMESTAMP_* | TSTAMP_SRC_*
  uint64_t bad_frames() const { return bad_; }     // flagged as errors or short, skipped

 private:
  int fd_ = -1;
  std::vector<Buffer> bufs_;
  uint32_t nbuf_ = 0, frame_bytes_ = 0, ts_flags_ = 0;
  int fps_num_ = 0, fps_den_ = 0;
  uint64_t bad_ = 0;
  int bad_pending_ = 0;  // bad frames not yet reported in a CameraFrame
  std::string card_;
};

}  // namespace dfine_seg
