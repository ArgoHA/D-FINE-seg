#include "dfine_seg_v4l2.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace dfine_seg {
namespace {

int xioctl(int fd, unsigned long req, void* arg) {
  int r;
  do r = ioctl(fd, req, arg);
  while (r == -1 && errno == EINTR);
  return r;
}

[[noreturn]] void sys_fail(const std::string& what) {
  throw std::runtime_error(what + ": " + strerror(errno));
}

}  // namespace

void V4l2Camera::open(const std::string& dev, int w, int h, int fps,
                      const std::vector<Buffer>& bufs) {
  close();
  bad_pending_ = 0;
  frame_bytes_ = uint32_t(w) * h * 2;
  fd_ = ::open(dev.c_str(), O_RDWR | O_NONBLOCK);
  if (fd_ < 0) sys_fail(dev);
  try {
    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap)) sys_fail("VIDIOC_QUERYCAP");
    if (!(cap.device_caps & V4L2_CAP_VIDEO_CAPTURE) || !(cap.device_caps & V4L2_CAP_STREAMING))
      throw std::runtime_error(dev + ": not a streaming capture device");
    card_ = reinterpret_cast<const char*>(cap.card);

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = w;
    fmt.fmt.pix.height = h;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt)) sys_fail("VIDIOC_S_FMT");
    if (int(fmt.fmt.pix.width) != w || int(fmt.fmt.pix.height) != h ||
        fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV || fmt.fmt.pix.bytesperline != uint32_t(w) * 2)
      throw std::runtime_error("camera gave " + std::to_string(fmt.fmt.pix.width) + "x" +
                               std::to_string(fmt.fmt.pix.height) + ", " +
                               std::to_string(fmt.fmt.pix.bytesperline) +
                               " bytes per line; wanted YUYV " + std::to_string(w) + "x" +
                               std::to_string(h));

    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe = {1, uint32_t(fps)};
    if (xioctl(fd_, VIDIOC_S_PARM, &parm)) sys_fail("VIDIOC_S_PARM");
    fps_num_ = parm.parm.capture.timeperframe.denominator;
    fps_den_ = parm.parm.capture.timeperframe.numerator;

    v4l2_requestbuffers req{};
    req.count = uint32_t(bufs.size());
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_USERPTR;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req)) sys_fail("VIDIOC_REQBUFS (USERPTR)");
    if (req.count < 2 || req.count > bufs.size())
      throw std::runtime_error("driver wants " + std::to_string(req.count) + " buffers, have " +
                               std::to_string(bufs.size()));
    nbuf_ = req.count;
    bufs_.assign(bufs.begin(), bufs.begin() + nbuf_);
    for (uint32_t i = 0; i < nbuf_; ++i) {
      if (bufs_[i].len < fmt.fmt.pix.sizeimage)
        throw std::runtime_error("the camera needs " + std::to_string(fmt.fmt.pix.sizeimage) +
                                 " bytes per buffer (its sizeimage), got " +
                                 std::to_string(bufs_[i].len));
      requeue(int(i));
    }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type)) sys_fail("VIDIOC_STREAMON");
  } catch (...) {
    close();
    throw;
  }
}

void V4l2Camera::requeue(int index) {
  v4l2_buffer b{};
  b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  b.memory = V4L2_MEMORY_USERPTR;
  b.index = uint32_t(index);
  b.m.userptr = reinterpret_cast<unsigned long>(bufs_[index].p);
  b.length = uint32_t(bufs_[index].len);
  if (xioctl(fd_, VIDIOC_QBUF, &b)) sys_fail("VIDIOC_QBUF");
}

bool V4l2Camera::grab(CameraFrame& f, int timeout_ms) {
  pollfd pfd{fd_, POLLIN, 0};
  int r;
  do r = poll(&pfd, 1, timeout_ms);
  while (r < 0 && errno == EINTR);
  if (r < 0) sys_fail("poll");
  if (r == 0) return false;
  if (!(pfd.revents & POLLIN) && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)))
    throw std::runtime_error("camera poll error (unplugged?)");

  bool have = false;
  int drained = 0;
  for (;;) {  // drain everything that is ready; keep the newest
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_USERPTR;
    if (xioctl(fd_, VIDIOC_DQBUF, &b)) {
      if (errno == EAGAIN) break;
      sys_fail("VIDIOC_DQBUF");
    }
    ts_flags_ = b.flags & (V4L2_BUF_FLAG_TIMESTAMP_MASK | V4L2_BUF_FLAG_TSTAMP_SRC_MASK);
    if ((b.flags & V4L2_BUF_FLAG_ERROR) || b.bytesused < frame_bytes_) {
      ++bad_;
      ++bad_pending_;
      requeue(int(b.index));
      continue;
    }
    if (have) {
      requeue(f.index);
      ++drained;
    }
    f.index = int(b.index);
    f.stamp_ns = int64_t(b.timestamp.tv_sec) * 1000000000LL + int64_t(b.timestamp.tv_usec) * 1000;
    if ((b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
      timespec ts;  // the driver's clock is unknown: use the time the frame was dequeued
      clock_gettime(CLOCK_MONOTONIC, &ts);
      f.stamp_ns = int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
    }
    f.sequence = b.sequence;
    have = true;
  }
  f.drained = drained;
  if (have) {
    f.bad = bad_pending_;
    bad_pending_ = 0;
  }
  return have;
}

void V4l2Camera::close() {
  if (fd_ < 0) return;
  int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  xioctl(fd_, VIDIOC_STREAMOFF, &type);
  v4l2_requestbuffers req{};  // release the driver's references to the pages
  req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  req.memory = V4L2_MEMORY_USERPTR;
  xioctl(fd_, VIDIOC_REQBUFS, &req);
  ::close(fd_);
  fd_ = -1;
  bufs_.clear();
  nbuf_ = 0;
}

}  // namespace dfine_seg
