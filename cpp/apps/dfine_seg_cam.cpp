// Camera -> D-FINE-seg, end to end, no ROS: the reference consumer of the core on a robot.
//
//   V4L2 writes raw YUYV frames into GPU-mapped host pages (USERPTR, no copies) -> per model, one
//   CUDA graph (YUYV -> RGB -> resize -> engine, captured per camera buffer) -> results written
//   straight into GPU-mapped host memory: label map + probs (sem_seg), detections + keypoints
//   (detect / kpts), box-cropped masks (segment). Several models run one after another on the
//   same frame. Stamps are the start of exposure (CLOCK_MONOTONIC).
//
//   dfine_seg_cam --engine E [--engine E2 ...] [--dev /dev/video0 | --file F [--format yuyv]]
//             [--frames 300] [--width 1920 --height 1200 --fps 30] [--warmup 10] [--nbuf 4]
//             [--period-ms 33.3] [--resize u8|float] [--conf 0.5] [--mask-threshold 0.5]
//             [--block] [--dump DIR]
//
// --file replays one raw frame (yuyv: w * h * 2 bytes; nv12: w * h * 3 / 2; rgb / bgr: w * h * 3)
// paced like a camera (--period-ms, 0 = flat out). --dump (file mode) writes the last frame's
// tensors per model, plus the frame as RGB (frame_rgb.u8, [h, w, 3]) for checks against other
// tools.
#include <dfine_seg.hpp>
#include <dfine_seg_v4l2.hpp>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

#define CK(x)                                                                                 \
  do {                                                                                        \
    const cudaError_t e_ = (x);                                                               \
    if (e_ != cudaSuccess)                                                                    \
      throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_));              \
  } while (0)

int64_t mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

void sleep_until_mono(int64_t t_ns) {
  timespec ts{time_t(t_ns / 1000000000LL), long(t_ns % 1000000000LL)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

struct Series {
  std::vector<double> v;  // ms
  void add(double x) { v.push_back(x); }
  double pct(double p) const {  // linear interpolation, as numpy.percentile
    if (v.empty()) return 0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const double k = (s.size() - 1) * p / 100.0;
    const size_t f = size_t(k), c = std::min(f + 1, s.size() - 1);
    return s[f] + (s[c] - s[f]) * (k - double(f));
  }
  void print(const std::string& name) const {
    std::printf("  %-36s median %6.2f  p95 %6.2f  max %6.2f ms\n", name.c_str(), pct(50), pct(95),
                pct(100));
  }
};

void write_file(const std::string& path, const void* p, size_t n) {
  std::ofstream f(path, std::ios::binary);
  if (!f.write(static_cast<const char*>(p), std::streamsize(n)))
    throw std::runtime_error("cannot write " + path);
}

const char* task_name(DfineSegTask t) {
  return t == DFINE_SEG_SEM_SEG   ? "sem_seg"
         : t == DFINE_SEG_SEGMENT ? "segment"
         : t == DFINE_SEG_KPTS    ? "kpts"
                                  : "detect";
}

struct Opts {
  std::vector<std::string> engines;
  std::string dev = "/dev/video0", file, dump, resize = "u8", format = "yuyv";
  int width = 1920, height = 1200, fps = 30, frames = 300, warmup = 10, nbuf = 4;
  double period_ms = 1000.0 / 30, conf = 0.5, mask_threshold = 0.5;
  size_t mask_bytes = 16u << 20;
  bool block = false;
};

[[noreturn]] void usage(int code) {
  std::fprintf(code ? stderr : stdout,
               "dfine_seg_cam --engine E [--engine E2 ...] [--dev /dev/video0 | --file F [--format yuyv|nv12|rgb|bgr]]\n"
               "          [--frames 300] [--width 1920 --height 1200 --fps 30] [--warmup 10] [--nbuf 4]\n"
               "          [--period-ms 33.3] [--resize u8|float] [--conf 0.5] [--mask-threshold 0.5]\n"
               "          [--mask-mb 16] [--block] [--dump DIR]\n");
  std::exit(code);
}

Opts parse(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage(2);
      return argv[++i];
    };
    if (a == "--engine") o.engines.push_back(next());
    else if (a == "--dev") o.dev = next();
    else if (a == "--file") o.file = next();
    else if (a == "--dump") o.dump = next();
    else if (a == "--resize") o.resize = next();
    else if (a == "--format") o.format = next();
    else if (a == "--width") o.width = std::stoi(next());
    else if (a == "--height") o.height = std::stoi(next());
    else if (a == "--fps") o.fps = std::stoi(next());
    else if (a == "--frames") o.frames = std::stoi(next());
    else if (a == "--warmup") o.warmup = std::stoi(next());
    else if (a == "--nbuf") o.nbuf = std::stoi(next());
    else if (a == "--period-ms") o.period_ms = std::stod(next());
    else if (a == "--conf") o.conf = std::stod(next());
    else if (a == "--mask-threshold") o.mask_threshold = std::stod(next());
    else if (a == "--mask-mb") o.mask_bytes = size_t(std::stod(next()) * (1 << 20));
    else if (a == "--block") o.block = true;
    else if (a == "--help" || a == "-h") usage(0);
    else usage(2);
  }
  const bool fmt_ok = o.format == "yuyv" || o.format == "nv12" || o.format == "rgb" || o.format == "bgr";
  if (o.engines.empty() || (o.resize != "u8" && o.resize != "float") || !fmt_ok || o.width % 2 ||
      o.nbuf < 2 || (o.file.empty() && o.format != "yuyv"))
    usage(2);
  return o;
}

// One model: its slot, its results in host memory the GPU writes into, its timings.
struct Runner {
  std::unique_ptr<dfine_seg::Model> model;
  std::unique_ptr<dfine_seg::Slot> slot;
  DfineSegInfo info{};
  dfine_seg::HostBuffer labels, probs, dets, kpts, masks;
  std::vector<DfineSegMaskCrop> crops;
  int n_masks = 0;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  Series gpu, ready;  // gpu: infer + result writes; ready: DQBUF -> results in host memory

  // Queues this frame's work on `st` and waits for it.
  void run(const DfineSegImage& img, cudaStream_t st, float mask_threshold) {
    CK(cudaEventRecord(ev0, st));
    slot->infer_async(img, st);
    if (info.task == DFINE_SEG_SEM_SEG) {
      slot->write_sem(labels.dev(), st);
      if (info.probs_c) slot->write_sem_probs(reinterpret_cast<float*>(probs.dev()), false, st);
    } else {
      CK(cudaMemcpyAsync(dets.host(), slot->dets(), sizeof(DfineSegDets), cudaMemcpyDeviceToHost, st));
      if (info.num_kpts)
        CK(cudaMemcpyAsync(kpts.host(), slot->kpts(), kpts.size(), cudaMemcpyDeviceToHost, st));
    }
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    if (info.task == DFINE_SEG_SEGMENT) {  // second stage: the crops need the boxes on the host
      const auto& d = *reinterpret_cast<const DfineSegDets*>(dets.host());
      n_masks = slot->crop_masks(d, d.count, mask_threshold, masks.dev(), masks.size(), crops.data(), st);
      CK(cudaEventRecord(ev1, st));
      CK(cudaEventSynchronize(ev1));
    }
  }

  std::string summary() const {
    char buf[256];
    if (info.task == DFINE_SEG_SEM_SEG) {
      const size_t n = size_t(info.sem_h) * info.sem_w;
      std::vector<size_t> cnt(256, 0);
      for (size_t i = 0; i < n; ++i) ++cnt[labels.host()[i]];
      std::string s = "class shares:";
      for (int c = 0; c < 256; ++c)
        if (cnt[c]) {
          std::snprintf(buf, sizeof buf, " %d:%.2f", c, double(cnt[c]) / double(n));
          s += buf;
        }
      return s;
    }
    const auto& d = *reinterpret_cast<const DfineSegDets*>(dets.host());
    std::snprintf(buf, sizeof buf, "%d detections", d.count);
    std::string s = buf;
    if (info.task == DFINE_SEG_SEGMENT) {
      size_t on = 0, px = 0;
      for (int i = 0; i < n_masks; ++i) {
        const auto& c = crops[size_t(i)];
        const size_t m = size_t(c.w) * c.h;
        px += m;
        for (size_t j = 0; j < m; ++j) on += masks.host()[c.offset + j];
      }
      std::snprintf(buf, sizeof buf, ", %d masks (%.2f MB cropped, %.1f%% set)", n_masks, px / 1e6,
                    px ? 100.0 * double(on) / double(px) : 0.0);
      s += buf;
    }
    return s;
  }

  void dump(const std::string& dir, const DfineSegImage& img, cudaStream_t st) const {
    const size_t npix = size_t(info.in_h) * info.in_w;
    std::vector<float> input(npix * 3);
    CK(cudaMemcpy(input.data(), slot->input(), input.size() * 4, cudaMemcpyDeviceToHost));
    write_file(dir + "/input.f32", input.data(), input.size() * 4);  // [3, H, W]
    uint8_t* d_rgb = nullptr;
    CK(cudaMalloc(&d_rgb, npix * 3));
    dfine_seg::check(dfine_seg_resize_rgb(&img, d_rgb, info.in_w, info.in_h, 0, st), "dfine_seg_resize_rgb");
    std::vector<uint8_t> rgb(npix * 3);
    CK(cudaMemcpyAsync(rgb.data(), d_rgb, rgb.size(), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    cudaFree(d_rgb);
    write_file(dir + "/rgb_hwc.u8", rgb.data(), rgb.size());  // [H, W, 3]: the U8-mode network image
    if (info.task == DFINE_SEG_SEM_SEG) {
      write_file(dir + "/labels.u8", labels.host(), size_t(info.sem_h) * info.sem_w);  // [H, W]
      if (info.probs_c) {
        const size_t n = size_t(info.probs_c) * info.probs_h * info.probs_w;
        write_file(dir + "/probs.f32", probs.host(), n * 4);  // [C, h, w]
        std::vector<float> hwc(n);
        float* d = nullptr;
        CK(cudaMalloc(&d, n * 4));
        slot->write_sem_probs(d, true, st);
        CK(cudaMemcpyAsync(hwc.data(), d, n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        cudaFree(d);
        write_file(dir + "/probs_hwc.f32", hwc.data(), n * 4);  // [h, w, C]
      }
      return;
    }
    const auto& d = *reinterpret_cast<const DfineSegDets*>(dets.host());
    const size_t n = size_t(d.count);
    write_file(dir + "/boxes.f32", d.boxes, n * 16);    // [N, 4] x1 y1 x2 y2, image pixels
    write_file(dir + "/labels.i32", d.labels, n * 4);   // [N]
    write_file(dir + "/scores.f32", d.scores, n * 4);   // [N]
    if (info.num_kpts) write_file(dir + "/kpts.f32", kpts.host(), n * info.num_kpts * 16);  // [N, K, 4]
    if (info.task == DFINE_SEG_SEGMENT) {
      std::vector<int64_t> c;  // [n_masks, 5]: x, y, w, h, offset into masks.u8
      size_t bytes = 0;
      for (int i = 0; i < n_masks; ++i) {
        const auto& k = crops[size_t(i)];
        c.insert(c.end(), {k.x, k.y, k.w, k.h, int64_t(k.offset)});
        bytes = std::max(bytes, k.offset + size_t(k.w) * k.h);
      }
      write_file(dir + "/crops.i64", c.data(), c.size() * 8);
      write_file(dir + "/masks.u8", masks.host(), bytes);
    }
  }
};

int run(const Opts& o) {
  const bool live = o.file.empty();
  CK(cudaSetDevice(0));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // ---- frame buffers: GPU-mapped pages the camera (or the file) fills
  const DfineSegFormat fmt = o.format == "nv12" ? DFINE_SEG_NV12 : o.format == "rgb" ? DFINE_SEG_RGB8
                          : o.format == "bgr" ? DFINE_SEG_BGR8 : DFINE_SEG_YUYV;
  const size_t px = size_t(o.width) * o.height;
  const size_t frame_bytes = fmt == DFINE_SEG_YUYV ? px * 2 : fmt == DFINE_SEG_NV12 ? px * 3 / 2 : px * 3;
  std::vector<dfine_seg::HostBuffer> frames;
  for (int i = 0; i < (live ? o.nbuf : 1); ++i) frames.emplace_back(frame_bytes);
  if (!live) {
    std::ifstream f(o.file, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(frames[0].host()), std::streamsize(frame_bytes)))
      throw std::runtime_error("cannot read " + std::to_string(frame_bytes) + " bytes from " + o.file);
  }
  std::vector<DfineSegImage> imgs;
  for (auto& fb : frames) imgs.push_back(dfine_seg::image(fb.dev(), o.width, o.height, fmt, true));

  // ---- models: one slot each, a graph per camera buffer, result buffers
  std::vector<Runner> runners(o.engines.size());
  const unsigned ev_flags = o.block ? cudaEventBlockingSync : cudaEventDefault;
  for (size_t k = 0; k < runners.size(); ++k) {
    Runner& r = runners[k];
    r.model = std::make_unique<dfine_seg::Model>(o.engines[k]);
    r.model->set_resize(o.resize == "u8" ? DFINE_SEG_RESIZE_U8 : DFINE_SEG_RESIZE_FLOAT);
    r.model->set_conf(float(o.conf));
    r.info = r.model->info();
    r.slot = std::make_unique<dfine_seg::Slot>(*r.model);
    for (const auto& im : imgs) r.slot->register_input(im);
    if (r.info.task == DFINE_SEG_SEM_SEG) {
      r.labels = dfine_seg::HostBuffer(size_t(r.info.sem_h) * r.info.sem_w);
      if (r.info.probs_c)
        r.probs = dfine_seg::HostBuffer(size_t(r.info.probs_c) * r.info.probs_h * r.info.probs_w * 4);
    } else {
      r.dets = dfine_seg::HostBuffer(sizeof(DfineSegDets));
      if (r.info.num_kpts) r.kpts = dfine_seg::HostBuffer(size_t(r.info.max_det) * r.info.num_kpts * 16);
      if (r.info.task == DFINE_SEG_SEGMENT) {
        r.masks = dfine_seg::HostBuffer(o.mask_bytes);
        r.crops.resize(size_t(r.info.max_det));
      }
    }
    CK(cudaEventCreateWithFlags(&r.ev0, ev_flags));
    CK(cudaEventCreateWithFlags(&r.ev1, ev_flags));
    std::printf("model %zu: %s, %s, input %dx%d, resize %s\n", k, o.engines[k].c_str(),
                task_name(r.info.task), r.info.in_w, r.info.in_h, o.resize.c_str());
  }

  dfine_seg::V4l2Camera cam;
  if (live) {
    std::vector<dfine_seg::V4l2Camera::Buffer> bufs;
    const size_t page = size_t(sysconf(_SC_PAGESIZE));  // the mapping is whole pages
    for (auto& fb : frames) bufs.push_back({fb.host(), (fb.size() + page - 1) / page * page});
    cam.open(o.dev, o.width, o.height, o.fps, bufs);
    std::printf("camera: %s, %dx%d YUYV at %d/%d fps, %u USERPTR buffers (GPU-mapped)\n",
                cam.card().c_str(), o.width, o.height, cam.fps_num(), cam.fps_den(), cam.buffer_count());
  }

  Series exp_dq, dq_ready, exp_ready;
  int64_t t_first = 0, t_last = 0, next_tick = mono_ns();
  uint64_t drained = 0, bad = 0, gaps = 0;
  uint32_t last_seq = 0;
  bool have_seq = false;
  const int64_t period_ns = int64_t(o.period_ms * 1e6);
  for (int it = 0; it < o.warmup + o.frames; ++it) {
    dfine_seg::CameraFrame f;
    if (live) {
      int64_t t_wait = mono_ns();
      while (!cam.grab(f, 100))
        if (mono_ns() - t_wait > 2000000000LL) throw std::runtime_error("no frame for 2 s");
    } else {
      if (period_ns > 0) {
        next_tick += period_ns;
        const int64_t now = mono_ns();
        if (next_tick < now - period_ns) next_tick = now;
        sleep_until_mono(next_tick);
      }
      f.index = 0;
      f.stamp_ns = mono_ns();
    }
    const int64_t t_dq = mono_ns();
    std::vector<int64_t> t_ready(runners.size());
    for (size_t k = 0; k < runners.size(); ++k) {
      runners[k].run(imgs[size_t(f.index)], st, float(o.mask_threshold));
      t_ready[k] = mono_ns();
    }
    if (live) cam.requeue(f.index);

    if (live) {
      if (have_seq) {
        const int64_t g = int64_t(f.sequence) - int64_t(last_seq) - 1 - f.drained - f.bad;
        if (g > 0 && it >= o.warmup) gaps += uint64_t(g);
      }
      last_seq = f.sequence;
      have_seq = true;
    }
    if (it < o.warmup) continue;
    if (it == o.warmup) t_first = t_dq;
    t_last = t_dq;
    drained += uint64_t(f.drained);
    bad += uint64_t(f.bad);
    auto ms = [](int64_t a, int64_t b) { return double(b - a) * 1e-6; };
    exp_dq.add(ms(f.stamp_ns, t_dq));
    for (size_t k = 0; k < runners.size(); ++k) {
      float g = 0;
      CK(cudaEventElapsedTime(&g, runners[k].ev0, runners[k].ev1));
      runners[k].gpu.add(g);
      runners[k].ready.add(ms(t_dq, t_ready[k]));
    }
    dq_ready.add(ms(t_dq, t_ready.back()));
    exp_ready.add(ms(f.stamp_ns, t_ready.back()));
  }
  cam.close();

  const double secs = double(t_last - t_first) * 1e-9;
  std::printf("--- %d frames, %.2f fps, %lu older frames skipped, %lu missed by the driver, %lu bad\n",
              o.frames, secs > 0 ? (o.frames - 1) / secs : 0.0, (unsigned long)drained,
              (unsigned long)gaps, (unsigned long)bad);
  if (live) exp_dq.print("exposure -> DQBUF");
  for (size_t k = 0; k < runners.size(); ++k) {
    const std::string m = runners.size() > 1 ? " [model " + std::to_string(k) + "]" : "";
    runners[k].ready.print("DQBUF -> results ready" + m);
    runners[k].gpu.print("gpu: infer + results" + m);
  }
  dq_ready.print("DQBUF -> results ready (all)");
  exp_ready.print(live ? "exposure -> results ready" : "tick -> results ready");
  for (size_t k = 0; k < runners.size(); ++k)
    std::printf("last frame, model %zu: %s\n", k, runners[k].summary().c_str());

  if (!o.dump.empty()) {
    if (live) throw std::runtime_error("--dump is for --file mode");
    std::filesystem::create_directories(o.dump);
    {  // the frame as the models' RGB, at its own size
      uint8_t* d = nullptr;
      CK(cudaMalloc(&d, px * 3));
      std::vector<uint8_t> rgb(px * 3);
      dfine_seg::check(dfine_seg_resize_rgb(&imgs[0], d, o.width, o.height, 0, st), "dfine_seg_resize_rgb");
      CK(cudaMemcpyAsync(rgb.data(), d, rgb.size(), cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      cudaFree(d);
      write_file(o.dump + "/frame_rgb.u8", rgb.data(), rgb.size());
    }
    for (size_t k = 0; k < runners.size(); ++k) {
      const std::string dir = runners.size() > 1 ? o.dump + "/" + std::to_string(k) : o.dump;
      std::filesystem::create_directories(dir);
      runners[k].dump(dir, imgs[0], st);
      std::printf("dumped model %zu to %s\n", k, dir.c_str());
    }
  }
  for (auto& r : runners) {
    cudaEventDestroy(r.ev0);
    cudaEventDestroy(r.ev1);
  }
  runners.clear();
  cudaStreamDestroy(st);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parse(argc, argv));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "dfine_seg_cam: %s\n", e.what());
    return 1;
  }
}
