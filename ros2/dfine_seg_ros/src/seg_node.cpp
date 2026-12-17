// dfine_seg node: camera (raw YUYV, V4L2 USERPTR into GPU-mapped pages) -> one or more D-FINE-seg
// TensorRT engines through libdfine_seg -> ROS messages named after the Python API's result keys.
//
// Camera/GPU thread, per frame, for each model due on it (in the listed order):
//   1. One CUDA graph per camera buffer, captured at startup (YUYV -> RGB -> resize -> engine),
//      then the results written straight into host memory the GPU maps: the label map and the
//      HWC probs into the data of ROS messages (sem_seg); detections and keypoints into mapped
//      buffers, then each mask cropped to its box (segment: a second, short stage).
//   2. Sync, hand the results to the publisher thread, go on with the next model: a slow
//      second model never delays the first one's messages.
// Then, on frames that feed the preview topics, the image is resized for them; the buffer goes
// back to the driver.
// Publisher thread: stamps (start of exposure) and publishes, each topic only while it has a
//   subscriber. It owns DDS, so a blocked write never stalls the camera loop.
// Debug thread: JPEG-encodes the preview image and the overlay (sem_seg colours, masks, boxes,
//   keypoints, drawn on the CPU) at debug_rate_hz, while subscribed.
#include <dfine_seg.hpp>
#include <dfine_seg_v4l2.hpp>
#include <linux/videodev2.h>
#include <time.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <dfine_seg_msgs/msg/detections.hpp>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <thread>
#include <vector>

#include "jpeg.hpp"

#define CK(x)                                                                    \
  do {                                                                           \
    const cudaError_t e_ = (x);                                                  \
    if (e_ != cudaSuccess)                                                       \
      throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
  } while (0)

namespace dfine_seg_ros {
namespace {

using Detections = dfine_seg_msgs::msg::Detections;

int64_t clock_ns(clockid_t id) {
  timespec ts;
  clock_gettime(id, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}
int64_t mono_ns() { return clock_ns(CLOCK_MONOTONIC); }

// CLOCK_REALTIME - CLOCK_MONOTONIC, read around one realtime sample. V4L2 stamps frames on the
// monotonic clock; ROS (without sim time) runs on the realtime one.
int64_t mono_to_real_ns() {
  const int64_t m0 = mono_ns();
  const int64_t r = clock_ns(CLOCK_REALTIME);
  const int64_t m1 = mono_ns();
  return r - (m0 + (m1 - m0) / 2);
}

void sleep_until_mono(int64_t t_ns) {
  timespec ts{time_t(t_ns / 1000000000LL), long(t_ns % 1000000000LL)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

// Evenly spaced hues, as Visualizer.generate_colors / dfine_gpu_end2end.class_colors, through
// OpenCV's 8-bit HSV -> RGB.
std::vector<uint8_t> hue_palette(int n) {
  n = std::max(n, 1);
  std::vector<uint8_t> pal(size_t(n) * 3);
  const int denom = std::max(n - 1, 1);
  for (int i = 0; i < n; ++i) {
    const int hue = ((108 - 153 * i / denom) % 180 + 180) % 180;
    const float s = 230 * (1.f / 255.f), v = 200 * (1.f / 255.f);
    float h = std::fmod(hue * (6.f / 180), 6.f);
    int sector = int(std::floor(h));
    h -= float(sector);
    if (sector < 0 || sector >= 6) sector = 0, h = 0;
    const float tab[4] = {v, v * (1.f - s), v * (1.f - s * h), v * (1.f - s * (1.f - h))};
    static const int sec[6][3] = {{1, 3, 0}, {1, 0, 2}, {3, 0, 1}, {0, 2, 1}, {0, 1, 3}, {2, 1, 0}};
    const float b = tab[sec[sector][0]], g = tab[sec[sector][1]], r = tab[sec[sector][2]];
    auto u8 = [](float x) { return uint8_t(std::clamp(std::lrint(x * 255.f), 0L, 255L)); };
    pal[i * 3 + 0] = u8(r);
    pal[i * 3 + 1] = u8(g);
    pal[i * 3 + 2] = u8(b);
  }
  return pal;
}

// Camera calibration (camera_calibration_parsers YAML) rescaled to a w x h image of the same
// view with the half-pixel convention of the resize: x' = (x + 0.5) * s - 0.5.
sensor_msgs::msg::CameraInfo load_camera_info(const std::string& path, int w, int h) {
  const YAML::Node y = YAML::LoadFile(path);
  const int cw = y["image_width"].as<int>(), ch = y["image_height"].as<int>();
  auto K = y["camera_matrix"]["data"].as<std::vector<double>>();
  auto D = y["distortion_coefficients"]["data"].as<std::vector<double>>();
  auto R = y["rectification_matrix"]["data"].as<std::vector<double>>();
  auto P = y["projection_matrix"]["data"].as<std::vector<double>>();
  if (K.size() != 9 || R.size() != 9 || P.size() != 12)
    throw std::runtime_error(path + ": camera_matrix / rectification_matrix / projection_matrix sizes");
  if (w != cw || h != ch) {
    const double sx = double(w) / cw, sy = double(h) / ch;
    K[0] *= sx, K[2] = (K[2] + 0.5) * sx - 0.5, K[4] *= sy, K[5] = (K[5] + 0.5) * sy - 0.5;
    P[0] *= sx, P[2] = (P[2] + 0.5) * sx - 0.5, P[3] *= sx;
    P[5] *= sy, P[6] = (P[6] + 0.5) * sy - 0.5, P[7] *= sy;
  }
  sensor_msgs::msg::CameraInfo ci;
  ci.width = uint32_t(w);
  ci.height = uint32_t(h);
  ci.distortion_model = y["distortion_model"].as<std::string>();
  ci.d = D;
  std::copy(K.begin(), K.end(), ci.k.begin());
  std::copy(R.begin(), R.end(), ci.r.begin());
  std::copy(P.begin(), P.end(), ci.p.begin());
  return ci;
}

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

// Per-frame timings for the periodic and the benchmark summaries.
struct Series {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  double pct(double p) const {  // linear interpolation, as numpy.percentile
    if (v.empty()) return 0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const double k = (s.size() - 1) * p / 100.0;
    const size_t f = size_t(k), c = std::min(f + 1, s.size() - 1);
    return s[f] + (s[c] - s[f]) * (k - double(f));
  }
};

struct Window {  // the loop thread's frame timings
  Series exp_dq, busy;
  int64_t t_first = 0, t_last = 0;
  int n = 0;
  uint64_t drained = 0, seq_gaps = 0, bad = 0;
};

constexpr int kOuts = 4;  // per model: being written, pending, being published, being drawn

}  // namespace

class SegNode : public rclcpp::Node {
 public:
  explicit SegNode(const rclcpp::NodeOptions& options);
  ~SegNode() override;

 private:
  // One frame's results of one model, in host memory the GPU writes into.
  struct Out {
    sensor_msgs::msg::Image sem, probs;      // sem_seg: message data, registered with CUDA
    dfine_seg::HostRegistration sem_reg, probs_reg;
    dfine_seg::HostBuffer dets, kpts, masks;     // instances: DfineSegDets, [max_det, K, 4], mask bytes
    std::vector<DfineSegMaskCrop> crops;        // segment: where each mask sits in `masks`
    int n_masks = 0;
    std_msgs::msg::Header header;
    int64_t t_exposure = 0, t_ready = 0;  // CLOCK_MONOTONIC
    bool record = false;                  // count it in the stats (not a warm-up frame)
  };
  struct PubWindow {  // the publisher thread's timings, guarded by m_
    Series ready_pub, exp_pub;
    uint64_t replaced = 0;  // results superseded before the publisher took them
  };
  struct ModelWindow {  // the loop thread's
    Series dq_ready, exp_ready, gpu, launch;
  };
  struct Model {
    std::string name, ns;
    int every_n = 1;
    float mask_threshold = 0.5f;
    bool publish_probs = true;
    size_t mask_budget = 0;
    std::unique_ptr<dfine_seg::Model> model;
    std::unique_ptr<dfine_seg::Slot> slot;  // after `model`: destroyed first
    DfineSegInfo info{};
    int ncls = 0;                       // classes the palette covers
    std::vector<uint8_t> palette;       // RGB per class, for the overlay
    sensor_msgs::msg::CameraInfo sem_info;  // sem_seg: the calibration on the label grid
    bool have_sem_info = false;
    cudaEvent_t ev_start = nullptr, ev_done = nullptr;
    std::array<Out, kOuts> outs;
    int pub_owned = -1, pub_pending = -1, dbg_owned = -1;  // guarded by m_
    PubWindow pub_win;                                     // guarded by m_
    ModelWindow win;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr sem_pub, probs_pub;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr sem_info_pub;
    rclcpp::Publisher<Detections>::SharedPtr dets_pub;

    bool sem() const { return info.task == DFINE_SEG_SEM_SEG; }
    ~Model() {
      if (ev_start) cudaEventDestroy(ev_start);
      if (ev_done) cudaEventDestroy(ev_done);
    }
  };
  struct DebugJob {
    std_msgs::msg::Header header;
    bool img = false, ov = false;
    std::vector<std::pair<size_t, int>> outs;  // (model, out) held for the overlay
  };

  void setup();
  void setup_model(const std::string& name, const std::vector<int64_t>& default_palette);
  void release();
  void stop_threads();
  void loop();
  void run();
  void run_model(Model& m, const DfineSegImage& img, int out, const std_msgs::msg::Header& h,
                 int64_t t_exposure, int64_t t_dq, bool record);
  int free_out(const Model& m);
  void requeue(int index);
  void publisher();
  void publish(Model& m, Out& out);
  bool debug_due(int64_t now, bool& img, bool& ov);
  void debug_worker();
  void draw(std::vector<uint8_t>& rgb, const Model& m, const Out& out) const;
  void dump(const std::string& dir, Model& m, const Out& out, const DfineSegImage& img);
  void summary(const char* what, Window& w, bool live);

  // parameters
  std::string device_, file_, frame_id_, dump_dir_, cuda_sync_;
  int cam_w_, cam_h_, fps_, nbuf_, warmup_, bench_frames_, stats_every_, jpeg_quality_;
  int dbg_w_ = 0, dbg_h_ = 0;
  double period_ms_, time_offset_ms_, debug_rate_hz_, overlay_alpha_;
  rclcpp::QoS qos_{rclcpp::SensorDataQoS()};

  std::vector<std::unique_ptr<Model>> models_;

  // GPU
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ev_debug_ = nullptr;
  std::vector<dfine_seg::HostBuffer> frames_;  // camera USERPTR buffers, or the one file frame
  std::vector<DfineSegImage> imgs_;           // the same, as images (device aliases)

  // results and publishing. The loop thread never publishes: DDS can block a writer for
  // hundreds of ms (seen with Fast DDS's default transports), and the loop must keep going.
  std::mutex m_;  // the outs' ownership, the windows, the debug job
  std::condition_variable pub_cv_, dbg_cv_;
  sensor_msgs::msg::CameraInfo info_msg_;  // full camera resolution
  bool have_info_ = false;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  builtin_interfaces::msg::Time info_stamp_;  // last ~/camera_info sent (publisher thread)
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr image_pub_, overlay_pub_;

  dfine_seg::V4l2Camera cam_;
  std::atomic<bool> running_{true};
  std::thread loop_th_, pub_th_, debug_th_;

  // preview images: one job at a time, owned by the debug thread while pending
  bool dbg_pending_ = false;  // guarded by m_
  DebugJob dbg_job_;          // guarded by m_
  dfine_seg::HostBuffer dbg_rgb_;
  int64_t next_debug_ns_ = 0;  // CLOCK_MONOTONIC
};

SegNode::SegNode(const rclcpp::NodeOptions& options) : rclcpp::Node("dfine_seg", options) {
  try {
    setup();
  } catch (...) {
    release();  // the destructor won't run: free what setup() got (in a container, a reload follows)
    throw;
  }
}

void SegNode::setup() {
  const auto names = declare_parameter<std::vector<std::string>>("models", {"model"});
  device_ = declare_parameter<std::string>("device", "/dev/video0");
  cam_w_ = int(declare_parameter<int64_t>("width", 1920));
  cam_h_ = int(declare_parameter<int64_t>("height", 1200));
  fps_ = int(declare_parameter<int64_t>("fps", 30));
  nbuf_ = int(declare_parameter<int64_t>("buffers", 4));
  file_ = declare_parameter<std::string>("file", "");  // raw YUYV frame: replay it instead of the camera
  period_ms_ = declare_parameter<double>("period_ms", 1000.0 / 30);  // file mode pacing (0 = flat out)
  frame_id_ = declare_parameter<std::string>("frame_id", "camera_optical_frame");
  time_offset_ms_ = declare_parameter<double>("time_offset_ms", 0.0);  // added to every stamp
  const auto info_file = declare_parameter<std::string>("camera_info_file", "");
  const bool reliable = declare_parameter<bool>("reliable", false);
  debug_rate_hz_ = declare_parameter<double>("debug_rate_hz", 5.0);
  dbg_w_ = int(declare_parameter<int64_t>("debug_width", 0));   // 0: the first model's input
  dbg_h_ = int(declare_parameter<int64_t>("debug_height", 0));
  jpeg_quality_ = int(declare_parameter<int64_t>("jpeg_quality", 85));
  overlay_alpha_ = declare_parameter<double>("overlay_alpha", 0.5);
  const auto palette = declare_parameter<std::vector<int64_t>>("palette", std::vector<int64_t>{});
  cuda_sync_ = declare_parameter<std::string>("cuda_sync", "spin");  // spin | block
  stats_every_ = int(declare_parameter<int64_t>("stats_every", 900));  // frames; 0 = never
  bench_frames_ = int(declare_parameter<int64_t>("bench_frames", 0));  // > 0: summary, then exit
  warmup_ = int(declare_parameter<int64_t>("warmup", 10));
  dump_dir_ = declare_parameter<std::string>("dump_dir", "");  // file mode: dump frame 1's tensors

  if (cuda_sync_ != "spin" && cuda_sync_ != "block")
    throw std::invalid_argument("cuda_sync must be spin or block");
  if (cam_w_ % 2) throw std::invalid_argument("YUYV needs an even width");
  if (nbuf_ < 2) throw std::invalid_argument("buffers must be >= 2");
  if (names.empty()) throw std::invalid_argument("models is empty");
  if (reliable) qos_ = rclcpp::QoS(rclcpp::KeepLast(2)).reliable();

  CK(cudaSetDevice(0));
  CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&ev_debug_, cudaEventDisableTiming));

  // ---- frame buffers: the GPU reads them where the camera (or the file) put the pixels
  const size_t frame_bytes = size_t(cam_w_) * cam_h_ * 2;
  for (int i = 0; i < (file_.empty() ? nbuf_ : 1); ++i) frames_.emplace_back(frame_bytes);
  if (!file_.empty()) {
    std::ifstream f(file_, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + file_);
    if (size_t(f.tellg()) != frame_bytes)
      throw std::runtime_error(file_ + " is not one raw YUYV frame of " + std::to_string(cam_w_) + "x" +
                               std::to_string(cam_h_) + " (" + std::to_string(frame_bytes) + " bytes)");
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(frames_[0].host()), std::streamsize(frame_bytes)))
      throw std::runtime_error("cannot read " + file_);
  }
  for (auto& fb : frames_) imgs_.push_back(dfine_seg::image(fb.dev(), cam_w_, cam_h_, DFINE_SEG_YUYV, true));

  // ---- camera_info at the camera's resolution (detections are in camera pixels)
  if (!info_file.empty()) {
    info_msg_ = load_camera_info(info_file, cam_w_, cam_h_);
    info_msg_.header.frame_id = frame_id_;
    have_info_ = true;
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("~/camera_info", qos_);
    RCLCPP_INFO(get_logger(), "camera_info from %s at %dx%d: fx %.3f fy %.3f cx %.3f cy %.3f",
                info_file.c_str(), cam_w_, cam_h_, info_msg_.k[0], info_msg_.k[4], info_msg_.k[2],
                info_msg_.k[5]);
  }

  // ---- models
  for (const auto& n : names) setup_model(n, palette);
  for (size_t i = 0; i < models_.size(); ++i)  // topics are named by task: two of a kind need a ns
    for (size_t j = 0; j < i; ++j)
      if (models_[i]->ns == models_[j]->ns && models_[i]->sem() == models_[j]->sem())
        throw std::invalid_argument("models " + models_[j]->name + " and " + models_[i]->name +
                                    " would publish the same topics: give one of them a ns");

  // ---- preview images
  if (dbg_w_ <= 0 || dbg_h_ <= 0) dbg_w_ = models_[0]->info.in_w, dbg_h_ = models_[0]->info.in_h;
  dbg_rgb_ = dfine_seg::HostBuffer(size_t(dbg_w_) * dbg_h_ * 3);
  image_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>("~/image/compressed", qos_);
  overlay_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>("~/overlay/compressed", qos_);

  RCLCPP_INFO(get_logger(), "%s, %dx%d YUYV, %zu model(s), previews %dx%d, cuda_sync %s",
              file_.empty() ? ("camera " + device_).c_str() : ("file " + file_).c_str(), cam_w_,
              cam_h_, models_.size(), dbg_w_, dbg_h_, cuda_sync_.c_str());

  pub_th_ = std::thread([this] { publisher(); });
  debug_th_ = std::thread([this] { debug_worker(); });
  loop_th_ = std::thread([this] { loop(); });
}

// <name>.engine etc.: one model, its output buffers and its topics.
void SegNode::setup_model(const std::string& name, const std::vector<int64_t>& default_palette) {
  auto mp = std::make_unique<Model>();
  Model& m = *mp;
  m.name = name;
  const std::string p = name + ".";
  const auto engine = declare_parameter<std::string>(p + "engine", "");
  m.ns = declare_parameter<std::string>(p + "ns", "");  // topics under ~/<ns>/
  m.every_n = int(declare_parameter<int64_t>(p + "every_n", 1));  // run on every n-th frame
  const double conf = declare_parameter<double>(p + "conf", 0.5);
  const double nms_iou = declare_parameter<double>(p + "nms_iou", 0.7);
  const auto classes = declare_parameter<std::vector<int64_t>>(p + "classes", std::vector<int64_t>{});
  m.mask_threshold = float(declare_parameter<double>(p + "mask_threshold", 0.5));
  m.mask_budget = size_t(declare_parameter<double>(p + "mask_budget_mb", 16.0) * (1 << 20));
  const auto resize = declare_parameter<std::string>(p + "resize", "u8");  // u8 | float
  m.publish_probs = declare_parameter<bool>(p + "publish_probs", true);
  auto palette = declare_parameter<std::vector<int64_t>>(p + "palette", default_palette);
  if (engine.empty()) throw std::invalid_argument("parameter " + p + "engine is not set");
  if (m.every_n < 1) throw std::invalid_argument(p + "every_n must be >= 1");
  if (resize != "u8" && resize != "float") throw std::invalid_argument(p + "resize must be u8 or float");
  if (!m.ns.empty() && m.ns.back() != '/') m.ns += '/';

  m.model = std::make_unique<dfine_seg::Model>(engine);
  m.info = m.model->info();
  m.model->set_resize(resize == "u8" ? DFINE_SEG_RESIZE_U8 : DFINE_SEG_RESIZE_FLOAT);
  m.model->set_conf(float(conf));
  m.model->set_nms_iou(float(nms_iou));
  if (!classes.empty()) m.model->set_classes(std::vector<int>(classes.begin(), classes.end()));
  m.slot = std::make_unique<dfine_seg::Slot>(*m.model);
  for (const auto& im : imgs_) m.slot->register_input(im);  // one CUDA graph per camera buffer
  const unsigned ev_flags = cuda_sync_ == "block" ? cudaEventBlockingSync : cudaEventDefault;
  CK(cudaEventCreateWithFlags(&m.ev_start, ev_flags));
  CK(cudaEventCreateWithFlags(&m.ev_done, ev_flags));
  const DfineSegInfo& in = m.info;

  // overlay colours: the palette parameter (3 values per class), else hues. Only sem_seg engines
  // with probs give their class count: otherwise the palette's size does, else 20 / 80 (COCO).
  const int given = palette.size() % 3 == 0 ? int(palette.size() / 3) : 0;
  m.ncls = (m.sem() && in.probs_c) ? in.probs_c : given ? given : m.sem() ? 20 : 80;
  if (given == m.ncls) {
    for (auto v : palette) m.palette.push_back(uint8_t(std::clamp<int64_t>(v, 0, 255)));
  } else {
    if (!given && !palette.empty())
      RCLCPP_WARN(get_logger(), "%s: palette has %zu values, not 3 per class: using hues", name.c_str(),
                  palette.size());
    else if (given)
      RCLCPP_WARN(get_logger(), "%s: palette has %zu values, need %d (3 per class): using hues",
                  name.c_str(), palette.size(), m.ncls * 3);
    m.palette = hue_palette(m.ncls);
  }

  std::string io;
  if (m.sem()) {
    if (!in.probs_c) m.publish_probs = false;
    for (auto& o : m.outs) {
      o.sem.header.frame_id = frame_id_;
      o.sem.height = uint32_t(in.sem_h);
      o.sem.width = uint32_t(in.sem_w);
      o.sem.encoding = "mono8";  // class ids
      o.sem.step = uint32_t(in.sem_w);
      o.sem.data.resize(size_t(in.sem_h) * in.sem_w);
      // The vectors aren't page-aligned, so a page can belong to two registrations; CUDA pins
      // it for each (checked on JetPack 7.2 and an x86 RTX 50xx driver, CUDA 12.8).
      o.sem_reg = dfine_seg::HostRegistration(o.sem.data.data(), o.sem.data.size());
      if (m.publish_probs) {
        o.probs.header.frame_id = frame_id_;
        o.probs.height = uint32_t(in.probs_h);
        o.probs.width = uint32_t(in.probs_w);
        o.probs.encoding = "32FC" + std::to_string(in.probs_c);  // HWC: a pixel's probs together
        o.probs.step = uint32_t(in.probs_w * in.probs_c * 4);
        o.probs.data.resize(size_t(in.probs_h) * in.probs_w * in.probs_c * 4);
        o.probs_reg = dfine_seg::HostRegistration(o.probs.data.data(), o.probs.data.size());
      }
    }
    m.sem_pub = create_publisher<sensor_msgs::msg::Image>("~/" + m.ns + "sem_seg", qos_);
    if (m.publish_probs)
      m.probs_pub = create_publisher<sensor_msgs::msg::Image>("~/" + m.ns + "sem_seg_probs", qos_);
    if (have_info_) {
      m.sem_info = info_msg_;  // same view, on the label grid
      const double sx = double(in.sem_w) / cam_w_, sy = double(in.sem_h) / cam_h_;
      auto& K = m.sem_info.k;
      auto& P = m.sem_info.p;
      K[0] *= sx, K[2] = (K[2] + 0.5) * sx - 0.5, K[4] *= sy, K[5] = (K[5] + 0.5) * sy - 0.5;
      P[0] *= sx, P[2] = (P[2] + 0.5) * sx - 0.5, P[3] *= sx;
      P[5] *= sy, P[6] = (P[6] + 0.5) * sy - 0.5, P[7] *= sy;
      m.sem_info.width = uint32_t(in.sem_w);
      m.sem_info.height = uint32_t(in.sem_h);
      m.have_sem_info = true;
      m.sem_info_pub =
          create_publisher<sensor_msgs::msg::CameraInfo>("~/" + m.ns + "sem_seg/camera_info", qos_);
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "sem_seg %dx%d%s", in.sem_w, in.sem_h,
                  in.probs_c ? (", probs " + std::to_string(in.probs_c) + "x" + std::to_string(in.probs_h) +
                                "x" + std::to_string(in.probs_w) + (m.publish_probs ? "" : " (not published)"))
                                   .c_str()
                             : ", no probs output");
    io = buf;
  } else {
    for (auto& o : m.outs) {
      o.dets = dfine_seg::HostBuffer(sizeof(DfineSegDets));
      if (in.num_kpts) o.kpts = dfine_seg::HostBuffer(size_t(in.max_det) * in.num_kpts * 16);
      if (in.task == DFINE_SEG_SEGMENT && m.mask_budget) {
        o.masks = dfine_seg::HostBuffer(m.mask_budget);
        o.crops.resize(size_t(in.max_det));
      }
    }
    m.dets_pub = create_publisher<Detections>("~/" + m.ns + "detections", qos_);
    io = "top " + std::to_string(in.max_det) +
         (in.num_kpts ? ", " + std::to_string(in.num_kpts) + " keypoints" : "") +
         (in.task == DFINE_SEG_SEGMENT ? ", masks " + std::to_string(in.mask_w) + "x" + std::to_string(in.mask_h) +
                                         " (budget " + std::to_string(m.mask_budget >> 20) + " MB)"
                                   : "");
  }
  RCLCPP_INFO(get_logger(), "model %s: %s, %s, input %dx%d, resize %s, every %d frame(s), topics ~/%s: %s",
              name.c_str(), engine.c_str(), task_name(in.task), in.in_w, in.in_h, resize.c_str(),
              m.every_n, m.ns.c_str(), io.c_str());
  models_.push_back(std::move(mp));
}

SegNode::~SegNode() { release(); }

// Stops the threads and frees everything; safe on a partly set up node.
void SegNode::release() {
  stop_threads();
  if (loop_th_.joinable()) loop_th_.join();
  if (pub_th_.joinable()) pub_th_.join();
  if (debug_th_.joinable()) debug_th_.join();
  cam_.close();
  if (stream_) cudaStreamSynchronize(stream_);
  models_.clear();  // slots (their graphs) before the frame buffers they read
  frames_.clear();
  imgs_.clear();
  dbg_rgb_ = dfine_seg::HostBuffer();
  if (ev_debug_) cudaEventDestroy(ev_debug_);
  ev_debug_ = nullptr;
  if (stream_) cudaStreamDestroy(stream_);
  stream_ = nullptr;
}

// Setting running_ under the mutex: a thread that has just seen it true is then already
// waiting when the notify comes, so the wake-up can't be lost.
void SegNode::stop_threads() {
  {
    std::lock_guard<std::mutex> lk(m_);
    running_ = false;
  }
  pub_cv_.notify_all();
  dbg_cv_.notify_all();
}

void SegNode::loop() {
  try {
    CK(cudaSetDevice(0));
    run();
  } catch (const std::exception& e) {
    RCLCPP_FATAL(get_logger(), "%s", e.what());
    stop_threads();
    rclcpp::shutdown();  // the process exits (launch respawns it); in a container, all of it
  }
}

void SegNode::run() {
  const bool live = file_.empty();
  const int64_t period_ns = int64_t(period_ms_ * 1e6);
  int64_t next_tick = mono_ns(), last_open_try = INT64_MIN / 2, last_frame = mono_ns();
  uint32_t last_seq = 0;
  bool have_seq = false, dumped = false, check_stamps = false;
  int seen = 0;
  uint64_t frame_no = 0;
  Window win;
  std::vector<dfine_seg::V4l2Camera::Buffer> bufs;
  const size_t page = size_t(sysconf(_SC_PAGESIZE));  // the mapping is whole pages
  for (auto& fb : frames_) bufs.push_back({fb.host(), (fb.size() + page - 1) / page * page});

  while (running_ && rclcpp::ok()) {
    dfine_seg::CameraFrame f;
    if (live) {
      if (!cam_.is_open()) {
        if (mono_ns() - last_open_try < 1000000000LL) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          continue;
        }
        last_open_try = mono_ns();
        try {
          cam_.open(device_, cam_w_, cam_h_, fps_, bufs);
          have_seq = false;
          check_stamps = true;
          last_frame = mono_ns();
          RCLCPP_INFO(get_logger(), "camera: %s, %dx%d YUYV at %d/%d fps, %u USERPTR buffers (GPU-mapped)",
                      cam_.card().c_str(), cam_w_, cam_h_, cam_.fps_num(), cam_.fps_den(), cam_.buffer_count());
        } catch (const std::exception& e) {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 10000, "camera: %s (retrying every second)", e.what());
          continue;
        }
      }
      try {
        if (!cam_.grab(f, 100)) {
          if (mono_ns() - last_frame > 2000000000LL) {
            RCLCPP_WARN(get_logger(), "no frame for 2 s: reopening the camera");
            cam_.close();
          }
          continue;
        }
      } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "camera: %s", e.what());
        cam_.close();
        continue;
      }
      last_frame = mono_ns();
      if (check_stamps) {  // stamps are meant to be the start of exposure
        check_stamps = false;
        const uint32_t fl = cam_.ts_flags();
        if ((fl & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC)
          RCLCPP_WARN(get_logger(), "camera timestamps are not CLOCK_MONOTONIC: stamping frames when they "
                                    "are dequeued (time_offset_ms can correct for the delay)");
        else if ((fl & V4L2_BUF_FLAG_TSTAMP_SRC_MASK) != V4L2_BUF_FLAG_TSTAMP_SRC_SOE)
          RCLCPP_WARN(get_logger(), "camera timestamps are the end of the frame, not the start of exposure "
                                    "(time_offset_ms can correct for the difference)");
      }
    } else {
      if (period_ns > 0) {
        next_tick += period_ns;
        const int64_t now = mono_ns();
        if (next_tick < now - period_ns) next_tick = now;  // fell behind: don't burst
        sleep_until_mono(next_tick);
      }
      f.index = 0;
      f.stamp_ns = mono_ns();  // stands in for the start of exposure
    }

    // ---- the models due on this frame, one after another; each hands off as soon as it is done
    const int64_t t_dq = mono_ns();
    const DfineSegImage& img = imgs_[size_t(f.index)];
    std_msgs::msg::Header h;
    h.frame_id = frame_id_;
    h.stamp = rclcpp::Time(f.stamp_ns + mono_to_real_ns() + int64_t(time_offset_ms_ * 1e6), RCL_SYSTEM_TIME);
    const bool record = ++seen > warmup_;
    bool dbg_img = false, dbg_ov = false;
    const bool dbg = debug_due(t_dq, dbg_img, dbg_ov);
    std::vector<size_t> due;
    for (size_t k = 0; k < models_.size(); ++k)
      if (frame_no % uint64_t(models_[k]->every_n) == 0) due.push_back(k);
    ++frame_no;
    DebugJob job;
    int64_t t_busy = 0;
    for (size_t i = 0; i < due.size(); ++i) {
      const size_t k = due[i];
      Model& m = *models_[k];
      const int o = free_out(m);
      run_model(m, img, o, h, f.stamp_ns, t_dq, record);
      if (!live && !dump_dir_.empty() && !dumped) {
        const std::string dir = models_.size() > 1 ? dump_dir_ + "/" + m.name : dump_dir_;
        std::filesystem::create_directories(dir);
        dump(dir, m, m.outs[size_t(o)], img);
      }
      if (i + 1 == due.size()) {
        // The GPU's last read of the frame: the preview image. Then the buffer goes back to the
        // driver before the last hand-off - re-queueing a USERPTR buffer pins its pages again,
        // which slows the publisher's serialization down when the two overlap (~0.2 ms).
        if (dbg) {
          dfine_seg::check(dfine_seg_resize_rgb(&img, dbg_rgb_.dev(), dbg_w_, dbg_h_, 0, stream_),
                           "dfine_seg_resize_rgb");
          CK(cudaEventRecord(ev_debug_, stream_));
          CK(cudaEventSynchronize(ev_debug_));
        }
        t_busy = mono_ns() - t_dq;
        requeue(f.index);
      }
      // hand the results to the publisher (and the overlay, which keeps them until drawn)
      {
        std::lock_guard<std::mutex> lk(m_);
        if (m.pub_pending >= 0 && record) ++m.pub_win.replaced;  // publisher behind: newest wins
        m.pub_pending = o;
        if (dbg && dbg_ov) {
          m.dbg_owned = o;
          job.outs.emplace_back(k, o);
        }
      }
      pub_cv_.notify_one();
    }
    dumped = dumped || (!dump_dir_.empty() && !due.empty());
    if (due.empty()) {
      if (dbg) {
        dfine_seg::check(dfine_seg_resize_rgb(&img, dbg_rgb_.dev(), dbg_w_, dbg_h_, 0, stream_),
                         "dfine_seg_resize_rgb");
        CK(cudaEventRecord(ev_debug_, stream_));
        CK(cudaEventSynchronize(ev_debug_));
      }
      requeue(f.index);
    }

    // ---- preview job
    if (dbg) {
      job.header = h;
      job.img = dbg_img;
      job.ov = dbg_ov;
      {
        std::lock_guard<std::mutex> lk(m_);
        dbg_job_ = std::move(job);
        dbg_pending_ = true;
      }
      dbg_cv_.notify_one();
      // a deadline, not "period since the last one": with frames 33 ms apart, the latter would
      // usually wait one frame too long (4.3 Hz for 5)
      const int64_t period = int64_t(1e9 / debug_rate_hz_);
      next_debug_ns_ += period;
      if (next_debug_ns_ <= t_dq) next_debug_ns_ = t_dq + period;  // first one, or after a pause
    }
    if (live) {
      const int64_t frame_ns = cam_.fps_num() > 0 ? int64_t(1e9) * cam_.fps_den() / cam_.fps_num() : 0;
      if (frame_ns > 0 && t_busy > frame_ns && seen > warmup_)
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000,
                             "this frame's models took %.1f ms, more than the camera's %.1f ms per frame: "
                             "frames are being skipped (raise a model's every_n?)",
                             double(t_busy) * 1e-6, double(frame_ns) * 1e-6);
    }

    // ---- stats
    int64_t gap = 0;  // frames the driver numbered but never delivered (no free buffer)
    if (live) {
      if (have_seq) gap = int64_t(f.sequence) - int64_t(last_seq) - 1 - f.drained - f.bad;
      last_seq = f.sequence;
      have_seq = true;
    }
    if (!record) continue;
    if (win.n == 0) win.t_first = t_dq;
    win.t_last = t_dq;
    ++win.n;
    win.drained += uint64_t(f.drained);
    win.bad += uint64_t(f.bad);
    if (gap > 0) win.seq_gaps += uint64_t(gap);
    win.exp_dq.add(double(t_dq - f.stamp_ns) * 1e-6);
    win.busy.add(double(t_busy) * 1e-6);
    const int window = bench_frames_ > 0 ? bench_frames_ : stats_every_ > 0 ? stats_every_ : 900;
    if (win.n < window) continue;
    if (bench_frames_ > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the last publish land
      summary("bench", win, live);
      stop_threads();
      rclcpp::shutdown();
      break;
    }
    if (stats_every_ > 0) summary("stats", win, live);
    else summary(nullptr, win, live);  // stats off: just keep the windows from growing
  }
}

// Gives a camera buffer back to the driver (no-op in file mode).
void SegNode::requeue(int index) {
  if (!file_.empty() || !cam_.is_open()) return;
  try {
    cam_.requeue(index);
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_logger(), "camera: %s", e.what());
    cam_.close();
  }
}

// One model on one frame, results into m.outs[o]; returns when they are in host memory.
void SegNode::run_model(Model& m, const DfineSegImage& img, int o, const std_msgs::msg::Header& h,
                        int64_t t_exposure, int64_t t_dq, bool record) {
  Out& out = m.outs[size_t(o)];
  const int64_t t_start = mono_ns();
  CK(cudaEventRecord(m.ev_start, stream_));
  m.slot->infer_async(img, stream_);  // the registered graph: prep + engine (+ post)
  if (m.sem()) {
    m.slot->write_sem(static_cast<uint8_t*>(out.sem_reg.dev()), stream_);
    if (m.publish_probs) m.slot->write_sem_probs(static_cast<float*>(out.probs_reg.dev()), true, stream_);
  } else {
    CK(cudaMemcpyAsync(out.dets.host(), m.slot->dets(), sizeof(DfineSegDets), cudaMemcpyDeviceToHost, stream_));
    if (m.info.num_kpts)
      CK(cudaMemcpyAsync(out.kpts.host(), m.slot->kpts(), out.kpts.size(), cudaMemcpyDeviceToHost, stream_));
  }
  CK(cudaEventRecord(m.ev_done, stream_));
  const int64_t t_launch = mono_ns();
  CK(cudaEventSynchronize(m.ev_done));
  if (m.info.task == DFINE_SEG_SEGMENT && m.mask_budget) {  // the crops need the boxes on the host
    const auto& d = *reinterpret_cast<const DfineSegDets*>(out.dets.host());
    out.n_masks = m.slot->crop_masks(d, d.count, m.mask_threshold, out.masks.dev(), out.masks.size(),
                                     out.crops.data(), stream_);
    if (out.n_masks < d.count)
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000,
                           "%s: %d of %d masks fit in mask_budget_mb (%.0f MB): the rest are not published",
                           m.name.c_str(), out.n_masks, d.count, double(m.mask_budget) / (1 << 20));
    CK(cudaEventRecord(m.ev_done, stream_));
    CK(cudaEventSynchronize(m.ev_done));
  }
  const int64_t t_ready = mono_ns();
  out.header = h;
  out.t_exposure = t_exposure;
  out.t_ready = t_ready;
  out.record = record;
  if (!record) return;
  float gpu_ms = 0;
  CK(cudaEventElapsedTime(&gpu_ms, m.ev_start, m.ev_done));
  m.win.gpu.add(gpu_ms);
  m.win.dq_ready.add(double(t_ready - t_dq) * 1e-6);
  m.win.exp_ready.add(double(t_ready - t_exposure) * 1e-6);
  m.win.launch.add(double(t_launch - t_start) * 1e-6);
}

// An out neither being published, waiting to be, nor drawn: with four there always is one.
int SegNode::free_out(const Model& m) {
  std::lock_guard<std::mutex> lk(m_);
  for (int i = 0; i < kOuts; ++i)
    if (i != m.pub_owned && i != m.pub_pending && i != m.dbg_owned) return i;
  throw std::logic_error("no free result buffer");
}

// Publishes the newest results of each model, oldest first. Each topic only while it has a
// subscriber: serializing costs ~0.3 ms per frame even with no reader (rosbag2 and Foxglove
// count as subscribers).
void SegNode::publisher() {
  for (;;) {
    std::unique_lock<std::mutex> lk(m_);
    Model* next = nullptr;
    pub_cv_.wait(lk, [&] {
      next = nullptr;
      for (auto& mp : models_)
        if (mp->pub_pending >= 0 &&
            (!next || mp->outs[size_t(mp->pub_pending)].t_ready < next->outs[size_t(next->pub_pending)].t_ready))
          next = mp.get();
      return next || !running_;
    });
    if (!running_) return;
    Model& m = *next;
    Out& out = m.outs[size_t(m.pub_pending)];
    m.pub_owned = m.pub_pending;
    m.pub_pending = -1;
    lk.unlock();

    try {
      publish(m, out);
    } catch (const std::exception& e) {  // e.g. an rmw error: drop this frame, keep going
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "publish: %s", e.what());
    }
    const int64_t t_pub = mono_ns();
    if (t_pub - out.t_ready > 20000000LL)
      RCLCPP_WARN(get_logger(), "publishing took %.1f ms (the camera loop kept going)",
                  double(t_pub - out.t_ready) * 1e-6);

    lk.lock();
    m.pub_owned = -1;
    if (out.record) {
      m.pub_win.ready_pub.add(double(t_pub - out.t_ready) * 1e-6);
      m.pub_win.exp_pub.add(double(t_pub - out.t_exposure) * 1e-6);
    }
  }
}

void SegNode::publish(Model& m, Out& out) {
  // ~/camera_info: once per frame, with the first of its results published (not always the
  // first model's: a newer frame can replace a model's pending results)
  if (info_pub_ && out.header.stamp != info_stamp_ && info_pub_->get_subscription_count()) {
    info_stamp_ = out.header.stamp;
    info_msg_.header = out.header;
    info_pub_->publish(info_msg_);
  }
  if (m.sem()) {
    if (m.sem_info_pub && m.sem_info_pub->get_subscription_count()) {
      m.sem_info.header = out.header;
      m.sem_info_pub->publish(m.sem_info);
    }
    if (m.sem_pub->get_subscription_count()) {
      out.sem.header = out.header;
      m.sem_pub->publish(out.sem);  // serialized before it returns: the out is free after
    }
    if (m.probs_pub && m.probs_pub->get_subscription_count()) {
      out.probs.header = out.header;
      m.probs_pub->publish(out.probs);
    }
    return;
  }
  if (!m.dets_pub->get_subscription_count()) return;
  const auto& d = *reinterpret_cast<const DfineSegDets*>(out.dets.host());
  const size_t n = size_t(std::max(d.count, 0));
  auto msg = std::make_unique<Detections>();
  msg->header = out.header;
  msg->boxes.assign(d.boxes, d.boxes + n * 4);
  msg->labels.assign(d.labels, d.labels + n);
  msg->scores.assign(d.scores, d.scores + n);
  msg->num_kpts = uint32_t(m.info.num_kpts);
  if (m.info.num_kpts) {
    const float* k = reinterpret_cast<const float*>(out.kpts.host());
    msg->kpts.assign(k, k + n * size_t(m.info.num_kpts) * 4);
  }
  if (m.info.task == DFINE_SEG_SEGMENT) {
    msg->mask_rois.resize(size_t(out.n_masks));
    msg->masks.resize(size_t(out.n_masks));
    for (int i = 0; i < out.n_masks; ++i) {
      const DfineSegMaskCrop& c = out.crops[size_t(i)];
      auto& roi = msg->mask_rois[size_t(i)];
      roi.x_offset = uint32_t(c.x);
      roi.y_offset = uint32_t(c.y);
      roi.width = uint32_t(c.w);
      roi.height = uint32_t(c.h);
      auto& im = msg->masks[size_t(i)];
      im.header = out.header;
      im.width = uint32_t(c.w);
      im.height = uint32_t(c.h);
      im.encoding = "mono8";  // 0 / 1
      im.step = uint32_t(c.w);
      const uint8_t* src = out.masks.host() + c.offset;
      im.data.assign(src, src + size_t(c.w) * c.h);
    }
  }
  m.dets_pub->publish(std::move(msg));
}

void SegNode::summary(const char* what, Window& w, bool live) {
  std::vector<PubWindow> pw(models_.size());
  {
    std::lock_guard<std::mutex> lk(m_);
    for (size_t k = 0; k < models_.size(); ++k) pw[k] = std::exchange(models_[k]->pub_win, PubWindow{});
  }
  std::vector<ModelWindow> mw(models_.size());
  for (size_t k = 0; k < models_.size(); ++k) mw[k] = std::exchange(models_[k]->win, ModelWindow{});
  const Window fw = std::exchange(w, Window{});
  if (!what) return;

  auto line = [&](const std::string& name, const Series& s) {
    if (s.v.empty()) return;
    RCLCPP_INFO(get_logger(), "  %-40s median %6.2f  p95 %6.2f  max %6.2f ms", name.c_str(), s.pct(50),
                s.pct(95), s.pct(100));
  };
  uint64_t replaced = 0;
  for (const auto& p : pw) replaced += p.replaced;
  const double secs = double(fw.t_last - fw.t_first) * 1e-9;
  RCLCPP_INFO(get_logger(),
              "%s: %d frames, %.2f fps, %lu older frames skipped, %lu missed by the driver, %lu bad, "
              "%lu results superseded before publishing",
              what, fw.n, secs > 0 ? (fw.n - 1) / secs : 0.0, (unsigned long)fw.drained,
              (unsigned long)fw.seq_gaps, (unsigned long)fw.bad, (unsigned long)replaced);
  if (live) line("exposure -> DQBUF", fw.exp_dq);
  const char* t0 = live ? "exposure" : "tick";
  for (size_t k = 0; k < models_.size(); ++k) {
    const std::string tag = models_.size() > 1 ? " [" + models_[k]->name + "]" : "";
    line("DQBUF -> results ready" + tag, mw[k].dq_ready);
    line(std::string(t0) + " -> results ready" + tag, mw[k].exp_ready);
    line("results ready -> published" + tag, pw[k].ready_pub);
    line(std::string(t0) + " -> published" + tag, pw[k].exp_pub);
    line("gpu: prep + engine + post" + tag, mw[k].gpu);
    line("cpu: launch" + tag, mw[k].launch);
  }
  if (models_.size() > 1) line("DQBUF -> all models done", fw.busy);
}

// Whether this frame feeds the preview topics: one is subscribed, it is due, and the encoder
// is free.
bool SegNode::debug_due(int64_t now, bool& img, bool& ov) {
  if (debug_rate_hz_ <= 0 || now < next_debug_ns_) return false;
  img = image_pub_->get_subscription_count() > 0;
  ov = overlay_pub_->get_subscription_count() > 0;
  if (!img && !ov) return false;
  std::lock_guard<std::mutex> lk(m_);
  return !dbg_pending_;  // only this thread sets it, so it stays false until the job is queued
}

void SegNode::debug_worker() {
  std::string err;
  std::vector<uint8_t> overlay;
  for (;;) {
    std::unique_lock<std::mutex> lk(m_);
    dbg_cv_.wait(lk, [this] { return dbg_pending_ || !running_; });
    if (!running_) return;
    const DebugJob job = dbg_job_;
    lk.unlock();

    // the loop synced the resize before queueing the job; the outs are held until released below
    auto publish = [&](const uint8_t* rgb, rclcpp::Publisher<sensor_msgs::msg::CompressedImage>& pub) {
      auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
      msg->header = job.header;
      msg->format = "jpeg";
      if (encode_jpeg(rgb, dbg_w_, dbg_h_, jpeg_quality_, msg->data, err)) pub.publish(std::move(msg));
      else RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 10000, "jpeg: %s", err.c_str());
    };
    try {
      if (job.img) publish(dbg_rgb_.host(), *image_pub_);
      if (job.ov) {
        overlay.assign(dbg_rgb_.host(), dbg_rgb_.host() + dbg_rgb_.size());
        for (const auto& [k, o] : job.outs) draw(overlay, *models_[k], models_[k]->outs[size_t(o)]);
        publish(overlay.data(), *overlay_pub_);
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 10000, "debug images: %s", e.what());
    }

    lk.lock();
    for (const auto& ko : job.outs) models_[ko.first]->dbg_owned = -1;
    dbg_pending_ = false;
  }
}

// One model's results over the preview image: sem_seg colours, or masks + boxes + keypoints.
void SegNode::draw(std::vector<uint8_t>& rgb, const Model& m, const Out& out) const {
  const int W = dbg_w_, H = dbg_h_;
  const float a = float(std::clamp(overlay_alpha_, 0.0, 1.0));
  auto colour = [&](int c) { return &m.palette[size_t(((c % m.ncls) + m.ncls) % m.ncls) * 3]; };
  auto blend = [&](int x, int y, const uint8_t* c, float alpha) {
    uint8_t* p = &rgb[(size_t(y) * W + x) * 3];
    for (int i = 0; i < 3; ++i) p[i] = uint8_t(float(p[i]) * (1.f - alpha) + float(c[i]) * alpha + 0.5f);
  };
  if (m.sem()) {  // nearest label for each preview pixel
    const int sw = m.info.sem_w, sh = m.info.sem_h;
    const uint8_t* lab = out.sem.data.data();
    for (int y = 0; y < H; ++y) {
      const int ly = std::min(int((y + 0.5) * sh / H), sh - 1);
      for (int x = 0; x < W; ++x) {
        const int lx = std::min(int((x + 0.5) * sw / W), sw - 1);
        const int l = lab[size_t(ly) * sw + lx];
        if (l != 255) blend(x, y, colour(l), a);  // 255: a class left out by `classes`
      }
    }
    return;
  }
  const auto& d = *reinterpret_cast<const DfineSegDets*>(out.dets.host());
  const double sx = double(W) / cam_w_, sy = double(H) / cam_h_;
  for (int i = 0; i < out.n_masks; ++i) {  // masks: nearest camera pixel within the crop
    const DfineSegMaskCrop& c = out.crops[size_t(i)];
    if (!c.w || !c.h) continue;
    const uint8_t* mk = out.masks.host() + c.offset;
    const int x0 = std::max(int(std::floor(c.x * sx)), 0), x1 = std::min(int(std::ceil((c.x + c.w) * sx)), W);
    const int y0 = std::max(int(std::floor(c.y * sy)), 0), y1 = std::min(int(std::ceil((c.y + c.h) * sy)), H);
    for (int y = y0; y < y1; ++y) {
      const int py = int((y + 0.5) / sy) - c.y;
      if (py < 0 || py >= c.h) continue;
      for (int x = x0; x < x1; ++x) {
        const int px = int((x + 0.5) / sx) - c.x;
        if (px >= 0 && px < c.w && mk[size_t(py) * c.w + px]) blend(x, y, colour(d.labels[i]), a);
      }
    }
  }
  for (int i = 0; i < d.count; ++i) {  // boxes, 2 px
    const float* b = &d.boxes[i * 4];
    const int x0 = std::clamp(int(b[0] * sx), 0, W - 1), x1 = std::clamp(int(b[2] * sx), 0, W - 1);
    const int y0 = std::clamp(int(b[1] * sy), 0, H - 1), y1 = std::clamp(int(b[3] * sy), 0, H - 1);
    const uint8_t* c = colour(d.labels[i]);
    for (int t = 0; t < 2; ++t) {
      for (int x = x0; x <= x1; ++x) blend(x, std::min(y0 + t, H - 1), c, 1.f), blend(x, std::max(y1 - t, 0), c, 1.f);
      for (int y = y0; y <= y1; ++y) blend(std::min(x0 + t, W - 1), y, c, 1.f), blend(std::max(x1 - t, 0), y, c, 1.f);
    }
  }
  if (m.info.num_kpts) {  // points with presence >= 0.5, 3x3
    static const uint8_t white[3] = {255, 255, 255};
    const float* k = reinterpret_cast<const float*>(out.kpts.host());
    for (int i = 0; i < d.count; ++i)
      for (int j = 0; j < m.info.num_kpts; ++j) {
        const float* p = &k[(size_t(i) * m.info.num_kpts + j) * 4];
        if (p[2] < 0.5f) continue;
        const int cx = int(p[0] * sx), cy = int(p[1] * sy);
        for (int y = cy - 1; y <= cy + 1; ++y)
          for (int x = cx - 1; x <= cx + 1; ++x)
            if (x >= 0 && x < W && y >= 0 && y < H) blend(x, y, white, 1.f);
      }
  }
}

// A model's tensors for this frame (file mode): dfine_seg_cam --dump's layouts, from the messages.
void SegNode::dump(const std::string& dir, Model& m, const Out& out, const DfineSegImage& img) {
  const DfineSegInfo& in = m.info;
  const size_t npix = size_t(in.in_h) * in.in_w;
  std::vector<float> input(npix * 3);
  CK(cudaMemcpy(input.data(), m.slot->input(), input.size() * 4, cudaMemcpyDeviceToHost));
  write_file(dir + "/input.f32", input.data(), input.size() * 4);  // [3, H, W]
  uint8_t* d_rgb = nullptr;
  CK(cudaMalloc(&d_rgb, npix * 3));
  std::vector<uint8_t> rgb(npix * 3);
  const int st = dfine_seg_resize_rgb(&img, d_rgb, in.in_w, in.in_h, 0, stream_);
  const cudaError_t ce =
      st == DFINE_SEG_OK ? cudaMemcpyAsync(rgb.data(), d_rgb, rgb.size(), cudaMemcpyDeviceToHost, stream_)
                         : cudaSuccess;
  cudaStreamSynchronize(stream_);
  cudaFree(d_rgb);
  dfine_seg::check(st, "dfine_seg_resize_rgb");
  CK(ce);
  write_file(dir + "/rgb_hwc.u8", rgb.data(), rgb.size());  // [H, W, 3]: the U8-mode network image
  if (m.sem()) {
    write_file(dir + "/labels.u8", out.sem.data.data(), out.sem.data.size());  // [H, W]
    if (in.probs_c) {
      std::vector<float> probs(size_t(in.probs_c) * in.probs_h * in.probs_w);
      CK(cudaMemcpy(probs.data(), m.slot->sem_probs(), probs.size() * 4, cudaMemcpyDeviceToHost));
      write_file(dir + "/probs.f32", probs.data(), probs.size() * 4);  // [C, h, w]
    }
    if (m.publish_probs) write_file(dir + "/probs_hwc.f32", out.probs.data.data(), out.probs.data.size());
  } else {
    const auto& d = *reinterpret_cast<const DfineSegDets*>(out.dets.host());
    const size_t n = size_t(d.count);
    write_file(dir + "/boxes.f32", d.boxes, n * 16);   // [N, 4] x1 y1 x2 y2, camera pixels
    write_file(dir + "/labels.i32", d.labels, n * 4);  // [N]
    write_file(dir + "/scores.f32", d.scores, n * 4);  // [N]
    if (in.num_kpts) write_file(dir + "/kpts.f32", out.kpts.host(), n * size_t(in.num_kpts) * 16);
    if (in.task == DFINE_SEG_SEGMENT) {
      std::vector<int64_t> c;  // [n_masks, 5]: x, y, w, h, offset into masks.u8
      size_t bytes = 0;
      for (int i = 0; i < out.n_masks; ++i) {
        const auto& k = out.crops[size_t(i)];
        c.insert(c.end(), {k.x, k.y, k.w, k.h, int64_t(k.offset)});
        bytes = std::max(bytes, k.offset + size_t(k.w) * k.h);
      }
      write_file(dir + "/crops.i64", c.data(), c.size() * 8);
      write_file(dir + "/masks.u8", out.masks.host(), bytes);
    }
  }
  RCLCPP_INFO(get_logger(), "dumped %s's first frame to %s", m.name.c_str(), dir.c_str());
}

}  // namespace dfine_seg_ros

RCLCPP_COMPONENTS_REGISTER_NODE(dfine_seg_ros::SegNode)
