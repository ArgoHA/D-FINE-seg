// Subscribes to a topic of the node and reports header.stamp -> arrival latency and the arrival
// rate, i.e. what a downstream node in another process sees (exposure -> its callback, since the
// stamps are the camera's start of exposure).
//   ros2 run dfine_seg_ros latency_probe --ros-args -p topic:=/dfine_seg/sem_seg -p count:=300
//   ros2 run dfine_seg_ros latency_probe --ros-args -p topic:=/dfine_seg/detections -p type:=detections
#include <time.h>

#include <algorithm>
#include <dfine_seg_msgs/msg/detections.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <string>
#include <vector>

namespace {

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const double k = (v.size() - 1) * p / 100.0;
  const size_t f = size_t(k), c = std::min(f + 1, v.size() - 1);
  return v[f] + (v[c] - v[f]) * (k - double(f));
}

int64_t realtime_ns() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

std::string describe(const sensor_msgs::msg::Image& m) {
  return std::to_string(m.width) + "x" + std::to_string(m.height) + " " + m.encoding;
}
std::string describe(const dfine_seg_msgs::msg::Detections& m) {
  return std::to_string(m.scores.size()) + " detections, " + std::to_string(m.masks.size()) + " masks";
}

class LatencyProbe : public rclcpp::Node {
 public:
  LatencyProbe() : rclcpp::Node("latency_probe") {
    const auto topic = declare_parameter<std::string>("topic", "/dfine_seg/sem_seg");
    const auto type = declare_parameter<std::string>("type", "image");  // image | detections
    count_ = int(declare_parameter<int64_t>("count", 300));
    windows_ = int(declare_parameter<int64_t>("windows", 0));  // > 0: exit after this many reports
    const bool reliable = declare_parameter<bool>("reliable", false);
    const rclcpp::QoS qos = reliable ? rclcpp::QoS(rclcpp::KeepLast(2)).reliable()
                                     : rclcpp::QoS(rclcpp::SensorDataQoS());
    if (type == "image")
      image_sub_ = create_subscription<sensor_msgs::msg::Image>(
          topic, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr m) { on_msg(*m); });
    else if (type == "detections")
      dets_sub_ = create_subscription<dfine_seg_msgs::msg::Detections>(
          topic, qos, [this](dfine_seg_msgs::msg::Detections::ConstSharedPtr m) { on_msg(*m); });
    else
      throw std::invalid_argument("type must be image or detections");
    RCLCPP_INFO(get_logger(), "listening on %s (%s)", topic.c_str(), type.c_str());
  }

  // On exit: the messages since the last report (a topic can send fewer than count, e.g. every_n).
  void flush() {
    if (!lat_.empty()) report();
  }

 private:
  template <class Msg>
  void on_msg(const Msg& m) {
    const int64_t now = realtime_ns();
    const int64_t stamp = int64_t(m.header.stamp.sec) * 1000000000LL + m.header.stamp.nanosec;
    if (lat_.empty()) t0_ = now;
    t1_ = now;
    last_ = describe(m);
    lat_.push_back(double(now - stamp) * 1e-6);
    if (int(lat_.size()) < count_) return;
    report();
    if (windows_ > 0 && ++done_ >= windows_) rclcpp::shutdown();
  }

  void report() {
    const double secs = double(t1_ - t0_) * 1e-9;
    RCLCPP_INFO(get_logger(), "%zu msgs (last: %s), %.2f Hz: stamp -> callback median %.2f  p95 %.2f  max %.2f ms",
                lat_.size(), last_.c_str(), secs > 0 ? (lat_.size() - 1) / secs : 0.0, pct(lat_, 50),
                pct(lat_, 95), pct(lat_, 100));
    lat_.clear();
  }

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<dfine_seg_msgs::msg::Detections>::SharedPtr dets_sub_;
  std::vector<double> lat_;
  std::string last_;
  int64_t t0_ = 0, t1_ = 0;
  int count_ = 300, windows_ = 0, done_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto probe = std::make_shared<LatencyProbe>();
  rclcpp::spin(probe);  // until count * windows messages, or SIGINT / SIGTERM
  probe->flush();
  rclcpp::shutdown();
  return 0;
}
