// RGB -> JPEG with libjpeg-turbo, for the debug image topics (off the hot path).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace dfine_seg_ros {

// rgb: uint8 [h, w, 3]. Returns false (and sets err) on a libjpeg error; never exits.
bool encode_jpeg(const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out,
                 std::string& err);

}  // namespace dfine_seg_ros
