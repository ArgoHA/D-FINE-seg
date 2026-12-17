// Minimal consumer of the core API: load an engine, run one image, print the detections
// (+ mask stats for segment, keypoints for kpts, class histogram for sem_seg).
//   dfine_seg_example model.engine frame.ppm [conf] [tile_px]
// tile_px > 0 runs tiled inference (tile_px square tiles, 0.2 overlap).
// PPM (P6) only, so the example needs no image library; produce one with
//   ffmpeg -i frame.jpg -pix_fmt rgb24 frame.ppm
#include <dfine_seg.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_ppm(const char* path, int& w, int& h) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + std::string(path));
  std::string magic;
  int maxv = 0;
  f >> magic >> w >> h >> maxv;
  if (magic != "P6" || maxv != 255) throw std::runtime_error("not an 8-bit P6 PPM");
  f.get();  // single whitespace before the pixel data
  std::vector<uint8_t> px((size_t)w * h * 3);
  f.read((char*)px.data(), px.size());
  if (!f) throw std::runtime_error("short read");
  return px;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.engine frame.ppm [conf] [tile_px]\n", argv[0]);
    return 2;
  }
  int w = 0, h = 0;
  std::vector<uint8_t> img;
  try {
    img = read_ppm(argv[2], w, h);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }

  DfineSegModel* m = dfine_seg_open(argv[1], 0);
  if (!m) {
    std::fprintf(stderr, "open failed: %s\n", dfine_seg_last_error());
    return 1;
  }
  const DfineSegInfo* info = dfine_seg_info(m);
  const char* task = info->task == DFINE_SEG_SEM_SEG   ? "sem_seg"
                     : info->task == DFINE_SEG_SEGMENT ? "segment"
                     : info->task == DFINE_SEG_KPTS    ? "kpts"
                                                   : "detect";
  std::printf("engine: %s, input %dx%d, top-K %d | image %dx%d\n", task, info->in_w, info->in_h,
              info->max_det, w, h);
  if (argc > 3) dfine_seg_set_conf(m, (float)atof(argv[3]));
  const int tile = argc > 4 ? atoi(argv[4]) : 0;

  // Tiled: the tiles are spread over DFINE_SEG_TILED_SLOTS slots; slot 0 holds the merged result.
  DfineSegSlot* slots[DFINE_SEG_TILED_SLOTS] = {};
  const int n_slots = tile > 0 ? DFINE_SEG_TILED_SLOTS : 1;
  for (int i = 0; i < n_slots; ++i)
    if (!(slots[i] = dfine_seg_slot_create(m))) {
      std::fprintf(stderr, "slot failed: %s\n", dfine_seg_last_error());
      dfine_seg_close(m);
      return 1;
    }
  DfineSegSlot* s = slots[0];
  DfineSegImage im{};  // the PPM's pixels, in host memory
  im.data = img.data();
  im.w = w;
  im.h = h;
  im.fmt = DFINE_SEG_RGB8;

  if (info->task == DFINE_SEG_SEM_SEG) {
    // The label map stays on the device (on the engine grid; tiled: stitched at the frame size
    // into a buffer of ours); copy it only because we want to print it.
    const int mh = tile > 0 ? h : info->sem_h, mw = tile > 0 ? w : info->sem_w;
    int32_t* stitched = nullptr;
    if (tile > 0) cudaMalloc(&stitched, (size_t)mh * mw * 4);
    DfineSegStatus st =
        tile > 0 ? dfine_seg_infer_tiled(m, slots, n_slots, &im, tile, tile, 0.2, nullptr, nullptr,
                                     stitched)
                 : dfine_seg_infer(m, s, &im, nullptr);
    if (st != DFINE_SEG_OK) {
      std::fprintf(stderr, "infer failed: %s\n", dfine_seg_last_error());
      return 1;
    }
    std::vector<int32_t> map((size_t)mh * mw);
    cudaMemcpy(map.data(), stitched ? stitched : dfine_seg_sem(s), map.size() * 4,
               cudaMemcpyDeviceToHost);
    cudaFree(stitched);
    std::vector<int> hist(256, 0);
    for (int32_t v : map)
      if (v >= 0 && v < 256) ++hist[v];
    std::printf("label map %dx%d, classes present:", mh, mw);
    for (int c = 0; c < 256; ++c)
      if (hist[c]) std::printf(" %d(%.1f%%)", c, 100.0 * hist[c] / map.size());
    std::printf("\n");
  } else {
    DfineSegDets d;
    const int nk = info->num_kpts;
    std::vector<float> kp((size_t)DFINE_SEG_MAX_DET * nk * 4);  // kpts engines: [count, nk, 4]
    DfineSegStatus st =
        tile > 0 ? dfine_seg_infer_tiled(m, slots, n_slots, &im, tile, tile, 0.2, &d,
                                     nk ? kp.data() : nullptr, nullptr)
                 : dfine_seg_infer(m, s, &im, &d);
    if (st != DFINE_SEG_OK) {
      std::fprintf(stderr, "infer failed: %s\n", dfine_seg_last_error());
      return 1;
    }
    std::printf("%d detections (boxes in image pixels)\n", d.count);
    for (int i = 0; i < d.count; ++i)
      std::printf("  cls %-3d %.3f  [%.1f %.1f %.1f %.1f]\n", d.labels[i], d.scores[i],
                  d.boxes[i * 4], d.boxes[i * 4 + 1], d.boxes[i * 4 + 2], d.boxes[i * 4 + 3]);
    // Masks stayed on the GPU. Ask for them only if you need them:
    if (info->task == DFINE_SEG_SEGMENT && d.count > 0) {
      uint8_t* dev = nullptr;
      cudaMalloc(&dev, (size_t)d.count * h * w);
      dfine_seg_upsample_masks(m, s, dev, d.count, h, w, 0.5f, 0);
      cudaStreamSynchronize(0);
      std::vector<uint8_t> mask((size_t)h * w);
      cudaMemcpy(mask.data(), dev, mask.size(), cudaMemcpyDeviceToHost);
      size_t on = 0;
      for (uint8_t v : mask) on += v;
      std::printf("  instance 0 mask: %zu/%zu px set at %dx%d\n", on, mask.size(), w, h);
      cudaFree(dev);
    }
    // Keypoints are already in image pixels; all points come back, presence is ours to judge.
    if (info->task == DFINE_SEG_KPTS && d.count > 0) {
      if (tile <= 0) dfine_seg_copy_kpts(s, kp.data(), d.count, 0);  // tiled: already on the host
      std::printf("  instance 0 keypoints (presence >= 0.5; * = occluded):\n   ");
      for (int j = 0; j < nk; ++j) {
        const float* p = &kp[(size_t)j * 4];
        if (p[2] >= 0.5f) std::printf(" %d:(%.1f,%.1f)%s", j, p[0], p[1], p[3] < 0.5f ? "*" : "");
      }
      std::printf("\n");
    }
  }

  for (int i = 0; i < n_slots; ++i) dfine_seg_slot_destroy(slots[i]);
  dfine_seg_close(m);
  return 0;
}
