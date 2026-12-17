#include "jpeg.hpp"

#include <csetjmp>
#include <cstdio>  // jpeglib.h needs FILE
#include <cstdlib>

#include <jpeglib.h>

namespace dfine_seg_ros {
namespace {

struct ErrMgr {
  jpeg_error_mgr pub;
  jmp_buf jb;
  char msg[JMSG_LENGTH_MAX];
};

void on_error(j_common_ptr c) {  // libjpeg's default would exit() the process
  auto* e = reinterpret_cast<ErrMgr*>(c->err);
  (*c->err->format_message)(c, e->msg);
  longjmp(e->jb, 1);
}

// Only plain C state between setjmp and longjmp: no destructors to skip.
bool encode_c(const uint8_t* rgb, int w, int h, int quality, unsigned char** buf,
              unsigned long* size, char* err) {
  jpeg_compress_struct c;
  ErrMgr e;
  c.err = jpeg_std_error(&e.pub);
  e.pub.error_exit = on_error;
  e.msg[0] = 0;
  if (setjmp(e.jb)) {
    jpeg_destroy_compress(&c);
    for (int i = 0; i < JMSG_LENGTH_MAX && (err[i] = e.msg[i]); ++i) {
    }
    return false;
  }
  jpeg_create_compress(&c);
  jpeg_mem_dest(&c, buf, size);
  c.image_width = JDIMENSION(w);
  c.image_height = JDIMENSION(h);
  c.input_components = 3;
  c.in_color_space = JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_set_quality(&c, quality, TRUE);
  jpeg_start_compress(&c, TRUE);
  while (c.next_scanline < c.image_height) {
    JSAMPROW row = const_cast<JSAMPROW>(rgb + size_t(c.next_scanline) * w * 3);
    jpeg_write_scanlines(&c, &row, 1);
  }
  jpeg_finish_compress(&c);
  jpeg_destroy_compress(&c);
  return true;
}

}  // namespace

bool encode_jpeg(const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out,
                 std::string& err) {
  unsigned char* buf = nullptr;
  unsigned long size = 0;
  char msg[JMSG_LENGTH_MAX] = {0};
  const bool ok = encode_c(rgb, w, h, quality, &buf, &size, msg);
  if (ok) out.assign(buf, buf + size);
  else err = msg;
  free(buf);
  return ok;
}

}  // namespace dfine_seg_ros
