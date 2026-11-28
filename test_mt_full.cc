#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "butteraugli/butteraugli.h"

extern "C" {
#include "png.h"
}

namespace butteraugli {
namespace {

bool ReadPNG(FILE* f, std::vector<Image8>* rgb) {
  png_structp png_ptr =
      png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  if (!png_ptr) return false;
  png_infop info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    png_destroy_read_struct(&png_ptr, NULL, NULL);
    return false;
  }
  if (setjmp(png_jmpbuf(png_ptr)) != 0) {
    png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
    return false;
  }
  rewind(f);
  png_init_io(png_ptr, f);
  png_read_png(png_ptr, info_ptr,
      PNG_TRANSFORM_PACKING | PNG_TRANSFORM_EXPAND | PNG_TRANSFORM_STRIP_16, NULL);
  png_bytep* row_pointers = png_get_rows(png_ptr, info_ptr);
  const int xsize = png_get_image_width(png_ptr, info_ptr);
  const int ysize = png_get_image_height(png_ptr, info_ptr);
  const int components = png_get_channels(png_ptr, info_ptr);
  *rgb = CreatePlanes<uint8_t>(xsize, ysize, 3);
  if (components >= 3) {
    for (int y = 0; y < ysize; ++y) {
      const uint8_t* row = row_pointers[y];
      uint8_t* r0 = (*rgb)[0].Row(y);
      uint8_t* r1 = (*rgb)[1].Row(y);
      uint8_t* r2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xsize; ++x) {
        r0[x] = row[3*x+0]; r1[x] = row[3*x+1]; r2[x] = row[3*x+2];
      }
    }
  } else {
    for (int y = 0; y < ysize; ++y) {
      const uint8_t* row = row_pointers[y];
      uint8_t* r0 = (*rgb)[0].Row(y);
      uint8_t* r1 = (*rgb)[1].Row(y);
      uint8_t* r2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xsize; ++x) {
        r0[x] = r1[x] = r2[x] = row[x];
      }
    }
  }
  png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
  return true;
}

const double* SrgbTable() {
  static double* t = nullptr;
  if (!t) {
    t = new double[256];
    for (int i = 0; i < 256; ++i) {
      double s = i / 255.0;
      t[i] = 255.0 * (s <= 0.04045 ? s/12.92 : pow((s+0.055)/1.055, 2.4));
    }
  }
  return t;
}

void ToLinear(const std::vector<Image8>& rgb, std::vector<ImageF>& lin) {
  size_t xs = rgb[0].xsize(), ys = rgb[0].ysize();
  const double* tbl = SrgbTable();
  for (int c = 0; c < 3; c++) {
    lin.push_back(ImageF(xs, ys));
    for (int y = 0; y < ys; ++y) {
      const uint8_t* r = rgb[c].Row(y);
      float* l = lin[c].Row(y);
      for (size_t x = 0; x < xs; x++) l[x] = tbl[r[x]];
    }
  }
}

}  // namespace
}  // namespace butteraugli

void compare(const char* label,
             const std::vector<butteraugli::ImageF>& a,
             const std::vector<butteraugli::ImageF>& b,
             int thread_count) {
  size_t xs = a[0].xsize(), ys = a[0].ysize();

  butteraugli::ImageF dm;
  double sc;
  butteraugli::ButteraugliDiffmapMt(a, b, 1.0, dm, thread_count);
  sc = butteraugli::ButteraugliScoreFromDiffmapMt(dm, thread_count);

  size_t hx = 0, hy = 0;
  float hv = 0;
  for (size_t y = 0; y < ys; ++y) {
    const float* row = dm.Row(y);
    for (size_t x = 0; x < xs; ++x) {
      if (row[x] > hv) { hv = row[x]; hx = x; hy = y; }
    }
  }

  printf("  %-12s threads=%-3d score=%.10f hotspot=(%zu,%zu)=%.10f\n",
         label, thread_count, sc, hx, hy, hv);
}

void test_pair(const char* label, const char* f1, const char* f2) {
  std::vector<butteraugli::Image8> rgb1, rgb2;
  FILE* p1 = fopen(f1, "rb");
  FILE* p2 = fopen(f2, "rb");
  if (!p1 || !p2) { printf("Cannot open %s/%s\n", f1, f2); return; }
  butteraugli::ReadPNG(p1, &rgb1);
  butteraugli::ReadPNG(p2, &rgb2);
  fclose(p1); fclose(p2);

  std::vector<butteraugli::ImageF> lin1, lin2;
  butteraugli::ToLinear(rgb1, lin1);
  butteraugli::ToLinear(rgb2, lin2);

  compare(label, lin1, lin2, 1);
  compare(label, lin1, lin2, 4);

  // Verify invariance
  butteraugli::ImageF dm1, dm4;
  butteraugli::ButteraugliDiffmapMt(lin1, lin2, 1.0, dm1, 1);
  butteraugli::ButteraugliDiffmapMt(lin1, lin2, 1.0, dm4, 4);

  size_t xs = lin1[0].xsize(), ys = lin1[0].ysize();
  float max_err = 0;
  for (size_t y = 0; y < ys; ++y) {
    const float* r1 = dm1.Row(y);
    const float* r4 = dm4.Row(y);
    for (size_t x = 0; x < xs; ++x) {
      float e = fabs(r1[x] - r4[x]);
      if (e > max_err) max_err = e;
    }
  }
  printf("  %-12s max_pixel_error=%.6e %s\n", label, max_err,
         max_err < 1e-6 ? "OK" : "FAIL");
}

int main() {
  printf("=== Multi-thread consistency test ===\n\n");

  test_pair("gradient", "test_gradient_a.png", "test_gradient_b.png");
  test_pair("identical", "test_identical_a.png", "test_identical_b.png");

  printf("\n=== Done ===\n");
  return 0;
}
