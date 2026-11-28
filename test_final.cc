#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "butteraugli/butteraugli.h"

extern "C" {
#include "png.h"
}

namespace butteraugli {
namespace {

bool ReadPNG(FILE* f, std::vector<Image8>* rgb) {
  png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, 0, 0, 0);
  if (!p) return false;
  png_infop info = png_create_info_struct(p);
  if (!info) { png_destroy_read_struct(&p, 0, 0); return false; }
  if (setjmp(png_jmpbuf(p))) { png_destroy_read_struct(&p, &info, 0); return false; }
  rewind(f); png_init_io(p, f);
  png_read_png(p, info, PNG_TRANSFORM_PACKING|PNG_TRANSFORM_EXPAND|PNG_TRANSFORM_STRIP_16, 0);
  png_bytep* rows = png_get_rows(p, info);
  int xs = png_get_image_width(p, info), ys = png_get_image_height(p, info);
  int comp = png_get_channels(p, info);
  *rgb = CreatePlanes<uint8_t>(xs, ys, 3);
  if (comp >= 3) {
    for (int y = 0; y < ys; ++y) {
      const uint8_t* r = rows[y];
      uint8_t* r0 = (*rgb)[0].Row(y);
      uint8_t* r1 = (*rgb)[1].Row(y);
      uint8_t* r2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xs; ++x) {
        r0[x] = r[3*x+0]; r1[x] = r[3*x+1]; r2[x] = r[3*x+2];
      }
    }
  } else {
    for (int y = 0; y < ys; ++y) {
      const uint8_t* r = rows[y];
      uint8_t* r0 = (*rgb)[0].Row(y);
      uint8_t* r1 = (*rgb)[1].Row(y);
      uint8_t* r2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xs; ++x) {
        r0[x] = r1[x] = r2[x] = r[x];
      }
    }
  }
  png_destroy_read_struct(&p, &info, 0);
  return true;
}

const double* Tbl() {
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

void ToLin(const std::vector<Image8>& rgb, std::vector<ImageF>& lin) {
  size_t xs = rgb[0].xsize(), ys = rgb[0].ysize();
  const double* tbl = Tbl();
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

struct Result {
  double score; size_t hx, hy; float hv; float max_err; bool coord_match;
};

Result test(const char* f1, const char* f2) {
  using namespace butteraugli;
  std::vector<Image8> rgb1, rgb2;
  FILE* p1 = fopen(f1, "rb");
  FILE* p2 = fopen(f2, "rb");
  ReadPNG(p1, &rgb1);
  ReadPNG(p2, &rgb2);
  fclose(p1); fclose(p2);

  std::vector<ImageF> lin1, lin2;
  ToLin(rgb1, lin1);
  ToLin(rgb2, lin2);
  size_t xs = lin1[0].xsize(), ys = lin1[0].ysize();

  ImageF dm1; double sc1;
  ButteraugliInterface(lin1, lin2, 1.0, dm1, sc1);

  size_t hx1 = 0, hy1 = 0; float hv1 = 0;
  for (size_t y = 0; y < ys; ++y) {
    const float* r = dm1.Row(y);
    for (size_t x = 0; x < xs; ++x)
      if (r[x] > hv1) { hv1 = r[x]; hx1 = x; hy1 = y; }
  }

  ImageF dm4; double sc4;
  ButteraugliDiffmapMt(lin1, lin2, 1.0, dm4, 4);
  sc4 = ButteraugliScoreFromDiffmapMt(dm4, 4);

  size_t hx4 = 0, hy4 = 0; float hv4 = 0;
  for (size_t y = 0; y < ys; ++y) {
    const float* r = dm4.Row(y);
    for (size_t x = 0; x < xs; ++x)
      if (r[x] > hv4) { hv4 = r[x]; hx4 = x; hy4 = y; }
  }

  float max_err = 0;
  for (size_t y = 0; y < ys; ++y) {
    const float* r1 = dm1.Row(y);
    const float* r4 = dm4.Row(y);
    for (size_t x = 0; x < xs; ++x) {
      float e = fabs(r1[x] - r4[x]);
      if (e > max_err) max_err = e;
    }
  }

  Result r;
  r.score = sc1; r.hx = hx1; r.hy = hy1; r.hv = hv1;
  r.max_err = max_err;
  r.coord_match = (hx1 == hx4 && hy1 == hy4);
  return r;
}

int main() {
  const char* pairs[][2] = {
    {"test_17x17_a.png", "test_17x17_b.png"},
    {"test_33x33_a.png", "test_33x33_b.png"},
    {"test_35x35_a.png", "test_35x35_b.png"},
    {"test_50x50_a.png", "test_50x50_b.png"},
    {"test_67x67_a.png", "test_67x67_b.png"},
    {"test_129x127_a.png", "test_129x127_b.png"},
    {"test_255x257_a.png", "test_255x257_b.png"},
    {"test_gradient_a.png", "test_gradient_b.png"},
    {"test_identical_a.png", "test_identical_b.png"},
  };
  const char* names[] = {
    "17x17", "33x33", "35x35", "50x50", "67x67",
    "129x127", "255x257", "257x255", "identical"
  };

  printf("=== Butteraugli Multi-Thread Consistency Report ===\n\n");

  bool all_ok = true;
  for (int i = 0; i < 9; ++i) {
    Result r = test(pairs[i][0], pairs[i][1]);
    printf("%-12s score=%.10f hotspot=(%zu,%zu)=%.6f max_err=%.2e coord_match=%s\n",
           names[i], r.score, r.hx, r.hy, r.hv, r.max_err,
           r.coord_match ? "YES" : "NO");
    if (r.max_err > 1e-6 || !r.coord_match) all_ok = false;
  }

  printf("\n=== %s ===\n", all_ok ?
    "ALL PASS: Thread-count invariant" :
    "FAILURES DETECTED");
  return all_ok ? 0 : 1;
}
