#include <cmath>
#include <cstdio>
#include <cstring>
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
  const unsigned int png_transforms =
      PNG_TRANSFORM_PACKING | PNG_TRANSFORM_EXPAND | PNG_TRANSFORM_STRIP_16;
  png_read_png(png_ptr, info_ptr, png_transforms, NULL);
  png_bytep* row_pointers = png_get_rows(png_ptr, info_ptr);
  const int xsize = png_get_image_width(png_ptr, info_ptr);
  const int ysize = png_get_image_height(png_ptr, info_ptr);
  const int components = png_get_channels(png_ptr, info_ptr);
  *rgb = CreatePlanes<uint8_t>(xsize, ysize, 3);
  if (components >= 3) {
    for (int y = 0; y < ysize; ++y) {
      const uint8_t* row = row_pointers[y];
      uint8_t* row0 = (*rgb)[0].Row(y);
      uint8_t* row1 = (*rgb)[1].Row(y);
      uint8_t* row2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xsize; ++x) {
        row0[x] = row[3 * x + 0];
        row1[x] = row[3 * x + 1];
        row2[x] = row[3 * x + 2];
      }
    }
  } else {
    for (int y = 0; y < ysize; ++y) {
      const uint8_t* row = row_pointers[y];
      uint8_t* row0 = (*rgb)[0].Row(y);
      uint8_t* row1 = (*rgb)[1].Row(y);
      uint8_t* row2 = (*rgb)[2].Row(y);
      for (int x = 0; x < xsize; ++x) {
        row0[x] = row1[x] = row2[x] = row[x];
      }
    }
  }
  png_destroy_read_struct(&png_ptr, &info_ptr, NULL);
  return true;
}

const double* NewSrgbToLinearTable() {
  double* table = new double[256];
  for (int i = 0; i < 256; ++i) {
    const double srgb = i / 255.0;
    table[i] = 255.0 * (srgb <= 0.04045 ? srgb / 12.92
                       : std::pow((srgb + 0.055) / 1.055, 2.4));
  }
  return table;
}

void FromSrgbToLinear(const std::vector<Image8>& rgb,
                      std::vector<ImageF>& linear) {
  const size_t xsize = rgb[0].xsize();
  const size_t ysize = rgb[0].ysize();
  static const double* const kSrgbToLinearTable = NewSrgbToLinearTable();
  for (int c = 0; c < 3; c++) {
    linear.push_back(ImageF(xsize, ysize));
    for (int y = 0; y < ysize; ++y) {
      const uint8_t* row_rgb = rgb[c].Row(y);
      float* row_linear = linear[c].Row(y);
      for (size_t x = 0; x < xsize; x++) {
        row_linear[x] = kSrgbToLinearTable[row_rgb[x]];
      }
    }
  }
}

}  // namespace
}  // namespace butteraugli

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "Usage: %s <image1.png> <image2.png>\n", argv[0]);
    return 1;
  }

  // Read images
  std::vector<butteraugli::Image8> rgb1, rgb2;
  FILE* f1 = fopen(argv[1], "rb");
  FILE* f2 = fopen(argv[2], "rb");
  if (!f1 || !f2) {
    fprintf(stderr, "Cannot open images\n");
    return 1;
  }
  if (!butteraugli::ReadPNG(f1, &rgb1) ||
      !butteraugli::ReadPNG(f2, &rgb2)) {
    fprintf(stderr, "Cannot read PNG\n");
    return 1;
  }
  fclose(f1);
  fclose(f2);

  // Convert to linear
  std::vector<butteraugli::ImageF> linear1, linear2;
  butteraugli::FromSrgbToLinear(rgb1, linear1);
  butteraugli::FromSrgbToLinear(rgb2, linear2);

  const size_t xsize = linear1[0].xsize();
  const size_t ysize = linear1[0].ysize();
  printf("Image size: %zu x %zu\n", xsize, ysize);

  // ===== Single thread =====
  butteraugli::ImageF diffmap1;
  double score1;
  butteraugli::ButteraugliDiffmap(linear1, linear2, 1.0, diffmap1);
  score1 = butteraugli::ButteraugliScoreFromDiffmap(diffmap1);

  // Find hotspot coordinates for single thread
  size_t hot_x1 = 0, hot_y1 = 0;
  float hot_val1 = 0.0f;
  for (size_t y = 0; y < ysize; ++y) {
    const float* row = diffmap1.Row(y);
    for (size_t x = 0; x < xsize; ++x) {
      if (row[x] > hot_val1) {
        hot_val1 = row[x];
        hot_x1 = x;
        hot_y1 = y;
      }
    }
  }

  printf("\n=== Single Thread ===\n");
  printf("Score: %.12f\n", score1);
  printf("Hotspot: (%zu, %zu) = %.12f\n", hot_x1, hot_y1, hot_val1);

  // ===== 4 threads =====
  butteraugli::ImageF diffmap4;
  double score4;
  butteraugli::ButteraugliDiffmapMt(linear1, linear2, 1.0, diffmap4, 4);
  score4 = butteraugli::ButteraugliScoreFromDiffmapMt(diffmap4, 4);

  size_t hot_x4 = 0, hot_y4 = 0;
  float hot_val4 = 0.0f;
  for (size_t y = 0; y < ysize; ++y) {
    const float* row = diffmap4.Row(y);
    for (size_t x = 0; x < xsize; ++x) {
      if (row[x] > hot_val4) {
        hot_val4 = row[x];
        hot_x4 = x;
        hot_y4 = y;
      }
    }
  }

  printf("\n=== 4 Threads ===\n");
  printf("Score: %.12f\n", score4);
  printf("Hotspot: (%zu, %zu) = %.12f\n", hot_x4, hot_y4, hot_val4);

  // ===== Max pixel error between diffmaps =====
  float max_err = 0.0f;
  size_t max_err_x = 0, max_err_y = 0;
  for (size_t y = 0; y < ysize; ++y) {
    const float* row1 = diffmap1.Row(y);
    const float* row4 = diffmap4.Row(y);
    for (size_t x = 0; x < xsize; ++x) {
      float err = fabs(row1[x] - row4[x]);
      if (err > max_err) {
        max_err = err;
        max_err_x = x;
        max_err_y = y;
      }
    }
  }

  printf("\n=== Comparison ===\n");
  printf("Score delta: %e\n", fabs(score1 - score4));
  printf("Hotspot coord match: %s\n",
         (hot_x1 == hot_x4 && hot_y1 == hot_y4) ? "YES" : "NO");
  printf("Max pixel error: %e at (%zu, %zu)\n", max_err, max_err_x, max_err_y);
  printf("Hotspot value delta: %e\n", fabs(hot_val1 - hot_val4));

  if (max_err > 1e-6) {
    printf("\n*** FAIL: Results differ between thread counts! ***\n");
    return 1;
  }
  printf("\n*** PASS: Results are thread-count invariant ***\n");
  return 0;
}
