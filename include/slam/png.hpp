#pragma once

// Minimal PNG decoder (standard library only): grey, RGB, grey+alpha and RGBA images with 8 or 16 bits per
// sample, no interlacing. Used to read the RGB and 16-bit depth images of an RGB-D sequence.

#include <cstdint>
#include <string>
#include <vector>

namespace slam {

struct PngImage {
  int width = 0, height = 0;
  int channels = 0;   // samples per pixel (1, 2, 3 or 4)
  int bit_depth = 0;  // 8 or 16
  std::vector<uint16_t> samples;  // row-major, interleaved
};

bool DecodePng(const std::vector<uint8_t> &bytes, PngImage &out, std::string *error = nullptr);
bool LoadPng(const std::string &path, PngImage &out, std::string *error = nullptr);

}  // namespace slam
