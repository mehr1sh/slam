#include "slam/features.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace slam {

namespace {

constexpr int kFastBorder = 16;        // no keypoint closer than this to the image edge (> BRIEF patch radius)
constexpr int kFastArcLength = 9;      // FAST-9: 9 contiguous brighter or darker circle pixels
constexpr int kOrientationRadius = 15;
constexpr int kBriefTests = 256;
constexpr int kBriefPatchRadius = 15;
constexpr uint32_t kBriefSeed = 0x5B21EFu;

// The 16 pixels of the Bresenham circle of radius 3, clockwise from 12 o'clock.
const int kFastCircle[16][2] = {{0, -3}, {1, -3},  {2, -2},  {3, -1},  {3, 0},  {3, 1},  {2, 2},  {1, 3},
                                {0, 3},  {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3}};

// ---------------------------------------------------------------------------------------------------------
// Image pyramid

// Bilinear resampling with pixel-centre alignment: dst(x, y) = src((x + 0.5) * rx - 0.5, (y + 0.5) * ry - 0.5).
GrayImage ResizeBilinear(const GrayImage &src, int width, int height) {
  const double rx = double(src.width) / width, ry = double(src.height) / height;
  GrayImage dst(width, height);
  for (int y = 0; y < height; ++y) {
    const double fy = std::clamp((y + 0.5) * ry - 0.5, 0.0, double(src.height - 1));
    const int y0 = int(fy), y1 = std::min(y0 + 1, src.height - 1);
    const double wy = fy - y0;
    for (int x = 0; x < width; ++x) {
      const double fx = std::clamp((x + 0.5) * rx - 0.5, 0.0, double(src.width - 1));
      const int x0 = int(fx), x1 = std::min(x0 + 1, src.width - 1);
      const double wx = fx - x0;
      const double v = (1 - wy) * ((1 - wx) * src.at(x0, y0) + wx * src.at(x1, y0)) +
                       wy * ((1 - wx) * src.at(x0, y1) + wx * src.at(x1, y1));
      dst.at(x, y) = uint8_t(std::clamp(std::lround(v), 0L, 255L));
    }
  }
  return dst;
}

// ---------------------------------------------------------------------------------------------------------
// FAST corners

bool IsFastCorner(const GrayImage &img, int x, int y, int threshold) {
  const int centre = img.at(x, y);
  int sign[16];  // +1 brighter, -1 darker, 0 similar
  for (int i = 0; i < 16; ++i) {
    const int v = img.at(x + kFastCircle[i][0], y + kFastCircle[i][1]);
    sign[i] = v > centre + threshold ? 1 : (v < centre - threshold ? -1 : 0);
  }
  for (int s : {1, -1}) {
    int run = 0;
    for (int k = 0; k < 32; ++k) {  // two laps so that runs wrapping around the circle are found
      run = sign[k & 15] == s ? run + 1 : 0;
      if (run >= kFastArcLength) return true;
    }
  }
  return false;
}

// Corner score: the larger of the summed excess brightness and summed excess darkness over the circle.
int FastScore(const GrayImage &img, int x, int y, int threshold) {
  const int centre = img.at(x, y);
  int bright = 0, dark = 0;
  for (int i = 0; i < 16; ++i) {
    const int v = img.at(x + kFastCircle[i][0], y + kFastCircle[i][1]);
    if (v > centre + threshold) bright += v - centre - threshold;
    else if (v < centre - threshold) dark += centre - v - threshold;
  }
  return std::max(bright, dark);
}

struct Corner {
  int x = 0, y = 0, score = 0;
};

// FAST corners with 3x3 non-maximum suppression, sorted by (score desc, y asc, x asc).
std::vector<Corner> DetectFast(const GrayImage &img, int threshold) {
  const int b = kFastBorder, W = img.width, H = img.height;
  std::vector<Corner> corners;
  if (W <= 2 * b || H <= 2 * b) return corners;
  std::vector<int> score(size_t(W) * H, 0);  // 0 = not a corner
  for (int y = b; y < H - b; ++y)
    for (int x = b; x < W - b; ++x)
      if (IsFastCorner(img, x, y, threshold)) score[size_t(y) * W + x] = std::max(1, FastScore(img, x, y, threshold));

  for (int y = b; y < H - b; ++y)
    for (int x = b; x < W - b; ++x) {
      const int s = score[size_t(y) * W + x];
      if (s == 0) continue;
      bool is_max = true;
      for (int dy = -1; dy <= 1 && is_max; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0) continue;
          const int n = score[size_t(y + dy) * W + (x + dx)];
          const bool earlier = dy < 0 || (dy == 0 && dx < 0);  // equal scores: the earlier pixel wins
          if (n > s || (n == s && earlier)) {
            is_max = false;
            break;
          }
        }
      if (is_max) corners.push_back({x, y, s});
    }
  std::sort(corners.begin(), corners.end(), [](const Corner &a, const Corner &c) {
    if (a.score != c.score) return a.score > c.score;
    if (a.y != c.y) return a.y < c.y;
    return a.x < c.x;
  });
  return corners;
}

// Harris corner response det(M) - 0.04 trace(M)^2 of the structure tensor M over a 7x7 window (Sobel gradients).
double HarrisResponse(const GrayImage &img, int x, int y) {
  if (x < 4 || y < 4 || x >= img.width - 4 || y >= img.height - 4) return 0;
  double a = 0, b = 0, c = 0;
  for (int dy = -3; dy <= 3; ++dy)
    for (int dx = -3; dx <= 3; ++dx) {
      const int u = x + dx, v = y + dy;
      const double gx = (img.at(u + 1, v - 1) + 2. * img.at(u + 1, v) + img.at(u + 1, v + 1) - img.at(u - 1, v - 1) -
                         2. * img.at(u - 1, v) - img.at(u - 1, v + 1)) / 1020.;
      const double gy = (img.at(u - 1, v + 1) + 2. * img.at(u, v + 1) + img.at(u + 1, v + 1) - img.at(u - 1, v - 1) -
                         2. * img.at(u, v - 1) - img.at(u + 1, v - 1)) / 1020.;
      a += gx * gx;
      b += gy * gy;
      c += gx * gy;
    }
  return a * b - c * c - .04 * (a + b) * (a + b);
}

// Feature budget per pyramid level, proportional to the level's area factor s^-l (largest remainders first).
std::vector<int> LevelQuotas(int total, int levels, double scale) {
  std::vector<int> quota(levels);
  std::vector<double> remainder(levels);
  double sum = 0;
  for (int l = 0; l < levels; ++l) sum += std::pow(scale, -l);
  int used = 0;
  for (int l = 0; l < levels; ++l) {
    const double n = total * std::pow(scale, -l) / sum;
    quota[l] = int(n);
    remainder[l] = n - quota[l];
    used += quota[l];
  }
  std::vector<int> order(levels);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return remainder[a] > remainder[b]; });
  for (int i = 0; i < total - used; ++i) ++quota[order[i]];
  return quota;
}

// Orientation from the intensity centroid of a circular patch: angle = atan2(m01, m10).
float IntensityCentroidAngle(const GrayImage &img, int x, int y) {
  const int r = kOrientationRadius;
  long long m10 = 0, m01 = 0;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx) {
      if (dx * dx + dy * dy > r * r) continue;
      const int v = img.at(x + dx, y + dy);
      m10 += dx * v;
      m01 += dy * v;
    }
  return float(std::atan2(double(m01), double(m10)));
}

// ---------------------------------------------------------------------------------------------------------
// Rotated BRIEF

struct BriefTest {
  int x1, y1, x2, y2;
};

// Standard-normal sample by Box-Muller from std::mt19937, whose output sequence is fixed by the C++ standard
// (std::normal_distribution is implementation-defined), so the pattern is identical on every platform.
double Gaussian(std::mt19937 &rng) {
  const double u1 = (double(rng()) + 0.5) / 4294967296.0;
  const double u2 = (double(rng()) + 0.5) / 4294967296.0;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

// 256 point pairs drawn once from an isotropic Gaussian (sigma = 31/5) inside a disc of radius 15.
const std::vector<BriefTest> &BriefPattern() {
  static const std::vector<BriefTest> pattern = [] {
    std::mt19937 rng(kBriefSeed);
    const double sigma = (2 * kBriefPatchRadius + 1) / 5.0;
    auto point = [&](int &x, int &y) {
      do {
        x = int(std::lround(sigma * Gaussian(rng)));
        y = int(std::lround(sigma * Gaussian(rng)));
      } while (x * x + y * y > kBriefPatchRadius * kBriefPatchRadius);
    };
    std::vector<BriefTest> tests;
    while (int(tests.size()) < kBriefTests) {
      BriefTest t;
      point(t.x1, t.y1);
      point(t.x2, t.y2);
      if (t.x1 == t.x2 && t.y1 == t.y2) continue;  // a pixel compared with itself carries no information
      tests.push_back(t);
    }
    return tests;
  }();
  return pattern;
}

// Separable Gaussian blur (sigma 2, 9x9 kernel), mirrored border. BRIEF compares smoothed pixels.
GrayImage GaussianSmooth(const GrayImage &img) {
  const double sigma = 2.0;
  const int radius = 4;
  std::vector<double> kernel(2 * radius + 1);
  double sum = 0;
  for (int i = -radius; i <= radius; ++i) sum += kernel[i + radius] = std::exp(-0.5 * i * i / (sigma * sigma));
  for (double &w : kernel) w /= sum;
  const int W = img.width, H = img.height;
  auto mirror = [](int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
  };
  std::vector<double> rows(size_t(W) * H);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      double s = 0;
      for (int i = -radius; i <= radius; ++i) s += kernel[i + radius] * img.at(mirror(x + i, W), y);
      rows[size_t(y) * W + x] = s;
    }
  GrayImage out(W, H);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      double s = 0;
      for (int i = -radius; i <= radius; ++i) s += kernel[i + radius] * rows[size_t(mirror(y + i, H)) * W + x];
      out.at(x, y) = uint8_t(std::clamp(std::lround(s), 0L, 255L));
    }
  return out;
}

// Bit i = 1 iff I(p_i) < I(q_i), with the test pair rotated by the keypoint angle. False if a test leaves the image.
bool ComputeBrief(const GrayImage &smoothed, int x, int y, float angle, Descriptor &out) {
  out = Descriptor{};
  const double c = std::cos(angle), s = std::sin(angle);
  const std::vector<BriefTest> &pattern = BriefPattern();
  for (int i = 0; i < kBriefTests; ++i) {
    const BriefTest &t = pattern[i];
    const int px = x + int(std::lround(c * t.x1 - s * t.y1)), py = y + int(std::lround(s * t.x1 + c * t.y1));
    const int qx = x + int(std::lround(c * t.x2 - s * t.y2)), qy = y + int(std::lround(s * t.x2 + c * t.y2));
    if (!smoothed.contains(px, py) || !smoothed.contains(qx, qy)) return false;
    if (smoothed.at(px, py) < smoothed.at(qx, qy)) out.set(i);
  }
  return true;
}

}  // namespace

GrayImage RgbToGray(const PngImage &rgb) {
  GrayImage gray(rgb.width, rgb.height);
  for (int y = 0; y < rgb.height; ++y)
    for (int x = 0; x < rgb.width; ++x) {
      const uint16_t *p = &rgb.samples[(size_t(y) * rgb.width + x) * rgb.channels];
      // Y = 0.114 B + 0.587 G + 0.299 R in 14-bit fixed point
      gray.at(x, y) = uint8_t((1868 * p[2] + 9617 * p[1] + 4899 * p[0] + 8192) >> 14);
    }
  return gray;
}

int HammingDistance(const Descriptor &a, const Descriptor &b) {
  int n = 0;
  for (int w = 0; w < 4; ++w) {
    uint64_t v = a.bits[w] ^ b.bits[w];
    while (v) {  // count set bits
      v &= v - 1;
      ++n;
    }
  }
  return n;
}

Features ExtractFeatures(const GrayImage &image, const FeatureParams &params) {
  Features features;
  const std::vector<int> quota = LevelQuotas(params.num_features, params.pyramid_levels, params.scale_factor);
  GrayImage level_image = image;
  for (int level = 0; level < params.pyramid_levels; ++level) {
    if (level > 0) {  // each level is resampled from the previous one, which smooths progressively
      const double s = std::pow(params.scale_factor, level);
      const int w = std::max(1, int(std::lround(image.width / s))), h = std::max(1, int(std::lround(image.height / s)));
      level_image = ResizeBilinear(level_image, w, h);
    }
    const double scale_x = double(image.width) / level_image.width;
    const double scale_y = double(image.height) / level_image.height;

    // FAST corners of this level, re-ranked by the Harris response and cut to the level's budget.
    std::vector<Corner> corners = DetectFast(level_image, params.fast_threshold);
    std::vector<double> response(corners.size());
    for (size_t k = 0; k < corners.size(); ++k) response[k] = HarrisResponse(level_image, corners[k].x, corners[k].y);
    std::vector<size_t> order(corners.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return response[a] > response[b]; });
    if (int(order.size()) > quota[level]) order.resize(quota[level]);

    const GrayImage smoothed = GaussianSmooth(level_image);
    for (size_t k : order) {
      const Corner &c = corners[k];
      Keypoint kp;
      kp.angle = IntensityCentroidAngle(level_image, c.x, c.y);
      kp.level = level;
      Descriptor d;
      if (!ComputeBrief(smoothed, c.x, c.y, kp.angle, d)) continue;
      // level pixel -> original-image pixel (pixel-centre aligned)
      kp.x = float((c.x + 0.5) * scale_x - 0.5);
      kp.y = float((c.y + 0.5) * scale_y - 0.5);
      features.keypoints.push_back(kp);
      features.descriptors.push_back(d);
    }
  }
  return features;
}

std::vector<Match> MatchDescriptors(const std::vector<Descriptor> &a, const std::vector<Descriptor> &b,
                                    double ratio) {
  // For each query descriptor: its nearest train descriptor if it passes the ratio test, otherwise -1.
  auto nearest = [ratio](const std::vector<Descriptor> &query, const std::vector<Descriptor> &train) {
    std::vector<Match> best(query.size());
    for (size_t i = 0; i < query.size(); ++i) {
      int first = 257, second = 257, id = -1;
      for (size_t j = 0; j < train.size(); ++j) {
        const int d = HammingDistance(query[i], train[j]);
        if (d < first) {
          second = first;
          first = d;
          id = int(j);
        } else if (d < second) {
          second = d;
        }
      }
      const bool distinctive = train.size() >= 2 && first < ratio * second;
      best[i] = {int(i), distinctive ? id : -1, first};
    }
    return best;
  };
  const std::vector<Match> ab = nearest(a, b), ba = nearest(b, a);
  std::vector<Match> matches;
  for (const Match &m : ab)
    if (m.train >= 0 && ba[m.train].train == m.query) matches.push_back(m);
  return matches;
}

}  // namespace slam
