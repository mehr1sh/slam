// rgbd_slam: runs the SLAM system over an RGB-D sequence in the TUM RGB-D layout.
//
//   rgbd_slam <sequence_dir> <associations.txt> <calibration.txt> [output_dir] [max_frames]
//
//   associations.txt : one frame per line, "t_rgb rgb/<file>.png t_depth depth/<file>.png" (paths relative to
//                      sequence_dir), as written by the TUM benchmark's associate.py. Lines starting with # are skipped.
//   calibration.txt  : "fx fy cx cy depth_scale [k1 k2 p1 p2 k3]" (depth PNG value = metres * depth_scale; the
//                      optional Brown-Conrady lens distortion of the RGB camera, zero if omitted).
//
// Writes trajectory.txt, keyframes.txt and map_points.ply to output_dir (default: output).

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "slam/system.hpp"

namespace {

struct InputFrame {
  double timestamp = 0;
  std::string rgb_path, depth_path;
};

std::vector<InputFrame> ReadAssociations(const std::filesystem::path &sequence, const std::string &path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path);
  std::vector<InputFrame> frames;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    double t_depth;
    std::string rgb, depth;
    InputFrame f;
    if (!(fields >> f.timestamp >> rgb >> t_depth >> depth)) throw std::runtime_error("bad line in " + path + ": " + line);
    f.rgb_path = (sequence / rgb).string();
    f.depth_path = (sequence / depth).string();
    frames.push_back(f);
  }
  return frames;
}

slam::Camera ReadCalibration(const std::string &path) {
  std::ifstream file(path);
  slam::Camera camera;
  if (!(file >> camera.fx >> camera.fy >> camera.cx >> camera.cy >> camera.depth_scale))
    throw std::runtime_error("cannot read 'fx fy cx cy depth_scale' from " + path);
  double d[5];
  if (file >> d[0]) {  // optional lens distortion
    if (!(file >> d[1] >> d[2] >> d[3] >> d[4])) throw std::runtime_error("distortion needs 'k1 k2 p1 p2 k3': " + path);
    camera.k1 = d[0], camera.k2 = d[1], camera.p1 = d[2], camera.p2 = d[3], camera.k3 = d[4];
  }
  return camera;
}

slam::PngImage LoadImage(const std::string &path, int bit_depth) {
  slam::PngImage image;
  std::string error;
  if (!slam::LoadPng(path, image, &error)) throw std::runtime_error(error);
  if (image.bit_depth != bit_depth) throw std::runtime_error(path + ": unexpected bit depth");
  return image;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4 || argc > 6) {
    std::cerr << "usage: " << argv[0]
              << " <sequence_dir> <associations.txt> <calibration.txt> [output_dir] [max_frames]\n";
    return 2;
  }
  try {
    std::vector<InputFrame> frames = ReadAssociations(argv[1], argv[2]);
    const slam::Camera camera = ReadCalibration(argv[3]);
    const std::filesystem::path output = argc >= 5 ? argv[4] : "output";
    if (argc == 6 && std::stoi(argv[5]) < int(frames.size())) frames.resize(std::stoi(argv[5]));

    slam::System system(camera, slam::Config{}, std::cout);
    for (size_t k = 0; k < frames.size(); ++k) {
      const slam::PngImage rgb = LoadImage(frames[k].rgb_path, 8);
      const slam::PngImage depth = LoadImage(frames[k].depth_path, 16);
      if (rgb.channels < 3 || depth.channels != 1 || rgb.width != depth.width || rgb.height != depth.height)
        throw std::runtime_error(frames[k].rgb_path + ": expected an RGB image and a same-size 16-bit depth image");
      system.ProcessFrame(int(k), frames[k].timestamp, rgb, depth);
    }
    system.Finish();

    std::filesystem::create_directories(output);
    slam::SaveTrajectory(system.map(), (output / "trajectory.txt").string());
    slam::SaveKeyFrameTrajectory(system.map(), (output / "keyframes.txt").string());
    slam::SaveMapPoints(system.map(), (output / "map_points.ply").string());
    std::cout << frames.size() << " frames, " << system.map().keyframes.size() << " keyframes, "
              << system.map().NumGoodMapPoints() << " map points, " << system.map().loop_edges.size()
              << " loops; results in " << output << "\n";
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
