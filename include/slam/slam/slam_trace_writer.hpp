#pragma once

// CSV writer for the diagnostic SLAM trace (trace.hpp); see src/slam/slam_trace.cpp for the file layout.

#include <memory>
#include <string>

#include "slam/slam/trace.hpp"

namespace scratch {

std::unique_ptr<SlamTrace> MakeFileSlamTrace(const std::string &dir);

}  // namespace scratch
