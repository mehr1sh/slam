cmake_minimum_required(VERSION 3.16)
project(rgbd_slam CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED NO_MODULE)

add_library(slam STATIC
  src/geometry.cpp
  src/png.cpp
  src/features.cpp
  src/pnp.cpp
  src/map.cpp
  src/frontend.cpp
  src/backend.cpp
  src/pose_graph.cpp
  src/loop_closer.cpp
  src/system.cpp)
target_include_directories(slam PUBLIC include)
target_link_libraries(slam PUBLIC Eigen3::Eigen)
target_compile_options(slam PRIVATE -Wall -Wextra)

add_executable(rgbd_slam apps/main.cpp)
target_link_libraries(rgbd_slam PRIVATE slam)

enable_testing()
add_executable(test_slam tests/test_slam.cpp)
target_link_libraries(test_slam PRIVATE slam)
add_test(NAME test_slam COMMAND test_slam)
