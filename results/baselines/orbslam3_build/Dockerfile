# ORB-SLAM3 v1.0 (UZ-SLAMLab) built headless on Ubuntu 20.04 for the TUM fr1_xyz baseline.
# Build:  docker build -t slam-baselines/orbslam3:v1.0 experiments/baselines/orbslam3
# Patches applied (all recorded here, none change the algorithm):
#   1. CMakeLists: accept OpenCV 4.2 (Ubuntu 20.04) instead of requiring >= 4.4.
#   2. CMakeLists: C++14 instead of C++11 (needed by Pangolin/Eigen headers on 20.04 toolchains).
#   3. TUM examples: viewer disabled (System(..., bUseViewer=false)) so runs are headless.
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config wget unzip \
      libeigen3-dev libopencv-dev libboost-serialization-dev libboost-filesystem-dev libssl-dev \
      libgl1-mesa-dev libglew-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev wayland-protocols \
      libpython3-dev python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt
RUN git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git \
 && cd Pangolin && sed -i '1i #include <limits>' include/pangolin/gl/colour.h \
 && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
 && make -j"$(nproc)" && make install && ldconfig
RUN git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git && cd ORB_SLAM3 && git checkout v1.0-release 2>/dev/null || true; \
    cd /opt/ORB_SLAM3 && git log -1 --format='%H %cd' > /opt/ORB_SLAM3_COMMIT.txt \
 && sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4.2)/' CMakeLists.txt \
 && sed -i 's/-std=c++11/-std=c++14/g; s/CMAKE_CXX_STANDARD 11/CMAKE_CXX_STANDARD 14/; s/CHECK_CXX_COMPILER_FLAG("-std=c++11" COMPILER_SUPPORTS_CXX11)/CHECK_CXX_COMPILER_FLAG("-std=c++14" COMPILER_SUPPORTS_CXX11)/' CMakeLists.txt \
 && sed -i 's/ORB_SLAM3::System::MONOCULAR,true)/ORB_SLAM3::System::MONOCULAR,false)/' Examples/Monocular/mono_tum.cc \
 && sed -i 's/ORB_SLAM3::System::RGBD,true)/ORB_SLAM3::System::RGBD,false)/' Examples/RGB-D/rgbd_tum.cc \
 && grep -n 'System SLAM' Examples/Monocular/mono_tum.cc Examples/RGB-D/rgbd_tum.cc \
 && cd Thirdparty/DBoW2 && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" \
 && cd ../../g2o && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" \
 && cd ../../Sophus && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF && make -j"$(nproc)" \
 && cd /opt/ORB_SLAM3/Vocabulary && tar -xf ORBvoc.txt.tar.gz \
 && cd /opt/ORB_SLAM3 && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release \
 && make -j"$(nproc)" mono_tum rgbd_tum
WORKDIR /opt/ORB_SLAM3
