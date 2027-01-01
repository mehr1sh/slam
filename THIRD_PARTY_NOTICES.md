# Third-party notices

This repository's own code is MIT-licensed (see `LICENSE`). It also contains
the third-party material listed below, each under its own terms.

## 1. slambook2 — code (MIT)

Source: <https://github.com/gaoxiang12/slambook2>, the companion code of
*14 Lectures on Visual SLAM: From Theory to Practice* (2nd ed.) by Xiang Gao
and Tao Zhang et al.

The reference code in `reference/opencv_slambook2/` (not built, not used by the
system) takes several algorithm implementations from the book's `ch6/` and `ch7/`
examples, with minimal changes (header/linking fixes, file-output paths).
Inside the source files these blocks are marked `// Book code starts` …
`// Book code ends`.

| File(s) | Derived from (slambook2) | What |
|---|---|---|
| `reference/opencv_slambook2/src/camera/camera.cpp`, `reference/opencv_slambook2/include/camera/camera.hpp` | `ch7/pose_estimation_*.cpp` | `pixel2cam()` |
| `reference/opencv_slambook2/src/features/features.cpp`, `reference/opencv_slambook2/include/features/features.hpp` | `ch7/pose_estimation_*.cpp`, `ch7/triangulation.cpp` | `find_feature_matches()` (ORB + brute-force Hamming + distance filter) |
| `reference/opencv_slambook2/src/geometry/geometry.cpp`, `reference/opencv_slambook2/include/geometry/geometry.hpp` | `ch7/pose_estimation_2d2d.cpp`, `ch7/triangulation.cpp` | 2D-2D pose estimation, triangulation |
| `reference/opencv_slambook2/include/optimization/g2o_types.hpp` | `ch7/pose_estimation_3d2d.cpp`, `ch7/pose_estimation_3d3d.cpp` | g2o `VertexPose` |
| `reference/opencv_slambook2/src/tracking/pnp.cpp`, `reference/opencv_slambook2/include/tracking/pnp.hpp` | `ch7/pose_estimation_3d2d.cpp` | Gauss-Newton and g2o PnP bundle adjustment |
| `reference/opencv_slambook2/src/tracking/icp.cpp`, `reference/opencv_slambook2/include/tracking/icp.hpp` | `ch7/pose_estimation_3d3d.cpp` | SVD 3D-3D alignment, g2o refinement |
| `reference/opencv_slambook2/tests/integration/{feature_matching,two_view_pose,triangulation,pnp,icp}_test.cpp` | the matching `ch7/*.cpp` `main()` functions | adapted example programs |
| `reference/opencv_slambook2/tests/unit/orb_from_scratch_test.cpp` | `ch7/orb_self.cpp` | near-verbatim copy |
| `reference/opencv_slambook2/tests/unit/gauss_newton_curve_fit_test.cpp` | `ch6/gaussNewton.cpp` | near-verbatim copy |
| `reference/opencv_slambook2/tests/unit/g2o_curve_fit_test.cpp` | `ch6/g2oCurveFitting.cpp` | near-verbatim copy |

License of slambook2 (reproduced as its terms require):

```
MIT License

Copyright (c) 2018 Xiang Gao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
