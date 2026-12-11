The goal is to understand camera motion estimation by building it ourselves rather than calling library implementations, and then to test that understanding against systems that solve the same problem in different ways.

Given a sequence of colour images with registered depth maps, we estimate the camera pose for every frame and the scene geometry those poses imply. Two questions run through the project:

1. **How accurate is a from-scratch, frame-to-frame RGB-D pipeline, and where does its error come from?**
2. **What does each input modality contribute?** RGB alone gives correspondences and rotation, but translation only up to scale. Depth makes every correspondence metric, but brings its own noise and gaps.

Throughout, *our implementation* means the C++ production pipeline in `src/` and `include/slam/`. OpenCV-based reference programs in `reference/` and external systems are labelled as such and never reported as our results.
