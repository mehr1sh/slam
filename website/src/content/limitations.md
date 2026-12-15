- **One sequence.** All comparisons use `freiburg1_xyz`, a short, slow sequence over a textured desk. Results on faster or less textured sequences may differ a lot.
- **No lens distortion in our pipeline** (and in the reported COLMAP run). It is the leading hypothesis for our 3% scale bias and needs a controlled test.
- **COLMAP camera model.** The run with TUM's full distortion model failed for reasons we did not determine. The reported run assumes a pinhole camera.
- **Odometry only.** Our pipeline has no map, keyframes, bundle adjustment or loop closure. The ICP and pose-graph experiment exists but runs only on synthetic data.
- **Fragile depth filter.** The default depth-edge filter breaks under realistic depth noise.
- **Minimal solver.** RANSAC uses a 6-point DLT with a fixed iteration count, so results still vary with the random seed. The refit that could discard a good model has been fixed (section 8).
- **Validity gate.** Once the refit fix stopped bad refits from failing on their own, the older M0 configuration with the gate accepted more wrong poses on two hard TUM pairs. The gate's support and coverage checks alone do not reliably detect wrong poses.
- **Headline results predate the refit fix.** Tables 1–6 and the figures come from runs made before the fix (kept for reproducibility). The fixed T0 run on the full sequence is in Table 8.
- **Reconstruction metrics** are relative to a fused reference that is itself noisy. RGB-only methods were scaled with ground truth before fusion.
- **Timing** is whole-run wall-clock time on one laptop, including container start-up. It is not a controlled benchmark.

**Next steps:** model lens distortion; compare M1 against T0 on full sequences; make the validity gate detect wrong poses more reliably; replace the frame-to-frame design with keyframes and a local map; add windowed bundle adjustment; add a minimal 3-point PnP solver with adaptive RANSAC; port ICP to TUM; evaluate more sequences.
