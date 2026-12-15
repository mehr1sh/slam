For an RGB-D comparison where only the poses differ, we fuse the **same** 788 depth maps into a truncated signed-distance volume (Open3D, 5 m cube, 1.25 cm voxels, 3 m depth cut-off, no undistortion) once per pose set. We then compare each result with the fusion built from ground-truth poses:

- **Accuracy** is the mean distance from each fused point to the reference cloud.
- **Completeness** is the share of reference points that have a fused point within 2 cm.

The reference itself is imperfect (timing offsets, depth noise), so the absolute values are pessimistic and the comparison is relative. The RGB-only poses are scaled to metric with the ground-truth Sim(3) first, which is information those systems do not have on their own.
