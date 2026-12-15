# Historical three-way outputs (before the 2026-12-12 audit)

These are byte-for-byte copies of `../three_way.{json,md}`, `../../../figures/tum_three_way_comparison.png` and
`../../../scripts/make_three_way.py` as they stood before the audit. They are kept as a historical record only.

**They are INVALID as a fair COLMAP comparison.** Their COLMAP rows (ATE 14.32 cm, dense Chamfer 106.22 cm,
dense F@5cm 0.006, sparse P/R) come from the benchmark COLMAP model built with a misconfigured camera:
an OPENCV model without the TUM fr1 k3 = 1.1633 term, with all intrinsic refinement disabled
(`../../../../tum_freiburg1_xyz/scripts/colmap_baseline.py:33,83-84,91-92`). See `../../../report.md`, section 10.
