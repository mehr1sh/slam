# Research note: Photo Tourism, Building Rome in a Day, and what they say about our RGB-D pipeline

Sources (read from the authors' PDFs, kept in `experiments/baselines/papers/`):
- N. Snavely, S. M. Seitz, R. Szeliski. *Photo Tourism: Exploring Photo Collections in 3D.* ACM SIGGRAPH 2006.
  https://phototour.cs.washington.edu/Photo_Tourism.pdf
- S. Agarwal, N. Snavely, I. Simon, S. M. Seitz, R. Szeliski. *Building Rome in a Day.* ICCV 2009.
  https://grail.cs.washington.edu/rome/rome_paper.pdf

Labels used below: **[paper]** = stated in the paper; **[measured]** = from our runs in
`experiments/baselines/runs/`; **[interpretation]** = our reading.

## 1. Photo Tourism (2006)

**Problem.** [paper] Recover the relative location, orientation and focal length of every photograph in an
unordered Internet collection, plus sparse scene geometry, with no GPS, compass or calibration
("we do not rely on the camera or any other piece of equipment to provide us with location, orientation, or
geometry") — and use that to browse photos in 3D.

**Pipeline (Section 4).** [paper]
1. SIFT keypoints (several thousand per image) and descriptors.
2. For each image pair: approximate nearest-neighbour descriptor matching (ANN k-d tree), then a fundamental
   matrix by RANSAC with the eight-point algorithm + non-linear refinement; outliers removed; pairs with fewer
   than 20 surviving matches discarded. This is *geometric verification*.
3. Matches are linked into *tracks* (a feature seen in several images); tracks with two keypoints in the same
   image are inconsistent and dropped.
4. **Incremental SfM**: choose an initial pair with many matches *and a large baseline* — specifically the pair
   with the most matches that cannot be well modelled by a homography, to avoid degenerate geometry. Then add
   cameras one (later several) at a time: the camera observing most already-reconstructed tracks is
   initialised by **DLT inside RANSAC**, new tracks are triangulated if well-conditioned, and everything is
   refined by sparse bundle adjustment (Lourakis & Argyros); outlier tracks are removed after each run.
5. Geo-registration by an interactive similarity transform (rotation, translation, **uniform scale**) to a map,
   because SfM only recovers the scene up to a similarity.

**What was new.** [interpretation, supported by Section 3 of the paper] Running robust SfM at scale on
*uncontrolled* photos (many cameras, unknown focal lengths, clutter), and making the reconstruction the
backbone of a browsing interface, rather than reconstructing from calibrated, ordered imagery.

**Limitations stated.** [paper] Runtime dominated by repeated bundle adjustment: from a few hours (Great Wall,
120 photos, 82 registered) to about two weeks (Notre Dame, 2,635 photos, 597 registered). Low-frequency drift
and non-metric reconstructions can prevent a clean similarity alignment.

## 2. Building Rome in a Day (2009)

**Problem.** [paper] City-scale SfM (100k+ images) from Flickr in about a day on a cluster (62 nodes × 8 cores).
Matching all pairs is infeasible (100,000 images → 5×10⁹ pairs ≈ 11.5 days on 500 cores) and wasteful, since
most pairs do not overlap.

**Pipeline.** [paper]
1. SIFT features; **vocabulary tree** (hierarchical k-means, TF-IDF) gives each image its top k₁+k₂ = 10+10
   most similar images — the *proposal* step.
2. **Verification**: ANN matching with Lowe's ratio test, then RANSAC fundamental/essential matrix; for verified
   pairs with enough parallax, a two-view Euclidean reconstruction is stored.
3. **Match-graph densification**: the next k₂ proposals are used to join connected components; four rounds of
   **query expansion** (if i–j and j–k match, test j–k) — drift is controlled because every proposed pair is
   still geometrically verified.
4. Distributed track generation per connected component.
5. **Skeletal sets** (Snavely et al. 2008): reconstruct only a spanning subset that preserves the match graph's
   connectivity (including large loops), then add the remaining images by pose estimation and run a final BA.
6. A new **bundle adjuster**: LM with the Schur complement, choosing between exact sparse Cholesky (CHOLMOD) and
   an inexact step with block-Jacobi preconditioned conjugate gradients; up to an order of magnitude faster
   than SBA.

**What makes it scale.** [paper/interpretation] (a) image retrieval replaces exhaustive matching;
(b) verification and query expansion are embarrassingly parallel and scheduled for data locality;
(c) redundancy is removed before the expensive BA (skeletal sets); (d) BA exploits sparsity.

**Limitations.** [paper] Reconstruction stages operate per connected component, so the largest components
dominate; only BA was multi-threaded; still about an order of magnitude away from "all of Rome in 24 h".

## 3. Where these ideas meet our experiments

**VO, SLAM, SfM.** [interpretation] All three solve for camera poses and scene structure from
correspondences. *Visual odometry* (our `scratch_pipeline`) estimates each frame relative to the previous one
and composes the results: errors accumulate and are never corrected. *SLAM* (ORB-SLAM3) keeps a map and
keyframes, runs local bundle adjustment and can close loops — real time, causal. *SfM* (Photo Tourism,
Rome, COLMAP) is offline and non-causal: it sees all images, chooses the processing order itself and
repeatedly re-optimises everything with BA.

**Incremental vs. global SfM.** [paper + measured] Photo Tourism's incremental scheme depends on a well-conditioned
initial pair (large baseline, not homography-like). On fr1_xyz this is exactly what failed first:
[measured] COLMAP's incremental mapper (FULL_OPENCV, calibration fixed) found no acceptable initial pair even
with `init_min_tri_angle` relaxed from 16° to 4°; 4,515 of 6,567 verified pairs were classified
planar/panoramic. COLMAP's global mapper (GLOMAP-style rotation averaging + global positioning) got through
rotation averaging but lost all tracks in reprojection filtering. With a PINHOLE camera the incremental mapper
initialised (pair #744/#488) and proceeded (§ COLMAP results in the report). The root cause of the
FULL_OPENCV failure was not determined.

**Small baselines and RGB-only geometry.** [measured] On the same 787 consecutive pairs, our own RGB-only
essential-matrix estimate has 0.41° median rotation error (PnP with depth: 0.27°) but a 61° median
*translation-direction* error (p95 134°). At ~4 mm of motion per frame and 1–2 m scene depth, consecutive
frames have almost no parallax, so translation is nearly unobservable from two views — the reason Photo
Tourism insists on large-baseline, non-homography initial pairs and why monocular SLAM initialises over
keyframes with enough parallax. [measured] ORB-SLAM3 monocular needed 4 frames to initialise and
then tracked the remaining 784; its trajectory is only defined up to scale (Sim(3) scale 1.355 to metric).
Depth sidesteps this: PnP on back-projected depth gives metric translation from a single pair.

**DLT inside RANSAC.** [paper + code] Photo Tourism initialises every new camera with DLT inside RANSAC — the
same family of solver as our `solvePnPDLT` (6-point DLT, `src/pipeline/pnp.cpp`) in `RansacPnP`. The
difference is what follows: Photo Tourism immediately bundle-adjusts the camera *together with the points and
all other cameras*; we refine only the one relative pose (`RefinePnP`) and never revisit it.

**Local tracking vs. global consistency.** [measured] On fr1_xyz our VO has 5.5 cm SE(3)-aligned ATE and 10.8 cm
anchored drift (final error 14.8 cm), while ORB-SLAM3 RGB-D has 1.0 cm aligned ATE on the same frames. Per pair
our errors are small (median 0.27°, 4 mm), so most of the gap is accumulation: every relative error is
composed into all later poses. ORB-SLAM3 limits this with a local map (each frame is tracked against many map
points, not only the previous frame) and local BA over keyframes.

**Why COLMAP can reconstruct well without being a SLAM system.** [interpretation] It is allowed to (i) match
images far apart in time (quadratic sequential overlap), (ii) choose a good initial pair anywhere in the
sequence, and (iii) run global BA repeatedly — none of which is possible in a causal, real-time tracker.
It uses only RGB, so its reconstruction has no metric scale.

**Lessons for our architecture.** [interpretation]
1. Keyframes with a parallax/overlap criterion instead of strictly consecutive pairs (Photo Tourism's initial
   pair rule; our measured translation-direction problem).
2. Track against a local map, not only the previous frame (tracks, as in both papers).
3. Windowed bundle adjustment with the Schur complement (Rome's BA) over keyframes and points.
4. Place recognition (vocabulary tree, as in Rome) for loop closure, followed by pose-graph or global BA —
   the teammate's ICP experiment already has a pose graph that could be reused.
5. Keep the geometric verification discipline: every proposed association is verified before it is used.
