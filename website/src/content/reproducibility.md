All new experiments live in `experiments/baselines/`. Each run directory keeps its exact command, log and outputs.

```bash
# environment (isolated; COLMAP with CUDA, Open3D, numpy)
pixi install --manifest-path experiments/baselines/env/pixi.toml
docker build -t slam-baselines/orbslam3:v1.0 experiments/baselines/orbslam3

# common frame list (788 frames) from the project's association
python3 experiments/baselines/scripts/prepare_tum.py "$SLAM_TUM_ROOT/rgbd_dataset_freiburg1_xyz" \
  tests/fixtures/stage1_ate_runs/scratch/rgbd_dataset_freiburg1_xyz/full/frames.csv experiments/baselines/runs/data/fr1_xyz

# our pipeline (see experiments/baselines/logs/ours_*_cmd.txt for every variant)
build/scratch_pipeline --tum-frames tests/fixtures/.../full/frames.csv --tum-sequence <seq> \
  --intrinsics 517.3,516.5,318.6,255.3 --seed 12345 --out <run>

# baselines
bash experiments/baselines/scripts/run_orbslam3.sh rgbd rgbd_full
bash experiments/baselines/scripts/run_orbslam3.sh mono mono_full
bash experiments/baselines/scripts/run_colmap.sh          # + PINHOLE mapper, see runs/colmap/*/commands.txt

# evaluation, figures, reconstructions, website data
python experiments/baselines/scripts/eval_trajectories.py runs/methods.json groundtruth.txt runs/eval/full runs/data/fr1_xyz/rgb.txt
python experiments/baselines/scripts/plot_trajectories.py runs/eval/full runs/figures main main_
python experiments/baselines/scripts/fuse_rgbd.py <seq> runs/data/fr1_xyz/associations.txt runs/eval/fusion_input runs/fusion
python3 experiments/baselines/scripts/export_website_data.py
```

**Correctness checks.**

- `experiments/baselines/tests/test_trajectory_conventions.cpp` covers pose composition and inversion, identity motion, a known synthetic trajectory, and failed-pair handling.
- `tests/test_eval_trajectories.py` covers alignment, ATE/RPE values with known answers, timestamp association and gap detection.
- `scripts/audit_ours_run.py` rebuilds every exported trajectory from its per-pair poses and checks the ground-truth convention.

**Software.** [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) · [COLMAP](https://colmap.github.io/) · [Open3D](https://www.open3d.org/) · [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

**References.**

1. N. Snavely, S. M. Seitz, R. Szeliski. *Photo Tourism: Exploring Photo Collections in 3D.* SIGGRAPH 2006. [PDF](https://phototour.cs.washington.edu/Photo_Tourism.pdf)
2. S. Agarwal, N. Snavely, I. Simon, S. M. Seitz, R. Szeliski. *Building Rome in a Day.* ICCV 2009. [PDF](https://grail.cs.washington.edu/rome/rome_paper.pdf)
3. C. Campos et al. *ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM.* IEEE T-RO 2021.
4. J. L. Schönberger, J.-M. Frahm. *Structure-from-Motion Revisited.* CVPR 2016.
5. J. Sturm et al. *A Benchmark for the Evaluation of RGB-D SLAM Systems.* IROS 2012.
6. S. Umeyama. *Least-squares estimation of transformation parameters between two point patterns.* IEEE TPAMI 1991.
