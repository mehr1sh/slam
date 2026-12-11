All trajectories are written in TUM format (camera-to-world, timestamps from the RGB images) and evaluated by one script (`experiments/baselines/scripts/eval_trajectories.py`) against the original `groundtruth.txt`. Each pose is matched to the nearest ground-truth sample within 20 ms.

- **ATE** is the RMSE of position differences after a single least-squares alignment (Umeyama): **SE(3)** (rotation + translation) for metric methods and **Sim(3)** (with scale) for the RGB-only methods. Their trajectories have no physical scale, so Sim(3) also fits the scale.
- **Anchored error** fixes only the first pose to ground truth, which shows the raw drift of the metric methods.
- **RPE** is reported over **Δ = 1 s** (the TUM convention) and over **Δ = 1 frame**. The two are different quantities and are not compared with each other.
