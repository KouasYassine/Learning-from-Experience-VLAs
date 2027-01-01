import numpy as np
import rerun as rr

from pathlib import Path

Path("results/episodes").mkdir(
    parents=True, exist_ok=True
)

rr.init("DSRL_Visualization", spawn=False)

rr.save("results/episodes/task33_episode001.rrd")
rng = np.random.default_rng(42)

for step in range(400):

    rr.set_time("env_step", sequence=step)

    # Simulated robot position
    position = np.array([
        np.cos(step / 50),
        np.sin(step / 50),
        step / 400
    ])

    # Simulated sparse reward
    reward = 1.0 if step == 399 else 0.0

    # New latent action every 20 steps
    if step % 20 == 0:
        noise = rng.standard_normal(32)

    rr.log(
        "robot/position",
        rr.Points3D([position], radii=0.03)
    )

    rr.log(
        "metrics/reward",
        rr.Scalars(reward)
    )

    rr.log(
        "metrics/noise_norm",
        rr.Scalars(np.linalg.norm(noise))
    )
print("Episode recorded successfully")
print(Path("results/episodes/task33_episode001.rrd").resolve())