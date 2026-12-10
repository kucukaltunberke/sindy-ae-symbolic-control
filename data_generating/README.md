# Torque-Driven Pendulum Video Dataset Generator

This document explains what was set up in this workspace, where the reference code was taken from, what was changed, and how [generate_pendulum_video.py](generate_pendulum_video.py) works.

---

## 1. Summary of What Was Done

1. **Downloaded Reference Repositories** into `documents/`:
   - **Champion et al. (2019)** — cloned [`kpchamp/SindyAutoencoders`](https://github.com/kpchamp/SindyAutoencoders) into `documents/champion_et_al/SindyAutoencoders/` alongside the paper `1904.02107v2.pdf`.
   - **Kaiser et al. (2018)** — cloned [`eurika-kaiser/SINDY-MPC`](https://github.com/eurika-kaiser/SINDY-MPC) into `documents/kaiser_et_al/SINDY-MPC/`.
2. **Extracted & Extended the Pendulum Video Generator** into `data_generating/generate_pendulum_video.py` so it runs independently without TensorFlow 1 or the rest of the original repository.
3. **Added Damped Pivot-Joint Torque Dynamics** ($I\ddot{\theta}(t) + mgl\sin\theta(t) = -b\dot{\theta}(t) + u(t)$) with configurable physical parameters (`MASS`, `LENGTH`, `GRAVITY`, `INERTIA`, `DAMPING`) and multiple smooth excitation signals (`none`, `sine`, `sphs`, `chirp`), randomized per trajectory.
4. **Structured Stacked Train / Validation / Test Splits** (`pendulum_train.npz`, `pendulum_val.npz`, `pendulum_test.npz`) ready for mini-batch neural network training (e.g., PyTorch `DataLoader`).
5. **Added MP4 Video Visualization** rendering all trajectories in a split side-by-side in a single grid video (`pendulum_train_grid.mp4`), showing both unactuated and actuated dynamics.
6. **Added Dependency File** (`requirements.txt`) for easy sharing with teammates.

---

## 2. Where the Code Came From

| Component | Source Repository / Document | Original File(s) |
|---|---|---|
| Pendulum ODE, initial condition sampling, $51 \times 51$ Gaussian blob rendering, and analytical `dx`/`ddx` derivatives | [`kpchamp/SindyAutoencoders`](https://github.com/kpchamp/SindyAutoencoders) (Champion et al., 2019) | `examples/pendulum/example_pendulum.py`, `examples/pendulum/train_pendulum.ipynb` |
| Schroeder-phased harmonic signal (`sphs`) and multi-signal excitation design (`sine`, `chirp`, `sphs`) | [`eurika-kaiser/SINDY-MPC`](https://github.com/eurika-kaiser/SINDY-MPC) (Kaiser et al., 2018) | `utils/sphs.m`, `EX_LORENZ/getTrainingData.m`, `EX_LOTKA_VOLTERRA/SI_Input.m` |
| Dataset requirements (500 steps, $51 \times 51$ frames, torque input $u(t)$, train/val/test splits) | Group 1 Project Proposal | `documents/Project_Proposal_Group_1 (12).pdf` |

---

## 3. What Was Changed & Added

Compared to `examples/pendulum/example_pendulum.py` from Champion et al.:

- **Damped & actuated dynamics**: Replaced $\ddot{\theta} = -\sin(\theta)$ with the damped torque-driven pendulum from the project report:
  $$I\ddot{\theta}(t) + mgl\sin\theta(t) = -b\dot{\theta}(t) + u(t) \iff \ddot{\theta}(t) = -\frac{mgl}{I}\sin\theta(t) - \frac{b}{I}\dot{\theta}(t) + \frac{1}{I}u(t)$$
  with configurable top-level physical constants (`MASS = 1.0`, `LENGTH = 1.0`, `GRAVITY = 1.0`, `INERTIA = MASS * LENGTH ** 2`, `DAMPING = 0.1`). Setting `DAMPING = 0.0` and `control_type = "none"` ($u(t) = 0$) recovers the exact original unactuated Champion et al. system.
- **Diverse control inputs**: Added `make_control_func()` supporting four smooth ($C^\infty$) excitation classes:
  - `none`: $u(t) = 0$ (free oscillation, helps isolate $-\sin(\theta)$).
  - `sine`: randomized sinusoidal torque.
  - `sphs`: Schroeder-phased harmonic multi-sine signal (ported from MATLAB `SINDY-MPC/utils/sphs.m` to Python/NumPy), which provides broadband excitation with low peak amplitude.
  - `chirp`: linear frequency sweep across the trajectory.
  - Smooth inputs ensure that analytical second derivatives (`ddx`) remain well-defined everywhere without step discontinuities.
- **Top-level configuration block**: Exposed all simulation, control, split size, and video parameters as uppercase variables at the top of `generate_pendulum_video.py`.
- **Train / Val / Test splits & extra saved fields**:
  - Generates three separate `.npz` files (`pendulum_train.npz`, `pendulum_val.npz`, `pendulum_test.npz`) in `float32` (matching PyTorch defaults and halving disk size).
  - Stacks trajectories along axis 0 (`N = n_ics * n_steps`) for mixed mini-batch training.
  - Added `u` (control torque), `ddz` (true angular acceleration $\ddot{\theta}$), `traj_id` (trajectory index per frame), and `controls` (control label per trajectory).
- **Combined MP4 grid visualization**: Added `save_grid_mp4()` using `matplotlib.animation.FuncAnimation` and `ffmpeg` to play all trajectories simultaneously in a labeled grid video with live $t$ and $u(t)$ readouts.
- **Continuous unwrapped angle `z` & reduced full turns**: Removed the in-place `wrap_to_pi()` mutation from `pendulum_to_movie()` so `z` stays continuous without $2\pi$ jumps (since `sin`/`cos` in the frame renderer are already $2\pi$-periodic). Lowered `AMPLITUDE_RANGE` (`(0.15, 0.45)`) and added `MAX_IC_ENERGY = 0.5` so actuated swings stay mostly oscillatory rather than spinning over $\pm\pi$.
- **Cleanup**: Removed the dead commented-out duplicate code from the original `generate_pendulum_data()`.

---

## 4. How the Code Works

The pipeline in `generate_pendulum_video.py` runs in six stages:

1. **Configuration (`N_TRAIN_ICS`, `CONTROL_TYPES`, etc.)**  
   All tunable settings live at the top of the file. A single seeded NumPy RNG (`np.random.default_rng(SEED)`) controls reproducibility across splits.
2. **Initial Condition Sampling (`sample_initial_conditions`)**  
   Samples $(\theta_0, \dot{\theta}_0)$ uniformly in $[-\pi, \pi] \times [-2.1, 2.1]$ and rejects states with mechanical energy $\tfrac{1}{2}I\dot{\theta}_0^2 - mgl\cos\theta_0 > \text{MAX\_IC\_ENERGY}\cdot mgl$ (default `MAX_IC_ENERGY = 0.5`), keeping initial conditions well below the separatrix.
3. **Control Signal & ODE Integration (`make_control_func`, `generate_split`)**  
   Each trajectory cycles through `CONTROL_TYPES` (`none`, `sine`, `sphs`, `chirp`) with randomized amplitude, frequency, and phase. `scipy.integrate.odeint` integrates:
   $$\dot{z}_1 = z_2, \qquad \dot{z}_2 = \frac{-mgl\sin(z_1) - b z_2 + u(t)}{I}$$
   on $t \in [0, 10)$ with $\Delta t = 0.02$ (500 time steps). Both $u(t)$ and the true derivatives $\dot{z} = [\dot{\theta}, \ddot{\theta}]$ are recorded at every step.
4. **Frame Rendering & Analytical Derivatives (`pendulum_to_movie`)**  
   On a $51 \times 51$ grid $(y_1, y_2) \in [-1.5, 1.5]^2$, each continuous angle $\theta$ is rendered directly as a Gaussian blob at the bob position $(\cos(\theta - \pi/2), \sin(\theta - \pi/2))$ (no wrapping is applied to `z`, avoiding $2\pi$ discontinuities):
   $$x(y_1, y_2, t) = \exp\!\left(-\frac{(y_1 - \cos(\theta - \pi/2))^2 + (y_2 - \sin(\theta - \pi/2))^2}{0.05}\right)$$
   First and second frame time derivatives (`dx`, `ddx`) are computed analytically via the chain rule using $\dot{\theta}$ and $\ddot{\theta} = (-mgl\sin(\theta) - b\dot{\theta} + u(t)) / I$, so the effects of damping and applied torque are exact in `ddx`.
5. **Stacking & Saving (`generate_split`, `np.savez`)**  
   All trajectories are flattened and stacked along axis 0:
   - `x`, `dx`, `ddx`: shape `(n_ics * 500, 2601)`
   - `z`, `dz`, `ddz`, `u`: shape `(n_ics * 500, 1)`
   - `traj_id`: shape `(n_ics * 500,)`
   - `t`: shape `(500,)`, `controls`: shape `(n_ics,)`, plus scalars `n_ics`, `n_steps`, `img_size`, `m`, `l`, `g`, `I`, `b`.
6. **Grid Video Rendering (`save_grid_mp4`)**  
   Reshapes `x` back to `(n_ics, 500, 51, 51)` and `u` to `(n_ics, 500)`, arranges up to `VIDEO_MAX_TRAJS` trajectories in a square-ish subplot grid, updates each frame and its live `u(t)` label, and encodes an H.264 MP4 at 50 fps (`1 / DT`) using `ffmpeg`.

---

## 5. How to Run & Use the Output

### Install Dependencies
```bash
pip install -r data_generating/requirements.txt
```
*(Requires `ffmpeg` installed on your system PATH for `.mp4` export.)*

### Generate Datasets and Grid Video
Edit the variables at the top of `data_generating/generate_pendulum_video.py` (for example, set `N_TRAIN_ICS = 100`, `N_VAL_ICS = 10`, `N_TEST_ICS = 10` for full-scale training), then run:
```bash
python3 data_generating/generate_pendulum_video.py
```

### Load in Python / PyTorch
```python
import numpy as np

data = np.load("data_generating/pendulum_train.npz")
x = data["x"]      # (N, 2601) flattened 51x51 frames
dx = data["dx"]    # (N, 2601) first time derivative of frames
ddx = data["ddx"]  # (N, 2601) second time derivative of frames
u = data["u"]      # (N, 1)    applied pivot torque
z = data["z"]      # (N, 1)    ground-truth angle (for evaluation only)
ddz = data["ddz"]  # (N, 1)    ground-truth angular acceleration
```
