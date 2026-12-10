import math
import os
import numpy as np
from scipy.integrate import odeint
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =============================================================================
# Configuration (edit these variables to change dataset & simulation settings)
# =============================================================================
N_TRAIN_ICS = 12          # Number of training trajectories (Champion et al. used 100)
N_VAL_ICS = 4             # Number of validation trajectories (Champion et al. used 10)
N_TEST_ICS = 4            # Number of test trajectories

T_END = 10.0              # Simulation duration in seconds
DT = 0.02                 # Time step (T_END / DT = 500 frames per trajectory)
IMG_SIZE = 51             # Frame resolution (51 x 51 grayscale)

# Physical parameters for damped torque-driven pendulum:
# I * theta_ddot + m * g * l * sin(theta) = -b * theta_dot + u(t)
MASS = 1.0                # Pendulum mass m
LENGTH = 1.0              # Pendulum length l
GRAVITY = 1.0             # Gravitational acceleration g (1.0 = Champion et al. normalized time scale)
INERTIA = MASS * LENGTH ** 2  # Moment of inertia I
DAMPING = 0.1             # Viscous damping coefficient b (0.0 = undamped)

# Control input types mixed across trajectories (inspired by Kaiser et al., SINDY-MPC)
# Available: "none", "sine", "sphs", "chirp"
CONTROL_TYPES = ["none", "sine", "sphs", "chirp"]
AMPLITUDE_RANGE = (0.15, 0.45) # Random torque amplitude range per trajectory
FREQ_RANGE = (0.4, 1.8)        # Random base frequency / period scaling range
SPHS_HARMONICS = 5             # Number of harmonics for Schroeder-phased signal
MAX_IC_ENERGY = 0.5            # Energy cap for initial conditions (keeps swings below +/- pi)

SEED = 42                 # Global random seed for reproducibility

VIDEO_SPLIT = "train"     # Which split to visualize ("train", "val", or "test")
VIDEO_MAX_TRAJS = 12      # Max trajectories shown together in the grid MP4
# =============================================================================


def make_control_func(control_type, rng):
    """Build a randomized smooth torque input u(t) for a single trajectory."""
    if control_type == "none":
        return lambda t: 0.0

    amp = rng.uniform(*AMPLITUDE_RANGE)
    freq = rng.uniform(*FREQ_RANGE)
    phase0 = rng.uniform(0, 2 * np.pi)

    if control_type == "sine":
        return lambda t: float(amp * np.sin(2 * np.pi * 0.25 * freq * t + phase0))

    if control_type == "sphs":
        # Schroeder-phased harmonic signal (Kaiser et al., SINDY-MPC)
        period = 5.0 / freq
        harmonics = np.arange(1, SPHS_HARMONICS + 1)
        phases = (2 * np.pi / SPHS_HARMONICS) * (harmonics * (harmonics + 1) / 2.0) + phase0
        scale = amp * np.sqrt(2.0 / SPHS_HARMONICS)
        return lambda t: float(scale * np.sum(np.cos(2 * np.pi * harmonics * t / period + phases)))

    if control_type == "chirp":
        # Smooth linear frequency sweep across the trajectory
        f0 = 0.1 * freq
        f1 = 0.6 * freq
        k = (f1 - f0) / T_END
        return lambda t: float(amp * np.cos(2 * np.pi * (f0 * t + 0.5 * k * t ** 2) + phase0))

    raise ValueError(f"Unknown control type: {control_type}")


def sample_initial_conditions(n_ics, rng):
    """Sample oscillating pendulum initial conditions well below the separatrix."""
    z0s = np.zeros((n_ics, 2))
    mgl = MASS * GRAVITY * LENGTH
    i = 0
    while i < n_ics:
        z0 = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-2.1, 2.1)])
        if 0.5 * INERTIA * z0[1] ** 2 - mgl * np.cos(z0[0]) > MAX_IC_ENERGY * mgl:
            continue
        z0s[i] = z0
        i += 1
    return z0s


def pendulum_to_movie(z, dz, n=IMG_SIZE):
    """Convert pendulum angles and derivatives into n x n frames and analytical time derivatives."""
    n_ics, n_samples = z.shape[0], z.shape[1]
    y1, y2 = np.meshgrid(np.linspace(-1.5, 1.5, n), np.linspace(1.5, -1.5, n))

    # Gaussian blob centered at the pendulum bob position
    create_image = lambda theta: np.exp(
        -((y1 - np.cos(theta - np.pi / 2)) ** 2 + (y2 - np.sin(theta - np.pi / 2)) ** 2) / 0.05
    )
    argument_derivative = lambda theta, dtheta: -1 / 0.05 * (
        2 * (y1 - np.cos(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * dtheta
        + 2 * (y2 - np.sin(theta - np.pi / 2)) * (-np.cos(theta - np.pi / 2)) * dtheta
    )
    argument_derivative2 = lambda theta, dtheta, ddtheta: -2 / 0.05 * (
        np.sin(theta - np.pi / 2) ** 2 * dtheta ** 2
        + (y1 - np.cos(theta - np.pi / 2)) * np.cos(theta - np.pi / 2) * dtheta ** 2
        + (y1 - np.cos(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * ddtheta
        + np.cos(theta - np.pi / 2) ** 2 * dtheta ** 2
        + (y2 - np.sin(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * dtheta ** 2
        + (y2 - np.sin(theta - np.pi / 2)) * (-np.cos(theta - np.pi / 2)) * ddtheta
    )

    x = np.zeros((n_ics, n_samples, n, n), dtype=np.float32)
    dx = np.zeros((n_ics, n_samples, n, n), dtype=np.float32)
    ddx = np.zeros((n_ics, n_samples, n, n), dtype=np.float32)

    for i in range(n_ics):
        for j in range(n_samples):
            theta = z[i, j, 0]
            img = create_image(theta)
            arg_d1 = argument_derivative(theta, dz[i, j, 0])
            arg_d2 = argument_derivative2(theta, dz[i, j, 0], dz[i, j, 1])
            x[i, j] = img
            dx[i, j] = img * arg_d1
            ddx[i, j] = img * (arg_d1 ** 2 + arg_d2)

    return x, dx, ddx


def generate_split(n_ics, rng):
    """Generate n_ics trajectories with varied initial conditions and control inputs, stacked for batching."""
    t = np.arange(0, T_END, DT)
    z0s = sample_initial_conditions(n_ics, rng)

    z = np.zeros((n_ics, t.size, 2), dtype=np.float32)
    dz = np.zeros_like(z)
    u = np.zeros((n_ics, t.size), dtype=np.float32)
    controls = []

    for i in range(n_ics):
        # Cycle evenly through CONTROL_TYPES so every input class is represented
        ctrl_type = CONTROL_TYPES[i % len(CONTROL_TYPES)]
        controls.append(ctrl_type)
        u_func = make_control_func(ctrl_type, rng)

        # Damped torque-driven pendulum: I*theta_ddot + m*g*l*sin(theta) = -b*theta_dot + u(t)
        f = lambda state, ti: [
            state[1],
            (-(MASS * GRAVITY * LENGTH) * np.sin(state[0]) - DAMPING * state[1] + u_func(ti)) / INERTIA,
        ]
        z[i] = odeint(f, z0s[i], t)
        u[i] = np.array([u_func(ti) for ti in t], dtype=np.float32)
        dz[i] = np.array([f(z[i, j], t[j]) for j in range(t.size)], dtype=np.float32)

    x, dx, ddx = pendulum_to_movie(z, dz, n=IMG_SIZE)

    # Stack trajectories along axis 0 for mini-batch training (N = n_ics * n_steps)
    n_total = n_ics * t.size
    return {
        "t": t.astype(np.float32),
        "n_ics": np.int32(n_ics),
        "n_steps": np.int32(t.size),
        "img_size": np.int32(IMG_SIZE),
        "controls": np.array(controls),
        "traj_id": np.repeat(np.arange(n_ics, dtype=np.int32), t.size),
        "x": x.reshape(n_total, -1),
        "dx": dx.reshape(n_total, -1),
        "ddx": ddx.reshape(n_total, -1),
        "z": z[:, :, 0].reshape(n_total, 1),
        "dz": z[:, :, 1].reshape(n_total, 1),
        "ddz": dz[:, :, 1].reshape(n_total, 1),
        "u": u.reshape(n_total, 1),
        "m": np.float32(MASS),
        "l": np.float32(LENGTH),
        "g": np.float32(GRAVITY),
        "I": np.float32(INERTIA),
        "b": np.float32(DAMPING),
    }


def save_grid_mp4(split_data, out_path, max_trajs=VIDEO_MAX_TRAJS):
    """Render all trajectories in a split side-by-side in a single MP4 video."""
    n_ics = min(int(split_data["n_ics"]), max_trajs)
    n_steps = int(split_data["n_steps"])
    img_size = int(split_data["img_size"])
    t = split_data["t"]
    controls = split_data["controls"]

    frames = split_data["x"].reshape(-1, n_steps, img_size, img_size)[:n_ics]
    u_trajs = split_data["u"].reshape(-1, n_steps)[:n_ics]
    fps = int(round(1.0 / (t[1] - t[0])))

    cols = math.ceil(math.sqrt(n_ics))
    rows = math.ceil(n_ics / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    axes = np.atleast_1d(axes).ravel()

    ims, titles = [], []
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n_ics:
            im = ax.imshow(frames[i, 0], cmap="gray", vmin=0.0, vmax=1.0, animated=True)
            title = ax.set_title(f"#{i} {controls[i]} | u={u_trajs[i, 0]:+.2f}", fontsize=8)
            ims.append(im)
            titles.append(title)

    suptitle = fig.suptitle(f"t = {t[0]:.2f}s", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    def update(frame_idx):
        suptitle.set_text(f"t = {t[frame_idx]:.2f}s")
        for i in range(n_ics):
            ims[i].set_array(frames[i, frame_idx])
            titles[i].set_text(f"#{i} {controls[i]} | u={u_trajs[i, frame_idx]:+.2f}")
        return [suptitle, *ims, *titles]

    anim = FuncAnimation(fig, update, frames=n_steps, blit=False)
    anim.save(out_path, writer="ffmpeg", fps=fps)
    plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    splits = {
        "train": generate_split(N_TRAIN_ICS, rng),
        "val": generate_split(N_VAL_ICS, rng),
        "test": generate_split(N_TEST_ICS, rng),
    }

    for name, data in splits.items():
        out_npz = os.path.join(base_dir, f"pendulum_{name}.npz")
        np.savez(out_npz, **data)
        print(
            f"[{name}] saved {out_npz} | x: {data['x'].shape}, u: {data['u'].shape}, "
            f"controls: {list(data['controls'])}"
        )

    grid_mp4 = os.path.join(base_dir, f"pendulum_{VIDEO_SPLIT}_grid.mp4")
    save_grid_mp4(splits[VIDEO_SPLIT], grid_mp4, max_trajs=VIDEO_MAX_TRAJS)
    print(f"Saved combined grid video to {grid_mp4}")
