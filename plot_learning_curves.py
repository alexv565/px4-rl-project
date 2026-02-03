import os
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt

# ---- CONFIG: adjust paths here if needed ----
LOG_DIRS = {
    "drone": "tb_logs_hpc/PPO_1",                    # root PPO_1 run
    "ugv_scratch": "tb_logs_hpc/ugv/PPO_1",          # UGV scratch
    "ugv_from_drone": "tb_logs_hpc/ugv_from_drone/PPO_2",  # UGV from drone (later PPO_2 run)
}


TAGS = {
    "reward": "rollout/ep_rew_mean",
    "ep_len": "rollout/ep_len_mean",
    "explained_var": "train/explained_variance",
}
# ---------------------------------------------

def load_scalar(logdir, tag):
    """Load a scalar time-series from a single TB event file."""
    if not os.path.isdir(logdir):
        raise FileNotFoundError(f"Log directory not found: {logdir}")

    ea = event_accumulator.EventAccumulator(
        logdir,
        size_guidance={event_accumulator.SCALARS: 0},
    )
    ea.Reload()

    if tag not in ea.Tags().get("scalars", []):
        available = ea.Tags().get("scalars", [])
        raise KeyError(
            f"Tag '{tag}' not found in {logdir}. Available tags: {available}"
        )

    scalars = ea.Scalars(tag)
    steps = [s.step for s in scalars]
    values = [s.value for s in scalars]
    return steps, values


def plot_metric(tag_name, tag):
    plt.figure()
    for label, logdir in LOG_DIRS.items():
        try:
            steps, values = load_scalar(logdir, tag)
        except (FileNotFoundError, KeyError) as e:
            print(f"[WARN] Skipping {label}: {e}")
            continue

        plt.plot(steps, values, label=label)

    plt.xlabel("Timesteps")
    plt.ylabel(tag_name)
    plt.title(f"{tag_name} vs Timesteps")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_name = f"{tag_name.replace('/', '_')}.png"
    plt.savefig(out_name, dpi=150)
    print(f"Saved {out_name}")


def main():
    # Reward curves
    plot_metric("rollout/ep_rew_mean", TAGS["reward"])
    # Episode length curves
    plot_metric("rollout/ep_len_mean", TAGS["ep_len"])
    # Explained variance curves
    plot_metric("train/explained_variance", TAGS["explained_var"])


if __name__ == "__main__":
    main()
