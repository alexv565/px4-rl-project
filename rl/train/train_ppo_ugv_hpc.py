import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from rl.envs.ugv_env import UGVEnv


def make_env():
    """
    Helper to build a monitored UGV environment.
    """
    env = UGVEnv()
    env = Monitor(env)
    return env


def main():
    # Create training and evaluation environments
    env = make_env()
    eval_env = make_env()

    # Where to save logs and models
    tb_log_dir = "./tb_logs_hpc/ugv"
    best_model_dir = "./models_hpc/ugv_best"
    eval_log_dir = "./models_hpc/ugv_eval_logs"
    final_model_path = "./models_hpc/ppo_ugv_final"

    os.makedirs(tb_log_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=tb_log_dir,
    )

    # Evaluate every 50k timesteps, save best model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=50_000,  # timesteps between evals
        deterministic=True,
        render=False,
    )

    total_timesteps = 300_000  # match drone HPC run for now

    print(f"[UGV] Starting PPO training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    # Save the final model
    model.save(final_model_path)
    print(f"[UGV] Training complete. Final model saved to: {final_model_path}")


if __name__ == "__main__":
    main()