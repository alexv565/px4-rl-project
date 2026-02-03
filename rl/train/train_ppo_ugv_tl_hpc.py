# rl/train/train_ppo_ugv_tl_hpc.py

import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.envs.ugv_env import UGVEnv


DRONE_MODEL_PATH = "models_hpc/drone/best_model.zip"   # <-- update if needed
UGV_TL_MODEL_DIR = "models_hpc/ugv_from_drone"
UGV_TL_BEST_DIR = os.path.join(UGV_TL_MODEL_DIR, "best")


def make_ugv_env():
    env = UGVEnv()
    env = Monitor(env)
    return env


def build_ugv_model():
    """
    Create a fresh UGV PPO model (same net arch as the drone model).
    """
    env = DummyVecEnv([make_ugv_env])
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./tb_logs_hpc/ugv_from_drone",
    )
    return model


def load_drone_backbone(drone_path: str, target_model: PPO):
    """
    Load the trained drone PPO and copy over the shared network parts
    (features_extractor + mlp_extractor) into the UGV model.

    We intentionally DO NOT copy the final action/value heads,
    because the action spaces differ between drone and UGV.
    """
    if not os.path.exists(drone_path):
        raise FileNotFoundError(f"Drone model not found at {drone_path}")

    print(f"[TL] Loading drone model from: {drone_path}")
    drone_model = PPO.load(drone_path)

    # Sanity check: same obs dim
    print("[TL] Drone obs space:", drone_model.observation_space)
    print("[TL] UGV   obs space:", target_model.observation_space)

    with torch.no_grad():
        # For MlpPolicy, the features_extractor is usually just a Flatten(), but we copy anyway.
        target_model.policy.features_extractor.load_state_dict(
            drone_model.policy.features_extractor.state_dict(), strict=False
        )

        # Copy the shared torso (mlp_extractor) for both policy and value.
        target_model.policy.mlp_extractor.load_state_dict(
            drone_model.policy.mlp_extractor.state_dict(), strict=False
        )

    print("[TL] Copied backbone weights from drone -> UGV.")


def main():
    os.makedirs(UGV_TL_MODEL_DIR, exist_ok=True)
    os.makedirs(UGV_TL_BEST_DIR, exist_ok=True)

    # 1) Build UGV model
    model = build_ugv_model()

    # 2) Load drone backbone into this UGV model
    load_drone_backbone(DRONE_MODEL_PATH, model)

    # 3) Set up eval callback for saving best UGV-from-drone model
    eval_env = DummyVecEnv([make_ugv_env])
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=UGV_TL_BEST_DIR,
        log_path="./tb_logs_hpc/ugv_from_drone_eval",
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    # 4) Train
    total_timesteps = 300_000  # same budget as baseline
    print(f"[TL] Starting UGV training from drone backbone for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    # 5) Save final model
    final_path = os.path.join(UGV_TL_MODEL_DIR, "ppo_ugv_from_drone_final")
    model.save(final_path)
    print(f"[TL] Training complete. Final model saved to {final_path}")


if __name__ == "__main__":
    main()
