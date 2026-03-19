"""
train.py
========
Trains a PPO reinforcement learning agent on the realistic UAE
desalination environment using real NASA solar data and DEWA tariffs.

What this script does:
  1. Loads demand_dubai.csv (built by build_demand.py)
  2. Splits data  70% train / 30% test  (by time — no leakage)
  3. Wraps the train slice in a vectorised Gymnasium environment
  4. Trains a PPO agent (stable-baselines3) for N timesteps
  5. Saves the model + training stats to ./models/

Usage:
    python train.py                          # default PPO, 300k steps
    python train.py --algo sac              # use SAC instead
    python train.py --timesteps 500000      # longer training
    python train.py --timesteps 100000 --no-eval   # fast test run

Requirements:
    pip install stable-baselines3 gymnasium pandas numpy
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor

from desal_env import DesalinationEnv


# ── Hyper-parameters ──────────────────────────────────────────────────────────

PPO_KWARGS = dict(
    policy          = "MlpPolicy",
    learning_rate   = 3e-4,
    n_steps         = 2048,
    batch_size      = 256,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.005,
    verbose         = 1,
    policy_kwargs   = dict(net_arch=[256, 256]),  # 2 hidden layers × 256 units
)

SAC_KWARGS = dict(
    policy          = "MlpPolicy",
    learning_rate   = 3e-4,
    buffer_size     = 200_000,
    batch_size      = 256,
    gamma           = 0.99,
    tau             = 0.005,
    ent_coef        = "auto",
    verbose         = 1,
    policy_kwargs   = dict(net_arch=[256, 256]),
)


# ── Reward logging callback ───────────────────────────────────────────────────

class RewardLoggerCallback(BaseCallback):
    """Prints mean reward every N rollouts so you can watch training progress."""

    def __init__(self, print_every: int = 10_000):
        super().__init__()
        self.print_every = print_every
        self._ep_rewards = []
        self._next_print = print_every

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
        if self.num_timesteps >= self._next_print and self._ep_rewards:
            mean_r = np.mean(self._ep_rewards[-50:])
            print(f"  [step {self.num_timesteps:>8,}]  mean_ep_reward (last 50) = {mean_r:.4f}")
            self._next_print += self.print_every
        return True


# ── Main ──────────────────────────────────────────────────────────────────────

def make_env(data_path: str, seed: int = 0):
    """Factory for a single monitored environment."""
    def _init():
        env = DesalinationEnv(data_path=data_path)
        env = Monitor(env)
        return env
    return _init


def split_data(full_path: str, train_frac: float = 0.70) -> tuple[str, str]:
    """
    Split demand_dubai.csv into train / test CSV files (by time).
    Returns (train_path, test_path).
    """
    df         = pd.read_csv(full_path, parse_dates=["datetime"])
    split_idx  = int(len(df) * train_frac)
    train_df   = df.iloc[:split_idx].reset_index(drop=True)
    test_df    = df.iloc[split_idx:].reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    train_path = "data/demand_train.csv"
    test_path  = "data/demand_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[train] Data split:")
    print(f"  Train : {len(train_df):,} rows  → {train_path}")
    print(f"  Test  : {len(test_df):,} rows   → {test_path}")
    print(f"  Train period: {train_df['datetime'].iloc[0]} → {train_df['datetime'].iloc[-1]}")
    print(f"  Test  period: {test_df['datetime'].iloc[0]} → {test_df['datetime'].iloc[-1]}")
    return train_path, test_path


def train(algo: str = "ppo",
          timesteps: int = 300_000,
          data_path: str = "demand_dubai.csv",
          run_eval: bool = True,
          seed: int = 42):

    print("\n" + "=" * 60)
    print(f"  UAE Desalination RL — Training ({algo.upper()})")
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ── Validate the environment first ──────────────────────────────────────
    print("\n[train] Running environment sanity check ...")
    _env = DesalinationEnv(data_path=data_path)
    check_env(_env, warn=True)
    print("[train] Environment check passed.\n")

    # ── Split data ───────────────────────────────────────────────────────────
    train_path, test_path = split_data(data_path)

    # ── Vectorised training environment ─────────────────────────────────────
    train_env = DummyVecEnv([make_env(train_path, seed=seed)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True,
                             clip_obs=10.0, clip_reward=10.0)

    # ── Eval environment (uses test data, not normalised the same way) ───────
    if run_eval:
        eval_env = DummyVecEnv([make_env(test_path, seed=seed + 1)])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                                training=False, clip_obs=10.0)

    # ── Model ────────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    run_id   = f"{algo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model_dir= f"models/{run_id}"
    os.makedirs(model_dir, exist_ok=True)

    AlgoClass = PPO if algo.lower() == "ppo" else SAC
    kwargs    = PPO_KWARGS.copy() if algo.lower() == "ppo" else SAC_KWARGS.copy()
    kwargs["seed"] = seed

    model = AlgoClass(env=train_env, **kwargs)

    # ── Callbacks ────────────────────────────────────────────────────────────
    callbacks = [RewardLoggerCallback(print_every=20_000)]

    if run_eval:
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=model_dir,
            log_path=model_dir,
            eval_freq=max(10_000, timesteps // 20),
            n_eval_episodes=5,
            deterministic=True,
            verbose=1,
        )
        callbacks.append(eval_cb)

    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000, timesteps // 6),
        save_path=model_dir,
        name_prefix="checkpoint",
        verbose=0,
    )
    callbacks.append(ckpt_cb)

    # ── Train ────────────────────────────────────────────────────────────────
    print(f"\n[train] Starting training for {timesteps:,} timesteps ...")
    print(f"  Algorithm   : {algo.upper()}")
    print(f"  Model dir   : {model_dir}")
    print(f"  Network     : {kwargs['policy_kwargs']['net_arch']}")
    print()

    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    # ── Save final model + VecNormalize stats ─────────────────────────────
    final_path  = f"{model_dir}/final_model"
    vecnorm_path= f"{model_dir}/vecnormalize.pkl"

    model.save(final_path)
    train_env.save(vecnorm_path)

    print(f"\n[train] Training complete.")
    print(f"  Final model   : {final_path}.zip")
    print(f"  VecNormalize  : {vecnorm_path}")
    print(f"  Best model    : {model_dir}/best_model.zip  (if eval enabled)")

    # Save metadata so evaluate.py can find the right files
    meta = {
        "algo":         algo,
        "timesteps":    timesteps,
        "run_id":       run_id,
        "model_dir":    model_dir,
        "final_model":  final_path + ".zip",
        "vecnorm":      vecnorm_path,
        "train_data":   train_path,
        "test_data":    test_path,
        "seed":         seed,
        "trained_at":   datetime.now().isoformat(),
    }
    import json
    meta_path = f"{model_dir}/run_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Also write a "latest" pointer for evaluate.py convenience
    with open("models/latest_run.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Run metadata  : {meta_path}")
    print(f"  Latest ptr    : models/latest_run.json")
    print(f"\n  Run 'python evaluate.py' to see results.\n")

    return model, train_env, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent on UAE desalination env.")
    parser.add_argument("--algo",       default="ppo",          choices=["ppo", "sac"])
    parser.add_argument("--timesteps",  type=int, default=300_000)
    parser.add_argument("--data",       default="demand_dubai.csv")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--no-eval",    action="store_true",
                        help="Skip evaluation callback (faster, no test split needed)")
    args = parser.parse_args()

    train(
        algo       = args.algo,
        timesteps  = args.timesteps,
        data_path  = args.data,
        run_eval   = not args.no_eval,
        seed       = args.seed,
    )
