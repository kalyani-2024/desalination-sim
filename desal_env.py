"""
desal_env.py
============
Realistic OpenAI Gymnasium environment for a UAE SWRO desalination plant.

Data sources integrated:
  - Solar irradiance  : NASA POWER (real satellite data, Dubai)
  - Electricity cost  : DEWA published slab tariff + fuel surcharge
  - Water demand      : Calibrated synthetic, anchored to DEWA public stats

Plant modelled:
  - Technology        : Seawater Reverse Osmosis (SWRO)
  - Capacity          : ~63 MIGD  ≈ 11,928 m³/h
  - Specific energy   : 3.5 kWh/m³  (modern SWRO, per DEWA/Masdar specs)
  - Storage tank      : 500,000 m³   (~42 h of average production)

RL problem:
  At every hourly step, the agent decides how hard to run the plant
  (action 0–1 mapped to min→max production). The goal is to shift
  production toward cheap/solar hours and rely on storage during
  expensive peak-grid hours, without ever running dry.

Observation space (7 features, all normalised to [0, 1]):
  0  tank_level_norm       : current storage as fraction of capacity
  1  solar_norm            : solar irradiance (0=dark, 1=peak)
  2  demand_norm           : water demand as fraction of plant max
  3  tod_cost_norm         : time-of-day marginal cost multiplier (normalised)
  4  hour_norm             : hour of day / 23
  5  month_norm            : month / 11 (season signal)
  6  slab_position_norm    : monthly kWh consumed / 6,000,000 (tariff slab pos.)

Action space:
  1D continuous Box [0, 1] — plant production rate (0=min, 1=max throughput)

Reward:
  r_t = -(energy_cost + shortage_penalty + overflow_penalty) / scale
  Negative rewards → agent minimises cost while avoiding shortages/overflows.
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from dewa_tariff import compute_hourly_cost, get_tod_multiplier


# ── Physical plant constants ──────────────────────────────────────────────────

PLANT_MAX_M3H   = 11_928.0    # m³/h  — 63 MIGD SWRO max throughput
PLANT_MIN_M3H   =  2_000.0    # m³/h  — minimum viable operating rate
TANK_CAPACITY   = 500_000.0   # m³    — ~42 h buffer at average demand
TANK_MIN_SAFE   =  25_000.0   # m³    — 5% of capacity — red-line threshold
TANK_MAX_SAFE   = 475_000.0   # m³    — 95% — overflow warning threshold
SWRO_KWH_PER_M3 =      3.5    # kWh/m³ — specific energy (modern SWRO)
MAX_RAMP_FRAC   =      0.15   # max change in production fraction per step

# ── Reward scaling ────────────────────────────────────────────────────────────
# Divide raw AED costs so rewards sit in a comfortable range for RL training.

REWARD_SCALE      = 80_000.0
SHORTAGE_PENALTY  = 40_000.0   # AED-equivalent per step in shortage
OVERFLOW_PENALTY  = 10_000.0   # AED-equivalent per step near overflow
RAMP_PENALTY      = 500.0      # AED-equivalent per unit of ramp (smooth ops)

# ── Episode config ────────────────────────────────────────────────────────────

EPISODE_HOURS     = 24 * 7     # 1 week per episode
OBS_DIM           = 7
MAX_TOD_MULT      = 1.40       # used for normalisation


class DesalinationEnv(gym.Env):
    """
    Gymnasium environment for DEWA-style SWRO desalination plant scheduling.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, data_path: str = "demand_dubai.csv",
                 episode_hours: int = EPISODE_HOURS,
                 render_mode=None):
        super().__init__()

        self.data          = pd.read_csv(data_path, parse_dates=["datetime"])
        self.episode_hours = episode_hours
        self.render_mode   = render_mode

        # Guard: need at least one full episode in the dataset
        assert len(self.data) > episode_hours + 1, (
            f"Dataset too short ({len(self.data)} rows) for "
            f"episode_hours={episode_hours}"
        )

        self.observation_space = spaces.Box(
            low=np.zeros(OBS_DIM, dtype=np.float32),
            high=np.ones(OBS_DIM, dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )

        # Mutable state (reset in reset())
        self.current_step    = 0
        self.start_idx       = 0
        self.tank_level      = TANK_CAPACITY * 0.5
        self.monthly_kwh     = 0.0
        self.current_month   = None
        self.prev_action     = 0.5   # for ramp penalty

        # Logging buffers (filled during episode, used by evaluate.py)
        self._log: dict = {}

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        max_start = len(self.data) - self.episode_hours - 1
        self.start_idx = int(self.np_random.integers(0, max_start))
        self.current_step  = 0
        self.tank_level    = TANK_CAPACITY * 0.5
        self.monthly_kwh   = 0.0
        self.prev_action   = 0.5

        row = self.data.iloc[self.start_idx]
        self.current_month = int(row["datetime"].month)

        # Reset episode log
        self._log = {k: [] for k in [
            "datetime", "production_m3h", "demand_m3h",
            "tank_level_m3", "solar_wm2", "energy_kwh",
            "cost_aed", "reward", "action",
        ]}

        return self._get_obs(), {}

    def step(self, action):
        row  = self.data.iloc[self.start_idx + self.current_step]
        hour = int(row["datetime"].hour)
        month= int(row["datetime"].month)

        # Reset monthly kWh when calendar month rolls over
        if month != self.current_month:
            self.monthly_kwh   = 0.0
            self.current_month = month

        # ── Decode action ─────────────────────────────────────────────────────
        act_clipped = float(np.clip(action[0], 0.0, 1.0))

        # Enforce ramp-rate limit (smooth plant operation)
        act_clipped = float(np.clip(
            act_clipped,
            self.prev_action - MAX_RAMP_FRAC,
            self.prev_action + MAX_RAMP_FRAC,
        ))

        production = PLANT_MIN_M3H + act_clipped * (PLANT_MAX_M3H - PLANT_MIN_M3H)

        # ── Energy & cost ─────────────────────────────────────────────────────
        kwh_this_hour = production * SWRO_KWH_PER_M3
        cost_aed      = compute_hourly_cost(kwh_this_hour, self.monthly_kwh, hour)
        self.monthly_kwh += kwh_this_hour

        # ── Water balance ─────────────────────────────────────────────────────
        demand      = float(row["demand_m3h"])
        self.tank_level = float(np.clip(
            self.tank_level + production - demand,
            0.0, TANK_CAPACITY,
        ))

        # ── Penalties ─────────────────────────────────────────────────────────
        shortage = SHORTAGE_PENALTY if self.tank_level < TANK_MIN_SAFE else 0.0
        overflow = OVERFLOW_PENALTY if self.tank_level > TANK_MAX_SAFE else 0.0
        ramp_pen = RAMP_PENALTY * abs(act_clipped - self.prev_action)

        self.prev_action = act_clipped

        # ── Reward ────────────────────────────────────────────────────────────
        reward = -(cost_aed + shortage + overflow + ramp_pen) / REWARD_SCALE

        # ── Logging ───────────────────────────────────────────────────────────
        self._log["datetime"].append(row["datetime"])
        self._log["production_m3h"].append(round(production, 1))
        self._log["demand_m3h"].append(round(demand, 1))
        self._log["tank_level_m3"].append(round(self.tank_level, 1))
        self._log["solar_wm2"].append(float(row.get("solar_wm2", 0.0)))
        self._log["energy_kwh"].append(round(kwh_this_hour, 2))
        self._log["cost_aed"].append(round(cost_aed, 2))
        self._log["reward"].append(round(reward, 5))
        self._log["action"].append(round(act_clipped, 4))

        # ── Termination ───────────────────────────────────────────────────────
        self.current_step += 1
        terminated = self.current_step >= self.episode_hours
        truncated  = False

        return self._get_obs(), reward, terminated, truncated, {}

    def get_episode_log(self) -> pd.DataFrame:
        """Return this episode's step-by-step log as a DataFrame."""
        return pd.DataFrame(self._log)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        row  = self.data.iloc[self.start_idx + self.current_step]
        hour = int(row["datetime"].hour)
        month= int(row["datetime"].month)

        obs = np.array([
            self.tank_level / TANK_CAPACITY,
            float(row.get("solar_norm", 0.0)),
            float(row["demand_m3h"]) / PLANT_MAX_M3H,
            get_tod_multiplier(hour) / MAX_TOD_MULT,
            hour / 23.0,
            (month - 1) / 11.0,
            min(self.monthly_kwh / 6_000_000.0, 1.0),
        ], dtype=np.float32)

        return np.clip(obs, 0.0, 1.0)

    def render(self):
        if self.render_mode == "human":
            row = self.data.iloc[self.start_idx + self.current_step - 1]
            print(
                f"[{row['datetime']}]  "
                f"tank={self.tank_level/1000:.1f}k m³  "
                f"step={self.current_step}/{self.episode_hours}"
            )
