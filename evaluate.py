"""
evaluate.py
===========
Evaluates the trained RL agent on held-out test data and compares it
against two baselines:

  Baseline 1 — Flat schedule
    Plant runs at a constant fraction of capacity regardless of price or solar.
    Mimics the old-fashioned "set it and forget it" approach.

  Baseline 2 — Rule-based (tank threshold)
    Ramp production up when tank is low, down when tank is high.
    No awareness of energy cost or solar availability.

Outputs (saved to ./results/):
  results_rl.csv          — step-by-step RL agent log
  results_flat.csv        — flat schedule log
  results_rule.csv        — rule-based log
  summary.csv             — KPI comparison table
  plots/                  — PNG charts

Usage:
    python evaluate.py                    # uses models/latest_run.json
    python evaluate.py --model-dir models/ppo_20240101_120000
    python evaluate.py --weeks 4          # evaluate over 4 weeks
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")    # headless — works in VS Code terminal too
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from desal_env import (
    DesalinationEnv,
    TANK_CAPACITY, TANK_MIN_SAFE, TANK_MAX_SAFE,
    PLANT_MAX_M3H, PLANT_MIN_M3H, SWRO_KWH_PER_M3,
)
from dewa_tariff import compute_hourly_cost


# ── Baseline controllers ──────────────────────────────────────────────────────

def flat_schedule_action(obs, target_frac: float = 0.72) -> np.ndarray:
    """
    Always produce at a constant fraction of capacity.
    target_frac=0.72 ≈ average utilisation from DEWA stats.
    """
    return np.array([target_frac], dtype=np.float32)


def rule_based_action(obs) -> np.ndarray:
    """
    Simple tank-level threshold controller.
    obs[0] = tank level (0–1).  No awareness of price or solar.
    """
    tank_norm = float(obs[0])
    if tank_norm < 0.30:
        return np.array([0.95], dtype=np.float32)   # tank low → run hard
    elif tank_norm < 0.50:
        return np.array([0.75], dtype=np.float32)
    elif tank_norm < 0.70:
        return np.array([0.60], dtype=np.float32)
    elif tank_norm < 0.85:
        return np.array([0.45], dtype=np.float32)
    else:
        return np.array([0.25], dtype=np.float32)   # tank high → ease back


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(env: DesalinationEnv,
                policy,
                label: str,
                weeks: int = 1) -> pd.DataFrame:
    """
    Run one or more consecutive weeks and return the step log.

    policy can be:
        - a callable(obs) → action   (baselines)
        - a stable-baselines3 model  (RL agent)
    """
    all_logs = []
    obs, _   = env.reset()

    monthly_kwh = 0.0
    current_month = None

    for _ in range(env.episode_hours * weeks):
        if isinstance(policy, (PPO, SAC)):
            action, _ = policy.predict(obs, deterministic=True)
        else:
            action = policy(obs)

        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()   # seamless multi-week rollout

    log = env.get_episode_log()
    log["label"] = label
    return log


# ── KPI computation ───────────────────────────────────────────────────────────

def compute_kpis(log: pd.DataFrame) -> dict:
    total_cost   = log["cost_aed"].sum()
    total_kwh    = log["energy_kwh"].sum()
    avg_tank_pct = (log["tank_level_m3"] / TANK_CAPACITY * 100).mean()
    shortage_hrs = (log["tank_level_m3"] < TANK_MIN_SAFE).sum()
    overflow_hrs = (log["tank_level_m3"] > TANK_MAX_SAFE).sum()
    demand_met   = (log["production_m3h"] + log["tank_level_m3"].diff().fillna(0)
                    >= log["demand_m3h"] * 0.99).mean() * 100

    return {
        "label":             log["label"].iloc[0],
        "total_cost_aed":    round(total_cost, 0),
        "total_energy_kwh":  round(total_kwh, 0),
        "avg_tank_pct":      round(avg_tank_pct, 1),
        "shortage_hours":    int(shortage_hrs),
        "overflow_hours":    int(overflow_hrs),
        "demand_met_pct":    round(demand_met, 2),
        "cost_per_m3_aed":   round(total_cost / log["production_m3h"].sum(), 4),
        "avg_hourly_cost":   round(total_cost / len(log), 0),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

COLOURS = {
    "RL (PPO)":   "#1a7fc1",
    "Flat":       "#e07b39",
    "Rule-based": "#5aab61",
}
DEFAULT_COLOUR = "#888888"


def plot_all(logs: dict[str, pd.DataFrame], kpis: list[dict], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # ── Plot 1: Tank level comparison ────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("UAE Desalination RL — Test Week Results", fontsize=14, fontweight="bold")

    for label, log in logs.items():
        col = COLOURS.get(label, DEFAULT_COLOUR)
        x   = pd.to_datetime(log["datetime"])

        # Panel 1: Tank level
        axes[0].plot(x, log["tank_level_m3"] / 1000, label=label, color=col, linewidth=1.5)

    axes[0].axhline(TANK_MIN_SAFE / 1000, color="red",    linestyle="--", linewidth=1,
                    label=f"Min safe ({TANK_MIN_SAFE/1000:.0f}k m³)")
    axes[0].axhline(TANK_MAX_SAFE / 1000, color="orange", linestyle="--", linewidth=1,
                    label=f"Max safe ({TANK_MAX_SAFE/1000:.0f}k m³)")
    axes[0].set_ylabel("Storage tank (× 1,000 m³)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_ylim(0, TANK_CAPACITY / 1000 * 1.05)
    axes[0].grid(alpha=0.3)

    # Panel 2: Production rate
    for label, log in logs.items():
        col = COLOURS.get(label, DEFAULT_COLOUR)
        x   = pd.to_datetime(log["datetime"])
        axes[1].plot(x, log["production_m3h"] / 1000, label=label, color=col, linewidth=1.2)

    first_log = next(iter(logs.values()))
    x = pd.to_datetime(first_log["datetime"])
    axes[1].fill_between(x, first_log["demand_m3h"] / 1000,
                         alpha=0.15, color="gray", label="Demand")
    axes[1].set_ylabel("Production (× 1,000 m³/h)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Hourly energy cost
    for label, log in logs.items():
        col = COLOURS.get(label, DEFAULT_COLOUR)
        x   = pd.to_datetime(log["datetime"])
        axes[2].plot(x, log["cost_aed"], label=label, color=col, linewidth=1.2)

    axes[2].set_ylabel("Hourly cost (AED)")
    axes[2].set_xlabel("Date / Time")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

    plt.tight_layout()
    p = f"{out_dir}/01_tank_production_cost.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")

    # ── Plot 2: Solar vs production correlation ────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, log in logs.items():
        col = COLOURS.get(label, DEFAULT_COLOUR)
        ax.scatter(log["solar_wm2"], log["production_m3h"] / 1000,
                   alpha=0.25, s=6, color=col, label=label)
    ax.set_xlabel("Solar irradiance (W/m²)")
    ax.set_ylabel("Production rate (× 1,000 m³/h)")
    ax.set_title("Solar irradiance vs plant production rate\n(RL should cluster top-right — produce more when solar is abundant)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    p = f"{out_dir}/02_solar_vs_production.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")

    # ── Plot 3: KPI bar chart ─────────────────────────────────────────────
    labels_list  = [k["label"] for k in kpis]
    costs        = [k["total_cost_aed"] for k in kpis]
    savings_pct  = [(costs[0] - c) / costs[0] * 100 for c in costs]
    colours_list = [COLOURS.get(l, DEFAULT_COLOUR) for l in labels_list]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("KPI comparison — RL vs baselines", fontsize=13, fontweight="bold")

    axes[0].bar(labels_list, costs, color=colours_list, edgecolor="white", width=0.5)
    axes[0].set_title("Total energy cost (AED)")
    axes[0].set_ylabel("AED")
    for i, v in enumerate(costs):
        axes[0].text(i, v * 1.01, f"{v:,.0f}", ha="center", fontsize=9)

    axes[1].bar(labels_list, savings_pct, color=colours_list, edgecolor="white", width=0.5)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_title("Cost saving vs flat baseline (%)")
    axes[1].set_ylabel("% saving")
    for i, v in enumerate(savings_pct):
        axes[1].text(i, v + 0.3, f"{v:+.1f}%", ha="center", fontsize=9)

    shortage_hrs = [k["shortage_hours"] for k in kpis]
    axes[2].bar(labels_list, shortage_hrs, color=colours_list, edgecolor="white", width=0.5)
    axes[2].set_title("Hours below min-safe tank level")
    axes[2].set_ylabel("Hours")
    for i, v in enumerate(shortage_hrs):
        axes[2].text(i, max(v, 0.2), str(v), ha="center", fontsize=9)

    plt.tight_layout()
    p = f"{out_dir}/03_kpi_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")

    # ── Plot 4: Cost by hour-of-day ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, log in logs.items():
        col       = COLOURS.get(label, DEFAULT_COLOUR)
        log       = log.copy()
        log["hour"] = pd.to_datetime(log["datetime"]).dt.hour
        hourly_avg  = log.groupby("hour")["cost_aed"].mean()
        ax.plot(hourly_avg.index, hourly_avg.values, marker="o", markersize=4,
                color=col, label=label, linewidth=1.5)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Avg hourly cost (AED)")
    ax.set_title("Average cost by hour of day\n(RL should cost less at peak hours 13–17)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.axvspan(13, 17, alpha=0.08, color="red", label="DEWA peak window")
    p = f"{out_dir}/04_cost_by_hour.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate(model_dir: str = None, weeks: int = 1):
    print("\n" + "=" * 60)
    print("  UAE Desalination RL — Evaluation")
    print("=" * 60)

    # Load metadata from training run
    if model_dir is None:
        meta_path = "models/latest_run.json"
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                "models/latest_run.json not found.\n"
                "Run 'python train.py' first, then re-run evaluate.py."
            )
        with open(meta_path) as f:
            meta = json.load(f)
        model_dir = meta["model_dir"]
    else:
        with open(f"{model_dir}/run_meta.json") as f:
            meta = json.load(f)

    algo      = meta["algo"]
    test_path = meta["test_data"]
    vecnorm   = meta["vecnorm"]

    print(f"\n[evaluate] Algorithm   : {algo.upper()}")
    print(f"[evaluate] Test data   : {test_path}")
    print(f"[evaluate] Model dir   : {model_dir}")
    print(f"[evaluate] Weeks       : {weeks}")

    # ── Load model ───────────────────────────────────────────────────────────
    AlgoClass = PPO if algo == "ppo" else SAC
    best_path = f"{model_dir}/best_model.zip"
    final_path= f"{model_dir}/final_model.zip"
    model_path= best_path if os.path.exists(best_path) else final_path

    # Wrap test env in same VecNormalize stats as training
    test_env_raw = DummyVecEnv([lambda: DesalinationEnv(data_path=test_path)])
    test_env     = VecNormalize.load(vecnorm, test_env_raw)
    test_env.training = False
    test_env.norm_reward = False

    model = AlgoClass.load(model_path, env=test_env)
    print(f"[evaluate] Loaded model: {model_path}")

    # ── Run RL agent ─────────────────────────────────────────────────────────
    rl_env = DesalinationEnv(data_path=test_path)

    # We need a wrapper that feeds normalised obs to the model
    # but logs raw environment data.  We do this manually below.

    obs_raw, _ = rl_env.reset()
    # Normalise obs using loaded VecNormalize stats
    obs_norm = test_env.normalize_obs(obs_raw.reshape(1, -1))

    rl_log_rows = []
    monthly_kwh = 0.0

    for _ in range(rl_env.episode_hours * weeks):
        action, _ = model.predict(obs_norm, deterministic=True)
        obs_raw, reward, terminated, truncated, _ = rl_env.step(action)
        obs_norm = test_env.normalize_obs(obs_raw.reshape(1, -1))
        if terminated or truncated:
            obs_raw, _ = rl_env.reset()
            obs_norm   = test_env.normalize_obs(obs_raw.reshape(1, -1))

    rl_log = rl_env.get_episode_log()
    rl_log["label"] = f"RL ({algo.upper()})"

    # ── Run baselines (plain env, no normalisation) ───────────────────────
    def run_baseline(policy_fn, label):
        env  = DesalinationEnv(data_path=test_path)
        obs, _ = env.reset()
        for _ in range(env.episode_hours * weeks):
            action = policy_fn(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
        log = env.get_episode_log()
        log["label"] = label
        return log

    print("\n[evaluate] Running flat-schedule baseline ...")
    flat_log = run_baseline(flat_schedule_action, "Flat")

    print("[evaluate] Running rule-based baseline ...")
    rule_log = run_baseline(rule_based_action, "Rule-based")

    # ── KPIs ─────────────────────────────────────────────────────────────────
    logs = {rl_log["label"].iloc[0]: rl_log,
            "Flat":       flat_log,
            "Rule-based": rule_log}

    kpis = [compute_kpis(rl_log), compute_kpis(flat_log), compute_kpis(rule_log)]
    kpi_df = pd.DataFrame(kpis)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(kpi_df.to_string(index=False))

    flat_cost = kpis[1]["total_cost_aed"]
    rl_cost   = kpis[0]["total_cost_aed"]
    saving    = (flat_cost - rl_cost) / flat_cost * 100
    print(f"\n  RL cost saving vs flat baseline : {saving:+.1f}%")
    print(f"  AED saved over test period      : {flat_cost - rl_cost:,.0f} AED")

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    rl_log.to_csv("results/results_rl.csv", index=False)
    flat_log.to_csv("results/results_flat.csv", index=False)
    rule_log.to_csv("results/results_rule.csv", index=False)
    kpi_df.to_csv("results/summary.csv", index=False)
    print("\n[evaluate] CSVs saved to results/")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("[evaluate] Generating plots ...")
    plot_all(logs, kpis, out_dir="results/plots")

    print("\n[evaluate] Done.  Open results/plots/ in VS Code to view charts.")
    print(f"           summary.csv → full KPI table\n")

    return kpi_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=None,
                        help="Path to a specific model directory (default: latest)")
    parser.add_argument("--weeks", type=int, default=1,
                        help="How many consecutive test weeks to evaluate (default: 1)")
    args = parser.parse_args()
    evaluate(model_dir=args.model_dir, weeks=args.weeks)
