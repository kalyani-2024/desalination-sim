# UAE Desalination RL Simulation

Reinforcement learning agent that learns to schedule a Dubai SWRO desalination
plant to minimise electricity cost, using **real public data** from NASA and DEWA.

---

## Data sources

| Layer | Source | Realness |
|---|---|---|
| Solar irradiance | NASA POWER API (free) | Real satellite measurements |
| Temperature | NASA POWER API (free) | Real measured data |
| Electricity tariff | DEWA published slab rates | Official published rates |
| Fuel surcharge | DEWA official (6 fils/kWh) | Real current value |
| Plant capacity | DEWA press release (495 MIGD total) | Real infrastructure |
| Peak demand | DEWA Q3 2024 report (455 MIGD) | Real anchoring stat |
| Hourly demand shape | Calibrated synthetic | Anchored to real stats |

---

## Project structure

```
desalination-sim/
├── fetch_solar.py      ← Step 1: Download real NASA solar data
├── dewa_tariff.py      ← DEWA tariff model (official rates)
├── build_demand.py     ← Step 2: Build calibrated demand profile
├── desal_env.py        ← Gymnasium RL environment
├── train.py            ← Step 3: Train PPO/SAC agent
├── evaluate.py         ← Step 4: Compare RL vs baselines + plots
├── run_all.py          ← One-click full pipeline
├── requirements.txt
└── README.md
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (one command)
python run_all.py

# Or step by step:
python fetch_solar.py           # downloads real Dubai solar data (~30 sec)
python build_demand.py          # builds calibrated demand CSV
python train.py                 # trains PPO agent (300k steps, ~5–10 min)
python evaluate.py              # generates plots + KPI comparison

# For a fast test run (50k steps, ~1 min):
python run_all.py --quick
```

---

## What the RL agent learns

The agent observes:
- Current storage tank level
- Solar irradiance (how much cheap renewable energy is available)
- Water demand forecast
- Time of day (DEWA peak hours 13:00–17:00 = most expensive)
- Month / season

It learns to:
- **Run the plant harder** when solar is high (cheaper marginal cost)
- **Coast on stored water** during expensive peak-grid hours (13–17:00)
- **Never let the tank run dry** (shortage penalty)
- **Avoid overflow** (overflow penalty)

---

## Results interpretation

After running `evaluate.py`, open `results/plots/`:

| Chart | What to look for |
|---|---|
| `01_tank_production_cost.png` | RL should have smoother, lower-cost profile |
| `02_solar_vs_production.png` | RL dots should cluster top-right (high solar → high production) |
| `03_kpi_comparison.png` | RL bar should be shortest on cost, zero on shortage hours |
| `04_cost_by_hour.png` | RL should cost less at hours 13–17 than flat baseline |

---

## Extending the project

- **Multi-year training**: pass `--year 2022` to `fetch_solar.py` and stack CSVs
- **SAC instead of PPO**: `python train.py --algo sac`
- **Longer training**: `python train.py --timesteps 1000000`
- **Evaluate more weeks**: `python evaluate.py --weeks 4`

---

## Plant parameters (from DEWA public data)

| Parameter | Value | Source |
|---|---|---|
| Total DEWA capacity | 495 MIGD | DEWA 2024 |
| Simulated plant | 63 MIGD (~13% share) | Derived |
| Plant max throughput | 11,928 m³/h | Calculated |
| SWRO specific energy | 3.5 kWh/m³ | DEWA/Masdar specs |
| Storage tank | 500,000 m³ | Modelled (~42h buffer) |
| DEWA peak demand | 455 MIGD (Q3 2024) | DEWA press release |
