"""
run_all.py
==========
One-click pipeline: fetch data → build demand → train → evaluate.
Perfect for your first end-to-end run.

Usage:
    python run_all.py                        # full pipeline, 300k steps
    python run_all.py --quick               # fast test: 50k steps, skip NASA
    python run_all.py --timesteps 500000    # longer training
    python run_all.py --skip-fetch          # reuse existing solar CSV
"""

import os
import sys
import argparse
import subprocess


def run(cmd: str, label: str):
    print(f"\n{'='*60}")
    print(f"  STEP: {label}")
    print(f"  CMD : {cmd}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n[run_all] ERROR in step '{label}'. Fix the issue and re-run.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year",        type=int, default=2023)
    parser.add_argument("--timesteps",   type=int, default=300_000)
    parser.add_argument("--algo",        default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--weeks",       type=int, default=1,
                        help="Evaluation weeks")
    parser.add_argument("--skip-fetch",  action="store_true",
                        help="Skip NASA POWER fetch (reuse existing CSV)")
    parser.add_argument("--quick",       action="store_true",
                        help="Quick test: 50k steps, skip fetch if CSV exists")
    args = parser.parse_args()

    if args.quick:
        args.timesteps = 50_000
        if os.path.exists(f"solar_dubai_{args.year}.csv"):
            args.skip_fetch = True

    print("\n" + "=" * 60)
    print("  UAE Desalination RL — Full Pipeline")
    print("=" * 60)
    print(f"  Year       : {args.year}")
    print(f"  Algorithm  : {args.algo.upper()}")
    print(f"  Timesteps  : {args.timesteps:,}")
    print(f"  Skip fetch : {args.skip_fetch}")

    # Step 1: Fetch solar data from NASA POWER
    if not args.skip_fetch:
        run(f"python fetch_solar.py --year {args.year}",
            "Fetch NASA POWER solar data for Dubai")
    else:
        print(f"\n[run_all] Skipping NASA fetch — using existing solar_dubai_{args.year}.csv")

    # Step 2: Build demand profile
    run(f"python build_demand.py --year {args.year}",
        "Build calibrated water demand profile (anchored to DEWA stats)")

    # Step 3: Train RL agent
    run(f"python train.py --algo {args.algo} --timesteps {args.timesteps}",
        f"Train {args.algo.upper()} agent")

    # Step 4: Evaluate
    run(f"python evaluate.py --weeks {args.weeks}",
        "Evaluate RL vs baselines + generate plots")

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print("\n  Results are in:  results/")
    print("  Charts are in:   results/plots/")
    print("  KPI table:       results/summary.csv")
    print("\n  Open results/plots/ in VS Code Explorer to view the charts.\n")


if __name__ == "__main__":
    main()
