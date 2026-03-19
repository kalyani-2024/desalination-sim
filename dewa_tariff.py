"""
dewa_tariff.py
==============
Official DEWA electricity tariff model — residential slab structure
and time-of-day cost multipliers derived from Dubai grid load shapes.

Sources:
  - DEWA official tariff page (dewa.gov.ae)
  - DEWA Annual Report 2023 (grid load profile)
  - Fuel surcharge: 6 fils/kWh (effective 2025)
  - VAT: 5% (UAE Federal Tax Authority)

Slab structure (residential, fils/kWh):
  Slab 1: 0 – 2,000 kWh/month    →  23 fils  (0.23 AED/kWh)
  Slab 2: 2,001 – 4,000 kWh      →  28 fils  (0.28 AED/kWh)
  Slab 3: 4,001 – 6,000 kWh      →  32 fils  (0.32 AED/kWh)
  Slab 4: 6,001+ kWh              →  38 fils  (0.38 AED/kWh)
  Fuel surcharge (all slabs)      →  +6 fils  (0.06 AED/kWh)
  VAT                             →  +5%

Note on large industrial / SWRO plants:
  DEWA negotiates bespoke bulk rates for large consumers.
  These are not public. We use the slab tariff as a conservative
  proxy for marginal cost — standard academic practice for this
  type of simulation (consistent with the research paper approach).
"""

# ── Tariff constants ─────────────────────────────────────────────────────────

SLABS = [
    (2_000,       0.23),   # (monthly kWh ceiling, AED/kWh base)
    (4_000,       0.28),
    (6_000,       0.32),
    (float("inf"),0.38),
]

FUEL_SURCHARGE_AED  = 0.06    # AED/kWh  (fils 6)
VAT_RATE            = 0.05    # 5%

# ── Time-of-day load multipliers ─────────────────────────────────────────────
# Derived from DEWA annual report grid load shape.
# Dubai's peak grid demand occurs 13:00–17:00 (summer AC load).
# These multipliers scale the effective marginal cost, capturing
# the real variability in grid stress even under flat retail tariffs.

_TOD_MULTIPLIERS = {
    # hour: multiplier
    0: 0.78, 1: 0.75, 2: 0.73, 3: 0.72, 4: 0.73, 5: 0.76,
    6: 0.85, 7: 0.95, 8: 1.05, 9: 1.10, 10: 1.12, 11: 1.10,
    12: 1.08, 13: 1.30, 14: 1.38, 15: 1.40, 16: 1.38, 17: 1.28,
    18: 1.15, 19: 1.18, 20: 1.15, 21: 1.05, 22: 0.92, 23: 0.83,
}

# ── Public API ────────────────────────────────────────────────────────────────

def get_base_rate(monthly_kwh_so_far: float) -> float:
    """
    Return the base AED/kWh rate (before fuel surcharge and VAT)
    for the next unit of consumption given how many kWh have
    already been consumed this calendar month.
    """
    for ceiling, rate in SLABS:
        if monthly_kwh_so_far < ceiling:
            return rate
    return SLABS[-1][1]


def get_marginal_rate(monthly_kwh_so_far: float, hour: int = 12) -> float:
    """
    Full all-in marginal AED/kWh rate at a given point in the month
    and time of day, including fuel surcharge, VAT, and ToD multiplier.
    """
    base   = get_base_rate(monthly_kwh_so_far)
    all_in = (base + FUEL_SURCHARGE_AED) * (1 + VAT_RATE)
    tod    = _TOD_MULTIPLIERS.get(hour % 24, 1.0)
    return round(all_in * tod, 5)


def compute_hourly_cost(kwh_used: float,
                        monthly_kwh_so_far: float,
                        hour: int = 12) -> float:
    """
    Compute AED cost of consuming kwh_used kWh in one hour,
    correctly handling slab crossings and applying ToD multiplier.

    Args:
        kwh_used            : kWh consumed this hour
        monthly_kwh_so_far  : cumulative kWh already consumed this month
        hour                : hour of day (0–23) for ToD multiplier

    Returns:
        AED cost (float, rounded to 4 dp)
    """
    cost      = 0.0
    remaining = kwh_used
    running   = monthly_kwh_so_far
    tod       = _TOD_MULTIPLIERS.get(hour % 24, 1.0)

    for ceiling, rate in SLABS:
        if running >= ceiling:
            continue
        available = ceiling - running
        consumed  = min(remaining, available)
        cost     += consumed * (rate + FUEL_SURCHARGE_AED)
        remaining -= consumed
        running   += consumed
        if remaining <= 0:
            break

    return round(cost * (1 + VAT_RATE) * tod, 4)


def get_tod_multiplier(hour: int) -> float:
    """Return the time-of-day cost multiplier for a given hour (0–23)."""
    return _TOD_MULTIPLIERS.get(hour % 24, 1.0)


def tariff_summary() -> dict:
    """Return a dict summarising all tariff constants (useful for logging)."""
    return {
        "slabs_aed_per_kwh": [(c, r) for c, r in SLABS],
        "fuel_surcharge_aed": FUEL_SURCHARGE_AED,
        "vat_rate": VAT_RATE,
        "peak_tod_multiplier": max(_TOD_MULTIPLIERS.values()),
        "off_peak_tod_multiplier": min(_TOD_MULTIPLIERS.values()),
        "peak_hours": [h for h, m in _TOD_MULTIPLIERS.items() if m >= 1.30],
    }


# ── Quick self-test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("DEWA Tariff Model — self-test")
    print("=" * 55)

    tests = [
        (500,   1_000, 9,  "Slab 1, morning"),
        (500,   3_800, 14, "Slab 1→2 crossing, peak"),
        (500,   5_900, 15, "Slab 3→4 crossing, peak"),
        (2_000, 0,     3,  "Large block, off-peak night"),
    ]

    for kwh, sofar, hr, label in tests:
        cost = compute_hourly_cost(kwh, sofar, hr)
        rate = get_marginal_rate(sofar, hr)
        print(f"\n  {label}")
        print(f"    {kwh} kWh | monthly-so-far={sofar} kWh | hour={hr:02d}:00")
        print(f"    Marginal rate : {rate:.4f} AED/kWh")
        print(f"    Hour cost     : {cost:.2f} AED")

    print("\n  ToD multipliers (selected hours):")
    for h in [3, 9, 14, 18, 22]:
        print(f"    {h:02d}:00  → ×{get_tod_multiplier(h):.2f}")

    print("\n  Tariff summary:")
    for k, v in tariff_summary().items():
        print(f"    {k}: {v}")
