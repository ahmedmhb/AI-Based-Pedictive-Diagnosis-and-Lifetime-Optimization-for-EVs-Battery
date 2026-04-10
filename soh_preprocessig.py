"""
PREPROCESSING — SOH with Seasonal Jump Correction
===================================================
Method : monthly max of available_capacity / 145 Ah
Fix    : forward-fill cap on upward jumps > 2%

Why the fix is needed:
  Nearly all 20 vehicles show a 5–13% SOH jump at months 21–22
  (winter 2020 → summer 2021 temperature transition).
  Battery capacity genuinely increases in warmer months due to
  improved lithium-ion kinetics — but this is NOT real health
  recovery. Without correction, Huber regression sees a positive
  slope segment and produces RUL=120 (capped) for 18/20 vehicles.
  After correction, RUL drops to physically realistic 23–85 months.

Output : BCDOONREV/data/all_vehicles_soh_improved.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    "RAW_ROOT":    r"C:\Users\Administrateur\Downloads\Compressed\battery-charging-data-of-on-road-electric-vehicles-main\battery-charging-data-of-on-road-electric-vehicles-main",
    "OUT_PATH":    "BCDOONREV/data/all_vehicles_soh_improved.csv",
    "NOMINAL_CAP": 145.0,
    "MIN_CAP":     80.0,
    "SMOOTH_WIN":  3,
    "JUMP_CAP":    2.0,   # max allowed upward SOH change per month (%)
    "VEHICLES":    list(range(1, 21)),
}

# ============================================================
# STEP 1 — EXTRACT MONTHLY CAP_MAX
# ============================================================

def process_vehicle(vehicle_id):
    path = Path(CONFIG["RAW_ROOT"]) / f"#{vehicle_id}" / f"#{vehicle_id}.csv"
    if not path.exists():
        print(f"  Vehicle {vehicle_id}: ⚠ file not found")
        return None

    df = pd.read_csv(path, low_memory=False)
    df['ts'] = pd.to_datetime(
        df['record_time'].astype(str), format='%Y%m%d%H%M%S', errors='coerce'
    )
    df = df.dropna(subset=['ts'])
    df['month']    = df['ts'].dt.to_period('M')
    df['charging'] = df['charge_current (A)'] < -5

    chg = df[df['charging']]
    if len(chg) == 0:
        return None

    monthly = (
        chg.groupby('month')['available_capacity (Ah)']
        .max()
        .reset_index()
        .rename(columns={'available_capacity (Ah)': 'cap_max'})
    )
    monthly = monthly[monthly['cap_max'] >= CONFIG["MIN_CAP"]].copy()

    if len(monthly) < 4:
        return None

    # Rolling median smoothing
    monthly['cap_smooth'] = (
        monthly['cap_max']
        .rolling(CONFIG["SMOOTH_WIN"], center=True, min_periods=1)
        .median()
    )

    # Raw SOH before jump correction
    monthly['soh_raw'] = (monthly['cap_smooth'] / CONFIG["NOMINAL_CAP"] * 100).clip(upper=100)

    # ── JUMP CORRECTION ──────────────────────────────────────
    # Forward-fill any upward movement exceeding JUMP_CAP.
    # This removes seasonal temperature artifacts while keeping
    # real downward degradation intact.
    soh = monthly['soh_raw'].values.copy()
    for i in range(1, len(soh)):
        if soh[i] - soh[i-1] > CONFIG["JUMP_CAP"]:
            soh[i] = soh[i-1]   # hold previous value
    monthly['soh'] = soh
    # ─────────────────────────────────────────────────────────

    monthly['month_num'] = range(len(monthly))
    monthly['vehicle_id'] = vehicle_id
    monthly['month'] = monthly['month'].astype(str)

    return monthly[['vehicle_id', 'month', 'month_num', 'soh', 'soh_raw', 'cap_max']]

# ============================================================
# STEP 2 — BUILD FLEET DATASET
# ============================================================

def build_fleet():
    print("Building SOH dataset (cap_max/145 + jump correction)...\n")
    print(f"  {'Vehicle':>8} | {'Months':>7} | {'SOH range (fixed)':>18} | "
          f"{'Slope':>8} | {'Max jump removed':>17}")
    print("  " + "-"*67)

    all_dfs = []

    for vid in CONFIG["VEHICLES"]:
        vdf = process_vehicle(vid)
        if vdf is None:
            continue

        soh    = vdf['soh'].values
        months = vdf['month_num'].values
        slope  = np.polyfit(months, soh, 1)[0]

        # Largest jump that was corrected
        raw   = vdf['soh_raw'].values
        diffs_raw   = np.diff(raw)
        diffs_fixed = np.diff(soh)
        max_removed = max(0, diffs_raw.max() - CONFIG["JUMP_CAP"])

        print(f"  {vid:>8} | {len(vdf):>7} | "
              f"{soh.min():>6.1f}–{soh.max():>5.1f}% | "
              f"{slope:>8.4f} | {max_removed:>10.2f}%")

        all_dfs.append(vdf)

    fleet = pd.concat(all_dfs, ignore_index=True)
    return fleet

# ============================================================
# STEP 3 — SANITY CHECKS
# ============================================================

def sanity_check(fleet):
    print(f"\n{'='*55}")
    print("  SANITY CHECKS")
    print(f"{'='*55}")

    # No failure
    at_failure = fleet[fleet['soh'] <= 65]
    status = "✅" if len(at_failure) == 0 else "⚠"
    print(f"  {status} Rows at/below 65% SOH: {len(at_failure)}")

    # Good starting SOH
    first = fleet.groupby('vehicle_id')['soh'].first()
    low   = first[first < 85]
    print(f"  {'✅' if len(low)==0 else '⚠'} Vehicles starting below 85%: {list(low.index) if len(low) else 'none'}")

    # Jump check after fix
    fleet_s = fleet.sort_values(['vehicle_id','month_num'])
    fleet_s['diff'] = fleet_s.groupby('vehicle_id')['soh'].diff()
    max_jump = fleet_s['diff'].max()
    print(f"  {'✅' if max_jump <= CONFIG['JUMP_CAP']+0.1 else '⚠'} "
          f"Max upward jump after fix: {max_jump:.2f}%")

    # Slopes
    slopes = fleet.groupby('vehicle_id').apply(
        lambda g: np.polyfit(g['month_num'], g['soh'], 1)[0]
    )
    print(f"\n  Degradation slopes (%/month):")
    print(f"    Range : {slopes.min():.4f} to {slopes.max():.4f}")
    print(f"    Mean  : {slopes.mean():.4f}")
    print(f"    Std   : {slopes.std():.4f}")
    print(f"  {'✅' if (slopes < 0).all() else '⚠'} All slopes negative: {(slopes < 0).all()}")

    # RUL preview
    from sklearn.linear_model import HuberRegressor
    THRESHOLD, MAX_RUL = 65, 120

    print(f"\n  Estimated RUL per vehicle (Huber, after fix):")
    print(f"  {'Vehicle':>8} | {'Final SOH':>10} | {'Slope':>8} | {'Est. RUL':>10}")
    print("  " + "-"*45)
    for vid, grp in fleet.groupby('vehicle_id'):
        g = grp.sort_values('month_num')
        s = g['soh'].values
        m = g['month_num'].values
        mdl = HuberRegressor()
        mdl.fit(m.reshape(-1,1), s)
        sl  = mdl.coef_[0]
        rul = min((s[-1]-THRESHOLD)/abs(sl), MAX_RUL) if sl < 0 else MAX_RUL
        print(f"  {int(vid):>8} | {s[-1]:>10.1f} | {sl:>8.4f} | {rul:>10.1f}")

# ============================================================
# STEP 4 — VALIDATION PLOT
# ============================================================

def plot(fleet):
    vids = sorted(fleet['vehicle_id'].unique())[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for ax, vid in zip(axes.flatten(), vids):
        vdf = fleet[fleet['vehicle_id'] == vid].sort_values('month_num')
        ax.plot(vdf['month_num'], vdf['soh_raw'], 'b--',
                lw=1.5, alpha=0.6, label='Before fix (cap_max/145)')
        ax.plot(vdf['month_num'], vdf['soh'],     'r-o',
                ms=4, lw=2, label='After fix (jump corrected)')
        ax.axhline(65, color='red',    linestyle=':', alpha=0.4)
        ax.axhline(80, color='orange', linestyle=':', alpha=0.4)
        ax.set_title(f'Vehicle {int(vid)}')
        ax.set_xlabel('Month')
        ax.set_ylabel('SOH (%)')
        ax.set_ylim(60, 100)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle('SOH Fix — Before vs After Jump Correction', fontsize=13)
    plt.tight_layout()
    plt.savefig('BCDOONREV/results/soh_jump_fix.png', dpi=150)
    plt.show()

# ============================================================
# STEP 5 — SAVE
# ============================================================

def save(fleet):
    out = Path(CONFIG["OUT_PATH"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fleet[['vehicle_id', 'month', 'month_num', 'soh']].to_csv(out, index=False)
    print(f"\n  ✅ Saved → {out}")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PREPROCESSING — SOH with Jump Correction")
    print("="*55)

    fleet = build_fleet()
    sanity_check(fleet)
    plot(fleet)
    save(fleet)

    print(f"\n{'='*55}")
    print("  NEXT STEPS")
    print(f"{'='*55}")
    print("  1. python soh.py    ← retrain SOH model")
    print("  2. python rul.py    ← retrain RUL model")
    print("="*55)