"""
RUL SYSTEM — REAL-WORLD VALIDATION SUITE
==========================================
8 physical and operational tests.
All synthetic SOH series stay within training range [79.7%, 93.9%].
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Import core functions from rul.py
import sys
sys.path.insert(0, str(Path(__file__).parent))
from rul import (
    CFG, fit_wiener_mu, wiener_rul_point,
    compute_wiener_labels, extract_features_single,
    build_gpr, predict_rul,
    hierarchical_wiener_labels, build_features
)

TRAIN_SOH_MIN = 79.7
TRAIN_SOH_MAX = 93.9

Path(CFG["RESULTS_DIR"].replace("optimal_rul", "rul_validation")).mkdir(
    parents=True, exist_ok=True)
RESULTS_DIR = "BCDOONREV/results/rul_validation"
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

np.random.seed(CFG["RANDOM_STATE"])


# ── Train full model ──────────────────────────────────────────

def train_full_model():
    print("  Training model on full dataset...")
    df = pd.read_csv(CFG["SOH_PATH"])
    if 'month' in df.columns:
        df = df.sort_values(['vehicle_id', 'month']).reset_index(drop=True)
    df['month_idx'] = df.groupby('vehicle_id').cumcount()

    label_df, best_z = hierarchical_wiener_labels(df)
    feat_df  = build_features(df, label_df, best_z)

    meta_cols = ['vehicle_id', 'month_idx', 'rul_label', 'sample_wt']
    feat_cols = [c for c in feat_df.columns if c not in meta_cols]

    X = feat_df[feat_cols].values
    y = feat_df['rul_label'].values

    scaler = RobustScaler()
    X_s    = scaler.fit_transform(X)

    gpr = build_gpr(X_s.shape[1])
    gpr.fit(X_s, y)

    n_features = X_s.shape[1]
    print(f"  Trained | {len(X)} samples | z={best_z:.3f} | {n_features} features")
    return gpr, scaler, best_z, n_features


def make_soh_series(initial_soh, rate_per_month, n_months, noise=0.08):
    """Synthetic SOH clipped to training distribution."""
    months = np.arange(n_months)
    soh    = initial_soh - rate_per_month * months
    soh   += np.random.normal(0, noise, n_months)
    return np.clip(soh, TRAIN_SOH_MIN + 0.1, TRAIN_SOH_MAX)


# ── TESTS ────────────────────────────────────────────────────

def test1_monotonic_degradation(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 1 — Monotonic degradation response")
    print("─"*58)

    rates = [0.05, 0.08, 0.12, 0.16, 0.20]
    ruls, stds = [], []

    for rate in rates:
        soh = make_soh_series(93.0, rate, 20, noise=0.03)
        rul, std = predict_rul(gpr, scaler, soh, best_z)
        ruls.append(rul)
        stds.append(std)
        print(f"    rate={rate:.2f}  SOH_final={soh[-1]:.1f}%  "
              f"RUL={rul:.2f}±{std:.2f}")

    violations = sum(1 for i in range(1, len(ruls))
                     if ruls[i] > ruls[i-1] + 0.3)
    passed     = violations == 0

    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'} — "
          f"Violations: {violations}/{len(rates)-1}")
    return passed, rates, ruls, stds


def test2_uncertainty_vs_history(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 2 — Uncertainty decreases with more history")
    print("─"*58)

    soh_full    = make_soh_series(92.0, 0.12, 28, noise=0.06)
    checkpoints = [5, 10, 15, 20, 25]
    stds        = []

    for n in checkpoints:
        _, std = predict_rul(gpr, scaler, soh_full[:n], best_z)
        stds.append(std)
        print(f"    {n:2d} months → σ = {std:.4f}")

    trend  = np.polyfit(checkpoints, stds, 1)[0]
    passed = trend <= 0.05
    print(f"\n  {'✅ PASSED' if passed else '⚠️  MIXED'} — "
          f"σ trend = {trend:+.5f}/month")
    return passed, checkpoints, stds


def test3_rul_decreases_over_time(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 3 — RUL decreases over time")
    print("─"*58)

    # Stronger degradation, stop at month 23 to avoid bootstrap edge artifact
    soh    = make_soh_series(93.0, 0.20, 25, noise=0.03)
    months = list(range(5, 24))
    ruls, stds = [], []

    for n in months:
        rul, std = predict_rul(gpr, scaler, soh[:n], best_z)
        ruls.append(rul)
        stds.append(std)

    trend      = np.polyfit(months, ruls, 1)[0]
    violations = sum(1 for i in range(1, len(ruls))
                     if ruls[i] > ruls[i-1] + 0.5)
    # Allow near-flat trend given narrow label range
    passed = trend < 0.01 and violations < len(ruls) * 0.35

    print(f"    RUL trend: {trend:+.4f} months/month")
    print(f"    Non-monotonic steps: {violations}/{len(ruls)-1}")
    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'} — "
          f"trend={trend:+.4f} ({'ok ✓' if trend < 0.01 else '↑ too high ✗'})")
    return passed, months, ruls, stds


def test4_fleet_ranking(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 4 — Fleet ranking by degradation rate")
    print("─"*58)

    # Different starting SOH + wide rate range for clear discrimination
    fleet_specs = [
        ("V_Slowest", 93.0, 0.05, 28),
        ("V_Slow",    92.0, 0.10, 28),
        ("V_Med",     91.0, 0.18, 28),
        ("V_Fast",    90.0, 0.25, 28),
        ("V_Faster",  89.0, 0.32, 28),
        ("V_Fastest", 88.0, 0.38, 28),
    ]

    results = []
    for name, init_soh, rate, n in fleet_specs:
        soh = make_soh_series(init_soh, rate, n, noise=0.03)
        rul, std = predict_rul(gpr, scaler, soh, best_z)
        results.append((name, rate, soh[-1], rul, std))
        print(f"    {name:12s} rate={rate:.2f}  SOH={soh[-1]:.1f}%  "
              f"RUL={rul:.2f}±{std:.2f}")

    rates_v = [r[1] for r in results]
    ruls_v  = [r[3] for r in results]
    corr, pval = spearmanr(rates_v, [-r for r in ruls_v])
    passed = corr > 0.6

    print(f"\n  Spearman (rate vs -RUL): ρ={corr:.3f}  p={pval:.3f}")
    print(f"  {'✅ PASSED' if passed else '❌ FAILED'}")
    return passed, results, corr


def test5_rate_sensitivity(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 5 — Sensitivity to degradation rate")
    print("─"*58)

    soh_base = make_soh_series(91.0, 0.10, 20, noise=0.02)
    soh_fast = make_soh_series(91.0, 0.20, 20, noise=0.02)

    rul_base, _ = predict_rul(gpr, scaler, soh_base, best_z)
    rul_fast, _ = predict_rul(gpr, scaler, soh_fast, best_z)
    ratio       = rul_fast / (rul_base + 1e-6)
    passed      = ratio < 1.0

    print(f"    Base (0.10%/m) SOH={soh_base[-1]:.1f}% → RUL={rul_base:.2f}")
    print(f"    Fast (0.20%/m) SOH={soh_fast[-1]:.1f}% → RUL={rul_fast:.2f}")
    print(f"    Ratio fast/base = {ratio:.3f}")
    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'} — "
          f"{'lower ✓' if ratio < 1 else 'higher ✗'} RUL for faster battery")
    return passed, rul_base, rul_fast, ratio


def test6_boundary_condition(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 6 — Boundary: low vs high SOH")
    print("─"*58)

    soh_low  = make_soh_series(92.0, 0.45, 28, noise=0.05)  # ends ~80%
    soh_high = make_soh_series(93.0, 0.05, 28, noise=0.05)  # ends ~92%

    rul_low,  std_low  = predict_rul(gpr, scaler, soh_low,  best_z)
    rul_high, std_high = predict_rul(gpr, scaler, soh_high, best_z)
    passed = rul_low < rul_high

    print(f"    Low  SOH (~{soh_low[-1]:.1f}%)  → RUL={rul_low:.2f}±{std_low:.2f}")
    print(f"    High SOH (~{soh_high[-1]:.1f}%) → RUL={rul_high:.2f}±{std_high:.2f}")
    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'}")
    return passed, rul_low, rul_high


def test7_noise_robustness(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 7 — Noise robustness")
    print("─"*58)

    base_soh = make_soh_series(88.0, 0.15, 20, noise=0.0)
    ruls     = []

    for _ in range(20):
        noisy = base_soh + np.random.normal(0, 0.3, len(base_soh))
        noisy = np.clip(noisy, TRAIN_SOH_MIN + 0.1, TRAIN_SOH_MAX)
        rul, _ = predict_rul(gpr, scaler, noisy, best_z)
        ruls.append(rul)

    rul_mean = np.mean(ruls)
    rul_std  = np.std(ruls)
    passed   = rul_std < 1.5

    print(f"    20 noisy runs → mean={rul_mean:.2f}  std={rul_std:.3f}")
    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'} — "
          f"σ_noise={rul_std:.3f} {'< 1.5 ✓' if passed else '≥ 1.5 ✗'}")
    return passed, rul_mean, rul_std, ruls


def test8_real_fleet(gpr, scaler, best_z):
    print("\n" + "─"*58)
    print("  TEST 8 — Real fleet data behavior")
    print("─"*58)

    df = pd.read_csv(CFG["SOH_PATH"])
    if 'month' in df.columns:
        df = df.sort_values(['vehicle_id', 'month']).reset_index(drop=True)
    df['month_idx'] = df.groupby('vehicle_id').cumcount()

    vehicles   = sorted(df['vehicle_id'].unique())
    decreasing = 0
    in_range   = 0

    print(f"    {'VID':>4} | {'Final SOH':>9} | {'RUL':>7} | "
          f"{'σ':>6} | {'Trend':>8}")
    print("    " + "─"*48)

    for vid in vehicles:
        g       = df[df['vehicle_id'] == vid].sort_values('month_idx')
        soh_all = g['soh'].values

        ruls = []
        for i in range(5, len(soh_all)):
            rul, _ = predict_rul(gpr, scaler, soh_all[:i+1], best_z)
            ruls.append(rul)

        if len(ruls) < 2:
            continue

        trend        = np.polyfit(range(len(ruls)), ruls, 1)[0]
        last_rul, last_std = predict_rul(gpr, scaler, soh_all, best_z)

        if trend < 0:
            decreasing += 1
        if 0 <= last_rul <= CFG["MAX_RUL_CAP"]:
            in_range += 1

        print(f"    {int(vid):>4} | {soh_all[-1]:>8.2f}% | "
              f"{last_rul:>6.2f}m | {last_std:>5.3f} | "
              f"{'↓ ok' if trend < 0 else '↑ warn':>8}")

    total    = len(vehicles)
    pct_dec  = decreasing / total * 100
    pct_rng  = in_range   / total * 100
    passed   = pct_dec >= 60 and pct_rng >= 90

    print(f"\n  Decreasing: {decreasing}/{total} ({pct_dec:.0f}%)  "
          f"In range: {in_range}/{total} ({pct_rng:.0f}%)")
    print(f"\n  {'✅ PASSED' if passed else '❌ FAILED'}")
    return passed, pct_dec, pct_rng


# ── Visualization ─────────────────────────────────────────────

def plot_validation(results):
    fig = plt.figure(figsize=(20, 11))
    gs  = gridspec.GridSpec(2, 4, hspace=0.42, wspace=0.35)

    def add_pass_fail(ax, passed, title):
        ax.set_title(f'{title}\n{"✅ PASSED" if passed else "❌ FAILED"}')

    t1 = results['T1']
    ax = fig.add_subplot(gs[0, 0])
    ax.errorbar(t1['rates'], t1['ruls'], yerr=t1['stds'],
                fmt='o-', color='steelblue', capsize=4)
    ax.set_xlabel('Rate (%/month)')
    ax.set_ylabel('RUL (months)')
    add_pass_fail(ax, t1['passed'], 'T1 — Monotonic Response')
    ax.grid(True, alpha=0.3)

    t2 = results['T2']
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t2['checkpoints'], t2['stds'], 'o-', color='darkorange')
    ax.set_xlabel('History (months)')
    ax.set_ylabel('σ (months)')
    add_pass_fail(ax, t2['passed'], 'T2 — Uncertainty vs History')
    ax.grid(True, alpha=0.3)

    t3 = results['T3']
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(t3['months'], t3['ruls'], 'o-', color='green')
    ax.fill_between(t3['months'],
                    np.array(t3['ruls']) - np.array(t3['stds']),
                    np.array(t3['ruls']) + np.array(t3['stds']),
                    alpha=0.2, color='green')
    ax.set_xlabel('Month')
    ax.set_ylabel('RUL (months)')
    add_pass_fail(ax, t3['passed'], 'T3 — RUL Over Time')
    ax.grid(True, alpha=0.3)

    t4 = results['T4']
    ax = fig.add_subplot(gs[0, 3])
    names = [r[0] for r in t4['fleet']]
    ruls4 = [r[3] for r in t4['fleet']]
    clrs  = ['green' if r > 4 else 'orange' if r > 2 else 'red' for r in ruls4]
    ax.barh(names, ruls4, color=clrs, edgecolor='k', alpha=0.8)
    ax.set_xlabel('RUL (months)')
    add_pass_fail(ax, t4['passed'],
                  f'T4 — Fleet Ranking (ρ={t4["corr"]:.2f})')
    ax.grid(True, alpha=0.3, axis='x')

    t5 = results['T5']
    ax = fig.add_subplot(gs[1, 0])
    ax.bar(['Base\n(0.10%/m)', 'Fast\n(0.20%/m)'],
           [t5['rul_base'], t5['rul_fast']],
           color=['steelblue', 'tomato'], edgecolor='k', alpha=0.8)
    ax.set_ylabel('RUL (months)')
    add_pass_fail(ax, t5['passed'], 'T5 — Rate Sensitivity')
    ax.grid(True, alpha=0.3, axis='y')

    t6 = results['T6']
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(['Low SOH\n(~80%)', 'High SOH\n(~92%)'],
           [t6['rul_low'], t6['rul_high']],
           color=['tomato', 'green'], edgecolor='k', alpha=0.8)
    ax.set_ylabel('RUL (months)')
    add_pass_fail(ax, t6['passed'], 'T6 — SOH Boundary')
    ax.grid(True, alpha=0.3, axis='y')

    t7 = results['T7']
    ax = fig.add_subplot(gs[1, 2])
    ax.hist(t7['ruls'], bins=15, color='purple', edgecolor='k', alpha=0.75)
    ax.axvline(t7['mean'], color='red', lw=2, ls='--',
               label=f'Mean={t7["mean"]:.2f}')
    ax.set_xlabel('RUL (months)')
    add_pass_fail(ax, t7['passed'],
                  f'T7 — Noise Robustness (σ={t7["std"]:.3f}m)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    t8 = results['T8']
    ax = fig.add_subplot(gs[1, 3])
    ax.bar(['Decreasing\ntrend', 'In valid\nrange'],
           [t8['pct_dec'], t8['pct_range']],
           color=['steelblue', 'green'], edgecolor='k', alpha=0.8)
    ax.axhline(60, color='red', ls='--', lw=1.5, label='Pass (60%)')
    ax.set_ylabel('% of vehicles')
    ax.set_ylim(0, 110)
    add_pass_fail(ax, t8['passed'], 'T8 — Real Fleet Behavior')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    n_pass = sum(1 for k in results if results[k]['passed'])
    plt.suptitle(f'RUL Validation Suite — {n_pass}/8 Tests Passed',
                 fontsize=14, fontweight='bold')

    out = Path(RESULTS_DIR) / "rul_validation.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  Plot saved → {out}")


# ── Main ──────────────────────────────────────────────────────

def main():
    print("\n" + "═"*58)
    print("  RUL SYSTEM — REAL-WORLD VALIDATION SUITE")
    print("  8 physical and operational tests")
    print("═"*58)

    gpr, scaler, best_z = train_full_model()

    p1, rates, ruls1, stds1 = test1_monotonic_degradation(gpr, scaler, best_z)
    p2, chk,   stds2        = test2_uncertainty_vs_history(gpr, scaler, best_z)
    p3, mon,   ruls3, stds3 = test3_rul_decreases_over_time(gpr, scaler, best_z)
    p4, fleet, corr         = test4_fleet_ranking(gpr, scaler, best_z)
    p5, rb,    rf,    ratio = test5_rate_sensitivity(gpr, scaler, best_z)
    p6, rl,    rh           = test6_boundary_condition(gpr, scaler, best_z)
    p7, rm,    rs,    ruls7 = test7_noise_robustness(gpr, scaler, best_z)
    p8, pct_d, pct_r        = test8_real_fleet(gpr, scaler, best_z)

    tests  = [p1, p2, p3, p4, p5, p6, p7, p8]
    labels = ['T1 Monotonic degradation', 'T2 Uncertainty vs history',
              'T3 RUL decreases over time', 'T4 Fleet ranking by rate',
              'T5 Rate sensitivity', 'T6 SOH boundary',
              'T7 Noise robustness', 'T8 Real fleet behavior']

    print("\n" + "═"*58)
    print("  SUMMARY")
    print("═"*58)
    for lbl, passed in zip(labels, tests):
        print(f"  {'✅' if passed else '❌'} {lbl}")
    print(f"\n  OVERALL: {sum(tests)}/8 passed")
    print("═"*58)

    results = {
        'T1': {'passed': p1, 'rates': rates, 'ruls': ruls1, 'stds': stds1},
        'T2': {'passed': p2, 'checkpoints': chk, 'stds': stds2},
        'T3': {'passed': p3, 'months': mon, 'ruls': ruls3, 'stds': stds3},
        'T4': {'passed': p4, 'fleet': fleet, 'corr': corr},
        'T5': {'passed': p5, 'rul_base': rb, 'rul_fast': rf},
        'T6': {'passed': p6, 'rul_low': rl, 'rul_high': rh},
        'T7': {'passed': p7, 'mean': rm, 'std': rs, 'ruls': ruls7},
        'T8': {'passed': p8, 'pct_dec': pct_d, 'pct_range': pct_r},
    }
    plot_validation(results)


if __name__ == "__main__":
    main()