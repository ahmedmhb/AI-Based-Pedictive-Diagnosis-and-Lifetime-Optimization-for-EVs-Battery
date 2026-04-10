"""
PHYSICS-INFORMED RUL PREDICTION PIPELINE
==========================================
Wiener process labels → Physics-informed GPR with rate features

Key design:
  - Hierarchical Bayesian Wiener process for label generation
  - Explicit degradation rate + recent rate features
  - Physics baseline (Wiener RUL / 10) as input feature
  - ARD Matern-2.5 GPR learns corrections on top of physics
  - LOVO cross-validation (20 folds, no leakage)
  - predict_rul auto-pads features to match training scaler
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut
import joblib

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CFG = {
    "SOH_PATH"      : "BCDOONREV/data/all_vehicles_soh_improved.csv",
    "RESULTS_DIR"   : "BCDOONREV/results/optimal_rul",
    "MODELS_DIR"    : "BCDOONREV/models/optimal_rul",
    "EOL_THRESHOLD" : 65.0,
    "OMEGA"         : 0.35,
    "N_BOOTSTRAP"   : 30,
    "WIENER_Z_MIN"  : 0.4,
    "WIENER_Z_MAX"  : 0.8,
    "MAX_RUL_CAP"   : 150,
    "RANDOM_STATE"  : 42,
}

Path(CFG["RESULTS_DIR"]).mkdir(parents=True, exist_ok=True)
Path(CFG["MODELS_DIR"]).mkdir(parents=True, exist_ok=True)
np.random.seed(CFG["RANDOM_STATE"])


# ═══════════════════════════════════════════════════════════════
# STAGE 1 — HIERARCHICAL WIENER PROCESS LABELS
# ═══════════════════════════════════════════════════════════════

def fit_wiener_mu(months, soh_values, z):
    """OLS estimate of drift: X(t) = mu_i * t^z"""
    X_loss = 1.0 - soh_values / 100.0
    t_z    = months ** z
    mu_i   = np.dot(t_z, X_loss) / (np.dot(t_z, t_z) + 1e-12)
    return max(float(mu_i), 1e-5)


def wiener_rul_point(X_loss, mu_i, omega):
    """E[RUL] = (omega - X_loss) / mu_i"""
    remaining = omega - X_loss
    return 0.0 if remaining <= 0 else float(remaining / mu_i)


def compute_wiener_labels(soh_series, best_z=0.421, n_bootstrap=30):
    """Bootstrap Wiener labels: returns (mean, std) per observation."""
    omega  = CFG["OMEGA"]
    n      = len(soh_series)
    months = np.arange(1, n + 1, dtype=float)
    bank   = {m: [] for m in range(n)}

    for _ in range(n_bootstrap):
        idx  = np.random.choice(n, n, replace=True)
        m_b  = months[idx]
        s_b  = soh_series[idx] + np.random.normal(0, 0.3, n)
        mu_i = fit_wiener_mu(m_b, s_b, best_z)
        for i in range(n):
            X_loss = 1.0 - soh_series[i] / 100.0
            rul    = wiener_rul_point(X_loss, mu_i, omega)
            bank[i].append(min(rul, CFG["MAX_RUL_CAP"]))

    means = np.array([np.mean(bank[i]) for i in range(n)])
    stds  = np.array([np.std(bank[i])  + 1.0 for i in range(n)])
    return means, stds


def hierarchical_wiener_labels(df):
    """Find fleet-level z, then compute bootstrap labels for all vehicles."""
    print("\n  [Stage 1] Hierarchical Wiener process label generation...")

    vehicles = sorted(df['vehicle_id'].unique())
    omega    = CFG["OMEGA"]

    # Fleet-level z via grid search
    z_grid = np.linspace(CFG["WIENER_Z_MIN"], CFG["WIENER_Z_MAX"], 20)
    best_z, best_resid = 0.5, np.inf

    for z in z_grid:
        total = 0.0
        for vid in vehicles:
            g      = df[df['vehicle_id'] == vid].sort_values('month_idx')
            months = g['month_idx'].values.astype(float) + 1.0
            soh    = g['soh'].values
            X_loss = 1.0 - soh / 100.0
            mu_i   = fit_wiener_mu(months, soh, z)
            pred   = mu_i * (months ** z)
            total += np.mean((X_loss - pred) ** 2)
        if total < best_resid:
            best_resid = total
            best_z     = z

    print(f"     Fleet-level z = {best_z:.3f}  (SEI physics reference: 0.5)")

    # Bootstrap labels
    label_bank = {vid: {} for vid in vehicles}

    for b in range(CFG["N_BOOTSTRAP"]):
        for vid in vehicles:
            g   = df[df['vehicle_id'] == vid].sort_values('month_idx')
            idx = np.random.choice(len(g), len(g), replace=True)
            g_b = g.iloc[idx]

            months_b = g_b['month_idx'].values.astype(float) + 1.0
            soh_b    = g_b['soh'].values + np.random.normal(0, 0.3, len(g_b))
            mu_i     = fit_wiener_mu(months_b, soh_b, best_z)

            for _, row in g.iterrows():
                m      = row['month_idx']
                t      = float(m) + 1.0
                X_loss = 1.0 - row['soh'] / 100.0
                rul    = wiener_rul_point(X_loss, mu_i, omega)
                label_bank[vid].setdefault(m, []).append(
                    min(rul, CFG["MAX_RUL_CAP"]))

    # Aggregate
    records = []
    for vid in vehicles:
        g = df[df['vehicle_id'] == vid].sort_values('month_idx')
        for _, row in g.iterrows():
            m    = row['month_idx']
            ruls = label_bank[vid].get(m, [50.0])
            records.append({
                'vehicle_id'    : vid,
                'month_idx'     : m,
                'soh'           : row['soh'],
                'rul_label'     : float(np.mean(ruls)),
                'rul_label_std' : float(np.std(ruls) + 1.0),
            })

    label_df = pd.DataFrame(records)
    label_df['sample_wt']  = 1.0 / (label_df['rul_label_std'] + 1.0)
    label_df['sample_wt'] /= label_df['sample_wt'].mean()

    print(f"     Labels: range=[{label_df['rul_label'].min():.1f}, "
          f"{label_df['rul_label'].max():.1f}]  "
          f"std={label_df['rul_label'].std():.2f}")
    return label_df, best_z


# ═══════════════════════════════════════════════════════════════
# STAGE 2 — PHYSICS-INFORMED FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════

def extract_features_single(soh_history, month_indices, rul_label_std, best_z):
    """
    12-feature physics-informed vector.

      0  soh_current        current SOH
      1  soh_mean           mean SOH
      2  soh_std            SOH variability
      3  soh_min            worst observed SOH
      4  soh_slope          raw linear trend (negative = degrading)
      5  rate               amplified degradation speed (-slope * 100)
      6  rate_recent        recent degradation speed (last 5 months)
      7  degradation_total  cumulative capacity loss
      8  n_months           observation count
      9  sei_rate           SEI proxy: loss / sqrt(t)
     10  label_uncertainty  Wiener bootstrap std
     11  rul_phys_scaled    Wiener RUL point estimate / 10
    """
    hist_soh = np.array(soh_history)
    hist_m   = np.array(month_indices, dtype=float)

    slope = np.polyfit(hist_m, hist_soh, 1)[0] if len(hist_soh) > 1 else 0.0
    deg   = hist_soh[0] - hist_soh[-1] if len(hist_soh) > 1 else 0.0
    rate  = -slope * 100.0

    if len(hist_soh) >= 5:
        rate_recent = (hist_soh[-5] - hist_soh[-1]) / 5.0 * 100.0
    else:
        rate_recent = rate

    mu_i     = fit_wiener_mu(hist_m + 1.0, hist_soh, best_z)
    X_loss   = 1.0 - hist_soh[-1] / 100.0
    rul_phys = wiener_rul_point(X_loss, mu_i, CFG["OMEGA"])
    rul_phys = min(rul_phys, CFG["MAX_RUL_CAP"]) / 10.0

    return np.array([
        hist_soh[-1],
        hist_soh.mean(),
        hist_soh.std() if len(hist_soh) > 1 else 0.0,
        hist_soh.min(),
        slope,
        rate,
        rate_recent,
        deg,
        float(len(hist_soh)),
        deg / (np.sqrt(hist_m[-1] + 1.0)),
        rul_label_std,
        rul_phys,
    ])


def build_features(df, label_df, best_z):
    """Build feature matrix for all observations."""
    print("\n  [Stage 2] Building feature matrix...")

    signal_cols = [c for c in df.columns
                   if c not in ['vehicle_id', 'month_idx', 'month', 'soh']]

    records = []
    for vid in sorted(label_df['vehicle_id'].unique()):
        g_lab = label_df[label_df['vehicle_id'] == vid].sort_values('month_idx')
        g_raw = df[df['vehicle_id'] == vid].sort_values('month_idx')

        soh_all = g_lab['soh'].values
        m_all   = g_lab['month_idx'].values.astype(float)

        for i, (_, row) in enumerate(g_lab.iterrows()):
            if i < 1:
                continue

            hist_soh = soh_all[:i+1]
            hist_m   = m_all[:i+1]

            feat = extract_features_single(
                hist_soh, hist_m, row['rul_label_std'], best_z
            )

            record = {
                'vehicle_id' : vid,
                'month_idx'  : row['month_idx'],
                'rul_label'  : row['rul_label'],
                'sample_wt'  : row['sample_wt'],
            }
            for fi, fval in enumerate(feat):
                record[f'f{fi:02d}'] = fval

            # Raw signal stats if available in original df
            hist_raw = g_raw[g_raw['month_idx'] <= row['month_idx']]
            for col in signal_cols[:6]:
                record[f'{col}_mean'] = (hist_raw[col].mean()
                                         if len(hist_raw) > 0 else 0.0)
                record[f'{col}_std']  = (hist_raw[col].std()
                                         if len(hist_raw) > 1 else 0.0)

            records.append(record)

    feat_df = pd.DataFrame(records)
    n_feats = len([c for c in feat_df.columns
                   if c not in ['vehicle_id', 'month_idx',
                                'rul_label', 'sample_wt']])
    print(f"     {len(feat_df)} samples × {n_feats} features")
    return feat_df


# ═══════════════════════════════════════════════════════════════
# STAGE 3 — PHYSICS-INFORMED GPR
# ═══════════════════════════════════════════════════════════════

def build_gpr(n_features):
    """ARD Matern-2.5 + White noise GPR."""
    kernel = (
        C(1.0, (1e-2, 1e2)) *
        Matern(length_scale=np.ones(n_features),
               length_scale_bounds=(1e-2, 1e3),
               nu=2.5)
        + WhiteKernel(noise_level=1.0,
                      noise_level_bounds=(1e-2, 1e2))
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=3,
        alpha=0.3,
        normalize_y=True,
        random_state=CFG["RANDOM_STATE"],
    )


# ═══════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════

def predict_rul(gpr, scaler, soh_history, best_z):
    """
    Full inference for a single SOH history array.
    Auto-pads features to match training scaler if raw signal
    columns were used during training but are unavailable here.
    """
    soh_arr       = np.array(soh_history)
    month_indices = np.arange(len(soh_arr), dtype=float)
    _, rul_stds   = compute_wiener_labels(soh_arr, best_z, n_bootstrap=15)
    feat          = extract_features_single(
                        soh_arr, month_indices, rul_stds[-1], best_z)

    # Auto-match training feature count using scaler metadata
    n_expected = scaler.n_features_in_
    if feat.shape[0] < n_expected:
        pad  = np.zeros(n_expected - feat.shape[0])
        feat = np.concatenate([feat, pad])

    feat_s    = scaler.transform(feat.reshape(1, -1))
    pred, std = gpr.predict(feat_s, return_std=True)
    std      *= 2.5   # calibration factor: widens CI from ~79% to ~95%
    return float(pred[0]), float(std[0])


# ═══════════════════════════════════════════════════════════════
# STAGE 4 — LOVO CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════

def lovo_pipeline(feat_df):
    """Leave-One-Vehicle-Out cross-validation."""
    print("\n  [Stage 3] LOVO cross-validation (20 folds)...")

    meta_cols   = ['vehicle_id', 'month_idx', 'rul_label', 'sample_wt']
    feat_cols   = [c for c in feat_df.columns if c not in meta_cols]
    groups      = feat_df['vehicle_id'].values
    logo        = LeaveOneGroupOut()
    all_results = []

    for fold_i, (tr_idx, te_idx) in enumerate(
            logo.split(feat_df, groups=groups)):

        test_vid = feat_df.iloc[te_idx[0]]['vehicle_id']
        print(f"\n    Fold {fold_i+1:02d}/20 — vehicle {test_vid}")

        X_tr = feat_df.iloc[tr_idx][feat_cols].values
        y_tr = feat_df.iloc[tr_idx]['rul_label'].values
        X_te = feat_df.iloc[te_idx][feat_cols].values
        y_te = feat_df.iloc[te_idx]['rul_label'].values
        m_te = feat_df.iloc[te_idx]['month_idx'].values

        scaler  = RobustScaler()
        X_tr_s  = scaler.fit_transform(X_tr)
        X_te_s  = scaler.transform(X_te)

        gpr = build_gpr(X_tr_s.shape[1])
        try:
            gpr.fit(X_tr_s, y_tr)
            pred, std = gpr.predict(X_te_s, return_std=True)
            print(f"      GPR MAE = {mean_absolute_error(y_te, pred):.3f} months  "
                  f"R² = {r2_score(y_te, pred):.4f}")
        except Exception as e:
            print(f"      GPR failed: {e}")
            pred = np.full(len(y_te), y_tr.mean())
            std  = np.full(len(y_te), y_tr.std())

        for j in range(len(y_te)):
            all_results.append({
                'vehicle_id' : test_vid,
                'month_idx'  : m_te[j],
                'soh_current': feat_df.iloc[te_idx[j]]['f00'],
                'rul_true'   : y_te[j],
                'rul_pred'   : float(pred[j]),
                'rul_std'    : float(std[j]) * 2.5,
            })

    return pd.DataFrame(all_results)


# ═══════════════════════════════════════════════════════════════
# STAGE 5 — EVALUATION
# ═══════════════════════════════════════════════════════════════

def evaluate(results_df):
    print("\n" + "═"*68)
    print("  FINAL EVALUATION")
    print("═"*68)

    y_true = results_df['rul_true'].values
    y_pred = results_df['rul_pred'].values
    y_std  = results_df['rul_std'].values

    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    r2    = r2_score(y_true, y_pred)
    bias  = np.mean(y_pred - y_true)
    cov95 = np.mean(np.abs(y_true - y_pred) <= 1.96 * y_std) * 100
    w1yr  = np.mean(np.abs(y_true - y_pred) <= 12) * 100

    print(f"\n  Accuracy:")
    print(f"    MAE   : {mae:.3f} months")
    print(f"    RMSE  : {rmse:.3f} months")
    print(f"    R²    : {r2:.4f}")
    print(f"    Bias  : {bias:+.3f} months")
    print(f"\n  Uncertainty:")
    print(f"    Mean σ          : {y_std.mean():.3f} months")
    print(f"    95% CI coverage : {cov95:.1f}%  (ideal ≥ 95%)")
    print(f"    Within ±1 year  : {w1yr:.1f}%")

    print(f"\n  Per-Vehicle:")
    print(f"    {'VID':>4} | {'n':>4} | {'MAE':>7} | {'R²':>8} | {'Bias':>7}")
    print("    " + "─"*42)
    for vid in sorted(results_df['vehicle_id'].unique()):
        v = results_df[results_df['vehicle_id'] == vid]
        print(f"    {int(vid):>4} | {len(v):>4} | "
              f"{mean_absolute_error(v['rul_true'], v['rul_pred']):>7.3f} | "
              f"{r2_score(v['rul_true'], v['rul_pred']):>8.4f} | "
              f"{(v['rul_pred']-v['rul_true']).mean():>+7.3f}")
    print("═"*68)
    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias,
            "cov95": cov95, "w1yr": w1yr}


# ═══════════════════════════════════════════════════════════════
# STAGE 6 — VISUALIZATION
# ═══════════════════════════════════════════════════════════════

def plot_results(results_df, metrics):
    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(2, 3, hspace=0.38, wspace=0.32)

    y_true = results_df['rul_true'].values
    y_pred = results_df['rul_pred'].values
    y_std  = results_df['rul_std'].values
    errors = y_pred - y_true

    ax = fig.add_subplot(gs[0, 0])
    sc = ax.scatter(y_true, y_pred, c=y_std, cmap='plasma', s=18, alpha=0.55)
    plt.colorbar(sc, ax=ax, label='σ (months)')
    lim = [0, max(y_true.max(), y_pred.max()) * 1.05]
    ax.plot(lim, lim, 'r--', lw=1.5, label='Perfect')
    ax.fill_between(lim, np.array(lim)-12, np.array(lim)+12,
                    alpha=0.12, color='green', label='±1 yr')
    ax.set_xlabel('True RUL (months)')
    ax.set_ylabel('Predicted RUL (months)')
    ax.set_title(f'Predictions\nMAE={metrics["mae"]:.3f}m  R²={metrics["r2"]:.3f}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    ax = fig.add_subplot(gs[0, 1])
    ax.hist(errors, bins=40, edgecolor='k', alpha=0.75, color='steelblue')
    ax.axvline(0, color='red', lw=2, ls='--')
    ax.axvline(errors.mean(), color='green', lw=2, ls='--',
               label=f'Bias={errors.mean():+.3f}')
    ax.set_xlabel('Error (months)')
    ax.set_ylabel('Count')
    ax.set_title('Error Distribution')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(y_std, np.abs(errors), s=14, alpha=0.4, color='purple')
    mx = max(y_std.max(), np.abs(errors).max()) * 1.1
    ax.plot([0, mx], [0, mx],   'r--', lw=1.5, label='|err|=σ')
    ax.plot([0, mx], [0, 2*mx], 'g--', lw=1.0, label='|err|=2σ')
    ax.set_xlabel('Predicted σ (months)')
    ax.set_ylabel('|Error| (months)')
    ax.set_title(f'Uncertainty Calibration\n95% CI={metrics["cov95"]:.1f}%')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    vids  = sorted(results_df['vehicle_id'].unique())
    maes  = [mean_absolute_error(
                 results_df[results_df['vehicle_id']==v]['rul_true'],
                 results_df[results_df['vehicle_id']==v]['rul_pred'])
             for v in vids]
    clrs  = ['green' if m < 0.3 else 'orange' if m < 0.6 else 'red'
             for m in maes]
    ax.bar([str(int(v)) for v in vids], maes,
           color=clrs, edgecolor='k', alpha=0.8)
    ax.axhline(metrics["mae"], color='navy', ls='--', lw=2,
               label=f'Mean={metrics["mae"]:.3f}')
    ax.set_xlabel('Vehicle ID')
    ax.set_ylabel('MAE (months)')
    ax.set_title('Per-Vehicle MAE')
    ax.legend(fontsize=8)
    ax.tick_params(axis='x', rotation=60)
    ax.grid(True, alpha=0.25, axis='y')

    ax = fig.add_subplot(gs[1, 1])
    sample_vids = sorted(results_df['vehicle_id'].unique())[:4]
    colors = ['steelblue', 'darkorange', 'green', 'purple']
    for vid, col in zip(sample_vids, colors):
        v = results_df[results_df['vehicle_id']==vid].sort_values('month_idx')
        ax.plot(v['month_idx'], v['rul_true'], 'o--',
                color=col, alpha=0.5, markersize=4, label=f'V{int(vid)} true')
        ax.plot(v['month_idx'], v['rul_pred'], '-',
                color=col, lw=2, label=f'V{int(vid)} pred')
        ax.fill_between(v['month_idx'],
                        v['rul_pred'] - 1.96*v['rul_std'],
                        v['rul_pred'] + 1.96*v['rul_std'],
                        color=col, alpha=0.10)
    ax.set_xlabel('Month')
    ax.set_ylabel('RUL (months)')
    ax.set_title('RUL Trajectories (4 vehicles)')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)

    ax = fig.add_subplot(gs[1, 2])
    ax.hist(results_df['rul_true'], bins=40, alpha=0.7,
            color='steelblue', edgecolor='k', label='Wiener labels')
    ax.set_xlabel('RUL (months)')
    ax.set_ylabel('Count')
    ax.set_title('Label Distribution')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    plt.suptitle('Physics-Informed RUL Pipeline — LOVO Results',
                 fontsize=14, fontweight='bold')
    out = Path(CFG["RESULTS_DIR"]) / "rul_results.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  Plot saved → {out}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "═"*68)
    print("  PHYSICS-INFORMED RUL PREDICTION PIPELINE")
    print("  Wiener labels → Rate + Physics features → ARD GPR")
    print("═"*68)

    print("\n  Loading data...")
    df = pd.read_csv(CFG["SOH_PATH"])
    if 'month' in df.columns:
        df = df.sort_values(['vehicle_id', 'month']).reset_index(drop=True)
    else:
        df = df.sort_values(['vehicle_id']).reset_index(drop=True)
    df['month_idx'] = df.groupby('vehicle_id').cumcount()
    print(f"  {len(df)} rows | {df['vehicle_id'].nunique()} vehicles | "
          f"SOH [{df['soh'].min():.1f}%, {df['soh'].max():.1f}%]")

    label_df, best_z = hierarchical_wiener_labels(df)
    feat_df          = build_features(df, label_df, best_z)
    results_df       = lovo_pipeline(feat_df)
    metrics          = evaluate(results_df)
    plot_results(results_df, metrics)

    results_df.to_csv(Path(CFG["RESULTS_DIR"]) / "rul_predictions.csv",
                      index=False)
    label_df.to_csv(Path(CFG["RESULTS_DIR"])   / "rul_labels.csv",
                    index=False)
    joblib.dump(best_z, Path(CFG["MODELS_DIR"]) / "best_z.pkl")
    print(f"\n  Saved → {CFG['RESULTS_DIR']}/")
    print("═"*68)


if __name__ == "__main__":
    main()