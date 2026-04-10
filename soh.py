"""
SOH ESTIMATOR — GRU on Raw Charging Session Signals
=====================================================
Task    : Estimate current SOH from one charging session's raw signals
Method  : GRU reading fixed-length window of 8-second records
Features: V_pack, I, T_max, T_min, V_d (cell imbalance), T_d (temp spread)
Label   : monthly cap_max / 145 (assigned to all sessions in that month)
Split   : Vehicle-wise — train on vehicles 1–14, test on 15–20

Why per-session GRU beats monthly GPR here:
  - Captures the full CC→CV transition shape, which shifts with aging
  - Cell voltage imbalance (V_d) grows non-linearly — GRU models this
  - No manual feature engineering needed
  - Consistent with SoC pipeline architecture

Output feeds into rul.py:
  Monthly median of session SOH estimates → SOH history → RUL
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from pathlib import Path
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    "SOH_PATH":    "BCDOONREV/data/all_vehicles_soh_improved.csv",
    "RAW_ROOT":    r"C:\Users\Administrateur\Downloads\Compressed\battery-charging-data-of-on-road-electric-vehicles-main\battery-charging-data-of-on-road-electric-vehicles-main",
    "NOMINAL_CAP": 145.0,
    "SEQ_LEN":     500,        # timesteps per session (8s each ≈ 67 minutes)
    "STRIDE":      50,         # stride within a session for window sampling
    "MIN_SESSION": 200,        # minimum timesteps for a valid session
    "MAX_GAP_S":   60,         # seconds — gap threshold between sessions
    "MIN_DSOC":    10,         # minimum SoC swing to use a session
    "TRAIN_VIDS":  list(range(1,  15)),   # 14 vehicles for training
    "TEST_VIDS":   list(range(15, 21)),   # 6 vehicles for testing
    "EPOCHS":      80,
    "BATCH_SIZE":  64,
    "LR":          0.001,
    "MODEL_PATH":  "BCDOONREV/models/soh_gru.keras",
    "SCALER_PATH": "BCDOONREV/models/soh_gru_scaler.pkl",
    "RESULTS_DIR": "BCDOONREV/results",
}

SOC_COL = 'soc'   # confirmed column name from diagnostic

FEAT_COLS = [
    'pack_voltage (V)',
    'charge_current (A)',
    'max_temperature (℃)',
    'min_temperature (℃)',
    'V_d',    # cell voltage imbalance
    'T_d',    # temperature spread
    SOC_COL,  # SoC history within session — strong degradation signal
]
N_FEAT = len(FEAT_COLS)  # 7: V, I, T_max, T_min, V_d, T_d, SoC

# ============================================================
# STEP 1 — LOAD SOH LABELS (monthly)
# ============================================================

def load_soh_labels():
    df = pd.read_csv(CONFIG["SOH_PATH"])
    df['month_period'] = pd.PeriodIndex(df['month'], freq='M')
    # Build lookup: (vehicle_id, month_period) → SOH
    lookup = {}
    for _, row in df.iterrows():
        lookup[(int(row['vehicle_id']), row['month_period'])] = float(row['soh'])
    return lookup

# ============================================================
# STEP 2 — EXTRACT SESSION SEQUENCES FROM RAW DATA
# ============================================================

def extract_sessions(vehicle_id, soh_lookup):
    """
    Segment raw CSV into charging sessions, sample fixed-length
    windows, and assign the monthly SOH label to each window.
    """
    path = Path(CONFIG["RAW_ROOT"]) / f"#{vehicle_id}" / f"#{vehicle_id}.csv"
    if not path.exists():
        return [], []

    df = pd.read_csv(path, low_memory=False)
    df['ts'] = pd.to_datetime(
        df['record_time'].astype(str), format='%Y%m%d%H%M%S', errors='coerce'
    )
    df = df.dropna(subset=['ts']).sort_values('ts').reset_index(drop=True)
    df['month'] = df['ts'].dt.to_period('M')

    # Derived features
    if 'max_cell_voltage (V)' in df.columns and 'min_cell_voltage (V)' in df.columns:
        df['V_d'] = df['max_cell_voltage (V)'] - df['min_cell_voltage (V)']
    else:
        df['V_d'] = 0.0
    df['T_d'] = df['max_temperature (℃)'] - df['min_temperature (℃)']

    # Keep only charging records
    df = df[df['charge_current (A)'] < -5].reset_index(drop=True)

    # Detect session boundaries
    df['dt'] = df['ts'].diff().dt.total_seconds().fillna(0)
    df['session'] = (df['dt'] > CONFIG["MAX_GAP_S"]).cumsum()

    # Check all required columns exist
    available = [c for c in FEAT_COLS if c in df.columns]
    missing   = [c for c in FEAT_COLS if c not in df.columns]
    if missing:
        for m in missing:
            df[m] = 0.0

    X_list, y_list = [], []

    for (month, sess_id), sess in df.groupby(['month', 'session']):
        if len(sess) < CONFIG["MIN_SESSION"]:
            continue

        # Filter: need sufficient SoC swing for meaningful signal
        delta_soc = sess[SOC_COL].iloc[-1] - sess[SOC_COL].iloc[0]
        if abs(delta_soc) < CONFIG["MIN_DSOC"]:
            continue

        # Get SOH label for this month
        label = soh_lookup.get((vehicle_id, month))
        if label is None:
            continue

        data = sess[FEAT_COLS].values.astype(np.float32)

        # Sample one or more fixed-length windows from this session
        L = CONFIG["SEQ_LEN"]
        S = CONFIG["STRIDE"]

        if len(data) < L:
            # Pad with last row
            pad = np.tile(data[-1], (L - len(data), 1))
            data = np.vstack([data, pad])
            X_list.append(data[:L])
            y_list.append(label)
        else:
            # Slide windows
            for start in range(0, len(data) - L + 1, S):
                X_list.append(data[start:start+L])
                y_list.append(label)

    return X_list, y_list


def build_dataset(soh_lookup, vehicle_ids):
    X_all, y_all = [], []
    for vid in vehicle_ids:
        X_v, y_v = extract_sessions(vid, soh_lookup)
        X_all.extend(X_v)
        y_all.extend(y_v)
        print(f"  Vehicle {vid}: {len(X_v)} windows")
    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.float32)

# ============================================================
# STEP 3 — MODEL
# ============================================================

def build_model():
    """
    GRU encoder → scalar SOH output.
    Two GRU layers capture both fast (within-session) and
    slow (degradation trend) dynamics.
    """
    inp = layers.Input(shape=(CONFIG["SEQ_LEN"], N_FEAT))

    x = layers.GRU(64, return_sequences=True)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.GRU(32, return_sequences=False)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.1)(x)
    x = layers.Dense(16, activation='relu')(x)
    out = layers.Dense(1)(x)   # scalar SOH

    model = tf.keras.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["LR"]),
        loss='mse',
        metrics=['mae']
    )
    return model

# ============================================================
# STEP 4 — TRAIN
# ============================================================

def train(X_tr, y_tr):
    # Normalize features
    scaler  = StandardScaler()
    n, t, f = X_tr.shape
    X_tr_s  = scaler.fit_transform(X_tr.reshape(-1, f)).reshape(n, t, f)

    model = build_model()
    model.summary()

    hist = model.fit(
        X_tr_s, y_tr,
        epochs=CONFIG["EPOCHS"],
        batch_size=CONFIG["BATCH_SIZE"],
        validation_split=0.15,
        callbacks=[
            callbacks.EarlyStopping(patience=15, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(factor=0.5, patience=7, min_lr=1e-6),
            callbacks.ModelCheckpoint(CONFIG["MODEL_PATH"], save_best_only=True),
        ],
        verbose=1
    )
    return model, scaler, hist

# ============================================================
# STEP 5 — EVALUATE
# ============================================================

def evaluate(model, scaler, X_te, y_te, soh_lookup, merged_test):
    n, t, f = X_te.shape
    X_te_s  = scaler.transform(X_te.reshape(-1, f)).reshape(n, t, f)
    y_pred  = model.predict(X_te_s, verbose=0).flatten()

    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    r2   = r2_score(y_te, y_pred)

    print(f"\n{'='*55}")
    print("  GRU SOH ESTIMATION RESULTS")
    print(f"{'='*55}")
    print(f"  MAE  = {mae:.2f}%")
    print(f"  RMSE = {rmse:.2f}%")
    print(f"  R²   = {r2:.4f}")
    print(f"  Paper GPR (Table 4): MAE=1.07%  RMSE=1.41%")
    print(f"{'='*55}")

    return y_pred, mae, rmse, r2


def monthly_estimates(model, scaler, soh_lookup):
    """
    For each vehicle in test set, compute the monthly median
    of session-level SOH estimates. This is what feeds into rul.py.
    """
    print("\n  Monthly median SOH estimates (test vehicles):")
    print(f"  {'Vehicle':>8} | {'Month':>8} | {'True SOH':>9} | {'Est SOH':>8} | {'Error':>7}")
    print("  " + "-"*50)

    records = []
    for vid in CONFIG["TEST_VIDS"]:
        X_v, y_v = extract_sessions(vid, soh_lookup)
        if not X_v:
            continue

        X_arr = np.array(X_v, dtype=np.float32)
        n, t, f = X_arr.shape
        X_s   = scaler.transform(X_arr.reshape(-1, f)).reshape(n, t, f)
        preds = model.predict(X_s, verbose=0).flatten()

        # Group by label (month) — median per month
        label_arr = np.array(y_v)
        for true_soh in np.unique(label_arr):
            mask     = label_arr == true_soh
            est_soh  = float(np.median(preds[mask]))
            err      = est_soh - true_soh
            records.append({
                'vehicle_id': vid,
                'true_soh':   true_soh,
                'est_soh':    est_soh,
                'error':      err,
            })

    df = pd.DataFrame(records)
    if len(df) > 0:
        for _, row in df.iterrows():
            print(f"  {int(row['vehicle_id']):>8} | {'':>8} | "
                  f"{row['true_soh']:>9.2f} | {row['est_soh']:>8.2f} | "
                  f"{row['error']:>+7.2f}")
        overall_mae = mean_absolute_error(df['true_soh'], df['est_soh'])
        print(f"\n  Monthly-level MAE: {overall_mae:.2f}%")

    return df

# ============================================================
# STEP 6 — PLOTS
# ============================================================

def plot(history, y_te, y_pred, monthly_df):
    Path(CONFIG["RESULTS_DIR"]).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Training curves
    axes[0].plot(history.history['loss'],     label='Train')
    axes[0].plot(history.history['val_loss'], label='Val')
    axes[0].set(xlabel='Epoch', ylabel='MSE Loss', title='Training History')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Session-level scatter
    axes[1].scatter(y_te, y_pred, alpha=0.2, s=8, c='steelblue')
    lim = [y_te.min()-1, y_te.max()+1]
    axes[1].plot(lim, lim, 'r--', lw=1.5)
    mae = mean_absolute_error(y_te, y_pred)
    r2  = r2_score(y_te, y_pred)
    axes[1].set(xlabel='True SOH (%)', ylabel='Predicted SOH (%)',
                title=f'Session-level  MAE={mae:.2f}%  R²={r2:.3f}')
    axes[1].grid(True, alpha=0.3)

    # Monthly median scatter
    if len(monthly_df) > 0:
        axes[2].scatter(monthly_df['true_soh'], monthly_df['est_soh'],
                        alpha=0.6, s=30, c='orange')
        lim2 = [monthly_df['true_soh'].min()-1, monthly_df['true_soh'].max()+1]
        axes[2].plot(lim2, lim2, 'r--', lw=1.5)
        mae_m = mean_absolute_error(monthly_df['true_soh'], monthly_df['est_soh'])
        r2_m  = r2_score(monthly_df['true_soh'], monthly_df['est_soh'])
        axes[2].set(xlabel='True SOH (%)', ylabel='Median Est. SOH (%)',
                    title=f'Monthly median  MAE={mae_m:.2f}%  R²={r2_m:.3f}')
        axes[2].grid(True, alpha=0.3)

    plt.suptitle('GRU SOH Estimator — Raw Session Signals', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{CONFIG['RESULTS_DIR']}/soh_gru_results.png", dpi=150)
    plt.show()

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  SOH ESTIMATOR — GRU on Raw Session Signals")
    print("="*55)

    # Load labels
    soh_lookup = load_soh_labels()

    # Build datasets
    print(f"\nBuilding training dataset (vehicles {CONFIG['TRAIN_VIDS']})...")
    X_tr, y_tr = build_dataset(soh_lookup, CONFIG["TRAIN_VIDS"])
    print(f"  Train: {len(X_tr)} windows  shape={X_tr.shape}")

    print(f"\nBuilding test dataset (vehicles {CONFIG['TEST_VIDS']})...")
    X_te, y_te = build_dataset(soh_lookup, CONFIG["TEST_VIDS"])
    print(f"  Test:  {len(X_te)} windows  shape={X_te.shape}")

    if len(X_tr) == 0:
        raise RuntimeError("No training data — check RAW_ROOT path")

    # Train
    print("\nTraining GRU...")
    model, scaler, history = train(X_tr, y_tr)

    # Session-level evaluation
    n, t, f = X_te.shape
    X_te_s  = scaler.transform(X_te.reshape(-1, f)).reshape(n, t, f)
    y_pred  = model.predict(X_te_s, verbose=0).flatten()
    evaluate(model, scaler, X_te, y_te, soh_lookup, None)

    # Monthly median estimates
    monthly_df = monthly_estimates(model, scaler, soh_lookup)

    # Plot
    plot(history, y_te, y_pred, monthly_df)

    # Save
    Path("BCDOONREV/models").mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, CONFIG["SCALER_PATH"])
    monthly_df.to_csv(f"{CONFIG['RESULTS_DIR']}/soh_monthly_estimates.csv", index=False)

    print(f"\n  Model  → {CONFIG['MODEL_PATH']}")
    print(f"  Scaler → {CONFIG['SCALER_PATH']}")
    print(f"\n{'='*55}")
    print("  ✅ SOH GRU ESTIMATOR COMPLETE")
    print(f"{'='*55}")
    print("  Session input → GRU → current SOH estimate")
    print("  Monthly median of estimates → feeds into rul.py")
    print("="*55)