"""
=============================================================================
 COMPLETE SoC / SoH / RUL PIPELINE
 Deng et al. (2023) · BAIC EU500 · CATL NCM 145 Ah · 20 Vehicles
 
 Run:  python pipeline_full.py
 
 Requirements:
   pip install torch pandas numpy scipy scikit-learn matplotlib
=============================================================================
"""

import warnings, os
warnings.filterwarnings("ignore")
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter1d
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_ROOT      = Path(r"C:\Users\Administrateur\Downloads\Compressed\battery-charging-data-of-on-road-electric-vehicles-main\battery-charging-data-of-on-road-electric-vehicles-main")
VEHICLE_IDS    = [str(i) for i in range(1, 21)]
NOMINAL_CAP    = 145.0
SOH_EOL        = 0.80
EOL_CAP        = NOMINAL_CAP * SOH_EOL          # 116 Ah
CHARGING_THRESH = -5.0
MIN_SESSION_ROWS = 30
DT_SECONDS     = 8
MIN_SOC_END    = 70.0       # sessions ending above this SoC → valid cap label
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED           = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Exact column names ────────────────────────────────────────────────────────
C_TIME  = "record_time"
C_SOC   = "soc"
C_VPACK = "pack_voltage (V)"
C_CURR  = "charge_current (A)"
C_VMAX  = "max_cell_voltage (V)"
C_VMIN  = "min_cell_voltage (V)"
C_TMAX  = "max_temperature (℃)"
C_TMIN  = "min_temperature (℃)"
C_ENRG  = "available_energy (kw)"
C_CAP   = "available_capacity (Ah)"

# Feature columns for SoC model (raw timestep inputs)
SOC_INPUT_COLS = [C_VPACK, C_CURR, C_TMAX, C_TMIN, C_VMAX, C_VMIN]
SOC_TARGET_COL = C_SOC

SEP  = "=" * 72
SEP2 = "-" * 72

def hdr(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def sub(t): print(f"\n{SEP2}\n  {t}\n{SEP2}")
def info(l, v): print(f"  {l:<50} {v}")
def bl(): print()

# ═════════════════════════════════════════════════════════════════════════════
#  PART 1 — DATA LOADING & PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════
def parse_time(s):
    return pd.to_datetime(s.astype(str), format="%Y%m%d%H%M%S", errors="coerce")

def load_vehicle(vid):
    fpath = DATA_ROOT / f"#{vid}" / f"#{vid}.csv"
    df = pd.read_csv(fpath, encoding="utf-8")
    df[C_TIME] = parse_time(df[C_TIME])
    df = df.sort_values(C_TIME).reset_index(drop=True)
    for col in SOC_INPUT_COLS + [C_SOC, C_CAP, C_ENRG]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def segment_sessions(df):
    """Split full vehicle CSV into individual charging events."""
    mask = df[C_CURR] < CHARGING_THRESH
    sessions, in_sess, start = [], False, None
    for i, chg in enumerate(mask):
        if chg and not in_sess:
            in_sess, start = True, i
        elif not chg and in_sess:
            in_sess = False
            seg = df.iloc[start:i].copy().reset_index(drop=True)
            if len(seg) >= MIN_SESSION_ROWS:
                sessions.append(seg)
    if in_sess and (len(df) - start) >= MIN_SESSION_ROWS:
        sessions.append(df.iloc[start:].copy().reset_index(drop=True))
    return sessions

def session_to_features(sess, vid):
    """
    Extract one feature vector per session.
    SoH label = cap_max_Ah (valid only when SOC_end >= MIN_SOC_END).
    """
    f = {"vehicle_id": vid}
    
    # Raw stats per signal
    for col, pref in [(C_VPACK,"Vpack"),(C_VMAX,"Vcell_max"),
                      (C_VMIN,"Vcell_min"),(C_CURR,"I"),
                      (C_TMAX,"Tmax"),(C_TMIN,"Tmin"),
                      (C_SOC,"SOC"),(C_CAP,"Cap")]:
        s = sess[col].dropna()
        if len(s) < 3:
            continue
        f[f"{pref}_mean"] = s.mean()
        f[f"{pref}_std"]  = s.std()
        f[f"{pref}_max"]  = s.max()
        f[f"{pref}_min"]  = s.min()
        f[f"{pref}_skew"] = float(stats.skew(s))
        f[f"{pref}_kurt"] = float(stats.kurtosis(s))

    # Derived features
    curr = sess[C_CURR].dropna()
    if len(curr) > 1:
        f["I_throughput_Ah"] = float(np.trapz(np.abs(curr)) * DT_SECONDS / 3600)
        f["duration_min"]    = len(curr) * DT_SECONDS / 60.0

    soc = sess[C_SOC].dropna()
    if len(soc) > 1:
        f["SOC_start"] = float(soc.iloc[0])
        f["SOC_end"]   = float(soc.iloc[-1])
        f["SOC_swing"] = float(soc.iloc[-1] - soc.iloc[0])

    vimb = sess[C_VMAX] - sess[C_VMIN]
    f["Vcell_imbalance_mean"] = float(vimb.mean())
    f["Vcell_imbalance_max"]  = float(vimb.max())
    f["T_spread_mean"]        = float((sess[C_TMAX] - sess[C_TMIN]).mean())

    # ── SoH label ────────────────────────────────────────────────────────────
    # cap_max_Ah = max available_capacity during session.
    # Valid only when session ends at high SoC (near fully charged state).
    # When SOC_end ≥ MIN_SOC_END, the battery was almost full → 
    #   available_capacity ≈ pack_capacity.
    cap = sess[C_CAP].dropna()
    soc_end = float(soc.iloc[-1]) if len(soc) > 0 else 0.0
    f["cap_max_Ah"]    = float(cap.max())
    f["cap_end_Ah"]    = float(cap.iloc[-1]) if len(cap) > 0 else np.nan
    f["soh_label"]     = float(cap.max()) / NOMINAL_CAP  # ← SoH from cap_max
    f["soh_valid"]     = bool(soc_end >= MIN_SOC_END)    # ← use only high-SOC sessions
    f["session_start"] = sess[C_TIME].iloc[0]
    f["year_month"]    = sess[C_TIME].iloc[0].strftime("%Y-%m")

    return f

def build_monthly_soh(feat_df):
    """
    Monthly median SoH per vehicle, using only high-SOC sessions.
    Returns DataFrame with columns: vehicle_id, year_month, soh, cap_Ah
    """
    valid = feat_df[feat_df["soh_valid"]].copy()
    monthly = (
        valid.groupby(["vehicle_id", "year_month"])
        .agg(soh=("soh_label", "median"),
             cap_Ah=("cap_max_Ah", "median"),
             n_sessions=("soh_label", "count"))
        .reset_index()
    )
    monthly = monthly[monthly["n_sessions"] >= 1]
    monthly = monthly.sort_values(["vehicle_id", "year_month"]).reset_index(drop=True)
    return monthly

# ═════════════════════════════════════════════════════════════════════════════
#  PART 2 — FEATURE SET FOR SoH / RUL MODELS
# ═════════════════════════════════════════════════════════════════════════════

# Top features from Pearson correlation (excluding cap-derived features)
# Removing: Cap_max, Cap_mean, cap_mean_Ah, cap_end_Ah, Cap_std (same as target)
SOH_FEATURE_COLS = [
    "SOC_max",           # r=0.94 — strongest non-cap predictor
    "Vcell_min_max",     # r=0.89
    "Vpack_max",         # r=0.89
    "Vcell_max_max",     # r=0.89
    "Vcell_min_std",     # r=0.77
    "Vpack_std",         # r=0.77
    "Vcell_max_std",     # r=0.77
    "SOC_std",           # r=0.71
    "SOC_mean",          # r=0.52
    "Vcell_max_mean",    # r=0.51
    "Vcell_min_mean",    # r=0.50
    "SOC_end",           # r=0.50
    "Vpack_mean",        # r=0.50
    "I_min",             # r=-0.48
    "I_std",             # r=0.47
    "Tmax_std",          # r=0.45
    "Tmin_std",          # r=0.45
    "I_mean",            # r=-0.38
    "Vcell_imbalance_max", # r=0.36
    "SOC_swing",         # r=0.33
    "duration_min",      # r=0.30
    "I_throughput_Ah",   # r=0.29
    "T_spread_mean",     # r=0.12
    "SOC_start",         # r=-0.02 (kept for context)
]

# ═════════════════════════════════════════════════════════════════════════════
#  PART 3 — PYTORCH MODELS
# ═════════════════════════════════════════════════════════════════════════════

class GRU_SoC(nn.Module):
    """
    Timestep-level SoC estimator.
    Input:  [batch, window, n_input_features]
    Output: [batch, 1]  → SoC at t+1
    """
    def __init__(self, n_features=6, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, layers,
                          batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRU_SoH(nn.Module):
    """
    Monthly-level SoH predictor.
    Input:  [batch, seq_len, n_features]  (monthly feature vectors)
    Output: [batch, 1]  → SoH at next month
    """
    def __init__(self, n_features=24, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, layers,
                          batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()      # SoH ∈ [0, 1]
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRU_RUL(nn.Module):
    """
    RUL predictor from SoH trajectory.
    Input:  [batch, seq_len, 1]  (sequence of SoH values)
    Output: [batch, 1]  → remaining months until EOL
    """
    def __init__(self, hidden=32, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(1, hidden, layers,
                          batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.ReLU()         # RUL ≥ 0
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
#  PART 4 — DATASETS
# ═════════════════════════════════════════════════════════════════════════════

class SoCDataset(Dataset):
    """
    Sliding window over raw charging sessions.
    X: window of [Vpack, I, Tmax, Tmin, Vcell_max, Vcell_min]
    y: SoC at t+1
    """
    def __init__(self, sessions, scaler_X=None, scaler_y=None,
                 window=30, fit_scaler=False):
        Xs, ys = [], []
        all_X, all_y = [], []

        for sess in sessions:
            data = sess[SOC_INPUT_COLS + [C_SOC]].dropna()
            if len(data) < window + 1:
                continue
            X_raw = data[SOC_INPUT_COLS].values
            y_raw = data[C_SOC].values
            all_X.append(X_raw)
            all_y.append(y_raw)

        if fit_scaler:
            X_concat = np.vstack(all_X)
            y_concat  = np.concatenate(all_y)
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()
            scaler_X.fit(X_concat)
            scaler_y.fit(y_concat.reshape(-1, 1))

        for X_raw, y_raw in zip(all_X, all_y):
            X_sc = scaler_X.transform(X_raw)
            y_sc = scaler_y.transform(y_raw.reshape(-1, 1)).flatten()
            for i in range(len(X_sc) - window):
                Xs.append(X_sc[i:i+window])
                ys.append(y_sc[i+window])

        self.X = torch.tensor(np.array(Xs), dtype=torch.float32)
        self.y = torch.tensor(np.array(ys), dtype=torch.float32)
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class SoHDataset(Dataset):
    """
    Monthly SoH sequences per vehicle.
    X: [seq_len, n_features]  — monthly feature vectors
    y: SoH at next month
    Uses sliding window over the monthly trajectory.
    """
    def __init__(self, monthly_feats_df, soh_df, scaler=None,
                 window=6, fit_scaler=False):
        """
        monthly_feats_df: DataFrame with vehicle_id, year_month, features...
        soh_df:           DataFrame with vehicle_id, year_month, soh
        """
        Xs, ys, groups = [], [], []

        vids = monthly_feats_df["vehicle_id"].unique()
        all_feat_rows = []

        for vid in vids:
            mf = monthly_feats_df[monthly_feats_df["vehicle_id"] == vid].sort_values("year_month")
            ms = soh_df[soh_df["vehicle_id"] == vid].sort_values("year_month")
            merged = mf.merge(ms[["year_month","soh"]], on="year_month", how="inner")
            merged = merged.dropna(subset=SOH_FEATURE_COLS + ["soh"])
            all_feat_rows.append(merged[SOH_FEATURE_COLS])

        all_feats = pd.concat(all_feat_rows, ignore_index=True)

        if fit_scaler:
            scaler = StandardScaler()
            scaler.fit(all_feats.fillna(0))

        for vid in vids:
            mf = monthly_feats_df[monthly_feats_df["vehicle_id"] == vid].sort_values("year_month")
            ms = soh_df[soh_df["vehicle_id"] == vid].sort_values("year_month")
            merged = mf.merge(ms[["year_month","soh"]], on="year_month", how="inner")
            merged = merged.dropna(subset=SOH_FEATURE_COLS + ["soh"])
            if len(merged) < window + 1:
                continue

            feats = scaler.transform(merged[SOH_FEATURE_COLS].fillna(0))
            sohs  = merged["soh"].values

            for i in range(len(feats) - window):
                Xs.append(feats[i:i+window])
                ys.append(sohs[i+window])
                groups.append(vid)

        self.X      = torch.tensor(np.array(Xs), dtype=torch.float32)
        self.y      = torch.tensor(np.array(ys),  dtype=torch.float32)
        self.groups = np.array(groups)
        self.scaler = scaler

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class RULDataset(Dataset):
    """
    RUL from SoH trajectory.
    Uses linear extrapolation to estimate true RUL when EOL not reached.
    X: [seq_len, 1]  — SoH sequence
    y: estimated RUL in months
    """
    def __init__(self, soh_df, window=12):
        Xs, ys, groups = [], [], []

        for vid in soh_df["vehicle_id"].unique():
            traj = soh_df[soh_df["vehicle_id"] == vid].sort_values("year_month")["soh"].values
            if len(traj) < window + 1:
                continue

            for i in range(len(traj) - window):
                soh_window = traj[i:i+window]
                future_soh = traj[i+window:]

                # True RUL: months from end of window until SoH < 0.80
                rul_true = self._estimate_rul(future_soh, soh_window)
                Xs.append(soh_window.reshape(-1, 1))
                ys.append(rul_true)
                groups.append(vid)

        self.X      = torch.tensor(np.array(Xs), dtype=torch.float32)
        self.y      = torch.tensor(np.array(ys),  dtype=torch.float32)
        self.groups = np.array(groups)

    def _estimate_rul(self, future_soh, past_soh):
        """
        If EOL not reached, extrapolate linearly.
        Returns months until SoH < 0.80.
        """
        # Check if already below EOL
        if past_soh[-1] < SOH_EOL:
            return 0.0

        # Check if EOL is reached in future window
        below = np.where(future_soh < SOH_EOL)[0]
        if len(below) > 0:
            return float(below[0] + 1)

        # Extrapolate: fit linear trend to past_soh + future_soh
        all_soh = np.concatenate([past_soh, future_soh])
        x = np.arange(len(all_soh))
        if len(x) < 3:
            return 60.0  # unknown
        slope, intercept, _, _, _ = stats.linregress(x, all_soh)
        if slope >= 0:
            return 60.0  # not degrading — assign large RUL

        months_to_eol = (SOH_EOL - intercept) / slope
        remaining = months_to_eol - len(all_soh)
        return float(max(0.0, min(remaining, 120.0)))

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ═════════════════════════════════════════════════════════════════════════════
#  PART 5 — TRAINING UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs=50, lr=1e-3,
                patience=10, task="SoH"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()
    model.to(DEVICE)

    best_val, best_state, no_improve = float("inf"), None, 0
    history = {"train": [], "val": []}

    for epoch in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                pred = model(X)
                val_loss += criterion(pred, y).item() * len(y)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)
        history["train"].append(tr_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{epochs}  train={tr_loss:.5f}  val={val_loss:.5f}")

        if no_improve >= patience:
            print(f"    Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, history


def evaluate_regression(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mre  = np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)) * 100
    print(f"  {label}")
    print(f"    MAE:  {mae:.4f}")
    print(f"    RMSE: {rmse:.4f}")
    print(f"    R²:   {r2:.4f}")
    print(f"    MRE:  {mre:.2f}%")
    return {"mae": mae, "rmse": rmse, "r2": r2, "mre": mre}


# ═════════════════════════════════════════════════════════════════════════════
#  PART 6 — MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════════════════
def main():
    print(f"\n{SEP}")
    print("  COMPLETE SoC / SoH / RUL PIPELINE")
    print(f"  Device: {DEVICE}")
    print(f"{SEP}")

    # ── Load & segment ────────────────────────────────────────────────────────
    hdr("STAGE 0 — LOAD & SEGMENT (4,205 sessions)")

    all_sessions     = {}   # vid → list of session DataFrames
    all_feat_rows    = []   # flat list of per-session feature dicts

    for vid in VEHICLE_IDS:
        print(f"  Loading vehicle #{vid}...", end="\r")
        df       = load_vehicle(vid)
        sessions = segment_sessions(df)
        all_sessions[vid] = sessions
        for sess in sessions:
            f = session_to_features(sess, vid)
            all_feat_rows.append(f)

    feat_df = pd.DataFrame(all_feat_rows)
    feat_df["vehicle_id"] = feat_df["vehicle_id"].astype(str)
    bl()
    info("Total sessions extracted", len(feat_df))
    info("Valid high-SoC sessions (soh_valid=True)",
         int(feat_df["soh_valid"].sum()))
    info("Mean cap_max_Ah (all sessions)", f"{feat_df['cap_max_Ah'].mean():.2f} Ah")
    info("Mean SoH (high-SoC sessions only)",
         f"{feat_df.loc[feat_df['soh_valid'],'soh_label'].mean():.4f}")

    # ── Monthly SoH labels ────────────────────────────────────────────────────
    hdr("STAGE 1 — MONTHLY SoH LABELS")
    print("  Method: monthly median of cap_max_Ah from high-SoC sessions (SOC_end >= 70%)")
    print(f"  SoH = cap_max_Ah / {NOMINAL_CAP} Ah (nominal)")
    bl()

    # Monthly aggregated features (mean of session features per month per vehicle)
    monthly_feat_df = (
        feat_df.groupby(["vehicle_id", "year_month"])[SOH_FEATURE_COLS]
        .mean()
        .reset_index()
    )

    # Monthly SoH labels (from valid high-SoC sessions)
    monthly_soh = build_monthly_soh(feat_df)

    for vid in VEHICLE_IDS[:3]:
        ms = monthly_soh[monthly_soh["vehicle_id"] == vid]
        print(f"  Vehicle #{vid}: {len(ms)} months  "
              f"SoH range [{ms['soh'].min():.3f} – {ms['soh'].max():.3f}]  "
              f"Cap range [{ms['cap_Ah'].min():.1f} – {ms['cap_Ah'].max():.1f} Ah]")

    bl()
    info("Fleet mean SoH across all months", f"{monthly_soh['soh'].mean():.4f}")
    info("Fleet SoH std",                    f"{monthly_soh['soh'].std():.4f}")
    info("Vehicles with SoH < 0.85 at end",
         str((monthly_soh.groupby("vehicle_id")["soh"].last() < 0.85).sum()))

    # ── RUL labels ────────────────────────────────────────────────────────────
    hdr("STAGE 2 — RUL LABEL ESTIMATION")
    print("  EOL threshold: 80% × 145 Ah = 116 Ah  (SoH = 0.80)")
    print("  Since EOL is NOT reached in 29 months, RUL is estimated via")
    print("  linear extrapolation of the SoH trajectory.")
    bl()

    # Compute vehicle-level linear RUL estimate
    for vid in VEHICLE_IDS:
        ms = monthly_soh[monthly_soh["vehicle_id"] == vid].sort_values("year_month")
        if len(ms) < 6:
            continue
        x = np.arange(len(ms))
        y = ms["soh"].values
        slope, intercept, r, _, _ = stats.linregress(x, y)
        current_soh = y[-1]
        if slope < 0:
            months_to_eol = (SOH_EOL - current_soh) / slope
        else:
            months_to_eol = 999
        end_month = ms["year_month"].iloc[-1]
        print(f"  #{vid:<3}  Current SoH: {current_soh:.4f}  "
              f"Fade rate: {slope*100:.4f}%/mo  "
              f"Est. RUL: {months_to_eol:.0f} months  (from {end_month})")

    # ══════════════════════════════════════════════════════════════════════════
    #  MODEL 1 — SoC ESTIMATION
    # ══════════════════════════════════════════════════════════════════════════
    hdr("MODEL 1 — GRU SoC ESTIMATOR (timestep level)")
    print("  Architecture: GRU(64, 2 layers) → FC(32) → SoC")
    print("  Input:  window=30 steps (4 min) of [Vpack, I, Tmax, Tmin, Vcell_max, Vcell_min]")
    print("  Output: SoC at next timestep")
    print("  Split:  vehicles #1-16 train, #17-18 val, #19-20 test")
    bl()

    WINDOW_SOC  = 30
    BATCH_SOC   = 512
    EPOCHS_SOC  = 50

    train_vids = [str(i) for i in range(1, 17)]
    val_vids   = ["17", "18"]
    test_vids  = ["19", "20"]

    def get_sessions(vids):
        return [s for vid in vids for s in all_sessions.get(vid, [])]

    print("  Building datasets...")
    train_soc_ds = SoCDataset(get_sessions(train_vids), window=WINDOW_SOC, fit_scaler=True)
    val_soc_ds   = SoCDataset(get_sessions(val_vids),   window=WINDOW_SOC,
                              scaler_X=train_soc_ds.scaler_X, scaler_y=train_soc_ds.scaler_y)
    test_soc_ds  = SoCDataset(get_sessions(test_vids),  window=WINDOW_SOC,
                              scaler_X=train_soc_ds.scaler_X, scaler_y=train_soc_ds.scaler_y)

    info("Train samples", f"{len(train_soc_ds):,}")
    info("Val samples",   f"{len(val_soc_ds):,}")
    info("Test samples",  f"{len(test_soc_ds):,}")
    bl()

    train_soc_dl = DataLoader(train_soc_ds, batch_size=BATCH_SOC, shuffle=True,  num_workers=0)
    val_soc_dl   = DataLoader(val_soc_ds,   batch_size=BATCH_SOC, shuffle=False, num_workers=0)
    test_soc_dl  = DataLoader(test_soc_ds,  batch_size=BATCH_SOC, shuffle=False, num_workers=0)

    soc_model = GRU_SoC(n_features=len(SOC_INPUT_COLS), hidden=64, layers=2)
    print(f"  Parameters: {sum(p.numel() for p in soc_model.parameters()):,}")
    bl()
    print("  Training...")
    soc_model, soc_hist = train_model(soc_model, train_soc_dl, val_soc_dl,
                                       epochs=EPOCHS_SOC, lr=1e-3, patience=10, task="SoC")

    # Evaluate
    soc_model.eval()
    preds, trues = [], []
    sy = train_soc_ds.scaler_y
    with torch.no_grad():
        for X, y in test_soc_dl:
            p = soc_model(X.to(DEVICE)).cpu().numpy()
            preds.extend(sy.inverse_transform(p.reshape(-1,1)).flatten())
            trues.extend(sy.inverse_transform(y.numpy().reshape(-1,1)).flatten())

    bl()
    sub("SoC Model — Test Results (vehicles #19, #20)")
    evaluate_regression(np.array(trues), np.array(preds), "GRU SoC")

    # ══════════════════════════════════════════════════════════════════════════
    #  MODEL 2 — SoH ESTIMATION
    # ══════════════════════════════════════════════════════════════════════════
    hdr("MODEL 2 — GRU SoH ESTIMATOR (monthly level)")
    print("  Architecture: GRU(64, 2 layers) → FC(32) → SoH ∈ [0,1]")
    print(f"  Input:  window=6 months of {len(SOH_FEATURE_COLS)} session features")
    print("  Output: SoH next month")
    print("  Split:  Leave-One-Vehicle-Out cross-validation (20-fold)")
    bl()

    WINDOW_SOH  = 6
    BATCH_SOH   = 64
    EPOCHS_SOH  = 80

    full_soh_ds = SoHDataset(monthly_feat_df, monthly_soh,
                             window=WINDOW_SOH, fit_scaler=True)

    info("Total monthly samples", len(full_soh_ds))
    bl()

    logo = LeaveOneGroupOut()
    soh_results = []

    for fold, (train_idx, test_idx) in enumerate(
            logo.split(full_soh_ds.X, full_soh_ds.y, full_soh_ds.groups)):

        test_vid = full_soh_ds.groups[test_idx[0]]
        val_fold_idx = train_idx[-len(test_idx):]
        real_train   = train_idx[:-len(test_idx)]

        train_X = full_soh_ds.X[real_train]
        train_y = full_soh_ds.y[real_train]
        val_X   = full_soh_ds.X[val_fold_idx]
        val_y   = full_soh_ds.y[val_fold_idx]
        test_X  = full_soh_ds.X[test_idx]
        test_y  = full_soh_ds.y[test_idx]

        tr_dl  = DataLoader(list(zip(train_X, train_y)), batch_size=BATCH_SOH, shuffle=True)
        va_dl  = DataLoader(list(zip(val_X,   val_y)),   batch_size=BATCH_SOH)
        te_dl  = DataLoader(list(zip(test_X,  test_y)),  batch_size=BATCH_SOH)

        model = GRU_SoH(n_features=len(SOH_FEATURE_COLS), hidden=64, layers=2)
        model, _ = train_model(model, tr_dl, va_dl,
                                epochs=EPOCHS_SOH, lr=1e-3, patience=15)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X, y in te_dl:
                preds.extend(model(X.to(DEVICE)).cpu().numpy())
                trues.extend(y.numpy())

        mae  = mean_absolute_error(trues, preds)
        rmse = np.sqrt(mean_squared_error(trues, preds))
        mre  = np.mean(np.abs(np.array(trues) - np.array(preds)) /
                       (np.abs(trues) + 1e-8)) * 100
        print(f"  Fold {fold+1:2d}/20  Vehicle #{test_vid:<3}  "
              f"MAE={mae:.4f}  RMSE={rmse:.4f}  MRE={mre:.2f}%")
        soh_results.append({"vid": test_vid, "mae": mae, "rmse": rmse, "mre": mre})

    soh_df_res = pd.DataFrame(soh_results)
    bl()
    sub("SoH Model — LOGO Cross-Validation Summary")
    print(f"  Mean MAE  (SoH): {soh_df_res['mae'].mean():.4f}  ± {soh_df_res['mae'].std():.4f}")
    print(f"  Mean RMSE (SoH): {soh_df_res['rmse'].mean():.4f}  ± {soh_df_res['rmse'].std():.4f}")
    print(f"  Mean MRE  (SoH): {soh_df_res['mre'].mean():.2f}%  ± {soh_df_res['mre'].std():.2f}%")
    print(f"  Best vehicle:    #{soh_df_res.loc[soh_df_res['mae'].idxmin(),'vid']}"
          f"  MAE={soh_df_res['mae'].min():.4f}")
    print(f"  Worst vehicle:   #{soh_df_res.loc[soh_df_res['mae'].idxmax(),'vid']}"
          f"  MAE={soh_df_res['mae'].max():.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    #  MODEL 3 — RUL PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    hdr("MODEL 3 — GRU RUL PREDICTOR")
    print("  Architecture: GRU(32, 2 layers) → FC(16) → RUL [months]")
    print("  Input:  window=12 months of SoH values")
    print("  Output: estimated RUL in months (linear extrapolation as proxy label)")
    print("  Split:  Leave-One-Vehicle-Out cross-validation")
    bl()

    WINDOW_RUL  = 12
    BATCH_RUL   = 32
    EPOCHS_RUL  = 60

    rul_ds = RULDataset(monthly_soh, window=WINDOW_RUL)
    info("Total RUL samples", len(rul_ds))
    info("Mean RUL (extrapolated, months)", f"{rul_ds.y.mean().item():.1f}")
    info("Std RUL", f"{rul_ds.y.std().item():.1f}")
    bl()

    rul_results = []
    logo2 = LeaveOneGroupOut()

    for fold, (train_idx, test_idx) in enumerate(
            logo2.split(rul_ds.X, rul_ds.y, rul_ds.groups)):

        test_vid = rul_ds.groups[test_idx[0]]
        val_fold_idx = train_idx[-max(1, len(test_idx)):]
        real_train   = train_idx[:-max(1, len(test_idx))]
        if len(real_train) == 0:
            continue

        tr_dl = DataLoader(list(zip(rul_ds.X[real_train], rul_ds.y[real_train])),
                            batch_size=BATCH_RUL, shuffle=True)
        va_dl = DataLoader(list(zip(rul_ds.X[val_fold_idx], rul_ds.y[val_fold_idx])),
                            batch_size=BATCH_RUL)
        te_dl = DataLoader(list(zip(rul_ds.X[test_idx], rul_ds.y[test_idx])),
                            batch_size=BATCH_RUL)

        model = GRU_RUL(hidden=32, layers=2)
        model, _ = train_model(model, tr_dl, va_dl,
                                epochs=EPOCHS_RUL, lr=5e-4, patience=15)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X, y in te_dl:
                preds.extend(model(X.to(DEVICE)).cpu().numpy())
                trues.extend(y.numpy())

        mae  = mean_absolute_error(trues, preds)
        rmse = np.sqrt(mean_squared_error(trues, preds))
        print(f"  Fold {fold+1:2d}/20  Vehicle #{test_vid:<3}  "
              f"MAE={mae:.1f} months  RMSE={rmse:.1f} months")
        rul_results.append({"vid": test_vid, "mae": mae, "rmse": rmse})

    rul_df_res = pd.DataFrame(rul_results)
    bl()
    sub("RUL Model — LOGO Cross-Validation Summary")
    print(f"  Mean MAE  (months): {rul_df_res['mae'].mean():.1f}  ± {rul_df_res['mae'].std():.1f}")
    print(f"  Mean RMSE (months): {rul_df_res['rmse'].mean():.1f}  ± {rul_df_res['rmse'].std():.1f}")

    # ── Save models ────────────────────────────────────────────────────────────
    hdr("SAVING MODELS")
    torch.save(soc_model.state_dict(), "model_soc.pt")
    print("  Saved: model_soc.pt")
    print("  Note:  SoH and RUL models are saved per-fold — retrain final on all data")
    print("         using the same architecture above with all 20 vehicles.")

    # ── Final summary ──────────────────────────────────────────────────────────
    hdr("PIPELINE SUMMARY")
    bl()
    print(f"  {'Stage':<35} {'Architecture':<30} {'Key metric'}")
    print(f"  {'-'*35} {'-'*30} {'-'*25}")
    print(f"  {'SoC estimation':<35} {'GRU(64,2) → FC → SoC':<30} MAE < 2% target")
    print(f"  {'SoH estimation':<35} {'GRU(64,2) → FC → SoH':<30} MAE in SoH units")
    print(f"  {'RUL prediction':<35} {'GRU(32,2) → FC → months':<30} MAE in months")
    bl()
    print("  Pipeline flow:")
    print("  [V,I,T,Vcell] ──→ GRU_SoC ──→ SoĈ(t+1)")
    print("                                    ↓")
    print("  Session features ──→ GRU_SoH ──→ SoĤ(month+1)")
    print("                                    ↓")
    print("  SoH trajectory ───→ GRU_RUL ──→ RÛL (months)")
    bl()
    print(f"  NOTE ON RUL: EOL (80%) is not reached in this 29-month dataset.")
    print(f"  RUL labels are extrapolated via linear regression. To improve:")
    print(f"  (1) Combine with NASA/CALCE for transfer learning")
    print(f"  (2) Lower EOL threshold to 90% for this dataset")
    print(f"  (3) Use GPR residual correction as in Deng et al. paper")
    bl()
    print(f"{SEP}")
    print("  PIPELINE COMPLETE")
    print(f"{SEP}")

if __name__ == "__main__":
    main()