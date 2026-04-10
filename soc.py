import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🔋 SOC MODEL - Split propre par véhicule")
print("="*60)

# Configuration GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✅ GPU: {gpus[0].name}")

# Chemins
BASE_DIR = Path(r"C:\Users\Administrateur\Downloads\usb\Projects\BMS\BCDOONREV")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"

MODELS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# 1. CHARGER LES DONNÉES
print("\n📂 Loading sequences with SOC history...")
X = np.load(DATA_DIR / 'X_sequences_true_history.npy', mmap_mode='r')
y = np.load(DATA_DIR / 'y_sequences_true_history.npy', mmap_mode='r')
vehicles = np.load(DATA_DIR / 'vehicles_true_history.npy')

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Véhicules uniques: {np.unique(vehicles)}")

# 2. 🔥 SPLIT PROPRE PAR VÉHICULE
print("\n✂️ Split propre par véhicule...")

train_vehicles = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 10 véhicules pour train
val_vehicles = [11, 12]  # 2 véhicules pour validation
test_vehicles = [13, 14, 15]  # 3 véhicules pour test

train_mask = np.isin(vehicles, train_vehicles)
val_mask = np.isin(vehicles, val_vehicles)
test_mask = np.isin(vehicles, test_vehicles)

X_train_full = X[train_mask]
y_train_full = y[train_mask]
X_val_full = X[val_mask]
y_val_full = y[val_mask]
X_test = X[test_mask]
y_test = y[test_mask]

print(f"Train: {len(X_train_full):,} séquences ({len(train_vehicles)} véhicules)")
print(f"Val: {len(X_val_full):,} séquences ({len(val_vehicles)} véhicules)")
print(f"Test: {len(X_test):,} séquences ({len(test_vehicles)} véhicules)")

# 3. SOUS-ÉCHANTILLONNAGE (pour mémoire)
n_samples = 200000
print(f"\n📉 Using {n_samples:,} training samples...")
idx = np.random.choice(len(X_train_full), n_samples, replace=False)
X_train = X_train_full[idx]
y_train = y_train_full[idx]

# 4. NORMALISATION
print("\n📊 Normalization...")

scaler_X = StandardScaler()
X_train_flat = X_train.reshape(-1, X_train.shape[-1])
X_train_norm = scaler_X.fit_transform(X_train_flat).reshape(X_train.shape)

X_val_flat = X_val_full.reshape(-1, X_val_full.shape[-1])
X_val_norm = scaler_X.transform(X_val_flat).reshape(X_val_full.shape)

X_test_flat = X_test.reshape(-1, X_test.shape[-1])
X_test_norm = scaler_X.transform(X_test_flat).reshape(X_test.shape)

scaler_y = StandardScaler()
y_train_norm = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_val_norm = scaler_y.transform(y_val_full.reshape(-1, 1)).flatten()
y_test_norm = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

print(f"Train: {X_train_norm.shape[0]:,}")
print(f"Val: {X_val_norm.shape[0]:,}")
print(f"Test: {X_test_norm.shape[0]:,}")

# 5. MODÈLE GRU
print("\n🏗️ Building GRU model...")

model = tf.keras.Sequential([
    tf.keras.layers.GRU(64, input_shape=(100, 8), dropout=0.2),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

model.summary()

# 6. CALLBACKS
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
    tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR / 'best_soc_split.keras'), save_best_only=True)
]

# 7. ENTRAÎNEMENT
print("\n🏋️ Training...")
history = model.fit(
    X_train_norm, y_train_norm,
    validation_data=(X_val_norm, y_val_norm),
    epochs=50,
    batch_size=128,
    callbacks=callbacks,
    verbose=1
)

# 8. ÉVALUATION
print("\n📊 Evaluation...")
y_pred_norm = model.predict(X_test_norm, verbose=0)
y_pred = y_pred_norm.flatten() * scaler_y.scale_[0] + scaler_y.mean_[0]
y_true = y_test_norm * scaler_y.scale_[0] + scaler_y.mean_[0]

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print(f"\n🎯 SOC Performance (clean split):")
print(f"   MAE: {mae:.2f}%")
print(f"   RMSE: {rmse:.2f}%")
print(f"   R²: {r2:.4f}")

# 9. VISUALISATION
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Loss curves
axes[0,0].plot(history.history['loss'], label='Train')
axes[0,0].plot(history.history['val_loss'], label='Val')
axes[0,0].set_title('Loss')
axes[0,0].legend()
axes[0,0].grid(True)

# MAE curves
axes[0,1].plot(history.history['mae'], label='Train')
axes[0,1].plot(history.history['val_mae'], label='Val')
axes[0,1].set_title('MAE (normalized)')
axes[0,1].legend()
axes[0,1].grid(True)

# Predictions
sample_size = min(2000, len(y_true))
axes[1,0].scatter(y_true[:sample_size], y_pred[:sample_size], alpha=0.1, s=1)
axes[1,0].plot([0, 100], [0, 100], 'r--')
axes[1,0].set_xlabel('True SOC (%)')
axes[1,0].set_ylabel('Predicted SOC (%)')
axes[1,0].set_title(f'SOC (MAE={mae:.2f}%, R²={r2:.3f})')
axes[1,0].grid(True)

# Error distribution
errors = np.abs(y_pred - y_true)
axes[1,1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
axes[1,1].axvline(x=mae, color='r', linestyle='--', label=f'MAE: {mae:.2f}%')
axes[1,1].set_xlabel('Error (%)')
axes[1,1].set_ylabel('Frequency')
axes[1,1].set_title('Error Distribution')
axes[1,1].legend()
axes[1,1].grid(True)

plt.tight_layout()
plt.savefig(PLOTS_DIR / 'soc_clean_split.png', dpi=150)
plt.show()

# 10. SAUVEGARDE
print("\n💾 Saving model...")
model.save(MODELS_DIR / 'soc_model_clean.keras')
joblib.dump(scaler_X, MODELS_DIR / 'scaler_X_clean.pkl')
joblib.dump(scaler_y, MODELS_DIR / 'scaler_y_clean.pkl')

# 11. RAPPORT
print("\n" + "="*60)
print("📊 SOC WITH CLEAN SPLIT - RESULTS")
print("="*60)
print(f"""
SPLIT STRATEGY:
--------------
Train vehicles: {train_vehicles}
Val vehicles: {val_vehicles}
Test vehicles: {test_vehicles}

DATASET:
--------
Train: {X_train_norm.shape[0]:,} sequences
Val: {X_val_norm.shape[0]:,} sequences
Test: {X_test_norm.shape[0]:,} sequences

PERFORMANCE:
-----------
Test MAE: {mae:.2f}%
Test RMSE: {rmse:.2f}%
Test R²: {r2:.4f}

✅ MODEL READY FOR SOH & RUL!
""")

print("\n✅ SOC model complete!")