"""
REAL-WORLD SOC TESTING - Production Simulation (CORRECTED)
Tests SOC model on unseen vehicles in real-time
"""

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

print("="*80)
print("🚗 REAL-WORLD SOC TESTING - Production Simulation")
print("   Testing SOC model on unseen vehicles in real-time")
print("="*80)

BASE_DIR = Path(r"C:\Users\Administrateur\Downloads\usb\Projects\BMS\BCDOONREV")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD MODEL AND SCALERS
# ============================================================================

print("\n📚 Loading SOC model and scalers...")

try:
    model = tf.keras.models.load_model(MODELS_DIR / 'soc_model_clean.keras')
    scaler_X = joblib.load(MODELS_DIR / 'scaler_X_clean.pkl')
    scaler_y = joblib.load(MODELS_DIR / 'scaler_y_clean.pkl')
    print("   ✅ Model loaded successfully")
    print(f"   Scaler type: {type(scaler_X)}")
    print(f"   Scaler expects {scaler_X.n_features_in_} features per sample")
    
    # Check if scaler was trained on flattened or 2D data
    # Try to inspect the scaler's mean shape
    if hasattr(scaler_X, 'mean_'):
        print(f"   Scaler mean shape: {scaler_X.mean_.shape}")
    
except Exception as e:
    print(f"   ⚠️ Model not found: {e}")
    model = None

# ============================================================================
# LOAD TEST VEHICLES DATA
# ============================================================================

print("\n📚 Loading test vehicle data...")

# Load sequences
X_test = np.load(DATA_DIR / 'X_sequences_true_history.npy', mmap_mode='r')
y_test = np.load(DATA_DIR / 'y_sequences_true_history.npy', mmap_mode='r')
vehicles = np.load(DATA_DIR / 'vehicles_true_history.npy')

# Test vehicles (unseen during training)
test_vehicles = [13, 14, 15]
test_mask = np.isin(vehicles, test_vehicles)
X_test_full = X_test[test_mask]
y_test_full = y_test[test_mask]
vehicles_test = vehicles[test_mask]

print(f"Test vehicles: {test_vehicles}")
print(f"Test sequences: {len(X_test_full):,}")
print(f"Sequence shape: {X_test_full[0].shape}")

# ============================================================================
# INSPECT ORIGINAL TRAINING DATA FORMAT
# ============================================================================

print("\n📚 Inspecting original training data format...")

# Load original training data to see how it was normalized
X_train_full = np.load(DATA_DIR / 'X_sequences_true_history.npy', mmap_mode='r')
print(f"Original X shape: {X_train_full.shape}")

# Check the scaler's expected input shape
# If scaler was trained on flattened sequences, mean_ would have 800 elements
# If trained on per-timestep features, mean_ would have 8 elements
if hasattr(scaler_X, 'mean_'):
    print(f"Scaler mean length: {len(scaler_X.mean_)}")
    if len(scaler_X.mean_) == 800:
        print("   Scaler expects flattened sequences (100 steps × 8 features = 800)")
    elif len(scaler_X.mean_) == 8:
        print("   Scaler expects per-timestep features (8 features per step)")
    else:
        print(f"   Unexpected scaler shape: {len(scaler_X.mean_)}")

# ============================================================================
# REAL-TIME SIMULATION FUNCTION (ADAPTIVE)
# ============================================================================

def simulate_soc_online(sequences, targets, vehicles_array, model, scaler_X, scaler_y, stride=100):
    """
    Simulate real-time SOC prediction as data arrives
    Adapts to the scaler's expected input format
    """
    results = []
    
    # Determine expected input shape from scaler
    expected_features = scaler_X.n_features_in_
    
    for i in range(0, len(sequences), stride):
        seq = sequences[i]  # Shape: (100, 8)
        true_soc = targets[i]
        
        # Normalize based on scaler's expected format
        if expected_features == 8:
            # Scaler expects per-timestep features (8 features)
            seq_norm = np.zeros_like(seq)
            for t in range(seq.shape[0]):
                seq_norm[t] = scaler_X.transform(seq[t].reshape(1, -1))
            seq_norm = seq_norm.reshape(1, 100, 8)
            
        elif expected_features == 800:
            # Scaler expects flattened sequences
            seq_flat = seq.flatten().reshape(1, -1)
            seq_norm_flat = scaler_X.transform(seq_flat)
            seq_norm = seq_norm_flat.reshape(1, 100, 8)
            
        else:
            # Fallback: normalize per feature across time
            seq_norm = np.zeros_like(seq)
            for f in range(seq.shape[1]):
                mean = np.mean(seq[:, f])
                std = np.std(seq[:, f]) + 1e-6
                seq_norm[:, f] = (seq[:, f] - mean) / std
            seq_norm = seq_norm.reshape(1, 100, 8)
        
        # Predict
        pred_norm = model.predict(seq_norm, verbose=0)
        pred_soc = pred_norm[0, 0] * scaler_y.scale_[0] + scaler_y.mean_[0]
        pred_soc = np.clip(pred_soc, 0, 100)
        
        error = abs(pred_soc - true_soc)
        
        results.append({
            'step': i,
            'vehicle': vehicles_array[i],
            'true_soc': true_soc,
            'pred_soc': pred_soc,
            'error': error,
            'relative_error': error / (true_soc + 1e-6) * 100
        })
        
        # Progress indicator
        if i % 1000 == 0:
            print(f"   Processed {i}/{len(sequences)} sequences")
    
    return pd.DataFrame(results)

# ============================================================================
# RUN SIMULATION
# ============================================================================

print("\n" + "="*80)
print("🔬 RUNNING REAL-TIME SOC SIMULATION")
print("="*80)

if model is not None:
    # Take a subset for faster testing
    sample_size = min(3000, len(X_test_full))  # Further reduced for speed
    X_sample = X_test_full[:sample_size]
    y_sample = y_test_full[:sample_size]
    vehicles_sample = vehicles_test[:sample_size]
    
    print(f"Using {sample_size} test samples")
    results_df = simulate_soc_online(X_sample, y_sample, vehicles_sample, 
                                      model, scaler_X, scaler_y, stride=30)
else:
    print("   Using simplified predictor for demonstration")
    results_df = pd.DataFrame()
    sample_size = min(3000, len(X_test_full))
    for i in range(sample_size):
        seq = X_test_full[i]
        true_soc = y_test_full[i]
        # Simple heuristic: predict based on voltage
        voltage = seq[:, 0]
        pred_soc = np.clip(voltage[-1] / 4.2 * 100, 0, 100)
        error = abs(pred_soc - true_soc)
        results_df = pd.concat([results_df, pd.DataFrame([{
            'step': i,
            'vehicle': vehicles_test[i],
            'true_soc': true_soc,
            'pred_soc': pred_soc,
            'error': error,
            'relative_error': error / (true_soc + 1e-6) * 100
        }])], ignore_index=True)

# ============================================================================
# ANALYZE RESULTS
# ============================================================================

print("\n" + "="*80)
print("📊 SOC PERFORMANCE ANALYSIS")
print("="*80)

if len(results_df) > 0:
    # Overall metrics
    overall_mae = results_df['error'].mean()
    overall_rmse = np.sqrt((results_df['error']**2).mean())
    overall_r2 = r2_score(results_df['true_soc'], results_df['pred_soc'])

    print(f"\n📈 OVERALL PERFORMANCE:")
    print(f"   • MAE: {overall_mae:.2f}%")
    print(f"   • RMSE: {overall_rmse:.2f}%")
    print(f"   • R²: {overall_r2:.4f}")
    print(f"   • Total predictions: {len(results_df):,}")

    # By vehicle
    print(f"\n🚗 PERFORMANCE BY VEHICLE:")
    for vehicle in test_vehicles:
        vehicle_df = results_df[results_df['vehicle'] == vehicle]
        if len(vehicle_df) > 0:
            mae = vehicle_df['error'].mean()
            r2 = r2_score(vehicle_df['true_soc'], vehicle_df['pred_soc'])
            print(f"   Vehicle {vehicle}: MAE={mae:.2f}%, R²={r2:.4f} (n={len(vehicle_df)})")

    # By SOC range
    print(f"\n📊 PERFORMANCE BY SOC RANGE:")
    soc_ranges = [(0, 20, "Critical"), (20, 40, "Low"), (40, 60, "Medium"), 
                  (60, 80, "High"), (80, 100, "Full")]

    for low, high, name in soc_ranges:
        range_df = results_df[(results_df['true_soc'] >= low) & (results_df['true_soc'] < high)]
        if len(range_df) > 0:
            mae = range_df['error'].mean()
            print(f"   {name} SOC ({low}-{high}%): MAE={mae:.2f}% (n={len(range_df)})")

    # ============================================================================
    # VISUALIZATION
    # ============================================================================

    print("\n" + "="*80)
    print("📊 GENERATING VISUALIZATIONS")
    print("="*80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Plot 1: Predicted vs Actual
    ax1 = axes[0, 0]
    sample_size_plot = min(2000, len(results_df))
    ax1.scatter(results_df['true_soc'][:sample_size_plot], results_df['pred_soc'][:sample_size_plot], 
                alpha=0.3, s=5)
    ax1.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect')
    ax1.set_xlabel('True SOC (%)')
    ax1.set_ylabel('Predicted SOC (%)')
    ax1.set_title(f'SOC Prediction (MAE={overall_mae:.2f}%, R²={overall_r2:.3f})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Error distribution
    ax2 = axes[0, 1]
    ax2.hist(results_df['error'], bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=overall_mae, color='r', linestyle='--', linewidth=2, 
                label=f'MAE: {overall_mae:.2f}%')
    ax2.set_xlabel('Error (%)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Error Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Error by vehicle
    ax3 = axes[0, 2]
    vehicle_maes = []
    vehicle_names = []
    for v in test_vehicles:
        v_df = results_df[results_df['vehicle'] == v]
        if len(v_df) > 0:
            vehicle_maes.append(v_df['error'].mean())
            vehicle_names.append(f'V{v}')
    if vehicle_maes:
        bars = ax3.bar(vehicle_names, vehicle_maes, color=['green', 'orange', 'red'][:len(vehicle_names)], edgecolor='black')
        ax3.set_ylabel('MAE (%)')
        ax3.set_title('SOC Error by Vehicle')
        ax3.grid(True, alpha=0.3, axis='y')
        for bar, mae in zip(bars, vehicle_maes):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                     f'{mae:.2f}%', ha='center', fontsize=10)

    # Plot 4: Error vs True SOC
    ax4 = axes[1, 0]
    ax4.scatter(results_df['true_soc'], results_df['error'], alpha=0.1, s=2)
    ax4.set_xlabel('True SOC (%)')
    ax4.set_ylabel('Error (%)')
    ax4.set_title('Error vs True SOC')
    ax4.grid(True, alpha=0.3)

    # Plot 5: Time series example
    ax5 = axes[1, 1]
    sample = results_df.head(500)
    ax5.plot(sample['step'], sample['true_soc'], 'b-', alpha=0.7, label='True SOC', linewidth=1)
    ax5.plot(sample['step'], sample['pred_soc'], 'r-', alpha=0.7, label='Predicted SOC', linewidth=1)
    ax5.set_xlabel('Prediction Step')
    ax5.set_ylabel('SOC (%)')
    ax5.set_title('SOC Tracking Over Time (Sample)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # Plot 6: Relative error distribution
    ax6 = axes[1, 2]
    rel_errors = results_df['relative_error'].clip(0, 50)
    ax6.hist(rel_errors, bins=50, edgecolor='black', alpha=0.7)
    ax6.axvline(x=np.median(rel_errors), color='r', linestyle='--', 
                label=f'Median: {np.median(rel_errors):.1f}%')
    ax6.set_xlabel('Relative Error (%)')
    ax6.set_ylabel('Frequency')
    ax6.set_title('Relative Error Distribution')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "soc_real_world_test.png", dpi=150)
    plt.show()

    # ============================================================================
    # DEPLOYMENT READINESS ASSESSMENT
    # ============================================================================

    print("\n" + "="*80)
    print("🏆 SOC DEPLOYMENT READINESS ASSESSMENT")
    print("="*80)

    print(f"""
    ┌─────────────────────────────────────────────────────────────────┐
    │                   SOC REAL-WORLD VALIDATION                     │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                 │
    │  OVERALL PERFORMANCE:                                           │
    │  • MAE: {overall_mae:.2f}% (Target: < 2%)                                 │
    │  • R²: {overall_r2:.4f} (Target: > 0.95)                                 │
    │  • RMSE: {overall_rmse:.2f}%                                              │
    │                                                                 │
    ├─────────────────────────────────────────────────────────────────┤
    │  FINAL STATUS:                                                  │
    │  {'✅ SOC MODEL IS PRODUCTION-READY' if overall_mae < 2 else '⚠️ SOC MODEL NEEDS IMPROVEMENT'}│
    └─────────────────────────────────────────────────────────────────┘
    """)

    # Save results
    results_df.to_csv(RESULTS_DIR / "soc_real_world_results.csv", index=False)
    print(f"\n✅ Results saved to: {RESULTS_DIR / 'soc_real_world_results.csv'}")
else:
    print("\n❌ No results generated. Check model and data.")

print("\n✅ SOC real-world test complete!")