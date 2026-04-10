import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🚀 PRÉTRAITEMENT - Version avec VRAIE histoire SOC temporelle")
print("="*60)

# === CONFIGURATION ===
BASE_DIR = Path(r"C:\Users\Administrateur\Downloads\usb\Projects\BMS\BCDOONREV")
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Source des données
SOURCE_PATH = Path(r"C:\Users\Administrateur\Downloads\Compressed\battery-charging-data-of-on-road-electric-vehicles-main\battery-charging-data-of-on-road-electric-vehicles-main")

if not SOURCE_PATH.exists():
    print(f"❌ Source non trouvée: {SOURCE_PATH}")
    exit()

# === PARAMÈTRES ===
train_vehicles = list(range(1, 16))  # Véhicules 1-15 pour l'entraînement
sequence_length = 100
max_gap = 60  # secondes
stride = 20

print(f"\n📊 CONFIGURATION:")
print(f"   Véhicules d'entraînement: {train_vehicles}")
print(f"   Longueur séquence: {sequence_length}")
print(f"   Stride: {stride}")
print(f"   Gap max: {max_gap}s")

# === FEATURES ===
features = [
    'pack_voltage (V)',
    'current_abs',
    'charge_current (A)',
    'max_temperature (℃)',
    'cell_imbalance',
    'temp_spread',
    'power'
]

# 🔥 CRUCIAL: On va ajouter SOC comme feature APRÈS création des séquences
print(f"   Features de base: {len(features)}")

# === STOCKAGE ===
all_sequences = []
all_targets = []
all_vehicle_ids = []
all_segment_ids = []
all_soc_sequences = []  # Pour stocker les séquences SOC

for v in train_vehicles:
    print(f"\n📦 Traitement véhicule #{v}...")
    
    file_path = SOURCE_PATH / f"#{v}" / f"#{v}.csv"
    df = pd.read_csv(file_path)
    print(f"   Lignes chargées: {len(df):,}")
    
    # Nettoyage
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    
    # Feature engineering
    df['datetime'] = pd.to_datetime(df['record_time'], format='%Y%m%d%H%M%S')
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Features dérivées
    df['current_abs'] = df['charge_current (A)'].abs()
    df['cell_imbalance'] = df['max_cell_voltage (V)'] - df['min_cell_voltage (V)']
    df['temp_spread'] = df['max_temperature (℃)'] - df['min_temperature (℃)']
    df['power'] = df['pack_voltage (V)'] * df['charge_current (A)'].abs() / 1000
    
    # Détection des gaps
    df['time_diff'] = df['datetime'].diff().dt.total_seconds().fillna(0)
    df['segment_id'] = (df['time_diff'] > max_gap).cumsum()
    
    print(f"   Segments continus: {df['segment_id'].nunique()}")
    
    # Extraction des séquences
    seq_count = 0
    
    for seg_id, segment in df.groupby('segment_id'):
        if len(segment) < sequence_length + 1:
            continue
        
        # 🔥 Séquence des features (sans SOC)
        data = segment[features].values.astype(np.float32)
        
        # 🔥 SÉQUENCE SOC (HISTORIQUE RÉELLE)
        soc_data = segment['soc'].values.astype(np.float32)
        
        # Target: SOC au timestep suivant
        targets = segment['soc'].values.astype(np.float32)
        
        # Créer les séquences
        for i in range(0, len(segment) - sequence_length, stride):
            # Features (V, I, T, etc.)
            seq_features = data[i:i+sequence_length]
            # SOC historique (t-99 à t)
            seq_soc = soc_data[i:i+sequence_length]
            
            # 🔥 CONCATÉNER: features + SOC historique
            seq_full = np.column_stack([seq_features, seq_soc])
            
            all_sequences.append(seq_full)
            all_targets.append(targets[i+sequence_length])
            all_vehicle_ids.append(v)
            all_segment_ids.append(seg_id)
            all_soc_sequences.append(seq_soc)
            seq_count += 1
    
    print(f"   ✅ {seq_count} séquences")

# === CONVERSION ===
X = np.array(all_sequences, dtype=np.float32)
y = np.array(all_targets, dtype=np.float32)
vehicles = np.array(all_vehicle_ids, dtype=np.int32)
segments = np.array(all_segment_ids, dtype=np.int32)

print(f"\n📊 DATASET FINAL:")
print(f"X shape: {X.shape} (séquences, timesteps, features={X.shape[-1]})")
print(f"   - Features 0-6: V, I_abs, I, T, imbalance, T_spread, power")
print(f"   - Feature 7: SOC(t) HISTORIQUE (temps réel)!")
print(f"y shape: {y.shape}")
print(f"Véhicules: {np.unique(vehicles)}")
print(f"Segments: {len(np.unique(segments))}")
print(f"Mémoire X: {X.nbytes / 1e9:.2f} GB")

# === SAUVEGARDE ===
print(f"\n💾 Sauvegarde dans {DATA_DIR}...")
np.save(DATA_DIR / 'X_sequences_true_history.npy', X)
np.save(DATA_DIR / 'y_sequences_true_history.npy', y)
np.save(DATA_DIR / 'vehicles_true_history.npy', vehicles)
np.save(DATA_DIR / 'segments_true_history.npy', segments)

print(f"\n✅ Fichiers sauvegardés:")
print(f"   - X_sequences_true_history.npy ({X.nbytes / 1e9:.2f} GB)")
print(f"   - y_sequences_true_history.npy")
print(f"   - vehicles_true_history.npy")
print(f"   - segments_true_history.npy")

# === VÉRIFICATION RAPIDE ===
print("\n🔍 VÉRIFICATION:")
print(f"Première séquence - SOC historique (derniers 10 timesteps):")
print(f"  {X[0, -10:, -1]}")
print(f"Target SOC: {y[0]:.2f}%")

print(f"\nDistribution SOC dans les séquences:")
soc_values = X[:, :, -1].flatten()
print(f"  Min: {soc_values.min():.1f}%")
print(f"  Max: {soc_values.max():.1f}%")
print(f"  Mean: {soc_values.mean():.1f}%")

# === RAPPORT ===
print("\n" + "="*60)
print("📋 RAPPORT PRÉTRAITEMENT")
print("="*60)
print(f"""
✅ DONNÉES PRÉTRAITÉES:
   - Véhicules: {len(train_vehicles)}/20
   - Séquences: {len(X):,}
   - Features: {X.shape[-1]} (inclut SOC historique)
   - Timesteps par séquence: {sequence_length}

✅ CE QUI A CHANGÉ:
   Avant: SOC constant sur toute la séquence ❌
   Maintenant: VRAIE séquence SOC(t-99) → SOC(t) ✅

✅ EXEMPLE:
   Une séquence contient:
   - Timestep 0: SOC = {X[0, 0, -1]:.1f}%
   - Timestep 50: SOC = {X[0, 50, -1]:.1f}%
   - Timestep 99: SOC = {X[0, 99, -1]:.1f}%
   - Target: SOC = {y[0]:.1f}% (timestep 100)

🚀 PRÊT POUR MODÈLE SOC!
""")

print("\n✅ Preprocessing terminé!")