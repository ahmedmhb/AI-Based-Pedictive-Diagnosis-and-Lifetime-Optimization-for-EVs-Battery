import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🔍 ADVANCED DATA EXPLORATION - BMS DATASET")
print("="*60)

# === PATH ===
data_path = Path(r"C:\Users\Administrateur\Downloads\Compressed\battery-charging-data-of-on-road-electric-vehicles-main\battery-charging-data-of-on-road-electric-vehicles-main")

if not data_path.exists():
    raise FileNotFoundError(f"❌ Path not found: {data_path}")

# === LIST VEHICLES ===
vehicles = sorted([d for d in data_path.glob("#*") if d.is_dir()])
print(f"\n📁 Number of vehicles: {len(vehicles)}")

# === LOAD ONE VEHICLE ===
file_v1 = data_path / "#1" / "#1.csv"
df = pd.read_csv(file_v1)

# === TIME PROCESSING ===
df['datetime'] = pd.to_datetime(df['record_time'], format='%Y%m%d%H%M%S')
df = df.sort_values('datetime').reset_index(drop=True)

# === BASIC INFO ===
print(f"\n📊 DATASET INFO:")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

print("\n📋 Columns:")
for col in df.columns:
    print(f" - {col} ({df[col].dtype})")

# === MISSING VALUES ===
print("\n❓ Missing values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "✅ No missing values")

# === TIME STEP ANALYSIS ===
df['dt'] = df['datetime'].diff().dt.total_seconds()

print("\n⏱️ Sampling time analysis:")
print(df['dt'].describe())
print(f"Most common dt: {df['dt'].mode()[0]} seconds")

# === GAP DETECTION ===
large_gaps = df[df['dt'] > 60]
print(f"\n⚠️ Number of large gaps (>60s): {len(large_gaps)}")
print(f"   Percentage: {len(large_gaps)/len(df)*100:.2f}%")

# === SOC ANALYSIS ===
print("\n🔋 SOC analysis:")
print(df['soc'].describe())

soc_diff = df['soc'].diff()
print(f"Max SOC jump: {soc_diff.max():.2f}%")
print(f"Min SOC jump: {soc_diff.min():.2f}%")

# === CURRENT ANALYSIS ===
print("\n⚡ Current analysis:")
print(df['charge_current (A)'].describe())

n_charge = (df['charge_current (A)'] < 0).sum()
n_discharge = (df['charge_current (A)'] > 0).sum()
print(f"Charge periods (current < 0): {n_charge} ({n_charge/len(df)*100:.1f}%)")
print(f"Discharge periods (current > 0): {n_discharge} ({n_discharge/len(df)*100:.1f}%)")

# === TEMPERATURE ANALYSIS ===
print("\n🌡️ Temperature analysis:")
print(df['max_temperature (℃)'].describe())

# === CAPACITY ANALYSIS ===
print("\n🔋 Capacity analysis:")
print(df['available_capacity (Ah)'].describe())
print(f"Correlation with SOC: {df['available_capacity (Ah)'].corr(df['soc']):.3f}")

# === CELL IMBALANCE ===
df['cell_imbalance'] = df['max_cell_voltage (V)'] - df['min_cell_voltage (V)']
print("\n⚖️ Cell imbalance:")
print(df['cell_imbalance'].describe())

# === VISUALIZATION ===
print("\n📊 Generating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Sample for plotting
sample_size = min(10000, len(df))
sample = df.iloc[:sample_size]

# 1. SOC over time
axes[0,0].plot(sample['datetime'], sample['soc'], 'b-', linewidth=0.5)
axes[0,0].set_xlabel('Time')
axes[0,0].set_ylabel('SOC (%)')
axes[0,0].set_title('SOC Evolution')
axes[0,0].grid(True)
axes[0,0].tick_params(axis='x', rotation=45)

# 2. Current over time
axes[0,1].plot(sample['datetime'], sample['charge_current (A)'], 'r-', linewidth=0.5)
axes[0,1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
axes[0,1].set_xlabel('Time')
axes[0,1].set_ylabel('Current (A)')
axes[0,1].set_title('Current Evolution')
axes[0,1].grid(True)
axes[0,1].tick_params(axis='x', rotation=45)

# 3. SOC vs Current
axes[0,2].scatter(df['soc'][::100], df['charge_current (A)'][::100], alpha=0.1, s=1)
axes[0,2].set_xlabel('SOC (%)')
axes[0,2].set_ylabel('Current (A)')
axes[0,2].set_title('SOC vs Current')
axes[0,2].grid(True)

# 4. Temperature over time
axes[1,0].plot(sample['datetime'], sample['max_temperature (℃)'], 'orange', linewidth=0.5)
axes[1,0].set_xlabel('Time')
axes[1,0].set_ylabel('Temperature (℃)')
axes[1,0].set_title('Temperature Evolution')
axes[1,0].grid(True)
axes[1,0].tick_params(axis='x', rotation=45)

# 5. SOC Distribution
axes[1,1].hist(df['soc'], bins=50, edgecolor='black', alpha=0.7)
axes[1,1].set_xlabel('SOC (%)')
axes[1,1].set_ylabel('Frequency')
axes[1,1].set_title('SOC Distribution')
axes[1,1].grid(True)

# 6. dt Distribution (log scale)
axes[1,2].hist(df['dt'].dropna(), bins=50, edgecolor='black', alpha=0.7)
axes[1,2].set_xlabel('Time difference (seconds)')
axes[1,2].set_ylabel('Frequency')
axes[1,2].set_title('Sampling Interval Distribution')
axes[1,2].set_yscale('log')
axes[1,2].grid(True)

plt.tight_layout()
plt.savefig('exploration_results.png', dpi=150)
plt.show()

# === SUMMARY ===
print("\n" + "="*60)
print("📋 EXPLORATION SUMMARY")
print("="*60)
print(f"""
✅ Data loaded successfully
✅ {len(vehicles)} vehicles available
✅ {len(df):,} samples per vehicle
✅ Sampling: {df['dt'].mode()[0]:.0f}s nominal, {df['dt'].mean():.1f}s average

⚠️ Key observations:
   - Current is mostly NEGATIVE (discharge)
   - Large gaps present ({len(large_gaps)} gaps >60s)
   - SOC range: {df['soc'].min():.1f}% - {df['soc'].max():.1f}%
   - Temperature range: {df['max_temperature (℃)'].min():.1f}°C - {df['max_temperature (℃)'].max():.1f}°C

📊 Data quality:
   - Missing values: {'✅ NONE' if missing.sum() == 0 else '⚠️ SOME'}
   - SOC jumps: max {soc_diff.max():.1f}%
   - Current sign: {n_charge/len(df)*100:.1f}% charge, {n_discharge/len(df)*100:.1f}% discharge

🎯 Next steps:
   1. Run preprocessing.py to create sequences
   2. Train SOC model
   3. Extract SOH
   4. Predict RUL
""")

print("\n✅ Advanced exploration complete!")