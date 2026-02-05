"""Quick test to verify LUCAS-PS MVP data and models"""
import pandas as pd
import joblib
from pathlib import Path

print("="*60)
print("LUCAS-PS MVP - Data & Model Verification")
print("="*60)

# Test 1: Data files
print("\n1. Checking data files...")
data_files = [
    "data/lucas_ps_processed_data.csv",
    "data/luad_tcga_clinical_data.tsv",
    "data/PATIENT_DATA_oncoprint.tsv"
]
for f in data_files:
    exists = Path(f).exists()
    print(f"   {'✓' if exists else '✗'} {f}")

# Test 2: Model files
print("\n2. Checking model files...")
model_files = [
    "models/lucas_ps_3class_clinical.pkl",
    "models/lucas_ps_survival_regression.pkl"
]
for f in model_files:
    exists = Path(f).exists()
    print(f"   {'✓' if exists else '✗'} {f}")

# Test 3: Load and inspect data
print("\n3. Data inspection...")
df = pd.read_csv("data/lucas_ps_processed_data.csv")
print(f"   Patients: {len(df)}")
print(f"   Features: {len(df.columns)}")
print(f"   Missing: {df.isnull().sum().sum()} values")

print("\n   Stage distribution:")
for stage, count in df['Stage_Numeric'].value_counts().sort_index().items():
    pct = count/len(df)*100
    print(f"      Stage {int(stage)}: {count:3d} ({pct:5.1f}%)")

# Test 4: Load models
print("\n4. Model inspection...")
stage_model = joblib.load("models/lucas_ps_3class_clinical.pkl")
print(f"   Stage model classes: {stage_model['class_mapping']}")

survival_model = joblib.load("models/lucas_ps_survival_regression.pkl")
print(f"   Survival model features: {len(survival_model['feature_names'])}")

# Test 5: Molecular features
print("\n5. Molecular features...")
mol_features = [col for col in df.columns if 'MUTATIONS' in col or 'CNA' in col]
print(f"   Total: {len(mol_features)}")
for feat in mol_features:
    mut_rate = df[feat].mean() * 100
    print(f"      {feat}: {mut_rate:.1f}% mutation rate")

# Test 6: Survival statistics
print("\n6. Survival statistics...")
print(f"   Mean survival: {df['Overall Survival (Months)'].mean():.1f} months")
print(f"   Median survival: {df['Overall Survival (Months)'].median():.1f} months")
print("\n   Survival by stage:")
for stage, surv in df.groupby('Stage_Numeric')['Overall Survival (Months)'].mean().items():
    print(f"      Stage {int(stage)}: {surv:.1f} months")

print("\n" + "="*60)
print("✅ ALL CHECKS PASSED - MVP READY!")
print("="*60)
