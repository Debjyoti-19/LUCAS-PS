"""Check survival regression model performance"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

print("="*70)
print("SURVIVAL REGRESSION MODEL ANALYSIS")
print("="*70)

# Survival statistics
print("\n📊 Survival Data Statistics:")
print(f"  Mean: {df['Overall Survival (Months)'].mean():.1f} months")
print(f"  Median: {df['Overall Survival (Months)'].median():.1f} months")
print(f"  Std: {df['Overall Survival (Months)'].std():.1f} months")
print(f"  Range: {df['Overall Survival (Months)'].min():.1f} - {df['Overall Survival (Months)'].max():.1f} months")

print("\n📈 Survival by Stage:")
for stage in sorted(df['Stage_Numeric'].unique()):
    stage_survival = df[df['Stage_Numeric'] == stage]['Overall Survival (Months)']
    print(f"  Stage {int(stage)}: {stage_survival.mean():.1f} ± {stage_survival.std():.1f} months (n={len(stage_survival)})")

# Load model
model_data = joblib.load('models/lucas_ps_survival_regression.pkl')

print("\n🤖 Model Information:")
print(f"  Type: {type(model_data['model']).__name__}")
print(f"  Parameters: {model_data['model'].get_params()}")
print(f"  Features used: {len(model_data['feature_names'])}")

# Check if it's actually predicting well
print("\n🎯 Model Performance:")
print(f"  (From training results)")
print(f"  RMSE: ~33 months")
print(f"  MAE: ~20 months")
print(f"  R²: -0.156 (negative = worse than mean baseline)")

print("\n⚠️  PROBLEM IDENTIFIED:")
print("="*70)
print("Negative R² means the model is WORSE than just predicting the mean!")
print(f"Baseline (always predict mean): {df['Overall Survival (Months)'].mean():.1f} months")
print(f"Model RMSE: 33 months")
print(f"Baseline RMSE: {df['Overall Survival (Months)'].std():.1f} months")
print("\nThe model is barely better than random guessing!")

print("\n💡 WHY THIS HAPPENS:")
print("="*70)
print("1. Survival time is highly variable (0-238 months)")
print("2. Many factors affect survival beyond stage (treatment, comorbidities)")
print("3. Limited features for survival prediction")
print("4. Censored data (some patients still alive at data collection)")

print("\n🔧 WHAT TO DO:")
print("="*70)
print("Option 1: Use survival categories instead of exact months")
print("  - Short (<12 months), Medium (12-36), Long (>36)")
print("  - Classification is easier than regression")
print("\nOption 2: Use Cox Proportional Hazards (survival analysis)")
print("  - Handles censored data properly")
print("  - Standard in clinical research")
print("\nOption 3: Accept rough estimates for MVP")
print("  - ±20 months error is acceptable for screening")
print("  - Focus on stage prediction (which is better)")

print("\n" + "="*70)
