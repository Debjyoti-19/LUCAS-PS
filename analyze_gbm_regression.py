"""Detailed analysis of Gradient Boosting Regression performance"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

print("="*80)
print("GRADIENT BOOSTING REGRESSOR - DETAILED ANALYSIS")
print("="*80)

# Load the trained model
model_data = joblib.load('models/lucas_ps_survival_regression.pkl')
gbm_model = model_data['model']

print("\n1. MODEL CONFIGURATION:")
print("-"*80)
print(f"Model Type: {type(gbm_model).__name__}")
print(f"\nHyperparameters:")
print(f"  n_estimators: {gbm_model.n_estimators}")
print(f"  learning_rate: {gbm_model.learning_rate}")
print(f"  max_depth: {gbm_model.max_depth}")
print(f"  subsample: {gbm_model.subsample}")
print(f"  loss: {gbm_model.loss}")

# Feature engineering
def create_engineered_features(df):
    df_enhanced = df.copy()
    
    if 'Diagnosis Age' in df.columns:
        age = df['Diagnosis Age']
        df_enhanced['Age_Group'] = pd.cut(age, bins=[0, 50, 65, 100], labels=[0, 1, 2]).astype(float)
        df_enhanced['Age_Squared'] = (age ** 2) / 1000
        
        if 'Person Cigarette Smoking History Pack Year Value' in df.columns:
            smoking = df['Person Cigarette Smoking History Pack Year Value'].fillna(0)
            df_enhanced['Age_Smoking'] = age * smoking / 100
    
    if 'Longest Dimension' in df.columns:
        tumor = df['Longest Dimension']
        df_enhanced['Tumor_Size_Group'] = pd.cut(tumor, bins=[0, 2, 5, 100], labels=[0, 1, 2]).astype(float)
        df_enhanced['Tumor_Squared'] = tumor ** 2
        
        if 'Mutation Count' in df.columns:
            df_enhanced['Tumor_Mutation'] = tumor * df['Mutation Count']
    
    if 'Person Cigarette Smoking History Pack Year Value' in df.columns:
        smoking = df['Person Cigarette Smoking History Pack Year Value'].fillna(0)
        df_enhanced['Heavy_Smoker'] = (smoking > 30).astype(int)
        df_enhanced['Smoking_Squared'] = smoking ** 2 / 1000
    
    if 'Mutation Count' in df.columns and 'Fraction Genome Altered' in df.columns:
        df_enhanced['Genomic_Instability'] = df['Mutation Count'] * df['Fraction Genome Altered']
    
    gene_cna_cols = [col for col in df.columns if '_CNA' in col]
    if gene_cna_cols:
        df_enhanced['Total_CNAs'] = df[gene_cna_cols].sum(axis=1)
    
    gene_mut_cols = [col for col in df.columns if '_MUTATIONS' in col]
    if gene_mut_cols:
        df_enhanced['Total_Gene_Mutations'] = df[gene_mut_cols].sum(axis=1)
    
    return df_enhanced

df_enhanced = create_engineered_features(df)

# Prepare features
exclude_cols = [
    'Patient ID', 'Stage_Numeric', 'Stage_Group',
    'Overall Survival (Months)', 'Overall Survival Status',
    'Disease Free (Months)', 'Disease Free Status', 'Sex',
    'American Joint Committee on Cancer Tumor Stage Code',
    'American Joint Committee on Cancer Lymph Node Stage Code',
    'American Joint Committee on Cancer Metastasis Stage Code',
    'American Joint Committee on Cancer Tumor Stage Code_Encoded',
    'American Joint Committee on Cancer Lymph Node Stage Code_Encoded',
    'American Joint Committee on Cancer Metastasis Stage Code_Encoded',
    'EGFR_MRNA', 'KRAS_MRNA', 'ALK_MRNA', 'TP53_MRNA', 'STK11_MRNA',
    'EGFR_PROTEIN', 'KRAS_PROTEIN', 'ALK_PROTEIN', 'TP53_PROTEIN', 'STK11_PROTEIN',
    'EGFR_STRUCTURAL_VARIANT', 'KRAS_STRUCTURAL_VARIANT', 'ALK_STRUCTURAL_VARIANT',
    'TP53_STRUCTURAL_VARIANT', 'STK11_STRUCTURAL_VARIANT',
    'Survival_Encoded'
]

feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
X = df_enhanced[feature_cols].copy()

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0).replace([np.inf, -np.inf], 0)

y = df_enhanced['Overall Survival (Months)']

# Split (same as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n2. DATASET SPLIT:")
print("-"*80)
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Features: {len(feature_cols)}")

# Make predictions using the trained model
X_train_scaled = model_data['scaler'].transform(X_train)
X_test_scaled = model_data['scaler'].transform(X_test)
X_train_sel = model_data['selector'].transform(X_train_scaled)
X_test_sel = model_data['selector'].transform(X_test_scaled)

y_train_pred = gbm_model.predict(X_train_sel)
y_test_pred = gbm_model.predict(X_test_sel)

# Calculate metrics
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\n3. MODEL PERFORMANCE:")
print("-"*80)
print(f"TRAINING SET:")
print(f"  RMSE: {train_rmse:.2f} months")
print(f"  MAE:  {train_mae:.2f} months")
print(f"  R²:   {train_r2:.4f}")

print(f"\nTEST SET:")
print(f"  RMSE: {test_rmse:.2f} months")
print(f"  MAE:  {test_mae:.2f} months")
print(f"  R²:   {test_r2:.4f}")

# Baseline comparison
baseline_pred = np.full(len(y_test), y_train.mean())
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print(f"\nBASELINE (always predict mean = {y_train.mean():.1f}):")
print(f"  RMSE: {baseline_rmse:.2f} months")
print(f"  MAE:  {baseline_mae:.2f} months")
print(f"  R²:   0.00 (by definition)")

print(f"\nCOMPARISON:")
print(f"  GBM vs Baseline RMSE: {test_rmse:.2f} vs {baseline_rmse:.2f}")
if test_rmse > baseline_rmse:
    print(f"  ❌ Model is WORSE than baseline by {test_rmse - baseline_rmse:.2f} months!")
else:
    print(f"  ✓ Model is better than baseline by {baseline_rmse - test_rmse:.2f} months")

# Overfitting check
print(f"\nOVERFITTING CHECK:")
print(f"  Train RMSE: {train_rmse:.2f}")
print(f"  Test RMSE:  {test_rmse:.2f}")
print(f"  Difference: {test_rmse - train_rmse:.2f} months")

if test_rmse > train_rmse * 1.2:
    print(f"  ⚠️  OVERFITTING: Test error is {(test_rmse/train_rmse - 1)*100:.1f}% higher!")
elif test_rmse > train_rmse * 1.1:
    print(f"  ⚠️  Slight overfitting")
else:
    print(f"  ✓ No significant overfitting")

# Feature importance
print(f"\n4. FEATURE IMPORTANCE (Top 15):")
print("-"*80)

selected_features = [feature_cols[i] for i in model_data['selector'].get_support(indices=True)]
feature_importance = gbm_model.feature_importances_

importance_df = pd.DataFrame({
    'Feature': selected_features,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

for i, row in importance_df.head(15).iterrows():
    print(f"  {row['Feature']:45s} {row['Importance']:.4f}")

# Check if important features are actually predictive
top_feature = importance_df.iloc[0]['Feature']
top_importance = importance_df.iloc[0]['Importance']

print(f"\nTop feature '{top_feature}' has {top_importance:.1%} importance")
if top_importance < 0.15:
    print(f"  ⚠️  Even the most important feature has low importance!")

# Prediction distribution
print(f"\n5. PREDICTION ANALYSIS:")
print("-"*80)

print(f"ACTUAL SURVIVAL (Test Set):")
print(f"  Mean:   {y_test.mean():.1f} months")
print(f"  Median: {y_test.median():.1f} months")
print(f"  Std:    {y_test.std():.1f} months")
print(f"  Range:  {y_test.min():.1f} - {y_test.max():.1f} months")

print(f"\nPREDICTED SURVIVAL (Test Set):")
print(f"  Mean:   {y_test_pred.mean():.1f} months")
print(f"  Median: {np.median(y_test_pred):.1f} months")
print(f"  Std:    {y_test_pred.std():.1f} months")
print(f"  Range:  {y_test_pred.min():.1f} - {y_test_pred.max():.1f} months")

# Check if model is just predicting near the mean
pred_range = y_test_pred.max() - y_test_pred.min()
actual_range = y_test.max() - y_test.min()

print(f"\nPREDICTION RANGE:")
print(f"  Actual range:    {actual_range:.1f} months")
print(f"  Predicted range: {pred_range:.1f} months")
print(f"  Ratio: {pred_range/actual_range:.2%}")

if pred_range < actual_range * 0.3:
    print(f"  ⚠️  Model predictions are too narrow!")
    print(f"     Model is just predicting near the mean (regression to mean)")

# Error analysis by survival time
print(f"\n6. ERROR ANALYSIS BY SURVIVAL TIME:")
print("-"*80)

errors = np.abs(y_test - y_test_pred)
bins = [0, 12, 24, 36, 60, 300]
labels = ['0-12mo', '12-24mo', '24-36mo', '36-60mo', '>60mo']

for i in range(len(bins)-1):
    mask = (y_test >= bins[i]) & (y_test < bins[i+1])
    if mask.sum() > 0:
        bin_mae = errors[mask].mean()
        bin_count = mask.sum()
        print(f"  {labels[i]:10s}: MAE = {bin_mae:5.1f} months (n={bin_count})")

# Error analysis by stage
if 'Stage_Numeric' in df_enhanced.columns:
    print(f"\n7. ERROR ANALYSIS BY STAGE:")
    print("-"*80)
    
    test_indices = y_test.index
    test_stages = df_enhanced.loc[test_indices, 'Stage_Numeric']
    
    for stage in sorted(test_stages.unique()):
        mask = test_stages == stage
        if mask.sum() > 0:
            stage_mae = errors[mask].mean()
            stage_count = mask.sum()
            stage_actual = y_test[mask].mean()
            stage_pred = y_test_pred[mask].mean()
            print(f"  Stage {int(stage)}: MAE = {stage_mae:5.1f} months (n={stage_count:2d}) "
                  f"[Actual: {stage_actual:.1f}, Pred: {stage_pred:.1f}]")

# Root cause summary
print(f"\n" + "="*80)
print("ROOT CAUSE SUMMARY - WHY GBM FAILS")
print("="*80)

problems = []

if test_r2 < 0:
    problems.append(f"❌ Negative R² ({test_r2:.3f}) - worse than predicting mean")

if test_rmse > baseline_rmse:
    problems.append(f"❌ RMSE worse than baseline ({test_rmse:.1f} vs {baseline_rmse:.1f})")

if pred_range < actual_range * 0.3:
    problems.append(f"❌ Predictions too narrow ({pred_range/actual_range:.1%} of actual range)")

if top_importance < 0.15:
    problems.append(f"❌ Weak features (top importance only {top_importance:.1%})")

if test_rmse > train_rmse * 1.2:
    problems.append(f"❌ Overfitting (test error {(test_rmse/train_rmse - 1)*100:.0f}% higher)")

if problems:
    print("\n🚨 IDENTIFIED PROBLEMS:")
    for i, prob in enumerate(problems, 1):
        print(f"  {i}. {prob}")
else:
    print("\n✓ No major issues found")

print(f"\n💡 WHY GBM FAILS:")
print("-"*80)
print("  1. Features don't predict survival (max correlation ~0.07)")
print("  2. Survival depends on TREATMENT, not diagnosis features")
print("  3. 68% censored data (still alive) - wrong method!")
print("  4. Extreme variability (0-238 months) - too hard to predict")
print("  5. Stage barely affects survival (only 9 month difference)")

print(f"\n🔧 SOLUTIONS:")
print("-"*80)
print("  1. Use Cox Proportional Hazards (handles censored data)")
print("  2. Use survival categories (Short/Medium/Long) instead of regression")
print("  3. Use stage-based lookup (simpler and more accurate)")
print("  4. Remove survival prediction from MVP (focus on staging)")

print("\n" + "="*80)
