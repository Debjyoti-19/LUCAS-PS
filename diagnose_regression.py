"""Deep dive into why survival regression is bad"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

print("="*70)
print("DIAGNOSING BAD SURVIVAL REGRESSION - ROOT CAUSE ANALYSIS")
print("="*70)

# 1. TARGET VARIABLE ANALYSIS
print("\n1. SURVIVAL TIME DISTRIBUTION:")
print("-"*70)

survival = df['Overall Survival (Months)']
print(f"  Mean: {survival.mean():.1f} months")
print(f"  Median: {survival.median():.1f} months")
print(f"  Std Dev: {survival.std():.1f} months")
print(f"  Min: {survival.min():.1f} months")
print(f"  Max: {survival.max():.1f} months")
print(f"  Range: {survival.max() - survival.min():.1f} months")

# Coefficient of variation
cv = survival.std() / survival.mean()
print(f"\n  Coefficient of Variation: {cv:.2f}")
if cv > 0.5:
    print("  ⚠️  EXTREME VARIABILITY - Very hard to predict!")

# Check distribution
print("\n  Distribution:")
print(f"    0-12 months:  {(survival <= 12).sum():3d} ({(survival <= 12).sum()/len(survival)*100:.1f}%)")
print(f"    12-24 months: {((survival > 12) & (survival <= 24)).sum():3d} ({((survival > 12) & (survival <= 24)).sum()/len(survival)*100:.1f}%)")
print(f"    24-36 months: {((survival > 24) & (survival <= 36)).sum():3d} ({((survival > 24) & (survival <= 36)).sum()/len(survival)*100:.1f}%)")
print(f"    36-60 months: {((survival > 36) & (survival <= 60)).sum():3d} ({((survival > 36) & (survival <= 60)).sum()/len(survival)*100:.1f}%)")
print(f"    >60 months:   {(survival > 60).sum():3d} ({(survival > 60).sum()/len(survival)*100:.1f}%)")

# 2. SURVIVAL BY STAGE
print("\n\n2. SURVIVAL BY STAGE:")
print("-"*70)

stage_survival = {}
for stage in sorted(df['Stage_Numeric'].unique()):
    stage_data = df[df['Stage_Numeric'] == stage]['Overall Survival (Months)']
    stage_survival[stage] = stage_data
    print(f"  Stage {int(stage)}: {stage_data.mean():.1f} ± {stage_data.std():.1f} months (n={len(stage_data)})")

# Check if stage predicts survival
stage_means = [stage_survival[s].mean() for s in sorted(stage_survival.keys())]
stage_range = max(stage_means) - min(stage_means)
print(f"\n  Range across stages: {stage_range:.1f} months")
print(f"  Stage I vs Stage IV difference: {stage_survival[1.0].mean() - stage_survival[4.0].mean():.1f} months")

if stage_range < 15:
    print("  ⚠️  PROBLEM: Stage doesn't strongly predict survival!")
    print("     (Less than 15 months difference)")

# 3. FEATURE CORRELATION WITH SURVIVAL
print("\n\n3. FEATURE CORRELATION WITH SURVIVAL:")
print("-"*70)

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

# Calculate correlations
correlations = []
for col in X.columns:
    corr = np.corrcoef(X[col], y)[0, 1]
    if not np.isnan(corr):
        correlations.append((col, abs(corr)))

correlations.sort(key=lambda x: x[1], reverse=True)

print("  Top 10 features correlated with survival:")
for feat, corr in correlations[:10]:
    print(f"    {feat:45s} {corr:.3f}")

max_corr = correlations[0][1] if correlations else 0
if max_corr < 0.3:
    print(f"\n  ⚠️  PROBLEM: Strongest correlation is only {max_corr:.3f}")
    print("     Features have weak relationship with survival!")

# 4. BASELINE COMPARISON
print("\n\n4. BASELINE PERFORMANCE:")
print("-"*70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Baseline 1: Always predict mean
mean_pred = np.full(len(y_test), y_train.mean())
baseline_mse = mean_squared_error(y_test, mean_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae = mean_absolute_error(y_test, mean_pred)

print(f"  Baseline (always predict mean = {y_train.mean():.1f} months):")
print(f"    RMSE: {baseline_rmse:.2f} months")
print(f"    MAE:  {baseline_mae:.2f} months")
print(f"    R²:   0.00 (by definition)")

# Baseline 2: Predict by stage
stage_means_dict = {s: stage_survival[s].mean() for s in stage_survival.keys()}
stage_pred = df_enhanced.loc[y_test.index, 'Stage_Numeric'].map(stage_means_dict)
stage_mse = mean_squared_error(y_test, stage_pred)
stage_rmse = np.sqrt(stage_mse)
stage_mae = mean_absolute_error(y_test, stage_pred)
stage_r2 = r2_score(y_test, stage_pred)

print(f"\n  Stage-based prediction:")
print(f"    RMSE: {stage_rmse:.2f} months")
print(f"    MAE:  {stage_mae:.2f} months")
print(f"    R²:   {stage_r2:.4f}")

print(f"\n  Your GBM model (from training):")
print(f"    RMSE: 33.06 months")
print(f"    MAE:  19.59 months")
print(f"    R²:   -0.156")

print(f"\n  Comparison:")
print(f"    GBM vs Baseline RMSE: {33.06:.2f} vs {baseline_rmse:.2f} (WORSE!)")
print(f"    GBM vs Stage RMSE:    {33.06:.2f} vs {stage_rmse:.2f}")

if 33.06 > baseline_rmse:
    print("  ❌ Your model is WORSE than just predicting the mean!")

# 5. MISSING CRITICAL FACTORS
print("\n\n5. MISSING CRITICAL FACTORS:")
print("-"*70)

missing_factors = [
    "Treatment type (surgery, chemo, radiation, immunotherapy)",
    "Treatment response (complete/partial response, stable, progression)",
    "Comorbidities (heart disease, diabetes, COPD)",
    "Performance status (ECOG, Karnofsky score)",
    "Histological subtype (adenocarcinoma, squamous, etc.)",
    "Molecular subtypes (EGFR+, ALK+, PD-L1 status)",
    "Time to treatment initiation",
    "Treatment completion rate",
    "Post-treatment complications"
]

print("  Factors that STRONGLY affect survival but you DON'T have:")
for i, factor in enumerate(missing_factors, 1):
    print(f"    {i}. {factor}")

# 6. CENSORED DATA PROBLEM
print("\n\n6. CENSORED DATA PROBLEM:")
print("-"*70)

# Check survival status
if 'Overall Survival Status' in df.columns:
    status_counts = df['Overall Survival Status'].value_counts()
    print("  Survival status:")
    for status, count in status_counts.items():
        print(f"    {status}: {count} ({count/len(df)*100:.1f}%)")
    
    alive = df[df['Overall Survival Status'].astype(str).str.contains('LIVING', na=False)]
    if len(alive) > 0:
        print(f"\n  ⚠️  CENSORED DATA PROBLEM:")
        print(f"     {len(alive)} patients ({len(alive)/len(df)*100:.1f}%) are still alive")
        print(f"     Their survival time is UNDERESTIMATED (they'll live longer)")
        print(f"     Standard regression CANNOT handle censored data!")
        print(f"     You need Cox Proportional Hazards or survival analysis!")

# 7. ROOT CAUSE SUMMARY
print("\n\n" + "="*70)
print("ROOT CAUSE SUMMARY - WHY REGRESSION FAILS")
print("="*70)

problems = []

if cv > 0.5:
    problems.append(f"❌ EXTREME VARIABILITY (CV={cv:.2f}) - survival ranges 0-238 months")

if stage_range < 15:
    problems.append(f"❌ STAGE DOESN'T PREDICT SURVIVAL (only {stage_range:.1f} month difference)")

if max_corr < 0.3:
    problems.append(f"❌ WEAK FEATURES (max correlation = {max_corr:.3f})")

if 33.06 > baseline_rmse:
    problems.append("❌ MODEL WORSE THAN BASELINE (negative R²)")

problems.append("❌ MISSING CRITICAL FACTORS (treatment, response, comorbidities)")

if len(alive) > 0:
    problems.append(f"❌ CENSORED DATA ({len(alive)/len(df)*100:.1f}% still alive) - wrong method!")

print("\n🚨 IDENTIFIED PROBLEMS:")
for i, prob in enumerate(problems, 1):
    print(f"  {i}. {prob}")

print("\n💡 PRIMARY ROOT CAUSE:")
print("  Survival depends on TREATMENT and RESPONSE, not just diagnosis features!")
print("  You're trying to predict survival from features measured BEFORE treatment.")
print("  This is like predicting exam scores without knowing if students studied!")

print("\n🔧 SOLUTIONS:")
print("  1. Use survival CATEGORIES instead of exact months")
print("     (Short <12mo, Medium 12-36mo, Long >36mo)")
print("  2. Use Cox Proportional Hazards for censored data")
print("  3. Just use stage-based lookup (simpler and more honest)")
print("  4. Remove survival prediction from MVP (focus on staging)")

print("\n" + "="*70)
