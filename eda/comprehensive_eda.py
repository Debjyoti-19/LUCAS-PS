"""Comprehensive EDA for LUCAS-PS Dataset"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

print("="*80)
print("LUCAS-PS COMPREHENSIVE EXPLORATORY DATA ANALYSIS")
print("="*80)

# ============================================================================
# 1. DATASET OVERVIEW
# ============================================================================
print("\n" + "="*80)
print("1. DATASET OVERVIEW")
print("="*80)

print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\n" + "-"*80)
print("Column Types:")
print("-"*80)
dtype_counts = df.dtypes.value_counts()
for dtype, count in dtype_counts.items():
    print(f"  {dtype}: {count} columns")

# ============================================================================
# 2. MISSING DATA ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("2. MISSING DATA ANALYSIS")
print("="*80)

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Missing_Percentage': missing_pct
}).sort_values('Missing_Count', ascending=False)

missing_cols = missing_df[missing_df['Missing_Count'] > 0]
if len(missing_cols) > 0:
    print(f"\nColumns with missing values: {len(missing_cols)}")
    print("\nTop 10 columns with most missing data:")
    print(missing_cols.head(10).to_string())
    
    total_missing = missing.sum()
    total_cells = df.shape[0] * df.shape[1]
    print(f"\nTotal missing values: {total_missing:,} ({total_missing/total_cells*100:.2f}% of all data)")
else:
    print("\n✓ No missing values in dataset!")

# ============================================================================
# 3. TARGET VARIABLE ANALYSIS (STAGE)
# ============================================================================
print("\n" + "="*80)
print("3. TARGET VARIABLE ANALYSIS - CANCER STAGE")
print("="*80)

if 'Stage_Numeric' in df.columns:
    print("\nStage Distribution:")
    print("-"*80)
    stage_counts = df['Stage_Numeric'].value_counts().sort_index()
    
    for stage, count in stage_counts.items():
        pct = count / len(df) * 100
        bar = '█' * int(pct / 2)
        print(f"  Stage {int(stage)}: {count:3d} ({pct:5.1f}%) {bar}")
    
    # Class imbalance
    max_class = stage_counts.max()
    min_class = stage_counts.min()
    imbalance_ratio = max_class / min_class
    print(f"\nClass Imbalance Ratio: {imbalance_ratio:.1f}:1")
    
    if imbalance_ratio > 3:
        print("  ⚠️  SEVERE IMBALANCE - May cause model bias!")
    elif imbalance_ratio > 2:
        print("  ⚠️  MODERATE IMBALANCE - Consider resampling")
    else:
        print("  ✓ Balanced classes")

# ============================================================================
# 4. SURVIVAL ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("4. SURVIVAL TIME ANALYSIS")
print("="*80)

if 'Overall Survival (Months)' in df.columns:
    survival = df['Overall Survival (Months)']
    
    print("\nSurvival Statistics:")
    print("-"*80)
    print(f"  Count:      {survival.count()}")
    print(f"  Mean:       {survival.mean():.2f} months ({survival.mean()/12:.1f} years)")
    print(f"  Median:     {survival.median():.2f} months ({survival.median()/12:.1f} years)")
    print(f"  Std Dev:    {survival.std():.2f} months")
    print(f"  Min:        {survival.min():.2f} months")
    print(f"  25th %ile:  {survival.quantile(0.25):.2f} months")
    print(f"  75th %ile:  {survival.quantile(0.75):.2f} months")
    print(f"  Max:        {survival.max():.2f} months ({survival.max()/12:.1f} years)")
    print(f"  Range:      {survival.max() - survival.min():.2f} months")
    
    # Survival by stage
    if 'Stage_Numeric' in df.columns:
        print("\nSurvival by Stage:")
        print("-"*80)
        for stage in sorted(df['Stage_Numeric'].unique()):
            stage_surv = df[df['Stage_Numeric'] == stage]['Overall Survival (Months)']
            print(f"  Stage {int(stage)}: {stage_surv.mean():5.1f} ± {stage_surv.std():5.1f} months "
                  f"(median: {stage_surv.median():.1f}, n={len(stage_surv)})")
    
    # Survival status
    if 'Overall Survival Status' in df.columns:
        print("\nSurvival Status:")
        print("-"*80)
        status_counts = df['Overall Survival Status'].value_counts()
        for status, count in status_counts.items():
            pct = count / len(df) * 100
            print(f"  {status}: {count} ({pct:.1f}%)")
        
        alive_pct = df['Overall Survival Status'].astype(str).str.contains('LIVING', na=False).sum() / len(df) * 100
        if alive_pct > 50:
            print(f"\n  ⚠️  {alive_pct:.1f}% censored data (still alive) - use survival analysis methods!")

# ============================================================================
# 5. DEMOGRAPHIC FEATURES
# ============================================================================
print("\n" + "="*80)
print("5. DEMOGRAPHIC FEATURES")
print("="*80)

# Age
if 'Diagnosis Age' in df.columns:
    age = df['Diagnosis Age']
    print("\nAge Distribution:")
    print("-"*80)
    print(f"  Mean:   {age.mean():.1f} years")
    print(f"  Median: {age.median():.1f} years")
    print(f"  Range:  {age.min():.0f} - {age.max():.0f} years")
    print(f"  Std:    {age.std():.1f} years")
    
    print("\n  Age Groups:")
    age_bins = [0, 50, 60, 70, 80, 100]
    age_labels = ['<50', '50-60', '60-70', '70-80', '80+']
    age_groups = pd.cut(age, bins=age_bins, labels=age_labels)
    for group, count in age_groups.value_counts().sort_index().items():
        pct = count / len(age) * 100
        print(f"    {group}: {count:3d} ({pct:5.1f}%)")

# Sex
if 'Sex' in df.columns:
    print("\nSex Distribution:")
    print("-"*80)
    sex_counts = df['Sex'].value_counts()
    for sex, count in sex_counts.items():
        pct = count / len(df) * 100
        print(f"  {sex}: {count} ({pct:.1f}%)")

# ============================================================================
# 6. CLINICAL FEATURES
# ============================================================================
print("\n" + "="*80)
print("6. CLINICAL FEATURES")
print("="*80)

# Tumor size
if 'Longest Dimension' in df.columns:
    tumor = df['Longest Dimension']
    print("\nTumor Size (Longest Dimension):")
    print("-"*80)
    print(f"  Mean:   {tumor.mean():.2f} cm")
    print(f"  Median: {tumor.median():.2f} cm")
    print(f"  Range:  {tumor.min():.2f} - {tumor.max():.2f} cm")
    print(f"  Std:    {tumor.std():.2f} cm")
    
    print("\n  Size Categories:")
    print(f"    ≤2 cm:  {(tumor <= 2).sum():3d} ({(tumor <= 2).sum()/len(tumor)*100:5.1f}%)")
    print(f"    2-5 cm: {((tumor > 2) & (tumor <= 5)).sum():3d} ({((tumor > 2) & (tumor <= 5)).sum()/len(tumor)*100:5.1f}%)")
    print(f"    >5 cm:  {(tumor > 5).sum():3d} ({(tumor > 5).sum()/len(tumor)*100:5.1f}%)")

# Smoking
if 'Person Cigarette Smoking History Pack Year Value' in df.columns:
    smoking = df['Person Cigarette Smoking History Pack Year Value']
    print("\nSmoking History (Pack-Years):")
    print("-"*80)
    print(f"  Mean:   {smoking.mean():.1f} pack-years")
    print(f"  Median: {smoking.median():.1f} pack-years")
    print(f"  Range:  {smoking.min():.1f} - {smoking.max():.1f} pack-years")
    
    print("\n  Smoking Categories:")
    print(f"    Never (<1):     {(smoking < 1).sum():3d} ({(smoking < 1).sum()/len(smoking)*100:5.1f}%)")
    print(f"    Light (1-20):   {((smoking >= 1) & (smoking < 20)).sum():3d} ({((smoking >= 1) & (smoking < 20)).sum()/len(smoking)*100:5.1f}%)")
    print(f"    Moderate (20-40): {((smoking >= 20) & (smoking < 40)).sum():3d} ({((smoking >= 20) & (smoking < 40)).sum()/len(smoking)*100:5.1f}%)")
    print(f"    Heavy (≥40):    {(smoking >= 40).sum():3d} ({(smoking >= 40).sum()/len(smoking)*100:5.1f}%)")

# ============================================================================
# 7. MOLECULAR FEATURES
# ============================================================================
print("\n" + "="*80)
print("7. MOLECULAR/GENOMIC FEATURES")
print("="*80)

# Mutation count
if 'Mutation Count' in df.columns:
    mut_count = df['Mutation Count']
    print("\nMutation Count:")
    print("-"*80)
    print(f"  Mean:   {mut_count.mean():.1f}")
    print(f"  Median: {mut_count.median():.1f}")
    print(f"  Range:  {mut_count.min():.0f} - {mut_count.max():.0f}")
    print(f"  Std:    {mut_count.std():.1f}")

# Fraction genome altered
if 'Fraction Genome Altered' in df.columns:
    fga = df['Fraction Genome Altered']
    print("\nFraction Genome Altered:")
    print("-"*80)
    print(f"  Mean:   {fga.mean():.3f}")
    print(f"  Median: {fga.median():.3f}")
    print(f"  Range:  {fga.min():.3f} - {fga.max():.3f}")
    print(f"  Std:    {fga.std():.3f}")

# Gene mutations
gene_mutations = [col for col in df.columns if '_MUTATIONS' in col]
if gene_mutations:
    print("\nGene Mutation Frequencies:")
    print("-"*80)
    for gene_col in sorted(gene_mutations):
        gene_name = gene_col.replace('_MUTATIONS', '')
        mut_rate = df[gene_col].sum() / len(df) * 100
        mut_count = df[gene_col].sum()
        print(f"  {gene_name:10s}: {mut_count:3.0f} patients ({mut_rate:5.1f}%)")

# Copy number alterations
gene_cnas = [col for col in df.columns if '_CNA' in col]
if gene_cnas:
    print("\nCopy Number Alteration Frequencies:")
    print("-"*80)
    for cna_col in sorted(gene_cnas):
        gene_name = cna_col.replace('_CNA', '')
        cna_rate = df[cna_col].sum() / len(df) * 100
        cna_count = df[cna_col].sum()
        print(f"  {gene_name:10s}: {cna_count:3.0f} patients ({cna_rate:5.1f}%)")

# ============================================================================
# 8. FEATURE CORRELATIONS
# ============================================================================
print("\n" + "="*80)
print("8. KEY FEATURE CORRELATIONS WITH STAGE")
print("="*80)

if 'Stage_Numeric' in df.columns:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = []
    
    for col in numeric_cols:
        if col != 'Stage_Numeric' and df[col].notna().sum() > 0:
            corr = df[col].corr(df['Stage_Numeric'])
            if not np.isnan(corr):
                correlations.append((col, corr))
    
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print("\nTop 15 Features Correlated with Stage:")
    print("-"*80)
    for i, (feat, corr) in enumerate(correlations[:15], 1):
        direction = "↑" if corr > 0 else "↓"
        strength = "Strong" if abs(corr) > 0.3 else "Moderate" if abs(corr) > 0.1 else "Weak"
        print(f"  {i:2d}. {feat:50s} {corr:7.3f} {direction} ({strength})")
    
    max_corr = abs(correlations[0][1]) if correlations else 0
    if max_corr < 0.3:
        print(f"\n  ⚠️  WARNING: Strongest correlation is only {max_corr:.3f}")
        print("     Features have weak predictive power for staging!")

# ============================================================================
# 9. DATA QUALITY ISSUES
# ============================================================================
print("\n" + "="*80)
print("9. DATA QUALITY ASSESSMENT")
print("="*80)

issues = []

# Check for duplicates
duplicates = df.duplicated().sum()
if duplicates > 0:
    issues.append(f"❌ {duplicates} duplicate rows found")
else:
    print("✓ No duplicate rows")

# Check for zero variance
numeric_cols = df.select_dtypes(include=[np.number]).columns
zero_var = [col for col in numeric_cols if df[col].var() == 0]
if zero_var:
    issues.append(f"❌ {len(zero_var)} features with zero variance")
    print(f"\n⚠️  {len(zero_var)} features with zero variance (useless):")
    for col in zero_var[:10]:
        print(f"    - {col}")
    if len(zero_var) > 10:
        print(f"    ... and {len(zero_var) - 10} more")
else:
    print("✓ All numeric features have variance")

# Check for outliers (using IQR method)
outlier_counts = {}
for col in numeric_cols:
    if df[col].notna().sum() > 0:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[col] < (Q1 - 3 * IQR)) | (df[col] > (Q3 + 3 * IQR))).sum()
        if outliers > 0:
            outlier_counts[col] = outliers

if outlier_counts:
    print(f"\n⚠️  Features with extreme outliers (>3 IQR):")
    for col, count in sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        pct = count / len(df) * 100
        print(f"    {col:50s}: {count:3d} ({pct:4.1f}%)")

# ============================================================================
# 10. SUMMARY & RECOMMENDATIONS
# ============================================================================
print("\n" + "="*80)
print("10. SUMMARY & RECOMMENDATIONS")
print("="*80)

print("\n📊 Dataset Summary:")
print("-"*80)
print(f"  Total Patients: {len(df)}")
print(f"  Total Features: {len(df.columns)}")
print(f"  Numeric Features: {len(df.select_dtypes(include=[np.number]).columns)}")
print(f"  Categorical Features: {len(df.select_dtypes(include=['object']).columns)}")

if 'Stage_Numeric' in df.columns:
    print(f"\n  Stage Distribution:")
    for stage, count in df['Stage_Numeric'].value_counts().sort_index().items():
        print(f"    Stage {int(stage)}: {count} patients")

print("\n🔍 Key Findings:")
print("-"*80)

findings = []

# Class imbalance
if 'Stage_Numeric' in df.columns:
    imbalance = df['Stage_Numeric'].value_counts().max() / df['Stage_Numeric'].value_counts().min()
    if imbalance > 3:
        findings.append(f"⚠️  Severe class imbalance ({imbalance:.1f}:1) - will bias model toward Stage I")

# Weak correlations
if max_corr < 0.3:
    findings.append(f"⚠️  Weak feature correlations (max {max_corr:.3f}) - limited predictive power")

# Zero variance features
if len(zero_var) > 0:
    findings.append(f"⚠️  {len(zero_var)} useless features (zero variance) - should be removed")

# Censored survival data
if 'Overall Survival Status' in df.columns:
    alive_pct = df['Overall Survival Status'].astype(str).str.contains('LIVING', na=False).sum() / len(df) * 100
    if alive_pct > 50:
        findings.append(f"⚠️  {alive_pct:.1f}% censored survival data - need survival analysis methods")

# Stage doesn't predict survival
if 'Stage_Numeric' in df.columns and 'Overall Survival (Months)' in df.columns:
    stage_surv_range = df.groupby('Stage_Numeric')['Overall Survival (Months)'].mean().max() - \
                       df.groupby('Stage_Numeric')['Overall Survival (Months)'].mean().min()
    if stage_surv_range < 15:
        findings.append(f"⚠️  Stage poorly predicts survival (only {stage_surv_range:.1f} month range)")

if findings:
    for finding in findings:
        print(f"  {finding}")
else:
    print("  ✓ No major issues found")

print("\n💡 Recommendations:")
print("-"*80)
print("  1. Remove zero-variance features to reduce noise")
print("  2. Consider binary classification (Early vs Advanced) due to class overlap")
print("  3. Use Cox Proportional Hazards for survival analysis (not regression)")
print("  4. Focus on early-stage detection (96% accuracy) as primary use case")
print("  5. Add TNM staging features if available for better staging accuracy")

print("\n" + "="*80)
print("EDA COMPLETE")
print("="*80)
