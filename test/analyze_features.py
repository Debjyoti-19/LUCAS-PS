"""Analyze current features and suggest improvements"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

# Create 3-class target
df['Stage_3class'] = df['Stage_Numeric'].map({1: 0, 2: 1, 3: 2, 4: 2})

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
    
    if 'EGFR_MUTATIONS' in df.columns and 'KRAS_MUTATIONS' in df.columns:
        df_enhanced['EGFR_KRAS_CoMut'] = df['EGFR_MUTATIONS'] * df['KRAS_MUTATIONS']
    
    if 'TP53_MUTATIONS' in df.columns and 'STK11_MUTATIONS' in df.columns:
        df_enhanced['TP53_STK11_CoMut'] = df['TP53_MUTATIONS'] * df['STK11_MUTATIONS']
    
    return df_enhanced

df_enhanced = create_engineered_features(df)

# Prepare features
exclude_cols = [
    'Patient ID', 'Stage_Numeric', 'Stage_Group', 'Stage_3class',
    'Overall Survival (Months)', 'Overall Survival Status',
    'Disease Free (Months)', 'Disease Free Status', 'Sex',
    'American Joint Committee on Cancer Tumor Stage Code',
    'American Joint Committee on Cancer Lymph Node Stage Code',
    'American Joint Committee on Cancer Metastasis Stage Code',
    'American Joint Committee on Cancer Tumor Stage Code_Encoded',
    'American Joint Committee on Cancer Lymph Node Stage Code_Encoded',
    'American Joint Committee on Cancer Metastasis Stage Code_Encoded'
]

feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
X = df_enhanced[feature_cols].copy()

# Convert to numeric
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0).replace([np.inf, -np.inf], 0)

y = df_enhanced['Stage_3class']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("="*70)
print("FEATURE ANALYSIS FOR LUCAS-PS")
print("="*70)

# Train RF to get feature importance
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)

# Feature importance
importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n📊 TOP 20 MOST IMPORTANT FEATURES:")
print("="*70)
for i, row in importance_df.head(20).iterrows():
    print(f"{row['Feature']:50s} {row['Importance']:.4f}")

print("\n\n🔍 FEATURE STATISTICS:")
print("="*70)
print(f"Total features: {len(feature_cols)}")
print(f"Features with >1% importance: {(importance_df['Importance'] > 0.01).sum()}")
print(f"Features with >5% importance: {(importance_df['Importance'] > 0.05).sum()}")

# Check for missing/weak features
print("\n\n⚠️  POTENTIALLY WEAK FEATURES (< 0.5% importance):")
print("="*70)
weak_features = importance_df[importance_df['Importance'] < 0.005]
for i, row in weak_features.iterrows():
    print(f"  - {row['Feature']}")

# Check data quality
print("\n\n📈 DATA QUALITY CHECK:")
print("="*70)
print(f"Missing values per feature:")
missing = X.isnull().sum()
if missing.sum() > 0:
    for col in missing[missing > 0].index:
        print(f"  {col}: {missing[col]} ({missing[col]/len(X)*100:.1f}%)")
else:
    print("  ✓ No missing values")

# Check variance
print(f"\nZero-variance features:")
zero_var = X.columns[X.var() == 0]
if len(zero_var) > 0:
    for col in zero_var:
        print(f"  - {col}")
else:
    print("  ✓ All features have variance")

# Correlation with target
print("\n\n🎯 CORRELATION WITH TARGET (Stage):")
print("="*70)
correlations = []
for col in X.columns:
    corr = np.corrcoef(X[col], y)[0, 1]
    if not np.isnan(corr):
        correlations.append((col, abs(corr)))

correlations.sort(key=lambda x: x[1], reverse=True)
print("Top 15 correlated features:")
for feat, corr in correlations[:15]:
    print(f"  {feat:50s} {corr:.4f}")

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE")
print("="*70)
