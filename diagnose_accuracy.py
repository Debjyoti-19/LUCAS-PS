"""Deep dive into why accuracy is low"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')
df['Stage_3class'] = df['Stage_Numeric'].map({1: 0, 2: 1, 3: 2, 4: 2})

print("="*70)
print("DIAGNOSING LOW ACCURACY - ROOT CAUSE ANALYSIS")
print("="*70)

# 1. CLASS IMBALANCE CHECK
print("\n1. CLASS IMBALANCE:")
print("-"*70)
class_dist = df['Stage_3class'].value_counts().sort_index()
for cls, count in class_dist.items():
    pct = count/len(df)*100
    print(f"  Class {cls}: {count:3d} samples ({pct:5.1f}%)")

imbalance_ratio = class_dist.max() / class_dist.min()
print(f"\n  Imbalance ratio: {imbalance_ratio:.1f}:1")
if imbalance_ratio > 3:
    print("  ⚠️  SEVERE IMBALANCE - Model will bias toward majority class!")

# 2. FEATURE OVERLAP CHECK
print("\n2. FEATURE SEPARABILITY:")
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

# Check key features by class
key_features = ['Diagnosis Age', 'Longest Dimension', 'Mutation Count', 
                'Fraction Genome Altered', 'Total_Gene_Mutations']

for feat in key_features:
    if feat in df_enhanced.columns:
        print(f"\n  {feat}:")
        for cls in sorted(df_enhanced['Stage_3class'].unique()):
            vals = df_enhanced[df_enhanced['Stage_3class'] == cls][feat]
            print(f"    Class {cls}: {vals.mean():.2f} ± {vals.std():.2f}")

# 3. FEATURE QUALITY CHECK
print("\n\n3. FEATURE QUALITY:")
print("-"*70)

exclude_cols = [
    'Patient ID', 'Stage_Numeric', 'Stage_Group', 'Stage_3class',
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

y = df_enhanced['Stage_3class']

# Check discriminative power
from sklearn.feature_selection import f_classif
f_scores, p_values = f_classif(X, y)

discriminative_features = sum(p_values < 0.05)
print(f"  Features with p < 0.05: {discriminative_features}/{len(feature_cols)}")
print(f"  Percentage: {discriminative_features/len(feature_cols)*100:.1f}%")

if discriminative_features < len(feature_cols) * 0.3:
    print("  ⚠️  PROBLEM: Most features don't discriminate between classes!")

# 4. DATA LEAKAGE CHECK
print("\n\n4. DATA LEAKAGE CHECK:")
print("-"*70)

# Check if any features are too correlated with target
high_corr_features = []
for col in X.columns:
    corr = abs(np.corrcoef(X[col], y)[0, 1])
    if not np.isnan(corr) and corr > 0.5:
        high_corr_features.append((col, corr))

if high_corr_features:
    print("  ⚠️  Features with suspiciously high correlation (>0.5):")
    for feat, corr in sorted(high_corr_features, key=lambda x: x[1], reverse=True):
        print(f"    {feat}: {corr:.3f}")
else:
    print("  ✓ No obvious data leakage")

# 5. SAMPLE SIZE CHECK
print("\n\n5. SAMPLE SIZE ADEQUACY:")
print("-"*70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Total samples: {len(X)}")
print(f"  Features: {len(feature_cols)}")
print(f"  Samples per feature: {len(X)/len(feature_cols):.1f}")

if len(X)/len(feature_cols) < 10:
    print("  ⚠️  PROBLEM: Too many features for sample size!")
    print("     Rule of thumb: Need 10+ samples per feature")

print("\n  Training set by class:")
for cls in sorted(y_train.unique()):
    count = (y_train == cls).sum()
    print(f"    Class {cls}: {count} samples")
    if count < 50:
        print(f"      ⚠️  WARNING: Class {cls} has too few training samples!")

# 6. MODEL COMPLEXITY CHECK
print("\n\n6. MODEL COMPLEXITY:")
print("-"*70)

# Try simple baseline
from sklearn.dummy import DummyClassifier
dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
dummy_acc = dummy.score(X_test, y_test)

print(f"  Baseline (always predict majority): {dummy_acc*100:.2f}%")
print(f"  Your model: 59.32%")
print(f"  Improvement over baseline: {(0.5932 - dummy_acc)*100:.2f}%")

if 0.5932 - dummy_acc < 0.1:
    print("  ⚠️  PROBLEM: Model barely better than baseline!")

# 7. FEATURE OVERLAP VISUALIZATION
print("\n\n7. CLASS OVERLAP ANALYSIS:")
print("-"*70)

# Use top 2 features for visualization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
selector = SelectKBest(f_classif, k=2)
X_top2 = selector.fit_transform(X_scaled, y)

# Calculate overlap
from scipy.spatial.distance import cdist

class_centers = []
for cls in sorted(y.unique()):
    class_data = X_top2[y == cls]
    center = class_data.mean(axis=0)
    class_centers.append(center)

distances = cdist(class_centers, class_centers)
print("\n  Distance between class centers (in feature space):")
print("  ", "Class 0", "Class 1", "Class 2")
for i, row in enumerate(distances):
    print(f"  Class {i}:", " ".join([f"{d:7.2f}" for d in row]))

min_distance = np.min(distances[distances > 0])
print(f"\n  Minimum inter-class distance: {min_distance:.2f}")
if min_distance < 1.0:
    print("  ⚠️  SEVERE OVERLAP: Classes are too close in feature space!")

# 8. ROOT CAUSE SUMMARY
print("\n\n" + "="*70)
print("ROOT CAUSE SUMMARY")
print("="*70)

problems = []

if imbalance_ratio > 3:
    problems.append("❌ SEVERE CLASS IMBALANCE (6:1 ratio)")

if discriminative_features < len(feature_cols) * 0.3:
    problems.append("❌ WEAK FEATURES (most don't discriminate)")

if len(X)/len(feature_cols) < 10:
    problems.append("❌ TOO MANY FEATURES for sample size")

if min_distance < 1.0:
    problems.append("❌ SEVERE CLASS OVERLAP in feature space")

if (y_train == 1).sum() < 50 or (y_train == 2).sum() < 50:
    problems.append("❌ INSUFFICIENT SAMPLES for minority classes")

if problems:
    print("\n🚨 IDENTIFIED PROBLEMS:")
    for i, prob in enumerate(problems, 1):
        print(f"  {i}. {prob}")
    
    print("\n💡 PRIMARY ROOT CAUSE:")
    print("  Your features CANNOT separate Stage II and Stage III+IV")
    print("  from Stage I. They overlap too much in feature space.")
    print("\n  This is why the model just predicts 'Stage I' for everything!")
else:
    print("\n✓ No obvious problems found")

print("\n" + "="*70)
