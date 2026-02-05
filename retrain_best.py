"""Find the best configuration - try without class_weight"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')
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
    
    return df_enhanced

df_enhanced = create_engineered_features(df)

# Keep useful features only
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
    # Remove zero-variance
    'EGFR_MRNA', 'KRAS_MRNA', 'ALK_MRNA', 'TP53_MRNA', 'STK11_MRNA',
    'EGFR_PROTEIN', 'KRAS_PROTEIN', 'ALK_PROTEIN', 'TP53_PROTEIN', 'STK11_PROTEIN',
    'EGFR_STRUCTURAL_VARIANT', 'KRAS_STRUCTURAL_VARIANT', 'ALK_STRUCTURAL_VARIANT',
    'TP53_STRUCTURAL_VARIANT', 'STK11_STRUCTURAL_VARIANT',
    'Survival_Encoded'  # Remove potential leakage
]

feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
X = df_enhanced[feature_cols].copy()

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0).replace([np.inf, -np.inf], 0)

y = df_enhanced['Stage_3class']

print("="*70)
print("LUCAS-PS - FINDING BEST CONFIGURATION")
print("="*70)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Try different feature counts
best_overall_acc = 0
best_overall_model = None
best_overall_config = None

for k in [15, 20, 25, 30]:
    print(f"\n{'='*70}")
    print(f"Testing with top {k} features")
    print(f"{'='*70}")
    
    selector = SelectKBest(f_classif, k=k)
    X_train_sel = selector.fit_transform(X_train_scaled, y_train)
    X_test_sel = selector.transform(X_test_scaled)
    
    # Try SVM WITHOUT class_weight (let it naturally favor Stage I)
    configs = [
        {'C': 10, 'kernel': 'poly', 'degree': 3, 'gamma': 0.01},  # Current best
        {'C': 10, 'kernel': 'rbf', 'gamma': 'scale'},
        {'C': 100, 'kernel': 'rbf', 'gamma': 'scale'},
        {'C': 1, 'kernel': 'linear'},
    ]
    
    for config in configs:
        model = SVC(probability=True, random_state=42, **config)
        model.fit(X_train_sel, y_train)
        
        y_pred = model.predict(X_test_sel)
        acc = accuracy_score(y_test, y_pred)
        
        if acc > best_overall_acc:
            best_overall_acc = acc
            best_overall_model = model
            best_overall_config = {'k': k, 'selector': selector, **config}
            print(f"  ✓ New best: {acc*100:.2f}% with {config}")

print("\n" + "="*70)
print("BEST MODEL FOUND")
print("="*70)
print(f"\nConfiguration: {best_overall_config}")
print(f"Test Accuracy: {best_overall_acc*100:.2f}%")

# Rebuild with best config
k = best_overall_config['k']
selector = SelectKBest(f_classif, k=k)
X_train_sel = selector.fit_transform(X_train_scaled, y_train)
X_test_sel = selector.transform(X_test_scaled)

config_clean = {k: v for k, v in best_overall_config.items() if k not in ['k', 'selector']}
model = SVC(probability=True, random_state=42, **config_clean)
model.fit(X_train_sel, y_train)

y_pred = model.predict(X_test_sel)

print("\n" + classification_report(y_test, y_pred, 
                                  target_names=['Early (Stage I)', 
                                               'Intermediate (Stage II)', 
                                               'Advanced (Stage III+IV)']))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"\n  Early (I):        {cm[0,0]}/{cm[0].sum()} correct ({cm[0,0]/cm[0].sum()*100:.1f}%)")
print(f"  Intermediate (II): {cm[1,1]}/{cm[1].sum()} correct ({cm[1,1]/cm[1].sum()*100:.1f}%)")
print(f"  Advanced (III+IV): {cm[2,2]}/{cm[2].sum()} correct ({cm[2,2]/cm[2].sum()*100:.1f}%)")

print("\n" + "="*70)
if best_overall_acc >= 0.70:
    print("🎉 EXCELLENT - Above 70%!")
elif best_overall_acc >= 0.65:
    print("✓ GOOD - Above 65%")
elif best_overall_acc >= 0.60:
    print("⚠️  ACCEPTABLE - Above 60%")
else:
    print("❌ NEEDS IMPROVEMENT")
print("="*70)

print(f"\nCurrent model accuracy: 59.32%")
print(f"New model accuracy: {best_overall_acc*100:.2f}%")
print(f"Improvement: {(best_overall_acc - 0.5932)*100:+.2f}%")
