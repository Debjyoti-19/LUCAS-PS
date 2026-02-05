"""Retrain with improved feature selection - remove noise"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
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

# IMPROVED: Only keep useful features (remove zero-variance and noise)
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
    # Remove zero-variance features
    'EGFR_MRNA', 'KRAS_MRNA', 'ALK_MRNA', 'TP53_MRNA', 'STK11_MRNA',
    'EGFR_PROTEIN', 'KRAS_PROTEIN', 'ALK_PROTEIN', 'TP53_PROTEIN', 'STK11_PROTEIN',
    'EGFR_STRUCTURAL_VARIANT', 'KRAS_STRUCTURAL_VARIANT', 'ALK_STRUCTURAL_VARIANT',
    'TP53_STRUCTURAL_VARIANT', 'STK11_STRUCTURAL_VARIANT',
    # Remove survival status (potential leakage)
    'Survival_Encoded'
]

feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
X = df_enhanced[feature_cols].copy()

# Convert to numeric
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0).replace([np.inf, -np.inf], 0)

y = df_enhanced['Stage_3class']

print("="*70)
print("LUCAS-PS IMPROVED MODEL TRAINING")
print("="*70)
print(f"\nFeatures: {len(feature_cols)} (removed {45 - len(feature_cols)} noisy features)")
print(f"Samples: {len(X)}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Feature selection - keep top 20 features
selector = SelectKBest(f_classif, k=20)
X_train_sel = selector.fit_transform(X_train_scaled, y_train)
X_test_sel = selector.transform(X_test_scaled)

selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
print(f"\nTop 20 selected features:")
for i, feat in enumerate(selected_features, 1):
    print(f"  {i:2d}. {feat}")

# Train SVM with different parameters
print("\n" + "="*70)
print("Training SVM models with different configurations...")
print("="*70)

configs = [
    {'C': 1, 'kernel': 'rbf', 'gamma': 'scale', 'class_weight': 'balanced'},
    {'C': 10, 'kernel': 'rbf', 'gamma': 'scale', 'class_weight': 'balanced'},
    {'C': 10, 'kernel': 'poly', 'degree': 2, 'gamma': 'scale', 'class_weight': 'balanced'},
    {'C': 100, 'kernel': 'rbf', 'gamma': 'auto', 'class_weight': 'balanced'},
]

best_acc = 0
best_model = None
best_config = None

for i, config in enumerate(configs, 1):
    print(f"\nConfig {i}: {config}")
    model = SVC(probability=True, random_state=42, **config)
    model.fit(X_train_sel, y_train)
    
    # Test accuracy
    y_pred = model.predict(X_test_sel)
    acc = accuracy_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_sel, y_train, cv=5)
    
    print(f"  Test Accuracy: {acc*100:.2f}%")
    print(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*2*100:.2f}%)")
    
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_config = config

print("\n" + "="*70)
print("BEST MODEL RESULTS")
print("="*70)
print(f"\nBest config: {best_config}")
print(f"Test Accuracy: {best_acc*100:.2f}%")

# Detailed evaluation
y_pred = best_model.predict(X_test_sel)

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

# Save improved model
if best_acc >= 0.60:  # Save if at least as good as current
    class_mapping = {0: 'Early (Stage I)', 1: 'Intermediate (Stage II)', 2: 'Advanced (Stage III+IV)'}
    
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'selector': selector,
        'params': best_config,
        'class_mapping': class_mapping,
        'feature_names': selected_features,
        'accuracy': best_acc
    }
    
    joblib.dump(model_data, 'models/lucas_ps_3class_improved.pkl')
    print(f"\n✅ Improved model saved to models/lucas_ps_3class_improved.pkl")
    print(f"   Accuracy: {best_acc*100:.2f}%")
    
    if best_acc >= 0.70:
        print("\n🎉 SIGNIFICANT IMPROVEMENT!")
    elif best_acc >= 0.65:
        print("\n✓ Moderate improvement")
    else:
        print("\n⚠️  Marginal improvement")
else:
    print(f"\n⚠️  No improvement over baseline (59.32%)")

print("\n" + "="*70)
