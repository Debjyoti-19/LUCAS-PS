"""Check actual model accuracy with proper feature engineering"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load data
df = pd.read_csv('data/lucas_ps_processed_data.csv')

# Create 3-class target (combine Stage III+IV)
df['Stage_3class'] = df['Stage_Numeric'].map({1: 0, 2: 1, 3: 2, 4: 2})

# Feature engineering (matching training)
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

# Convert to numeric and fill NaN
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
X = X.fillna(0).replace([np.inf, -np.inf], 0)

y = df_enhanced['Stage_3class']

# Split (same as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load model
model_data = joblib.load('models/lucas_ps_3class_clinical.pkl')

# Predict
X_test_scaled = model_data['scaler'].transform(X_test)
X_test_sel = model_data['selector'].transform(X_test_scaled)
y_pred = model_data['model'].predict(X_test_sel)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print("="*60)
print("LUCAS-PS 3-CLASS MODEL ACCURACY CHECK")
print("="*60)
print(f"\n🎯 Overall Accuracy: {accuracy*100:.2f}%")
print(f"\nTest set: {len(X_test)} patients")
print(f"Training set: {len(X_train)} patients")

print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_test, y_pred, 
                          target_names=['Early (Stage I)', 
                                       'Intermediate (Stage II)', 
                                       'Advanced (Stage III+IV)']))

print("\n" + "="*60)
print("CONFUSION MATRIX")
print("="*60)
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nInterpretation:")
print(f"  Early (I):        {cm[0,0]}/{cm[0].sum()} correct ({cm[0,0]/cm[0].sum()*100:.1f}%)")
print(f"  Intermediate (II): {cm[1,1]}/{cm[1].sum()} correct ({cm[1,1]/cm[1].sum()*100:.1f}%)")
print(f"  Advanced (III+IV): {cm[2,2]}/{cm[2].sum()} correct ({cm[2,2]/cm[2].sum()*100:.1f}%)")

print("\n" + "="*60)
if accuracy >= 0.75:
    print("✅ CLINICALLY ACCEPTABLE (≥75%)")
elif accuracy >= 0.70:
    print("⚠️  MARGINAL - Needs improvement")
else:
    print("❌ BELOW CLINICAL THRESHOLD")
print("="*60)
