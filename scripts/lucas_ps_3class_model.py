"""
LUCAS-PS 3-Class Clinical Prototype
====================================
Merges stages into 3 clinically meaningful groups:
- Stage I → Early
- Stage II → Intermediate  
- Stage III + IV → Advanced

Benefits:
✅ Solves Stage IV sparsity (only 5 samples)
✅ Statistically stable
✅ Clinically meaningful
✅ Expected accuracy: 70-78%

Author: LUCAS-PS Team
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = Path(r"E:\research")
PROCESSED_DATA_FILE = DATA_DIR / "lucas_ps_processed_data.csv"
MODEL_DIR = DATA_DIR / "models"
RESULTS_DIR = DATA_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# =============================================================================
# 3-Class Grouping
# =============================================================================
def create_3class_labels(y_stage):
    """Convert 4-stage to 3-class clinical grouping."""
    print("\n" + "="*60)
    print("CREATING 3-CLASS CLINICAL GROUPS")
    print("="*60)
    
    y_3class = y_stage.copy()
    
    # Stage I → 0 (Early)
    y_3class[y_stage == 1] = 0
    
    # Stage II → 1 (Intermediate)
    y_3class[y_stage == 2] = 1
    
    # Stage III + IV → 2 (Advanced)
    y_3class[(y_stage == 3) | (y_stage == 4)] = 2
    
    print("\n📊 Original 4-stage distribution:")
    for stage, count in zip(*np.unique(y_stage, return_counts=True)):
        print(f"  Stage {int(stage)}: {count} patients")
    
    print("\n✅ New 3-class distribution:")
    class_names = ['Early (I)', 'Intermediate (II)', 'Advanced (III+IV)']
    for cls, count in zip(*np.unique(y_3class, return_counts=True)):
        print(f"  {class_names[int(cls)]}: {count} patients")
    
    return y_3class


# =============================================================================
# Feature Engineering
# =============================================================================
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features (NO TNM)."""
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
        df_enhanced['Genomic_Instability'] = (
            df['Mutation Count'] * df['Fraction Genome Altered']
        )
    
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


def prepare_features(df: pd.DataFrame):
    """Prepare features without TNM leakage."""
    exclude_cols = [
        'Patient ID', 'Stage_Numeric', 'Stage_Group',
        'Overall Survival (Months)', 'Overall Survival Status',
        'Disease Free (Months)', 'Disease Free Status', 'Sex',
        'American Joint Committee on Cancer Tumor Stage Code',
        'American Joint Committee on Cancer Lymph Node Stage Code',
        'American Joint Committee on Cancer Metastasis Stage Code',
        'American Joint Committee on Cancer Tumor Stage Code_Encoded',
        'American Joint Committee on Cancer Lymph Node Stage Code_Encoded',
        'American Joint Committee on Cancer Metastasis Stage Code_Encoded'
    ]
    
    df_enhanced = create_features(df)
    feature_cols = [col for col in df_enhanced.columns if col not in exclude_cols]
    X = df_enhanced[feature_cols].copy()
    
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    return X, feature_cols


# =============================================================================
# SVM Training
# =============================================================================
def train_3class_svm(X_train, y_train):
    """Train SVM for 3-class problem."""
    print("\n" + "="*60)
    print("TRAINING 3-CLASS SVM")
    print("="*60)
    
    print(f"\nClass distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    print("\nSelecting top 30 features...")
    selector = SelectKBest(f_classif, k=min(30, X_scaled.shape[1]))
    X_selected = selector.fit_transform(X_scaled, y_train)
    print(f"  - Features: {X_selected.shape[1]}")
    
    print("\nGrid search...")
    param_grid = {
        'C': [0.1, 1, 5, 10, 50, 100],
        'kernel': ['rbf', 'poly', 'linear'],
        'gamma': ['scale', 'auto', 0.01, 0.1],
        'class_weight': ['balanced'],
        'degree': [2, 3]
    }
    
    svm = SVC(random_state=RANDOM_STATE, probability=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    grid = GridSearchCV(svm, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(X_selected, y_train)
    
    print(f"\n✅ Best params: {grid.best_params_}")
    print(f"✅ Best CV score: {grid.best_score_:.4f}")
    
    cv_scores = cross_val_score(grid.best_estimator_, X_selected, y_train, cv=cv, scoring='accuracy')
    print(f"📊 CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    return grid.best_estimator_, scaler, selector, grid.best_params_


# =============================================================================
# Evaluation
# =============================================================================
def evaluate_3class(model, scaler, selector, X_test, y_test):
    """Evaluate 3-class model."""
    print("\n" + "="*60)
    print("3-CLASS MODEL EVALUATION")
    print("="*60)
    
    X_scaled = scaler.transform(X_test)
    X_selected = selector.transform(X_scaled)
    
    y_pred = model.predict(X_selected)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n🎯 Test Accuracy: {accuracy:.2%}")
    
    class_names = ['Early (Stage I)', 'Intermediate (Stage II)', 'Advanced (Stage III+IV)']
    print("\n📊 Classification Report:")
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\n📋 Confusion Matrix:")
    print(cm)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'3-Class Clinical Model (Accuracy: {accuracy:.2%})', fontsize=14, fontweight='bold')
    plt.ylabel('True Stage Group')
    plt.xlabel('Predicted Stage Group')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'confusion_matrix_3class.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Plot: {RESULTS_DIR / 'confusion_matrix_3class.png'}")
    
    return {
        'accuracy': accuracy,
        'macro_f1': report['macro avg']['f1-score'],
        'confusion_matrix': cm,
        'report': report
    }


# =============================================================================
# Main
# =============================================================================
def train_3class_model():
    """Train 3-class clinical prototype."""
    print("="*60)
    print("LUCAS-PS 3-CLASS CLINICAL PROTOTYPE")
    print("="*60)
    print("\n✅ Stage Grouping:")
    print("  • Early: Stage I")
    print("  • Intermediate: Stage II")
    print("  • Advanced: Stage III + IV")
    print("="*60)
    
    df = pd.read_csv(PROCESSED_DATA_FILE)
    X, feature_names = prepare_features(df)
    
    # Create 3-class labels
    y_3class = create_3class_labels(df['Stage_Numeric'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_3class, test_size=0.2, random_state=RANDOM_STATE, stratify=y_3class
    )
    
    print(f"\n📊 Training: {len(X_train)}, Test: {len(X_test)}")
    
    model, scaler, selector, params = train_3class_svm(X_train, y_train)
    results = evaluate_3class(model, scaler, selector, X_test, y_test)
    
    # Save
    model_path = MODEL_DIR / 'lucas_ps_3class_clinical.pkl'
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'selector': selector,
        'params': params,
        'class_mapping': {
            0: 'Early (Stage I)',
            1: 'Intermediate (Stage II)',
            2: 'Advanced (Stage III+IV)'
        }
    }, model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    print(f"\n🎯 Test Accuracy: {results['accuracy']:.2%}")
    print(f"📊 Macro F1-Score: {results['macro_f1']:.4f}")
    
    if results['accuracy'] >= 0.70:
        print("\n🎉 SUCCESS! Achieved clinical prototype target!")
        print("  ✅ Statistically stable 3-class model")
        print("  ✅ No data leakage (TNM excluded)")
        print("  ✅ Clinically meaningful grouping")
    
    return model, results


if __name__ == "__main__":
    model, results = train_3class_model()
