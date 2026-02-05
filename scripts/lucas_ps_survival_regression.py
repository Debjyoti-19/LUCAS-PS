"""
LUCAS-PS Survival Regression Model
===================================
Regression-based model for survival time prediction
Required for Patent Claim 2: "SVM and regression-based predictive models"

Author: LUCAS-PS Team
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = Path(r"E:\research\data")
PROCESSED_DATA_FILE = DATA_DIR / "lucas_ps_processed_data.csv"
MODEL_DIR = Path(r"E:\research\models")
RESULTS_DIR = Path(r"E:\research\results")

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# =============================================================================
# Feature Engineering (Same as SVM)
# =============================================================================
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features."""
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
# Regression Training
# =============================================================================
def train_survival_regression(X_train, y_train):
    """Train Gradient Boosting Regressor for survival prediction."""
    print("\n" + "="*60)
    print("TRAINING SURVIVAL REGRESSION MODEL")
    print("="*60)
    
    print(f"\nTarget statistics:")
    print(f"  Mean survival: {y_train.mean():.1f} months")
    print(f"  Median survival: {y_train.median():.1f} months")
    print(f"  Range: {y_train.min():.1f} - {y_train.max():.1f} months")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # Feature selection
    print("\nSelecting top 30 features...")
    selector = SelectKBest(f_regression, k=min(30, X_scaled.shape[1]))
    X_selected = selector.fit_transform(X_scaled, y_train)
    print(f"  - Features: {X_selected.shape[1]}")
    
    # Grid search for best hyperparameters
    print("\nGrid search for optimal parameters...")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5, 10],
        'subsample': [0.8, 1.0]
    }
    
    gbr = GradientBoostingRegressor(random_state=RANDOM_STATE)
    
    grid = GridSearchCV(
        gbr, param_grid, cv=5, scoring='neg_mean_squared_error',
        n_jobs=-1, verbose=1
    )
    grid.fit(X_selected, y_train)
    
    print(f"\n✅ Best params: {grid.best_params_}")
    print(f"✅ Best CV MSE: {-grid.best_score_:.2f}")
    
    # Cross-validation scores
    cv_scores = cross_val_score(
        grid.best_estimator_, X_selected, y_train,
        cv=5, scoring='neg_mean_squared_error'
    )
    rmse_cv = np.sqrt(-cv_scores.mean())
    print(f"📊 CV RMSE: {rmse_cv:.2f} months (+/- {np.sqrt(-cv_scores).std()*2:.2f})")
    
    return grid.best_estimator_, scaler, selector, grid.best_params_


# =============================================================================
# Evaluation
# =============================================================================
def evaluate_regression(model, scaler, selector, X_test, y_test):
    """Evaluate regression model."""
    print("\n" + "="*60)
    print("SURVIVAL REGRESSION EVALUATION")
    print("="*60)
    
    X_scaled = scaler.transform(X_test)
    X_selected = selector.transform(X_scaled)
    
    y_pred = model.predict(X_selected)
    
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📊 Test Performance:")
    print(f"  RMSE: {rmse:.2f} months")
    print(f"  MAE: {mae:.2f} months")
    print(f"  R²: {r2:.4f}")
    
    # Plot predictions vs actual
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, edgecolors='k')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Survival (months)', fontsize=12)
    plt.ylabel('Predicted Survival (months)', fontsize=12)
    plt.title(f'Survival Prediction (RMSE: {rmse:.1f} months, R²: {r2:.3f})', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'survival_regression.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Plot: {RESULTS_DIR / 'survival_regression.png'}")
    
    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'predictions': y_pred
    }


# =============================================================================
# Main
# =============================================================================
def train_survival_model():
    """Train survival regression model."""
    print("="*60)
    print("LUCAS-PS SURVIVAL REGRESSION MODEL")
    print("="*60)
    print("\n✅ Purpose: Predict overall survival time (months)")
    print("✅ Algorithm: Gradient Boosting Regressor")
    print("✅ Patent Compliance: Satisfies Claim 2 (regression model)")
    print("="*60)
    
    # Load data
    df = pd.read_csv(PROCESSED_DATA_FILE)
    X, feature_names = prepare_features(df)
    
    # Target: Overall Survival (Months)
    y = df['Overall Survival (Months)'].copy()
    
    # Remove patients with missing survival data
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]
    
    print(f"\n📊 Dataset: {len(X)} patients with survival data")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    
    print(f"📊 Training: {len(X_train)}, Test: {len(X_test)}")
    
    # Train model
    model, scaler, selector, params = train_survival_regression(X_train, y_train)
    
    # Evaluate
    results = evaluate_regression(model, scaler, selector, X_test, y_test)
    
    # Save model
    model_path = MODEL_DIR / 'lucas_ps_survival_regression.pkl'
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'selector': selector,
        'params': params,
        'feature_names': feature_names
    }, model_path)
    print(f"\n💾 Model saved: {model_path}")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    print(f"\n🎯 Test RMSE: {results['rmse']:.2f} months")
    print(f"📊 Test MAE: {results['mae']:.2f} months")
    print(f"📈 Test R²: {results['r2']:.4f}")
    
    if results['mae'] < 20:
        print("\n🎉 SUCCESS! Achieved clinically useful prediction accuracy!")
        print("  ✅ Average error < 20 months")
        print("  ✅ Patent Claim 2 satisfied (SVM + Regression)")
    
    return model, results


if __name__ == "__main__":
    model, results = train_survival_model()
