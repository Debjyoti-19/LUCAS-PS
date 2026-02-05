"""
LUCAS-PS Machine Learning Models
=================================
LUng CAncer Staging - Predictive System

This script implements the machine learning models for LUCAS-PS:
1. SVM Classifier: Predicts lung cancer stage (I, II, III, IV)
2. Regression Model: Predicts survival time and progression likelihood

Author: LUCAS-PS Team
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, roc_curve, precision_recall_curve
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = Path(r"E:\research")
PROCESSED_DATA_FILE = DATA_DIR / "lucas_ps_processed_data.csv"
MODEL_DIR = DATA_DIR / "models"
RESULTS_DIR = DATA_DIR / "results"

# Create directories
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Random seed for reproducibility
RANDOM_STATE = 42

# =============================================================================
# Data Loading and Preparation
# =============================================================================
def load_processed_data(filepath: Path) -> pd.DataFrame:
    """Load the preprocessed LUCAS-PS dataset."""
    print(f"Loading processed data from {filepath.name}...")
    df = pd.read_csv(filepath)
    print(f"  - Loaded {len(df)} records with {len(df.columns)} features")
    return df


def prepare_features_and_targets(df: pd.DataFrame):
    """
    Prepare feature matrix and target variables for ML models.
    
    Returns:
        X: Feature matrix
        y_stage: Stage labels (for classification)
        y_survival: Survival time (for regression)
        feature_names: List of feature names
    """
    print("\nPreparing features and targets...")
    
    # Identify feature columns (exclude target and ID columns)
    exclude_cols = [
        'Patient ID', 'Stage_Numeric', 'Stage_Group',
        'Overall Survival (Months)', 'Overall Survival Status',
        'Disease Free (Months)', 'Disease Free Status',
        'Sex', 'American Joint Committee on Cancer Tumor Stage Code',
        'American Joint Committee on Cancer Lymph Node Stage Code',
        'American Joint Committee on Cancer Metastasis Stage Code'
    ]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Create feature matrix
    X = df[feature_cols].copy()
    
    # Handle any remaining non-numeric columns
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Fill any NaN values - use 0 for safety (molecular features are binary)
    X = X.fillna(0)
    
    # Double-check: ensure no NaN values remain
    if X.isnull().sum().sum() > 0:
        print("  WARNING: NaN values detected, filling with column medians...")
        X = X.fillna(X.median()).fillna(0)
    
    # Verify no infinite values
    X = X.replace([np.inf, -np.inf], 0)
    
    # Target variables
    y_stage = df['Stage_Numeric'].copy()
    y_survival = df['Overall Survival (Months)'].copy().fillna(df['Overall Survival (Months)'].median())

    
    print(f"  - Features: {len(feature_cols)}")
    print(f"  - Samples: {len(X)}")
    print(f"\nFeature columns:")
    for i, col in enumerate(feature_cols, 1):
        print(f"    {i:2}. {col}")
    
    return X, y_stage, y_survival, feature_cols


# =============================================================================
# SVM Stage Classification Model
# =============================================================================
class StageClassifier:
    """SVM-based lung cancer stage classifier."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self.best_params = None
        
    def train(self, X_train, y_train, optimize=True):
        """Train the SVM classifier."""
        print("\n" + "="*60)
        print("Training SVM Stage Classifier")
        print("="*60)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if optimize:
            print("\nPerforming hyperparameter optimization...")
            
            # Grid search for best parameters
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
            
            grid_search = GridSearchCV(
                SVC(random_state=self.random_state, probability=True),
                param_grid,
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            
            print(f"\nBest parameters: {self.best_params}")
            print(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            # Use default SVM
            self.model = SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                random_state=self.random_state,
                probability=True
            )
            self.model.fit(X_train_scaled, y_train)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        print(f"\nCross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
    def predict(self, X):
        """Predict stage for new samples."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict stage probabilities."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def save(self, filepath):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'best_params': self.best_params
        }, filepath)
        print(f"\nModel saved to {filepath}")


# =============================================================================
# Survival/Progression Regression Model
# =============================================================================
class SurvivalRegressor:
    """Regression model for survival time prediction."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self.model_type = None
        
    def train(self, X_train, y_train, model_type='svr'):
        """
        Train regression model for survival prediction.
        
        Args:
            model_type: 'svr', 'ridge', 'lasso', or 'gbm'
        """
        print("\n" + "="*60)
        print(f"Training {model_type.upper()} Survival Regressor")
        print("="*60)
        
        self.model_type = model_type
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if model_type == 'svr':
            # Support Vector Regression
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            
            grid_search = GridSearchCV(
                SVR(),
                param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train_scaled, y_train)
            self.model = grid_search.best_estimator_
            print(f"\nBest params: {grid_search.best_params_}")
            
        elif model_type == 'ridge':
            # Ridge Regression
            alphas = [0.1, 1, 10, 100, 1000]
            best_score = -np.inf
            
            for alpha in alphas:
                model = Ridge(alpha=alpha, random_state=self.random_state)
                scores = cross_val_score(model, X_train_scaled, y_train, 
                                        cv=5, scoring='neg_mean_squared_error')
                if scores.mean() > best_score:
                    best_score = scores.mean()
                    self.model = model
            
            self.model.fit(X_train_scaled, y_train)
            
        elif model_type == 'gbm':
            # Gradient Boosting
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=self.random_state
            )
            self.model.fit(X_train_scaled, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train, 
            cv=5, scoring='neg_mean_squared_error'
        )
        rmse_scores = np.sqrt(-cv_scores)
        print(f"\nCross-validation RMSE: {rmse_scores}")
        print(f"Mean RMSE: {rmse_scores.mean():.2f} (+/- {rmse_scores.std() * 2:.2f})")
    
    def predict(self, X):
        """Predict survival time."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def save(self, filepath):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type
        }, filepath)
        print(f"\nModel saved to {filepath}")


# =============================================================================
# Model Evaluation
# =============================================================================
def evaluate_classifier(model, X_test, y_test, class_names):
    """Evaluate classification model performance."""
    print("\n" + "="*60)
    print("CLASSIFICATION MODEL EVALUATION")
    print("="*60)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Stage Classification')
    plt.ylabel('True Stage')
    plt.xlabel('Predicted Stage')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to {RESULTS_DIR / 'confusion_matrix.png'}")
    
    return {
        'accuracy': accuracy,
        'predictions': y_pred,
        'probabilities': y_proba,
        'confusion_matrix': cm
    }


def evaluate_regressor(model, X_test, y_test, model_name='Survival'):
    """Evaluate regression model performance."""
    print("\n" + "="*60)
    print(f"{model_name.upper()} REGRESSION MODEL EVALUATION")
    print("="*60)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nMean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} months")
    print(f"Mean Absolute Error (MAE): {mae:.2f} months")
    print(f"R² Score: {r2:.4f}")
    
    # Prediction vs Actual plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Survival (months)')
    plt.ylabel('Predicted Survival (months)')
    plt.title(f'{model_name} Prediction vs Actual')
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'{model_name.lower()}_predictions.png', 
                dpi=300, bbox_inches='tight')
    print(f"\nPrediction plot saved to {RESULTS_DIR / f'{model_name.lower()}_predictions.png'}")
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'predictions': y_pred
    }


# =============================================================================
# Main Training Pipeline
# =============================================================================
def train_lucas_ps_models():
    """Main function to train all LUCAS-PS models."""
    print("="*60)
    print("LUCAS-PS Machine Learning Training Pipeline")
    print("="*60)
    
    # Load data
    df = load_processed_data(PROCESSED_DATA_FILE)
    
    # Prepare features and targets
    X, y_stage, y_survival, feature_names = prepare_features_and_targets(df)
    
    # Train-test split
    print("\nSplitting data into train/test sets (80/20)...")
    X_train, X_test, y_stage_train, y_stage_test, y_survival_train, y_survival_test = train_test_split(
        X, y_stage, y_survival, 
        test_size=0.2, 
        random_state=RANDOM_STATE,
        stratify=y_stage
    )
    
    print(f"  - Training set: {len(X_train)} samples")
    print(f"  - Test set: {len(X_test)} samples")
    
    # =========================================================================
    # 1. Train SVM Stage Classifier
    # =========================================================================
    stage_classifier = StageClassifier(random_state=RANDOM_STATE)
    stage_classifier.train(X_train, y_stage_train, optimize=True)
    
    # Evaluate classifier
    class_names = ['Stage I', 'Stage II', 'Stage III', 'Stage IV']
    classifier_results = evaluate_classifier(
        stage_classifier, X_test, y_stage_test, class_names
    )
    
    # Save classifier
    stage_classifier.save(MODEL_DIR / 'lucas_ps_stage_classifier.pkl')
    
    # =========================================================================
    # 2. Train Survival Regression Model
    # =========================================================================
    survival_regressor = SurvivalRegressor(random_state=RANDOM_STATE)
    survival_regressor.train(X_train, y_survival_train, model_type='gbm')
    
    # Evaluate regressor
    regressor_results = evaluate_regressor(
        survival_regressor, X_test, y_survival_test, model_name='Survival'
    )
    
    # Save regressor
    survival_regressor.save(MODEL_DIR / 'lucas_ps_survival_regressor.pkl')
    
    # =========================================================================
    # Generate Summary Report
    # =========================================================================
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"\n**Stage Classification Model**")
    print(f"  - Accuracy: {classifier_results['accuracy']:.2%}")
    print(f"  - Model: SVM with {stage_classifier.best_params}")
    
    print(f"\n**Survival Regression Model**")
    print(f"  - RMSE: {regressor_results['rmse']:.2f} months")
    print(f"  - MAE: {regressor_results['mae']:.2f} months")
    print(f"  - R²: {regressor_results['r2']:.4f}")
    
    print(f"\n**Models Saved:**")
    print(f"  - {MODEL_DIR / 'lucas_ps_stage_classifier.pkl'}")
    print(f"  - {MODEL_DIR / 'lucas_ps_survival_regressor.pkl'}")
    
    print(f"\n**Results Saved:**")
    print(f"  - {RESULTS_DIR / 'confusion_matrix.png'}")
    print(f"  - {RESULTS_DIR / 'survival_predictions.png'}")
    
    return {
        'stage_classifier': stage_classifier,
        'survival_regressor': survival_regressor,
        'classifier_results': classifier_results,
        'regressor_results': regressor_results,
        'feature_names': feature_names
    }


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    results = train_lucas_ps_models()
    
    print("\n" + "="*60)
    print("✅ LUCAS-PS MODELS TRAINED SUCCESSFULLY")
    print("="*60)
