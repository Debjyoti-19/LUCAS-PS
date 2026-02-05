"""
LUCAS-PS MVP - Streamlit Version (Final Fix)
=============================================
Lung Cancer Staging Prediction System

Uses exact same feature engineering as training script

Author: LUCAS-PS Team
Version: 1.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Page config
st.set_page_config(
    page_title="LUCAS-PS",
    page_icon="🫁",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    # Use relative paths from project root
    base_path = Path(__file__).parent.parent
    model_data = joblib.load(base_path / "models" / "lucas_ps_3class_clinical.pkl")
    regression_data = joblib.load(base_path / "models" / "lucas_ps_survival_regression.pkl")
    ref_data = pd.read_csv(base_path / "data" / "lucas_ps_processed_data.csv")
    return model_data, regression_data, ref_data

model_data, regression_data, ref_data = load_models()


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features - EXACTLY MATCHING training script."""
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


def create_patient_row(age, sex, tumor_size, smoking, mut_count, fga, egfr_m, kras_m, tp53_m):
    """Create a single patient row with all features."""
    # Start with a copy of first ref row to get column structure
    patient = ref_data.iloc[0:1].copy()
    
    # Set clinical features
    patient['Diagnosis Age'] = age
    patient['Sex_Encoded'] = 1 if sex == "Male" else 0
    patient['Longest Dimension'] = tumor_size
    patient['Person Cigarette Smoking History Pack Year Value'] = smoking
    patient['Mutation Count'] = mut_count
    patient['Fraction Genome Altered'] = fga
    
    # Gene mutations
    patient['EGFR_MUTATIONS'] = int(egfr_m)
    patient['KRAS_MUTATIONS'] = int(kras_m)
    patient['TP53_MUTATIONS'] = int(tp53_m)
    patient['ALK_MUTATIONS'] = 0
    patient['STK11_MUTATIONS'] = 0
    
    # CNAs - set to 0
    for col in ['EGFR_CNA', 'KRAS_CNA', 'ALK_CNA', 'TP53_CNA', 'STK11_CNA']:
        if col in patient.columns:
            patient[col] = 0
    
    # Apply engineered features (same as training)
    patient_enhanced = create_engineered_features(patient)
    
    # Prepare features (exclude same columns as training)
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
    
    feature_cols = [col for col in patient_enhanced.columns if col not in exclude_cols]
    X = patient_enhanced[feature_cols].copy()
    
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    return X


def predict(age, sex, tumor_size, smoking, mut_count, fga, egfr_m, kras_m, tp53_m):
    """Main prediction function."""
    X = create_patient_row(age, sex, tumor_size, smoking, mut_count, fga, egfr_m, kras_m, tp53_m)
    
    # Stage prediction
    X_scaled = model_data['scaler'].transform(X)
    X_sel = model_data['selector'].transform(X_scaled)
    probs = model_data['model'].predict_proba(X_sel)[0]
    
    # Get the class with HIGHEST probability (not argmax of encoded classes)
    pred = np.argmax(probs)
    stage = model_data['class_mapping'][pred]
    conf = probs[pred] * 100
    
    # Survival prediction
    X_reg = regression_data['scaler'].transform(X)
    X_reg_sel = regression_data['selector'].transform(X_reg)
    survival = regression_data['model'].predict(X_reg_sel)[0]
    
    # Progression likelihood (based on stage probabilities and survival)
    # Higher stage probability + lower survival = higher progression risk
    advanced_prob = probs[2] + probs[3] if len(probs) > 3 else probs[-1]
    progression_likelihood = min(100, (advanced_prob * 100 + (1 - survival/60) * 50))
    
    return stage, conf, survival, probs, progression_likelihood


# UI
st.title("🫁 LUCAS-PS")
st.markdown("### LUng CAncer Staging - Predictive System")
st.markdown("*Supervised Machine Learning for Clinical Decision Support*")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Patient Information")
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=65)
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    
    st.subheader("Clinical Data")
    tumor_size = st.number_input("Tumor Size (cm)", min_value=0.1, max_value=20.0, value=3.0)
    smoking = st.number_input("Smoking (pack-years)", min_value=0, max_value=150, value=20)
    
    st.subheader("Genomic Data")
    mut_count = st.number_input("Mutation Count", min_value=0, max_value=1000, value=50)
    fga = st.slider("Fraction Genome Altered", min_value=0.0, max_value=1.0, value=0.1)
    
    st.subheader("Gene Mutations")
    c1, c2, c3 = st.columns(3)
    egfr_m = c1.checkbox("EGFR")
    kras_m = c2.checkbox("KRAS")
    tp53_m = c3.checkbox("TP53")
    
    predict_btn = st.button("🔬 Predict Stage", type="primary", use_container_width=True)

with col2:
    st.subheader("Prediction Results")
    
    if predict_btn:
        with st.spinner("Analyzing..."):
            stage, conf, survival, probs, progression = predict(age, sex, tumor_size, smoking, mut_count, fga, egfr_m, kras_m, tp53_m)
        
        st.success(f"**Predicted Stage:** {stage}")
        st.metric("Confidence", f"{conf:.1f}%")
        st.info(f"**Estimated Survival:** {survival:.0f} months ({survival/12:.1f} years)")
        
        # Progression likelihood
        prog_color = "🟢" if progression < 30 else "🟡" if progression < 60 else "🔴"
        st.warning(f"{prog_color} **Progression Likelihood:** {progression:.1f}%")
        
        st.markdown("**Stage Probabilities:**")
        for idx, name in model_data['class_mapping'].items():
            st.progress(float(probs[idx]), text=f"{name}: {probs[idx]*100:.1f}%")
        
        st.divider()
        st.warning("⚠️ Research prototype. Requires clinical validation.")
    else:
        st.info("Enter patient data and click **Predict Stage**")

st.divider()
st.caption("LUCAS-PS v1.0 | © 2026 | Research Use Only")

# System info in sidebar
with st.sidebar:
    st.markdown("### 🔬 System Information")
    st.markdown("""
    **LUCAS-PS**  
    *LUng CAncer Staging - Predictive System*
    
    **Technology:**
    - Support Vector Machine (SVM)
    - Regression Models
    - Multi-modal Data Integration
    
    **Features:**
    - Stage Prediction (I-IV)
    - Survival Estimation
    - Progression Likelihood
    - Confidence Scoring
    
    **Data Sources:**
    - Clinical Parameters
    - Imaging-derived Features
    - Genomic Alterations
    """)
    st.divider()
    st.caption("Supervised Machine Learning System")

