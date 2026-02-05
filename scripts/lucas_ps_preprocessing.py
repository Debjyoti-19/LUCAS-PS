"""
LUCAS-PS Data Preprocessing Pipeline
=====================================
LUng CAncer Staging - Predictive System

This script preprocesses TCGA LUAD data for lung cancer stage prediction.
It merges clinical and molecular data, handles missing values, and prepares
features for machine learning models.

Author: LUCAS-PS Team
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = Path(r"E:\research")
CLINICAL_FILE = DATA_DIR / "luad_tcga_clinical_data.tsv"
MOLECULAR_FILE = DATA_DIR / "PATIENT_DATA_oncoprint.tsv"
OUTPUT_FILE = DATA_DIR / "lucas_ps_processed_data.csv"

# Stage mapping for classification
STAGE_MAPPING = {
    'Stage IA': 1, 'Stage IB': 1, 'Stage I': 1,
    'Stage IIA': 2, 'Stage IIB': 2, 'Stage II': 2,
    'Stage IIIA': 3, 'Stage IIIB': 3, 'Stage III': 3,
    'Stage IV': 4
}

# Simplified stage groups for better ML performance
STAGE_GROUPS = {
    1: 'Early (I)',
    2: 'Early (II)', 
    3: 'Advanced (III)',
    4: 'Advanced (IV)'
}


# =============================================================================
# Data Loading Functions
# =============================================================================
def load_clinical_data(filepath: Path) -> pd.DataFrame:
    """Load and parse clinical data from TSV file."""
    print(f"Loading clinical data from {filepath.name}...")
    
    df = pd.read_csv(filepath, sep='\t', low_memory=False)
    
    # Clean column names
    df.columns = df.columns.str.strip()
    
    print(f"  - Loaded {len(df)} patient records")
    print(f"  - Found {len(df.columns)} clinical variables")
    
    return df


def load_molecular_data(filepath: Path) -> pd.DataFrame:
    """Load and transpose molecular/mutation data from oncoprint format."""
    print(f"\nLoading molecular data from {filepath.name}...")
    
    df = pd.read_csv(filepath, sep='\t', low_memory=False)
    
    # The oncoprint format has genes as rows and patients as columns
    # First two columns are track_name and track_type
    # Transpose to get patients as rows
    
    # Get patient IDs (all columns except first two)
    patient_cols = df.columns[2:].tolist()
    
    # Create a dictionary to store patient molecular features
    molecular_data = {}
    
    for _, row in df.iterrows():
        gene = row['track_name']
        data_type = row['track_type']
        
        if pd.isna(gene) or gene == '':
            continue
            
        feature_name = f"{gene}_{data_type}"
        
        for patient_id in patient_cols:
            if patient_id not in molecular_data:
                molecular_data[patient_id] = {'Patient ID': patient_id}
            
            value = row[patient_id]
            # Convert to binary (has alteration or not)
            if pd.isna(value) or value == '':
                molecular_data[patient_id][feature_name] = 0
            else:
                molecular_data[patient_id][feature_name] = 1
    
    result_df = pd.DataFrame(list(molecular_data.values()))
    
    print(f"  - Processed {len(result_df)} patients")
    print(f"  - Created {len(result_df.columns) - 1} molecular features")
    
    return result_df


# =============================================================================
# Data Merging Functions
# =============================================================================
def merge_datasets(clinical_df: pd.DataFrame, molecular_df: pd.DataFrame) -> pd.DataFrame:
    """Merge clinical and molecular data on Patient ID."""
    print("\nMerging datasets...")
    
    # Merge on Patient ID
    merged_df = clinical_df.merge(
        molecular_df, 
        on='Patient ID', 
        how='left'
    )
    
    print(f"  - Merged dataset has {len(merged_df)} records")
    print(f"  - Total features: {len(merged_df.columns)}")
    
    return merged_df


# =============================================================================
# Feature Engineering Functions
# =============================================================================
def extract_stage_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and encode cancer stage as target variable."""
    print("\nExtracting stage labels...")
    
    # The stage column name in the clinical data
    stage_col = 'Neoplasm Disease Stage American Joint Committee on Cancer Code'
    
    if stage_col not in df.columns:
        # Try alternative column names
        for col in df.columns:
            if 'Stage' in col and 'American Joint Committee' in col:
                stage_col = col
                break
    
    # Create numeric stage labels
    df['Stage_Numeric'] = df[stage_col].map(STAGE_MAPPING)
    df['Stage_Group'] = df['Stage_Numeric'].map(STAGE_GROUPS)
    
    # Count valid stage labels
    valid_stages = df['Stage_Numeric'].notna().sum()
    print(f"  - Valid stage labels: {valid_stages}/{len(df)}")
    
    # Print stage distribution
    print("  - Stage distribution:")
    stage_counts = df['Stage_Numeric'].value_counts().sort_index()
    for stage, count in stage_counts.items():
        print(f"      Stage {int(stage)}: {count} patients")
    
    return df


def select_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select relevant clinical features for prediction."""
    print("\nSelecting clinical features...")
    
    # Key clinical features for lung cancer staging
    clinical_features = [
        'Patient ID',
        'Diagnosis Age',
        'Sex',
        'American Joint Committee on Cancer Tumor Stage Code',  # T stage
        'American Joint Committee on Cancer Lymph Node Stage Code',  # N stage  
        'American Joint Committee on Cancer Metastasis Stage Code',  # M stage
        'Longest Dimension',  # Tumor size
        'Mutation Count',
        'Fraction Genome Altered',
        'Person Cigarette Smoking History Pack Year Value',
        'Overall Survival (Months)',
        'Overall Survival Status',
        'Disease Free (Months)',
        'Disease Free Status',
        'Stage_Numeric',
        'Stage_Group'
    ]
    
    # Get molecular feature columns (all columns ending with _CNA, _MUTATIONS, etc.)
    molecular_cols = [col for col in df.columns if any(
        suffix in col for suffix in ['_CNA', '_MUTATIONS', '_MRNA', '_PROTEIN', '_STRUCTURAL_VARIANT']
    )]
    
    # Select available features
    available_features = [f for f in clinical_features if f in df.columns]
    all_features = available_features + molecular_cols
    
    selected_df = df[all_features].copy()
    
    print(f"  - Selected {len(available_features)} clinical features")
    print(f"  - Selected {len(molecular_cols)} molecular features")
    
    return selected_df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the dataset."""
    print("\nHandling missing values...")
    
    initial_missing = df.isnull().sum().sum()
    
    # For numeric columns, fill with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    
    # For categorical columns, fill with mode or 'Unknown'
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().any():
            if col != 'Patient ID':
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val[0])
                else:
                    df[col] = df[col].fillna('Unknown')
    
    final_missing = df.isnull().sum().sum()
    print(f"  - Reduced missing values from {initial_missing} to {final_missing}")
    
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical features for ML models."""
    print("\nEncoding categorical features...")
    
    # Sex encoding
    if 'Sex' in df.columns:
        df['Sex_Encoded'] = df['Sex'].map({'Male': 1, 'MALE': 1, 'Female': 0, 'FEMALE': 0})
        df['Sex_Encoded'] = df['Sex_Encoded'].fillna(0)
    
    # T Stage encoding
    t_stage_cols = [col for col in df.columns if 'Tumor Stage Code' in col]
    for col in t_stage_cols:
        df[f'{col}_Encoded'] = df[col].astype(str).str.extract(r'T(\d)', expand=False).astype(float)
    
    # N Stage encoding  
    n_stage_cols = [col for col in df.columns if 'Lymph Node' in col and 'Stage' in col]
    for col in n_stage_cols:
        df[f'{col}_Encoded'] = df[col].astype(str).str.extract(r'N(\d)', expand=False).astype(float)
    
    # M Stage encoding
    m_stage_cols = [col for col in df.columns if 'Metastasis' in col and 'Stage' in col]
    for col in m_stage_cols:
        df[f'{col}_Encoded'] = df[col].astype(str).map({'M0': 0, 'M1': 1, 'MX': np.nan})
    
    # Survival status encoding
    if 'Overall Survival Status' in df.columns:
        df['Survival_Encoded'] = df['Overall Survival Status'].astype(str).map({
            '0:LIVING': 0, '1:DECEASED': 1
        })
    
    print("  - Encoded Sex, T/N/M stages, and survival status")
    
    return df


# =============================================================================
# Main Pipeline
# =============================================================================
def run_preprocessing_pipeline():
    """Run the complete preprocessing pipeline."""
    print("=" * 60)
    print("LUCAS-PS Data Preprocessing Pipeline")
    print("=" * 60)
    
    # Step 1: Load data
    clinical_df = load_clinical_data(CLINICAL_FILE)
    molecular_df = load_molecular_data(MOLECULAR_FILE)
    
    # Step 2: Merge datasets
    merged_df = merge_datasets(clinical_df, molecular_df)
    
    # Step 3: Extract stage labels (target variable)
    merged_df = extract_stage_labels(merged_df)
    
    # Step 4: Select relevant features
    selected_df = select_clinical_features(merged_df)
    
    # Step 5: Encode categorical features
    selected_df = encode_categorical_features(selected_df)
    
    # Step 6: Handle missing values
    processed_df = handle_missing_values(selected_df)
    
    # Step 7: Filter to patients with valid stage labels
    final_df = processed_df[processed_df['Stage_Numeric'].notna()].copy()
    
    # Step 8: Save processed data
    print(f"\nSaving processed data to {OUTPUT_FILE.name}...")
    final_df.to_csv(OUTPUT_FILE, index=False)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\nFinal dataset summary:")
    print(f"  - Patients: {len(final_df)}")
    print(f"  - Features: {len(final_df.columns)}")
    print(f"  - Output: {OUTPUT_FILE}")
    
    # Print feature list
    print("\nFeature columns:")
    for i, col in enumerate(final_df.columns, 1):
        print(f"  {i:2}. {col}")
    
    return final_df


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    processed_data = run_preprocessing_pipeline()
    
    # Quick data quality check
    print("\n" + "=" * 60)
    print("DATA QUALITY CHECK")
    print("=" * 60)
    print(f"\nMissing values per column:")
    missing = processed_data.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        for col, count in missing.items():
            print(f"  - {col}: {count}")
    else:
        print("  - No missing values!")
    
    print("\nData types:")
    print(processed_data.dtypes.value_counts())
