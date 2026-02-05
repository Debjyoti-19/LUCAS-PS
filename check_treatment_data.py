"""Check what treatment data is available in TCGA"""
import pandas as pd

df = pd.read_csv('data/luad_tcga_clinical_data.tsv', sep='\t')

print("="*80)
print("TREATMENT DATA AVAILABILITY IN YOUR TCGA DATASET")
print("="*80)

treatment_cols = [
    'Primary Therapy Outcome Success Type',
    'Adjuvant Postoperative Pharmaceutical Therapy Administered Indicator',
    'Did patient start adjuvant postoperative radiotherapy?',
    'Neoadjuvant Therapy Type Administered Prior To Resection Text',
    'Adjuvant Postoperative Targeted Therapy Administered Indicator',
    'New Neoplasm Event Post Initial Therapy Indicator'
]

for col in treatment_cols:
    if col in df.columns:
        print(f"\n{col}:")
        print("-"*80)
        print(df[col].value_counts())
        missing = df[col].isna().sum()
        print(f"\nMissing: {missing}/{len(df)} ({missing/len(df)*100:.1f}%)")
    else:
        print(f"\n{col}: NOT FOUND")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"Total patients: {len(df)}")
print(f"Treatment columns available: {len([c for c in treatment_cols if c in df.columns])}")
