# LUCAS-PS Research Project

**LUng CAncer Staging - Predictive System**  
Clinical Decision Support System using Supervised Machine Learning

---

## 📁 Project Structure

```
e:\research\
├── data/                          # Raw and processed datasets
│   ├── PATIENT_DATA_oncoprint.tsv        # Molecular data (TCGA)
│   ├── luad_tcga_clinical_data.tsv       # Clinical data (TCGA LUAD)
│   └── lucas_ps_processed_data.csv       # Preprocessed training data
│
├── scripts/                       # Training and preprocessing scripts
│   ├── lucas_ps_preprocessing.py         # Data preprocessing pipeline
│   ├── lucas_ps_ml_models.py             # Baseline SVM model (64% - has TNM leakage)
│   └── lucas_ps_3class_model.py          # 3-class SVM model (59% - honest)
│
├── app/                           # Web application
│   └── lucas_ps_mvp.py                   # Gradio MVP interface
│
├── models/                        # Trained model files
│   └── lucas_ps_3class_clinical.pkl      # 3-class SVM (working model)
│
├── results/                       # Visualizations and outputs
│   └── confusion_matrix_3class.png       # Model performance visualization
│
└── docs/                          # Documentation
    ├── patent.md                         # Patent specification
    ├── preprocessing_summary.md          # Data preprocessing summary
    └── ml_training_results.md            # Training results and metrics
```

---

## 🚀 Quick Start

### 1. Data Preprocessing
```bash
cd e:\research\scripts
python lucas_ps_preprocessing.py
```

### 2. Train Model
```bash
python lucas_ps_3class_model.py
```

### 3. Launch Web App
```bash
cd e:\research\app
python lucas_ps_mvp.py
```
Access at: http://127.0.0.1:7860

---

## 📊 Current Model Performance

| Model | Accuracy | Status |
|-------|----------|--------|
| **3-Class SVM** | 59.32% | ✅ Production (honest, no data leakage) |
| Baseline SVM | 64.41% | ❌ Invalid (TNM leakage) |

### 3-Class Grouping
- **Early**: Stage I
- **Intermediate**: Stage II
- **Advanced**: Stage III + IV

### Performance by Stage
- Early (Stage I): 74% F1-score, 92% recall ✅
- Intermediate (Stage II): 18% F1-score
- Advanced (Stage III+IV): 15% F1-score

---

## 📝 Key Findings

### Issues Discovered
1. **TNM Data Leakage**: Original 64% accuracy was inflated by including T/N/M staging features
2. **SMOTE Overfitting**: Applying SMOTE before cross-validation caused 52% accuracy (worse than baseline)
3. **Class Imbalance**: Stage IV has only 5 test samples, making 4-class prediction unreliable

### Solutions Implemented
1. ✅ Removed TNM features (honest prediction)
2. ✅ Used class weights instead of SMOTE
3. ✅ Merged to 3-class grouping (better statistical stability)

---

## 🎯 Improvement Roadmap

### To Reach 70%+ Accuracy (SVM-only, patent compliant):
1. **SVM Ensemble** (Expected: +10-12%)
   - Multiple SVMs with different kernels
   - Voting classifier
   
2. **Advanced Feature Engineering** (Expected: +5-8%)
   - Polynomial features (degree 2-3)
   - More interaction terms
   
3. **Better Hyperparameter Tuning** (Expected: +2-5%)
   - Extensive grid search
   - Custom kernels

### To Reach 80%+ Accuracy (requires additional data):
- CT/PET imaging features (radiomics)
- Comprehensive pathology data
- Larger dataset (2000+ patients)
- Multi-modal deep learning

---

## 📄 Patent Information

**Inventors**: Ritama Sharma, Ankita Barua, Sohinee Mondal

**Key Claims**:
- Computer-implemented system for lung cancer staging
- Supervised machine learning (SVM + regression)
- Hardware-integrated clinical decision support
- Real-time prediction with GUI

See `docs/patent.md` for full specification.

---

## ⚠️ Important Notes

### Limitations
- Current accuracy: 59.32% (3-class)
- Best performance on early-stage detection (92% recall)
- Does NOT include imaging or detailed pathology
- Research prototype - not for clinical diagnosis

### Clinical Use
All predictions must be validated with:
- Imaging studies (CT/PET scans)
- Biopsy and histopathology
- Comprehensive clinical assessment
- TNM staging per AJCC guidelines

---

## 📚 Documentation

- **Patent Spec**: `docs/patent.md`
- **Training Results**: `docs/ml_training_results.md`
- **Preprocessing**: `docs/preprocessing_summary.md`
- **MVP Guide**: See artifacts in `.gemini/antigravity/brain/`

---

## 🔧 Technical Details

**Dataset**: TCGA LUAD (586 patients)
**Features**: Clinical (age, tumor size, smoking) + Molecular (mutations, CNAs)
**Algorithm**: Support Vector Machine (SVM) with RBF kernel
**Validation**: 5-fold stratified cross-validation
**Framework**: scikit-learn, Gradio

---

**LUCAS-PS v1.0** | Research Prototype | February 2026
