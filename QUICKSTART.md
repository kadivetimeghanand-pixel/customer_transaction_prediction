# Quick Start Guide
## Customer Transaction Prediction Framework

---

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

**Required Packages:**
- numpy, pandas, scikit-learn
- matplotlib, seaborn
- xgboost, lightgbm, catboost
- imbalanced-learn, shap, lime
- reportlab, jupyter

---

### Step 2: Verify Project Completeness
```bash
python complete_missing_artifacts.py
```

This will:
- ✅ Verify all model artifacts exist
- ✅ Generate any missing visualizations
- ✅ Create sample predictions
- ✅ Regenerate PDF reports with latest metrics
- ✅ Display comprehensive checklist

**Expected Output:**
```
ALL DELIVERABLES VERIFIED — PROJECT PRCP-1003 IS COMPLETE!
```

---

### Step 3: Run Production Inference

#### Option A: Python API
```python
from src.inference import InferencePipeline
import pandas as pd

# Load production pipeline
pipeline = InferencePipeline(
    model_path='models/best_model.pkl',
    scaler_path='models/scaler.pkl',
    selected_features_path='models/selected_features.pkl'
)
pipeline.load_pipeline()

# Load customer data
customers = pd.read_csv('data/raw/train.csv')

# Generate predictions
predictions, probabilities = pipeline.predict(customers.head(100))

print(f"Predictions: {predictions}")
print(f"Transaction Probabilities: {probabilities}")
```

#### Option B: Batch Scoring
```python
from src.inference import InferencePipeline

pipeline = InferencePipeline(
    model_path='models/best_model.pkl',
    scaler_path='models/scaler.pkl',
    selected_features_path='models/selected_features.pkl'
)
pipeline.load_pipeline()

# Process entire CSV file
pipeline.predict_batch(
    input_csv='data/raw/train.csv',
    output_csv='outputs/predictions/batch_results.csv'
)
```

---

## 📊 View Results

### Interactive Analysis
```bash
jupyter notebook notebooks/CustomerTransactionPrediction_Final.ipynb
```

### Generated Visualizations
All plots saved to: `outputs/figures/`
- **ROC Curve:** `roc_curve.png`
- **Precision-Recall:** `pr_curve.png`
- **Confusion Matrix:** `confusion_matrix.png`
- **Feature Importance:** `feature_importance.png`
- **SHAP Analysis:** `shap_summary.png`
- **20+ EDA Plots:** `eda_var_0.png` through `eda_var_19.png`

### PDF Reports
All reports saved to: `reports/`
- **Data Quality Report:** `Data_Report.pdf`
- **Model Comparison:** `Model_Comparison_Report.pdf`
- **Technical Challenges:** `Challenges_Report.pdf`

---

## 🔧 Advanced Usage

### Re-train the Full Pipeline
```bash
python run_pipeline.py
```

**Pipeline Stages:**
1. Data loading (200,000 customer records)
2. Data quality inspection
3. Outlier detection & treatment
4. EDA visualization (20+ density plots)
5. Feature engineering (ANOVA selection)
6. Model training (14 classifiers)
7. Hyperparameter tuning
8. Model evaluation & interpretation
9. Report generation
10. Production artifact export

**Runtime:** ~3-5 minutes (depending on hardware)

---

### Custom Model Configuration

#### Modify Training Parameters
Edit `src/training.py`:
```python
# Change number of models to train
self.models['Random_Forest'] = RandomForestClassifier(
    n_estimators=200,  # Increase from 100
    max_depth=15,      # Increase from 10
    class_weight='balanced'
)
```

#### Adjust Feature Selection
Edit `src/preprocessing.py`:
```python
# Select more/fewer features
selected_cols = prep.select_features_anova(
    X_train, y_train, 
    k=200  # Increase from 180
)
```

#### Tune Hyperparameters
Edit `run_pipeline.py`:
```python
# Increase tuning iterations
trainer.tune_hyperparameters(
    X_train_scaled_sel, y_train, 
    model_name='Hist_Gradient_Boosting', 
    n_iter=20,  # Increase from 3
    cv=5        # Increase from 3
)
```

---

## 🎯 Key Performance Metrics

**Best Model:** HistGradientBoostingClassifier (Tuned)

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **ROC-AUC** | 0.8654 | Excellent ranking ability |
| **PR-AUC** | 0.5050 | Strong precision-recall balance |
| **Accuracy** | 0.9015 | High overall correctness |
| **F1-Score** | 0.4205 | Balanced precision/recall |
| **Precision** | 0.5210 | 52% of predicted transactions are correct |
| **Recall** | 0.3524 | Captures 35% of actual transactions |

---

## 📁 Project Structure

```
CustomerTransactionPrediction/
├── data/
│   ├── raw/train.csv           # 200K customer records
│   └── processed/              # Preprocessed arrays
│
├── models/                     # Trained artifacts
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── selected_features.pkl
│
├── outputs/
│   ├── figures/                # 30+ visualization files
│   └── predictions/            # Batch scoring results
│
├── reports/                    # PDF documentation
│   ├── Data_Report.pdf
│   ├── Model_Comparison_Report.pdf
│   └── Challenges_Report.pdf
│
├── src/                        # Modular Python code
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   ├── inference.py
│   └── reports_generator.py
│
├── notebooks/
│   └── CustomerTransactionPrediction_Final.ipynb
│
├── run_pipeline.py             # Master orchestrator
├── complete_missing_artifacts.py
├── requirements.txt
└── README.md
```

---

## 💡 Use Cases

### 1. Marketing Campaign Optimization
```python
# Score all customers
predictions, probs = pipeline.predict(all_customers)

# Target top 20% by probability
threshold = np.percentile(probs, 80)
high_value_customers = all_customers[probs >= threshold]

# Export for CRM integration
high_value_customers.to_csv('marketing_targets.csv')
```

### 2. Customer Segmentation
```python
# Create probability bins
def segment_customers(probabilities):
    if prob < 0.1:
        return 'Very Low'
    elif prob < 0.3:
        return 'Low'
    elif prob < 0.5:
        return 'Medium'
    elif prob < 0.7:
        return 'High'
    else:
        return 'Very High'

segments = [segment_customers(p) for p in probs]
```

### 3. A/B Testing
```python
# Control group: Random 50%
# Treatment group: Top 50% by model score

# Compare conversion rates between groups
# Measure lift from model-driven targeting
```

---

## 🐛 Troubleshooting

### Issue: Model loading errors
**Error:** `InconsistentVersionWarning: Trying to unpickle estimator from version X`

**Solution:** 
```bash
# Reinstall scikit-learn matching training version
pip install scikit-learn==1.4.2
```

### Issue: Missing dependencies
**Error:** `ImportError: No module named 'xgboost'`

**Solution:**
```bash
pip install -r requirements.txt --upgrade
```

### Issue: Memory errors on large datasets
**Error:** `MemoryError` during training

**Solution:** Reduce dataset size in preprocessing:
```python
# Sample data before training
df_sample = df.sample(n=50000, random_state=42)
```

### Issue: SHAP analysis fails
**Error:** `Model type not yet supported by TreeExplainer`

**Solution:** The script automatically falls back to permutation importance visualization. This is expected behavior for certain model types.

---

## 📚 Additional Resources

- **Full Documentation:** See `README.md`
- **Completion Report:** See `PROJECT_COMPLETION_REPORT.md`
- **PDF Reports:** Check `reports/` directory
- **Interactive Notebook:** `notebooks/CustomerTransactionPrediction_Final.ipynb`

---

## 🎓 Learning Path

1. **Start:** Read `README.md` for project overview
2. **Explore:** Open Jupyter notebook for interactive analysis
3. **Understand:** Review PDF reports in `reports/` directory
4. **Experiment:** Modify parameters in `src/` modules
5. **Deploy:** Use `InferencePipeline` for production scoring

---

## ✅ Success Criteria

Your project is working correctly if:
- [x] `python complete_missing_artifacts.py` shows "ALL DELIVERABLES VERIFIED"
- [x] All 21 checklist items marked `[OK]`
- [x] `outputs/predictions/sample_predictions.csv` contains 100 rows
- [x] All 3 PDF reports exist in `reports/` directory
- [x] Jupyter notebook runs without errors

---

## 🆘 Support

If you encounter issues:
1. Check `TROUBLESHOOTING` section above
2. Review error messages carefully
3. Verify all dependencies installed: `pip list | grep -E "scikit-learn|xgboost|lightgbm"`
4. Re-run artifact completion: `python complete_missing_artifacts.py`

---

**Status:** ✅ Project Complete & Ready for Use

*Quick Start Guide v1.0 - June 2026*
