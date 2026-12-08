# Water Quality Prediction and Analysis

Machine learning models that predict whether a water sample is **potable** (safe to drink, `1`) or **non-potable** (`0`) from nine chemical and physical measurements. Built as the major project for the VOIS AICTE Batch 2 (2026-2027) program, covering the full workflow from raw data inspection to model comparison, sample prediction and saved model files.

> **Disclaimer:** This is a learning project. Its predictions are not proof of water safety and cannot replace official laboratory testing.

## Problem Statement

Water quality depends on several chemical and physical measurements working together, and a raw spreadsheet does not show how those measurements relate to potability. The data also has missing values and uneven class counts, which make direct modeling unreliable. The goal is to clean and prepare the data, train classification models, and honestly evaluate how well they predict potability.

## Intended Users

Students, instructors and evaluators who want to see a complete, leak-free classification workflow on real, messy data. The project is not designed for real-world water safety decisions.

## Dataset

- 3,276 water samples, 9 numeric features: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- Target: `Potability` (1,998 non-potable, 61%; 1,278 potable, 39%)
- Missing values: `ph` (491), `Sulfate` (781), `Trihalomethanes` (162)
- No duplicate rows
- Note: the data file `water_potability.csv` is actually an Excel workbook saved with a `.csv` extension, so it is loaded with `pd.read_excel`

## Methodology

1. **Exploration:** shape, data types, missing values, duplicates and class balance.
2. **Visualization:** class balance, missing values per column, feature distributions by potability, and a correlation heatmap.
3. **Splitting:** stratified 80/20 split with a fixed random seed (2,620 training / 656 test samples), preserving the 61/39 class ratio.
4. **Preprocessing:** median imputation with scikit-learn's `SimpleImputer` inside each pipeline. The split happens first and the imputer is fitted on training data only, so no test information leaks into training. Logistic Regression also uses `StandardScaler`; the tree-based models do not need scaling.
5. **Models:** Logistic Regression, Decision Tree and Random Forest, each as its own pipeline.
6. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrices on the held-out test set. Accuracy alone is misleading here, because always predicting "non-potable" already scores about 61%.

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.610 | 0.000 | 0.000 | 0.000 |
| Random Forest | 0.663 | 0.645 | 0.305 | 0.414 |
| Decision Tree | 0.596 | 0.481 | 0.453 | 0.467 |

- **Logistic Regression** predicted every sample as non-potable. Its accuracy equals the baseline and it identified no potable samples.
- **Random Forest** had the best accuracy and precision and the fewest false positives (43 unsafe samples called potable), but missed 178 of the 256 potable samples.
- **Decision Tree** had the best F1 and recall, but the most false positives (125), and its accuracy fell below the baseline.
- **Feature importance** was nearly flat. In the Random Forest, `ph` (0.129), `Sulfate` (0.128) and `Hardness` (0.122) ranked highest. In the Decision Tree, `Solids`, `ph` and `Sulfate` were tied near 0.137. `ph` and `Sulfate` ranked high in both models, but no feature dominated.
- **Sample prediction:** a typical reading was classified as non-potable with 82% confidence by the Random Forest, and the pipeline still produced a prediction when a value (`Sulfate`) was missing.

## Limitations

- Correlations between each feature and potability were all very small (below 0.04 in absolute value), so the data holds little learnable signal.
- Performance is only modestly above the baseline, and no model is reliable enough to act on.
- A false positive (unsafe water called potable) is the dangerous error, and even the best model makes too many of them.
- Several columns are heavily imputed, and importance rankings differ between the two tree models.
- Nothing is known about how or where the samples were collected or how the labels were assigned.
- The nine measurements leave out important safety factors such as bacteria and heavy metals.

## Future Scope

- Tune hyperparameters with `GridSearchCV` and cross-validation, and try stronger models such as XGBoost or LightGBM.
- Reduce false positives with class weighting and a tuned decision threshold.
- Compare median imputation with KNN or iterative imputation.
- Collect richer data (known sources, bacterial counts, heavy metals) labeled against official standards such as WHO or BIS limits.
- Wrap the saved pipeline in a simple Streamlit app with a clear disclaimer.

## Repository Contents

```
├── <your_notebook_name>.ipynb   # Full analysis notebook
├── water_potability.csv         # Dataset (Excel format despite the extension)
├── Logistic_Regression.joblib   # Saved pipeline
├── Random_Forest.joblib         # Saved pipeline
├── Decision_Tree.joblib         # Saved pipeline
└── README.md
```

## Getting Started

Install the dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib openpyxl jupyter
```

Open the notebook and run all cells from top to bottom.

### Using a saved model

```python
import joblib
import pandas as pd

model = joblib.load("Random_Forest.joblib")

sample = pd.DataFrame({
    "ph": [7.0], "Hardness": [195], "Solids": [21000],
    "Chloramines": [7.0], "Sulfate": [330], "Conductivity": [420],
    "Organic_carbon": [14], "Trihalomethanes": [66], "Turbidity": [4.0],
})

print(model.predict(sample))        # 0 = non-potable, 1 = potable
print(model.predict_proba(sample))  # [[P(non-potable), P(potable)]]
```

The saved pipelines include the imputer, so missing values in the input are handled automatically. Use a scikit-learn version similar to the one used for training to avoid loading warnings.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib
