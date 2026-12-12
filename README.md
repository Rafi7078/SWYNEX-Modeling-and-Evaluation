# SWYNEX Modeling and Evaluation: Titanic Survival

Task 3 builds a baseline classification model to predict the Titanic `survived` outcome (1 = survived, 0 = did not survive).

## Run

Python 3.9+ is required.

```bash
python -m pip install -r requirements.txt
python model_titanic.py
```

The script reads `data/titanic_cleaned.csv` and writes metrics, a confusion-matrix image, and a Markdown evaluation report under `outputs/`.

## Model and evaluation

The baseline is a scikit-learn logistic regression pipeline. A stratified train/test split preserves the outcome proportions. Numeric features are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded. Evaluation includes accuracy, precision, recall, F1, ROC AUC, and a confusion matrix. The positive class is survival.

## Limitations

This is a learning baseline, not a deployment-ready or causal model. It uses a single holdout split, which can make results vary with the split. The data is historical and small, and some features were imputed in Task 1. Passenger records may contain identical attributes without being the same person; no passenger identifier is available. Group differences and model predictions should not be interpreted as causes or as suitable for real-world decisions.
