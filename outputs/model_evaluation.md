# Titanic Survival Model: Evaluation

## Approach

- **Task:** binary classification; predict `survived` (1) versus did not survive (0).
- **Baseline model:** logistic regression with balanced class weights.
- **Split:** stratified 80% training / 20% test, random seed 42.
- **Preprocessing:** numeric features are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded. Preprocessing is fitted inside the training pipeline to avoid using test-set statistics during training.
- `alive` was excluded because it duplicates the target. `who` was excluded because it is derived from age and sex, which avoids adding a redundant feature.

## Test-set metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.832 |
| Precision (survived) | 0.767 |
| Recall (survived) | 0.812 |
| F1 (survived) | 0.789 |
| ROC AUC | 0.868 |

The confusion matrix image is `confusion_matrix.png`; the raw counts and full-precision metrics are in `metrics.json`.

## Interpretation

Precision describes how many passengers predicted to survive did survive. Recall describes how many actual survivors the model identified. F1 balances precision and recall, while ROC AUC measures how well scores rank survivors above non-survivors across thresholds. No single score fully describes model quality.

## Limitations

- One holdout split gives only one estimate and may be sensitive to the random split; cross-validation and a simple baseline comparison would strengthen evaluation.
- The dataset is small, historical, and has imputed fields from Task 1. Results may change under different cleaning assumptions.
- The model learns associations and does not establish causes. It should not be used for consequential real-world decisions.
- Similar rows may represent distinct passengers because there is no unique passenger ID.
- Class weighting and the default 0.5 probability threshold affect the precision/recall tradeoff; threshold choice should follow the intended use.
