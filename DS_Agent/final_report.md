# F1 Pit-Stop Classification Final Report

## Selected model
Engineered CatBoost with native categorical handling, 1,200 iterations, depth 7, learning rate 0.08, and `id` excluded from features.

## Validation summary
- Simple logistic regression: 0.85399 +/- 0.00170 shuffled-CV AUC.
- Engineered logistic regression: 0.88350 +/- 0.00152 shuffled-CV AUC.
- CatBoost baseline: 0.94810 +/- 0.000735 shuffled-CV AUC.
- Engineered CatBoost: 0.94891 +/- 0.000792 shuffled-CV AUC.
- LightGBM: 0.94847 +/- 0.000753 shuffled-CV AUC.
- XGBoost: 0.94894 +/- 0.000921 shuffled-CV AUC.
- LightGBM/XGBoost equal probability OOF blend: 0.94929 AUC.
- Race-grouped CatBoost guardrail: 0.91972 AUC.
- Chronological last-year CatBoost guardrail: 0.90157 AUC.

## Leakage decisions
`id` was excluded because it is contiguous and separates train from test. Features use current-row data only; no target encodings, future aggregates, or external augmentation were used.

## Submission checks
- Rows: 188165
- IDs match sample submission order: yes
- Probabilities finite and within [0, 1]: yes
- Submission: `DS_Agent/submission_catboost_engineered.csv`
- Refit runtime seconds: 855.59
