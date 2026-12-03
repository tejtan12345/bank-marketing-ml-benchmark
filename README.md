# Bank Marketing: Nine-Model Predictive Benchmark

Predict whether a telephone marketing contact will subscribe to a term deposit using information available before the outcome of the call. The study compares nine ML algorithms, explores distributions and data quality, and selects a champion on an earlier validation period before evaluating later contacts.

## Results

![Validation leaderboard](reports/leaderboard.svg)

| Algorithm | Validation average precision |
|---|---:|
| Gaussian Naive Bayes | **0.1835** |
| SGD logistic regression | 0.1295 |
| K-nearest neighbors | 0.1127 |
| Extra Trees | 0.1113 |
| AdaBoost | 0.1111 |
| Random Forest | 0.1096 |
| Decision Tree | 0.0985 |
| Histogram Gradient Boosting | 0.0963 |
| Logistic Regression | 0.0960 |

Baseline validation prevalence was 10.87%. Gaussian Naive Bayes was selected before examining test predictions. The later test period had **8,030 contacts**, 2,490 subscriptions, and a 31.01% baseline prevalence. The selected model achieved:

| Average precision | ROC AUC | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.4261 | 0.6326 | 45.0% | 69.2% | 0.5450 |

At its validation-selected threshold, the model flagged 3,833 contacts, including 1,723 actual subscribers and 2,110 false alerts. The higher test average precision partly reflects greater subscription prevalence. Performance must be monitored as the contact population changes.

![Holdout PR curve](reports/holdout_pr.svg)

## Exploratory data analysis

The source contains 41,188 chronological records and 21 columns. The workflow removes 2,021 repeated feature profiles across partitions, treats unknown category strings as missing values, and excludes call duration because it is unavailable before the call ends. The default-credit field has 8,597 unknown values, and education has 1,731.

![Data quality and prevalence](reports/eda.svg)
![Numeric feature distributions](reports/distributions.svg)
![Correlation heatmap](reports/correlations.svg)
![Category and outcome comparisons](reports/category_outcomes.svg)

<details>
<summary>Model-selection protocol and assumptions</summary>

Use the first 60% of source order for training, next 20% for validation, and final 20% for testing, retaining only the earliest occurrence of each feature profile. Fit each model's imputation, one-hot encoding and scaling on its training set. Compare all nine candidates on validation average precision, select each threshold by validation F1, and evaluate only the winner on the test period. Hyperparameters are fixed and the study does not identify a global optimum. Data contains no customer ID, so repeated contacts for one individual cannot be reliably separated. Category rates are descriptive associations. Operational use would require fresh data and appropriate customer safeguards.

</details>

## Reproduce

Use Python 3.12 or later. Download the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), attributed to Moro, Rita and Cortez, CC BY 4.0. Use the original bank.zip or extract bank-additional-full.csv.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python benchmark.py bank.zip --output reports
```

[Raw metrics and EDA summaries](reports/results.json).
