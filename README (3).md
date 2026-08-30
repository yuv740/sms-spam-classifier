# SMS Spam Classifier

A binary text classifier that distinguishes **spam** from legitimate (**ham**) SMS
messages, built as an NLP course project. The pipeline combines TF-IDF text
features with four engineered numeric features and a Multinomial Naive Bayes model,
tuned with grid search and 5-fold cross-validation.

## Results

| Metric | Value |
|---|---|
| Accuracy | **97.49%** |
| Spam precision | 0.935 |
| Spam recall | 0.872 |
| Dataset | 5,572 labeled SMS messages |

## What's inside

- **Preprocessing** — lowercasing, punctuation removal, English stop-word filtering.
- **Feature engineering** — TF-IDF (top 1,000 terms) plus four hand-built features:
  message length, digit count, currency-symbol presence, and URL presence.
- **Model** — Multinomial Naive Bayes, optimized over `alpha` and `fit_prior`
  via `GridSearchCV` with 5-fold cross-validation.
- **Evaluation** — classification report, feature-importance (log-probability)
  breakdown, and a confusion matrix.
- **From-scratch implementation** — a NumPy-only `CustomMultinomialNB` that is
  run and verified to match scikit-learn's predictions on the same feature matrix.

## Setup

```bash
pip install -r requirements.txt
```

Place the dataset CSV (`SPAM text message 20170820 - Data.csv`, columns
`Category` and `Message`) in the same folder as the notebook, then open and run
`NLP_Spam_Classifier.ipynb` top to bottom. The dataset originates from the
public SMS Spam Collection on Kaggle.

## Notes & possible improvements

The numeric features and the TF-IDF values currently share one feature matrix
without scaling. Because their ranges differ by orders of magnitude, the raw
counts carry disproportionate weight under Naive Bayes. A natural next step is to
scale the numeric block (e.g. via a `ColumnTransformer`) and compare the effect
on precision/recall — a small experiment that isolates each feature group's
real contribution.
