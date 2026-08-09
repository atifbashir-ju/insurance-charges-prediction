# Medical Insurance Charges Prediction

Predicts individual medical insurance charges from demographic and health
attributes using regression models, with EDA, feature engineering, model
comparison, cross-validation, and hyperparameter tuning.

## Dataset

`insurance.csv` — 1,338 records with the following columns:

| Column | Description |
|---|---|
| age | Age of primary beneficiary |
| sex | Male / female |
| bmi | Body mass index |
| children | Number of dependents covered |
| smoker | Smoking status |
| region | US residential region |
| charges | Individual medical costs billed (target) |

## Approach

1. **EDA** — distributions, boxplots, correlation heatmap
2. **Cleaning** — duplicate removal, encoding categorical variables
3. **Feature engineering** — BMI category buckets (Underweight / Normal /
   Overweight / Obese)
4. **Feature selection** — Pearson correlation + Chi-square test
5. **Train/test split before scaling** to avoid data leakage
6. **Model comparison** — Linear Regression, Random Forest, Gradient
   Boosting, XGBoost
7. **Cross-validation + hyperparameter tuning** (RandomizedSearchCV)
8. **Diagnostics** — predicted vs actual plot, residual plot, feature
   importance
9. **Model persisted** with `joblib` for reuse

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | ~6000 | ~4300 | 0.80 |
| Random Forest | ~4860 | ~2765 | 0.87 |
| Gradient Boosting | ~4290 | ~2493 | 0.90 |
| Tuned XGBoost | ~4270 | ~2490 | 0.90 |

Smoker status, age, and BMI (particularly obesity) are the strongest
predictors of insurance charges.

## Project Structure

```
.
├── insurance.csv                      # dataset
├── insurance_charges_prediction.ipynb # main notebook
├── requirements.txt                   # dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook insurance_charges_prediction.ipynb
```

## Author

Atif Bashir — [GitHub](https://github.com/atifbashir-ju) ·
[LinkedIn](https://www.linkedin.com/in/atif-bashir-350488397)
