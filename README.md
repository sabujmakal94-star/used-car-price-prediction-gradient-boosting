# Used Car Price Prediction using Gradient Boosting Regressor

> **Data Science Masterclass — Project 5**

Predicting used car listing prices using **Gradient Boosting Regression (`GradientBoostingRegressor`)**, comparing squared-error vs robust Huber loss, running `GridSearchCV` hyperparameter tuning, and diagnosing train/test staged MSE deviance curves.

## Dataset Overview
- **File:** `data/used_car_listings.csv` (3,000 car listings, 14 attributes)
- **Target:** `price_lakhs` (INR Lakhs)
- **Features:** `brand`, `body_type`, `car_age`, `km_driven`, `fuel_type`, `transmission`, `owner_count`, `city_tier`, `service_history`, `warranty_active`, `engine_cc`, `power_bhp`, `mileage_kmpl`

## Verified Model Results

- **Best Hyperparameters:** `n_estimators = 350`, `learning_rate = 0.07`, `max_depth = 4`, `subsample = 0.85`
- **4-Fold CV R²:** `0.98081`
- **Top 5 Features:** `car_age`, `brand_Audi`, `km_driven`, `brand_Maruti`, `brand_Toyota`

| Model | Test RMSE (Lakhs) | Test MAE (Lakhs) | MAPE (%) | Test R² |
|---|---:|---:|---:|---:|
| Baseline GBR (Squared Error) | 1.0256 | 0.5970 | 11.16% | 0.97213 |
| Robust GBR (Huber Loss) | 1.3425 | 0.5140 | 7.77% | 0.95225 |
| **Tuned GBR (GridSearchCV)** | **0.8314** | **0.4199** | **6.99%** | **0.98169** |

## Visualizations

![Deviance Curve and Feature Importance](outputs/deviance_and_importance.png)
![Actual vs Predicted and Residuals](outputs/actual_vs_predicted_residuals.png)

## Project Structure

```text
├── data/used_car_listings.csv
├── notebooks/used_car_gradient_boosting.ipynb
├── outputs/
│   ├── metrics.json
│   ├── feature_importance.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
