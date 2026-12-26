"""Used Car Price Prediction using Gradient Boosting Regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "used_car_listings.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["price_lakhs"])
    y = df["price_lakhs"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    # 1. Baseline GBR (squared_error) vs Robust Huber GBR
    gbr_base = Pipeline([("prep", prep), ("gbr", GradientBoostingRegressor(random_state=42))])
    gbr_base.fit(X_train, y_train)
    base_metrics = evaluate_regression(y_test.to_numpy(), gbr_base.predict(X_test))

    gbr_huber = Pipeline(
        [("prep", prep), ("gbr", GradientBoostingRegressor(loss="huber", n_estimators=250, learning_rate=0.06, max_depth=4, random_state=42))]
    )
    gbr_huber.fit(X_train, y_train)
    huber_metrics = evaluate_regression(y_test.to_numpy(), gbr_huber.predict(X_test))

    # 2. GridSearchCV tuning
    tune_pipe = Pipeline([("prep", prep), ("gbr", GradientBoostingRegressor(random_state=42))])
    param_grid = {
        "gbr__n_estimators": [200, 350],
        "gbr__learning_rate": [0.04, 0.07],
        "gbr__max_depth": [3, 4, 5],
        "gbr__subsample": [0.85, 1.0],
    }
    grid = GridSearchCV(tune_pipe, param_grid=param_grid, cv=4, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    tuned_pred = best_model.predict(X_test)
    tuned_metrics = evaluate_regression(y_test.to_numpy(), tuned_pred)

    # Compute staged train vs test deviance for diagnostic plot
    prep_fitted = best_model.named_steps["prep"]
    gbr_fitted = best_model.named_steps["gbr"]
    X_tr_enc = prep_fitted.transform(X_train)
    X_te_enc = prep_fitted.transform(X_test)
    train_deviance = [mean_squared_error(y_train, p) for p in gbr_fitted.staged_predict(X_tr_enc)]
    test_deviance = [mean_squared_error(y_test, p) for p in gbr_fitted.staged_predict(X_te_enc)]

    feat_names = [n.replace("num__", "").replace("cat__", "") for n in prep_fitted.get_feature_names_out()]
    imp_df = pd.DataFrame({"feature": feat_names, "importance": gbr_fitted.feature_importances_}).sort_values(
        "importance", ascending=False
    )
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # Plot 1: Staged Boosting Deviance & Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rounds = np.arange(1, len(train_deviance) + 1)
    axes[0].plot(rounds, train_deviance, label="Train MSE", linewidth=2)
    axes[0].plot(rounds, test_deviance, label="Test MSE", linewidth=2)
    axes[0].set_title("Gradient Boosting Staged MSE Deviance Curve")
    axes[0].set_xlabel("Boosting Iterations")
    axes[0].set_ylabel("Mean Squared Error")
    axes[0].legend()

    top_imp = imp_df.head(12).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#1f77b4")
    axes[1].set_title("Top 12 Gradient Boosting Feature Importances")
    axes[1].set_xlabel("Relative Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "deviance_and_importance.png", dpi=150)
    plt.close(fig)

    # Plot 2: Actual vs Predicted & Residuals
    residuals = y_test.to_numpy() - tuned_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, tuned_pred, alpha=0.55, color="#2ca02c", edgecolor="white", linewidth=0.3)
    lims = [min(y_test.min(), tuned_pred.min()), max(y_test.max(), tuned_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.6)
    axes[0].set_title(f"Gradient Boosting Actual vs Predicted (R² = {tuned_metrics['r2']:.4f})")
    axes[0].set_xlabel("Actual Price (Lakhs)")
    axes[0].set_ylabel("Predicted Price (Lakhs)")

    sns.histplot(residuals, bins=28, kde=True, color="#ff7f0e", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_title("Residual Distribution (Test Set)")
    axes[1].set_xlabel("Residual (Lakhs)")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "best_params": grid.best_params_,
        "cv_best_r2": round(float(grid.best_score_), 5),
        "baseline_gbr_metrics": base_metrics,
        "huber_gbr_metrics": huber_metrics,
        "tuned_gbr_metrics": tuned_metrics,
        "top_5_features": imp_df.head(5)["feature"].tolist(),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
