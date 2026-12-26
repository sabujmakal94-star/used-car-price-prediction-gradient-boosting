from pathlib import Path
from src.train import run_pipeline


def test_used_car_gbr_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["tuned_gbr_metrics"]["r2"] >= 0.91
    assert results["tuned_gbr_metrics"]["rmse"] <= results["baseline_gbr_metrics"]["rmse"] + 0.2

    for fname in [
        "metrics.json",
        "feature_importance.csv",
        "deviance_and_importance.png",
        "actual_vs_predicted_residuals.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
