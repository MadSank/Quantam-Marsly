"""The constant-guess comparison must agree with the reported results it sits beside."""

import pandas as pd
import pytest

from src.constant_baseline import MODELS, ROOT, TARGETS, per_site


@pytest.mark.skipif(not (ROOT / "runs").exists(), reason="saved Mars predictions not present")
def test_model_errors_match_the_reported_table():
    sites = per_site()
    reported = pd.read_csv(ROOT / "metrics" / "fixed_threshold_aggregate.csv").set_index(["model", "metric"])["mean_site_metric"]
    assert sites["site"].nunique() == 5
    for target in TARGETS:
        for model in MODELS:
            mine = sites.loc[sites["target"] == target, model].mean()
            assert mine == pytest.approx(reported[(model, f"RMSE_{target}")], rel=1e-6)
