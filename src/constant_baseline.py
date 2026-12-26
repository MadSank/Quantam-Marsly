"""How do the Mars models compare with a guess that never looks at the image?

    python -m src.constant_baseline

The guess for a test site is the average of the three sites that fold trained on. It uses the saved
predictions of the primary 15-run evaluation and changes none of them. RMSE per site, averaged over
seeds, then over the five sites, as in the reported results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("runs/pipeline_repair_audit/retraining_seedset")
TARGETS = ["mean_slope_5m", "roughness_m", "hazard_fraction"]
MODELS = {"CNN": "model1_resnet18", "CNN_QCNN": "model2_qcnn"}


def rmse(truth, guess):
    ok = np.isfinite(truth) & np.isfinite(guess)
    return float(np.sqrt(np.mean((truth[ok] - guess[ok]) ** 2)))


def per_site(root: Path = ROOT) -> pd.DataFrame:
    folds = sorted((root / "runs" / MODELS["CNN"]).glob("fold_*_seed_*"))
    tests = {f.name: pd.read_parquet(f / "test_predictions.parquet") for f in folds}
    truth = pd.concat(tests.values()).drop_duplicates("tile_id")
    rows = []
    for fold in folds:
        test = tests[fold.name]
        site = test["image_id"].iloc[0]
        held_out = {site, *pd.read_parquet(fold / "validation_predictions.parquet")["image_id"].unique()}
        train = truth[~truth["image_id"].isin(held_out)]
        assert train["image_id"].nunique() == 3 and test["image_id"].nunique() == 1
        for target in TARGETS:
            y = test[f"true_{target}"].to_numpy(float)
            row = {"site": site, "seed": int(test["seed"].iloc[0]), "target": target,
                   "constant": rmse(y, np.full(len(y), np.nanmean(train[f"true_{target}"])))}
            for name, folder in MODELS.items():
                p = pd.read_parquet(root / "runs" / folder / fold.name / "test_predictions.parquet")
                row[name] = rmse(p[f"true_{target}"].to_numpy(float), p[f"pred_{target}"].to_numpy(float))
            rows.append(row)
    return pd.DataFrame(rows).groupby(["target", "site"])[["CNN", "CNN_QCNN", "constant"]].mean().reset_index()


def compare(sites: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        s = sites[sites["target"] == target]
        for name in MODELS:
            d = (s[name] - s["constant"]).to_numpy()
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"target": target, "model": name, "RMSE": s[name].mean(), "constant_RMSE": s["constant"].mean(),
                         "difference": d.mean(), "t95_low": d.mean() - half, "t95_high": d.mean() + half,
                         "sites_better_than_constant": int((d < 0).sum()), "n_sites": len(d)})
    return pd.DataFrame(rows)


def main() -> None:
    sites = per_site()
    table = compare(sites)
    sites.to_csv(ROOT / "metrics" / "constant_baseline_per_site.csv", index=False)
    table.to_csv(ROOT / "metrics" / "constant_baseline_comparison.csv", index=False)
    print(sites.round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
