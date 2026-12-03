"""Independent calculations on exported predictions, counts, selection, and clustering.

This checker was also AI-assisted; it is not an independent human audit.
See ../AI_USE.md for attribution and execution provenance.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.run_experiment import FEATURES, FORBIDDEN, MODEL_ORDER, FOLDS, load_data, duration_minutes, tags

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def verify():
    checks = []
    def check(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    data, audit = load_data()
    check(audit["raw_rows"] == 24905 and len(data) == 15684, "Pinned source and eligible row counts")
    check(audit["raw_rows"] == len(data)+audit["missing_score"]+audit["scored_missing_year"], "Every excluded row is accounted for")
    check(len(data) >= 10000 and len(FEATURES) >= 5, "Assignment sample and feature minimums")
    check(not set(FEATURES) & set(FORBIDDEN), "Outcome, engagement, identity, and text excluded from predictors")
    check(duration_minutes("1 hr 30 min") == 90 and duration_minutes("30 sec") == .5 and np.isnan(duration_minutes("Unknown")), "Duration parsing handles hours, minutes, seconds, and missing values")
    check(tags("Action, Award Winning, Action") == ["Action"], "Post-release award tag excluded and tags deduplicated")
    dev, test = data[data.split == "development"], data[data.split == "test"]
    check(dev.release_year.max() < test.release_year.min(), "Development and test release-year separation")
    check(not set(dev.anime_id) & set(test.anime_id), "No duplicated anime identifiers across splits")
    manifest = pd.read_csv(R / "split_manifest.csv")
    check(manifest.anime_id.tolist() == data.anime_id.tolist(), "Saved split matches the source rows")
    folds = pd.read_csv(R / "folds.csv")
    for row, (end, start, stop) in zip(folds.itertuples(), FOLDS):
        check(row.train_rows == (dev.release_year <= end).sum() and row.valid_rows == dev.release_year.between(start, stop).sum() and end < start <= stop <= 2019,
              f"Validation fold {row.fold} counts and boundaries")
    cv = pd.read_csv(R / "cv_folds.csv")
    check(len(cv) == 36 and (cv.groupby("candidate_id").size() == 3).all(), "All 12 configurations have three validation results")
    ranking = cv.groupby(["candidate_id", "model"]).RMSE.mean().reset_index().sort_values(["RMSE", "candidate_id"])
    selection = json.loads((R / "model_selection.json").read_text())
    check(selection["selected_model"] == ranking.iloc[0].model and not selection["test_used_for_selection"], "Selected family follows validation RMSE")
    summary = pd.read_csv(R / "cv_summary.csv")
    for row in summary.itertuples():
        local = ranking[ranking.model == row.model].iloc[0]
        check(local.candidate_id == row.candidate_id and np.isclose(local.RMSE, row.CV_RMSE_mean), f"Best validation configuration: {row.model}")
    pred = pd.read_csv(R / "test_predictions.csv")
    check(pred.anime_id.tolist() == test.anime_id.tolist() and np.allclose(pred.Score, test.Score), "Test predictions align with true outcomes")
    recorded = pd.read_csv(R / "test_metrics.csv").set_index("model")
    truth = pred.Score.to_numpy()
    for name in MODEL_ORDER:
        values = pred[name].to_numpy()
        error = values-truth
        independent = {"MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error**2)),
                       "R2": 1-np.sum(error**2)/np.sum((truth-truth.mean())**2), "bias": error.mean()}
        check(np.isfinite(values).all() and ((values >= 1) & (values <= 10)).all(), f"Finite, bounded predictions: {name}")
        check(all(np.isclose(recorded.loc[name, key], val, rtol=1e-10, atol=1e-10) for key,val in independent.items()), f"Independently recomputed metrics: {name}")
    check(np.allclose(pred["Training mean"], dev.Score.mean()), "Baseline uses only development targets")
    cluster = pd.read_csv(R / "cluster_assignments.csv")
    profile = pd.read_csv(R / "cluster_profiles.csv")
    info = json.loads((R / "clustering_summary.json").read_text())
    choices = pd.read_csv(R / "cluster_selection.csv")
    best_k = int(choices.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
    check(best_k == info["selected_k"] and not info["target_used_for_fit_or_selection"] and "Score" not in info["features"], "Cluster selection uses content and silhouette")
    check(cluster.anime_id.tolist() == data.anime_id.tolist() and cluster.cluster.nunique() == best_k, "Cluster coverage and selected cluster count")
    check(profile.development_n.sum() == len(dev) and profile.test_n.sum() == len(test), "Cluster profile totals match both splits")
    projection = pd.read_csv(R / "cluster_projection.csv")
    check(len(projection) == len(data) and np.isfinite(projection[["PC1", "PC2"]].to_numpy()).all(), "Finite two-dimensional projection for every analyzed title")
    neighbors = pd.read_csv(R / "similar_anime.csv")
    check(len(neighbors) == 15 and not (neighbors.anchor_id == neighbors.neighbor_id).any(), "Five distinct non-self neighbors per anchor")
    mapping = cluster.set_index("anime_id").cluster
    check(all(mapping.loc[row.anchor_id] == mapping.loc[row.neighbor_id] == row.cluster for row in neighbors.itertuples()), "Neighbors belong to the anchor's content cluster")
    check(all(group.distance.is_monotonic_increasing and group.neighbor_id.nunique() == 5 for _,group in neighbors.groupby("anchor_id")), "Nearest examples are ordered and unique within each anchor")
    result = {"status": "passed", "checks_passed": len(checks), "checks": checks}
    (R / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
