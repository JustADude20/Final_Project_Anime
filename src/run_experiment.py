"""Reproducible anime rating regression and content clustering (Python 3.12).

Run from any directory: python src/run_experiment.py
The release-year holdout evaluates transfer to newer titles, not an as-of-time forecast.
AI-assisted implementation and execution; see ../AI_USE.md for attribution.
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/anime-dataset-2023.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SOURCE_URL = "https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/dbdmobile/myanimelist-dataset/anime-dataset-2023.csv"
RAW_SHA256 = "60fbcd6772f0bdad1bad1824486a6a87d0df1e69a6323f8d9eca6c8bc7218115"
SEED = 42
NUMERIC = ["log_episodes", "log_duration", "release_year"]
CATEGORICAL = ["Type", "Source", "Rating"]
FEATURES = NUMERIC + CATEGORICAL + ["Genres", "Studios"]
FORBIDDEN = ["Score", "Rank", "Popularity", "Favorites", "Members", "Scored By", "anime_id", "Name", "Synopsis", "Image URL"]
MODEL_ORDER = ["Training mean", "Ridge", "Random forest", "Gradient boosting"]
FOLDS = [(2010, 2011, 2013), (2013, 2014, 2016), (2016, 2017, 2019)]


def save_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def ensure_data():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "AnimeAcademicProject/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        RAW.write_bytes(archive.read("anime-dataset-2023.csv"))
    checksum = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if checksum != RAW_SHA256:
        raise ValueError("Dataset checksum differs from the verified snapshot. Do not mix dataset versions.")


def tags(value):
    if pd.isna(value) or str(value).strip().lower() in {"", "unknown", "nan"}:
        return ["Unknown"]
    values = sorted(set(v.strip() for v in str(value).split(",") if v.strip() and v.strip() != "Award Winning"))
    return values or ["Unknown"]


class TagEncoder(TransformerMixin, BaseEstimator):
    """Training-only vocabulary; collapsed rare/unseen tags get an explicit column."""
    def __init__(self, min_count=1, max_tags=None):
        self.min_count = min_count
        self.max_tags = max_tags

    @staticmethod
    def values(X):
        return np.asarray(X, dtype=object).reshape(-1)

    def fit(self, X, y=None):
        counts = Counter(t for v in self.values(X) for t in tags(v))
        ordered = sorted((t for t, n in counts.items() if n >= self.min_count and t != "Unknown"),
                         key=lambda t: (-counts[t], t))
        if self.max_tags is not None:
            ordered = ordered[:self.max_tags]
        self.vocabulary_ = sorted(ordered) + ["Unknown", "Other_or_unseen"]
        self.lookup_ = {t: i for i, t in enumerate(self.vocabulary_)}
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        values = self.values(X)
        matrix = np.zeros((len(values), len(self.vocabulary_)), dtype=np.float64)
        for row, value in enumerate(values):
            for tag in tags(value):
                matrix[row, self.lookup_.get(tag, self.lookup_["Other_or_unseen"])]=1
        return matrix

    def get_feature_names_out(self, input_features=None):
        prefix = str(input_features[0]) if input_features is not None else "tag"
        return np.asarray([f"{prefix}_{tag}" for tag in self.vocabulary_], dtype=object)


class ClipScaled(TransformerMixin, BaseEstimator):
    """Bound the influence of extreme numeric values in Euclidean clustering only."""
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.clip(X, -3, 3)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def duration_minutes(value):
    text = str(value).lower()
    hours = re.search(r"([\d.]+)\s*hr", text)
    minutes = re.search(r"([\d.]+)\s*min", text)
    seconds = re.search(r"([\d.]+)\s*sec", text)
    if not any([hours, minutes, seconds]):
        return np.nan
    total = (float(hours.group(1))*60 if hours else 0) + (float(minutes.group(1)) if minutes else 0) + (float(seconds.group(1))/60 if seconds else 0)
    return total if total > 0 else np.nan


def load_data():
    ensure_data()
    raw = pd.read_csv(RAW)
    df = raw.copy()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["release_year"] = pd.to_numeric(df["Aired"].str.extract(r"((?:18|19|20)\d{2})", expand=False), errors="coerce")
    df["episodes"] = pd.to_numeric(df["Episodes"], errors="coerce").where(lambda s: s > 0)
    df["duration_minutes"] = df["Duration"].map(duration_minutes)
    df["log_episodes"] = np.log1p(df["episodes"])
    df["log_duration"] = np.log1p(df["duration_minutes"])
    for col in CATEGORICAL + ["Genres", "Studios"]:
        df[col] = df[col].fillna("Unknown").replace({"UNKNOWN": "Unknown", "": "Unknown"})
    df["Genres"] = df["Genres"].map(lambda s: ", ".join(tags(s)))
    audit = {
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "duplicate_ids": int(raw.anime_id.duplicated().sum()),
        "missing_score": int(df.Score.isna().sum()),
        "scored_missing_year": int((df.Score.notna() & df.release_year.isna()).sum()),
        "sha256": RAW_SHA256, "source_url": SOURCE_URL,
        "source_version": 5, "source_updated": "2023-07-28", "download_date": "2026-12-02",
        "predictors": FEATURES, "excluded_predictors": FORBIDDEN,
        "award_winning_removed_rows": int(raw.Genres.str.contains("Award Winning", na=False).sum()),
    }
    df = df.loc[df.Score.notna() & df.release_year.notna()].copy()
    df["release_year"] = df.release_year.astype(int)
    df = df.sort_values(["release_year", "anime_id"]).reset_index(drop=True)
    df["split"] = np.where(df.release_year <= 2019, "development", "test")
    audit.update({"analysis_rows": len(df), "development_rows": int((df.split == "development").sum()),
                  "test_rows": int((df.split == "test").sum()), "year_min": int(df.release_year.min()),
                  "year_max": int(df.release_year.max()), "source_feature_count": len(FEATURES),
                  "missing_predictors": {col: int(df[col].isna().sum() if col in NUMERIC else df[col].eq("Unknown").sum()) for col in FEATURES}})
    assert len(df) >= 10000 and len(FEATURES) >= 5
    assert not df.anime_id.duplicated().any()
    return df, audit


def preprocess(cluster=False):
    numeric = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if cluster:
        numeric.append(("clip", ClipScaled()))
    genre = Pipeline([("tags", TagEncoder()), ("norm", Normalizer())]) if cluster else TagEncoder()
    transformers = [("numeric", Pipeline(numeric), NUMERIC),
                    ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
                    ("genres", genre, ["Genres"])]
    if not cluster:
        transformers.append(("studios", TagEncoder(min_count=10, max_tags=120), ["Studios"]))
    weights = {"genres": 1.5, "categorical": 1/np.sqrt(3), "numeric": 0.6/np.sqrt(3)} if cluster else None
    return ColumnTransformer(transformers, transformer_weights=weights, remainder="drop", verbose_feature_names_out=True)


def make_pipeline(model, params):
    if model == "Training mean":
        estimator = DummyRegressor(strategy="mean")
    elif model == "Ridge":
        estimator = Ridge(**params)
    elif model == "Random forest":
        estimator = RandomForestRegressor(n_estimators=200, max_features=0.8, n_jobs=2, random_state=SEED, **params)
    elif model == "Gradient boosting":
        estimator = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06,
                    min_samples_leaf=20, early_stopping=False, random_state=SEED, **params)
    else:
        raise ValueError(model)
    return Pipeline([("preprocess", preprocess()), ("model", estimator)])


def metrics(y, predictions):
    y, predictions = np.asarray(y), np.asarray(predictions)
    return {"MAE": float(mean_absolute_error(y, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y, predictions))),
            "R2": float(r2_score(y, predictions)), "bias": float(np.mean(predictions-y))}


def candidates():
    return [("Training mean", {})] + [("Ridge", {"alpha": a}) for a in (1.0, 10.0, 100.0)] + [
        ("Random forest", {"max_depth": depth, "min_samples_leaf": leaf}) for depth in (12, None) for leaf in (2, 8)
    ] + [("Gradient boosting", {"max_leaf_nodes": leaves, "l2_regularization": l2}) for leaves in (15, 31) for l2 in (1.0, 10.0)]


def run_regression(df):
    dev = df.loc[df.split == "development"].copy()
    test = df.loc[df.split == "test"].copy()
    fold_info = []
    for i, (end, start, stop) in enumerate(FOLDS, 1):
        fold_info.append({"fold": i, "train_end": end, "valid_start": start, "valid_end": stop,
                          "train_rows": int((dev.release_year <= end).sum()),
                          "valid_rows": int(dev.release_year.between(start, stop).sum())})
    pd.DataFrame(fold_info).to_csv(RESULTS / "folds.csv", index=False)
    rows = []
    for candidate_id, (name, params) in enumerate(candidates()):
        start_time = time.perf_counter()
        for i, (end, start, stop) in enumerate(FOLDS, 1):
            tr = dev.loc[dev.release_year <= end]
            va = dev.loc[dev.release_year.between(start, stop)]
            pipeline = make_pipeline(name, params)
            pipeline.fit(tr[FEATURES], tr.Score)
            pred = np.clip(pipeline.predict(va[FEATURES]), 1, 10)
            rows.append({"candidate_id": candidate_id, "model": name, "params": json.dumps(params, sort_keys=True),
                         "fold": i, **metrics(va.Score, pred)})
        print(f"CV {candidate_id+1}/12 {name} {params}: {time.perf_counter()-start_time:.1f}s", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "cv_folds.csv", index=False)
    ranking = cv.groupby(["candidate_id", "model", "params"], sort=False).agg(CV_RMSE_mean=("RMSE", "mean"),
              CV_RMSE_sd=("RMSE", "std"), CV_MAE_mean=("MAE", "mean")).reset_index()
    ranking = ranking.sort_values(["CV_RMSE_mean", "candidate_id"])
    ranking.to_csv(RESULTS / "cv_candidates.csv", index=False)
    chosen = ranking.drop_duplicates("model").set_index("model").loc[MODEL_ORDER].reset_index()
    chosen.to_csv(RESULTS / "cv_summary.csv", index=False)
    winner = ranking.iloc[0]["model"]
    selection = {"selected_model": winner, "selection_metric": "unweighted mean of three release-year CV RMSEs",
                 "chosen_params": {row.model: json.loads(row.params) for row in chosen.itertuples()},
                 "test_used_for_selection": False}
    save_json("model_selection.json", selection)  # Persisted BEFORE any test predictions.
    training, scores, models = [], [], {}
    predictions = test[["anime_id", "Name", "English name", "release_year", "Type", "Score"]].copy()
    for name in MODEL_ORDER:
        pipeline = make_pipeline(name, selection["chosen_params"][name])
        pipeline.fit(dev[FEATURES], dev.Score)
        models[name] = pipeline
        train_pred = np.clip(pipeline.predict(dev[FEATURES]), 1, 10)
        test_pred = np.clip(pipeline.predict(test[FEATURES]), 1, 10)
        predictions[name] = test_pred
        training.append({"model": name, **metrics(dev.Score, train_pred)})
        scores.append({"model": name, **metrics(test.Score, test_pred)})
        print(f"FINAL {name}: {scores[-1]}", flush=True)
    pd.DataFrame(training).to_csv(RESULTS / "training_metrics.csv", index=False)
    pd.DataFrame(scores).to_csv(RESULTS / "test_metrics.csv", index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv", index=False)
    fitted = models[winner]
    selected_pred = predictions[winner].to_numpy()
    group_masks = [("All test titles", np.ones(len(test), dtype=bool))]
    group_masks += [(f"Type: {value}", test.Type.eq(value).to_numpy()) for value in sorted(test.Type.unique())]
    group_masks += [("Actual score < 5", (test.Score < 5).to_numpy()),
                    ("Actual score 5 to < 8", test.Score.between(5, 8, inclusive="left").to_numpy()),
                    ("Actual score >= 8", (test.Score >= 8).to_numpy()),
                    ("Unknown studio", test.Studios.eq("Unknown").to_numpy()),
                    ("Known studio", test.Studios.ne("Unknown").to_numpy())]
    errors = [{"group": label, "n": int(mask.sum()), **metrics(test.Score.to_numpy()[mask], selected_pred[mask])}
              for label, mask in group_masks if mask.sum() >= 2]
    pd.DataFrame(errors).to_csv(RESULTS / "error_groups.csv", index=False)
    diagnostic = predictions.copy()
    diagnostic["absolute_error"] = np.abs(selected_pred-test.Score.to_numpy())
    diagnostic.sort_values("absolute_error", ascending=False).head(20).to_csv(RESULTS / "largest_errors.csv", index=False)

    # Permute whole source fields, not separate dummy columns. This is diagnostic only.
    rng = np.random.default_rng(SEED)
    base_rmse = metrics(test.Score, selected_pred)["RMSE"]
    importance = []
    for col in FEATURES:
        changes = []
        for repeat in range(8):
            changed = test[FEATURES].copy()
            changed[col] = rng.permutation(changed[col].to_numpy())
            changes.append(metrics(test.Score, np.clip(fitted.predict(changed), 1, 10))["RMSE"]-base_rmse)
        importance.append({"feature": col, "RMSE_increase_mean": float(np.mean(changes)), "RMSE_increase_sd": float(np.std(changes, ddof=1))})
    pd.DataFrame(importance).sort_values("RMSE_increase_mean", ascending=False).to_csv(RESULTS / "permutation_importance.csv", index=False)

    # Paired title bootstrap; franchise dependence is not modeled, so intervals are descriptive.
    rng = np.random.default_rng(SEED+1)
    boot = {"resamples": 2000, "unit": "title", "franchise_dependence_accounted_for": False, "comparisons": []}
    actual = test.Score.to_numpy()
    samples = rng.integers(0, len(test), size=(2000, len(test)))
    selected_mse = (selected_pred-actual)**2
    selected_rmse = np.sqrt(selected_mse[samples].mean(axis=1))
    boot["selected_RMSE_CI95"] = np.quantile(selected_rmse, [.025, .975]).tolist()
    for name in MODEL_ORDER:
        if name == winner:
            continue
        other_rmse = np.sqrt(((predictions[name].to_numpy()-actual)**2)[samples].mean(axis=1))
        difference = selected_rmse-other_rmse
        boot["comparisons"].append({"other_model": name, "selected_minus_other_RMSE": float(np.sqrt(selected_mse.mean())-metrics(actual, predictions[name])["RMSE"]),
                                    "CI95": np.quantile(difference, [.025, .975]).tolist()})
    save_json("bootstrap.json", boot)
    selection["encoded_feature_count"] = int(fitted.named_steps["preprocess"].transform(dev[FEATURES].iloc[:1]).shape[1])
    save_json("regression_summary.json", selection)
    return models, predictions


def run_clustering(df):
    dev_mask = df.split.eq("development").to_numpy()
    prep = preprocess(cluster=True)
    Z_dev = prep.fit_transform(df.loc[dev_mask, FEATURES])
    Z_all = prep.transform(df[FEATURES])
    rng = np.random.default_rng(SEED)
    sample_indices = np.sort(rng.choice(len(Z_dev), size=min(3000, len(Z_dev)), replace=False))
    rows, fitted = [], {}
    for k in range(3, 9):
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED, algorithm="lloyd")
        labels = model.fit_predict(Z_dev)
        score = silhouette_score(Z_dev[sample_indices], labels[sample_indices])
        fitted[k] = model
        rows.append({"k": k, "silhouette": float(score), "inertia": float(model.inertia_),
                     "smallest_cluster": int(np.bincount(labels).min()), "largest_cluster": int(np.bincount(labels).max())})
        print(f"CLUSTER k={k}, silhouette={score:.4f}", flush=True)
    choice = pd.DataFrame(rows)
    choice.to_csv(RESULTS / "cluster_selection.csv", index=False)
    k = int(choice.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
    model = fitted[k]
    labels = model.predict(Z_all)
    output = df[["anime_id", "Name", "English name", "release_year", "Type", "Genres", "Source", "Rating", "episodes", "duration_minutes", "Score", "split"]].copy()
    output["cluster"] = labels + 1
    output.to_csv(RESULTS / "cluster_assignments.csv", index=False)
    profiles = []
    for label in range(1, k+1):
        group = output.loc[output.cluster == label]
        group_dev = group.loc[group.split == "development"]
        counter = Counter(t for value in group_dev.Genres for t in tags(value))
        genre_list = "; ".join(f"{g} ({n/len(group_dev):.0%})" for g, n in counter.most_common(4))
        profiles.append({"cluster": label, "development_n": len(group_dev), "test_n": int(group.split.eq("test").sum()),
                         "top_genres_development": genre_list, "main_type_development": group_dev.Type.mode().iloc[0],
                         "main_type_fraction": float(group_dev.Type.value_counts(normalize=True).iloc[0]),
                         "median_year_development": float(group_dev.release_year.median()),
                         "median_episodes_development": float(group_dev.episodes.median()),
                         "median_duration_development": float(group_dev.duration_minutes.median()),
                         "mean_score_development": float(group_dev.Score.mean())})
    pd.DataFrame(profiles).to_csv(RESULTS / "cluster_profiles.csv", index=False)
    stability = []
    for seed in (1, 7, 21):
        other = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Z_dev)
        stability.append({"seed": seed, "adjusted_rand_index": float(adjusted_rand_score(model.labels_, other))})
    pca = PCA(n_components=2, svd_solver="full").fit(Z_dev)
    projection = pca.transform(Z_all)
    output["PC1"], output["PC2"] = projection[:, 0], projection[:, 1]
    output[["anime_id", "Name", "English name", "Score", "cluster", "split", "PC1", "PC2"]].to_csv(RESULTS / "cluster_projection.csv", index=False)
    neighbors = []
    for anchor_id in (21, 20, 40748):
        anchor = int(np.flatnonzero(df.anime_id.to_numpy() == anchor_id)[0])
        pool = np.flatnonzero((labels == labels[anchor]) & (np.arange(len(df)) != anchor))
        distances = np.linalg.norm(Z_all[pool]-Z_all[anchor], axis=1)
        order = np.lexsort((df.iloc[pool].anime_id.to_numpy(), distances))[:5]
        for rank, j in enumerate(order, 1):
            candidate = int(pool[j])
            neighbors.append({"anchor_id": anchor_id, "anchor": df.iloc[anchor]["Name"], "rank": rank,
                              "neighbor_id": int(df.iloc[candidate].anime_id), "neighbor": df.iloc[candidate]["Name"],
                              "release_year": int(df.iloc[candidate].release_year), "score": float(df.iloc[candidate].Score),
                              "cluster": int(labels[anchor])+1, "distance": float(distances[j])})
    pd.DataFrame(neighbors).to_csv(RESULTS / "similar_anime.csv", index=False)
    info = {"selected_k": k, "selected_silhouette": float(choice.loc[choice.k == k, "silhouette"].iloc[0]),
            "selection_rows": len(sample_indices), "fit_rows": int(dev_mask.sum()),
            "encoded_feature_count": Z_dev.shape[1], "features": NUMERIC+CATEGORICAL+["Genres"],
            "weights": {"genres_L2_normalized": 1.5, "categorical": float(1/np.sqrt(3)), "numeric_clipped_z": float(0.6/np.sqrt(3))},
            "stability": stability, "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "target_used_for_fit_or_selection": False,
            "neighbor_pool": "scored and dated titles in same assigned cluster; no user histories; same franchise permitted"}
    save_json("clustering_summary.json", info)
    return output, info


def make_figures(df, predictions, cluster_output, cluster_info):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
    dev = df.loc[df.split == "development"]
    palette = ["#8395a7", "#8574c7", "#1d8b91", "#1f4479"]
    def save(name, fig):
        fig.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2))
    axes[0].hist(dev.Score, bins=np.arange(1, 10.25, .25), color="#287f91", edgecolor="white")
    axes[0].set(xlabel="2023 snapshot score", ylabel="Development titles", title="Ratings concentrate near the middle")
    counts = dev.Type.value_counts()
    axes[1].bar(counts.index, counts.values, color="#5c69a6")
    axes[1].set(ylabel="Development titles", title="Formats have uneven representation")
    fig.tight_layout(); save("01_data_overview.png", fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.1))
    eras = pd.cut(dev.release_year, bins=[1900, 1979, 1989, 1999, 2009, 2019], labels=["<=1979", "1980s", "1990s", "2000s", "2010s"])
    values = dev.groupby(eras, observed=False).Score.mean()
    axes[0].bar(values.index.astype(str), values, color="#287f91")
    axes[0].set(ylim=(0, 10), ylabel="Mean score", title="Release eras (development only)")
    cor = dev[["Score", "log_episodes", "log_duration", "release_year"]].corr()
    im = axes[1].imshow(cor, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = ["Score", "log episodes", "log duration", "Year"]
    axes[1].set_xticks(range(4), labels, rotation=25, ha="right"); axes[1].set_yticks(range(4), labels)
    for i in range(4):
        for j in range(4):
            axes[1].text(j, i, f"{cor.iloc[i,j]:.2f}", ha="center", va="center", color="white" if abs(cor.iloc[i,j])>.65 else "black", fontsize=9)
    axes[1].set_title("Pairwise numeric correlations")
    fig.colorbar(im, ax=axes[1], fraction=.045); fig.tight_layout(); save("02_eras_correlations.png", fig)

    scores = pd.read_csv(RESULTS / "test_metrics.csv").set_index("model").loc[MODEL_ORDER]
    cv = pd.read_csv(RESULTS / "cv_summary.csv").set_index("model").loc[MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))
    labels = ["Mean", "Ridge", "Random\nforest", "Gradient\nboosting"]
    axes[0].bar(labels, cv.CV_RMSE_mean, color=palette)
    axes[0].set(title="Selection: release-year validation", ylabel="Mean CV RMSE (score points)")
    axes[1].bar(labels, scores.RMSE, color=palette)
    axes[1].set(title="Final evaluation: 2020–2023 titles", ylabel="Test RMSE (score points)")
    for ax, vals in zip(axes, [cv.CV_RMSE_mean, scores.RMSE]):
        ax.set_ylim(0, max(vals)*1.18)
        for i, value in enumerate(vals): ax.text(i, value+.02, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout(); save("03_model_comparison.png", fig)

    winner = json.loads((RESULTS / "model_selection.json").read_text())["selected_model"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    axes[0].hexbin(predictions.Score, predictions[winner], gridsize=35, mincnt=1, cmap="viridis", extent=(1, 10, 1, 10))
    axes[0].plot([1, 10], [1, 10], "--", color="#b4535a", lw=1.4)
    axes[0].set(xlim=(1, 10), ylim=(1, 10), xlabel="Actual score", ylabel="Predicted score", title=f"{winner}: held-out predictions")
    residual = predictions[winner]-predictions.Score
    axes[1].hist(residual, bins=35, color="#287f91", edgecolor="white")
    axes[1].axvline(0, color="#b4535a", ls="--")
    axes[1].set(xlabel="Predicted minus actual score", ylabel="Test titles", title="Error distribution")
    fig.tight_layout(); save("04_prediction_errors.png", fig)

    importance = pd.read_csv(RESULTS / "permutation_importance.csv").sort_values("RMSE_increase_mean")
    fig, ax = plt.subplots(figsize=(9.8, 3.3))
    labels = {"log_episodes": "Episode count (log)", "log_duration": "Duration (log)", "release_year": "Release year", "Rating": "Age rating"}
    ax.barh([labels.get(x,x) for x in importance.feature], importance.RMSE_increase_mean, xerr=importance.RMSE_increase_sd, color="#287f91", capsize=3)
    ax.axvline(0, color="gray", lw=.8); ax.set(xlabel="Increase in test RMSE when source field is shuffled", title="Permutation importance: diagnostic associations")
    fig.tight_layout(); save("05_feature_importance.png", fig)

    choices = pd.read_csv(RESULTS / "cluster_selection.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.1))
    axes[0].plot(choices.k, choices.silhouette, "o-", color="#287f91")
    axes[0].scatter([cluster_info["selected_k"]], [cluster_info["selected_silhouette"]], color="#c86c54", s=85, zorder=4)
    axes[0].set(xlabel="Number of clusters", ylabel="Silhouette score", title="Selection on 3,000 development titles")
    profile = pd.read_csv(RESULTS / "cluster_profiles.csv")
    axes[1].bar(profile.cluster.astype(str), profile.development_n, label="Development", color="#287f91")
    axes[1].bar(profile.cluster.astype(str), profile.test_n, bottom=profile.development_n, label="Test assignment", color="#99c7c4")
    axes[1].set(xlabel="Cluster", ylabel="Titles", title="Cluster size after assignment"); axes[1].legend(fontsize=8)
    fig.tight_layout(); save("06_cluster_selection.png", fig)

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(cluster_output), size=min(6000, len(cluster_output)), replace=False)
    colors = plt.get_cmap("tab10")
    for label in sorted(cluster_output.cluster.unique()):
        points = cluster_output.iloc[sample].loc[lambda d: d.cluster.eq(label)]
        ax.scatter(points.PC1, points.PC2, s=8, alpha=.4, color=colors(int(label)-1), label=f"Cluster {label}", linewidths=0, rasterized=True)
    for anchor_id, label in [(21,"One Piece"), (20,"Naruto"), (40748,"Jujutsu Kaisen")]:
        point = cluster_output.loc[cluster_output.anime_id == anchor_id].iloc[0]
        ax.scatter(point.PC1, point.PC2, color="black", s=35, marker="*")
        offset = {21:(-72,38), 20:(9,-20), 40748:(18,2)}[anchor_id]
        ax.annotate(label, (point.PC1, point.PC2), xytext=offset, textcoords="offset points", fontsize=9,
                    bbox={"facecolor":"white","alpha":1,"edgecolor":"none","pad":2},
                    arrowprops={"arrowstyle":"-", "color":"#536273", "lw":.7}, zorder=10)
    explained = cluster_info["pca_explained_variance_ratio"]
    ax.set(xlabel=f"PC1 ({explained[0]:.1%} variance)", ylabel=f"PC2 ({explained[1]:.1%} variance)", title="Anime content map: two-dimensional projection")
    ax.legend(fontsize=8, loc="best", markerscale=2); fig.tight_layout(); save("07_anime_map.png", fig)


def main():
    started = time.perf_counter()
    FIGURES.mkdir(parents=True, exist_ok=True)
    df, audit = load_data()
    save_json("data_audit.json", audit)
    df[["anime_id", "release_year", "split"]].to_csv(RESULTS / "split_manifest.csv", index=False)
    dev = df.loc[df.split == "development"]
    save_json("development_summary.json", {"score": dev.Score.describe().to_dict(), "type_counts": dev.Type.value_counts().to_dict(),
        "numeric_correlations": dev[["Score"]+NUMERIC].corr().round(6).to_dict(),
        "missing_predictors": {col: int(dev[col].isna().sum() if col in NUMERIC else dev[col].eq("Unknown").sum()) for col in FEATURES}})
    with threadpool_limits(limits=2):
        models, predictions = run_regression(df)
        output, info = run_clustering(df)
        make_figures(df, predictions, output, info)
    save_json("execution.json", {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
             "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__, "seed": SEED,
             "runtime_seconds": time.perf_counter()-started, "completed_date": "2026-12-02"})
    print(f"COMPLETE in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
