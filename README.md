# Predicting Anime Ratings and Discovering Similar Anime

**Andres Salazar · Machine Learning Final Project · Fall 2026**

An intermediate machine-learning project that predicts the 2023 MyAnimeList aggregate score from anime metadata and separately groups titles by content. It uses a real, pinned public dataset and executed Python results. The public GitHub repository URL still needs to be added before course submission.

## Data and experiment

The original catalog contains 24,905 titles. Removing 9,213 unscored titles and eight scored titles without a usable premiere year leaves **15,684 observations and eight source predictors**. Development: release years through 2019 (13,497 titles). Final test: 2020–2023 (2,187 titles). Three expanding release-year validation folds tune the algorithms without using the final test.

- Target: the aggregate score recorded in the 2023 snapshot.
- Inputs: genres, studios, format, adaptation source, age rating, episode count, duration, premiere year.
- Comparison: training mean, Ridge, random forest, histogram gradient boosting.
- Exclusions: score-derived rank, popularity, favorites, members, number of raters, identifiers, names, synopses, artwork links. The `Award Winning` tag is also removed.
- Clustering: weighted content features, K-means selected among k=3–8 by development silhouette; PCA is used only to draw a 2D map.

This evaluates generalization across release-year cohorts using a single historical snapshot. Final episode counts and other metadata are not necessarily available before release. It is **not a validated pre-release forecast**, a causal study, or a personalized recommender. Clusters and nearest examples use metadata similarity, not user preferences.

## Reproduce

Use Python 3.12. Extract the entire package and run these commands from its root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux, instead:
source .venv/bin/activate

python -m pip install -r requirements.txt
python src/run_experiment.py
python -m src.verify_results
```

The original CSV is included. If it is absent, the script attempts the public Kaggle download and verifies the SHA-256 checksum. A changed dataset is rejected instead of silently changing the experiment. All model fits, tuning tables, predictions, diagnostics, cluster assignments, and seven figures are regenerated. Runtime depends on the computer; the executed runtime is in `results/execution.json`.

For the report and executed notebook:

```bash
python -m pip install -r requirements-report.txt -r requirements-notebook.txt
python src/build_notebook.py --in-process
python src/build_report.py
```

Open `analysis.ipynb` in Jupyter or VS Code. Its saved outputs are from real execution, including an independent fresh fit that checks the selected model's predictions. The default walkthrough reads the full experiment's saved tuning results; set `RUN_FULL_EXPERIMENT = True` to rerun all tuning in the notebook.

## Files

| Path | Contents |
| --- | --- |
| `analysis.ipynb` | Executed, annotated English walkthrough |
| `src/run_experiment.py` | Complete data preparation, tuning, regression, clustering, plots |
| `src/verify_results.py` | Independent checks of exported results |
| `src/build_report.py` | PDF and Markdown report generator |
| `data/raw/anime-dataset-2023.csv` | Original catalog snapshot |
| `data/provenance.json` | Source, version, date, checksum and license metadata |
| `data/DATA_LICENSE.md` | Dataset attribution and reuse terms |
| `results/` | CSV/JSON results and figures |
| `report/` | PDF, editable Markdown, publication status |
| `LEEME_ES.md` | Spanish explanation and presentation guide |

## Publication requirement

The course requires a public GitHub link. This archive is ready to put in a repository, but it has not been published. After uploading the project and verifying that the repository is publicly accessible, rebuild the report with the real URL:

```bash
python src/build_report.py --repo-url https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY
```

The builder validates the URL's structure; the owner must check public access. Replace the example with an actual published repository. Do not submit the pending-publication copy as if this requirement were complete.

## Attribution and AI acknowledgment

Dataset: Sajid, *Anime Dataset 2023*, Kaggle, version 5, 28 July 2023. https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset. The source database and derived record tables retain ODbL 1.0 / DbCL 1.0 attribution; see `data/DATA_LICENSE.md`.

ChatGPT assisted with project design, source verification, Python implementation and execution, visualizations, interpretation, verification, and writing. Reported numbers come from executed code, not invented examples. The student should review and understand the work and follow the course's disclosure requirements. The report includes detailed acknowledgment and MLA-style references.
