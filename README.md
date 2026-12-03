# Predicting Anime Ratings and Discovering Similar Anime

**Andres Salazar · ITCS 3156-091: Introduction to Machine Learning · Fall 2026**

**Instructor:** Dr. Li Yang · University of North Carolina at Charlotte

An intermediate machine-learning project that predicts the 2023 MyAnimeList aggregate score from anime metadata and separately groups titles by content. It uses a real, pinned public dataset and executed Python results. Source code: [Final\_Project\_Anime](https://github.com/JustADude20/Final_Project_Anime).

## Data and experiment

The original catalog contains 24,905 titles. Removing 9,213 unscored titles and eight scored titles without a usable premiere year leaves **15,684 observations and eight source predictors**. Development: release years through 2019 (13,497 titles). Final test: 2020–2023 (2,187 titles). Three expanding release-year validation folds tune the algorithms without using the final test.

* Target: the aggregate score recorded in the 2023 snapshot.
* Inputs: genres, studios, format, adaptation source, age rating, episode count, duration, premiere year.
* Comparison: training mean, Ridge, random forest, histogram gradient boosting.
* Exclusions: score-derived rank, popularity, favorites, members, number of raters, identifiers, names, synopses, artwork links. The `Award Winning` tag is also removed.
* Clustering: weighted content features, K-means selected among k=3–8 by development silhouette; PCA is used only to draw a 2D map.

This evaluates generalization across release-year cohorts using a single historical snapshot. Final episode counts and other metadata are not necessarily available before release. It is **not a validated pre-release forecast**, a causal study, or a personalized recommender. Clusters and nearest examples use metadata similarity, not user preferences.

## Reproduce

Use Python 3.12. Extract the entire package and run these commands from its root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux, instead:
source .venv/bin/activate

python -m pip install -r requirements.txt
python src/run\_experiment.py
python -m src.verify\_results
```

The original CSV is included. If it is absent, the script attempts the public Kaggle download and verifies the SHA-256 checksum. A changed dataset is rejected instead of silently changing the experiment. All model fits, tuning tables, predictions, diagnostics, cluster assignments, and seven figures are regenerated. Runtime depends on the computer; the executed runtime is in `results/execution.json`.

For the report and executed notebook:

```bash
python -m pip install -r requirements-report.txt -r requirements-notebook.txt
python src/build\_notebook.py --in-process
python src/build\_report.py
```

Open `analysis.ipynb` in Jupyter or VS Code. Its saved outputs are from real execution, including an independent fresh fit that checks the selected model's predictions. The default walkthrough reads the full experiment's saved tuning results; set `RUN\_FULL\_EXPERIMENT = True` to rerun all tuning in the notebook.

## Files

|Path|Contents|
|-|-|
|`analysis.ipynb`|Executed, annotated English walkthrough|
|`AI\_USE.md`|Disclosure of AI contributions, online sources, and execution provenance|
|`src/run\_experiment.py`|Complete data preparation, tuning, regression, clustering, plots|
|`src/verify\_results.py`|Independent checks of exported results|
|`src/build\_report.py`|PDF and Markdown report generator|
|`data/raw/anime-dataset-2023.csv`|Original catalog snapshot|
|`data/provenance.json`|Source, version, date, checksum and license metadata|
|`data/DATA\_LICENSE.md`|Dataset attribution and reuse terms|
|`results/`|CSV/JSON results and figures|
|`report/`|PDF, editable Markdown, publication status|

## Source code

The public repository is [JustADude20/Final\_Project\_Anime](https://github.com/JustADude20/Final_Project_Anime). The PDF includes this link. To rebuild the report with the same repository URL:

```bash
python src/build\_report.py --repo-url https://github.com/JustADude20/Final\_Project\_Anime
```

The report builder uses this repository URL by default. If you supply a different URL, check its public accessibility before submission.

## Attribution and AI acknowledgment

Dataset: Sajid, *Anime Dataset 2023*, Kaggle, version 5, 28 July 2023. https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset. The source database and derived record tables retain ODbL 1.0 / DbCL 1.0 attribution; see `data/DATA\_LICENSE.md`.

The author acknowledges the use of ChatGPT in the preparation or completion of this assignment. ChatGPT was used for brainstorming, public-source research, experiment design, Python code generation and debugging.

"Anime Ratings and Clustering Project Assistance." *ChatGPT*, OpenAI, 2 Dec. 2026, https://chatgpt.com/. The original model version was not retained; the documentation revision used GPT-6. This title describes multiple requests, and the URL identifies the tool rather than a public conversation transcript.

