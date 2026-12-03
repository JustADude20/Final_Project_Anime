"""Build and execute an English notebook, including a fresh independent model fit.

AI-assisted implementation; see ../AI_USE.md for attribution.
"""
import argparse
import os
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main(in_process=False):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12.16"}}
    nb.cells = [
        md("# Predicting Anime Ratings and Discovering Similar Anime\n\n**Andres Salazar — ITCS 3156-091 — Fall 2026**\n\nThis executed notebook explains a regression experiment and a separate exploratory content-clustering analysis. All scores are from the 2023 dataset snapshot, not current MyAnimeList values. A fresh model fit below verifies the saved predictions. The full tuning pipeline is in `src/run_experiment.py`. Public repository: https://github.com/JustADude20/Final_Project_Anime. Substantial AI assistance and execution provenance are disclosed in `AI_USE.md` and report Section 13."),
        code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import display, Image\nfrom threadpoolctl import threadpool_limits\nfrom src.run_experiment import load_data, make_pipeline, preprocess, FEATURES, main\nfrom src.verify_results import verify\n\nROOT = Path.cwd()\nassert (ROOT / 'src/run_experiment.py').exists(), 'Open from the extracted project root.'\nR = ROOT / 'results'\nRUN_FULL_EXPERIMENT = False  # True reruns all 36 regression validation fits and clustering.\nif RUN_FULL_EXPERIMENT:\n    main()\ndata, audit = load_data()\ndev = data[data.split == 'development']\ntest = data[data.split == 'test']\nprint(f'{len(data):,} eligible titles; {len(FEATURES)} source predictors')"),
        md("## 1. Target, exclusions, and scope\n\nPredict the aggregate `Score` using genre, studio, format, source, age rating, episodes, duration, and release year. `Rating` means age classification, not the target score. Unscored titles are excluded, never assigned invented labels. Rank and engagement statistics are excluded, along with the post-release `Award Winning` tag. Missing numeric values are imputed within each training fold; categorical unknowns are explicit.\n\nAll outcomes and metadata come from one 2023 snapshot. Splitting by premiere year tests transfer to newer titles; it does not reconstruct what information existed before their release."),
        code("display(pd.Series(audit))\ndisplay(data[['Name','Score','Genres','Type','episodes','duration_minutes','release_year']].head())\nprint('Predictors:', FEATURES)\nprint('Development/test:', len(dev), len(test))\nassert not set(FEATURES) & {'Score','Rank','Popularity','Favorites','Members','Scored By','anime_id','Name'}"),
        md("## 2. Development-only exploration\n\nPlots avoid the held-out 2020–2023 outcome labels. Scores cluster around the middle of the scale. Format coverage and missing metadata are uneven; they can affect both prediction and clustering. Correlations describe associations, not causes."),
        code("display(Image(filename=str(R / 'figures/01_data_overview.png')))\ndisplay(Image(filename=str(R / 'figures/02_eras_correlations.png')))\ndisplay(pd.Series(json.loads((R/'development_summary.json').read_text())['missing_predictors'], name='Missing development values'))"),
        md("## 3. Validation and selection\n\nTrain on earlier release years and validate on three later, nonoverlapping year blocks. Select by the unweighted mean validation RMSE, then refit on all development titles. Median imputation, scaling and categorical vocabularies are refitted inside each fold. Compare a training mean with Ridge, random forest, and histogram gradient boosting."),
        code("display(pd.read_csv(R/'folds.csv'))\ndisplay(pd.read_csv(R/'cv_summary.csv'))\nselection = json.loads((R/'model_selection.json').read_text())\nchosen = selection['selected_model']\nprint('Selected before test evaluation:', chosen, selection['chosen_params'][chosen])"),
        md("## 4. Held-out results and an independent refit\n\nMAE and RMSE are points on the 1–10 score scale. R² is not classification accuracy. The fresh fit below uses the already-selected configuration and must reproduce the saved test predictions; it does not retune on the test."),
        code("with threadpool_limits(limits=2):\n    model = make_pipeline(chosen, selection['chosen_params'][chosen]).fit(dev[FEATURES], dev.Score)\n    fresh = np.clip(model.predict(test[FEATURES]), 1, 10)\nsaved = pd.read_csv(R/'test_predictions.csv')[chosen].to_numpy()\nassert np.allclose(fresh, saved, rtol=1e-8, atol=1e-8)\nprint('Fresh fit reproduces saved predictions.')\nprint('Fresh test RMSE:', np.sqrt(np.mean((fresh-test.Score.to_numpy())**2)))\ndisplay(pd.read_csv(R/'test_metrics.csv').round(4))\ndisplay(Image(filename=str(R/'figures/03_model_comparison.png')))"),
        md("## 5. Error analysis and uncertainty\n\nExtreme ratings are pulled toward the middle. Subgroups defined by true score are diagnostics, not deployable prediction rules. Permutation importance shuffles an entire source field and can produce unrealistic combinations. The release-year importance is zero for the selected tree model because every held-out year exceeds the largest training year. Title bootstrap intervals ignore franchise dependence and are descriptive."),
        code("display(Image(filename=str(R/'figures/04_prediction_errors.png')))\ndisplay(pd.read_csv(R/'error_groups.csv').round(3))\ndisplay(Image(filename=str(R/'figures/05_feature_importance.png')))\nbootstrap = json.loads((R/'bootstrap.json').read_text())\ndisplay(pd.DataFrame(bootstrap['comparisons']))"),
        md("## 6. Clustering similar anime\n\nK-means uses seven content fields; studios and all score/engagement fields are excluded. Genre rows are L2-normalized and weighted 1.5. Three categorical fields share a weight of 1/sqrt(3); three standardized numeric fields are clipped to ±3 and weighted 0.6/sqrt(3). These weights were fixed before fitting. Fit on development titles, select k=3–8 by silhouette on a fixed 3,000-title development sample, and assign newer titles afterward. PCA only visualizes the fitted feature space."),
        code("cluster_info = json.loads((R/'clustering_summary.json').read_text())\ndisplay(pd.read_csv(R/'cluster_selection.csv'))\nprint('Selected k:', cluster_info['selected_k'], 'Silhouette:', cluster_info['selected_silhouette'])\nprint('Two-component explained variance:', sum(cluster_info['pca_explained_variance_ratio']))\ndisplay(pd.DataFrame(cluster_info['stability']))\ndisplay(Image(filename=str(R/'figures/06_cluster_selection.png')))\ndisplay(Image(filename=str(R/'figures/07_anime_map.png')))"),
        md("## 7. Cluster profiles and favorite-title examples\n\nCluster labels are arbitrary IDs, not quality rankings. One cluster is driven by missing genres, exposing a data-quality artifact. The low silhouette and one less-stable initialization limit claims about natural groups. Nearest examples are selected by weighted Euclidean content distance within the assigned cluster, with no target scores in the distance. Same-franchise entries are allowed. One Piece has an unknown episode count in this snapshot; median imputation weakens its nearest-title examples."),
        code("display(pd.read_csv(R/'cluster_profiles.csv').round(3))\ndisplay(pd.read_csv(R/'similar_anime.csv').round(3))\nverification = verify()\nprint('Independent checks passed:', verification['checks_passed'])\nassert verification['status'] == 'passed'"),
        md("## 8. What the experiment shows\n\nGradient boosting has the lowest validation RMSE and the lowest held-out RMSE among the tested candidates. It improves on a constant score, but much of rating variation remains unexplained. Content clusters provide a browsing aid with meaningful examples such as Jujutsu Kaisen and Kimetsu no Yaiba, not a tested personalized recommender. Better next studies would use historical metadata snapshots, franchise-separated evaluation, richer text representations and human judgments of similarity. They need fresh evaluation data after model changes.\n\n## Sources and acknowledgment\n\nDataset: Sajid, *Anime Dataset 2023*, Kaggle, version 5, 28 July 2023, https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset. ODbL 1.0 / DbCL 1.0; see `data/DATA_LICENSE.md`. Algorithm references and MLA-style citations are in the report. ChatGPT assisted with design, source checks, implementation, execution, figures, validation, interpretation, and writing."),
        md((ROOT / "AI_USE.md").read_text(encoding="utf-8")),
    ]
    target = ROOT / "analysis.ipynb"
    nbf.write(nb, target)
    if in_process:
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        shell = InteractiveShell.instance()
        sys.path.insert(0, str(ROOT))
        previous = Path.cwd()
        os.chdir(ROOT)
        try:
            execution_count = 0
            for cell in nb.cells:
                if cell.cell_type != "code":
                    continue
                execution_count += 1
                with capture_output() as captured:
                    result = shell.run_cell(cell.source, store_history=True)
                result.raise_error()
                cell.execution_count = execution_count
                cell.outputs = []
                if captured.stdout:
                    cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=captured.stdout))
                if captured.stderr:
                    cell.outputs.append(nbf.v4.new_output("stream", name="stderr", text=captured.stderr))
                for output in captured.outputs:
                    cell.outputs.append(nbf.v4.new_output("display_data", data=output.data, metadata=output.metadata))
        finally:
            os.chdir(previous)
        nb.metadata["execution_method"] = "Actual in-process IPython execution, including independent fresh model fit"
    else:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=360, kernel_name="python3", resources={"metadata":{"path":str(ROOT)}}).execute()
    nbf.validate(nb)
    assert not [o for cell in nb.cells if cell.cell_type == "code" for o in cell.outputs if o.output_type == "error"]
    nbf.write(nb, target)
    print(f"Executed {sum(cell.cell_type == 'code' for cell in nb.cells)} cells without errors: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-process", action="store_true")
    main(parser.parse_args().in_process)
