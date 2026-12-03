# Predicting Anime Ratings and Discovering Similar Anime

**Andres Salazar**

ITCS 3156-091: Introduction to Machine Learning

Dr. Li Yang · University of North Carolina at Charlotte

Fall 2026 · 2 December 2026

### Abstract

This project studies whether anime metadata can estimate community ratings and reveal groups of similar titles. A verified 2023 catalog provides 15,684 scored titles with usable release years and eight source predictors. Three release-year validation folds compare Ridge regression, random forests, and histogram gradient boosting with a training-mean baseline. On 2,187 held-out titles released in 2020–2023, gradient boosting achieves MAE 0.514, RMSE 0.662, and R-squared 0.351. Its RMSE is 25.4% lower than the baseline. A separate content analysis selects eight K-means clusters, but a silhouette of 0.214 and sensitivity to initialization limit their interpretation. The study evaluates historical snapshot ratings, not a verified pre-release forecasting system or a personalized recommender.

AI-assisted implementation and report preparation are disclosed in Section 13 ("Anime Ratings and Clustering Project Assistance").

## 1. Introduction and Data

Anime is a useful setting for comparing prediction and similarity: two titles can share genres and format yet receive very different audience ratings. The primary question is how much of an aggregate rating can be predicted from catalog metadata. A secondary question asks whether the same catalog can be organized into interpretable content groups, with examples around One Piece, Naruto, and Jujutsu Kaisen.

### 1.1 Dataset and unit of analysis

Each observation is an anime catalog entry, which may represent a television series, film, original video animation (OVA), original net animation (ONA), special, or music entry. The data are Sajid's *Anime Dataset 2023*, version 5, updated 28 July 2023 on Kaggle. The creator describes collecting MyAnimeList records through Jikan. The original 24-column CSV, source attribution, and SHA-256 checksum are bundled for reproducibility (Sajid, *Anime Dataset 2023*; Sajid, *anime_dataset_generator*).

| Audit step | Titles |
| --- | --- |
| Original catalog | 24,905 |
| Exclude missing target scores | −9,213 |
| Exclude scored titles with no usable release year | −8 |
| Final analyzed sample | 15,684 |
| Development: released through 2019 | 13,497 |
| Final test: released in 2020–2023 | 2,187 |

Table 1. No duplicate anime identifiers were found. Missing target scores are excluded, never imputed.

### 1.2 Target and interpretation

The target is **Score**, the community's aggregate rating in the snapshot, on a 1–10 scale. The source field **Rating** is instead an age/content classification and is treated as a categorical predictor. Scores, episode totals, and studio metadata are all historical snapshot values. They are not today's ratings or guaranteed pre-release information.

The analyzed sample exceeds the assignment's approximate 10,000-observation minimum and uses eight source features, exceeding its five-feature minimum. Restricting the sample to already-scored titles may underrepresent obscure, new, and sparsely evaluated anime. This selection bias applies to both parts of the project.

Kaggle identifies the database license as Open Database and the contents license as Database Contents. The bundle preserves ODbL 1.0 / DbCL 1.0 attribution and license links; the creator's code license is separate (Open Data Commons, "Open Database License"; "Database Contents License").

## 2. Exploratory Data Analysis

Exploration uses only the 13,497 development titles. Their mean score is 6.33, median 6.34, and standard deviation 0.94. Most values lie near the middle of the scale. TV and OVA entries are common, so overall metrics should not be mistaken for equal-weight performance across formats.

![Figure 1. Development-only score distribution and format counts. A catalog entry is not necessarily a full television series.](../results/figures/01_data_overview.png)

Figure 1. Development-only score distribution and format counts. A catalog entry is not necessarily a full television series.

Metadata completeness also varies: development data contain 3,102 unknown studios, 1,712 unknown adaptation sources, and 1,377 unknown genre lists. Those observations remain in the analysis with explicit missing-data handling. Removing them would change the population being studied.

![Figure 2. Development-only era means and pairwise numeric correlations. Log-transformed episode count and duration reduce the influence of very large values.](../results/figures/02_eras_correlations.png)

Figure 2. Development-only era means and pairwise numeric correlations. Log-transformed episode count and duration reduce the influence of very large values.

Score correlates positively with log duration (0.436), log episode count (0.337), and release year (0.213). These associations can reflect format, selection, and audience differences. They do not show that increasing duration or producing more episodes would improve a title's rating.

## 3. Preparation and Evaluation Design

| Source features | Treatment |
| --- | --- |
| Episode count; duration; release year | Parse positive episode totals, duration in minutes, and first year in Aired. Apply log(1+x) to episodes and duration; training-median imputation and training-only standardization. |
| Type; adaptation Source; age Rating | Explicit Unknown category; one-hot encoding fitted inside each training fold; unseen categories ignored at transformation. |
| Genres | Comma-separated multi-hot tags; remove Award Winning, which can encode later recognition. Vocabulary learned from training titles. |
| Studios | Multi-hot tags with at least 10 training occurrences, capped at 120 studios. Preserve Unknown and a rare/unseen bucket. |

Table 2. Eight source fields produce 178 model columns after the final development fit. Earlier folds can have different vocabularies.

Rank is excluded because it is closely derived from rating. Popularity, Favorites, Members, and Scored By are excluded as engagement/outcome proxies. Names, identifiers, synopses, image links, and other unused fields are also excluded. No missing score is fabricated. Missing numeric predictors are imputed after the split, using only that fold's training data. The regression keeps valid extreme observations. Predictions are clipped to [1, 10] under a rule fixed before evaluation.

### 3.1 Release-year holdout

| Fold | Training years | Validation / test years | Train / evaluation |
| --- | --- | --- | --- |
| 1 | Through 2010 | 2011–2013 | 7,320 / 1,846 |
| 2 | Through 2013 | 2014–2016 | 9,166 / 2,160 |
| 3 | Through 2016 | 2017–2019 | 11,326 / 2,171 |
| Final | Through 2019 | 2020–2023 | 13,497 / 2,187 |

Table 3. Each fold starts with the earliest eligible release year and expands forward.

The selection criterion is mean validation RMSE, with each of the three folds weighted equally. The winning parameters for each family and the overall winning family are saved before any final test predictions. Each selected configuration is then refitted on all development titles. Test diagnostics do not trigger additional tuning.

This split limits mixing of older and newer releases, but all targets were measured in the same 2023 snapshot. It does not recreate a genuine historical forecasting timeline. Related franchise entries can also cross year boundaries; there is no franchise identifier with which to enforce a franchise-disjoint split.

## 4. Regression Methods

### 4.1 Training-mean reference

The baseline predicts the mean score in the current training fold. It establishes whether the metadata models improve on one constant estimate. For the final fit that constant is 6.334. Unlike a test-set mean, it is available without looking at held-out labels.

### 4.2 Ridge regression

Ridge minimizes squared errors plus an L2 penalty: ||y − Xw − b||² + alpha ||w||². The intercept is unpenalized. It is inexpensive and handles correlated encoded features more stably than unregularized least squares, but this specification is additive and does not automatically learn interactions between genres, studios, and format (scikit-learn developers, "Ridge").

### 4.3 Random forest

A random forest averages trees fitted to bootstrap samples with randomized feature selection. It can learn nonlinear patterns and interactions without manually adding cross-features (Breiman). This experiment fixes 200 trees, a feature fraction of 0.8 per split, and seed 42, and tunes depth and minimum leaf size (scikit-learn developers, "RandomForestRegressor").

### 4.4 Histogram gradient boosting

Gradient boosting adds trees sequentially to reduce prediction error. Histogram binning makes split search efficient. The experiment fixes squared-error loss, 250 iterations, learning rate 0.06, minimum leaf size 20, and seed 42. Early stopping is disabled, so a random internal validation set cannot replace the release-year protocol (scikit-learn developers, "HistGradientBoostingRegressor").

| Algorithm | Searched values | Selected values |
| --- | --- | --- |
| Ridge | alpha: 1, 10, 100 | alpha = 10 |
| Random forest | Depth: 12, unlimited; minimum leaf size: 2, 8 | Unlimited depth; leaf size 2 |
| Gradient boosting | Maximum leaves: 15, 31; L2: 1, 10 | 31 leaves; L2 = 10 |

Table 4. Eleven learned configurations plus the reference, each on three folds, yield 36 validation fits. Other settings use scikit-learn 1.8.0 defaults.

### 4.5 Evaluation metrics

MAE is the mean absolute error. RMSE is the square root of mean squared error and penalizes large errors more strongly. Both are in score points. R-squared compares squared error to a constant equal to the evaluation set's mean; it is not a percentage of correct classifications. Bias is mean predicted score minus actual score. Negative bias indicates underprediction.

## 5. Regression Results

| Model | Train RMSE | CV RMSE | Test MAE | Test RMSE | Test R² |
| --- | --- | --- | --- | --- | --- |
| Training mean | 0.936 | 0.936 | 0.696 | 0.888 | -0.167 |
| Ridge | 0.608 | 0.660 | 0.563 | 0.715 | 0.244 |
| Random forest | 0.304 | 0.619 | 0.534 | 0.689 | 0.297 |
| Gradient boosting | 0.498 | 0.613 | 0.514 | 0.662 | 0.351 |

Table 5. Training is in-sample; CV averages three release-year validation blocks; the final test contains 2,187 newer titles.

Gradient boosting is selected by the lowest validation RMSE (0.613) and also performs best on the held-out releases. Its MAE of 0.514 means that its predictions differ from the observed aggregate score by about half a point on average. Its test RMSE is 25.4% below the training-mean reference, but the R-squared of 0.351 indicates that substantial outcome variation remains unexplained.

![Figure 3. Validation and final-test comparisons. Lower RMSE is better; the test was not used to choose the winning algorithm.](../results/figures/03_model_comparison.png)

Figure 3. Validation and final-test comparisons. Lower RMSE is better; the test was not used to choose the winning algorithm.

Both tree ensembles improve on the tested additive Ridge model. That supports using interactions and nonlinear effects for this representation, but it does not establish that every tree model would beat every linear representation. Random forest has a much lower training RMSE (0.304) than test RMSE (0.689), suggesting stronger fitting of training-specific detail. Gradient boosting shows a smaller gap (0.498 versus 0.662).

The final test mean is 6.670, higher than the development mean of 6.334. The constant training reference therefore has negative test R-squared. This illustrates why a model's performance depends on the evaluation population and why a baseline must be learned without test labels. The selected model's mean bias is −0.098 points.

## 6. Error Analysis

![Figure 4. Held-out predictions and signed errors for gradient boosting. The diagonal denotes perfect prediction.](../results/figures/04_prediction_errors.png)

Figure 4. Held-out predictions and signed errors for gradient boosting. The diagonal denotes perfect prediction.

| Test subgroup | n | MAE | RMSE | Bias |
| --- | --- | --- | --- | --- |
| All test titles | 2,187 | 0.514 | 0.662 | -0.098 |
| Type: TV | 640 | 0.583 | 0.740 | -0.119 |
| Type: Music | 389 | 0.430 | 0.601 | -0.299 |
| Actual score < 5 | 16 | 1.815 | 2.026 | 1.815 |
| Actual score 5 to < 8 | 2,026 | 0.466 | 0.592 | -0.046 |
| Actual score >= 8 | 145 | 1.045 | 1.127 | -1.045 |

Table 6. Subgroups overlap. Score-defined groups are retrospective diagnostics, not rules usable before observing the target.

The model compresses extreme scores toward the middle. For 145 titles with true scores of at least 8, mean bias is −1.045 points. For the 16 titles below 5, it overpredicts by 1.815 points on average. The low-score group is small, so its metric is especially unstable. These results limit using the model to identify exceptional masterpieces or very poorly rated titles.

TV entries have a higher absolute error than music entries, although a lower MAE alone does not mean stronger relative predictive skill: the music subgroup has negative R-squared. The raw examples and full subgroup table are exported for inspection. No tuning decisions were made after examining these test errors.

## 7. Predictive Importance and Uncertainty

![Figure 5. Eight shuffles per original source field. Error bars are the standard deviation across shuffles, not confidence intervals for causal effects.](../results/figures/05_feature_importance.png)

Figure 5. Eight shuffles per original source field. Error bars are the standard deviation across shuffles, not confidence intervals for causal effects.

Shuffling duration increases test RMSE by about 0.140 points, followed by studios (0.085) and adaptation source (0.051). The result describes the fitted model's reliance on these fields. Correlated inputs can share information, and independently shuffled metadata can form unrealistic combinations, so this is not a causal ranking (scikit-learn developers, "Permutation Feature Importance").

Release-year importance is zero in this test. All test years exceed the largest training year, so the selected tree model routes them beyond the same learned year thresholds. This does not establish that release era is irrelevant; it demonstrates a limitation of tree extrapolation under this particular holdout.

### 7.1 Approximate title-bootstrap intervals

| Comparison | Selected minus other RMSE | Approx. 95% interval |
| --- | --- | --- |
| Training mean | -0.226 | [-0.250, -0.201] |
| Ridge | -0.052 | [-0.063, -0.042] |
| Random forest | -0.027 | [-0.037, -0.017] |

Table 7. Paired resampling keeps each model comparison on the same sampled titles. Negative differences favor the selected gradient boosting model.

Across 2,000 resamples of test titles, the selected model's RMSE interval is [0.640, 0.687]. Its improvement over random forest remains below zero in this approximate paired interval. However, title-level resampling ignores dependence among sequels and franchise entries and is conditional on the already-fitted models and chosen split. The intervals are descriptive, not proof of superiority in every future population.

## 8. Discovering Similar Anime

The secondary analysis asks whether content metadata can organize the catalog into useful groups. It is independent of the regression task: target scores, rankings, engagement fields, and studios are not used in the clustering distance. Excluding studios reduces production-company dominance. The seven remaining source features become 56 encoded columns.

| Feature block | Distance representation |
| --- | --- |
| Genres | Training-only multi-hot vocabulary; normalize each row to length 1; multiply by 1.5. |
| Format, source, age rating | One-hot categories; multiply the entire block by 1/sqrt(3). |
| Log episodes, log duration, year | Training median and standardization; clip z-scores to [−3, 3]; multiply by 0.6/sqrt(3). |

Table 8. These weights were fixed before clustering. Their purpose is to balance representation blocks while emphasizing content tags.

K-means minimizes within-cluster squared Euclidean distance. For each k from 3 through 8, the model is fitted to all 13,497 development titles with 20 initializations and seed 42. The silhouette is evaluated on the same random sample of 3,000 development titles. The highest silhouette selects k; test titles are assigned to the fitted centroids afterward. Scores are used only for descriptive summaries after clustering (scikit-learn developers, "KMeans"; "silhouette_score").

![Figure 6. Development silhouette selects eight clusters, at the upper boundary of the limited search range. The seven-cluster score is almost tied.](../results/figures/06_cluster_selection.png)

Figure 6. Development silhouette selects eight clusters, at the upper boundary of the limited search range. The seven-cluster score is almost tied.

The selected silhouette is 0.214, compared with 0.213 for seven clusters. The small difference and low absolute value indicate considerable overlap and weak evidence for exactly eight natural groups. Repeating the eight-cluster fit with seeds 1, 7, and 21 gives adjusted Rand indices of 0.991, 0.994, and 0.644 against the chosen fit. One initialization reaches a materially different partition. These checks are reported without changing the chosen clustering afterward.

## 9. Cluster Map and Interpretation

![Figure 7. A reproducible sample of 6,000 titles, plus three labeled anchors, projected into two principal components. Clustering was fitted in the full 56-dimensional space.](../results/figures/07_anime_map.png)

Figure 7. A reproducible sample of 6,000 titles, plus three labeled anchors, projected into two principal components. Clustering was fitted in the full 56-dimensional space.

| Group | Descriptive label | Dev. / test | Dev. mean score |
| --- | --- | --- | --- |
| 1 | Action / science fiction | 2,241 / 255 | 6.50 |
| 2 | Adult genre / mostly OVA | 1,275 / 168 | 6.03 |
| 3 | Fantasy / adventure | 2,188 / 489 | 6.49 |
| 4 | Unknown genres | 1,377 / 381 | 5.71 |
| 5 | Slice of life | 873 / 143 | 6.39 |
| 6 | Comedy | 2,939 / 403 | 6.42 |
| 7 | Drama / romance | 2,199 / 330 | 6.70 |
| 8 | Avant-garde | 405 / 18 | 4.93 |

Table 9. Labels summarize dominant development tags; they are not manually supplied training classes. Scores are post-fit descriptions, not clustering inputs.

The first two principal components retain only 23.2% of feature variance, so apparent overlap or distance on the page is an incomplete picture (scikit-learn developers, "PCA"). Group 4 contains unknown genres rather than a coherent storytelling category. That is a preprocessing artifact: the shared missingness indicator is enough to create a group. Cluster numbers are arbitrary and do not indicate quality.

## 10. Similarity Examples

To illustrate local similarity, the project finds the five closest titles within each anchor's assigned cluster using the full weighted feature space. Self-matches are removed. Three examples per anchor appear below; the complete output is in similar_anime.csv. Community scores are displayed for context and never enter the distance calculation.

| Anchor | Nearby catalog title | Distance | 2023 score |
| --- | --- | --- | --- |
| Naruto | Yu-Gi-Oh! Duel Monsters | 0.049 | 7.48 |
| Naruto | Bleach | 0.051 | 7.92 |
| Naruto | Naruto: Shippuuden | 0.122 | 8.26 |
| Jujutsu Kaisen | Kimetsu no Yaiba | 0.034 | 8.50 |
| Jujutsu Kaisen | Akame ga Kill! | 0.147 | 7.47 |
| Jujutsu Kaisen | Chainsaw Man | 0.205 | 8.59 |
| One Piece | Nanatsu no Taizai: Seisen no Shirushi | 0.444 | 6.98 |
| One Piece | Magi: Sinbad no Bouken (TV) | 0.625 | 7.85 |
| One Piece | Gunjou no Magmell | 0.676 | 6.10 |

Table 10. Smaller distances indicate greater metadata similarity under the chosen weighting; they are not probabilities or predicted enjoyment.

Naruto is near Bleach and Naruto: Shippuuden; Jujutsu Kaisen is near Kimetsu no Yaiba and Chainsaw Man in the complete output. These examples are plausible content matches, but same-franchise entries are allowed, and no human relevance study was conducted. One Piece has an unknown episode count in the original snapshot; replacing it with a training median distorts its length representation and contributes to less convincing neighbors. Similarity should therefore be inspected rather than treated as a guaranteed recommendation.

## 11. Conclusions and Lessons Learned

The strongest tested predictor is gradient boosting, which improves substantially over the constant baseline but still underestimates highly rated titles. Genre and format metadata can support an exploratory catalog map, yet missingness and initialization affect the groups. Prediction quality, cluster separation, and personalized recommendation quality are different questions and require different evidence.

### 11.1 Lessons supported by the analysis

**1. Preprocessing belongs inside validation.** Imputation values, scaling parameters, and categorical vocabularies are learned from the training portion of each fold. This prevents validation information from influencing the fitted representation. Excluding score-derived rank also avoids supplying information closely tied to the answer. These choices are part of the evaluation design, not optional cleanup after fitting.

**2. Model scores require a baseline and error analysis.** The selected model's MAE of 0.514 is an average error in rating points; its R-squared of 0.351 is not classification accuracy. A better average RMSE than the baseline does not imply accurate predictions for every title. The large errors at the high and low ends of the rating scale show why subgroup diagnostics matter.

**3. Similarity is not evidence of personal preference.** K-means groups titles under an explicitly chosen metadata representation. A silhouette of 0.214, sensitivity to initialization, and a missing-genre cluster limit claims about natural categories. A two-dimensional PCA plot retains only 23.2% of feature variance. Neither the clusters nor the plot establish that a particular viewer will enjoy a title.

### 11.2 Improvements for a new experiment

A stronger follow-up would collect time-stamped metadata snapshots, reserve franchise-disjoint evaluation groups, and compare synopsis embeddings with the present content features. For similarity, missing episode counts could be handled with a distance that ignores unavailable fields, and relevance could be evaluated with human judgments. Alternative k ranges and distance weights require a new, explicitly separate evaluation. The present holdout should not be reused indefinitely for selecting these improvements.

## 12. Reproducibility and Source Code

The executed environment uses Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and Matplotlib 3.10.8. Seed 42 controls model initialization and sampled visualizations. The main experiment completed in 85.8 seconds in the execution environment; runtime will differ on other computers. Requirements files specify the analyzed software versions.

| Artifact | Purpose |
| --- | --- |
| analysis.ipynb | Executed walkthrough, including an independent fresh fit that reproduces the selected test predictions. |
| AI_USE.md | AI contributions, cited online sources, execution provenance, and responsibilities. |
| src/run_experiment.py | Original-data verification, preprocessing, all tuning fits, test evaluation, clustering, and seven figures. |
| src/verify_results.py | Recalculate metrics independently; check sample accounting, split isolation, model selection, and cluster outputs. |
| data/ | Original catalog, source provenance, checksum, and database attribution. |
| results/ | Fold scores, predictions, errors, permutation importance, bootstrap summary, cluster tables, and figures. |

Table 11. The archive can be extracted and run without an external project folder.

Verification passed 35 consistency checks using separately calculated metrics and structural assertions. The checker was also AI-assisted; this is not an independent human audit. The notebook refits the selected configuration from the original data and requires agreement with the exported predictions. Training-only transformations and the original-data checksum support reproducibility. Intermediate results let readers trace written metrics to individual predictions.

The reported execution occurred in the assistant's computing environment. It is not represented as a separate execution by the student on a personal computer.

### 12.1 Source code

Source code and reproducible experiment files: [https://github.com/JustADude20/Final_Project_Anime](https://github.com/JustADude20/Final_Project_Anime).

## 13. Acknowledgment of Online and AI Assistance

The author acknowledges the use of ChatGPT in the preparation or completion of this assignment. ChatGPT was used in the following ways: brainstorming, public-source research, experiment design, Python code generation and debugging, execution in the assistant's computing environment, visualization, result checking, interpretation, report drafting and revision, and citation formatting ("Anime Ratings and Clustering Project Assistance").

### 13.1 Extent of AI-generated material

ChatGPT produced substantial portions of the implementation and written analysis, including the experiment and checking scripts, notebook explanations, figures generated by Python, and report prose. The assistance was broader than grammatical correction. The student's requests established the anime topic, the combined prediction and clustering goals, and the intermediate difficulty. The saved outputs were produced by actual program execution on the cited catalog.

### 13.2 Online sources and software

Sajid's public dataset supplies the observations, and the collection repository documents their provenance; no independent data-collection claim is made (Sajid, *Anime Dataset 2023*; *anime_dataset_generator*). Official scikit-learn documentation and Breiman's paper support the algorithm explanations and are cited where used. The project uses scikit-learn estimators; NumPy, pandas, and Matplotlib support computation and plots. ReportLab builds the PDF, while notebook tools provide the executed walkthrough.

### 13.3 Responsibility and citation record

The student remains responsible for checking the accuracy and attribution of the submitted material and for understanding and explaining its methods and conclusions. The lessons in Section 11 describe what the experiment demonstrates; they do not claim unrecorded personal study or independent student execution. No data or results were altered to make performance appear better.

The AI reference describes multiple project requests, not a verbatim prompt. The precise model version for the original generation was not retained in the project files; this revision used GPT-6. The general tool URL identifies the service, not a public conversation transcript. Further contribution details are in AI_USE.md.

## Works Cited

“Anime Ratings and Clustering Project Assistance.” *ChatGPT*, OpenAI, 2 Dec. 2026, [https://chatgpt.com/](https://chatgpt.com/). Accessed 2 Dec. 2026.

Breiman, Leo. “Random Forests.” *Machine Learning*, vol. 45, no. 1, 2001, pp. 5–32, [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324). Accessed 2 Dec. 2026.

Open Data Commons. “Database Contents License (DbCL) v1.0.” *Open Knowledge Foundation*, [https://opendatacommons.org/licenses/dbcl/1-0/](https://opendatacommons.org/licenses/dbcl/1-0/). Accessed 2 Dec. 2026.

Open Data Commons. “Open Database License (ODbL) v1.0.” *Open Knowledge Foundation*, [https://opendatacommons.org/licenses/odbl/1-0/](https://opendatacommons.org/licenses/odbl/1-0/). Accessed 2 Dec. 2026.

Sajid. *Anime Dataset 2023*. Version 5, *Kaggle*, 28 July 2023, [https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset](https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset). Accessed 2 Dec. 2026.

Sajid. *anime_dataset_generator*. *GitHub*, [https://github.com/Sajid030/anime_dataset_generator](https://github.com/Sajid030/anime_dataset_generator). Accessed 2 Dec. 2026.

scikit-learn developers. “HistGradientBoostingRegressor.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html). Accessed 2 Dec. 2026.

scikit-learn developers. “KMeans.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.KMeans.html](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.KMeans.html). Accessed 2 Dec. 2026.

scikit-learn developers. “PCA.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html](https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html). Accessed 2 Dec. 2026.

scikit-learn developers. “Permutation Feature Importance.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/permutation_importance.html](https://scikit-learn.org/1.8/modules/permutation_importance.html). Accessed 2 Dec. 2026.

scikit-learn developers. “RandomForestRegressor.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html). Accessed 2 Dec. 2026.

scikit-learn developers. “Ridge.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.Ridge.html](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.Ridge.html). Accessed 2 Dec. 2026.

scikit-learn developers. “silhouette_score.” *scikit-learn 1.8 Documentation*, [https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.silhouette_score.html](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.silhouette_score.html). Accessed 2 Dec. 2026.
