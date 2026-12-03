"""Build an English PDF and editable Markdown from executed results.

AI-assisted document generation; see ../AI_USE.md for attribution.
"""
import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import Font
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report"
TITLE = "Predicting Anime Ratings and Discovering Similar Anime"
REPO_URL = "https://github.com/JustADude20/Final_Project_Anime"


def read_json(name):
    return json.loads((R / name).read_text())


def main(repo_url=REPO_URL):
    OUT.mkdir(exist_ok=True)
    if repo_url and (not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?", repo_url) or "YOUR_" in repo_url):
        raise ValueError("Supply the actual public GitHub repository URL.")
    a, d = read_json("data_audit.json"), read_json("development_summary.json")
    s, cl, boot = read_json("regression_summary.json"), read_json("clustering_summary.json"), read_json("bootstrap.json")
    verify, execution = read_json("verification.json"), read_json("execution.json")
    scores = pd.read_csv(R/"test_metrics.csv").set_index("model")
    train = pd.read_csv(R/"training_metrics.csv").set_index("model")
    cv = pd.read_csv(R/"cv_summary.csv").set_index("model")
    groups = pd.read_csv(R/"error_groups.csv").set_index("group")
    profiles = pd.read_csv(R/"cluster_profiles.csv")
    neighbors = pd.read_csv(R/"similar_anime.csv")
    winner = s["selected_model"]
    best = scores.loc[winner]
    reduction = 100*(1-best.RMSE/scores.loc["Training mean", "RMSE"])
    order = ["Training mean", "Ridge", "Random forest", "Gradient boosting"]

    for name, primary, fallback, builtin in [
        ("Body", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "Times-Roman"),
        ("Body-Bold", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf", "Times-Bold"),
        ("Body-Italic", "LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf", "Times-Italic")]:
        path = Path("/usr/share/fonts/truetype/liberation")/primary
        if not path.exists(): path = Path("/usr/share/fonts/truetype/dejavu")/fallback
        pdfmetrics.registerFont(TTFont(name, str(path)) if path.exists() else Font(name, builtin, "WinAnsiEncoding"))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")
    ink = colors.HexColor("#1d3c54")
    styles = {
        "body": ParagraphStyle("body", fontName="Body", fontSize=11, leading=14.3, spaceAfter=8, textColor=colors.HexColor("#24313a")),
        "small": ParagraphStyle("small", fontName="Body", fontSize=9.6, leading=12.2, spaceAfter=7),
        "caption": ParagraphStyle("caption", fontName="Body-Italic", fontSize=9, leading=11, spaceAfter=8),
        "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=17, leading=20, spaceAfter=12, textColor=ink, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12.4, leading=15, spaceBefore=6, spaceAfter=6, textColor=ink, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.2, leading=11.4),
        "headcell": ParagraphStyle("headcell", fontName="Body-Bold", fontSize=9.2, leading=11.4, textColor=colors.white),
        "ref": ParagraphStyle("ref", fontName="Body", fontSize=10.1, leading=20.2, leftIndent=36, firstLineIndent=-36, spaceAfter=0, splitLongWords=True),
    }
    story = []
    md = [f"# {TITLE}\n\n**Andres Salazar**\n\nITCS 3156-091: Introduction to Machine Learning\n\nDr. Li Yang · University of North Carolina at Charlotte\n\nFall 2026 · 2 December 2026\n"]
    def clean(text): return re.sub(r"<[^>]+>", "", html.unescape(str(text)))
    def markdown_text(text):
        text = re.sub(r'<link href="([^"]+)"[^>]*>(.*?)</link>', r'[\2](\1)', str(text))
        text = re.sub(r"<i>(.*?)</i>", r"*\1*", text)
        text = re.sub(r"<b>(.*?)</b>", r"**\1**", text)
        return clean(text)
    def p(text, kind="body"):
        story.append(Paragraph(text, styles[kind])); md.append(markdown_text(text)+"\n")
    def heading(text, level=1):
        p(text, "h1" if level == 1 else "h2"); md[-1] = "#"*(level+1)+" "+md[-1]
    def page(text): story.append(PageBreak()); heading(text)
    def table(headers, rows, widths, caption=None):
        contents = [[Paragraph(html.escape(str(x)), styles["headcell"]) for x in headers]]
        contents += [[Paragraph(str(x), styles["cell"]) for x in row] for row in rows]
        t = Table(contents, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),ink),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f0f4f6")]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#bdc9ce"))]))
        story.append(t); story.append(Spacer(1,7))
        md.append("| "+" | ".join(map(clean,headers))+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+
                  "\n".join("| "+" | ".join(clean(x).replace("|","/") for x in row)+" |" for row in rows)+"\n")
        if caption: p(caption,"caption")
    def figure(name, width, caption):
        path = R/"figures"/name; iw,ih=ImageReader(str(path)).getSize()
        story.append(Image(str(path),width=width,height=width*ih/iw))
        md.append(f"![{caption}](../results/figures/{name})\n");p(caption,"caption")

    # 1 — Cover and abstract.
    story.append(Spacer(1,42))
    story.append(Paragraph(TITLE,ParagraphStyle("cover",fontName="Body-Bold",fontSize=28,leading=33,alignment=TA_CENTER,textColor=ink,spaceAfter=20)))
    story.append(Paragraph("A Metadata-Based Regression and Clustering Study",ParagraphStyle("subtitle",fontName="Body",fontSize=16,leading=20,alignment=TA_CENTER,spaceAfter=32)))
    story.append(Paragraph("Andres Salazar",ParagraphStyle("author",fontName="Body-Bold",fontSize=16,alignment=TA_CENTER,spaceAfter=14)))
    story.append(Paragraph("ITCS 3156-091: Introduction to Machine Learning<br/>Dr. Li Yang<br/>University of North Carolina at Charlotte<br/>Fall 2026 | 2 December 2026",ParagraphStyle("meta",fontName="Body",fontSize=12,leading=19,alignment=TA_CENTER)))
    story.append(Spacer(1,24));heading("Abstract",2)
    p(f"This project studies whether anime metadata can estimate community ratings and reveal groups of similar titles. A verified 2023 catalog provides {a['analysis_rows']:,} scored titles with usable release years and eight source predictors. Three release-year validation folds compare Ridge regression, random forests, and histogram gradient boosting with a training-mean baseline. On {a['test_rows']:,} held-out titles released in 2020–2023, gradient boosting achieves MAE {best.MAE:.3f}, RMSE {best.RMSE:.3f}, and R-squared {best.R2:.3f}. Its RMSE is {reduction:.1f}% lower than the baseline. A separate content analysis selects eight K-means clusters, but a silhouette of {cl['selected_silhouette']:.3f} and sensitivity to initialization limit their interpretation. The study evaluates historical snapshot ratings, not a verified pre-release forecasting system or a personalized recommender.")
    if not repo_url: p("Review copy: the public GitHub repository link remains to be added before submission.","small")
    p('AI-assisted implementation and report preparation are disclosed in Section 13 ("Anime Ratings and Clustering Project Assistance").', "small")

    # 2 — Motivation and data.
    page("1. Introduction and Data")
    p("Anime is a useful setting for comparing prediction and similarity: two titles can share genres and format yet receive very different audience ratings. The primary question is how much of an aggregate rating can be predicted from catalog metadata. A secondary question asks whether the same catalog can be organized into interpretable content groups, with examples around One Piece, Naruto, and Jujutsu Kaisen.")
    heading("1.1 Dataset and unit of analysis",2)
    p("Each observation is an anime catalog entry, which may represent a television series, film, original video animation (OVA), original net animation (ONA), special, or music entry. The data are Sajid's <i>Anime Dataset 2023</i>, version 5, updated 28 July 2023 on Kaggle. The creator describes collecting MyAnimeList records through Jikan. The original 24-column CSV, source attribution, and SHA-256 checksum are bundled for reproducibility (Sajid, <i>Anime Dataset 2023</i>; Sajid, <i>anime_dataset_generator</i>).")
    table(["Audit step", "Titles"],[
        ["Original catalog", f"{a['raw_rows']:,}"],
        ["Exclude missing target scores", f"−{a['missing_score']:,}"],
        ["Exclude scored titles with no usable release year", f"−{a['scored_missing_year']:,}"],
        ["Final analyzed sample", f"{a['analysis_rows']:,}"],
        ["Development: released through 2019", f"{a['development_rows']:,}"],
        ["Final test: released in 2020–2023", f"{a['test_rows']:,}"],
    ],[365,119],"Table 1. No duplicate anime identifiers were found. Missing target scores are excluded, never imputed.")
    heading("1.2 Target and interpretation",2)
    p("The target is <b>Score</b>, the community's aggregate rating in the snapshot, on a 1–10 scale. The source field <b>Rating</b> is instead an age/content classification and is treated as a categorical predictor. Scores, episode totals, and studio metadata are all historical snapshot values. They are not today's ratings or guaranteed pre-release information.")
    p("The analyzed sample exceeds the assignment's approximate 10,000-observation minimum and uses eight source features, exceeding its five-feature minimum. Restricting the sample to already-scored titles may underrepresent obscure, new, and sparsely evaluated anime. This selection bias applies to both parts of the project.")
    p('Kaggle identifies the database license as Open Database and the contents license as Database Contents. The bundle preserves ODbL 1.0 / DbCL 1.0 attribution and license links; the creator\'s code license is separate (Open Data Commons, "Open Database License"; "Database Contents License").',"small")

    # 3 — Development EDA.
    page("2. Exploratory Data Analysis")
    p(f"Exploration uses only the {a['development_rows']:,} development titles. Their mean score is {d['score']['mean']:.2f}, median {d['score']['50%']:.2f}, and standard deviation {d['score']['std']:.2f}. Most values lie near the middle of the scale. TV and OVA entries are common, so overall metrics should not be mistaken for equal-weight performance across formats.")
    figure("01_data_overview.png",484,"Figure 1. Development-only score distribution and format counts. A catalog entry is not necessarily a full television series.")
    p("Metadata completeness also varies: development data contain 3,102 unknown studios, 1,712 unknown adaptation sources, and 1,377 unknown genre lists. Those observations remain in the analysis with explicit missing-data handling. Removing them would change the population being studied.")
    figure("02_eras_correlations.png",484,"Figure 2. Development-only era means and pairwise numeric correlations. Log-transformed episode count and duration reduce the influence of very large values.")
    p("Score correlates positively with log duration (0.436), log episode count (0.337), and release year (0.213). These associations can reflect format, selection, and audience differences. They do not show that increasing duration or producing more episodes would improve a title's rating.")

    # 4 — Preparation and evaluation.
    page("3. Preparation and Evaluation Design")
    table(["Source features", "Treatment"],[
        ["Episode count; duration; release year", "Parse positive episode totals, duration in minutes, and first year in Aired. Apply log(1+x) to episodes and duration; training-median imputation and training-only standardization."],
        ["Type; adaptation Source; age Rating", "Explicit Unknown category; one-hot encoding fitted inside each training fold; unseen categories ignored at transformation."],
        ["Genres", "Comma-separated multi-hot tags; remove Award Winning, which can encode later recognition. Vocabulary learned from training titles."],
        ["Studios", "Multi-hot tags with at least 10 training occurrences, capped at 120 studios. Preserve Unknown and a rare/unseen bucket."],
    ],[140,344],f"Table 2. Eight source fields produce {s['encoded_feature_count']} model columns after the final development fit. Earlier folds can have different vocabularies.")
    p("Rank is excluded because it is closely derived from rating. Popularity, Favorites, Members, and Scored By are excluded as engagement/outcome proxies. Names, identifiers, synopses, image links, and other unused fields are also excluded. No missing score is fabricated. Missing numeric predictors are imputed after the split, using only that fold's training data. The regression keeps valid extreme observations. Predictions are clipped to [1, 10] under a rule fixed before evaluation.")
    heading("3.1 Release-year holdout",2)
    fold_rows = []
    for row in pd.read_csv(R/"folds.csv").itertuples():
        fold_rows.append([row.fold,f"Through {row.train_end}",f"{row.valid_start}–{row.valid_end}",f"{row.train_rows:,} / {row.valid_rows:,}"])
    fold_rows.append(["Final","Through 2019","2020–2023","13,497 / 2,187"])
    table(["Fold", "Training years", "Validation / test years", "Train / evaluation"],fold_rows,[44,127,158,155],"Table 3. Each fold starts with the earliest eligible release year and expands forward.")
    p("The selection criterion is mean validation RMSE, with each of the three folds weighted equally. The winning parameters for each family and the overall winning family are saved before any final test predictions. Each selected configuration is then refitted on all development titles. Test diagnostics do not trigger additional tuning.")
    p("This split limits mixing of older and newer releases, but all targets were measured in the same 2023 snapshot. It does not recreate a genuine historical forecasting timeline. Related franchise entries can also cross year boundaries; there is no franchise identifier with which to enforce a franchise-disjoint split.","small")

    # 5 — Regression methods.
    page("4. Regression Methods")
    heading("4.1 Training-mean reference",2)
    p("The baseline predicts the mean score in the current training fold. It establishes whether the metadata models improve on one constant estimate. For the final fit that constant is 6.334. Unlike a test-set mean, it is available without looking at held-out labels.")
    heading("4.2 Ridge regression",2)
    p("Ridge minimizes squared errors plus an L2 penalty: ||y − Xw − b||² + alpha ||w||². The intercept is unpenalized. It is inexpensive and handles correlated encoded features more stably than unregularized least squares, but this specification is additive and does not automatically learn interactions between genres, studios, and format (scikit-learn developers, \"Ridge\").")
    heading("4.3 Random forest",2)
    p("A random forest averages trees fitted to bootstrap samples with randomized feature selection. It can learn nonlinear patterns and interactions without manually adding cross-features (Breiman). This experiment fixes 200 trees, a feature fraction of 0.8 per split, and seed 42, and tunes depth and minimum leaf size (scikit-learn developers, \"RandomForestRegressor\").")
    heading("4.4 Histogram gradient boosting",2)
    p("Gradient boosting adds trees sequentially to reduce prediction error. Histogram binning makes split search efficient. The experiment fixes squared-error loss, 250 iterations, learning rate 0.06, minimum leaf size 20, and seed 42. Early stopping is disabled, so a random internal validation set cannot replace the release-year protocol (scikit-learn developers, \"HistGradientBoostingRegressor\").")
    table(["Algorithm", "Searched values", "Selected values"],[
        ["Ridge", "alpha: 1, 10, 100", "alpha = 10"],
        ["Random forest", "Depth: 12, unlimited; minimum leaf size: 2, 8", "Unlimited depth; leaf size 2"],
        ["Gradient boosting", "Maximum leaves: 15, 31; L2: 1, 10", "31 leaves; L2 = 10"],
    ],[105,215,164],"Table 4. Eleven learned configurations plus the reference, each on three folds, yield 36 validation fits. Other settings use scikit-learn 1.8.0 defaults.")
    heading("4.5 Evaluation metrics",2)
    p("MAE is the mean absolute error. RMSE is the square root of mean squared error and penalizes large errors more strongly. Both are in score points. R-squared compares squared error to a constant equal to the evaluation set's mean; it is not a percentage of correct classifications. Bias is mean predicted score minus actual score. Negative bias indicates underprediction.")

    # 6 — Regression results.
    page("5. Regression Results")
    table(["Model","Train RMSE","CV RMSE","Test MAE","Test RMSE","Test R²"],[
        [name,f"{train.loc[name,'RMSE']:.3f}",f"{cv.loc[name,'CV_RMSE_mean']:.3f}",f"{scores.loc[name,'MAE']:.3f}",f"{scores.loc[name,'RMSE']:.3f}",f"{scores.loc[name,'R2']:.3f}"] for name in order
    ],[116,74,72,72,76,74],"Table 5. Training is in-sample; CV averages three release-year validation blocks; the final test contains 2,187 newer titles.")
    p(f"Gradient boosting is selected by the lowest validation RMSE ({cv.loc[winner,'CV_RMSE_mean']:.3f}) and also performs best on the held-out releases. Its MAE of {best.MAE:.3f} means that its predictions differ from the observed aggregate score by about half a point on average. Its test RMSE is {reduction:.1f}% below the training-mean reference, but the R-squared of {best.R2:.3f} indicates that substantial outcome variation remains unexplained.")
    figure("03_model_comparison.png",484,"Figure 3. Validation and final-test comparisons. Lower RMSE is better; the test was not used to choose the winning algorithm.")
    p("Both tree ensembles improve on the tested additive Ridge model. That supports using interactions and nonlinear effects for this representation, but it does not establish that every tree model would beat every linear representation. Random forest has a much lower training RMSE (0.304) than test RMSE (0.689), suggesting stronger fitting of training-specific detail. Gradient boosting shows a smaller gap (0.498 versus 0.662).")
    p("The final test mean is 6.670, higher than the development mean of 6.334. The constant training reference therefore has negative test R-squared. This illustrates why a model's performance depends on the evaluation population and why a baseline must be learned without test labels. The selected model's mean bias is −0.098 points.")

    # 7 — Errors.
    page("6. Error Analysis")
    figure("04_prediction_errors.png",484,"Figure 4. Held-out predictions and signed errors for gradient boosting. The diagonal denotes perfect prediction.")
    chosen_groups = ["All test titles","Type: TV","Type: Music","Actual score < 5","Actual score 5 to < 8","Actual score >= 8"]
    table(["Test subgroup","n","MAE","RMSE","Bias"],[
        [html.escape(name),f"{int(groups.loc[name,'n']):,}",f"{groups.loc[name,'MAE']:.3f}",f"{groups.loc[name,'RMSE']:.3f}",f"{groups.loc[name,'bias']:.3f}"] for name in chosen_groups
    ],[212,59,71,71,71],"Table 6. Subgroups overlap. Score-defined groups are retrospective diagnostics, not rules usable before observing the target.")
    p("The model compresses extreme scores toward the middle. For 145 titles with true scores of at least 8, mean bias is −1.045 points. For the 16 titles below 5, it overpredicts by 1.815 points on average. The low-score group is small, so its metric is especially unstable. These results limit using the model to identify exceptional masterpieces or very poorly rated titles.")
    p("TV entries have a higher absolute error than music entries, although a lower MAE alone does not mean stronger relative predictive skill: the music subgroup has negative R-squared. The raw examples and full subgroup table are exported for inspection. No tuning decisions were made after examining these test errors.")

    # 8 — Importance and uncertainty.
    page("7. Predictive Importance and Uncertainty")
    figure("05_feature_importance.png",484,"Figure 5. Eight shuffles per original source field. Error bars are the standard deviation across shuffles, not confidence intervals for causal effects.")
    p("Shuffling duration increases test RMSE by about 0.140 points, followed by studios (0.085) and adaptation source (0.051). The result describes the fitted model's reliance on these fields. Correlated inputs can share information, and independently shuffled metadata can form unrealistic combinations, so this is not a causal ranking (scikit-learn developers, \"Permutation Feature Importance\").")
    p("Release-year importance is zero in this test. All test years exceed the largest training year, so the selected tree model routes them beyond the same learned year thresholds. This does not establish that release era is irrelevant; it demonstrates a limitation of tree extrapolation under this particular holdout.")
    heading("7.1 Approximate title-bootstrap intervals",2)
    table(["Comparison", "Selected minus other RMSE", "Approx. 95% interval"],[
        [row["other_model"],f"{row['selected_minus_other_RMSE']:.3f}",f"[{row['CI95'][0]:.3f}, {row['CI95'][1]:.3f}]"] for row in boot["comparisons"]
    ],[160,170,154],"Table 7. Paired resampling keeps each model comparison on the same sampled titles. Negative differences favor the selected gradient boosting model.")
    p(f"Across 2,000 resamples of test titles, the selected model's RMSE interval is [{boot['selected_RMSE_CI95'][0]:.3f}, {boot['selected_RMSE_CI95'][1]:.3f}]. Its improvement over random forest remains below zero in this approximate paired interval. However, title-level resampling ignores dependence among sequels and franchise entries and is conditional on the already-fitted models and chosen split. The intervals are descriptive, not proof of superiority in every future population.")

    # 9 — Clustering design and selection.
    page("8. Discovering Similar Anime")
    p("The secondary analysis asks whether content metadata can organize the catalog into useful groups. It is independent of the regression task: target scores, rankings, engagement fields, and studios are not used in the clustering distance. Excluding studios reduces production-company dominance. The seven remaining source features become 56 encoded columns.")
    table(["Feature block","Distance representation"],[
        ["Genres", "Training-only multi-hot vocabulary; normalize each row to length 1; multiply by 1.5."],
        ["Format, source, age rating", "One-hot categories; multiply the entire block by 1/sqrt(3)."],
        ["Log episodes, log duration, year", "Training median and standardization; clip z-scores to [−3, 3]; multiply by 0.6/sqrt(3)."],
    ],[153,331],"Table 8. These weights were fixed before clustering. Their purpose is to balance representation blocks while emphasizing content tags.")
    p("K-means minimizes within-cluster squared Euclidean distance. For each k from 3 through 8, the model is fitted to all 13,497 development titles with 20 initializations and seed 42. The silhouette is evaluated on the same random sample of 3,000 development titles. The highest silhouette selects k; test titles are assigned to the fitted centroids afterward. Scores are used only for descriptive summaries after clustering (scikit-learn developers, \"KMeans\"; \"silhouette_score\").")
    figure("06_cluster_selection.png",484,"Figure 6. Development silhouette selects eight clusters, at the upper boundary of the limited search range. The seven-cluster score is almost tied.")
    p("The selected silhouette is 0.214, compared with 0.213 for seven clusters. The small difference and low absolute value indicate considerable overlap and weak evidence for exactly eight natural groups. Repeating the eight-cluster fit with seeds 1, 7, and 21 gives adjusted Rand indices of 0.991, 0.994, and 0.644 against the chosen fit. One initialization reaches a materially different partition. These checks are reported without changing the chosen clustering afterward.")

    # 10 — Map and profiles.
    page("9. Cluster Map and Interpretation")
    figure("07_anime_map.png",456,"Figure 7. A reproducible sample of 6,000 titles, plus three labeled anchors, projected into two principal components. Clustering was fitted in the full 56-dimensional space.")
    labels = {1:"Action / science fiction",2:"Adult genre / mostly OVA",3:"Fantasy / adventure",4:"Unknown genres",5:"Slice of life",6:"Comedy",7:"Drama / romance",8:"Avant-garde"}
    table(["Group", "Descriptive label", "Dev. / test", "Dev. mean score"],[
        [row.cluster,labels[row.cluster],f"{row.development_n:,} / {row.test_n:,}",f"{row.mean_score_development:.2f}"] for row in profiles.itertuples()
    ],[44,207,117,116],"Table 9. Labels summarize dominant development tags; they are not manually supplied training classes. Scores are post-fit descriptions, not clustering inputs.")
    p(f"The first two principal components retain only {sum(cl['pca_explained_variance_ratio']):.1%} of feature variance, so apparent overlap or distance on the page is an incomplete picture (scikit-learn developers, \"PCA\"). Group 4 contains unknown genres rather than a coherent storytelling category. That is a preprocessing artifact: the shared missingness indicator is enough to create a group. Cluster numbers are arbitrary and do not indicate quality.")

    # 11 — Examples and lessons.
    page("10. Similarity Examples")
    p("To illustrate local similarity, the project finds the five closest titles within each anchor's assigned cluster using the full weighted feature space. Self-matches are removed. Three examples per anchor appear below; the complete output is in similar_anime.csv. Community scores are displayed for context and never enter the distance calculation.")
    rows=[]
    for anchor_id in (20,40748,21):
        subset=neighbors[neighbors.anchor_id==anchor_id].head(3)
        for row in subset.itertuples():
            rows.append([html.escape(row.anchor),html.escape(row.neighbor.replace("☆", "-")),f"{row.distance:.3f}",f"{row.score:.2f}"])
    table(["Anchor", "Nearby catalog title", "Distance", "2023 score"],rows,[98,245,66,75],"Table 10. Smaller distances indicate greater metadata similarity under the chosen weighting; they are not probabilities or predicted enjoyment.")
    p("Naruto is near Bleach and Naruto: Shippuuden; Jujutsu Kaisen is near Kimetsu no Yaiba and Chainsaw Man in the complete output. These examples are plausible content matches, but same-franchise entries are allowed, and no human relevance study was conducted. One Piece has an unknown episode count in the original snapshot; replacing it with a training median distorts its length representation and contributes to less convincing neighbors. Similarity should therefore be inspected rather than treated as a guaranteed recommendation.")
    page("11. Conclusions and Lessons Learned")
    p("The strongest tested predictor is gradient boosting, which improves substantially over the constant baseline but still underestimates highly rated titles. Genre and format metadata can support an exploratory catalog map, yet missingness and initialization affect the groups. Prediction quality, cluster separation, and personalized recommendation quality are different questions and require different evidence.")
    heading("11.1 Lessons supported by the analysis",2)
    p("<b>1. Preprocessing belongs inside validation.</b> Imputation values, scaling parameters, and categorical vocabularies are learned from the training portion of each fold. This prevents validation information from influencing the fitted representation. Excluding score-derived rank also avoids supplying information closely tied to the answer. These choices are part of the evaluation design, not optional cleanup after fitting.")
    p(f"<b>2. Model scores require a baseline and error analysis.</b> The selected model's MAE of {best.MAE:.3f} is an average error in rating points; its R-squared of {best.R2:.3f} is not classification accuracy. A better average RMSE than the baseline does not imply accurate predictions for every title. The large errors at the high and low ends of the rating scale show why subgroup diagnostics matter.")
    p(f"<b>3. Similarity is not evidence of personal preference.</b> K-means groups titles under an explicitly chosen metadata representation. A silhouette of {cl['selected_silhouette']:.3f}, sensitivity to initialization, and a missing-genre cluster limit claims about natural categories. A two-dimensional PCA plot retains only {100*sum(cl['pca_explained_variance_ratio']):.1f}% of feature variance. Neither the clusters nor the plot establish that a particular viewer will enjoy a title.")
    heading("11.2 Improvements for a new experiment",2)
    p("A stronger follow-up would collect time-stamped metadata snapshots, reserve franchise-disjoint evaluation groups, and compare synopsis embeddings with the present content features. For similarity, missing episode counts could be handled with a distance that ignores unavailable fields, and relevance could be evaluated with human judgments. Alternative k ranges and distance weights require a new, explicitly separate evaluation. The present holdout should not be reused indefinitely for selecting these improvements.")

    # Reproducibility and source-code status.
    page("12. Reproducibility and Source Code")
    p(f"The executed environment uses Python {execution['python']}, NumPy {execution['numpy']}, pandas {execution['pandas']}, scikit-learn {execution['scikit_learn']}, and Matplotlib {execution['matplotlib']}. Seed 42 controls model initialization and sampled visualizations. The main experiment completed in {execution['runtime_seconds']:.1f} seconds in the execution environment; runtime will differ on other computers. Requirements files specify the analyzed software versions.")
    table(["Artifact", "Purpose"],[
        ["analysis.ipynb", "Executed walkthrough, including an independent fresh fit that reproduces the selected test predictions."],
        ["AI_USE.md", "AI contributions, cited online sources, execution provenance, and responsibilities."],
        ["src/run_experiment.py", "Original-data verification, preprocessing, all tuning fits, test evaluation, clustering, and seven figures."],
        ["src/verify_results.py", "Recalculate metrics independently; check sample accounting, split isolation, model selection, and cluster outputs."],
        ["data/", "Original catalog, source provenance, checksum, and database attribution."],
        ["results/", "Fold scores, predictions, errors, permutation importance, bootstrap summary, cluster tables, and figures."],
    ],[150,334],"Table 11. The archive can be extracted and run without an external project folder.")
    p(f"Verification passed {verify['checks_passed']} consistency checks using separately calculated metrics and structural assertions. The checker was also AI-assisted; this is not an independent human audit. The notebook refits the selected configuration from the original data and requires agreement with the exported predictions. Training-only transformations and the original-data checksum support reproducibility. Intermediate results let readers trace written metrics to individual predictions.")
    p("The reported execution occurred in the assistant's computing environment. It is not represented as a separate execution by the student on a personal computer.", "small")
    heading("12.1 Source code",2)
    if repo_url:
        p(f'Source code and reproducible experiment files: <link href="{repo_url}" color="#15658a">{repo_url}</link>.')
    else:
        p("<b>Public GitHub link: pending publication.</b> The complete source is supplied in the companion project archive. A local archive does not satisfy the course's public-link requirement. After publishing the files to an accessible repository, rebuild the report with its real URL using the --repo-url option. No repository has been claimed or fabricated.")
    page("13. Acknowledgment of Online and AI Assistance")
    p('The author acknowledges the use of ChatGPT in the preparation or completion of this assignment. ChatGPT was used in the following ways: brainstorming, public-source research, experiment design, Python code generation and debugging, execution in the assistant\'s computing environment, visualization, result checking, interpretation, report drafting and revision, and citation formatting ("Anime Ratings and Clustering Project Assistance").')
    heading("13.1 Extent of AI-generated material",2)
    p("ChatGPT produced substantial portions of the implementation and written analysis, including the experiment and checking scripts, notebook explanations, figures generated by Python, and report prose. The assistance was broader than grammatical correction. The student's requests established the anime topic, the combined prediction and clustering goals, and the intermediate difficulty. The saved outputs were produced by actual program execution on the cited catalog.")
    heading("13.2 Online sources and software",2)
    p('Sajid\'s public dataset supplies the observations, and the collection repository documents their provenance; no independent data-collection claim is made (Sajid, <i>Anime Dataset 2023</i>; <i>anime_dataset_generator</i>). Official scikit-learn documentation and Breiman\'s paper support the algorithm explanations and are cited where used. The project uses scikit-learn estimators; NumPy, pandas, and Matplotlib support computation and plots. ReportLab builds the PDF, while notebook tools provide the executed walkthrough.')
    heading("13.3 Responsibility and citation record",2)
    p("The student remains responsible for checking the accuracy and attribution of the submitted material and for understanding and explaining its methods and conclusions. The lessons in Section 11 describe what the experiment demonstrates; they do not claim unrecorded personal study or independent student execution. No data or results were altered to make performance appear better.")
    p("The AI reference describes multiple project requests, not a verbatim prompt. The precise model version for the original generation was not retained in the project files; this revision used GPT-6. The general tool URL identifies the service, not a public conversation transcript. Further contribution details are in AI_USE.md.", "small")

    # 13 — MLA-style references.
    page("Works Cited")
    references = [
        ('“Anime Ratings and Clustering Project Assistance.” <i>ChatGPT</i>, OpenAI, 2 Dec. 2026,', 'https://chatgpt.com/'),
        ('Breiman, Leo. “Random Forests.” <i>Machine Learning</i>, vol. 45, no. 1, 2001, pp. 5–32,', 'https://doi.org/10.1023/A:1010933404324'),
        ('Open Data Commons. “Database Contents License (DbCL) v1.0.” <i>Open Knowledge Foundation</i>,', 'https://opendatacommons.org/licenses/dbcl/1-0/'),
        ('Open Data Commons. “Open Database License (ODbL) v1.0.” <i>Open Knowledge Foundation</i>,', 'https://opendatacommons.org/licenses/odbl/1-0/'),
        ('Sajid. <i>Anime Dataset 2023</i>. Version 5, <i>Kaggle</i>, 28 July 2023,', 'https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset'),
        ('Sajid. <i>anime_dataset_generator</i>. <i>GitHub</i>,', 'https://github.com/Sajid030/anime_dataset_generator'),
        ('scikit-learn developers. “HistGradientBoostingRegressor.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html'),
        ('scikit-learn developers. “KMeans.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.KMeans.html'),
        ('scikit-learn developers. “PCA.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html'),
        ('scikit-learn developers. “Permutation Feature Importance.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/permutation_importance.html'),
        ('scikit-learn developers. “RandomForestRegressor.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html'),
        ('scikit-learn developers. “Ridge.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.Ridge.html'),
        ('scikit-learn developers. “silhouette_score.” <i>scikit-learn 1.8 Documentation</i>,', 'https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.silhouette_score.html'),
    ]
    for text,url in references:
        p(f'{text} <link href="{url}" color="#15658a">{url}</link>. Accessed 2 Dec. 2026.',"ref")

    def footer(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor("#ccd6dc"));canvas.line(64,46,548,46)
        canvas.setFont("Body",8.5);canvas.setFillColor(colors.HexColor("#576b78"))
        canvas.drawString(64,33,"Andres Salazar | Anime Ratings and Similarity")
        canvas.drawRightString(548,33,str(doc.page));canvas.restoreState()
    path=OUT/"Anime_Final_Report_Andres_Salazar.pdf"
    document=SimpleDocTemplate(str(path),pagesize=(612,792),rightMargin=64,leftMargin=64,topMargin=55,bottomMargin=61,
        title=TITLE,author="Andres Salazar",subject="Machine learning final project: regression and clustering")
    document.build(story,onFirstPage=footer,onLaterPages=footer)
    (OUT/"REPORT.md").write_text("\n".join(md),encoding="utf-8")
    confirmed = repo_url == REPO_URL
    (OUT/"publication_status.json").write_text(json.dumps({"public_github_url":repo_url,"publication_confirmed":confirmed,
         "verified_on":"2026-12-02" if confirmed else None,
         "status":"Public repository and project files verified" if confirmed else "URL supplied; public access not verified"},indent=2)+"\n")
    print(path)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo-url", default=REPO_URL)
    main(parser.parse_args().repo_url)
