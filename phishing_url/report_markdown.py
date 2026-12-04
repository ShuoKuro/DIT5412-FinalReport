from textwrap import dedent


def markdown(text: str) -> str:
    return dedent(text).strip()


TITLE = markdown("""
# Phishing URL Detection: Integrated Analytical Report

## Full-dataset auditing, unsupervised risk profiling, and supervised classification

**Course:** DIT5412 — Data Science  
**Date:** December 2026  
**Group Members:** Fok Ho Yin (250346236), Yeung Chun kit (250276567), Chu Lok Hang (250511652), Au-Yeung Man Ching Rachel (250346168)

### Abstract

This report evaluates whether URL-derived measurements can support accurate phishing detection without relying on raw web text or external retrieval. The analysis uses a frozen local copy of the UCI PhiUSIIL Phishing URL Dataset and connects three stages: a full-dataset audit, exploratory and unsupervised analysis, and supervised classification under two feature representations. The full representation contains 50 numeric predictors, while the strictly URL-only representation contains 22 predictors describing URL structure, lexical composition, or closely related scores. Every supervised result is measured on the same frozen 6,000-row test set.

The official raw label semantics are preserved explicitly: raw label 1 denotes Legitimate and raw label 0 denotes Phishing. A separate modeling target, is_phishing, reverses this encoding so that positive class 1 always means Phishing. The principal finding is that strong performance does not require the entire webpage feature set. The URL-only RBF support vector machine achieves an F1-score of 0.999611 with two false negatives and no false positives, providing the best F1-score while using fewer than half of the full predictors. Nevertheless, the report treats this as evidence within one static, randomly split dataset rather than as a guarantee of operational superiority. Particular attention is therefore given to leakage controls, unstable small clusters, multicollinearity, unbounded regression scores, asymmetric error costs, temporal drift, and the need for prospective validation.
""")

RESEARCH = markdown("""
## 1. Research Questions and Operational Context

The study addresses three connected questions. First, which URL and webpage measurements differentiate legitimate and phishing records in the frozen data, and which variables carry redundant information? Second, can unsupervised clustering reveal interpretable risk profiles without using the label during fitting? Third, how much predictive performance is lost when webpage-derived predictors, including title-match scores that require a webpage title, are removed and only URL-related predictors remain?

These questions serve different analytical purposes. Exploratory effect sizes describe associations, K-means explores the geometry of the standardized feature space, and supervised models estimate classification performance on held-out records. None of these approaches independently establishes causation. The operational objective is also deliberately asymmetric: a false negative allows a phishing page through the screening process, whereas a false positive incorrectly challenges or blocks a legitimate page. A useful model must therefore be discussed in terms of both kinds of error, not accuracy alone. The final recommendation considers whether a lightweight first stage can reserve more expensive webpage-derived analysis for ambiguous cases.
""")

SETUP = markdown("""
### Notebook Environment and Display Setup

The next code cell prepares the reproducible Python environment. It imports `run_pipeline`, `run_stage2_pipeline`, and `run_supervised_pipeline` for the three analytical stages, loads the frozen-reference validators, and imports helpers for the final comparison plots. It also defines `show_table` and `show_artifact` so that every displayed dataframe receives a numbered caption and every figure is embedded at a readable width. Project paths are derived from the working directory rather than written as machine-specific absolute paths. No result is printed to a terminal stream.
""")

DATA = markdown("""
## 2. Dataset Provenance, Label Semantics, and Full-Dataset Audit

The official downloadable source is the **UCI Machine Learning Repository — PhiUSIIL Phishing URL Dataset** (https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset, Prasad & Chandra, 2023). The frozen source archive contains 235,795 records and 56 columns. According to the official label definition used in this project, raw label 1 denotes Legitimate and raw label 0 denotes Phishing. The full audit therefore identifies 134,850 Legitimate records (57.1895%) and 100,945 Phishing records (42.8105%). These raw labels are retained for provenance. A separate modeling variable, is_phishing, is constructed as one minus the raw label, giving 134,850 records with is_phishing = 0 (Legitimate) and 100,945 records with is_phishing = 1 (Phishing). Every downstream class description, coefficient direction, cluster rate, and confusion matrix uses this modeling target.

No missing cells, completely duplicated rows, negative-value flags, infinite values, or inferred range violations were found. Sixteen numeric columns triggered the three-IQR extreme-value screen. These observations were retained because extreme counts or lengths can represent genuine URL and webpage behavior; an IQR flag is not automatic evidence of invalid data.

Five raw string or identifier columns—FILENAME, URL, Domain, TLD, and Title—were excluded from the predictor matrix together with the two separately retained label fields. This leaves 50 numeric full predictors. The URL-only list contains 22 predictors and excludes webpage construction, resource, redirect-behavior, and title-derived measurements. In particular, URLTitleMatchScore and DomainTitleMatchScore both require a webpage title and are not purely URL-level features. All analysis uses the local fixed archive and its existing labels; no external webpage is fetched and no private information is collected.

The next code cell executes `run_pipeline` to perform the full audit, feature classification, stratified 30,000-row sample, and stratified 24,000/6,000 train/test split with seed 42. It silently checks the result against the frozen reference and displays Tables 1–3: the audit and split overview, raw class distribution, and retained three-IQR flags.
""")

LEAKAGE = markdown("""
## 3. Sampling, Frozen Splits, and Leakage Prevention

The pipeline first applies exact-row deduplication, even though the audit finds zero duplicates. It then uses random seed 42 to draw a stratified 30,000-row modeling sample and applies a second stratified split with the same fixed seed, producing 24,000 training and 6,000 test records. Stratification uses the two official raw-label groups so that the original frozen row assignments remain identical after the semantic correction; model fitting uses only is_phishing. The sample contains 17,157 Legitimate and 12,843 Phishing records. The training split contains 13,726 Legitimate and 10,274 Phishing records, while the test split contains 3,431 and 2,569 respectively.

Preprocessing is fitted separately for each feature representation and only on training data. Median imputation and StandardScaler parameters are learned from the 24,000 training rows; the test set is transformed but never fitted. K-means follows the same train-only rule, with is_phishing introduced only after cluster assignment for post-hoc profiling. EDA feature ranking and visual analysis also use training data rather than selecting features by test performance. Source row identifiers and split assignments are persisted. Finally, the Notebook verifies the source archive, train, test, and split-index SHA-256 hashes, along with frozen K-means and supervised metrics. These checks make numerical drift a hard failure rather than a silent change.

The next code cell constructs Tables 4 and 5. Table 4 verifies the 50-predictor full and 22-predictor URL-only representations. Table 5 combines archive provenance, the random seed, zero train/test source-ID overlap, exclusion boundaries, label semantics, and frozen-reference enforcement into one reproducibility and leakage-control summary.
""")

EDA = markdown("""
## 4. Exploratory Analysis: Effect Sizes, Summary Statistics, and Collinearity

The next code cell executes `run_stage2_pipeline`, silently validates its frozen outputs, and computes train-only EDA class effects, descriptive statistics, and Pearson correlations. It then renders Tables 6–8 and the class-distribution plot. Neither the remaining modeling-sample records nor the 6,000-row test set contributes to these feature diagnostics.

Training-only effect sizes show the correct risk directions. URLSimilarityIndex has the largest absolute standardized mean difference, with Cohen's d of -3.1125 when the phishing mean is compared with the legitimate mean: its mean is 100 among Legitimate records and 49.787 among Phishing records. HasSocialNet (d = -2.7489), HasCopyrightInfo (d = -2.3392), HasDescription (d = -2.0582), HasSubmitButton (d = -1.4859), and IsHTTPS (d = -1.4612) are also substantially lower among Phishing records. Histograms, class-grouped boxplots, and the formatted count-mean-standard deviation-quartile-range summary table make these contrasts and scales visible, but they do not establish independent causal effects.

The correlation analysis identifies 13 feature pairs with absolute Pearson correlation of at least 0.85. DomainTitleMatchScore and URLTitleMatchScore correlate at 0.9622, NoOfObfuscatedChar and NoOfAmpersandInURL at 0.9324, and URLLength and NoOfLettersInURL at 0.9304. Other high correlations connect URL length with digit and special-character counts. This structure is substantively plausible because many features are deterministic functions of the same string or title. It also means that coefficient magnitudes should not be interpreted as independent causal contributions. Removing every correlated variable would nevertheless be premature: correlated measurements can still stabilize prediction, and nonlinear models may exploit them differently from linear models.
""")

EDA_PLOTS = markdown("""
### Intermediate Visual EDA Insights

The next code cell displays `key_feature_distributions.png`, `class_boxplots.png`, and `correlation_heatmap.png`. The distributions and boxplots show sharp class separation on URLSimilarityIndex and HasSocialNet, while the binary indicators are highly skewed rather than normally distributed. The heatmap exposes redundant URL-count and length clusters, reinforcing that the features share construction logic. Together, these views motivate standardized distance-based clustering and regularized or nonlinear classifiers, while cautioning against treating individual coefficients as independent causal effects.
""")

KMEANS = markdown("""
## 5. K-means Risk Profiling and the Extreme Micro-cluster

Inside `stage2`, the core scikit-learn pipeline applies `SimpleImputer(strategy="median")` and `StandardScaler()` on training data only, followed by `KMeans(n_clusters=k, random_state=42, n_init=20, algorithm="lloyd")` for k = 2..8. The 50 standardized predictors are used without labels. The next code cell renders Tables 9 and 10 and the Elbow and Silhouette plots, allowing the selection statistics to be inspected together.

The Elbow method selects three, while the largest sampled Silhouette score occurs at two. The reported Silhouette values for two and three are identical at the displayed precision, and three lies well within the selection rule's 0.02 tolerance. Moving from two to three clusters reduces inertia by 11.8067%, compared with subsequent smaller reductions. The recommended three-cluster solution therefore balances compactness against additional structure rather than maximizing one statistic mechanically.

Post-hoc is_phishing rates reveal a large high-risk Cluster 2: 10,356 training records have a phishing proportion of 98.2136%, with 98.3372% in test. It combines lower URLSimilarityIndex, HasSocialNet, HasCopyrightInfo, HasDescription, and IsHTTPS with higher special-character, digit, and letter ratios. Cluster 0 is the broad low-risk profile, containing 13,642 training records with 0.7404% phishing and 3,413 test records with 0.7325%. Its means show the opposite pattern, including high URLSimilarityIndex and webpage trust indicators. Broad high- and low-risk names are assigned only to clusters meeting a minimum support of 240 training records.

Cluster 1 requires separate treatment. It contains only two training records and one test record. Its training means include 1,898 digits in the URL, 369 obfuscated characters, 164 equals signs, and 457 other special characters—extraordinary standardized deviations from the overall means. All three assignments happen to be Phishing, giving an observed rate of 100%, but this tiny sample cannot support a stable high-risk estimate. It is better understood as an extreme outlier or data-audit queue. Cluster identifiers are arbitrary, K-means is not a classifier, and neither this micro-cluster nor the larger profiles should drive policy without additional investigation.
""")

KMEANS_PROFILE = markdown("""
### Post-hoc Cluster Profiling

The next code cell computes the displayed post-hoc `is_phishing` rates across train, test, and the modeling sample in Table 11, followed by unscaled training feature means for Clusters 0, 1, and 2 in Table 12. Labels enter only after cluster assignment. The broad contrast between Clusters 0 and 2 links the geometry to phishing risk, while Cluster 1's extreme character counts and tiny support explain why it is treated as an outlier micro-cluster for review rather than a dependable risk segment.
""")

LINEAR = markdown("""
## 6. Supervised Training and Linear Regression as a Classification Baseline

The next code cell executes `run_supervised_pipeline()` with preprocessing fit on train only. For both the 50 full and 22 URL-only features, the scikit-learn pipelines use `SimpleImputer(strategy="median")` plus `StandardScaler()` and fit `LinearRegression()`, `LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, random_state=42)`, and `SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=42)`. Frozen-reference assertions remain silent. The cell then displays Table 13 and the linear-regression out-of-range chart.

Linear regression is fitted to is_phishing and thresholded at 0.5. It performs strongly as a baseline: F1 is 0.998245 with all 50 predictors and 0.992154 with 22 URL-only predictors. Full features reduce false negatives from 40 to nine, while both configurations produce zero false positives on this test set. These results show that much of the class separation is already accessible through a linear combination of standardized measurements.

The raw predictions also expose a theoretical mismatch between ordinary least squares and a Bernoulli target. With full features, 1,528 predictions (25.47%) fall below zero and 888 (14.80%) exceed one, giving 2,416 out-of-range predictions (40.27%). With the corrected 22-feature URL-only representation, 270 predictions (4.50%) fall below zero and 858 (14.30%) exceed one, totaling 1,128 (18.80%). Linear regression does not constrain its output to the unit interval, and its constant-variance error assumption does not match a binary response. Thresholding can still produce a useful classifier, but the score is not a probability and should not be presented as one. Logistic regression is the more coherent linear probabilistic baseline.
""")

LOGISTIC = markdown("""
## 7. Logistic Regression: Probability Output and Coefficient Interpretation

The next code cell extracts the largest positive and negative train-standardized coefficients from both fitted `LogisticRegression` models. It displays the resulting directions and magnitudes in Table 14 and embeds `logistic_coefficients.png`, making the full and URL-only diagnostics directly comparable.

Logistic regression achieves F1 = 0.999416 with full features, producing three false negatives and no false positives. The 22-feature URL-only logistic model remains close at F1 = 0.999221 with four false negatives and no false positives. Probabilities are used for thresholding and ROC-AUC, while coefficients are exported on the median-imputed, train-standardized scale so their directions and relative magnitudes can be inspected.

URLSimilarityIndex has the largest negative coefficient in both configurations: -5.5024 with full features and -8.6773 with URL-only features. This agrees with its lower values among Phishing records and with the broad high-risk cluster profile. IsHTTPS also has a negative coefficient: -3.0998 with full features and -4.4740 with URL-only features. In this dataset, every Legitimate training record has IsHTTPS equal to one, compared with 48.3648% of Phishing training records. The coefficient therefore describes a dataset-specific association, not evidence that HTTPS protects against phishing or that HTTPS causes legitimacy. Both phishing and legitimate pages can use HTTPS, and the feature may encode collection-period or source differences.

Likewise, a similarity score can reflect the reference construction used by the dataset rather than a universally portable mechanism. Collinearity further complicates independent interpretation. Coefficients are consequently used as diagnostic associations that require domain review, not as causal effects or operational rules to be applied blindly.
""")

SVM = markdown("""
## 8. Nonlinear RBF SVM

The next code cell dynamically selects the `nonlinear_svm_rbf` rows from `stage3.comparison` and joins them to `stage3.training_metadata["runs"]`. Table 15 reports test performance together with total and per-class support-vector counts for both feature representations. This keeps the support-vector diagnostics tied to the executed models rather than copied into a static output table.

The radial-basis SVM introduces nonlinear decision boundaries in the standardized feature space, allowing interactions that linear decision rules cannot represent directly. It uses decision scores rather than probability estimates, avoiding an additional probability-calibration layer. The full model uses 596 support vectors, while the corrected 22-feature URL-only model uses 324. The URL-only model also has two false negatives rather than four. Thus, 45.6% fewer support vectors and half the missed phishing cases support a lightweight URL-only first-stage design without sacrificing observed discrimination.

The URL-only RBF SVM reaches F1 = 0.999611 and ROC-AUC = 1.0 with zero false positives. The full RBF model is lower at F1 = 0.999221 with ROC-AUC = 0.9999984. This comparison suggests that the additional webpage features are unnecessary for the best observed nonlinear boundary in this split. It does not prove that URL-only representations will remain superior under drift or on genuinely unseen sources. Near-ceiling results also leave little room for nonlinear improvement, so model choice should consider interpretability, calibration needs, inference cost, and monitoring rather than F1 alone.
""")

COMPARISON = markdown("""
## 9. Comparative Evaluation and Asymmetric Error Costs

The next code cell compiles the unified six-model comparison in Table 16 and the Full versus URL-only tradeoffs in Table 17. It also displays the F1 bar chart, all six confusion matrices, and the dual-panel ROC curves. These outputs use the same frozen 6,000-row test set and expose both ranking and error composition.

Across all six corrected configurations, precision is one: no Legitimate record is incorrectly classified as Phishing, so FP = 0 and TN = 3,431. Differences now concern false negatives among the 2,569 Phishing records. The URL-only RBF SVM performs best, with two false negatives and 2,567 true positives. Full logistic regression has three, full RBF SVM and URL-only logistic regression have four, full linear regression has nine, and URL-only linear regression has 40.

The representation tradeoff is model-dependent. Full features improve linear regression F1 by approximately 0.006091 and reduce false negatives by 31. They provide a smaller logistic benefit, reducing false negatives from four to three. For RBF SVM, the 22-feature URL-only representation is better by two false negatives. Thus, webpage features are valuable for the simple linear baseline but are not uniformly beneficial.

Operationally, a false negative can expose a user to credential theft or malware, while a false positive creates friction, support costs, and potential loss of legitimate access. Zero observed false positives should not lead to an assumption that false alarms are impossible after deployment conditions change. Likewise, the small number of missed phishing cases should not be interpreted as a guarantee of future recall. A handful of cases changes the apparent ranking, so conclusions require validation beyond this single split and an explicit organizational cost ratio for both error types.
""")

TWO_STAGE = markdown("""
## 10. Cross-algorithm Synthesis and Recommended Two-stage Screening Workflow

The intermediate results form one connected phishing-URL detection argument. EDA identifies low URLSimilarityIndex and missing social, copyright, description, and HTTPS indicators as prominent phishing associations, while exposing skew and redundant URL measurements. K-means turns the same standardized geometry into broad low- and high-risk profiles and isolates an extreme micro-cluster. Linear regression confirms substantial linear separability but exposes invalid out-of-range probability scores. Logistic regression supplies bounded probabilities and coefficient directions that agree with EDA and the broad clusters. Finally, the nonlinear RBF SVM captures the remaining interactions and shows that the 22 URL-only predictors produce the best observed F1 with fewer support vectors and false negatives. These complementary insights motivate one workflow rather than four disconnected modeling exercises.

A pragmatic workflow can therefore use the 22-feature URL representation as a lightweight first stage and reserve the 28 additional webpage-derived predictors for targeted review. In the first stage, the URL-only RBF SVM is the strongest candidate on the frozen test evidence, while URL-only logistic regression offers direct probability output when that is important. Cases with confident scores can follow the organization's approved action policy. Cases near a decision boundary, records with anomalous profiles, and first-stage negatives whose false-negative cost is high can be forwarded to a second stage using the full 50-feature model or manual analysis.

The two thresholds and the definition of an uncertainty region must not be selected on the current test set. They should be optimized through cross-validation entirely within the 24,000 training rows, with an explicit cost ratio for false negatives and false positives. If probabilities guide the policy, calibration must also be estimated within that training procedure. The frozen test set should remain untouched until the rule is fixed; a new, genuinely external validation set is preferable before deployment.

The extreme two-record K-means cluster provides a separate reason to include anomaly review rather than forcing every record into an automatic binary action. Operationally, predictions, feature provenance, model versions, and error costs should be logged, with periodic review of both false alarms and newly discovered phishing. This proposal is a decision workflow, not a claim that the current report has already tuned or validated production thresholds.
""")

LIMITATIONS = markdown("""
## 11. Research Limitations and Generalization Risks

The dataset is static and inherits the sampling, labeling, and feature-engineering decisions of its creators. Strong associations such as IsHTTPS may describe the collection process rather than stable properties of the web. Existing labels are accepted as given, so label noise cannot be ruled out. Although the full audit is comprehensive, exact deduplication does not eliminate near-duplicate URLs, related domains, or repeated templates. A random split can allow related patterns to appear on both sides, potentially making generalization look easier than deployment on entirely new infrastructures.

Temporal drift is a further threat. Attackers change domain registration, redirection, hosting, obfuscation, and page composition as defenses evolve. Legitimate sites also change, while new URL services and web technologies alter feature distributions. A model trained on this archive can therefore lose calibration or discriminating power even if its original test metrics remain excellent. The 30,000-row stratified sample preserves class proportions but cannot guarantee coverage of every rare pattern in the full 235,795 records.

No temporal holdout, domain-grouped holdout, external dataset, or prospective trial is available here. K-means profiles are descriptive, logistic coefficients are non-causal, and SVM decision scores are uncalibrated. These limitations require periodic revalidation, drift monitoring, and careful rollback procedures rather than a one-time accuracy claim.
""")

CONCLUSION = markdown("""
## 12. Conclusions and Reproducibility Statement

The corrected analysis shows that URL-derived measurements contain substantial predictive signal in this frozen dataset. EDA now correctly identifies stronger URLSimilarityIndex, social, copyright, description, and HTTPS measurements among Legitimate records. K-means separates a broad high-risk Cluster 2 from a broad low-risk Cluster 0, while the two-record Cluster 1 is retained as an extreme anomaly rather than a stable risk category. Supervised results confirm that the corrected 22-feature URL-only RBF SVM is the most economical leading candidate, with F1 = 0.999611, two false negatives, and no false positives. Full features remain useful as a second-stage representation, particularly for the linear baseline and for cases where URL evidence is uncertain.

The stronger methodological conclusion is that semantic discipline and evaluation discipline matter as much as the headline score. Raw labels are preserved, is_phishing makes the positive class explicit, frozen hashes and source identifiers protect reproducibility, and train-only preprocessing prevents leakage. Explicit out-of-range diagnostics, coefficient caveats, and asymmetric error analysis make the result auditable. Restarting and executing the Notebook reruns all three analytical stages and compares their outputs with the corrected frozen reference. Any mismatch stops execution rather than silently presenting changed evidence. Deployment should nevertheless wait for train-internal threshold selection and external or temporal validation, followed by continuous drift monitoring.
""")

REPRODUCIBILITY = markdown("""
### Automated Reproducibility Check

The final code cell silently verifies that Notebook Markdown exceeds 1,000 English words, execution contains no error or stream outputs, the UCI source archive is present, and train/test source identifiers do not overlap. It emits no terminal or debug output. Full external validation, including frozen analytical metrics, PDF code rendering and layout, and PowerPoint structure, runs separately through `validate_final_delivery.py`.
""")
