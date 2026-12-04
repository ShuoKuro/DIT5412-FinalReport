# Phishing URL Detection — Speaker Notes

- **Course:** DIT5412 — Data Science
- **Presentation Date:** December 6, 2026
- **Strict Time Limit:** 20 minutes — overtime will be cut off
- **Target Pacing:** **18 minutes total**, leaving a **2-minute safety buffer**
- **Slides:** 19

Speak slowly and use short pauses. Do not read every number on the slide. Point to the main result, explain it in simple words, and move on.

## 4-Member Speaking Division

| Speaker | Slides | Target time | Running checkpoint | Main topic |
|---|---:|---:|---:|---|
| Person 1 | 1–5 | ~4.5 minutes | 4:30 | Goal, data, leakage control, and algorithms |
| Person 2 | 6–11 | ~5.5 minutes | 10:00 | Class balance, EDA, and K-means |
| Person 3 | 12–16 | ~4.5 minutes | 14:30 | Supervised models and test results |
| Person 4 | 17–19 | ~3.5 minutes | 18:00 | Tradeoffs, workflow, limitations, and next steps |
| **Total** | **1–19** | **18 minutes** | **18:00** | **2 minutes reserved for delays** |

**Handoff suggestion:** After Slide 5, say, “Now [Name] will show what we found in the data.” After Slide 11, say, “Now [Name] will explain the supervised models.” After Slide 16, say, “Now [Name] will bring the results together and close our talk.” Keep each handoff under five seconds.

## Slide-by-Slide Script

### Slide 1 — Phishing URL Detection

**Target: ~40 seconds**

Good morning. Our project is about detecting phishing URLs. We used the UCI PhiUSIIL dataset and followed one full workflow: data audit, exploratory analysis, clustering, and classification. Our main question is simple: can we get strong results using only URL features, without fetching the whole webpage? Our best URL-only model reached an F1 score of 0.999611 on the frozen test set.

提示：指向標題及三張 KPI 卡；最後指出最佳 F1。

### Slide 2 — Goal and Research Motivation

**Target: ~60 seconds**

Our goal is to catch phishing links accurately while reading as little webpage content as possible. We ask four questions. Which features separate safe and phishing sites? Can clustering find useful risk groups without labels? How well can a model work with only 22 URL features? And how should we handle the two kinds of error? A false negative lets a phishing site through, so it is a security risk. A false positive blocks a safe site, so it creates trouble for users and support teams.

提示：先指目標橫幅，再指向底部紅色 FN 與藍色 FP 卡片作對比。

### Slide 3 — Data Source and Dataset Audit

**Target: ~65 seconds**

We used the PhiUSIIL Phishing URL Dataset from the UCI Machine Learning Repository. The full audit covers 235,795 rows and 56 columns. There are no missing cells and no exact duplicate rows. For modeling, we use 50 numeric or boolean features. The smaller URL-only set has 22 features. It excludes raw strings and scores that need the webpage title. Also, the label direction is important: in our target, one means phishing, even though the raw dataset uses zero for phishing. Everything is local and frozen; we did no live scraping.

提示：指向左方審核表，再指右方「50」和「22」兩張卡片。

### Slide 4 — Leakage-Prevention Pipeline

**Target: ~55 seconds**

This slide shows how we keep the test set honest. We freeze the local data, audit it, take a stratified sample, and then make the train-test split with seed 42. The split has 24,000 training rows and 6,000 test rows. We fit missing-value filling and scaling only on training data. The test data is only transformed. EDA rankings and K-means also use training data only. Finally, SHA-256 hashes let us check that the data and results stay unchanged.

提示：沿上方四個方框由左至右，再沿第二行指出 train-only 與 test transform-only。

### Slide 5 — Algorithms Used and Analytical Roles

**Target: ~50 seconds**

We use four algorithms, and each has a different job. K-means finds groups and unusual URLs without using labels. Linear Regression is a simple baseline, but its scores can go outside the probability range. Logistic Regression gives bounded probabilities and useful coefficient signs. The RBF SVM can learn nonlinear patterns and works well for our URL-only screen. Together, they connect feature patterns, anomalies, and final classification. Now [Name] will show what we found in the data.

提示：逐行指向四種演算法；最後指向底部橫幅並交棒。

### Slide 6 — Class Balance Across Splits

**Target: ~40 seconds**

The train and test sets have almost the same class balance. Training has 13,726 legitimate records and 10,274 phishing records. Test has 3,431 legitimate and 2,569 phishing records. This means our model comparison uses the same kind of class mix. It also means the later error counts are easy to compare across all six models.

提示：指向圖中 train/test 比例，再指出底部兩組實際人數。

### Slide 7 — EDA: Key Feature Distributions

**Target: ~55 seconds**

These training-only plots show very clear differences. URLSimilarityIndex has the largest effect: its Cohen’s d is minus 3.11. HasSocialNet and HasCopyrightInfo follow, with effects of minus 2.75 and minus 2.34. In simple terms, legitimate sites usually look more similar to normal URLs and more often show social or copyright signals. Phishing records are much lower on these features. These are strong patterns in this dataset, but they are still associations, not proof of cause.

提示：指向 URLSimilarityIndex 分布，再指底部三個 effect size 數字。

### Slide 8 — EDA: Class-Grouped Boxplots

**Target: ~50 seconds**

The boxplots make the same point in another way. Legitimate records sit tightly at URLSimilarityIndex equal to 100. They also all have IsHTTPS equal to one in this dataset. Phishing records spread over a much wider range and often miss these trust signals. This helps explain why the models perform so well. At the same time, the perfect HTTPS pattern warns us that the dataset may be cleaner than the real world.

提示：指向 URLSimilarityIndex 和 IsHTTPS 箱型圖的兩組差異。

### Slide 9 — EDA: Feature Correlation and Multicollinearity

**Target: ~60 seconds**

We also checked whether features repeat the same information. Thirteen feature pairs have correlation of at least 0.85 in absolute value. The strongest pair is DomainTitleMatch and URLTitleMatch, at 0.962. URL length and letter count are also strongly linked, at 0.930. This happens because many features come from the same URL or title strings. So we should not treat every coefficient as separate causal evidence. Correlation tells us about shared information, not cause and effect.

提示：指熱圖中的深色格，再指右方三對最高相關特徵及警示卡。

### Slide 10 — K-means: Choosing k with Elbow and Silhouette

**Target: ~60 seconds**

For K-means, we tested k from two to eight. The Elbow plot suggests three groups. Moving from k equals two to k equals three cuts the SSE by 11.81 percent. The sampled Silhouette score is 0.2018 for both k equals two and k equals three. That exact tie is linked to a tiny outlier group that is absent from the 5,000-row sample. We choose k equals three because it keeps the broad structure and also separates the extreme URLs.

提示：先指 Elbow 圖的 k=3，再指 Silhouette 圖中 k=2 和 k=3 同分。

### Slide 11 — K-means: Risk Profiles and the Micro-cluster

**Target: ~65 seconds**

Three clusters appear after fitting without labels. Cluster zero is low risk, with less than one percent phishing in train and test. Cluster two is broad and high risk: about 98.2 percent phishing in both splits. Cluster one is completely different. It has only two training rows and one test row. These URLs have about 1,898 digits and 369 obfuscated characters on average. All three are phishing, but the group is too small for a stable risk claim. We treat it as a manual anomaly-review queue. Now [Name] will explain the supervised models.

提示：指表格三個 cluster；重點指右方紅色 micro-cluster 卡片，然後交棒。

### Slide 12 — Linear Regression: Baseline and Probability Limits

**Target: ~55 seconds**

Linear Regression gives a useful baseline. With all 50 features, its F1 is 0.998245. With only 22 URL features, F1 is 0.992154. Full features reduce false negatives from 40 to 9, so webpage features help this model the most. But there is a basic problem: many predictions are below zero or above one. These scores can still be thresholded for classification, but they are not valid probabilities.

提示：指左圖中低於 0 或高於 1 的部分，再指右表越界數量及 FN 改善。

### Slide 13 — Logistic Regression: Coefficient Diagnostics

**Target: ~55 seconds**

Logistic Regression fixes the probability-range problem and gives clear coefficient signs. URLSimilarityIndex is the strongest negative predictor. Its coefficient is minus 5.50 with full features and minus 8.68 with URL-only features. Higher similarity means lower phishing risk in this model. IsHTTPS is also negative, at minus 3.10 and minus 4.47. This does not mean HTTPS stops phishing. It only reflects how this dataset was collected.

提示：指圖中最長的 URLSimilarityIndex 負向柱，再指 IsHTTPS 警示卡。

### Slide 14 — Nonlinear RBF SVM: Key Findings

**Target: ~60 seconds**

The URL-only RBF SVM is our best observed model. It uses 324 support vectors, compared with 596 for the full model. That is 45.6 percent fewer. It also has two false negatives instead of four, and zero false positives. So the smaller feature set is simpler and slightly better on this test set. Still, the SVM gives decision scores, not calibrated probabilities. A result this close to the ceiling needs drift monitoring and testing on new data.

提示：指表格高亮的 URL-only 行，再依次指向三張 KPI 卡。

### Slide 15 — Overall Model Comparison on 6,000 Test Rows

**Target: ~55 seconds**

This table puts all six models on the same 6,000 test rows. Every model has zero false positives. The highlighted URL-only RBF SVM has the best F1, 0.999611, with only two false negatives. Full Logistic is also very close, with three false negatives. The chart shows that all scores are near one. Because the differences are only a few cases, we should not claim that one model will always win on new data.

提示：指高亮的 URL-only RBF SVM 行，再指下方 F1 長條圖的最高位置。

### Slide 16 — Confusion Matrices: Zero False Positives

**Target: ~45 seconds**

The confusion matrices make the errors concrete. All six models correctly identify all 3,431 legitimate test records, so every model has zero false positives. The difference is missed phishing. False negatives range from two to 40 out of 2,569 phishing records. This is why we focus on more than accuracy: the URL-only SVM misses the fewest attacks in this test. Now [Name] will bring the results together and close our talk.

提示：指各矩陣的 FP=0，再比較不同模型的 FN；最後交棒。

### Slide 17 — ROC Curves and Feature-Set Tradeoffs

**Target: ~65 seconds**

The ROC curves are all near the top-left corner, so ranking alone cannot tell the whole story. The URL-only RBF SVM leads with F1 of 0.999611 and two false negatives. Full features help Linear Regression most, cutting false negatives by 31. For Logistic Regression, the difference is only one missed attack: three with full features and four with URL-only. These are very small differences. We need external data before treating this ranking as stable.

提示：指 ROC 圖左上角，再逐點指右方 Feature-Set Tradeoffs 卡片。

### Slide 18 — Connecting All Four Algorithms: Two-Stage Workflow

**Target: ~75 seconds**

Here is how the four algorithms fit together. EDA and Logistic Regression point to the same URL and trust signals. Linear Regression proves that a simple linear signal exists, but its out-of-range scores show why we need Logistic Regression or SVM. K-means adds a way to flag extreme URLs for manual review. Our suggested workflow starts with the fast 22-feature RBF SVM. An uncertainty and error-cost gate then sends hard cases to the 50-feature model or a person. Most importantly, thresholds and uncertainty bands must be tuned only by cross-validation inside the 24,000 training rows, never on test data.

提示：先指上方三張連結卡，再沿中間三步流程由左至右；最後指紅色規則。

### Slide 19 — Limitations and Actionable Next Steps

**Target: ~70 seconds**

Our result is strong, but it is not ready for live deployment yet. The dataset is static, and its similarity and HTTPS patterns show collection bias. Similar domains may appear on both sides of a random split. Attackers also change over time, and SVM scores are not calibrated. Our next steps are clear: use the 22-feature SVM as a first screen, send uncertain or extreme cases to the full model or manual review, and tune costs only with training cross-validation. Before launch, we need temporal and external validation. Thank you. We are ready for questions.

提示：先指左方限制，再指右方行動建議；最後指底部結語並邀請提問。

## Q&A Preparation Cheat Sheet

### Q1 — Why is accuracy 99.97% with zero false positives?

**Short answer:**

“This dataset has unusually strong signals. In the full UCI PhiUSIIL data, **100% of legitimate records have URLSimilarityIndex = 100**, and **100% use HTTPS**. Our ablation check also removed URLSimilarityIndex. URL-only RBF SVM still reached **F1 = 0.9949**, and Full Logistic reached **F1 = 0.9984**. Our pipeline checks found no leakage. The high score comes from strong dataset signal plus static dataset bias, so we still need external testing.”

### Q2 — Why do k = 2 and k = 3 have exactly the same Silhouette score?

**Short answer:**

“Both sampled scores are **0.201821**. Cluster 1 has only **2 rows out of 24,000 training rows**. Neither row appears in the fixed **5,000-row random sample at seed 42**. For that sample, the extra cluster makes no difference, so the scores match exactly. But k = 3 reduces SSE by **11.81%** because it separates the extreme outliers.”

### Q3 — Are the three rows in Cluster 1 corrupted data?

**Short answer:**

“No. They are real, very long URL-encoded phishing links. Their URLs are over **4,000 characters** long, with about **1,900 digits** and roughly **300–450 obfuscated characters**, largely from `%20` encoding. There are only three rows in total: two in train and one in test. We keep them for anomaly review, not as a stable risk group.”

### Q4 — Why did the 22-feature URL-only RBF SVM beat the 50-feature Full RBF SVM?

**Short answer:**

“The difference is only **two fewer false negatives**: two instead of four out of 6,000 test rows. That is a **0.033%** difference, which is too small to call statistically significant here. The extra 28 features may slightly dilute distances in the RBF kernel for three extreme URLs. We treat URL-only as the better first-stage candidate, not a guaranteed winner everywhere.”

### Q5 — Does HTTPS mean a website is safe?

**Short answer:**

“No. The negative coefficient is only a dataset association. In this dataset, **100% of legitimate records use HTTPS**, so the model learns a strong negative link with phishing. Real phishing sites can also use HTTPS. HTTPS protects the connection; it does not prove that the website is honest.”

### Q6 — How did you prevent data leakage?

**Short answer:**

“We made the stratified split with **seed 42** before modeling. The median imputer, StandardScaler, EDA rankings, and K-means were fitted strictly on the **24,000 training rows**. The test set was transformed only, never used for fitting. We also verified **SHA-256 hashes** for the source data, train data, test data, and split indices.”

## Simple Delivery Reminders

- Say “missed phishing” first, then add “false negative” if needed.
- Say “safe site blocked” first, then add “false positive” if needed.
- For coefficients, say “association,” not “cause.”
- For near-perfect results, always mention the frozen test set and the need for new-data validation.
- If time is short, shorten chart explanations; never skip the leakage rule on Slide 18 or the limitations on Slide 19.
