# Lesson 9 — Features, Model Evaluation & Decision Making

**Machine Learning 101 · 45–60 minutes + Python labs**

[Previous: Gradient Boosting](Lesson08_Gradient_Boosting.md) | [Next: Causal ML](Lesson10_Causal_ML.md)

## Study progress checklist

Check off each section as you finish it. Click the title to jump to its heading. Save progress by editing and committing the checkbox changes.

- [ ] [9.1 Start with the prediction contract](#91-start-with-the-prediction-contract)
- [ ] [9.2 What is feature engineering?](#92-what-is-feature-engineering)
- [ ] [9.3 RFM features](#93-rfm-features)
- [ ] [9.4 Behavioral trends and feature interactions](#94-behavioral-trends-and-feature-interactions)
- [ ] [9.5 Feature transformations](#95-feature-transformations)
- [ ] [9.6 Data leakage](#96-data-leakage)
- [ ] [9.7 Point-in-time feature correctness](#97-point-in-time-feature-correctness)
- [ ] [9.8 Why accuracy can be misleading](#98-why-accuracy-can-be-misleading)
- [ ] [9.9 The confusion matrix](#99-the-confusion-matrix)
- [ ] [9.10 Accuracy](#910-accuracy)
- [ ] [9.11 Precision](#911-precision)
- [ ] [9.12 Recall](#912-recall)
- [ ] [9.13 Specificity and false positive rate](#913-specificity-and-false-positive-rate)
- [ ] [9.14 F1 score](#914-f1-score)
- [ ] [9.15 Classification threshold laboratory](#915-classification-threshold-laboratory)
- [ ] [9.16 Why threshold-independent metrics?](#916-why-threshold-independent-metrics)
- [ ] [9.17 ROC curve](#917-roc-curve)
- [ ] [9.18 What does AUC actually mean?](#918-what-does-auc-actually-mean)
- [ ] [9.19 Calculate AUC manually](#919-calculate-auc-manually)
- [ ] [9.20 Precision-recall curve](#920-precision-recall-curve)
- [ ] [9.21 ROC and PR curve comparison](#921-roc-and-pr-curve-comparison)
- [ ] [9.22 Why class prevalence affects precision](#922-why-class-prevalence-affects-precision)
- [ ] [9.23 Lift, precision@K and recall@K](#923-lift-precisionk-and-recallk)
- [ ] [9.24 Ranking versus probability accuracy](#924-ranking-versus-probability-accuracy)
- [ ] [9.25 What is calibration?](#925-what-is-calibration)
- [ ] [9.26 Reliability diagrams](#926-reliability-diagrams)
- [ ] [9.27 Brier score](#927-brier-score)
- [ ] [9.28 Why Brier score is minimized by true probability](#928-why-brier-score-is-minimized-by-true-probability)
- [ ] [9.29 Log loss](#929-log-loss)
- [ ] [9.30 Calibration methods](#930-calibration-methods)
- [ ] [9.31 MAE versus MSE](#931-mae-versus-mse)
- [ ] [9.32 Worked regression example](#932-worked-regression-example)
- [ ] [9.33 Coefficient of determination — R²](#933-coefficient-of-determination--r²)
- [ ] [9.34 Prediction versus decision](#934-prediction-versus-decision)
- [ ] [9.35 Derive the optimal classification threshold](#935-derive-the-optimal-classification-threshold)
- [ ] [9.36 Business-cost laboratory](#936-business-cost-laboratory)
- [ ] [9.37 Why maximizing F1 is not always optimal](#937-why-maximizing-f1-is-not-always-optimal)
- [ ] [9.38 Handling imbalanced datasets](#938-handling-imbalanced-datasets)
- [ ] [9.39 Error analysis](#939-error-analysis)
- [ ] [9.40 Model drift](#940-model-drift)
- [ ] [9.41 Uncertainty in model comparisons](#941-uncertainty-in-model-comparisons)
- [ ] [9.42 From propensity to treatment effects](#942-from-propensity-to-treatment-effects)
- [ ] [9.43 Expected-value decision making](#943-expected-value-decision-making)
- [ ] [9.44 Lyft resurrection — cost versus incremental bookings frontier](#944-lyft-resurrection--cost-versus-incremental-bookings-frontier)
- [ ] [9.45 Average versus marginal efficiency](#945-average-versus-marginal-efficiency)
- [ ] [9.46 Portfolio optimization laboratory](#946-portfolio-optimization-laboratory)
- [ ] [9.47 Offline evaluation versus online experimentation](#947-offline-evaluation-versus-online-experimentation)
- [ ] [9.48 Reproduce classification metrics manually](#948-reproduce-classification-metrics-manually)
- [ ] [9.49 Calculate metrics with scikit-learn](#949-calculate-metrics-with-scikit-learn)
- [ ] [9.50 Plot ROC, PR and calibration curves](#950-plot-roc-pr-and-calibration-curves)
- [ ] [9.51 Find the business-optimal threshold](#951-find-the-business-optimal-threshold)
- [ ] [9.52 Production-oriented evaluation pipeline](#952-production-oriented-evaluation-pipeline)
- [ ] [9.53 Python challenges](#953-python-challenges)
- [ ] [9.54 Which metric should you choose?](#954-which-metric-should-you-choose)
- [ ] [9.55 Things to memorize](#955-things-to-memorize)
- [ ] [9.56 Common misconceptions](#956-common-misconceptions)
- [ ] [9.57 Interview question bank](#957-interview-question-bank)
- [ ] [9.58 Final knowledge checkpoint](#958-final-knowledge-checkpoint)

---

In Lessons 4–8, we learned how models fit, generalize and learn nonlinear relationships. A model with AUC 0.85 is not automatically a good product decision. Which riders should receive an intervention? Can we trust their predicted probabilities? What is the expected incremental value?

<img src="assets/lesson09_pipeline.svg" width="700" alt="Features to prediction to evaluation to decision to impact">

# Part I — Features and prediction design

## 9.1 Start with the prediction contract

Before selecting an algorithm, define the population, unit, prediction timestamp, available information, outcome and decision. For a Lyft resurrection model:

| Component | Definition |
|---|---|
| Population | Eligible churned riders |
| Unit | Rider at campaign decision timestamp |
| Prediction timestamp | Day 0 |
| Feature window | Historical information available before Day 0 |
| Outcome window | Next seven days |
| Target | Completes at least one ride |
| Output | Estimated return probability |
| Intended decision | Campaign targeting |

<img src="assets/lesson09_timeline.svg" width="700" alt="Historical features end at the decision timestamp; future labels follow">

Many failures originate in an incorrectly defined prediction problem rather than a poor algorithm.

## 9.2 What is feature engineering?

Feature engineering transforms raw information into meaningful inputs. Four historical rides on October 10, October 15, October 28 and November 20 cost $25, $42, $17 and $32; only the October 15 ride is an airport ride.

As of December 1:

| Feature | Value |
|---|---:|
| Recency | 11 days |
| 90-day frequency | 4 |
| Average fare | $29 |
| Airport share | 25% |

A feature must be useful, reliable, available at prediction time and meaningful for the population. Correlation alone is insufficient.

## 9.3 RFM features

Recency, Frequency and Monetary value summarize customer behavior.

$$
R_i=t_0-t_{i,\mathrm{last}},\qquad F_i=\sum_{j\in W_i}1,\qquad M_i=\sum_{j\in W_i}v_{ij}
$$

Here $t_0$ is the decision timestamp, $W_i$ is rider $i$'s transactions within a historical window, and $v_{ij}$ is transaction value. Extend RFM with historical intent, airport engagement, coupon redemption and ride intervals.

## 9.4 Behavioral trends and feature interactions

Two riders can each complete ten rides in 90 days but have different trajectories: [1,3,6] versus [6,3,1] monthly rides.

<img src="assets/lesson09_momentum.svg" width="700" alt="Two riders with equal total rides but opposite engagement trends">

One possible momentum feature:

$$
\mathrm{Momentum}_i=\frac{F_{i,\mathrm{recent}}-F_{i,\mathrm{previous}}}{F_{i,\mathrm{previous}}+\epsilon}
$$

Both windows have equal duration; $\epsilon>0$ avoids division by zero. Choose a meaningful smoothing constant and account for low-count noise. An interaction can be represented as $x_{\mathrm{airport}}\times x_{\mathrm{high\ fare}}$. Linear models can learn explicitly engineered interactions; trees can often discover them automatically.

## 9.5 Feature transformations

| Transformation | Formula or approach | Example |
|---|---|---|
| Standardization | $(x-\mu)/\sigma$ | Income |
| Log transform | $\ln(1+x)$ for nonnegative x | Lifetime bookings |
| One-hot encoding | Binary indicators | Acquisition channel |
| Binning | Intervals | Recency |
| Interaction | $x_1x_2$ | Airport × fare |
| Missing indicator | Flag unknown values | Payment history |
| Aggregation | Counts, averages | 30-day price checks |

<img src="assets/lesson09_log_transform.svg" width="700" alt="Log transformation compresses large positive values">

Fit learned transformations inside training folds. Scaling is often important for linear regularized models, but generally unnecessary for ordinary threshold-based trees.

## 9.6 Data leakage

Leakage uses information not legitimately available when making a prediction or contaminates evaluation with held-out information.

| Candidate feature for seven-day return | Valid at Day 0? |
|---|---|
| Rides in previous 90 days | Yes |
| Price checks before launch | Yes |
| Historical coupon redemption rate | Yes, if computed as of Day 0 |
| Coupon redeemed during next seven days | No |
| Ride completed tomorrow | No |
| Revenue generated after prediction | No |

Other leakage: lifetime aggregates computed with future records, target encoding fitted on held-out data, test-based feature selection. Use training-only preprocessing pipelines and point-in-time data joins.

## 9.7 Point-in-time feature correctness

| Rider | Decision timestamp | Historical ride count |
|---|---|---:|
| A | October 1 | 8 |
| A | November 1 | 12 |
| A | December 1 | 15 |

Using December's 15 rides for October leaks future behavior. SQL feature tables should reproduce information available at each decision timestamp, including ingestion delays. Ensure labels mature before using them for subsequent training or model selection.

# Part II — Classification evaluation

## 9.8 Why accuracy can be misleading

Suppose only 0.5% of eligible riders take an airport ride within 28 days. Predicting nobody will take one yields 99.5% accuracy and zero positive recall.

<img src="assets/lesson09_accuracy.svg" width="700" alt="One positive among 200 observations; all-negative classifier has 99.5 percent accuracy">

This accuracy paradox matters for rare fraud, default, churn and product-use outcomes.

## 9.9 The confusion matrix

In a synthetic cohort of 1,000 churned riders, 200 actually return. The model flags 150, of whom 100 return.

<img src="assets/lesson09_confusion.svg" width="700" alt="True positive 100, false positive 50, false negative 100, true negative 750">

| Prediction | Actual positive | Actual negative |
|---|---:|---:|
| Positive | TP = 100 | FP = 50 |
| Negative | FN = 100 | TN = 750 |

TP and TN are correct predictions; FP and FN are different types of errors.

## 9.10 Accuracy

$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+FP+FN+TN}=\frac{850}{1000}=85\%
$$

Useful when evaluation is representative and errors have comparable consequences; insensitive to the difference between FP and FN costs.

## 9.11 Precision

Of those predicted positive, how many are actually positive?

$$
\mathrm{Precision}=\frac{TP}{TP+FP}=\frac{100}{150}=66.7\%
$$

<img src="assets/lesson09_precision_recall.svg" width="700" alt="Precision uses predicted positives as denominator; recall uses actual positives">

Precision matters when acting on positive predictions is expensive, such as manual fraud review. Return precision does not prove a coupon caused returns.

## 9.12 Recall

Of actual positives, how many were identified?

$$
\mathrm{Recall}=\frac{TP}{TP+FN}=\frac{100}{200}=50\%
$$

Also called sensitivity or true positive rate (TPR). Important when missing positive cases is costly.

## 9.13 Specificity and false positive rate

$$
\mathrm{Specificity}=\frac{TN}{TN+FP}=\frac{750}{800}=93.75\%
$$

$$
FPR=\frac{FP}{FP+TN}=1-\mathrm{Specificity}=6.25\%
$$

These form the axes of a ROC curve together with recall.

## 9.14 F1 score

$$
F_1=2\frac{\mathrm{Precision}\times\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}=\frac{2TP}{2TP+FP+FN}
$$

Here $F_1=200/350=0.5714$. The harmonic mean penalizes imbalance: precision 100% and recall 10% have arithmetic mean 55%, but F1 only 18.2%. F1 is not necessarily a business-optimal objective.

## 9.15 Classification threshold laboratory

A threshold $t$ converts a probability to a binary prediction:

$$
\hat y_i=\begin{cases}1,&p_i\geq t\\0,&p_i<t\end{cases}
$$

Our shared synthetic dataset:

| Score | Riders | Actual returns |
|---:|---:|---:|
| 0.8 | 50 | 40 |
| 0.6 | 100 | 60 |
| 0.3 | 200 | 60 |
| 0.1 | 650 | 40 |

<img src="assets/lesson09_threshold.svg" width="700" alt="Score bands and selected threshold, with true positives and negatives">

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9 | 0 | 0 | 200 | 800 | Undefined | 0% | 0 |
| 0.8 | 40 | 10 | 160 | 790 | 80% | 20% | 0.320 |
| 0.6 | 100 | 50 | 100 | 750 | 66.7% | 50% | 0.571 |
| 0.3 | 160 | 190 | 40 | 610 | 45.7% | 80% | 0.582 |
| 0.1 | 200 | 800 | 0 | 0 | 20% | 100% | 0.333 |

Try computing accuracy and FPR for each threshold. Lowering a threshold cannot reduce recall or false-positive rate, but precision need not always decrease. Threshold changes alter decisions without retraining.

# Part III — ROC-AUC, PR-AUC and ranking

## 9.16 Why threshold-independent metrics?

Two models may assign different probability scales while ranking users similarly. Accuracy at an arbitrary threshold does not fairly compare ranking. Evaluate the entire score ordering using ROC and PR curves.

## 9.17 ROC curve

Receiver Operating Characteristic plots FPR horizontally and TPR vertically at varying thresholds.

| Threshold | FPR | TPR |
|---:|---:|---:|
| 0.9 | 0 | 0 |
| 0.8 | 0.0125 | 0.2 |
| 0.6 | 0.0625 | 0.5 |
| 0.3 | 0.2375 | 0.8 |
| 0.1 | 1 | 1 |

The ideal operating point is (0,1). Random ranking follows the diagonal in expectation.

## 9.18 What does AUC actually mean?

$$
\mathrm{AUC}=\int_0^1 TPR(u)\,du
$$

Here $u$ is FPR. Equivalently:

$$
\boxed{\mathrm{AUC}=P(s^+>s^-)+\frac12P(s^+=s^-)}
$$

$s^+$ and $s^-$ are scores for independently sampled positive and negative observations. AUC 0.85 means pairwise ranking performance of 85%, with half-credit for ties, not 85% classification accuracy.

## 9.19 Calculate AUC manually

| Rider | Actual class | Score |
|---|---:|---:|
| A | 1 | 0.9 |
| B | 0 | 0.8 |
| C | 1 | 0.7 |
| D | 0 | 0.2 |

Compare positive-negative pairs A/B, A/D, C/B, C/D. Three are correctly ordered and one is not.

$$
\mathrm{AUC}=\frac34=0.75
$$

If two scores tie, award half a point rather than a full point.

## 9.20 Precision-recall curve

PR plots recall horizontally and precision vertically. The no-skill precision reference is positive prevalence. For a population with 0.5% positives, that reference is 0.005, making PR particularly informative for rare events. Finite-sample average precision of random rankings need not equal prevalence exactly.

## 9.21 ROC and PR curve comparison

<img src="assets/lesson09_roc_pr.svg" width="700" alt="ROC and precision-recall curves calculated from the same 1,000 riders">

The ROC trapezoidal area is 0.81875. Average precision weights the precision at each new recall level by the change in recall:

$$
AP=\sum_k(R_k-R_{k-1})P_k
$$

$$
AP=0.2(0.8)+0.3(2/3)+0.3(160/350)+0.2(0.2)\approx0.5371
$$

AP differs from trapezoidal PR-AUC in general. Name the method explicitly. Moving a threshold changes the operating point, not the entire curve.

## 9.22 Why class prevalence affects precision

Let $\pi=P(Y=1)$, TPR be sensitivity and FPR the false positive rate.

$$
P(\hat Y=1,Y=1)=TPR\cdot\pi
$$

$$
P(\hat Y=1,Y=0)=FPR\cdot(1-\pi)
$$

By conditional probability:

$$
\boxed{\mathrm{Precision}=\frac{TPR\cdot\pi}{TPR\cdot\pi+FPR(1-\pi)}}
$$

<img src="assets/lesson09_base_rate.svg" width="700" alt="Precision depends on prevalence at fixed 80 percent TPR and 5 percent FPR">

| Prevalence | Expected TP per 100k | Expected FP per 100k | Precision |
|---:|---:|---:|---:|
| 0.5% | 400 | 4,975 | 7.44% |
| 1% | 800 | 4,950 | 13.91% |
| 10% | 8,000 | 4,500 | 64.00% |
| 20% | 16,000 | 4,000 | 80.00% |

A rare event can have low precision even with good sensitivity and specificity.

## 9.23 Lift, precision@K and recall@K

For fixed targeting capacity:

$$
\mathrm{Precision@K}=\frac{\text{Positives in top K}}{K}
$$

$$
\mathrm{Recall@K}=\frac{\text{Positives in top K}}{\text{All positives}}
$$

$$
\mathrm{Lift@K}=\frac{\mathrm{Precision@K}}{\pi}
$$

| Targeting capacity | Cumulative precision | Recall | Lift |
|---:|---:|---:|---:|
| Top 5% | 80% | 20% | 4.00 |
| Top 15% | 66.7% | 50% | 3.33 |
| Top 35% | 45.7% | 80% | 2.29 |
| Everyone | 20% | 100% | 1.00 |

This is predictive lift, not incremental treatment lift. Resolve score ties consistently when selecting K.

# Part IV — Probability calibration

## 9.24 Ranking versus probability accuracy

Two models predict riders A, B, C as [0.8,0.5,0.2] and [0.99,0.90,0.80]. Their ranking is identical, yet their expected outcomes differ. AUC cannot tell which probability estimates are more trustworthy. This matters when forecasting bookings or optimizing budget.

## 9.25 What is calibration?

$$
P(Y=1\mid\hat p=p)=p
$$

In a large group assigned 30% probability, approximately 30% should return. This is a statistical property, not a guarantee about an individual.

## 9.26 Reliability diagrams

Group observations into probability bands $B_k$, each containing $n_k$ observations.

$$
\bar p_k=\frac1{n_k}\sum_{i\in B_k}\hat p_i,\qquad
\bar y_k=\frac1{n_k}\sum_{i\in B_k}y_i
$$

Plot average prediction horizontally against observed rate vertically. Below the diagonal means overprediction; above means underprediction.

<img src="assets/lesson09_calibration.svg" width="700" alt="Original, squared and square-root probabilities retain rank but change reliability">

For the four score bands, observed rates are 0.8, 0.6, 0.3 and 40/650 (approximately 0.0615). Squaring or taking square roots preserves ranking but changes calibration. AUC remains 0.81875. Dot sizes reflect sample sizes; sparse bands need uncertainty estimates.

## 9.27 Brier score

$$
BS=\frac1n\sum_{i=1}^{n}(\hat p_i-y_i)^2
$$

For predictions [0.8,0.6,0.1] and outcomes [1,0,0], squared errors are [0.04,0.36,0.01], so BS=0.1367.

For our full dataset BS=0.1125; predicting constant prevalence 0.2 gives 0.16. Lower is better. Brier score measures overall probabilistic quality, not calibration alone: discrimination also affects it.

## 9.28 Why Brier score is minimized by true probability

Suppose $Y$ is Bernoulli with true probability $q$ and reported probability $p$.

$$
E[(Y-p)^2]=q(1-p)^2+(1-q)p^2=q-2qp+p^2
$$

Differentiate:

$$
\frac{d}{dp}E[(Y-p)^2]=-2q+2p
$$

Setting the derivative to zero gives $p^*=q$. The second derivative is 2, so the solution minimizes expected loss. Thus Brier is a strictly proper scoring rule.

## 9.29 Log loss

$$
LL=-\frac1n\sum_{i=1}^{n}[y_i\ln p_i+(1-y_i)\ln(1-p_i)]
$$

For positive outcomes loss is $-\ln p$; for negatives it is $-\ln(1-p)$. Log loss penalizes confidently incorrect probabilities severely.

<img src="assets/lesson09_probability_loss.svg" width="700" alt="Log loss versus Brier loss for a positive outcome">

| Probability for actual positive | Brier loss | Log loss |
|---:|---:|---:|
| 0.01 | 0.9801 | 4.6052 |
| 0.20 | 0.6400 | 1.6094 |
| 0.70 | 0.0900 | 0.3567 |
| 0.99 | 0.0001 | 0.0101 |

Brier is bounded by one, whereas log loss grows without bound for a confidently wrong prediction. Log loss is also strictly proper: its expected derivative is $(p-q)/(p(1-p))$, with minimum at $p=q$ for interior probabilities.

## 9.30 Calibration methods

**Platt scaling:** fit a logistic mapping to raw score $s$ on held-out predictions.

$$
p_{\mathrm{calibrated}}=\frac1{1+e^{-(as+b)}}
$$

**Isotonic regression:** learn a flexible nondecreasing mapping. It can overfit small calibration sets and can introduce score ties.

<img src="assets/lesson09_calibration_methods.svg" width="700" alt="Smooth logistic calibration versus flexible monotone isotonic calibration">

Strictly increasing transformations preserve AUC; isotonic ties can change it. Fit calibration on held-out predictions or through appropriate cross-validation, never on in-sample model predictions alone.

# Part V — Regression evaluation

## 9.31 MAE versus MSE

$$
MAE=\frac1n\sum_i|y_i-\hat y_i|,\qquad MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\qquad RMSE=\sqrt{MSE}
$$

<img src="assets/lesson09_regression_loss.svg" width="700" alt="Absolute and squared loss as functions of error">

MAE is less sensitive to extreme errors; MSE penalizes them disproportionately. MAE and RMSE share outcome units; MSE uses squared units.

## 9.32 Worked regression example

| Rider | Actual | Predicted | Absolute error | Squared error |
|---|---:|---:|---:|---:|
| A | 2 | 3 | 1 | 1 |
| B | 5 | 4 | 1 | 1 |
| C | 10 | 8 | 2 | 4 |
| D | 20 | 12 | 8 | 64 |

MAE=12/4=3 rides; MSE=70/4=17.5; RMSE is approximately 4.18 rides. The largest error dominates squared loss.

## 9.33 Coefficient of determination — R²

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
$$

Compare squared error to the evaluation-set mean baseline (assuming nonzero outcome variance).

| R² | Interpretation |
|---:|---|
| 1 | Perfect |
| 0.8 | 80% less squared error than mean baseline |
| 0 | Same squared error |
| −0.2 | 20% more squared error |

R² may be negative on unseen data and does not guarantee accuracy for economically important observations.

# Part VI — Threshold optimization and decision theory

## 9.34 Prediction versus decision

A model estimates 60% return probability. That is not yet a choice between no action, message or coupon. The choice depends on expected consequences, economics and constraints.

<img src="assets/lesson09_decision.svg" width="700" alt="Predicted probability goes through an economics-aware decision rule">

## 9.35 Derive the optimal classification threshold

Assume calibrated probability $p$, false-positive cost $C_{FP}$, false-negative cost $C_{FN}$, zero cost for correct predictions and no constraints.

Predicting positive costs $(1-p)C_{FP}$ in expectation; negative costs $pC_{FN}$. Prefer positive when

$$
(1-p)C_{FP}\leq pC_{FN}
$$

Rearrange:

$$
\boxed{t^*=\frac{C_{FP}}{C_{FP}+C_{FN}}}
$$

For $C_{FP}=2$ and $C_{FN}=8$, $t^*=0.2$. This is classification cost minimization, not a treatment-effect rule.

## 9.36 Business-cost laboratory

Using the synthetic dataset and those costs:

| Candidate threshold | FP | FN | Total cost |
|---:|---:|---:|---:|
| 0.9 | 0 | 200 | $1,600 |
| 0.8 | 10 | 160 | $1,300 |
| 0.6 | 50 | 100 | $900 |
| 0.3 | 190 | 40 | $700 |
| 0.1 | 800 | 0 | $1,600 |

<img src="assets/lesson09_threshold_cost.svg" width="700" alt="Observed cost minimized at threshold 0.3 for given score bands">

The 0.3 candidate and theoretical 0.2 select the same score groups. Empirical and theoretical thresholds may differ because of finite data, calibration errors and discrete scores. Select operational thresholds on validation. Try changing FP cost to $8 and FN cost to $2.

## 9.37 Why maximizing F1 is not always optimal

| Problem | Actual decision objective |
|---|---|
| Fraud | Minimize loss and review cost |
| Credit risk | Portfolio value subject to risk limits |
| Reels recommendation | User value with quality guardrails |
| Activation | Incremental activations within budget |
| Resurrection | Incremental bookings subject to efficiency |

None is intrinsically equal to accuracy, F1 or AUC. Select predictive metrics for the model's role and optimize the policy for the product objective.

# Part VII — Class imbalance, error analysis and reliability

## 9.38 Handling imbalanced datasets

Rare outcomes can mean few positives to learn from and poor default-threshold performance. Options include class weighting, over/undersampling, better features, collecting more positive examples and threshold tuning. Resample only within training folds. Evaluate on representative prevalence. Artificially balanced training may distort probability estimates, requiring correction or recalibration.

## 9.39 Error analysis

Suppose overall AUC is 0.81, while recent churn is 0.86, high frequency 0.84, airport history 0.79, deep churn 0.69 and new registrations 0.62.

<img src="assets/lesson09_slices.svg" width="700" alt="Synthetic subgroup AUC values highlight weaker performance in deep churn and new riders">

Investigate data quality, feature coverage, label noise and segment-specific needs. Report sizes, prevalence and uncertainty, and avoid confusing sampling noise with genuine deficiencies. Subgroup definitions may overlap.

## 9.40 Model drift

| Drift | Meaning |
|---|---|
| Covariate drift | $P(X)$ changes |
| Label shift | $P(Y)$ changes while $P(X\mid Y)$ is assumed stable |
| Concept drift | $P(Y\mid X)$ changes |

<img src="assets/lesson09_drift.svg" width="700" alt="Schematic change in feature distribution between training and production">

Seasonality, fare changes, geographic expansion and incentive strategy can shift production performance. Monitor missingness, feature distributions, label rates, calibration, ranking, subgroup performance and actual decision outcomes. Covariate shift is a particular case with stable conditional outcome relationships; drift categories need not be mutually exclusive.

## 9.41 Uncertainty in model comparisons

AUC 0.812 versus 0.815 gives difference 0.003, not necessarily meaningful.

$$
\Delta AUC=AUC_B-AUC_A
$$

Use a paired bootstrap: resample the same independent evaluation units for both models, recompute each AUC and difference, repeat, and estimate an interval. Handle samples with only one class; resample rider clusters when rows are dependent. Temporal dependence may require block resampling.

<img src="assets/lesson09_bootstrap.svg" width="700" alt="Schematic bootstrap distribution of paired AUC differences including zero">

Even a statistically meaningful improvement should justify deployment cost.

# Part VIII — Product DS applications

## 9.42 From propensity to treatment effects

| Segment | No coupon | Coupon | Incremental response |
|---|---:|---:|---:|
| A | 80% | 82% | 2 pp |
| B | 20% | 35% | 15 pp |
| C | 5% | 6% | 1 pp |

<img src="assets/lesson09_uplift.svg" width="700" alt="Highest untreated propensity is A; highest treatment response is B">

Untreated propensity is $p_0(x)=P(Y(0)=1\mid X=x)$; the conditional average treatment effect is

$$
\tau(x)=E[Y(1)-Y(0)\mid X=x]
$$

The first asks what would happen without intervention; the second asks how an intervention changes the outcome. Estimate treatment effects with randomized experiments or credible causal assumptions. These numbers are hypothetical segment-level expectations, not observable individual effects.

## 9.43 Expected-value decision making

For incremental response $\tau_i$, value per incremental return $V_i$, and expected incremental cost $C_i$:

$$
EV_i=\tau_iV_i-C_i
$$

| Segment | Incremental return | Value per return | Expected cost | Net value |
|---|---:|---:|---:|---:|
| A | 2% | $30 | $2.00 | −$1.40 |
| B | 15% | $30 | $2.00 | +$2.50 |
| C | 1% | $30 | $0.50 | −$0.20 |

B is best under these assumptions. Real value may include contribution margin, longer-term bookings, substitution and redemption costs.

## 9.44 Lyft resurrection — cost versus incremental bookings frontier

Compare policies on comparable cohorts, using hypothetical dollars per eligible rider.

| Policy | Incremental cost | Incremental bookings | Cost / bookings |
|---|---:|---:|---:|
| None | 0 | 0 | — |
| A | 0.04 | 0.18 | 0.222 |
| B | 0.08 | 0.30 | 0.267 |
| C | 0.14 | 0.40 | 0.350 |
| D | 0.08 | 0.24 | 0.333 |

<img src="assets/lesson09_frontier.svg" width="700" alt="Upper concave frontier none-A-B-C, dominated policy D, and 0.3 efficiency boundary">

D is dominated by B: same cost and less bookings. At average cost/bookings guardrail 0.30, B is the best standalone policy. The feasible area for positive bookings lies above the line $B=C/0.30$. Mixing can yield a better feasible policy.

## 9.45 Average versus marginal efficiency

Average efficiency compares a policy against no coupon. Marginal returns compare adjacent frontier policies.

$$
\text{Marginal bookings per dollar}=\frac{B_2-B_1}{C_2-C_1}
$$

| Transition | Extra cost | Extra bookings | Marginal bookings / cost |
|---|---:|---:|---:|
| None to A | 0.04 | 0.18 | 4.50 |
| A to B | 0.04 | 0.12 | 3.00 |
| B to C | 0.06 | 0.10 | 1.67 |

Diminishing marginal returns help allocate the next dollar of budget. Compare matched cohorts and distinguish observed experimental outcomes from modeled predictions.

## 9.46 Portfolio optimization laboratory

Suppose a share $q$ receives C and the rest receives B.

$$
C(q)=0.08+0.06q,\qquad B(q)=0.30+0.10q
$$

Under a portfolio-level efficiency constraint of 0.30:

$$
\frac{0.08+0.06q}{0.30+0.10q}\leq0.30
$$

$$
0.08+0.06q\leq0.09+0.03q
$$

$$
q\leq\frac13
$$

<img src="assets/lesson09_mixture.svg" width="700" alt="Policy mixture efficiency increases with share C and intersects guardrail at one third">

| Share C | Cost | Bookings | Cost / bookings |
|---:|---:|---:|---:|
| 0 | 0.0800 | 0.3000 | 0.267 |
| 1/3 | 0.1000 | 0.3333 | 0.300 |
| 1/2 | 0.1100 | 0.3500 | 0.314 |
| 1 | 0.1400 | 0.4000 | 0.350 |

The optimal mixture under a non-strict guardrail yields 11.1% more bookings than B alone. If the business requirement is strictly below 0.30, choose a share slightly below one-third; allow a safety margin for uncertainty. The model assumes comparable cohorts, linear expected mixing, stable responses and no interference. Real policies must validate these assumptions.

## 9.47 Offline evaluation versus online experimentation

<img src="assets/lesson09_policy_eval.svg" width="700" alt="Offline prediction evaluation, offline policy evaluation, randomized experiment and monitoring">

Offline predictive metrics assess the model. Offline policy evaluation (OPE) estimates value of proposed actions using appropriate historical data, e.g. inverse propensity scoring or doubly robust estimators under identification and overlap assumptions. Randomized experiments measure actual incremental outcomes. Monitor realized value and drift after deployment. Lesson 10 extends causal evaluation.

# Part IX — Python implementation

## 9.48 Reproduce classification metrics manually

~~~python
import numpy as np
import pandas as pd

groups = [(0.8, 50, 40), (0.6, 100, 60),
          (0.3, 200, 60), (0.1, 650, 40)]
rows = []
for score, n, positives in groups:
    rows.extend([(score, 1)] * positives)
    rows.extend([(score, 0)] * (n - positives))

df = pd.DataFrame(rows, columns=["probability", "actual"])
threshold = 0.5
df["prediction"] = (df["probability"] >= threshold).astype(int)
y = df["actual"]
pred = df["prediction"]
tp = ((y == 1) & (pred == 1)).sum()
fp = ((y == 0) & (pred == 1)).sum()
fn = ((y == 1) & (pred == 0)).sum()
tn = ((y == 0) & (pred == 0)).sum()

accuracy = (tp + tn) / len(df)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * tp / (2 * tp + fp + fn)
print(accuracy, precision, recall, f1)
~~~

Expected: 0.85, 0.6667, 0.5 and 0.5714.

## 9.49 Calculate metrics with scikit-learn

~~~python
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score,
    average_precision_score, brier_score_loss, log_loss
)
p = df["probability"]
print(confusion_matrix(y, pred))
metrics = {
    "accuracy": accuracy_score(y, pred),
    "precision": precision_score(y, pred),
    "recall": recall_score(y, pred),
    "f1": f1_score(y, pred),
    "roc_auc": roc_auc_score(y, p),
    "average_precision": average_precision_score(y, p),
    "brier": brier_score_loss(y, p),
    "log_loss": log_loss(y, p)
}
print(pd.Series(metrics))
~~~

Threshold-dependent metrics use binary predictions; ranking and probability metrics use scores/probabilities. Expected AUC=0.81875, AP approximately 0.53714, Brier=0.1125.

## 9.50 Plot ROC, PR and calibration curves

~~~python
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from sklearn.calibration import CalibrationDisplay

RocCurveDisplay.from_predictions(y, p)
plt.show()
PrecisionRecallDisplay.from_predictions(y, p)
plt.axhline(y.mean(), linestyle="--")
plt.show()
CalibrationDisplay.from_predictions(y, p, n_bins=10)
plt.show()

p_squared = p ** 2
print("Original AUC:", roc_auc_score(y, p))
print("Squared AUC:", roc_auc_score(y, p_squared))
print("Original Brier:", brier_score_loss(y, p))
print("Squared Brier:", brier_score_loss(y, p_squared))
~~~

The strictly increasing transformation preserves AUC, but changes Brier score. Inspect the reliability curve.

## 9.51 Find the business-optimal threshold

~~~python
fp_cost, fn_cost = 2, 8
results = []
thresholds = np.r_[np.nextafter(p.max(), np.inf),
                   np.sort(p.unique())[::-1]]
for t in thresholds:
    pred_t = (p >= t).astype(int)
    fp = ((y == 0) & (pred_t == 1)).sum()
    fn = ((y == 1) & (pred_t == 0)).sum()
    results.append({
        "threshold": t,
        "false_positives": fp,
        "false_negatives": fn,
        "total_cost": fp * fp_cost + fn * fn_cost
    })
print(pd.DataFrame(results).sort_values("total_cost"))
~~~

Expected minimum $700 at candidate 0.3. The theoretical 0.2 gives the same decisions. In real work perform this search on validation, not test.

## 9.52 Production-oriented evaluation pipeline

Separate chronological model fitting, calibration, threshold selection and untouched test evaluation.

<img src="assets/lesson09_temporal_eval.svg" width="700" alt="Chronological train, calibrate, validate and test periods with label maturity gaps">

The following is a template requiring your own point-in-time feature tables named train, calibration, validation and test, with fully matured seven-day outcomes. The example uses a numerical feature schema; adapt it to your real data.

~~~python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

feature_cols = ["ride_recency", "rides_90d", "price_checks_30d",
                "avg_fare_90d", "airport_history", "coupon_history"]
target = "returned_7d"

model = HistGradientBoostingClassifier(
    max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
    early_stopping=False, random_state=42
)
model.fit(train[feature_cols], train[target])

p_cal = model.predict_proba(calibration[feature_cols])[:, 1]
calibrator = IsotonicRegression(out_of_bounds="clip")
calibrator.fit(p_cal, calibration[target])

def predict_calibrated(data):
    raw = model.predict_proba(data[feature_cols])[:, 1]
    return calibrator.predict(raw)

p_val = predict_calibrated(validation)
y_val = validation[target].to_numpy()
thresholds = np.r_[np.nextafter(p_val.max(), np.inf),
                   np.sort(np.unique(p_val))[::-1]]
costs = [
    fp_cost * np.sum((p_val >= t) & (y_val == 0))
    + fn_cost * np.sum((p_val < t) & (y_val == 1))
    for t in thresholds
]
best_threshold = thresholds[np.argmin(costs)]

p_test = predict_calibrated(test)
y_test = test[target]
pred_test = (p_test >= best_threshold).astype(int)
print("AUC:", roc_auc_score(y_test, p_test))
print("Brier:", brier_score_loss(y_test, p_test))
print("AP:", average_precision_score(y_test, p_test))
print("Precision:", precision_score(y_test, pred_test, zero_division=0))
~~~

The four partitions serve distinct purposes. If tuning model hyperparameters, use internal time-aware validation within the training development period. For large datasets, optimize threshold search via cumulative counts rather than repeated full scans.

## 9.53 Python challenges

- [ ] Reproduce the confusion matrix and all metrics manually.
- [ ] Plot ROC and PR curves.
- [ ] Verify AUC with positive-negative pairs.
- [ ] Square probabilities and compare AUC and Brier score.
- [ ] Inspect reliability diagrams.
- [ ] Compare F1-optimal and cost-optimal thresholds.
- [ ] Calculate precision@K and lift@K.
- [ ] Implement paired bootstrap intervals for AUC differences.
- [ ] Build a chronological train/calibration/validation/test pipeline.
- [ ] Implement the portfolio mixture optimization in Section 9.46.

# Part X — Consolidation and interview preparation

## 9.54 Which metric should you choose?

| Objective | Metrics |
|---|---|
| Overall classification | Accuracy, balanced accuracy |
| Trust positive flags | Precision |
| Limit false alarms among negatives | FPR |
| Avoid missed positives | Recall |
| Balance precision and recall | F1, F-beta |
| Ranking | ROC-AUC |
| Rare positive ranking | AP, PR curve |
| Fixed capacity | Precision@K, recall@K, lift@K |
| Probability quality | Log loss, Brier |
| Calibration | Reliability diagrams, calibration error |
| Continuous prediction | MAE, RMSE, R² |
| Classification economics | Expected error cost |
| Intervention targeting | Treatment effect, policy value |

## 9.55 Things to memorize

| Concept | Formula or takeaway |
|---|---|
| Precision | $TP/(TP+FP)$ |
| Recall | $TP/(TP+FN)$ |
| F1 | $2TP/(2TP+FP+FN)$ |
| AUC | $P(s^+>s^-)+\frac12P(s^+=s^-)$ |
| PR reference | Positive prevalence |
| Calibration | $P(Y=1\mid\hat p=p)=p$ |
| Brier | $\frac1n\sum_i(\hat p_i-y_i)^2$ |
| Cost-optimal threshold | $C_{FP}/(C_{FP}+C_{FN})$ |
| Predictive lift | Precision@K divided by prevalence |
| Intervention value | $\tau V-C$ |
| Leakage | Features must be available at decision time |
| Product DS | Prediction quality is not decision quality or incremental impact |

## 9.56 Common misconceptions

- High accuracy can hide zero positive recall.
- AUC is not classification accuracy.
- High AUC does not establish calibration.
- The best threshold is not always 0.5.
- Lowering thresholds cannot reduce recall, but precision may move either direction.
- Class imbalance does not always require oversampling.
- The highest AUC model is not always the best to ship.
- Propensity is not treatment responsiveness.
- A standalone inefficient policy may contribute to a feasible mixture.
- Validated model performance can deteriorate over time.

## 9.57 Interview question bank

Original interview-style practice, not verified questions from a specific employer.

<details><summary>1. Explain precision and recall to a PM.</summary>

Precision measures the trustworthiness of positive flags; recall measures the share of actual positives identified.

</details>
<details><summary>2. Why might 99% accuracy be bad?</summary>

A 1% prevalence dataset has a 99% all-negative baseline with zero recall.

</details>
<details><summary>3. Explain ROC-AUC without a curve.</summary>

Probability a random positive outranks a random negative, with half-credit for ties.

</details>
<details><summary>4. When prefer PR metrics?</summary>

When positives are rare and positive prediction quality matters; report prevalence and distinguish AP from trapezoidal PR-AUC.

</details>
<details><summary>5. Same AUC but different log loss?</summary>

Yes: identical rankings can have different probability values.

</details>
<details><summary>6. Evaluate calibration.</summary>

Use held-out reliability diagrams with band sizes and uncertainty; assess proper scores such as log loss and Brier.

</details>
<details><summary>7. Derive asymmetric-cost threshold.</summary>

Compare (1−p) times FP cost against p times FN cost and solve for p.

</details>
<details><summary>8. Evaluate a model at 0.5% prevalence.</summary>

Use representative validation, AP, operational precision and recall, lift at capacity and uncertainty intervals.

</details>
<details><summary>9. Calibration versus discrimination?</summary>

Calibration compares probabilities to observed frequencies. Discrimination compares positive and negative score ranks.

</details>
<details><summary>10. Ship an AUC improvement of 0.003?</summary>

Estimate paired uncertainty, evaluate slices and calibration, weigh latency, maintenance and actual product impact.

</details>
<details><summary>11. Prevent leakage for repeated rider decisions.</summary>

Construct point-in-time features at each timestamp, require mature labels, use temporal/group-aware splits and training-only transformations.

</details>
<details><summary>12. Evaluate a coupon allocation model.</summary>

Separate propensity from treatment effects; examine incremental bookings and cost, frontier, identifiable offline policy value and randomized experiments.

</details>
<details><summary>13. Allocate additional resurrection budget.</summary>

Compare marginal incremental bookings per additional dollar across comparable policies subject to portfolio constraints.

</details>
<details><summary>14. Monitor after deployment.</summary>

Features, missingness, outcomes, ranking, calibration, slices, serving reliability and realized incremental impact.

</details>

## 9.58 Final knowledge checkpoint

Try answering before expanding.

<details><summary>1. What is precision?</summary>

Fraction of predicted positives actually positive.

</details>
<details><summary>2. Lower the threshold: what happens to recall?</summary>

It cannot decrease.

</details>
<details><summary>3. Interpret AUC 0.85.</summary>

85% pairwise ranking probability with half-credit for ties.

</details>
<details><summary>4. PR no-skill reference for 1% prevalence?</summary>

1%.

</details>
<details><summary>5. Calibrated probability 0.8 for 1,000 people: expected positives?</summary>

800 in expectation, not guaranteed.

</details>
<details><summary>6. Square predicted probabilities: effect on AUC?</summary>

Unchanged, because order is preserved.

</details>
<details><summary>7. FP cost $2, FN cost $8: theoretical threshold?</summary>

0.2 under the stated assumptions.

</details>
<details><summary>8. When fit preprocessing?</summary>

Within training partitions, without held-out data.

</details>
<details><summary>9. Untreated return probability 90%: should we give a coupon?</summary>

Not enough information; incremental treatment response and cost are needed.

</details>
<details><summary>10. Where choose a deployment threshold?</summary>

On validation, leaving test untouched.

</details>

---

## Next — Lesson 10: Causal ML & Uplift Modeling

<img src="assets/lesson09_causal_bridge.svg" width="700" alt="Transition from predicting outcomes to estimating intervention effects">

Our previous objective was $E[Y\mid X]$. Next we focus on $E[Y(1)-Y(0)\mid X]$: potential outcomes, counterfactuals, ATE, CATE, heterogeneous effects, S-/T-/X-learners, doubly robust learners, causal forests, uplift and Qini curves, offline policy evaluation and cost-aware allocation.

[Continue to Lesson 10](Lesson10_Causal_ML.md)

*Independent study notes adapted from the chat lesson. Business results are synthetic; diagrams, tables and worked exercises replace interactive controls. Python examples are instructional, including a template that requires external feature tables.*

### Optional references

- [scikit-learn: model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn: probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [scikit-learn: common pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
