# Lesson 09 — Feature Engineering, Model Evaluation & Product Decisions

> **Level:** Experienced Product/Decision DS · **Study:** 45–60 minutes + lab  
> **Prerequisite:** [Lesson 08: Gradient Boosting](Lesson08_Gradient_Boosting.md)

## Start here — A good prediction is not necessarily a good decision

<img src="assets/first_principles_09.svg" width="700" alt="A good prediction is not necessarily a good decision">

Imagine 100 riders, of whom 10 will churn. A model flags 20 riders; six actually churn. Of the ten churners, it catches six and misses four. Precision is 6/20 = 30%; recall is 6/10 = 60%. Precision describes how trustworthy a flag is; recall describes how much of the problem you catch.

A score can serve three different purposes. Ranking orders riders by risk. Calibration asks whether a predicted 20% risk corresponds to approximately 20 events per 100 similar predictions. Thresholding converts a score into a decision. AUC measures ranking, not whether the numerical probabilities are accurate.

For example, if 100 riders each have predicted probability 0.2 and 20 actually churn, that group is well calibrated. If only five churn, the model overpredicts risk. Calibration must be assessed across many groups, not one individual.

Feature engineering turns raw records into inputs available at the prediction timestamp. A ride count from the next seven days is not a valid feature for predicting those same seven days. A neural network learns intermediate features through layers; a tree learns groups through questions; clustering finds groups without outcome labels. These methods solve different problems even when they use the same data.

**Check yourself:** If two models rank every rider identically but one predicts twice the true risk, can their AUC be equal? Yes. Their calibration and expected-value decisions can differ.

---


## 9.0 Connect the pieces: fit, generalization and decision quality

We have learned how to optimize model parameters, detect overfitting, use regularization and train ensembles. But a predictive model is useful only if its **target, features, metrics and deployment decision** match the product question.

A Staff Product DS should distinguish at least four questions:

1. **Does the model fit the data?** (Training loss)
2. **Does it generalize?** (Validation)
3. **Does the score mean what we think?** (Calibration, error analysis)
4. **Does acting on it create value?** (Business utility and, for interventions, causal impact)

These are not interchangeable.

## 9.1 Define the prediction contract before building features

For a Lyft rider activation model, explicitly define:

- **Unit:** a unique new signup, not every app session.
- **Decision time:** the instant after signup completes.
- **Target:** at least one completed ride in the following seven days.
- **Feature availability:** data visible by decision time.
- **Action:** send a message, display an offer, or prioritize a user.
- **Constraints:** incentive budget, risk, latency, eligibility and policy.

The target variable might be

$$
Y_i=\mathbf1\{\text{rider }i\text{ completed at least one ride within 7 days}\}.
$$

The indicator $\mathbf1\{\cdot\}$ equals 1 when the condition is true, otherwise 0.

If you build the features using data observed after the action, the training task silently becomes easier than the actual production task. This is leakage, not intelligence.

## 9.2 Feature engineering as controlled representation learning

Useful tabular features may include recency, frequency, spend, cohort tenure, ratios, missingness flags, categorical context and interactions.

| Feature | Example | Failure mode |
|---|---|---|
| Recency | Days since last app session | Not defined for brand-new riders |
| Frequency | Completed rides in prior 28 days | Must exclude current outcome window |
| Monetary | Prior 90-day bookings | Heavy-tail outliers, changing currency |
| Ratios | Airport rides / total rides | Divide-by-zero, low-denominator noise |
| Categorical | Acquisition source | High cardinality, unseen categories |
| Interaction | Airport intent × home-region mismatch | Sparse combinations |
| Missingness | No payment method on file | May change after exposure |

A robust rate estimator often needs denominator smoothing. For example:

$$
\widehat r=\frac{\text{airport trips}+\alpha} {\text{all trips}+\alpha+\beta},
$$

which can be viewed as a Beta–Binomial posterior mean under modeling assumptions; $\alpha,\beta>0$ are prior pseudo-counts. If a rider has zero past trips and $\alpha=\beta=1$, the smoothed estimate is 0.5, not an infinite or undefined ratio. This does **not** mean the rider truly has 50% airport trips; the estimate reflects prior assumptions and a total lack of evidence.

**Data-centric mindset:** A precise target, reliable event logging and correct as-of feature windows often matter more than changing algorithms.

## 9.3 Confusion matrix, precision and recall

Suppose a churn model classifies riders as likely to churn:

| | Actually churns | Actually stays |
|---|---:|---:|
| Predicted churn | $TP=30$ | $FP=70$ |
| Predicted stay | $FN=30$ | $TN=870$ |

Total sample is 1,000, with 60 actual churners.

$$
\text{Precision}=\frac{TP}{TP+FP}=\frac{30}{100}=0.30,
$$

$$
\text{Recall}=\frac{TP}{TP+FN}=\frac{30}{60}=0.50,
$$

$$
\text{Specificity}=\frac{TN}{TN+FP}=\frac{870}{940}\approx0.926.
$$

- **Precision** asks: among predicted positives, how many truly are positive?
- **Recall** asks: among actual positives, how many did we catch?
- **Specificity** asks: among actual negatives, how many did we correctly exclude?

Accuracy equals $(TP+TN)/1000=0.90$. Yet predicting "no churn" for everyone gives accuracy $940/1000=0.94$, **higher**, while recall becomes zero. That illustrates why accuracy can mislead on imbalanced outcomes.

F1 is the harmonic mean of precision $P$ and recall $R$:

$$
F_1=\frac{2PR}{P+R}=\frac{2(0.3)(0.5)}{0.3+0.5}=0.375.
$$

F1 does not include true negatives, does not incorporate financial costs, and is not necessarily the right objective for business decisions.

## 9.4 Ranking, thresholding and calibration

These concepts should be separated.

### Ranking

ROC-AUC can be interpreted as the probability that a randomly chosen positive case ranks above a randomly chosen negative case, counting ties appropriately. It describes ordering, not calibrated probability.

Precision–recall curves emphasize positive retrieval; PR-AUC / average precision is sensitive to outcome prevalence, so compare cohorts carefully.

### Thresholding

A binary label is produced by a threshold:

$$
\hat Y_i=\mathbf1\{\hat p_i\ge t\}.
$$

$\hat p_i$ is the predicted positive probability and $t$ is a chosen threshold. Lowering $t$ typically increases recall and decreases precision, but not strictly in every dataset or for all thresholds.

### Calibration

A model is calibrated if, among cases assigned probability about 0.20, approximately 20% experience the event.

**Example:** Two models rank users in the same order. Model A outputs probabilities $(0.1,0.2,0.3)$ while Model B outputs $(0.5,0.6,0.7)$. Their AUC can be identical while business-cost calculations from probabilities differ greatly.

**Diagnostic:** Plot predicted risk versus empirical event rate in bins; inspect cohort/region calibration; evaluate log loss or Brier score.

The Brier score is

$$
BS=\frac1m\sum_{i=1}^m(\hat p_i-y_i)^2.
$$

If predicted probabilities are 0.8 for a positive and 0.4 for a negative, Brier is $[(0.8-1)^2+(0.4-0)^2]/2=0.10$.

Calibration methods include isotonic regression and Platt scaling, estimated on separate calibration data or within a cross-validation protocol.

## 9.5 Pick thresholds using business utility

Assume a simplified action produces benefit $B$ when the predicted event truly occurs, costs $C$ when it does not, and yields zero additional utility when we take no action. Expected utility from acting is

$$
E[U\mid p]=pB-(1-p)C.
$$

Act if this is positive. Rearranging:

$$
\boxed{p>\frac{C}{B+C}.}
$$

If $B=\$9$, $C=\$1$, the threshold is 0.1. This only works when probabilities are calibrated and the assumed costs/benefits are valid, homogeneous and incremental. It does **not** automatically optimize coupon campaigns.

**Coupon distinction:** The model may predict $P(\text{ride}\mid X)$ very well while coupon value depends on the difference between treated and untreated outcomes. That is a **causal** question, covered in Lesson 10.

For capacity constraints (e.g. 1,000 fraud-review slots), the policy can instead rank expected marginal value and choose the highest-value cases until capacity is exhausted.

## 9.6 Regression metrics

For continuous outcomes:

$$
MAE=\frac1m\sum_i|y_i-\hat y_i|, \; RMSE=\sqrt{\frac1m\sum_i(y_i-\hat y_i)^2}.
$$

MAE is average absolute error in original units; RMSE penalizes large errors more heavily.

Example residuals of 1, -1 and -4 give MAE $=2$ and RMSE $=\sqrt{6}\approx2.45$.

$R^2=1-SSE/SST$ measures performance relative to predicting the test-sample mean *under the given convention*, and may be negative on held-out data. A higher $R^2$ is not always a better operational outcome.

For highly skewed money metrics, consider quantiles, percent error carefully (zero denominators!), and segmentation of the largest residuals.

## 9.7 Error analysis and slicing

Aggregate model performance hides systematic failures. Break out performance by:

- New versus long-tenured riders.
- Airport versus non-airport ride use cases.
- Acquisition channels, device platform and region.
- High-value versus low-value riders.
- Experimental treatment status when action policies affect features or outcomes.

For each slice, report count, positive prevalence, calibration, relevant ranking/threshold metric and a confidence or uncertainty interval where practical.

**Be cautious:** Selecting "bad slices" from dozens of candidates on the test set and repeatedly changing the model can overfit your evaluation. Treat slice discovery as exploration and confirm important hypotheses on later data.

## 9.8 Additional Andrew Ng concepts: multiclass softmax and neural networks

Andrew Ng's modern ML specialization also introduces neural networks and multiclass classification. These don't replace the seven-lesson outline, but they fit naturally after loss and evaluation.

### Softmax classification

For $K$ mutually exclusive classes, a model outputs scores $z_1,\ldots,z_K$. Softmax converts scores into class probabilities:

$$
p_k=\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}},\; \sum_kp_k=1.
$$

Here $K$ is class count and $z_k$ is unnormalized score for class $k$.

For logits $(0,\log2,\log3)$, probabilities are $(1/6,2/6,3/6)$. The cross-entropy for true class 3 is $-\log(3/6)=\log2\approx0.693$.

In code, use numerically stable implementations that subtract the maximum logit before exponentiating (or use built-in logits-based losses).

### Neural networks as compositions of learned features

A simple dense network computes

$$
\mathbf a^{(1)}=g(W^{(1)}\mathbf x+\mathbf b^{(1)}), \; \hat y=h(W^{(2)}\mathbf a^{(1)}+\mathbf b^{(2)}).
$$

$W^{(l)}$ and $\mathbf b^{(l)}$ are weight matrices and bias vectors for layer $l$; $g$ is a nonlinear hidden-layer activation (e.g. ReLU); $h$ is an output activation (e.g. sigmoid or softmax).

Without nonlinear hidden-layer activations, composing dense linear layers collapses to a single linear map. **Backpropagation** applies the chain rule to compute how each parameter influences loss—exactly the calculus idea from Lesson 04.

~~~text
Input features → [Hidden layer + nonlinearity] → [Output logits] → Loss
       ↑                                                        │
       └──────────── gradient by backpropagation ───────────────┘
~~~

Trees and neural networks are different ways to represent interactions. For small/medium structured business tables, boosted trees often provide a strong baseline; deep networks can shine when representation learning across text, image and high-dimensional behavioral signals matters. Choose based on validation, scale, serving constraints and data characteristics—not fashion.

### SVM connection (historical course extension)

The earlier original Andrew Ng course included support vector machines. A linear soft-margin SVM minimizes a combination of margin penalties and hinge loss:

$$
J(\mathbf w,b)=\frac12\|\mathbf w\|^2+ C\sum_{i=1}^m\max(0,1-y_i(\mathbf w^\top\mathbf x^{(i)}+b)),
$$

where $y_i\in\{-1,+1\}$ and $C$ controls the penalty for margin violations. SVM scores are **not calibrated probabilities** by default. This offers a contrast with logistic cross-entropy and its probability interpretation.

These additions are concise bridges, not a substitute for a dedicated neural-network or SVM chapter.

### Companion bridge: unsupervised learning, anomaly detection and recommenders

The original Andrew Ng course also featured **K-means, principal component analysis (PCA), anomaly detection and recommender systems**. They are not the core subject of Lesson 09, but the same objective–validation reasoning applies.

**K-means clustering:** Given feature vectors $\mathbf x^{(1)},\ldots,\mathbf x^{(m)}$ and $K$ clusters, optimize both centroid positions $\boldsymbol\mu_k$ and assignments $c_i$:

$
\min_{\{c_i\},\{\boldsymbol\mu_k\}}
\sum_{i=1}^{m}\left\|\mathbf x^{(i)}-\boldsymbol\mu_{c_i}\right\|_2^2.
$

The assignment $c_i$ chooses a cluster from 1 through $K$; $\boldsymbol\mu_{c_i}$ is the centroid of that cluster. The squared Euclidean norm adds squared distances across features. Unlike logistic regression, there is **no label $y_i$**. For rider segmentation, standardize ride frequency and monetary spend, or dollars can dominate the distance. The algorithm alternates nearest-centroid assignment with averaging the members of each cluster; the result depends on initialization. Choosing $K$ solely by minimizing training inertia would always favor more clusters, so consider elbow/silhouette analysis and usefulness to the business.

**PCA for dimensionality reduction:** Standardize or center features appropriately and compute directions of maximum variance. For centered $\mathbf X\in\mathbb R^{m\times n}$, the top principal direction can be described as

$
\mathbf v_1=\arg\max_{\|\mathbf v\|_2=1}
\mathbf v^\top\left(\frac{\mathbf X^\top\mathbf X}{m}\right)\mathbf v.
$

$\mathbf v$ is a unit vector, and the matrix is a covariance-like quantity (using $m$ rather than $m-1$). PCA is **unsupervised**: maximum variance does not guarantee maximum prediction power. It can help compress highly correlated behavioral signals, but it may sacrifice interpretability.

**Gaussian anomaly detection:** Fit a distribution to normal behavior and flag events with unusually low likelihood:

$
\text{flag }x\text{ if }p(x)<\varepsilon,
$

where $p(x)$ is a modeled data density and $\varepsilon$ is an operating threshold. In payment risk, density-based anomalies can surface unexpected transaction patterns; tune the threshold on labeled validation examples when available. A low likelihood is **not** automatically fraud.

**Collaborative filtering / matrix factorization:** Represent rider and item preferences with latent vectors. For user $u$ and item $j$,

$
\hat r_{uj}=\mathbf p_u^\top\mathbf q_j+b_u+b_j+\mu,
$

where $\mathbf p_u,\mathbf q_j$ are learned latent factors and $b_u,b_j,\mu$ are user/item/global baselines. Learn factors by minimizing observed-interaction errors plus regularization. This idea underlies many recommendation systems; evaluation must respect missing-not-at-random exposure and time ordering.

**Takeaway:** Whether learning regression coefficients, clusters, components, anomalies or latent factors, first define the **objective** and then ask whether its evaluation reflects the **decision** you will make.

## 9.9 Python lab: ranking vs calibration vs decisions

~~~python
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, log_loss,
    brier_score_loss, precision_score, recall_score
)
from sklearn.calibration import CalibrationDisplay
import matplotlib.pyplot as plt

# p: predicted positive probabilities on untouched validation data
print("AUC:", roc_auc_score(y_val, p))
print("AP:", average_precision_score(y_val, p))
print("Log loss:", log_loss(y_val, p))
print("Brier:", brier_score_loss(y_val, p))

for threshold in [0.05, 0.1, 0.2, 0.5]:
    decision = (p >= threshold).astype(int)
    print(
        threshold,
        precision_score(y_val, decision, zero_division=0),
        recall_score(y_val, decision, zero_division=0)
    )

CalibrationDisplay.from_predictions(y_val, p, n_bins=10)
plt.show()
~~~

**Exercise:** Imagine two models with similar AUC but one systematically overpredicts activation by 15 percentage points. Explain which you would use for budget-aware expected value calculations and why calibration may matter more than tiny AUC differences.

### Mini-project: A product decision memo

Build a churn classifier; report:
1. Target and prediction time.
2. Data leakage audit.
3. ROC-AUC, average precision, log loss and calibration.
4. Precision/recall at a fixed contact budget.
5. Cohort error slices.
6. Caveat explaining why churn risk is not uplift.

## 9.10 Interview practice

**Q1. AUC improves but ROI falls. How is that possible?** The new model may rank differently in the actionable top segment, be miscalibrated, or target high-propensity riders without incremental effect.

**Q2. Is 99% accuracy good on a 1% event?** Not necessarily; a trivial all-negative classifier is 99% accurate but has no positive recall.

**Q3. What's the difference between ROC-AUC and PR-AUC?** ROC-AUC compares true and false positive ranking across thresholds; PR-AUC emphasizes precision and recall, strongly influenced by prevalence.

**Q4. When use RMSE instead of MAE?** When very large errors deserve disproportionate penalty and the outlier sensitivity is appropriate.

**Q5. What breaks probability interpretation for SVMs?** Raw margins are scores, not calibrated event probabilities.

**Q6. Why do neural networks require nonlinear hidden activations?** Otherwise consecutive linear maps collapse into a single linear function.

### Memorize

- **Ranking $\neq$ calibration $\neq$ classification threshold $\neq$ business value.**
- Define *as-of time* before feature engineering.
- Calibration matters when actions depend on expected economic value.
- For intervention targeting, learn **incrementality**, not just propensity.

### Bridge to Lesson 10

We can now estimate which riders are likely to activate, churn or travel. The central causal question remains: *which riders change their behavior when we intervene?* [Next: Causal ML and Uplift →](Lesson10_Causal_ML.md)

---
**Further reading:** [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction); [Advanced Learning Algorithms](https://www.coursera.org/learn/advanced-learning-algorithms). Original companion synthesis.