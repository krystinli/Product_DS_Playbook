# Lesson 08 — Gradient Boosting, Boosted Trees & XGBoost

> **Level:** Experienced Product/Decision DS · **Study:** 40–55 minutes + lab  
> **Prerequisite:** [Lesson 07: Decision Trees and Random Forests](Lesson07_Trees_and_Random_Forests.md)

## Start here — Build an ensemble one correction at a time

<img src="assets/first_principles_08.svg" width="700" alt="Build an ensemble one correction at a time">

A weak learner is a model that provides a useful but limited prediction, often a shallow tree. Boosting combines many such learners. Unlike a random forest, each new learner is trained in response to the current ensemble's mistakes.

Suppose three actual outcomes are 2, 4 and 9 rides. Begin with a prediction of 5 for everyone. The residuals (actual minus prediction) are −3, −1 and +4. A small tree might learn to lower predictions for the first two profiles and raise them for the third. With a learning rate of 0.5, corrections of −2, −1 and +3 produce new predictions of 4, 4.5 and 6.5. The next tree starts from these improved predictions, not from scratch.

For squared loss, the residual is exactly the negative derivative with respect to prediction when using half-squared error. For other losses, the equivalent correction is called a pseudo-residual. For logistic loss, it is actual label minus predicted probability, but the correction updates the logit score. A logit is the logarithm of the odds; sigmoid converts it back to a probability.

A Hessian is a second derivative: it describes how the slope itself changes. Second-order boosting uses this curvature to estimate how large a correction should be. You can understand ordinary boosting without knowing Hessians first.

**Check yourself:** Why might 1,000 boosting rounds perform worse than 100? Later corrections may fit noise; use validation and early stopping.

---


## 8.0 The missing bridge: averaging vs correcting

A random forest addresses noisy trees by averaging many trees fitted mostly independently. Boosting instead trains a sequence of weak learners: the next learner focuses on what the current ensemble still predicts poorly.

This distinction connects Lesson 04's **gradients** to Lesson 07's **trees**. A gradient tells us which direction decreases loss; a small tree can approximate that correction across the feature space.

## 8.1 Three stages of the algorithm

<img src="assets/bagging_vs_boosting.svg" width="700" alt="Independent trees averaged by bagging versus sequential correction trees added by boosting.">

1. **Initialize** a simple prediction, such as the average outcome for squared error.
2. **Compute pseudo-residuals:** negative gradients of loss with respect to current predictions.
3. **Fit a weak learner** to approximate those gradients; add a scaled correction and repeat.

For an additive ensemble:

$$
\boxed{F_M(x)=F_0(x)+\eta\sum_{m=1}^{M}h_m(x).}
$$

$F_0$ is the initial score, $h_m$ is correction tree $m$, $M$ the number of boosting rounds, and $\eta$ the learning rate. Some implementations also fit a per-tree line-search multiplier that can be absorbed into $h_m$.

The incremental view is

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x).
$$

~~~text
Initial estimate ─→ errors ─→ correction tree 1
        ↑                           │
        └──── add η × correction ───┘
        ↑                           │
        └── correction tree 2 ──────┘
        ... until validation says stop
~~~

## 8.2 Squared-error boosting: derive the residual connection

Suppose the loss per observation is

$$
\ell(y,F)=\frac12(y-F)^2.
$$

Differentiate with respect to the *prediction* $F$:

$$
\frac{\partial \ell}{\partial F}=F-y.
$$

The negative gradient is therefore

$$
r=y-F.
$$

So under squared loss, **fit the next tree to residuals**. The tree learns which segments are systematically underpredicted or overpredicted.

### Numerical walkthrough

Take three riders with actual next-month bookings $y=(2,4,9)$ and initial constant prediction $F_0=(5,5,5)$.

Residuals are $(-3,-1,4)$. Suppose an illustrative next tree predicts corrections $h_1=(-2,-1,3)$; with $\eta=0.5$:

$$
F_1=(5,5,5)+0.5(-2,-1,3)=(4,4.5,6.5).
$$

The squared errors change:
- Before: $(2-5)^2+(4-5)^2+(9-5)^2=26$.
- After: $(2-4)^2+(4-4.5)^2+(9-6.5)^2=10.5$.

The error shrinks significantly, though not every boosting step on an arbitrary approximation is guaranteed to reduce validation loss.

**Key insight:** Boosting is *stagewise optimization in function space*—the parameters being added are entire trees, not just numerical coefficients.

## 8.3 Classification: boosting log-odds, not raw probabilities

For a binary classifier, the ensemble score $F(x)$ is often a *logit*:

$$
p(x)=\sigma(F(x))=\frac1{1+e^{-F(x)}}.
$$

Binary cross-entropy as a function of logit has derivative

$$
\frac{\partial\ell}{\partial F}=p-y.
$$

Therefore the negative gradient is $y-p$.

If a positive label has predicted probability $0.2$, pseudo-residual is $1-0.2=0.8$: increase the logit. If a negative label has probability $0.9$, pseudo-residual is $0-0.9=-0.9$: decrease the logit.

**Do not confuse scales:** Most logistic boosting methods update logits rather than adding a fixed number of percentage points to predicted probabilities. A +0.5 logit adjustment changes probability differently depending on its starting value.

For example, logit $0$ implies 50% probability; increasing to $0.5$ implies about 62.2%. Logit $3$ implies about 95.3%; increasing to $3.5$ implies about 97.1%.

## 8.4 First-order versus second-order boosting

Gradient boosting can be described using first derivatives; optimized implementations may also exploit curvature.

For a current logit $F_i$, define

$$
g_i=\frac{\partial\ell(y_i,F_i)}{\partial F_i}, \; h_i=\frac{\partial^2\ell(y_i,F_i)}{\partial F_i^2}.
$$

For binary logistic loss, $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$. XGBoost-style methods use these derivatives to approximate the objective around current scores, select efficient tree splits, and compute leaf weights, together with explicit complexity penalties.

For a leaf with examples $I$, one stylized regularized second-order weight is

$$
w^*=-\frac{\sum_{i\in I}g_i}{\sum_{i\in I}h_i+\lambda},
$$

where $\lambda$ is the L2 leaf-weight penalty and positive denominator conditions are assumed. This is **not** the same $\lambda$ scaling or parameter object as ordinary Ridge regression.

**Numerical example:** If $\sum g_i=-4$, $\sum h_i=6$ and $\lambda=2$, the leaf weight is $4/8=0.5$ (before any learning-rate scaling). The positive weight moves logit predictions upward for examples in that leaf.

This section extends the first-order intuition; you do not need to memorize the full implementation to reason well in interviews, but know why curvature may speed or stabilize training.

## 8.5 XGBoost, LightGBM and CatBoost

| Framework | Main practical idea | Watch out for |
|---|---|---|
| XGBoost | Regularized gradient-boosted trees; optimized splitting and missing-value handling | Tuning and compute |
| LightGBM | Histogram-based and leaf-wise growth optimized for speed | Small data or unconstrained leaf-wise growth can overfit |
| CatBoost | Native treatment of categorical features and ordered statistics | Category leakage and deployment feature parity |

All three implement variants of gradient-boosted decision trees, but **algorithms, categorical treatment, defaults and output calibration can differ**. They are not interchangeable simply because they all "use boosting."

Andrew Ng's specialization introduces boosted trees/XGBoost in the advanced algorithms section; here we connect them to real product modeling choices.

## 8.6 Hyperparameters: what actually matters

| Parameter | Intuition | Common failure |
|---|---|---|
| Number of rounds | Number of sequential corrections | Too many → overfit |
| Learning rate | Size of each correction | Too high → unstable/generalization issues |
| Max depth / leaf count | Interaction complexity | Deep trees chase sparse noise |
| Minimum child weight / leaf size | Evidence needed in a leaf | Tiny slices are unreliable |
| Row subsampling | Stochastic regularization | Too low → high variance per round |
| Column subsampling | Feature decorrelation | Important interactions may be missed |
| L1/L2 regularization | Penalizes leaf scores | Too strong → underfit |
| Early stopping | Pick a good number of rounds using validation | Leakage if validation reused as final test |

### Learning rate and number of trees interact

A smaller rate usually needs more boosting rounds. This is not a universal guarantee of better accuracy: validate rather than assume that shrinking the rate and increasing trees always helps.

### Avoid the common "train on validation" mistake

For early stopping, the validation set guides the number of rounds. Keep a separate final test set untouched. Ideally use temporal validation for forecasting rider behavior.

## 8.7 Diagnosing learning curves

~~~text
Loss
  │ Train loss          ╲_________
  │ Validation loss     ╲____╱─── rising (overfit)
  │                           ↑ choose best iteration
  └───────────────────────────── boosting rounds
~~~

- Both losses high: underfitting, weak features, insufficient rounds or excessive regularization.
- Train falls and validation rises: overfitting or time-mismatch.
- Both improve: increasing rounds may help.
- Validation unstable: rare positive labels, sparse leaves, temporal shifts, or excessive learning rate.

**Staff DS distinction:** A lower log loss does not automatically yield a better coupon policy. If our decision is top 5% of riders by incremental effect, we also need causal evaluation and capacity-aware metrics.

## 8.8 Product use cases

**Meta — Reels engagement:** User × content × context interactions can be nonlinear; boosted trees form a strong tabular baseline. Watch for serving costs, timestamp leakage, long-tail classes and miscalibration across viewer cohorts.

**Lyft — Airport ride propensity:** Days since prior airport intent, home-region mismatch, upcoming travel season and prior ride frequency interact. Validate on later months because holiday travel behavior shifts.

**Capital One — Risk modeling:** High-cardinality categoricals, changing portfolio composition and temporal holdout design may matter more than the last fractional AUC gain.

## 8.9 Hands-on Python: boosting vs random forest

~~~python
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.metrics import log_loss, roc_auc_score

models = {
    "forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=30,
        random_state=42, n_jobs=-1
    ),
    "boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200,
        max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=False, random_state=42
    ),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict_proba(X_val)[:, 1]
    print(name, log_loss(y_val, p), roc_auc_score(y_val, p))
~~~

The code assumes binary labels and numeric/encoded feature inputs. Decide *a priori* whether the holdout is chronological or grouped; do not select a model solely using a random holdout when production forecasts the future.

**Mini-project**
1. Simulate a nonlinear binary problem with two interacting features.
2. Fit logistic regression, forest and boosting with the same safe data split.
3. Plot train and validation log loss across boosting iterations.
4. Calibrate probabilities if needed, using separate held-out data.
5. Write a 30-second recommendation: performance, complexity, inference latency, drift sensitivity.

## 8.10 Interview drill

**Q1. Bagging vs boosting?** Bagging averages separately fitted learners to reduce variance. Boosting adds learners sequentially to reduce residual error or optimize an objective.

**Q2. What are pseudo-residuals?** Negative derivatives of loss with respect to the current prediction.

**Q3. Why not say boosting simply fits residuals?** That's literally true for squared loss; general losses use gradients, and second-order variants may use Hessians.

**Q4. Why is early stopping regularization?** It constrains how much the sequential model can adapt to training noise, based on validation performance.

**Q5. Is tree importance causal?** No. A split can exploit confounding, proxies or leakage.

**Q6. When prefer boosting over a forest?** When nonlinear tabular interactions and strong predictive performance matter, with appropriate tuning and validation; forests may offer a simpler, robust baseline.

### Memorize

**Random Forest = independently fitted diverse trees + averaging. Gradient Boosting = sequentially added corrections minimizing a differentiable loss.** For squared loss the pseudo-residual is $y-\hat y$; for binary log loss in logit space it is $y-p$.

### Bridge to Lesson 09

We can now train excellent models. But what does "excellent" mean for a real decision—ranking, probability calibration, precision at capacity, expected profit, or incremental impact? [Next: Feature Engineering and Model Evaluation →](Lesson09_Model_Evaluation.md)

---
**Further reading:** [Advanced Learning Algorithms — Andrew Ng / DeepLearning.AI](https://www.coursera.org/learn/advanced-learning-algorithms). Independently authored companion notes.