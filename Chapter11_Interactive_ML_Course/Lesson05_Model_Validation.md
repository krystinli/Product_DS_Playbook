# Lesson 05 — Model Evaluation, Validation & Error Analysis

> **Course level:** Experienced Product/Decision DS · **Suggested study:** 40–55 minutes + lab  
> **Prerequisite:** [Lesson 04: Loss and optimization](Lesson04_Loss_and_Optimization.md).

## Start here — Why a model that remembers everything can fail

<img src="assets/first_principles_05.svg" width="700" alt="Why a model that remembers everything can fail">

Imagine preparing for an exam by memorizing the answer key. You score perfectly on practice questions but struggle when the wording changes. A model can do the same thing. Training data teaches the model; validation data helps you choose its settings; test data is the final exam.

Suppose you have 100,000 signup records. Use 60,000 to fit coefficients, 20,000 to compare models and 20,000 for one final evaluation. If predicting next month's riders, split chronologically instead of randomly mixing months.

### Build intuition for bias and variance before the equation

Imagine repeatedly collecting new training datasets and fitting the same algorithm. At a particular rider profile, the true average outcome is 10 rides. Three fitted models predict 6, 8 and 10. Their average is 8: the bias is −2, and squared bias is 4. Their variance (using the population convention for these three equally likely fits) is (4 + 0 + 4)/3 = 2.67. If individual outcomes also fluctuate around the true mean with noise variance 3, expected squared prediction error is 4 + 2.67 + 3 = 9.67.

The expectation symbol E means an average over hypothetical repetitions. In the bias–variance formula, the fitted model changes across training datasets while the feature profile stays fixed. Irreducible noise is variation in actual outcomes even for identical measured features. More training data can reduce estimation variance but cannot eliminate genuinely unpredictable outcome noise.

| Training error | Validation error | Interpretation |
|---:|---:|---|
| 25 | 26 | Possibly underfit, if achievable error is much lower |
| 2 | 25 | Possibly overfit |
| 5 | 6 | Good generalization if 6 meets the goal |

**Check yourself:** Would collecting more representative data be the first thing to try for the second row? Often yes; also investigate leakage and regularization.

---


## 5.0 Why this follows optimization

We optimized a model to make its training predictions accurate. But training loss is evaluated on *observations used to tune parameters*. A model can memorize those observations without learning patterns that transfer. The next question is therefore **generalization**: how well does it predict unseen cases from the population where we intend to deploy it?

An Andrew Ng-style diagnostic sequence starts by identifying whether the problem is data quality, **high bias (underfitting)**, **high variance (overfitting)**, or distribution mismatch—before trying another algorithm.

**Learning goals:** Build leakage-safe splits; calculate cross-validation error; interpret learning curves; perform bias/variance diagnosis; distinguish train–validation mismatch from true overfitting; understand model and data-centric improvements.

## 5.1 Training, cross-validation, and test sets

- **Training set:** fits model parameters, including any learned imputers, normalizers, feature selectors, and encoders.
- **Cross-validation (CV) / development set:** selects model family, features, hyperparameters, and thresholds.
- **Test set:** provides the final, relatively unbiased evaluation *after* those choices are fixed.

For fitted model $\hat f_{\theta}$ and validation data of size $m_{\mathrm{cv}}$, the empirical validation risk is

$$
\widehat R_{\mathrm{cv}}= \frac{1}{m_{\mathrm{cv}}}\sum_{i=1}^{m_{\mathrm{cv}}} \ell(y^{(i)},\hat f_\theta(x^{(i)})).
$$

Here $\ell$ is the chosen per-example loss, $x^{(i)}$ the feature vector, $y^{(i)}$ the true outcome, and $m_{\mathrm{cv}}$ the number of validation examples.

**Numerical example:** With squared prediction errors $1,4,9,16$, validation MSE is $(1+4+9+16)/4=7.5$. Comparing this with training MSE of 1.0 produces a substantial generalization gap. That gap is a diagnostic signal—not proof of any one cause.

~~~text
Past  ─────────────────────────────────────────────────────→ Future
        TRAIN                   VALIDATE           TEST
        Fit parameters          Tune choices       One final check
~~~

A common split is 60/20/20, but it is not universally optimal. For large datasets, smaller percentages can still leave enormous held-out samples. For time-dependent data, *temporal correctness* matters more than tidy percentages.

## 5.2 K-fold cross-validation

Instead of using one fixed development sample, rotate the holdout:

$$
\widehat R_{\mathrm{CV}}=\frac1K\sum_{k=1}^{K}\widehat R_k.
$$

$K$ is the number of folds and $\widehat R_k$ the average loss in held-out fold $k$. Equal weighting is appropriate for equally sized folds. To estimate row-level average loss with unequal folds, weight each fold by its sample size.

**Worked example:** Five equally sized folds produce loss $[0.18,0.20,0.22,0.19,0.21]$. Mean CV loss is $0.20$. An estimate of variability across folds can help detect instability, but folds overlap in training observations; fold standard deviation is **not** a simple unbiased standard error for performance.

| Validation design | Use when | Main failure to avoid |
|---|---|---|
| Random shuffled | Rows are approximately independent/exchangeable | Temporal leakage |
| Stratified | Target classes are imbalanced | Imbalance still may require cost-aware metrics |
| GroupKFold | Users/accounts repeat across rows | Same rider in train and validation |
| TimeSeriesSplit | Future outcomes are the goal | Training on future rows |
| Nested CV | Many hyperparameters and small dataset | Selection bias from reusing test data |

**Staff DS nuance:** For models with 28-day future labels, holdout rows near the temporal boundary may have overlapping label windows with training. Define a deliberate embargo or gap when necessary; make sure all labels have matured.

## 5.3 Bias vs. variance: what each error pattern means

<img src="assets/bias_variance_learning_curves.svg" width="700" alt="Illustrative training and validation learning curves for high bias and high variance.">

Training and validation error play different roles.

| Pattern | Training error | CV error | Likely issue | First action |
|---|---|---|---|---|
| High bias | High | High and similar | Underfitting | Better features, more flexible model, weaker regularization |
| High variance | Low | Much higher | Overfitting | More representative data, regularization, simplify, debug leakage |
| Good fit | Acceptable | Similar and low | No obvious gap | Compare with business threshold and baseline |
| Distribution mismatch | Low on train-like dev | High on production-like dev | Different data domains | Collect representative data; analyze subpopulation |

**Irreducible noise matters.** For noisy outcomes such as spending, some error cannot be removed by a better algorithm. Compare to an achievable benchmark or human/business baseline before classifying error as avoidable.

Under squared loss at a fixed feature vector $\mathbf x$, a stylized bias–variance decomposition is

$$
E[(Y-\hat f(\mathbf x))^2] = (E[\hat f(\mathbf x)]-f(\mathbf x))^2 +\mathrm{Var}(\hat f(\mathbf x)) +\sigma^2(\mathbf x).
$$

The three terms represent squared bias, estimator variance across training sets, and irreducible conditional outcome noise. The decomposition assumes the model estimation randomness and new outcome noise are independent.

**Hand example:** A model with squared bias 4, variance 9 and noise 2 has expected squared error 15. Increasing complexity might reduce bias to 2 but raise variance to 15: error becomes 19, *worse overall*.

## 5.4 Learning curves: why "more data" is not always the answer

A learning curve plots train and validation errors against the number of training examples.

~~~text
Error
  │ Validation error  ╲____
  │                    ╲
  │ Training error  ____╱───
  └───────────────────────── Training examples
~~~

- If train and CV errors converge at **high error**, additional data alone may not fix high bias.
- If CV is much higher than train, more *relevant, representative* examples can help high variance.
- If both curves improve with sample size, collecting more data may be promising.
- If the validation population differs from production, a beautiful learning curve can still be irrelevant.

**Question to rehearse:** An airport model trained on predominantly U.S. rides scores worse on Canadian airport trips. Is that necessarily overfitting? No. It might be geographical **distribution mismatch** rather than classic high variance.

## 5.5 Error analysis: the often-missed Andrew Ng concept

Aggregate metrics hide useful clues. Inspect a sample of incorrect predictions and classify errors by actionable categories.

**Example: rider activation model**

| Error slice | Illustrative symptom | Possible investigation |
|---|---|---|
| New riders | Low recall | Sparse history, cold start |
| Airport trips | Underprediction | Contextual travel patterns |
| Specific regions | Uncalibrated probabilities | Market shift |
| Promotions | High false positives | Exposure/treatment leakage |
| Payment failures | Systematic residuals | Missing payment-state features |

A practical loop:
1. Identify costly errors using the *actual* decision goal.
2. Hand-inspect a manageable set and record mutually interpretable categories.
3. Estimate category frequency and impact—do not prioritize only memorable anecdotes.
4. Propose the smallest change to data, features, labels, or modeling that addresses the biggest category.
5. Evaluate the change on a stable, appropriate CV set.
6. Do not repeatedly tune on the final test set.

This is **data-centric ML**: fixing target definitions and feature quality may outperform adding model complexity.

## 5.6 Data leakage: the most common silent failure

**Target leakage** includes information about the future outcome in predictors. **Group leakage** includes correlated versions of the same entity on both sides. **Preprocessing leakage** occurs when preprocessing is estimated using validation/test information.

**Lyft example:** At signup time $t_0$, predict whether a rider takes a ride by day 7.

Valid as-of features: signup region, acquisition channel, app platform, profile completion at $t_0$.

Invalid: first-session coupon redemption status on day 2, number of rides during days 1–7, payment failure recorded after $t_0$.

**Timeline:**

~~~text
Historical features        Decision time       Outcome window
[--- X available ---]       t₀  |             [t₀, t₀ + 7 days]
           ✓                     |                     ✗ feature
~~~

If scaling is fitted on **all rows before cross-validation**, validation distribution information leaks into training. Wrap transformations inside a scikit-learn Pipeline.

## 5.7 Evaluation distribution and deployment drift

Ordinary validation asks: how does the model perform under the chosen holdout distribution? Deployment asks: how does it perform on next month's users after acquisition shifts or an experiment changes product behavior?

Distinguish:
- **Covariate shift:** feature distribution $P(X)$ changes.
- **Prior probability shift:** outcome prevalence changes.
- **Concept drift:** relationship $P(Y\mid X)$ changes.
- **Policy feedback:** model decisions alter future data, so training logs are no longer passive observations.

For a coupon model, introducing a new campaign changes what riders see, so a model trained on historical policies may no longer be calibrated under the new policy.

## 5.8 An end-to-end Python evaluation template

~~~python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

# X must be chronological, numeric, and constructed as of prediction time.
# y contains fully observed labels. Apply a temporal gap if windows overlap.
cv = TimeSeriesSplit(n_splits=5, gap=7)
losses, aucs = [], []
for train_idx, val_idx in cv.split(X):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000))
    ])
    model.fit(X[train_idx], y[train_idx])
    p = model.predict_proba(X[val_idx])[:, 1]
    losses.append(log_loss(y[val_idx], p))
    if len(np.unique(y[val_idx])) == 2:
        aucs.append(roc_auc_score(y[val_idx], p))
print("Log loss by fold:", losses)
print("Mean log loss:", np.mean(losses))
print("AUC folds with two classes:", aucs)
~~~

**Important:** The parameter gap=7 refers to seven **rows**, not seven days. For daily one-row-per-day data this coincides with seven days; otherwise calculate a time-aware embargo explicitly.

### Mini-project: Run an error-analysis investigation

1. Choose a rider churn or fraud target and a concrete prediction timestamp.
2. Draw the as-of feature and label windows.
3. Compare shuffled, group-aware, and chronological validation, explaining which is deployable.
4. Plot train and CV loss against training size.
5. Create an error-slice table; identify one data change worth prioritizing.

**Deliverable:** One page with leakage audit, learning curve, three high-impact error categories, and a go/no-go recommendation.

## 5.9 Interview practice

**Q1. Why not tune on test data?** Each comparison overfits decisions to that test set and biases final performance estimates.

**Q2. Validation loss rises but training loss falls as tree depth increases. What happened?** The model may be overfitting; check data leakage and variance before assuming depth is the only cause.

**Q3. When does collecting more examples help?** Primarily when limited representative training data contributes to high variance; more data does not automatically fix label error, high bias or covariate mismatch.

**Q4. A random split yields AUC 0.91; chronological holdout yields 0.73. Which matters?** The chronological holdout if the actual deployment predicts future riders; audit leakage and distribution change.

**Q5. What should you do if false negatives are concentrated among new riders?** Verify labels and as-of features; test cold-start features or segment-specific modeling, then measure business impact rather than merely aggregate AUC.

### Remember

**High bias → underfit. High variance → overfit. Data mismatch → different distribution. Leakage → invalid evaluation.** The first job is *diagnosis*, not automatically trying a more sophisticated model.

### Transition to Lesson 06

Once a meaningful validation set reveals a generalization gap, regularization gives us a systematic way to trade model flexibility for stability. [Next: Regularization →](Lesson06_Regularization.md)

---
**Further reading:** [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) and [Machine Learning Yearning](https://www.deeplearning.ai/resources/machine-learning-yearning/). Original synthesis, not reproduced lecture material.