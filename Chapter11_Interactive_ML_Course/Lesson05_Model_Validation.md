# Lesson 5 — Model Validation, Bias & Variance

**Machine Learning 101 · 30–40 minutes · Learn from first principles**

## Study progress checklist

Check off each section as you finish it. Click any section title to jump directly to it. To save your progress, edit this Markdown file and commit the checkbox changes (`[ ]` → `[x]`).

- [ ] [5.1 Learning versus memorizing](#51-learning-versus-memorizing)
- [ ] [5.2 Underfitting versus overfitting](#52-underfitting-versus-overfitting)
- [ ] [5.3 Training, validation and test datasets](#53-training-validation-and-test-datasets)
- [ ] [5.4 How model selection works](#54-how-model-selection-works)
- [ ] [5.5 What is bias?](#55-what-is-bias)
- [ ] [5.6 What is variance?](#56-what-is-variance)
- [ ] [5.7 Bias and variance together](#57-bias-and-variance-together)
- [ ] [5.8 Irreducible error: why no model is perfect](#58-irreducible-error-why-no-model-is-perfect)
- [ ] [5.9 The bias–variance decomposition](#59-the-biasvariance-decomposition)
- [ ] [5.10 The bias–variance trade-off](#510-the-biasvariance-trade-off)
- [ ] [5.11 Diagnosing high bias and high variance](#511-diagnosing-high-bias-and-high-variance)
- [ ] [5.12 Learning curves: should we collect more data?](#512-learning-curves-should-we-collect-more-data)
- [ ] [5.13 A systematic model-improvement framework](#513-a-systematic-model-improvement-framework)
- [ ] [5.14 Cross-validation](#514-cross-validation)
- [ ] [5.15 Product DS: choose the right data split](#515-product-ds-choose-the-right-data-split)
- [ ] [5.16 Data leakage](#516-data-leakage)
- [ ] [5.17 Data distribution mismatch](#517-data-distribution-mismatch)
- [ ] [5.18 Error analysis: choosing what to improve](#518-error-analysis-choosing-what-to-improve)
- [ ] [5.19 Hands-on Python: observe overfitting](#519-hands-on-python-observe-overfitting)
- [ ] [5.20 Things to memorize](#520-things-to-memorize)
- [ ] [5.21 Interview preparation](#521-interview-preparation)
- [ ] [5.22 Knowledge checkpoint](#522-knowledge-checkpoint)

---

In Lesson 4, we opened the black box of \`model.fit()\`. We learned how a machine makes predictions, calculates loss, computes gradients and repeatedly updates parameters to minimize training cost.

$$
\theta^*=\arg\min_\theta J_{\mathrm{train}}(\theta)
$$

But there is a fundamental problem: **we don't ultimately want to predict the data we already have. We want to predict data we have never seen.**

Imagine a Lyft rider activation model with 99% accuracy on historical signups but poor accuracy on next month's signups. Has it learned rider behavior or memorized historical patterns?

This chapter teaches us how to tell.

## 5.1 Learning versus memorizing

Imagine three students preparing for a math exam. One did not learn enough; one understands the concepts; one memorized the practice answer key. The third student might ace practice questions but struggle on a new exam.

<img src="assets/lesson05_learning_memorizing.svg" width="700" alt="Three students: underlearning, understanding concepts, and memorizing practice answers; connected to underfitting, generalization and overfitting.">

| Student | Machine learning equivalent |
|---|---|
| Didn't learn enough | Underfitting |
| Understands transferable concepts | Good generalization |
| Memorizes answer key | Overfitting |

**Generalization** is a model's ability to perform well on previously unseen examples from a relevant target population.

## 5.2 Underfitting versus overfitting

Let's predict future rider engagement using the number of rides completed during the first week. Suppose engagement rises rapidly at first, then has diminishing returns.

<img src="assets/lesson05_model_complexity.svg" width="700" alt="Three panels: overly straight underfit, appropriate smooth fit, and a zigzag overfit through illustrative observations.">

**Underfitting** happens when a model fails to capture important patterns in data. A straight line may miss nonlinear relationships, interactions or changes in slope.

**Overfitting** happens when a model adapts to incidental patterns and noise specific to its training sample.

For example, a model might learn that signups on one unusually successful marketing day were more likely to activate. That association may not transfer to a future month.

**The important distinction:** training error describes historical fit; generalization error describes prediction quality on genuinely new cases.

## 5.3 Training, validation and test datasets

To estimate generalization before deployment, deliberately hold back observations.

<img src="assets/lesson05_data_split.svg" width="700" alt="An illustrative dataset split into 60 percent training, 20 percent validation and 20 percent final testing.">

For 100,000 rider observations, an illustrative split is:

| Dataset | Number | Responsibility |
|---|---:|---|
| Training | 60,000 | Learn parameters and preprocessing transformations |
| Validation (development) | 20,000 | Choose model family, features, hyperparameters and decisions |
| Test | 20,000 | Final assessment after choices are fixed |

These percentages are examples, not universal rules. Chronological or group-aware splits can matter far more than exact proportions.

### Parameters versus hyperparameters

| Parameters | Hyperparameters |
|---|---|
| Regression coefficients | Regularization strength |
| Neural network weights | Learning rate |
| Fitted tree split thresholds | Maximum tree depth |
| Leaf predictions | Number of trees |

Parameters are generally learned from training data; hyperparameters are selected using validation data. **Don't use the final test set for tuning either.**

## 5.4 How model selection works

Suppose we train six decision trees to predict seven-day activation, varying maximum depth:

| Maximum tree depth | Training error | Validation error |
|---:|---:|---:|
| 1 | 28% | 29% |
| 2 | 22% | 23% |
| 3 | 17% | 19% |
| 5 | 12% | **16%** |
| 8 | 6% | 20% |
| 15 | **1%** | 28% |

<img src="assets/lesson05_model_selection.svg" width="700" alt="Tree depth versus training and validation error; training error continually decreases but validation is minimized around depth five.">

The deepest tree has the lowest training error, but **depth five wins on validation**. Only after we select this model do we evaluate it on the untouched test set.

Repeatedly looking at test performance and adjusting the model turns the test set into another validation set, making the final reported score optimistically biased.

**Quick check:** Why not choose depth 15? Its training error is excellent, but its validation error is markedly worse.

## 5.5 What is bias?

In statistics, **bias is systematic deviation between a learning procedure's average prediction and the true expected outcome**.

Imagine a fixed rider profile whose true expected monthly ride count is 10. Train the same algorithm on different possible training datasets; fitted models predict 6, 8 and 10.

Their average prediction is:

$$
E[\hat f(x)]=\frac{6+8+10}{3}=8
$$

The bias at this fixed profile is:

$$
\mathrm{Bias}(\hat f(x))=E[\hat f(x)]-f(x)=8-10=-2
$$

Here $x$ is the rider profile, $f(x)$ is the true conditional mean, $\hat f(x)$ is a fitted model's prediction, and $E$ denotes averaging over the possible training datasets.

<img src="assets/lesson05_bias_variance_intuition.svg" width="700" alt="Repeated training datasets produce predictions 6, 8 and 10 around a true expected value of 10.">

The prediction algorithm systematically underpredicts this profile by two rides on average. Its **squared bias** is four.

## 5.6 What is variance?

Bias asks whether predictions are systematically off target. **Variance asks how much the fitted predictions change across possible training datasets.**

| Dataset | Algorithm A | Algorithm B |
|---|---:|---:|
| 1 | 9 | 2 |
| 2 | 10 | 10 |
| 3 | 11 | 18 |
| Mean | 10 | 10 |

Both algorithms have zero bias relative to a true expected outcome of 10. But B is much less stable.

For these equally likely illustrative outcomes, variance is average squared deviation from their mean:

$$
\mathrm{Var}_A=\frac{(9-10)^2+(10-10)^2+(11-10)^2}{3}
=\frac23\approx0.67
$$

$$
\mathrm{Var}_B=\frac{(2-10)^2+(10-10)^2+(18-10)^2}{3}
=\frac{128}{3}\approx42.67
$$

<img src="assets/lesson05_prediction_spread.svg" width="700" alt="Two algorithms with equal mean predictions but dramatically different spreads across model refits.">

The general formula is:

$$
\mathrm{Var}(\hat f(x))=E[(\hat f(x)-E[\hat f(x)])^2]
$$

For modeling, this variance is about **variation across fitted models** at the same $x$. It is not necessarily the variance in the actual rider outcome.

High-capacity models such as unrestricted trees may change predictions dramatically when a few training rows change.

## 5.7 Bias and variance together

The classic dartboard analogy helps separate average accuracy and prediction stability.

<img src="assets/lesson05_bias_variance_targets.svg" width="700" alt="Four target plots: low-bias low-variance, low-bias high-variance, high-bias low-variance, and high-bias high-variance.">

Each dot represents the prediction of a model trained on a different dataset. The bull's-eye represents the true expected outcome.

The best upper-left case is both centered correctly and tightly clustered.

**Exercise:** If all predictions are tightly clustered but consistently far from the target, is that high bias or high variance? **High bias.**

## 5.8 Irreducible error: why no model is perfect

Even riders with identical measured features may behave differently. One gets sick; one has unexpected travel; another starts working remotely.

We can write the observed outcome as:

$$
Y=f(x)+\epsilon
$$

Here $f(x)$ is the true expected outcome conditional on the available features and $\epsilon$ is random variation around it, with $E[\epsilon\mid X=x]=0$.

<img src="assets/lesson05_irreducible_noise.svg" width="700" alt="Observed outcomes scattered around a smooth true conditional mean, with vertical differences illustrating noise.">

Even a model that learns $f(x)$ perfectly cannot eliminate unpredictable variation given the available features. Additional informative features might reduce that uncertainty; merely increasing complexity cannot.

## 5.9 The bias–variance decomposition

We now have three sources of **expected squared prediction error at a fixed feature profile**:

1. **Squared bias:** systematic deviation from the true conditional mean.
2. **Variance:** variability of fitted predictions across training samples.
3. **Irreducible noise:** variation in the new outcome beyond the feature information.

$$
E[(Y-\hat f(x))^2]
=
(E[\hat f(x)]-f(x))^2
+
\mathrm{Var}(\hat f(x))
+
\sigma^2(x)
$$

This assumes the new outcome noise is conditionally mean-zero and independent of the training sample given $x$.

### Numerical derivation

For true expected outcome 10 and three equally likely fitted predictions 6, 8 and 10:

**Step 1: Average prediction**

$$
E[\hat f(x)]=\frac{6+8+10}{3}=8
$$

**Step 2: Squared bias**

$$
(8-10)^2=4
$$

**Step 3: Variance**

$$
\frac{(6-8)^2+(8-8)^2+(10-8)^2}{3}=\frac83\approx2.67
$$

**Step 4: Add noise variance**, assumed 3:

$$
E[(Y-\hat f(x))^2]=4+\frac83+3=\frac{29}{3}\approx9.67
$$

<img src="assets/lesson05_error_decomposition.svg" width="700" alt="Stacked bar totaling 9.67 expected squared error: 4 squared bias, 2.67 estimator variance and 3 noise.">

**Important:** In a real problem, $f(x)$ is unknown, so these terms are not directly observable. We use validation diagnostics and learning curves to infer likely failure modes.

## 5.10 The bias–variance trade-off

Increasing model complexity often reduces bias but increases variance.

<img src="assets/lesson05_tradeoff.svg" width="700" alt="Classical illustration: squared bias falls with complexity, variance rises, and their sum with noise is U-shaped.">

At low complexity, a model may systematically miss relationships. At very high complexity, it may learn sample-specific noise. The best complexity balances the two to minimize expected future error.

This classical U-shape is a *teaching framework*, not a universal law. Some modern overparameterized systems exhibit **double descent**.

### Worked thought experiment

If squared bias falls from 8 to 3 while variance rises from 1 to 4 (same noise), total reducible error improves from 9 to 7. But if variance then increases to 10 without further bias reduction, total reducible error worsens to 13.

**Check yourself:** Is the most flexible model automatically best? No; evaluate on a representative held-out population.

## 5.11 Diagnosing high bias and high variance

A practical Andrew Ng-style workflow compares training error, validation error and an estimate of achievable performance.

Suppose the achievable classification error is about 1%. Consider:

| Scenario | Train | Validation | Interpretation |
|---|---:|---:|---|
| A | 15% | 16% | Large avoidable bias |
| B | 2% | 16% | Large generalization gap |
| C | 15% | 30% | Both gaps large |
| D | 2% | 3% | Relatively small gaps |

<img src="assets/lesson05_diagnosis.svg" width="700" alt="Four scenarios comparing baseline, train and validation errors to identify avoidable bias and generalization gaps.">

Two useful **diagnostic gaps** are:

$$
\text{Avoidable bias gap}=J_{\mathrm{train}}-J_{\mathrm{baseline}}
$$

$$
\text{Generalization gap}=J_{\mathrm{val}}-J_{\mathrm{train}}
$$

A human-level baseline can be useful in some tasks, but must be comparable and credible. These gaps are *not identical* to the formal bias and variance terms in Section 5.9.

**Scenario B:** Training error 2% and validation 16% suggests severe overfitting or distribution mismatch. Investigate leakage and validation design before just regularizing harder.

## 5.12 Learning curves: should we collect more data?

A learning curve plots training and validation performance as training size increases.

<img src="assets/lesson05_learning_curves.svg" width="700" alt="Two learning-curve panels: high bias converges at high error; high variance shows a substantial train-validation gap that shrinks with sample size.">

**High bias:** Training and validation error converge at a relatively high level. More data alone is unlikely to fix the underlying limitation.

**High variance:** Training error is low while validation error is much higher. More representative data can help the model become less sensitive to individual observations.

**Why can training error rise as we add data?** A model may memorize a tiny training sample. With many more varied observations, perfect memorization becomes harder—even as its generalization improves.

Don't interpret curves without checking whether the new data is representative, labels are correct, and training and validation distributions match.

## 5.13 A systematic model-improvement framework

<img src="assets/lesson05_improvement_tree.svg" width="700" alt="Diagnostic flowchart: poor validation performance branches toward high bias or high variance, each with targeted remedies.">

| Proposed change | Often useful for |
|---|---|
| More representative data | High variance |
| More informative features | Missing signal or high bias |
| Greater model flexibility | High bias |
| Simpler model | High variance |
| Stronger regularization | High variance |
| Weaker regularization | High bias |
| Better optimization | Optimization failure |

This is not a rigid prescription. First audit leakage, data quality, selection bias, distribution shift and whether the metric reflects the real decision.

## 5.14 Cross-validation

A single validation dataset can be unusually easy or difficult. **K-fold cross-validation** repeatedly trains and evaluates across multiple splits.

<img src="assets/lesson05_kfold.svg" width="700" alt="Five-fold cross-validation: in each run, one partition is held out and four are used for model training.">

In five-fold CV, each observation is used for validation once and training four times.

For fold scores of 0.78, 0.81, 0.79, 0.82 and 0.80:

$$
\overline S=\frac1K\sum_{k=1}^{K}S_k
=\frac{0.78+0.81+0.79+0.82+0.80}{5}=0.80
$$

Here $K=5$ and $S_k$ is the evaluation score for fold $k$.

| Method | Use case |
|---|---|
| Random K-fold | Roughly independent observations |
| Stratified K-fold | Preserve class proportions |
| Group K-fold | Related rows must stay together |
| Time-series split | Simulate prediction into the future |
| Nested CV | Assess an entire hyperparameter-selection procedure |

Cross-validation costs more computation because several models must be trained. For huge Lyft datasets, a well-designed temporal holdout may be preferable to ordinary shuffled CV.

## 5.15 Product DS: choose the right data split

Suppose we predict whether newly activated riders will habituate using January–December records.

<img src="assets/lesson05_temporal_split.svg" width="700" alt="Random mixing across months compared with chronological train January-August, validate September-October and test November-December.">

**Random split** mixes observations across periods. That can be appropriate for independent observations drawn from a stable distribution, but may overstate future performance when behavior or policies drift.

**Chronological split** uses earlier periods to train and later periods to evaluate. It more closely mimics deploying next month.

**Rolling or expanding-window evaluation** repeats this exercise at several historical cutoffs, always training on information known at that time.

For a 90-day retention label, ensure labels have fully matured by each simulated training date. Prevent overlapping or future outcome windows from introducing leakage.

## 5.16 Data leakage

Data leakage occurs when a model uses information that would not legitimately be available when making its production prediction.

<img src="assets/lesson05_leakage.svg" width="700" alt="Timeline showing valid signup features before decision time and invalid future outcomes after signup.">

Suppose we predict seven-day activation at signup.

| Candidate feature | Valid at prediction time? |
|---|---|
| Signup region | Yes |
| Acquisition channel | Yes |
| Device type | Yes |
| Payment status at prediction time | Yes |
| Next seven days' price checks | **No** |
| First completed ride date | **No** |
| Seven-day coupon redemption | **No** |

Other common leakage types:

- **Preprocessing leakage:** Fit a scaler or imputer on data that includes validation/test rows.
- **Group leakage:** Highly related observations from the same rider appear on both sides of a split when the goal is generalization to unseen riders.
- **Temporal leakage:** Features contain later-period information.
- **Target leakage:** Predictors encode the target itself or a near-perfect future proxy.

The most useful question is: **Would this feature have been known at the exact time of the production prediction?**

## 5.17 Data distribution mismatch

A model can fail even without classical overfitting.

Imagine training an airport trip model on US riders and deploying in Canada. User feature distributions, ride behavior and policy conditions might differ.

<img src="assets/lesson05_distribution_shift.svg" width="700" alt="Illustrative source and target populations with shifted ride frequency distributions.">

| Type | What changes? | Product example |
|---|---|---|
| Covariate shift | $P(X)$ | Different rider feature distribution, with stable $P(Y\mid X)$ |
| Label shift | $P(Y)$ | Different outcome prevalence, under stable $P(X\mid Y)$ |
| Concept shift | $P(Y\mid X)$ | Different activation behavior among otherwise similar riders |

$P(Y\mid X)$ means the conditional distribution of the outcome given the features.

### Train-development (train-dev) dataset

When source and target distributions differ, Andrew Ng recommends another diagnostic holdout:

| Sample | Distribution | Illustrative error |
|---|---|---:|
| Training | Source | 2% |
| Train-dev | Source | 3% |
| Validation | Target | 15% |
| Test | Target | Untouched |

Train-dev is **unseen source-distribution data**. The 1 pp train-to-train-dev gap is small; the 12 pp train-dev-to-target-validation gap is large, suggesting distribution mismatch.

<img src="assets/lesson05_train_dev.svg" width="700" alt="Training and train-dev samples from source population compared with validation and test samples from target population.">

The purpose is to determine whether the principal difficulty is ordinary generalization or transfer across populations.

## 5.18 Error analysis: choosing what to improve

Suppose a Lyft activation classifier has false negatives: riders who actually activated but received a low predicted score. Manually examine a sample of 100 mistakes and assign categories.

| Illustrative error slice | Count |
|---|---:|
| New acquisition channel | 32 |
| Unusual travel behavior | 24 |
| Missing payment information | 18 |
| Regional differences | 14 |
| Other | 12 |

<img src="assets/lesson05_error_analysis.svg" width="700" alt="Bar chart showing illustrative false-negative error categories and counts.">

This suggests which sources of error are frequent enough to investigate first.

If categories are mutually exclusive, fixing every case in one category could address at most its fraction **of the reviewed errors**; it does not automatically yield the same reduction in overall model error or business loss.

Product DS should prioritize by prevalence, severity, feasibility, and incremental business impact.

## 5.19 Hands-on Python: observe overfitting

Generate synthetic nonlinear data, add noise and train polynomial regressions with different degrees.

~~~python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(42)

# 1. Synthetic nonlinear data
X = rng.uniform(0, 1, size=(100, 1))

def true_function(x):
    return np.sin(2 * np.pi * x)

y = true_function(X[:, 0])
y += rng.normal(0, 0.25, size=100)

# 2. Training and validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Fit increasingly complex models
degrees = range(1, 16)
train_errors, val_errors = [], []

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_errors.append(mean_squared_error(y_train, train_pred))
    val_errors.append(mean_squared_error(y_val, val_pred))

# 4. Plot model-selection diagnostic
plt.plot(degrees, train_errors, label="Training")
plt.plot(degrees, val_errors, label="Validation")
plt.xlabel("Polynomial degree")
plt.ylabel("Mean squared error")
plt.legend()
plt.show()
~~~

**Challenges:** Increase sample size to 1,000; increase noise standard deviation from 0.25 to 0.5; repeat with different seeds; replace the single validation split with five-fold CV.

**Expectations:** Training error often declines with complexity. Validation error may start rising once the model begins fitting noise. Exact curves depend on the sample and numerical conditioning.

## 5.20 Things to memorize

| Concept | Meaning |
|---|---|
| Generalization | Performance on unseen, relevant data |
| Bias | $E[\hat f(x)]-f(x)$ |
| Variance | $E[(\hat f(x)-E[\hat f(x)])^2]$ |
| Bias–variance decomposition | Expected squared error = bias² + variance + noise |
| Generalization gap | $J_{\mathrm{val}}-J_{\mathrm{train}}$ |
| Training | Learn parameters |
| Validation | Select/tune models |
| Test | Final held-out evaluation |
| Data leakage | Inappropriate information at training/evaluation time |

**Remember:** High bias often suggests underfitting; a large train-validation gap often suggests high variance or mismatch. **Diagnose before changing algorithms.**

## 5.21 Interview preparation

Original interview-style questions, not attributed to a particular company.

1. **Bias versus variance?** Bias is systematic prediction deviation; variance is variation across fitted models on different samples.
2. **Why can more data reduce variance?** The fitted model depends less on individual observations when representative data increases.
3. **Train error 2%, validation 20%: what next?** Investigate overfitting, leakage and distribution mismatch; consider regularization or more data if high variance is the issue.
4. **Why not tune on test data?** Repeated selection makes reported test performance optimistic.
5. **Repeated rider rows: how to validate?** Match production with chronological or appropriate group-aware splits, correct feature timestamps and mature labels.
6. **Can bias and variance both be high?** Yes; a model can miss true signal yet fit noisy idiosyncrasies.
7. **Why might good AUC not deliver incremental bookings?** Ranking quality does not equal causal impact or net policy value.
8. **More data or better features?** Inspect learning curves, generalization gaps and error slices first.

## 5.22 Knowledge checkpoint

Try answering before looking at the explanations.

**1.** A model has 1% training error and 25% validation error on comparable data. What likely needs investigation?  
**Answer:** Severe overfitting or high variance, alongside leakage and distribution issues.

**2.** True mean is 10 and model predictions across equally likely training samples are 6, 8 and 10. What's squared bias?  
**Answer:** Average is 8, bias is −2, squared bias is 4.

**3.** Both training and validation error are high and close to one another, while achievable error is much lower. What might help?  
**Answer:** More expressive features/model or better optimization, rather than data volume alone.

**4.** Predicting seven-day activation at signup: can next seven days' rides be a feature?  
**Answer:** No. That is future information and target leakage.

**5.** In five-fold CV, how often is each observation in validation?  
**Answer:** Once.

**6.** Training 2%, train-dev 3%, target validation 18%: what might be going wrong?  
**Answer:** Target/source distribution mismatch.

**7.** Squared bias 4, variance 3, noise 2: expected squared error?  
**Answer:** 9.

**8.** Which dataset chooses a tree's maximum depth?  
**Answer:** Validation, not the untouched final test set.

---

## Next — Lesson 6: Regularization

Lesson 4 taught us to minimize training loss. Lesson 5 showed that doing so aggressively can hurt generalization.

So what if we **deliberately penalize complexity**?

$$
J(\theta)=\text{Prediction error}+\lambda\cdot\text{Complexity penalty}
$$

<img src="assets/lesson05_next_regularization.svg" width="700" alt="Flexible overfit curve compared with a smoother regularized curve through the same observations.">

In [Lesson 6](Lesson06_Regularization.md), we'll study Ridge and Lasso regression, explain why L1 can produce sparse coefficients, and show how regularization trades a little training fit for potentially better future predictions.

*This is a standalone, non-interactive Markdown adaptation of the complete 22-section lesson developed in chat. The interactive sliders, charts and quizzes are preserved as static explanations, plots, numerical examples and written checks.*
