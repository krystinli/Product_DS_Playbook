# Lesson 6 — Regularization, Ridge & Lasso Regression

**Machine Learning 101 · 35–45 minutes + Python lab**

## Study progress checklist

Check off each section as you finish it. Click any section title to jump directly to it. To save your progress, edit this Markdown file and commit the checkbox changes (`[ ]` → `[x]`).

- [ ] [6.1 Why large coefficients can be dangerous](#61-why-large-coefficients-can-be-dangerous)
- [ ] [6.2 What is regularization?](#62-what-is-regularization)
- [ ] [6.3 How regularization prevents overfitting](#63-how-regularization-prevents-overfitting)
- [ ] [6.4 What is L2 regularization?](#64-what-is-l2-regularization)
- [ ] [6.5 The Ridge cost function](#65-the-ridge-cost-function)
- [ ] [6.6 Worked example: choosing between models](#66-worked-example-choosing-between-models)
- [ ] [6.7 Derive Ridge gradient descent](#67-derive-ridge-gradient-descent)
- [ ] [6.8 Worked gradient update](#68-worked-gradient-update)
- [ ] [6.9 Ridge closed-form solution](#69-ridge-closed-form-solution)
- [ ] [6.10 Ridge and multicollinearity](#610-ridge-and-multicollinearity)
- [ ] [6.11 What is L1 regularization?](#611-what-is-l1-regularization)
- [ ] [6.12 The Lasso objective](#612-the-lasso-objective)
- [ ] [6.13 Why Lasso produces exact zeros](#613-why-lasso-produces-exact-zeros)
- [ ] [6.14 Geometric intuition](#614-geometric-intuition)
- [ ] [6.15 Regularization paths](#615-regularization-paths)
- [ ] [6.16 Feature scaling](#616-feature-scaling)
- [ ] [6.17 Choosing lambda](#617-choosing-lambda)
- [ ] [6.18 Regularized logistic regression](#618-regularized-logistic-regression)
- [ ] [6.19 Elastic Net](#619-elastic-net)
- [ ] [6.20 Bayesian interpretation](#620-bayesian-interpretation)
- [ ] [6.21 Lyft resurrection coupon targeting](#621-lyft-resurrection-coupon-targeting)
- [ ] [6.22 Feature selection versus shrinkage](#622-feature-selection-versus-shrinkage)
- [ ] [6.23 Ridge vs Lasso vs Elastic Net](#623-ridge-vs-lasso-vs-elastic-net)
- [ ] [6.24 Build and compare models](#624-build-and-compare-models)
- [ ] [6.25 Scikit-learn parameter conventions](#625-scikit-learn-parameter-conventions)
- [ ] [6.26 Common misconceptions](#626-common-misconceptions)
- [ ] [6.27 Things to memorize](#627-things-to-memorize)
- [ ] [6.28 Interview practice](#628-interview-practice)
- [ ] [6.29 Knowledge checkpoint](#629-knowledge-checkpoint)

---

[Previous: Model Validation](Lesson05_Model_Validation.md) | [Next: Trees and Random Forests](Lesson07_Trees_and_Random_Forests.md)

In Lesson 4, we learned how models minimize loss. In Lesson 5, we discovered that the lowest training error does not necessarily imply the best generalization. Today we connect these ideas: what if we deliberately discourage excessive complexity during training?

<img src="assets/first_principles_06.svg" width="700" alt="Regularization intuition">

## 6.1 Why large coefficients can be dangerous

Imagine predicting monthly Lyft rides from historical rides and price checks, measured on comparable scales.

$$
\hat y=w_1x_1+w_2x_2+b
$$

Compare model A, $2x_1+3x_2$, with model B, $50x_1-45x_2$. Both predict five rides when both inputs equal one.

| Second feature (first fixed at 1) | Model A | Model B |
|---:|---:|---:|
| 0.9 | 4.7 | 9.5 |
| 1.0 | 5.0 | 5.0 |
| 1.1 | 5.3 | 0.5 |

Model B is sensitive to small changes. Large offsetting weights can arise from correlated features or noise. Large weights are not inherently wrong: units and the true relationship matter.

## 6.2 What is regularization?

Regularization introduces constraints or penalties during training to improve generalization.

$$
J_{\mathrm{reg}}=J_{\mathrm{data}}+\lambda R(\mathbf w)
$$

| Symbol | Meaning |
|---|---|
| $J_{\mathrm{data}}$ | Prediction loss |
| $\mathbf w$ | Vector of feature coefficients |
| $R(\mathbf w)$ | Penalty function |
| $\lambda$ | Nonnegative hyperparameter controlling penalty strength |

At zero penalty we recover the original objective. Increasing the penalty makes large weights less attractive. The optimizer may accept worse training predictions for more stable unseen predictions.

## 6.3 How regularization prevents overfitting

A polynomial model can capture complex relationships:

$$
\hat y=b+w_1x+w_2x^2+\cdots+w_9x^9
$$

Higher-order terms may chase noise. Shrinking their weights can suppress unnecessary fluctuations without removing the entire feature architecture.

<img src="assets/lesson06_complexity.svg" width="700" alt="Schematic weak, moderate and excessive regularization">

| Strength | Bias | Variance |
|---|---|---|
| Too little | Often low | Often high |
| Appropriate | Balanced | Balanced |
| Too much | Often high | Often low |

# Part I — Ridge regression (L2)

## 6.4 What is L2 regularization?

Ridge penalizes the sum of squared coefficients.

$$
R(\mathbf w)=\sum_{j=1}^{n}w_j^2
$$

Here $j$ indexes the features and $n$ is the feature count. For weights (2, −3, 4), the penalty is $4+9+16=29$. Doubling a weight quadruples its squared penalty.

<img src="assets/lesson06_penalties.svg" width="700" alt="L1 absolute-value and L2 squared penalty curves">

## 6.5 The Ridge cost function

Using the scaling convention common in Andrew Ng's introductory material:

$$
J(\mathbf w,b)=\frac{1}{2m}\left[\sum_{i=1}^{m}(\hat y^{(i)}-y^{(i)})^2+\lambda\sum_{j=1}^{n}w_j^2\right]
$$

The first sum runs over $m$ observations; the second runs over $n$ coefficients. The intercept is usually unpenalized: we want to control feature sensitivity, not force the baseline prediction toward zero.

## 6.6 Worked example: choosing between models

| Component | Model A | Model B |
|---|---:|---:|
| Training RSS | 100 | 90 |
| L2 penalty | 13 | 4525 |

Drop the common positive scaling factor for comparison:

$$
Q=\mathrm{RSS}+\lambda\sum_j w_j^2
$$

At $\lambda=0.01$, A scores 100.13 and B scores 135.25. A wins despite worse training fit. At zero, B wins. The crossover occurs at $10/4512$, approximately 0.00222. Actual Ridge searches all possible weights, not merely these candidates.

## 6.7 Derive Ridge gradient descent

Recall the update rule with learning rate $\alpha$:

$$
w_j\leftarrow w_j-\alpha\frac{\partial J}{\partial w_j}
$$

Separate the data loss and penalty:

$$
J=J_{\mathrm{data}}+\frac{\lambda}{2m}\sum_{k=1}^{n}w_k^2
$$

The derivative of a square is twice its argument. All other weights are constants when differentiating with respect to $w_j$.

$$
\frac{\partial J}{\partial w_j}=\frac1m\sum_{i=1}^{m}(\hat y^{(i)}-y^{(i)})x_j^{(i)}+\frac{\lambda}{m}w_j
$$

Substitute into the update and rearrange:

$$
w_j\leftarrow\left(1-\frac{\alpha\lambda}{m}\right)w_j-\alpha\frac{\partial J_{\mathrm{data}}}{\partial w_j}
$$

The data gradient improves fit; the penalty gradient pulls toward zero. With a suitable learning rate this is weight shrinkage (weight decay in this gradient-descent setting). The intercept update is unchanged.

## 6.8 Worked gradient update

Suppose $w=5$, data gradient −1, learning rate 0.1 and ten observations.

| Lambda | Penalty gradient | Combined gradient | New weight |
|---:|---:|---:|---:|
| 0 | 0 | −1 | 5.1 |
| 2 | 1 | 0 | 5.0 |
| 4 | 2 | 1 | 4.9 |
| 9 | 4.5 | 3.5 | 4.65 |

Regularization does not guarantee that every weight shrinks at every step. The two gradients compete.

## 6.9 Ridge closed-form solution

Assume centered features and target, handling the intercept separately. Let $X$ be the observation-by-feature matrix, $\mathbf y$ the outcomes, and $I$ the feature-sized identity matrix.

$$
Q(\mathbf w)=\frac12\|\mathbf y-X\mathbf w\|_2^2+\frac{\lambda}{2}\|\mathbf w\|_2^2
$$

Differentiate:

$$
\nabla Q=X^\top(X\mathbf w-\mathbf y)+\lambda\mathbf w
$$

Set the gradient to zero and rearrange:

$$
(X^\top X+\lambda I)\mathbf w=X^\top\mathbf y
$$

Therefore:

$$
\hat{\mathbf w}_{\mathrm{ridge}}=(X^\top X+\lambda I)^{-1}X^\top\mathbf y
$$

Compare with OLS, $(X^\top X)^{-1}X^\top\mathbf y$. Ridge adds a positive value to the diagonal. For positive lambda the matrix is positive definite, even if the original matrix is singular.

<img src="assets/lesson06_matrix.svg" width="700" alt="Adding lambda to the diagonal of a singular matrix">

In implementation solve the linear system rather than explicitly inverting the matrix.

## 6.10 Ridge and multicollinearity

At Capital One, outstanding balance, revolving balance, utilization and average recent balance may measure similar financial behavior. OLS can assign large opposing coefficients to correlated features. Ridge often shares predictive weight more smoothly and reduces sampling variability. It does not establish causal importance.

# Part II — Lasso regression (L1)

## 6.11 What is L1 regularization?

Lasso means Least Absolute Shrinkage and Selection Operator.

$$
R(\mathbf w)=\sum_{j=1}^{n}|w_j|
$$

For (2, −3, 4), the penalty is 9, versus 29 for the unscaled L2 penalty. The important distinction is the sharp corner at zero in the L1 curve.

<img src="assets/lesson06_penalties.svg" width="700" alt="Compare the sharp L1 corner with the smooth L2 curve">

## 6.12 The Lasso objective

$$
J=\frac1{2m}\sum_{i=1}^{m}(\hat y^{(i)}-y^{(i)})^2+\lambda\sum_{j=1}^{n}|w_j|
$$

This scaling convention differs from the Ridge convention above; numerical lambda values are not directly comparable.

For positive weights the derivative of the absolute value is +1; for negative weights it is −1. At zero the ordinary derivative is undefined, but the subgradient is the interval [−1, 1]. Unlike L2, the L1 penalty gradient does not fade as a nonzero weight approaches zero.

## 6.13 Why Lasso produces exact zeros

Consider a simplified single-coefficient loss with unregularized optimum $a$:

$$
J_{\mathrm{data}}(w)=\frac12(w-a)^2
$$

**Ridge:** add $\lambda w^2/2$. Differentiating gives $w-a+\lambda w=0$, so

$$
w_{\mathrm{ridge}}=\frac{a}{1+\lambda}
$$

**Lasso:** add $\lambda|w|$. For positive $w$, the derivative is $w-a+\lambda$; for negative $w$, it is $w-a-\lambda$. At zero the subgradient condition holds when $|a|\leq\lambda$.

$$
w_{\mathrm{lasso}}=\begin{cases}a-\lambda,&a>\lambda\\0,&|a|\leq\lambda\\a+\lambda,&a<-\lambda\end{cases}
$$

This is soft thresholding. With $a=3$:

| Lambda | Ridge | Lasso |
|---:|---:|---:|
| 0 | 3 | 3 |
| 1 | 1.5 | 2 |
| 2 | 1 | 1 |
| 3 | 0.75 | 0 |
| 4 | 0.6 | 0 |

<img src="assets/lesson06_paths.svg" width="700" alt="Exact Ridge and Lasso coefficient paths for an orthogonal design">

These are exact for the simplified objective; correlated multivariate designs are more complicated.

## 6.14 Geometric intuition

Equivalent constrained formulations for suitable penalty and budget choices:

$$
\min_{\mathbf w}J_{\mathrm{data}}(\mathbf w)\quad\text{subject to}\quad w_1^2+w_2^2\leq t
$$

$$
\min_{\mathbf w}J_{\mathrm{data}}(\mathbf w)\quad\text{subject to}\quad |w_1|+|w_2|\leq t
$$

The lowest loss contour touching the allowed region gives the constrained optimum. Ridge has a smooth circular boundary; Lasso has a diamond with corners on the axes, where a coefficient is exactly zero.

<img src="assets/lesson06_geometry.svg" width="700" alt="Circular Ridge constraint and diamond Lasso constraint with loss contours">

## 6.15 Regularization paths

A regularization path plots each weight against penalty strength. For an orthogonal normalized design, each coefficient follows the formulas in 6.13 independently.

<img src="assets/lesson06_paths.svg" width="700" alt="Ridge shrinks continuously while Lasso reaches zero">

For correlated real-world predictors, paths may be non-monotonic and may change signs.

# Part III — Applying regularization correctly

## 6.16 Feature scaling

Suppose annual income is $80,000 and credit utilization is 0.5. The prediction $0.0001x_1+2x_2$ has contributions 8 and 1. Changing income units to thousands of dollars changes its weight to 0.1 without changing predictions. Yet the penalty changes.

Standardize continuous features:

$$
z_j=\frac{x_j-\mu_j}{s_j}
$$

Here the mean and standard deviation come from training data. With income mean $60,000 and standard deviation $20,000, income of $80,000 becomes one standard deviation above average. Fit scaling inside training folds to avoid leakage.

## 6.17 Choosing lambda

Train candidates over a logarithmic grid such as $10^{-4},10^{-3},10^{-2},10^{-1},1,10,100$. Select using representative validation data, not training error or the final test set.

<img src="assets/lesson06_validation.svg" width="700" alt="Illustrative training and validation error against penalty strength">

| Lambda | Training MSE | Validation MSE |
|---:|---:|---:|
| 0 | 1.2 | 4.8 |
| 0.001 | 1.3 | 4.3 |
| 0.01 | 1.6 | 3.5 |
| 0.1 | 2.1 | 2.9 |
| 1 | 3.2 | 3.6 |
| 10 | 5.1 | 5.5 |
| 100 | 7.2 | 7.4 |

In this illustrative example choose 0.1. Excessive regularization can cause underfitting.

## 6.18 Regularized logistic regression

Recall the sigmoid:

$$
p^{(i)}=\frac{1}{1+e^{-(\mathbf w^\top\mathbf x^{(i)}+b)}}
$$

Add the L2 penalty to binary cross-entropy:

$$
J=-\frac1m\sum_{i=1}^{m}[y^{(i)}\ln p^{(i)}+(1-y^{(i)})\ln(1-p^{(i)})]+\frac{\lambda}{2m}\sum_j w_j^2
$$

The prediction function is unchanged. The gradient becomes

$$
\frac{\partial J}{\partial w_j}=\frac1m\sum_i(p^{(i)}-y^{(i)})x_j^{(i)}+\frac{\lambda}{m}w_j
$$

With nonlinear features, regularization can suppress higher-order terms and simplify the classification boundary. With complete separation, unregularized logistic maximum likelihood may have no finite solution. Positive L2 regularization on separating coefficients generally gives finite estimates when both classes are present.

## 6.19 Elastic Net

$$
J=J_{\mathrm{data}}+\lambda\left[\rho\sum_j|w_j|+\frac{1-\rho}{2}\sum_jw_j^2\right]
$$

Lambda controls total strength; rho controls the mixture. Rho zero is pure L2; rho one is pure L1. Intermediate values can combine sparse selection with stability for correlated feature groups.

## 6.20 Bayesian interpretation

Bayes' theorem says the posterior is proportional to likelihood times prior. For continuous coefficients, use densities:

$$
p(\mathbf w\mid D)\propto p(D\mid\mathbf w)p(\mathbf w)
$$

Taking negative logarithms gives negative log likelihood plus negative log prior, up to a constant.

<img src="assets/lesson06_priors.svg" width="700" alt="Gaussian and Laplace prior densities">

With Gaussian regression errors and independent Gaussian priors, MAP estimation corresponds to Ridge. Independent Laplace priors produce Lasso-type MAP estimates. A continuous Laplace posterior does not assign positive probability mass to exactly zero, even though its MAP can be zero.

# Part IV — Product DS applications

## 6.21 Lyft resurrection coupon targeting

Predict seven-day return using 200 features from ride history, price checks, coupon usage, airport behavior and region.

| Model | Train AUC | Validation AUC | Nonzero features |
|---|---:|---:|---:|
| Unregularized | 0.89 | 0.73 | 200 |
| Ridge | 0.84 | 0.79 | 200 |
| Lasso | 0.82 | 0.78 | 38 |
| Elastic Net | 0.83 | 0.80 | 76 |

These are synthetic results. Elastic Net has the highest validation AUC, Lasso the fewest features. Consider calibration, feature availability, serving costs and the downstream decision before choosing.

A return propensity model does not estimate incremental coupon impact. Regularization cannot resolve causal confounding. For coupon allocation, we ultimately care about incremental rides, bookings and efficiency; Lesson 10 covers uplift.

## 6.22 Feature selection versus shrinkage

For a real-time coupon upgrade model, a sparse model might reduce feature computation, latency and monitoring requirements. This requires actually removing unused feature computations from the production pipeline. A zero coefficient may mean redundancy rather than absence of information.

## 6.23 Ridge vs Lasso vs Elastic Net

| Property | Ridge | Lasso | Elastic Net |
|---|---|---|---|
| Penalty | L2 | L1 | Both |
| Exact zeros | Generally no | Yes | Yes with L1 component |
| Feature selection | No | Yes | Yes |
| Correlated predictors | Often stable | Selection may be unstable | Often more stable |
| Closed form (linear regression) | Yes | Generally no | Generally no |
| Typical strength | Stable prediction | Sparsity | Both |

Start with Ridge when many correlated features contain signal, Lasso when sparse signal is plausible, and Elastic Net when both sparsity and correlation matter. Validate these hypotheses.

# Part V — Python lab

## 6.24 Build and compare models

Generate 500 observations with 100 features, only eight informative. Use a held-out test set and fit preprocessing inside each CV fold.

~~~python
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

X, y, true_coef = make_regression(
    n_samples=500, n_features=100, n_informative=8,
    noise=20, coef=True, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
models = {
    "OLS": LinearRegression(),
    "Ridge": Ridge(alpha=10),
    "Lasso": Lasso(alpha=1, max_iter=10000),
    "Elastic Net": ElasticNet(alpha=1, l1_ratio=0.5, max_iter=10000)
}
results = []
for name, estimator in models.items():
    pipeline = make_pipeline(StandardScaler(), estimator)
    scores = cross_val_score(pipeline, X_train, y_train, cv=5,
                             scoring="neg_mean_squared_error")
    pipeline.fit(X_train, y_train)
    results.append({
        "model": name,
        "cv_rmse": np.sqrt(-scores.mean()),
        "nonzero_features": np.sum(np.abs(pipeline[-1].coef_) > 1e-8)
    })
print(pd.DataFrame(results).sort_values("cv_rmse"))

search = GridSearchCV(
    make_pipeline(StandardScaler(), Ridge()),
    {"ridge__alpha": np.logspace(-3, 3, 25)},
    cv=5, scoring="neg_mean_squared_error"
)
search.fit(X_train, y_train)
print(search.best_params_, np.sqrt(-search.best_score_))
# Evaluate only after fixing the modeling choices.
print("Test RMSE:", np.sqrt(mean_squared_error(y_test, search.predict(X_test))))
~~~

Negative MSE is scikit-learn's higher-is-better scoring convention. Reverse its sign before taking the square root. The example tunes Ridge specifically; to select across model families, tune each within CV before evaluating the final winner.

Plot the Lasso path:

~~~python
import matplotlib.pyplot as plt
alphas = np.logspace(-3, 2, 100)
coef_path = []
for alpha in alphas:
    model = make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=10000))
    model.fit(X_train, y_train)
    coef_path.append(model[-1].coef_)
plt.plot(alphas, np.array(coef_path))
plt.xscale("log")
plt.xlabel("Regularization strength")
plt.ylabel("Standardized coefficients")
plt.title("Lasso regularization path")
plt.show()
~~~

**Challenges:** reduce observations to 150; increase noise features; introduce correlated predictors and compare coefficient stability across seeds; compare selected features against the true informative features; deliberately rescale some features and repeat without standardization.

## 6.25 Scikit-learn parameter conventions

Ridge minimizes $\|\mathbf y-X\mathbf w\|_2^2+\alpha\|\mathbf w\|_2^2$. Lasso minimizes $\|\mathbf y-X\mathbf w\|_2^2/(2m)+\alpha\|\mathbf w\|_1$. Larger alpha means stronger regularization in both, but the scales differ. LogisticRegression uses C: larger C means weaker regularization. Do not confuse library alpha with the learning rate used earlier.

## 6.26 Common misconceptions

- Regularization does not always improve validation performance.
- Lasso-selected features are not necessarily causal.
- Ridge does not fix omitted variable bias.
- Zero coefficients do not prove absence of information.
- Ridge estimates are generally biased.
- Regularization does not replace validation.
- Lasso does not guarantee correct feature selection.

# Part VI — Memorization and interview preparation

## 6.27 Things to memorize

| Concept | Essential takeaway |
|---|---|
| Regularization | Data loss plus penalty |
| Ridge | Sum of squared weights; stabilizes estimates |
| Lasso | Sum of absolute weights; exact zeros possible |
| Ridge solution | Add lambda times identity to the normal equations |
| Soft thresholding | Subtract lambda from absolute weight, floor at zero, restore sign |
| Geometry | L2 circle; L1 diamond |
| Bias–variance | Introduce bias to potentially reduce variance |
| Scaling | Standardize using training statistics |
| Tuning | Select on validation, not test |

## 6.28 Interview practice

Original interview-style questions; expand the answers after trying yourself.

<details><summary>1. Why does regularization reduce overfitting?</summary>

It restricts effective flexibility, reducing sensitivity to training noise.

</details>
<details><summary>2. Why does Ridge introduce bias but reduce variance?</summary>

Shrinkage changes the expected estimator but can reduce sampling variability enough to improve prediction.

</details>
<details><summary>3. Why does Lasso produce exact zeros?</summary>

The subgradient at zero covers an interval, allowing zero to be optimal for a range of data gradients.

</details>
<details><summary>4. What happens to Ridge as lambda tends to infinity?</summary>

Penalized weights approach zero; an unpenalized intercept remains.

</details>
<details><summary>5. Why standardize?</summary>

Feature units affect coefficient magnitude and hence the penalty.

</details>
<details><summary>6. What if two features are nearly identical?</summary>

OLS can be unstable; Ridge often shares weights; Lasso may select one inconsistently.

</details>
<details><summary>7. How is Lasso optimized?</summary>

Coordinate descent, proximal gradient or subgradient methods handle its nondifferentiability.

</details>
<details><summary>8. How would you tune a rider activation model?</summary>

Use representative temporal validation, fold-specific preprocessing, calibration and business metrics, then an untouched test period.

</details>
<details><summary>9. Does regularization solve endogeneity?</summary>

No. It does not establish exogeneity or remove confounding.

</details>
<details><summary>10. When choose Elastic Net?</summary>

When sparse selection is useful but correlated features make pure Lasso unstable.

</details>

## 6.29 Knowledge checkpoint

| Question | Answer (cover this column while practicing) |
|---|---|
| L2 penalty for (2, −3, 4)? | 29 |
| Lambda zero? | Original objective |
| Why can biased Ridge predict better? | Variance reduction can outweigh squared bias |
| Lasso with a=3, lambda=4? | Zero |
| Sparse feature selection? | Lasso |
| Why standardize? | Comparable penalties across units |
| Both errors rise sharply with lambda? | Possible underfitting |
| Many useful correlated features? | Start with Ridge |
| Does propensity imply incremental coupon impact? | No |
| Increasing logistic C? | Weaker regularization |

## Next: Lesson 7 — Decision Trees & Random Forests

So far we learned weighted mathematical functions, optimization, validation and regularization. Next we learn models that partition data through feature-based decisions. Entropy, information gain, Gini impurity, pruning, bagging, bootstrap sampling and out-of-bag evaluation will reconnect us to the bias–variance trade-off.

[Continue to Lesson 7](Lesson07_Trees_and_Random_Forests.md)

*Independent teaching notes inspired by Andrew Ng's regularization framework, extended with matrix derivations, soft thresholding, Bayesian interpretation and Product DS applications. Business numbers and schematic figures are illustrative. Python lab is instructional, not a verified production pipeline.*
