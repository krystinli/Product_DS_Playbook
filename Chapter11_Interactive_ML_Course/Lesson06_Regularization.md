# Lesson 06 — Regularization, Bias–Variance Trade-off & Learning Curves

> **Level:** Experienced Product/Decision DS · **Study:** 35–50 minutes + lab  
> **Prerequisite:** [Lesson 05: Model validation](Lesson05_Model_Validation.md)

## Start here — Why deliberately accepting training error can help

<img src="assets/first_principles_06.svg" width="700" alt="Why deliberately accepting training error can help">

Suppose two models predict the same riders. One uses a stable relationship between prior rides and future rides. The other also uses dozens of accidental patterns, such as arbitrary signup-day combinations. Both fit history well, but the second is more likely to fail tomorrow.

Regularization adds a price for large coefficients. Think of the objective as two competing bills: prediction error and complexity. The optimizer must pay both.

| Coefficients | L1 penalty before scaling | L2 penalty before scaling |
|---|---:|---:|
| (3, 4) | 7 | 25 |
| (1, 2) | 3 | 5 |
| (0, 2) | 2 | 4 |

L1 adds absolute values; L2 adds squares. L2 penalizes very large weights especially strongly. L1 can produce exactly zero weights, which effectively removes those features. Neither guarantees the selected features are causal.

Imagine a feature measured in dollars versus thousands of dollars. The coefficient must change by a factor of 1,000 to produce identical predictions. A penalty on the coefficient would then change even though the prediction rule is identical. This is why feature scaling matters.

Start with no penalty, then increase it gradually. Training error generally rises as the penalty grows; validation error may initially fall and then rise. The best penalty is the one that works on held-out data, not the one that makes the smallest coefficients.

**Check yourself:** If training and validation error are both high after increasing the penalty, what should you try? Reduce the penalty or improve model flexibility.

---


## Connection from validation

You now know how to detect overfitting: training error is low but validation error is substantially higher. Why does a flexible model fit the train set so well while generalizing poorly? Because training can exploit accidental patterns. **Regularization gives learning algorithms a preference for simpler parameter configurations.**

Our goal is to understand the mathematics of this trade-off, not simply memorize "L1 selects features, L2 shrinks features."

### Learning outcomes

1. Explain underfitting and overfitting using train/CV curves.
2. Derive regularized linear and logistic objectives and gradients.
3. Contrast Ridge, Lasso, Elastic Net and early stopping.
4. Diagnose whether regularization or data collection is the right remedy.
5. Design a validation-safe regularization experiment.

## 6.1 From polynomial flexibility to overfitting

Imagine predicting weekly rider bookings from time since signup. A linear curve may miss the rapid early drop and long-tail plateau. A high-degree polynomial can approximate that curve—but may oscillate to pass through every noisy historical point.

~~~text
Bookings
  │  ●        ●
  │    ●  ●        ← smooth trend (moderate complexity)
  │     ╲_____
  │            ╲____
  │ high-degree fit zigzags between every training dot
  └──────────────────────── Weeks since signup
~~~

A high-degree polynomial is still *linear regression in its parameters*:

$$
f_{\mathbf w}(x)=b+w_1x+w_2x^2+\dots+w_dx^d.
$$

The exponent $d$ describes the polynomial degree. Even though $x$ enters nonlinearly, coefficients $w_j$ enter linearly.

The goal is not to minimize the number of features at all costs; it is to find a model with low **future** prediction error. That's why we choose regularization using a validation set.

## 6.2 Why adding a penalty works

The unregularized OLS objective is

$$
J_{\mathrm{data}}(\mathbf w,b)=\frac1{2m}\sum_{i=1}^{m} (f_{\mathbf w,b}(\mathbf x^{(i)})-y^{(i)})^2.
$$

Regularization adds a complexity penalty:

$$
\boxed{J_{\mathrm{reg}}(\mathbf w,b) =J_{\mathrm{data}}(\mathbf w,b)+\lambda\Omega(\mathbf w).}
$$

- $\lambda\ge 0$ controls the penalty strength.
- $\Omega$ measures some notion of parameter complexity.
- The intercept $b$ is typically excluded from the penalty.
- The scale of $\lambda$ depends on the library's objective conventions, so don't compare raw values across packages without checking definitions.

### Ridge / L2

Using the Andrew Ng-style half-MSE convention:

$$
\boxed{ J_{\mathrm{Ridge}}= \frac1{2m}\sum_i(f_{\mathbf w,b}(\mathbf x^{(i)})-y^{(i)})^2 +\frac{\lambda}{2m}\sum_{j=1}^{n}w_j^2 }.
$$

The second term penalizes the *sum of squared* coefficients. If $(w_1,w_2)=(3,4)$, the sum of squares is 25; the Ridge penalty at $\lambda=2,m=10$ is $2(25)/(2\cdot10)=2.5$.

Differentiate w.r.t. each $w_j$:

$$
\frac{\partial J_{\mathrm{Ridge}}}{\partial w_j} =\underbrace{\frac1m\sum_i (f_{\mathbf w,b}(\mathbf x^{(i)})-y^{(i)})x_j^{(i)}}_{\text{data gradient}} +\underbrace{\frac{\lambda}{m}w_j}_{\text{shrinkage}}.
$$

The intercept gradient is unchanged because $b$ is not penalized. In gradient descent, the extra term gradually nudges $w_j$ toward zero: **weight decay**.

### Lasso / L1

$$
J_{\mathrm{Lasso}}= \frac1{2m}\sum_i(f_{\mathbf w,b}(\mathbf x^{(i)})-y^{(i)})^2 +\frac{\lambda}{m}\sum_{j=1}^{n}|w_j|.
$$

The absolute value has a sharp point at zero. Under suitable conditions, optimization lands exactly on zero for some coefficients, creating **sparse models**.

A useful geometric picture:

~~~text
Ridge feasible region:   ○ smooth circle
Lasso feasible region:   ◇ diamond with corners on axes
Optimal loss contour touches region at the boundary.
Lasso corners often yield a zero coefficient.
~~~

This describes the equivalent constrained formulation, with the correspondence between penalty and constraint depending on the data and parameters.

### Elastic Net

$$
J_{\mathrm{EN}}=J_{\mathrm{data}} +\lambda_1\sum_j|w_j|+\frac{\lambda_2}{2}\sum_jw_j^2.
$$

Combining L1 and L2 helps when there are groups of correlated predictors, providing shrinkage and some sparsity.

## 6.3 Numerical example: Ridge stabilizes a coefficient

Suppose a fitted univariate least-squares problem (after centering data) simplifies to:

$$
J(w)=(w-5)^2+\lambda w^2.
$$

Differentiate:

$$
\frac{dJ}{dw}=2(w-5)+2\lambda w=0.
$$

Solve:

$$
\boxed{w^*=\frac5{1+\lambda}}.
$$

| $\lambda$ | Optimal $w^*$ | Interpretation |
|---:|---:|---|
| 0 | 5 | No shrinkage |
| 0.25 | 4 | Modest shrinkage |
| 1 | 2.5 | Stronger shrinkage |
| 4 | 1 | Very strong shrinkage |

The trade-off is explicit: larger $\lambda$ favors smaller coefficients, even if the data alone would prefer $w=5$.

**Caution:** The exact formula above is for a simplified toy objective, not an arbitrary multi-feature Ridge problem.

## 6.4 Scaling before regularization

Suppose features are:

- Total spending in dollars: $0$ to $10,000.
- Last-28-day ride frequency: 0 to 50 rides.
- Airport ride indicator: 0 or 1.

Penalizing raw coefficients without considering units can make equivalent predictive functions receive very different penalties after feature rescaling.

Standardize continuous features:

$$
z_j=\frac{x_j-\mu_j}{s_j}.
$$

$\mu_j$ and $s_j$ must come from the **training fold**, not the entire dataset. Binary indicators may be retained as 0/1, but their penalty relative to standardized continuous features should be deliberate.

**Memorize:** L1/L2 regularization is scale-sensitive. Tree models usually don't require the same standardization.

## 6.5 Regularized logistic regression

For binary outcomes, add L2 to cross-entropy:

$$
J(\mathbf w,b)= -\frac1m\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)] +\frac{\lambda}{2m}\sum_j w_j^2,
$$

where $p_i=\sigma(\mathbf w^\top\mathbf x^{(i)}+b)$.

The gradient is

$$
\frac{\partial J}{\partial w_j} = \frac1m\sum_i(p_i-y_i)x_j^{(i)} +\frac{\lambda}{m}w_j.
$$

This looks like the logistic gradient from Lesson 04 plus shrinkage.

**Nuance for practitioners:** scikit-learn's LogisticRegression typically uses parameter $C$, which is *inverse regularization strength*. Larger $C$ means weaker regularization. Its exact objective scaling varies with solver/configuration, so do not equate $C$ mechanically with $1/\lambda$ from this handout without checking the library convention.

## 6.6 Bias–variance intuition

Recall the conceptual decomposition:

$$
E[(Y-\hat f(x))^2] =\mathrm{Bias}(\hat f(x))^2+\mathrm{Var}(\hat f(x))+\sigma^2.
$$

As regularization strengthens, estimator variance often decreases but bias may increase.

| Regularization too weak | Appropriate | Too strong |
|---|---|---|
| Overfits incidental patterns | Stabilizes features | Underfits signal |
| Low training error | Good validation error | High train and CV error |
| Sensitive coefficients | Better reproducibility | Coefficients near zero |

**What Andrew Ng-style diagnostics recommend:**

- **High bias?** Reduce $\lambda$, add meaningful features, or increase appropriate model complexity.
- **High variance?** Try stronger $\lambda$, more representative data, or a simpler model.
- **Mismatch?** Change validation design or collect data from the deployment population; regularization isn't a magic solution.

## 6.7 Other mechanisms: early stopping and feature selection

Regularization is broader than an explicit coefficient penalty.

**Early stopping:** Halt iterative training based on an independent validation metric instead of training indefinitely. This often prevents later iterations from fitting noise, especially in neural networks and boosted trees.

**Tree constraints:** Maximum depth, minimum leaf size, number of leaves, and minimum improvement requirements control flexibility.

**Dropout:** A neural-network method that randomly masks units during training; it is not equivalent to L1/L2, but can reduce overfitting.

**Feature selection:** May improve interpretability; selecting features on the full dataset before CV creates leakage and overly optimistic evaluation.

## 6.8 A note on collinearity and causality

For Capital One-style financial modeling, utilization, balance and revolving exposure may be highly correlated. Ridge tends to stabilize predictions; Lasso may select one predictor and discard another, with selection unstable under correlated signals.

**Do not interpret shrunk coefficients as causal effects.** Regularization does not solve treatment confounding. It changes the estimator and often intentionally introduces bias in exchange for lower prediction variance.

## 6.9 Python lab: an explicit regularization path

~~~python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(7)
x = np.linspace(-2, 2, 120)
y = 1.0 + 2*x - 0.8*x**2 + rng.normal(0, .65, len(x))
X = x.reshape(-1, 1)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=.3, random_state=42
)
for alpha in [0, .01, .1, 1, 10, 100]:
    model = make_pipeline(
        PolynomialFeatures(degree=12, include_bias=False),
        StandardScaler(),
        Ridge(alpha=alpha)
    )
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    print(
        alpha,
        mean_squared_error(y_train, pred_train),
        mean_squared_error(y_val, pred_val)
    )
~~~

**Extension A:** Plot predicted curves for the three best/worst validation settings.  
**Extension B:** Repeat with different random seeds and chart the variation in validation loss.  
**Extension C:** Use RidgeCV on a training subset; reserve an untouched final test split for final reporting.  
**Extension D:** Try Lasso; count coefficients whose absolute values are below a small numerical tolerance.

**Small project deliverable:** A one-page memo recommending one regularization level, presenting train/CV losses, feature interpretation cautions, and what failure mode the penalty is correcting.

## 6.10 Interview questions

**Q1. Can Ridge make OLS more statistically unbiased?** No. Ridge generally introduces bias; it can reduce mean squared estimation or prediction error by lowering variance.

**Q2. Why does Lasso produce exact zeros but Ridge usually doesn't?** L1's non-differentiable corner at zero supports sparse solutions; the smooth L2 penalty generally shrinks continuously.

**Q3. If regularization worsens both training and validation losses, what might that mean?** It may be too strong, baseline already appropriately constrained, or there is insufficient model signal.

**Q4. Does adding more features always help a regularized model?** No. Irrelevant, noisy and leaky features can still degrade generalization and operations.

**Q5. What is the biggest implementation risk in tuning Lasso with CV?** Leakage if scaling and selection are done outside folds, plus unstable choices when predictors are correlated.

### Things to memorize

- **Ridge = L2 = squared coefficient penalty; Lasso = L1 = absolute coefficient penalty.**
- Intercept usually unpenalized.
- Choose regularization using *validation*, not training error.
- Stronger regularization often means **more bias, less variance**.
- Regularization stabilizes prediction but is **not a causal identification strategy**.

### Bridge to Lesson 07

Instead of hand-creating polynomial and interaction features, we can use decision trees to learn nonlinear rules and interactions from data. [Next: Trees and Random Forests →](Lesson07_Trees_and_Random_Forests.md)

---
**Further reading:** [Andrew Ng / DeepLearning.AI Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction). This is an original companion chapter using parallel concepts, not copied lecture text.