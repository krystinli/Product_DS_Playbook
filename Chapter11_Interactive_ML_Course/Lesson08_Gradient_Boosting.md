# Lesson 8 — Gradient Boosting, GBM & XGBoost

**Machine Learning 101 · 45–60 minutes + Python labs**

[Previous: Decision Trees & Random Forests](Lesson07_Trees_and_Random_Forests.md) | [Next: Model Evaluation](Lesson09_Model_Evaluation.md)

## Study progress checklist

Check off each section as you finish it. Click a title to jump directly to that section. To persist progress, edit and commit the checkbox changes in GitHub.

- [ ] [8.1 Random forests versus gradient boosting](#81-random-forests-versus-gradient-boosting)
- [ ] [8.2 What is a weak learner?](#82-what-is-a-weak-learner)
- [ ] [8.3 Learning from mistakes](#83-learning-from-mistakes)
- [ ] [8.4 Our first GBM: a tiny Lyft dataset](#84-our-first-gbm-a-tiny-lyft-dataset)
- [ ] [8.5 Step 1 — Make an initial prediction](#85-step-1--make-an-initial-prediction)
- [ ] [8.6 Step 2 — Calculate residuals](#86-step-2--calculate-residuals)
- [ ] [8.7 Step 3 — Train a tree on the residuals](#87-step-3--train-a-tree-on-the-residuals)
- [ ] [8.8 Step 4 — Update the model](#88-step-4--update-the-model)
- [ ] [8.9 Step 5 — Recalculate residuals](#89-step-5--recalculate-residuals)
- [ ] [8.10 Step 6 — Train the second tree](#810-step-6--train-the-second-tree)
- [ ] [8.11 GBM training simulator — exact solution](#811-gbm-training-simulator--exact-solution)
- [ ] [8.12 What does the final model look like?](#812-what-does-the-final-model-look-like)
- [ ] [8.13 Why is it called gradient boosting?](#813-why-is-it-called-gradient-boosting)
- [ ] [8.14 Derive the negative gradient for squared-error loss](#814-derive-the-negative-gradient-for-squared-error-loss)
- [ ] [8.15 Why approximate the gradient with a tree?](#815-why-approximate-the-gradient-with-a-tree)
- [ ] [8.16 General gradient boosting algorithm](#816-general-gradient-boosting-algorithm)
- [ ] [8.17 Gradient boosting for binary classification](#817-gradient-boosting-for-binary-classification)
- [ ] [8.18 Initial prediction for classification](#818-initial-prediction-for-classification)
- [ ] [8.19 Derive the gradient for logistic loss](#819-derive-the-gradient-for-logistic-loss)
- [ ] [8.20 Worked classification example](#820-worked-classification-example)
- [ ] [8.21 How classification trees determine leaf corrections](#821-how-classification-trees-determine-leaf-corrections)
- [ ] [8.22 What is XGBoost?](#822-what-is-xgboost)
- [ ] [8.23 First-order versus second-order optimization](#823-first-order-versus-second-order-optimization)
- [ ] [8.24 Newton optimization laboratory](#824-newton-optimization-laboratory)
- [ ] [8.25 The XGBoost objective function](#825-the-xgboost-objective-function)
- [ ] [8.26 Taylor expansion — second-order optimization](#826-taylor-expansion--second-order-optimization)
- [ ] [8.27 Derivatives for common losses](#827-derivatives-for-common-losses)
- [ ] [8.28 Derive the optimal XGBoost leaf weight](#828-derive-the-optimal-xgboost-leaf-weight)
- [ ] [8.29 Worked example: leaf weight](#829-worked-example-leaf-weight)
- [ ] [8.30 How does XGBoost score a tree?](#830-how-does-xgboost-score-a-tree)
- [ ] [8.31 Derive the XGBoost split-gain formula](#831-derive-the-xgboost-split-gain-formula)
- [ ] [8.32 Worked example: XGBoost split](#832-worked-example-xgboost-split)
- [ ] [8.33 XGBoost and L1 regularization](#833-xgboost-and-l1-regularization)
- [ ] [8.34 Learning rate and number of trees](#834-learning-rate-and-number-of-trees)
- [ ] [8.35 Early stopping](#835-early-stopping)
- [ ] [8.36 Major XGBoost hyperparameters](#836-major-xgboost-hyperparameters)
- [ ] [8.37 Tree depth and feature interactions](#837-tree-depth-and-feature-interactions)
- [ ] [8.38 Stochastic gradient boosting](#838-stochastic-gradient-boosting)
- [ ] [8.39 GBM versus XGBoost versus LightGBM versus CatBoost](#839-gbm-versus-xgboost-versus-lightgbm-versus-catboost)
- [ ] [8.40 Why boosting works well on tabular data](#840-why-boosting-works-well-on-tabular-data)
- [ ] [8.41 Lyft: rider resurrection prediction](#841-lyft-rider-resurrection-prediction)
- [ ] [8.42 Lyft: two-stage coupon decision system](#842-lyft-two-stage-coupon-decision-system)
- [ ] [8.43 Product decision laboratory — prediction versus optimization](#843-product-decision-laboratory--prediction-versus-optimization)
- [ ] [8.44 Model interpretation with SHAP](#844-model-interpretation-with-shap)
- [ ] [8.45 Capital One and Meta applications](#845-capital-one-and-meta-applications)
- [ ] [8.46 Implement gradient boosting from scratch](#846-implement-gradient-boosting-from-scratch)
- [ ] [8.47 Generate synthetic rider data](#847-generate-synthetic-rider-data)
- [ ] [8.48 Compare logistic regression, forest, GBM and XGBoost](#848-compare-logistic-regression-forest-gbm-and-xgboost)
- [ ] [8.49 Implement early stopping](#849-implement-early-stopping)
- [ ] [8.50 Hyperparameter tuning strategy](#850-hyperparameter-tuning-strategy)
- [ ] [8.51 Evaluate the final model](#851-evaluate-the-final-model)
- [ ] [8.52 Python challenges](#852-python-challenges)
- [ ] [8.53 Random forest versus GBM versus XGBoost](#853-random-forest-versus-gbm-versus-xgboost)
- [ ] [8.54 Things to memorize](#854-things-to-memorize)
- [ ] [8.55 Common misconceptions](#855-common-misconceptions)
- [ ] [8.56 Interview question bank](#856-interview-question-bank)
- [ ] [8.57 Final knowledge checkpoint](#857-final-knowledge-checkpoint)

---

In Lesson 4, we learned gradient descent; in Lesson 7, decision trees and random forests. Today we combine both: instead of independent trees, train each new tree to correct the current model's mistakes. This chapter builds GBM from first principles, derives XGBoost and applies it to Product DS.

# Part I — Boosting foundations

## 8.1 Random forests versus gradient boosting

Random forests primarily improve stability by averaging imperfectly correlated trees. Gradient boosting trains trees sequentially, each improving the current ensemble.

<img src="assets/lesson08_ensembles.svg" width="700" alt="Parallel random forest averaging versus sequential additive boosting">

| Property | Random forest | Gradient boosting |
|---|---|---|
| Training | Independent trees | Sequential trees |
| Aggregation | Average predictions | Add corrections |
| Main intuition | Reduce variance | Improve current predictions |
| Individual trees | Often relatively deep | Often shallow |
| Parallelism | Across trees | Mostly within a round |
| Overfitting | Often controlled by averaging | Requires regularization |

Boosting can reduce bias and manage variance. The distinction is the learning mechanism, not that either algorithm exclusively reduces one error component.

## 8.2 What is a weak learner?

Imagine predicting whether a churned Lyft rider returns within seven days using one rule: recent price check or not? A tree of depth one is a decision stump. It might predict 30% return for riders with intent and 8% for those without (hypothetical numbers).

<img src="assets/lesson08_stump.svg" width="700" alt="Decision stump for recent price checks">

A weak learner provides useful but limited signal. It ignores many other relevant variables such as historical engagement and coupon history. Boosting combines many such learners into a stronger model.

## 8.3 Learning from mistakes

Imagine one DS builds a baseline, another studies its errors and builds a correction, and a third studies the remaining errors. Together they construct an additive model:

$$
F_M(x)=F_0(x)+\eta h_1(x)+\eta h_2(x)+\cdots+\eta h_M(x)
$$

| Symbol | Meaning |
|---|---|
| $F_0(x)$ | Initial baseline prediction |
| $h_m(x)$ | Correction from tree $m$ |
| $M$ | Number of boosting rounds |
| $\eta$ | Learning rate (shrinkage) |
| $F_M(x)$ | Final ensemble prediction |

<img src="assets/lesson08_loop.svg" width="700" alt="Initialize predictions, compute gradients, fit correction tree, update and repeat">

Rather than averaging full predictions, we add successive corrections.

# Part II — Gradient Boosting Machine (GBM)

## 8.4 Our first GBM: a tiny Lyft dataset

Predict next-month rides with six historical riders. We use squared-error loss and decision stumps.

| Rider | Recent price check | Actual future rides |
|---|---|---:|
| A | No | 1 |
| B | No | 2 |
| C | No | 3 |
| D | Yes | 7 |
| E | Yes | 8 |
| F | Yes | 9 |

<img src="assets/lesson08_baseline.svg" width="700" alt="Six observed rider outcomes with baseline prediction and vertical residuals">

## 8.5 Step 1 — Make an initial prediction

For squared-error regression, the best constant is the mean (derived in Lesson 7).

$$
F_0(x)=\arg\min_c\sum_{i=1}^{n}(y_i-c)^2=\bar y
$$

$$
F_0(x)=\frac{1+2+3+7+8+9}{6}=5
$$

Every rider initially receives a prediction of five rides. No features have been used.

## 8.6 Step 2 — Calculate residuals

$$
r_i=y_i-F_0(x_i)
$$

A negative residual means overprediction; a positive residual means underprediction.

| Rider | Actual | Prediction | Residual |
|---|---:|---:|---:|
| A | 1 | 5 | −4 |
| B | 2 | 5 | −3 |
| C | 3 | 5 | −2 |
| D | 7 | 5 | +2 |
| E | 8 | 5 | +3 |
| F | 9 | 5 | +4 |

<img src="assets/lesson08_residuals.svg" width="700" alt="Negative residuals for riders without intent and positive residuals for riders with intent">

Notice the clear pattern: riders without a price check are overpredicted; those with one are underpredicted. That pattern is useful training signal.

## 8.7 Step 3 — Train a tree on the residuals

Train the first tree to predict residuals, rather than the original outcomes. The best leaf prediction under squared error is the mean residual.

$$
h_1(x_{\mathrm{no}})=\frac{-4-3-2}{3}=-3
$$

$$
h_1(x_{\mathrm{yes}})=\frac{2+3+4}{3}=3
$$

<img src="assets/lesson08_residual_tree.svg" width="700" alt="Residual tree with leaf corrections minus three and plus three">

The tree has learned a correction, not a complete ride prediction.

## 8.8 Step 4 — Update the model

Add a portion of the correction:

$$
F_1(x)=F_0(x)+\eta h_1(x)
$$

With $\eta=0.5$, no-price-check prediction is $5+0.5(-3)=3.5$; price-check prediction is $5+0.5(3)=6.5$.

The original MSE is $58/6=9.667$. The updated MSE is $2/3+9(1-0.5)^2=2.917$.

| Learning rate | No-intent prediction | Intent prediction | Updated MSE |
|---:|---:|---:|---:|
| 0 | 5 | 5 | 9.667 |
| 0.1 | 4.7 | 5.3 | 7.957 |
| 0.5 | 3.5 | 6.5 | 2.917 |
| 1 | 2 | 8 | 0.667 |

The interactive slider from chat is represented here by exact numerical examples.

## 8.9 Step 5 — Recalculate residuals

$$
r_i^{(1)}=y_i-F_1(x_i)
$$

At learning rate 0.5:

| Rider | Actual | New prediction | New residual |
|---|---:|---:|---:|
| A | 1 | 3.5 | −2.5 |
| B | 2 | 3.5 | −1.5 |
| C | 3 | 3.5 | −0.5 |
| D | 7 | 6.5 | +0.5 |
| E | 8 | 6.5 | +1.5 |
| F | 9 | 6.5 | +2.5 |

Errors are smaller, but systematic patterns remain. The next tree learns these new residuals.

## 8.10 Step 6 — Train the second tree

With one binary feature, the second tree again splits on price check.

$$
h_2(x_{\mathrm{no}})=\frac{-2.5-1.5-0.5}{3}=-1.5
$$

$$
h_2(x_{\mathrm{yes}})=\frac{0.5+1.5+2.5}{3}=1.5
$$

$$
F_2(x)=F_1(x)+0.5h_2(x)
$$

The two predictions are $3.5-0.75=2.75$ and $6.5+0.75=7.25$.

<img src="assets/lesson08_rounds.svg" width="700" alt="Exact prediction steps over rounds zero, one and two">

In a real dataset, the second tree may learn a completely different relationship. Each tree learns structure still present in the current errors.

## 8.11 GBM training simulator — exact solution

Because all correction trees use the same binary feature, the segment predictions obey a simple recurrence. Each round reduces the gap to its segment mean by a factor of $1-\eta$.

$$
F_{m,\mathrm{no}}=2+3(1-\eta)^m
$$

$$
F_{m,\mathrm{yes}}=8-3(1-\eta)^m
$$

The training MSE has an exact expression:

$$
\mathrm{MSE}_m=\frac23+9(1-\eta)^{2m}
$$

<img src="assets/lesson08_convergence.svg" width="700" alt="Exact MSE trajectories for different learning rates">

| Round | MSE at eta = 0.1 | MSE at eta = 0.5 | MSE at eta = 1 |
|---:|---:|---:|---:|
| 0 | 9.667 | 9.667 | 9.667 |
| 1 | 7.957 | 2.917 | 0.667 |
| 2 | 6.572 | 1.229 | 0.667 |
| 5 | 3.805 | 0.675 | 0.667 |
| 10 | 1.761 | 0.667 | 0.667 |

Try computing additional rounds with these equations. The minimum achievable MSE here is $2/3$, because the only feature cannot distinguish riders within a segment. A learning rate of one reaches that optimum in a single step. In real data, aggressive corrections can fit noise.

## 8.12 What does the final model look like?

After three rounds with learning rate 0.5, for a rider with intent:

$$
F_3(x)=5+0.5(3)+0.5(1.5)+0.5(0.75)=7.625
$$

<img src="assets/lesson08_waterfall.svg" width="700" alt="Baseline five plus corrections 1.5, 0.75 and 0.375 totals 7.625">

The four contributions are 5, 1.5, 0.75 and 0.375. The final prediction is a sum, not an average.

# Part III — Mathematical foundations

## 8.13 Why is it called gradient boosting?

Gradient descent in parameter space updates a coefficient:

$$
w\leftarrow w-\alpha\frac{\partial L}{\partial w}
$$

Gradient boosting instead builds a function:

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x)
$$

The correction function approximates a direction that reduces loss. This is functional gradient descent: progressively construct a better prediction function rather than update a fixed set of linear coefficients.

<img src="assets/lesson08_function_space.svg" width="700" alt="Parameter descent on a loss curve versus successive prediction functions">

## 8.14 Derive the negative gradient for squared-error loss

For one observation:

$$
L(y,F)=\frac12(y-F)^2
$$

Differentiate with respect to the prediction $F$ using the chain rule:

$$
\frac{\partial L}{\partial F}=\frac12\cdot2(y-F)(-1)=F-y
$$

Therefore:

$$
-\frac{\partial L}{\partial F}=y-F=r
$$

This is why squared-error boosting fits ordinary residuals.

<img src="assets/lesson08_gradient.svg" width="700" alt="Quadratic loss minimized at actual outcome eight, with downhill directions">

For actual outcome eight, prediction three has loss 12.5, gradient −5 and negative gradient +5. Prediction ten has loss two, gradient +2 and negative gradient −2. The negative gradient points toward improved predictions.

## 8.15 Why approximate the gradient with a tree?

Adding each training rider's exact residual immediately would give $F_{\mathrm{new}}(x_i)=F_{\mathrm{old}}(x_i)+r_i=y_i$. But a new rider's outcome and residual are unknown. A correction tree learns how features predict those corrections, allowing generalization to unseen riders. A too-flexible tree can still memorize noise.

## 8.16 General gradient boosting algorithm

Initialize with the constant minimizing training loss:

$$
F_0(x)=\arg\min_c\sum_{i=1}^{n}L(y_i,c)
$$

For each round $m=1,\ldots,M$:

**1. Compute pseudo-residuals:**

$$
r_{im}=-\left[\frac{\partial L(y_i,F(x_i))}{\partial F(x_i)}\right]_{F=F_{m-1}}
$$

They are called pseudo-residuals because they need not equal ordinary residuals for other losses.

**2. Fit a regression tree** to these numerical targets, learning terminal regions $R_{jm}$.

**3. Optimize each leaf correction:**

$$
\gamma_{jm}=\arg\min_\gamma\sum_{x_i\in R_{jm}}L(y_i,F_{m-1}(x_i)+\gamma)
$$

For squared error, the solution is the average residual. For other losses, one may use numerical or approximate optimization.

**4. Update the ensemble:**

$$
F_m(x)=F_{m-1}(x)+\eta\sum_{j=1}^{J_m}\gamma_{jm}\mathbf 1(x\in R_{jm})
$$

The indicator is one when the observation belongs to that leaf and zero otherwise. Repeat until the stopping criterion is met.

<img src="assets/lesson08_loop.svg" width="700" alt="Gradient boosting training loop">

## 8.17 Gradient boosting for binary classification

For activation, resurrection or default prediction, the additive model produces a raw score $F(x)$ and maps it to probability with the sigmoid:

$$
p(x)=\frac{1}{1+e^{-F(x)}}
$$

$$
F(x)=\ln\left(\frac{p(x)}{1-p(x)}\right)
$$

The raw score is log-odds. Adding corrections directly to probabilities could produce invalid values. Adding in log-odds space and then applying the sigmoid avoids this.

## 8.18 Initial prediction for classification

Suppose 20% of 100,000 churned riders return within seven days. For binary cross-entropy the optimal initial constant probability is the observed positive prevalence (assuming both classes are present).

$$
F_0=\ln\left(\frac{0.2}{0.8}\right)=\ln(0.25)\approx-1.3863
$$

<img src="assets/lesson08_sigmoid.svg" width="700" alt="Sigmoid transforms raw scores to probabilities, highlighting the twenty percent baseline">

| Raw score | Probability |
|---:|---:|
| −2 | 11.9% |
| −1.3863 | 20.0% |
| 0 | 50.0% |
| 2 | 88.1% |

## 8.19 Derive the gradient for logistic loss

For one binary outcome:

$$
L(y,p)=-[y\ln p+(1-y)\ln(1-p)]
$$

Apply the chain rule:

$$
\frac{\partial L}{\partial F}=\frac{\partial L}{\partial p}\frac{\partial p}{\partial F}
$$

First differentiate the loss:

$$
\frac{\partial L}{\partial p}=-\frac{y}{p}+\frac{1-y}{1-p}=\frac{p-y}{p(1-p)}
$$

Then differentiate the sigmoid:

$$
\frac{\partial p}{\partial F}=p(1-p)
$$

Multiply and cancel:

$$
\frac{\partial L}{\partial F}=p-y
$$

$$
r=-\frac{\partial L}{\partial F}=y-p
$$

| Loss | Negative gradient |
|---|---|
| Half-squared error | Actual minus numerical prediction |
| Binary cross-entropy | Actual class minus predicted probability |

Classification correction trees learn numerical gradients, but their leaf adjustments update the raw log-odds.

## 8.20 Worked classification example

With a 20% initial probability:

| Rider | Actual | Predicted probability | Negative gradient |
|---|---:|---:|---:|
| A | 1 | 0.2 | +0.8 |
| B | 0 | 0.2 | −0.2 |
| C | 1 | 0.2 | +0.8 |
| D | 0 | 0.2 | −0.2 |

These four riders illustrate gradients from the larger population, not a new estimate of its prevalence.

<img src="assets/lesson08_logistic_gradients.svg" width="700" alt="Logistic negative gradients for positive and negative outcomes">

A confidently incorrect prediction has a large absolute gradient. A confidently correct one has a small gradient. For a positive outcome, p=0.2 produces gradient correction +0.8 and log loss 1.609; p=0.9 produces +0.1 and log loss 0.105.

## 8.21 How classification trees determine leaf corrections

For logistic loss, use a Newton-style approximation to account for slope and curvature. For each observation:

$$
g_i=p_i-y_i,\qquad h_i=p_i(1-p_i)
$$

An unregularized Newton-style leaf adjustment is:

$$
\gamma_j\approx\frac{\sum_{i\in R_j}(y_i-p_i)}{\sum_{i\in R_j}p_i(1-p_i)}
$$

The numerator gives the desired direction of correction; the denominator scales it by local curvature. This is an approximation, not necessarily the exact minimizer of logistic loss. XGBoost uses these quantities systematically.

# Part IV — XGBoost

## 8.22 What is XGBoost?

Extreme Gradient Boosting is an optimized implementation and extension of gradient-boosted trees, combining a regularized objective, second-order loss approximations, efficient split search and sparsity-aware missing-value handling. It is part of the same model family, not an unrelated algorithm.

## 8.23 First-order versus second-order optimization

Gradient descent uses slope $g=L'(w)$ and learning rate $\alpha$:

$$
w_{\mathrm{new}}=w-\alpha g
$$

Newton's method also considers curvature $h=L''(w)$:

$$
w_{\mathrm{new}}=w-\frac{g}{h}
$$

Given the same local gradient, a larger positive curvature implies a smaller Newton step. XGBoost applies a related principle to constructing correction trees.

## 8.24 Newton optimization laboratory

Consider an exact quadratic:

$$
L(w)=\frac12a(w-2)^2,\qquad g=a(w-2),\qquad h=a
$$

With starting weight five and learning rate 0.2:

| Curvature a | Gradient | Gradient descent next weight | Newton next weight |
|---:|---:|---:|---:|
| 0.5 | 1.5 | 4.7 | 2 |
| 2 | 6 | 3.8 | 2 |
| 4 | 12 | 2.6 | 2 |

<img src="assets/lesson08_newton.svg" width="700" alt="Quadratic with a=2: gradient descent moves from five to 3.8, Newton to two">

Newton reaches the minimum in one step for this exact quadratic. General nonlinear objectives do not necessarily behave this way. Try another starting weight and verify the equations.

## 8.25 The XGBoost objective function

Omitting the initial base score and writing raw predictions as $F_i$ for clarity:

$$
F_i=\sum_{m=1}^{M}f_m(x_i)
$$

$$
\mathcal L=\sum_{i=1}^{n}L(y_i,F_i)+\sum_{m=1}^{M}\Omega(f_m)
$$

The first term is prediction loss; the second penalizes tree complexity. For one tree, a standard L2-regularized formulation is:

$$
\Omega(f)=\gamma T+\frac{\lambda}{2}\sum_{j=1}^{T}w_j^2
$$

| Symbol | Meaning |
|---|---|
| $f_m$ | Tree added in round m |
| $T$ | Number of leaves |
| $w_j$ | Numerical score in leaf j |
| $\gamma$ | Penalty per leaf |
| $\lambda$ | L2 penalty on leaf scores |

<img src="assets/lesson08_objective.svg" width="700" alt="Prediction loss plus tree complexity penalty and leaf-score penalty">

Unlike Ridge, which penalizes feature coefficients, XGBoost penalizes the scores stored in leaves.

## 8.26 Taylor expansion — second-order optimization

We want to add a new tree to the current ensemble:

$$
F_i^{(m)}=F_i^{(m-1)}+f_m(x_i)
$$

A second-order Taylor expansion around a point $z$ is:

$$
L(z+\Delta)\approx L(z)+L'(z)\Delta+\frac12L''(z)\Delta^2
$$

<img src="assets/lesson08_taylor.svg" width="700" alt="Exponential function and its first and second order Taylor approximations around zero">

Define the gradient and Hessian with respect to the raw prediction, evaluated at the current ensemble:

$$
g_i=\frac{\partial L(y_i,F_i)}{\partial F_i},\qquad h_i=\frac{\partial^2L(y_i,F_i)}{\partial F_i^2}
$$

Substitute the new tree as the change in prediction:

$$
L(y_i,F_i^{(m-1)}+f_m(x_i))\approx L(y_i,F_i^{(m-1)})+g_if_m(x_i)+\frac12h_if_m(x_i)^2
$$

The existing loss and existing tree penalties are constant with respect to the new tree, so drop them when optimizing:

$$
\widetilde{\mathcal L}^{(m)}=\sum_{i=1}^{n}\left[g_if_m(x_i)+\frac12h_if_m(x_i)^2\right]+\Omega(f_m)
$$

This makes optimization of a new tree mathematically convenient. The derivation treats the new tree's score before learning-rate shrinkage.

## 8.27 Derivatives for common losses

**Half-squared-error regression:**

$$
L(y,F)=\frac12(y-F)^2,\qquad g=F-y,\qquad h=1
$$

The Taylor approximation is exact for this quadratic.

**Binary logistic classification:**

$$
L(y,p)=-y\ln p-(1-y)\ln(1-p),\qquad g=p-y,\qquad h=p(1-p)
$$

Both derivatives are with respect to raw score $F$, where $p$ is its sigmoid.

<img src="assets/lesson08_hessian.svg" width="700" alt="Logistic loss Hessian p times one minus p, maximum one quarter at p one half">

The Hessian in multivariate optimization is a matrix of second derivatives; here each observation contributes a scalar second derivative with respect to its raw prediction.

## 8.28 Derive the optimal XGBoost leaf weight

Each rider in leaf $j$ receives the same correction $w_j$. Let $I_j$ be the observations belonging to that leaf.

$$
G_j=\sum_{i\in I_j}g_i,\qquad H_j=\sum_{i\in I_j}h_i
$$

Group the approximate objective by leaf:

$$
Q(w_j)=G_jw_j+\frac12(H_j+\lambda)w_j^2+\gamma
$$

Differentiate and set to zero:

$$
\frac{dQ}{dw_j}=G_j+(H_j+\lambda)w_j=0
$$

Assuming positive denominator:

$$
\boxed{w_j^*=-\frac{G_j}{H_j+\lambda}}
$$

The gradient sum determines direction, Hessian sum accounts for curvature, and L2 regularization shrinks the correction. This resembles the Ridge derivation in Lesson 6.

## 8.29 Worked example: leaf weight

Three riders in a leaf have residuals 2, 3 and 4. For half-squared error, gradients are −2, −3 and −4; Hessians are all one.

$$
G=-9,\qquad H=3
$$

Without regularization the weight is $9/3=3$, the mean residual. With $\lambda=2$, the weight is $9/(3+2)=1.8$.

| Lambda | Leaf weight | Added correction at eta=0.3 |
|---:|---:|---:|
| 0 | 3.000 | 0.900 |
| 2 | 1.800 | 0.540 |
| 5 | 1.125 | 0.338 |
| 20 | 0.391 | 0.117 |

<img src="assets/lesson08_leaf_shrinkage.svg" width="700" alt="Leaf score shrinkage from L2 and learning rate">

L2 changes the optimized leaf score; learning rate scales its subsequent contribution.

## 8.30 How does XGBoost score a tree?

Ignoring the constant per-leaf penalty momentarily, substitute the optimal score:

$$
Q(w)=Gw+\frac12(H+\lambda)w^2
$$

$$
Q(w^*)=-\frac{G^2}{H+\lambda}+\frac12\frac{G^2}{H+\lambda}=-\frac12\frac{G^2}{H+\lambda}
$$

For a tree with $T$ leaves, restore the complexity penalty:

$$
\widetilde{\mathcal L}^*=-\frac12\sum_{j=1}^{T}\frac{G_j^2}{H_j+\lambda}+\gamma T
$$

A good tree creates leaves where gradients can be corrected efficiently while controlling complexity.

## 8.31 Derive the XGBoost split-gain formula

Like information gain, this compares the parent objective to child objectives. Splitting one leaf into two adds one extra leaf penalty.

$$
\mathrm{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
$$

The child improvements minus the parent improvement, minus complexity, give net gain. Positive gain makes a split potentially worthwhile if other constraints are met.

## 8.32 Worked example: XGBoost split

Return to six riders with current prediction five. Gradients are [4, 3, 2, −2, −3, −4], Hessians all one. Parent $G=0,H=6$. No-intent child $G_L=9,H_L=3$; intent child $G_R=-9,H_R=3$.

At $\lambda=2,\gamma=1$:

$$
\mathrm{Gain}=\frac12\left[\frac{81}{5}+\frac{81}{5}-0\right]-1=15.2
$$

<img src="assets/lesson08_split_gain.svg" width="700" alt="Parent gradient zero, opposing child gradients, optimal leaf scores and gain">

| Lambda | Gamma | Net gain | Decision under this criterion |
|---:|---:|---:|---|
| 0 | 1 | 26.0 | Accept |
| 2 | 1 | 15.2 | Accept |
| 2 | 20 | −3.8 | Reject |
| 20 | 4 | −0.478 | Reject |

Try other penalties using $\mathrm{Gain}=81/(3+\lambda)-\gamma$. These are textbook objective units; internal library gain reporting can use different scaling conventions.

## 8.33 XGBoost and L1 regularization

Extend the tree penalty:

$$
\Omega(f)=\gamma T+\frac{\lambda}{2}\sum_j w_j^2+\alpha\sum_j|w_j|
$$

Here $\alpha$ is L1 strength, not learning rate. From the soft-thresholding principle in Lesson 6:

$$
S(G,\alpha)=\mathrm{sign}(G)\max(|G|-\alpha,0)
$$

$$
w^*=-\frac{S(G,\alpha)}{H+\lambda}
$$

With $G=-9,H=3,\lambda=2$, L1 strengths 0, 3, 6 and 9 give weights 1.8, 1.2, 0.6 and zero respectively.

<img src="assets/lesson08_l1.svg" width="700" alt="Leaf scores shrink linearly to zero under L1">

Zero leaf scores are not equivalent to removing input features as in Lasso.

# Part V — Preventing overfitting

## 8.34 Learning rate and number of trees

$$
F_m(x)=F_{m-1}(x)+\eta f_m(x)
$$

Large learning rates make stronger corrections and can overfit sooner. Smaller rates often generalize better when paired with enough rounds, but can underfit if rounds are insufficient and increase computational cost. Tune these jointly.

<img src="assets/lesson08_convergence.svg" width="700" alt="Learning rate changes how fast a toy boosted model approaches segment means">

## 8.35 Early stopping

Training loss can continue decreasing while validation loss worsens. Monitor a representative validation metric and stop after a chosen number of rounds without sufficient improvement (patience).

<img src="assets/lesson08_early_stop.svg" width="700" alt="Illustrative training and validation curves with best validation round marked">

Retain the best validation iteration, not necessarily the last trained iteration. Avoid using the final test set for early stopping.

## 8.36 Major XGBoost hyperparameters

| Parameter | Controls | Increasing it |
|---|---|---|
| n_estimators | Maximum rounds | More capacity |
| learning_rate | Correction size | Faster, potentially more overfit |
| max_depth | Tree complexity | More interactions |
| min_child_weight | Minimum child Hessian sum | More conservative splits |
| gamma | Minimum split improvement | Fewer splits |
| subsample | Row fraction | Less row randomness toward 1 |
| colsample_bytree | Feature fraction | Less feature randomness toward 1 |
| reg_lambda | L2 leaf penalty | Smaller scores |
| reg_alpha | L1 leaf penalty | Shrinkage and possible exact zeros |

Minimum child weight is not generally a row count: for logistic loss each observation contributes $p(1-p)$, which may be tiny for confidently predicted observations. For unit-Hessian squared error it resembles a count.

## 8.37 Tree depth and feature interactions

A stump captures a simple feature effect. Deeper trees learn interactions along their decision paths. For instance, coupon-related corrections may differ for riders with recent airport intent, high historical engagement and long recency.

<img src="assets/lesson08_depth.svg" width="700" alt="Depth one, two and three trees with two, four and eight possible leaves">

Individual correction trees often need only modest complexity. Deep interactions can be spurious, so control depth and leaf sizes.

## 8.38 Stochastic gradient boosting

Row subsampling uses a subset of observations per round; column subsampling restricts eligible features.

<img src="assets/lesson08_sampling.svg" width="700" alt="Seven of ten rows and six of ten features selected in an illustrative matrix">

These techniques may reduce overfitting and compute costs, but excessive sampling can remove useful signal. Unlike a random forest, subsequent boosting trees still depend on earlier predictions.

# Part VI — Other boosting frameworks

## 8.39 GBM versus XGBoost versus LightGBM versus CatBoost

| Method | Characteristic design |
|---|---|
| Traditional GBM | Sequential trees fit gradients |
| XGBoost | Regularized second-order objective, efficient split search |
| LightGBM | Efficient histogram learning and leaf-wise growth |
| CatBoost | Specialized categorical handling and ordered boosting |

Histogram and second-order methods are not exclusive to one implementation. The methods share a mathematical family.

<img src="assets/lesson08_growth.svg" width="700" alt="Level-wise tree expansion versus leaf-wise expansion">

Depth-wise growth expands by depth; leaf-wise growth expands the leaf offering greatest improvement. Leaf-wise growth can reduce loss efficiently but can create deep branches. Some XGBoost configurations also support loss-guided growth.

## 8.40 Why boosting works well on tabular data

Lyft models contain counts (rides, price checks), continuous variables (fare), flags (airport history), categories (region) and time variables (recency, tenure). Trees naturally capture thresholds and interactions without explicit feature crosses, and ordinary numerical threshold splits generally do not require scaling. Missing and categorical handling depends on the implementation and configuration. Logistic regression may be preferable for simple signals, limited samples or operational simplicity.

# Part VII — Product DS applications

## 8.41 Lyft: rider resurrection prediction

Predict whether a rider returns within seven days. Validate on a later cohort. Hypothetical results:

| Model | Train AUC | Validation AUC | Validation log loss |
|---|---:|---:|---:|
| Logistic | 0.75 | 0.74 | 0.420 |
| Tree | 0.95 | 0.71 | 0.590 |
| Forest | 0.88 | 0.81 | 0.360 |
| XGBoost | 0.90 | 0.84 | 0.330 |

<img src="assets/lesson08_model_comparison.svg" width="700" alt="Synthetic training and validation AUC comparison">

Check calibration, temporal stability, high-value slices, feature availability, latency and engineering costs. Incremental policy value requires separate evaluation.

## 8.42 Lyft: two-stage coupon decision system

The conceptual future state has two distinct actions: at day zero choose comms only, 5% or 10% off to encourage price checks. At ride intent, choose no upgrade, +10% or +30% based on fare, airport intent and other context.

<img src="assets/lesson08_two_stage.svg" width="700" alt="Conceptual two-stage incentive policy">

Boosted trees can model nonlinear response patterns. But predicting

$$
P(\text{ride completion}\mid X)
$$

is different from estimating

$$
E[Y(a)-Y(0)\mid X]
$$

where $Y(a)$ denotes the potential outcome under action $a$. Historical coupon usage alone does not identify causal effects. Use experimental or otherwise credible causal identification, and consider selection into the ride-intent stage.

Given the real-time serving constraint, an intermediate project is offline modeling, identification of stable actionable segments, and experimentally validated fixed rules before building real-time infrastructure. This is a conceptual design, not a deployed-model claim.

## 8.43 Product decision laboratory — prediction versus optimization

Assume hypothetical causal response estimates for a fixed cohort already at ride intent, quoted fare $30, no baseline coupon cost, no caps and bookings measured before discounts.

For action with incremental discount fraction $d$ and completion probability $p_a$:

$$
\Delta B=30(p_a-p_0),\qquad C=30dp_a
$$

| Action | Completion | Inc. bookings per intent | Upgrade cost per intent | Cost / inc. bookings |
|---|---:|---:|---:|---:|
| No upgrade | 40% | $0 | $0 | — |
| +10% | 46% | $1.80 | $1.38 | 0.767 |
| +30% | 55% | $4.50 | $4.95 | 1.100 |

<img src="assets/lesson08_policy.svg" width="700" alt="Incremental bookings and costs of hypothetical upgrade actions">

Under a per-action cost/bookings cap of 0.30, neither paid action passes. At 0.80, +10% passes. Under these fixed assumptions, fare cancels out of the ratio. Try $60 and verify that dollar effects double but ratios do not change.

In an actual portfolio, compare incremental cost and bookings relative to current policy, account for stacking, caps, baseline coupon costs, substitution, longer-term effects and overall budget. Optimize the cost–bookings frontier rather than mechanically applying a per-segment ratio as the only decision rule.

## 8.44 Model interpretation with SHAP

SHAP attributes the fitted model output relative to a baseline:

$$
F(x)=\phi_0+\sum_{j=1}^{p}\phi_j
$$

For tree-based binary classifiers, explanations may use log-odds (depending on configuration).

| Component | Log-odds contribution |
|---|---:|
| Baseline | −1.40 |
| Recent price checks | +0.90 |
| High lifetime rides | +0.50 |
| Long recency | −0.40 |
| Previous coupon history | +0.20 |
| Final score | −0.20 |

$$
p=\frac1{1+e^{0.2}}\approx45.0\%
$$

<img src="assets/lesson08_shap.svg" width="700" alt="Illustrative additive SHAP contributions from baseline minus 1.4 to final score minus 0.2">

The baseline probability is 19.8%. Contributions sum in raw-score space, not probability space. Attribution of model reliance is not causal impact.

## 8.45 Capital One and Meta applications

**Capital One credit risk:** capture nonlinear utilization, balance and payment-history relationships, while evaluating calibration, explainability, monotonicity, fairness and governance.

**Meta Reels engagement:** learn interactions between watch history, content duration, creator and context; boosted trees may be useful for tabular predictions or ranking baselines rather than the entire recommendation system.

**Lyft growth:** activation propensity, retention risk, expected bookings and heterogeneous behavior. Match prediction outputs and deployment costs to the decision, and distinguish association from intervention impact.

# Part VIII — Python implementation

## 8.46 Implement gradient boosting from scratch

~~~python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

X = np.array([[0], [0], [0], [1], [1], [1]])
y = np.array([1, 2, 3, 7, 8, 9])
learning_rate = 0.5
n_estimators = 10
base_prediction = y.mean()
predictions = np.full(len(y), base_prediction, dtype=float)
trees = []

for m in range(n_estimators):
    residuals = y - predictions
    tree = DecisionTreeRegressor(max_depth=1, random_state=42)
    tree.fit(X, residuals)
    correction = tree.predict(X)
    predictions += learning_rate * correction
    trees.append(tree)
    mse = np.mean((y - predictions) ** 2)
    print(f"Round {m + 1}: MSE = {mse:.4f}")

def predict_gbm(X_new):
    pred = np.full(len(X_new), base_prediction, dtype=float)
    for tree in trees:
        pred += learning_rate * tree.predict(X_new)
    return pred

print(predict_gbm(np.array([[0], [1]])))
~~~

Expected values (derived analytically):

| Round | No intent | Intent | MSE |
|---:|---:|---:|---:|
| 0 | 5.000 | 5.000 | 9.6667 |
| 1 | 3.500 | 6.500 | 2.9167 |
| 2 | 2.750 | 7.250 | 1.2292 |
| 3 | 2.375 | 7.625 | 0.8073 |
| 4 | 2.188 | 7.813 | 0.7018 |
| 5 | 2.094 | 7.906 | 0.6755 |

The essential algorithm is now implemented without a boosting library.

## 8.47 Generate synthetic rider data

~~~python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 30000

df = pd.DataFrame({
    "recency": rng.integers(30, 365, n),
    "lifetime_rides": rng.poisson(15, n),
    "price_checks": rng.poisson(2, n),
    "avg_fare": rng.uniform(8, 60, n),
    "airport_history": rng.binomial(1, 0.2, n),
    "coupon_history": rng.binomial(1, 0.4, n)
})

logit = (
    -2.5
    + 1.2 * (df["price_checks"] >= 3)
    + 0.7 * (df["recency"] <= 90)
    + 1.5 * ((df["price_checks"] >= 3) & (df["lifetime_rides"] >= 15))
    + 0.8 * ((df["airport_history"] == 1) & (df["avg_fare"] >= 30))
    + 0.3 * df["coupon_history"]
)
p = 1 / (1 + np.exp(-logit))
df["returned"] = rng.binomial(1, p)
~~~

The generating process includes thresholds and interactions. These are observational synthetic outcomes, not randomized coupon treatment effects.

## 8.48 Compare logistic regression, forest, GBM and XGBoost

Requires numpy, pandas, scikit-learn, matplotlib and xgboost.

~~~python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier

X = df.drop(columns="returned")
y = df["returned"]

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

models = {
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "Random forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=30, random_state=42, n_jobs=-1
    ),
    "GBM": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
        eval_metric="logloss", random_state=42
    )
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    results.append({
        "model": name,
        "train_auc": roc_auc_score(y_train, p_train),
        "val_auc": roc_auc_score(y_val, p_val),
        "val_logloss": log_loss(y_val, p_val)
    })
print(pd.DataFrame(results).sort_values("val_auc", ascending=False))
~~~

Inspect whether nonlinear learners capture the data-generating structure. Do not assume XGBoost always wins.

## 8.49 Implement early stopping

~~~python
model = XGBClassifier(
    n_estimators=2000, learning_rate=0.03, max_depth=4,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=2, eval_metric="logloss",
    early_stopping_rounds=30, random_state=42
)
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False
)
print("Best iteration:", model.best_iteration)
print("Best score:", model.best_score)

import matplotlib.pyplot as plt

history = model.evals_result()
plt.plot(history["validation_0"]["logloss"], label="Training")
plt.plot(history["validation_1"]["logloss"], label="Validation")
plt.axvline(model.best_iteration, linestyle="--", label="Best iteration")
plt.xlabel("Boosting iteration")
plt.ylabel("Log loss")
plt.legend()
plt.show()
~~~

The last evaluation set is the validation set used for early stopping in this configuration. 2,000 is the maximum rounds, not the chosen size. Check the installed XGBoost version for exact interface and prediction behavior.

## 8.50 Hyperparameter tuning strategy

First establish baselines. Then tune structure (depth, minimum child weight), randomness and penalties, and learning rate together with early stopping. Finally evaluate on an untouched test set.

~~~python
param_grid = {
    "max_depth": [2, 3, 5, 7],
    "min_child_weight": [1, 5, 20],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.1, 1, 10],
    "reg_alpha": [0, 0.1, 1]
}
~~~

There are $4\times3^5=972$ configurations. Random search or Bayesian optimization may be more efficient than an exhaustive grid. Use representative temporal splits, mature labels and point-in-time features in actual rider models.

## 8.51 Evaluate the final model

After choosing the model and hyperparameters, evaluate on the untouched test set. This example assumes the early-stopped XGBoost model above was selected before looking at test performance.

~~~python
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

p_test = model.predict_proba(X_test)[:, 1]
print("Test AUC:", roc_auc_score(y_test, p_test))
print("Test log loss:", log_loss(y_test, p_test))
print("Test Brier score:", brier_score_loss(y_test, p_test))
~~~

AUC measures ranking; log loss penalizes confidently incorrect probabilities; Brier score measures squared probability error. Calibration is especially important for expected-value decisions. Examine calibration plots and business slices as well.

## 8.52 Python challenges

- [ ] Reproduce the six-rider GBM without a boosting library.
- [ ] Compare learning rates 0.1, 0.5 and 1.
- [ ] Add features and inspect later correction trees.
- [ ] Compare logistic, forest, GBM and XGBoost.
- [ ] Plot training and validation loss by round.
- [ ] Vary maximum depth and explain bias versus variance.
- [ ] Increase reg_lambda and examine leaf shrinkage.
- [ ] Add noise features and inspect overfitting.
- [ ] Compare AUC, log loss and Brier score.
- [ ] Engineer the true interaction features for logistic regression and compare again.

The last challenge demonstrates how much of the tree-based advantage may arise from learning thresholds and interactions automatically.

# Part IX — Consolidation

## 8.53 Random forest versus GBM versus XGBoost

| Property | Random forest | Traditional GBM | XGBoost |
|---|---|---|---|
| Training | Independent | Sequential | Sequential |
| Aggregation | Average | Add corrections | Add corrections |
| Learning signal | Original outcomes | Negative gradients | Gradients and Hessians |
| Tree complexity | Often deep | Often shallow | Configurable |
| Learning rate | Not typical | Yes | Yes |
| Regularization | Tree constraints, sampling | Shrinkage, constraints, sampling | Explicit leaf penalties and other controls |
| Split objective | Impurity reduction | Gradient-target impurity | Regularized objective gain |
| Early stopping | Less central | Useful | Useful |
| Numerical scaling | Usually unnecessary | Usually unnecessary | Usually unnecessary |

Memorize the learning mechanism rather than individual parameter names.

## 8.54 Things to memorize

| Concept | Formula or takeaway |
|---|---|
| Boosting | Sequential weak learners improve an ensemble |
| Additive model | $F_m=F_{m-1}+\eta h_m$ |
| Pseudo-residual | $r=-\partial L/\partial F$ |
| Half-squared-error gradient/Hessian | $g=F-y,\ h=1$ |
| Logistic gradient/Hessian | $g=p-y,\ h=p(1-p)$ |
| Tree penalty | $\gamma T+\frac{\lambda}{2}\sum_jw_j^2$ |
| Optimal leaf weight | $w^*=-G/(H+\lambda)$ |
| Split gain | Child improvements minus parent improvement minus gamma |
| Shrinkage | Smaller corrections usually require more rounds |
| Early stopping | Select rounds with validation |
| Product DS | Prediction quality is not intervention value |

## 8.55 Common misconceptions

- Random forests do not train sequential corrections like boosting.
- Correction trees do not independently predict the original target.
- Ordinary residuals equal negative gradients only for particular losses.
- XGBoost is not just a faster implementation: it uses a regularized second-order objective.
- Shallow trees combined into a large ensemble can still overfit.
- A smaller learning rate can underfit if rounds are insufficient.
- Minimum child weight measures Hessian sum, not always row count.
- SHAP is predictive attribution, not causal impact.
- Categorical feature support depends on configuration.
- AUC alone does not choose a coupon policy.

## 8.56 Interview question bank

Original interview-style questions, not attributed to a specific employer.

<details><summary>1. Explain boosting without ML jargon.</summary>

Start with a rough prediction, train a small model to correct mistakes, then repeat. Add the corrections.

</details>
<details><summary>2. Random forest versus boosting?</summary>

Forests average independent, diverse trees. Boosting trains sequential corrections.

</details>
<details><summary>3. Why gradient boosting?</summary>

The next correction approximates a negative gradient in prediction-function space. For squared error it equals the residual.

</details>
<details><summary>4. Why regression trees for classification?</summary>

Gradients and leaf scores are continuous, despite binary outcomes.

</details>
<details><summary>5. Why log-odds space?</summary>

Unbounded additive raw scores map through sigmoid to valid probabilities.

</details>
<details><summary>6. Derive binary cross-entropy gradient.</summary>

Chain rule: probability derivative is (p−y)/(p(1−p)); sigmoid derivative is p(1−p). The product is p−y.

</details>
<details><summary>7. What does XGBoost add?</summary>

Regularized objective, systematic second-order approximation, analytical leaf scores and split gains, efficient tree construction.

</details>
<details><summary>8. Derive the optimal leaf weight.</summary>

Differentiate the leaf quadratic and set to zero, yielding −G/(H+lambda).

</details>
<details><summary>9. Gamma versus lambda?</summary>

Gamma penalizes additional leaves; lambda shrinks leaf scores.

</details>
<details><summary>10. Why small learning rate with many trees?</summary>

Gradual corrections may improve generalization, at greater training cost.

</details>
<details><summary>11. Diagnose boosted-tree overfitting.</summary>

Inspect representative training-validation gaps and learning curves; consider depth, shrinkage, penalties, sampling and early stopping.

</details>
<details><summary>12. Evaluate a Lyft coupon allocation model.</summary>

Use point-in-time features, mature labels, temporal splits, calibration, ranking metrics, business slices and causal or experimental policy-value evaluation. Propensity alone is insufficient.

</details>

## 8.57 Final knowledge checkpoint

Try answering before expanding the answers.

<details><summary>1. What does tree two learn in squared-error GBM?</summary>

Residuals remaining after the previous correction.

</details>
<details><summary>2. Actual outcome eight, prediction five: negative gradient?</summary>

3.

</details>
<details><summary>3. Current prediction five, correction four, learning rate 0.1: new prediction?</summary>

5.4.

</details>
<details><summary>4. Positive prevalence 50%: optimal initial raw score?</summary>

Zero, since log-odds is ln(1).

</details>
<details><summary>5. Actual class one, predicted probability 0.2: negative logistic gradient?</summary>

0.8.

</details>
<details><summary>6. Logistic Hessian at probability 0.5?</summary>

0.25.

</details>
<details><summary>7. G = −12, H = 4, lambda = 2: optimal leaf weight?</summary>

2.

</details>
<details><summary>8. What happens when gamma increases?</summary>

Additional splits require greater improvement.

</details>
<details><summary>9. Training loss decreases while validation loss increases. What now?</summary>

Investigate overfitting; use early stopping and other regularization.

</details>
<details><summary>10. Gradient versus Hessian?</summary>

Slope versus curvature.

</details>
<details><summary>11. A rider has 80% predicted return probability. Should they receive a large coupon?</summary>

Not necessarily: incremental response and cost are unknown.

</details>
<details><summary>12. Are SHAP values causal effects?</summary>

No. They attribute fitted predictions, not identified intervention effects.

</details>

---

## Next — Lesson 9: Features, Model Evaluation & Decision Making

We now understand regression, optimization, validation, regularization, trees and boosting. But a model with AUC 0.85 is not automatically a better product policy. Which users should receive an intervention? Are predicted probabilities reliable? How should we select a threshold?

Lesson 9 explores confusion matrices, precision, recall, ROC-AUC, PR-AUC, calibration, threshold utility, feature engineering and class imbalance, preparing us for causal ML in Lesson 10.

[Continue to Lesson 9](Lesson09_Model_Evaluation.md)

*Independent teaching notes inspired by the ML course progression and extended for Product DS. All business examples are hypothetical. Interactive labs from chat have been adapted to static figures, equations, tables and exercises. The Python examples are instructional.*
