# Lesson 04 — Loss Functions, Gradient Descent & Optimization

> **Course level:** Experienced Product/Decision DS · **Suggested study:** 35–50 minutes + lab  
> **Learning sequence:** Motivation → intuition → equations → hand calculation → optimization diagnostics → Product DS application → Python lab → interview practice.

## Start here — What does it mean to train a model?

<img src="assets/first_principles_04.svg" width="700" alt="What does it mean to train a model?">

Imagine predicting a rider's weekly rides using only one number: their previous weekly rides. A model is a rule that transforms an input into a prediction. A parameter is a number inside that rule that we can change. A loss tells us how wrong one prediction is; a cost aggregates losses across the training data. Optimization is the process of finding parameters that make that cost small.

| Actual rides | Prediction | Error (prediction − actual) | Squared error |
|---:|---:|---:|---:|
| 2 | 3 | 1 | 1 |
| 4 | 3 | -1 | 1 |
| 6 | 3 | -3 | 9 |

The mean squared error is 11/3 = 3.67. Why square? Positive and negative errors otherwise cancel, and large mistakes receive extra weight. The factor 1/2 in half-MSE is merely a mathematical convenience: it cancels the 2 when differentiating.

A derivative is a local slope: it tells us how quickly cost changes when a parameter changes. A positive derivative means moving left reduces cost; a negative derivative means moving right reduces cost. The learning rate controls how far we move. With cost J(w) = (w − 3)², start at w = 0. The slope is −6. With learning rate 0.25, the next value is 0 − 0.25(−6) = 1.5. Repeat: the slope is now −3, so the next value is 2.25. Notice that the steps naturally shrink near the minimum.

For classification, a probability is not a ride count. If a rider activates, predicting 0.9 is better than predicting 0.1. Log loss gives these predictions penalties of approximately 0.105 and 2.303 respectively. It punishes confident mistakes heavily. A logarithm converts multiplication into addition, which also explains why maximizing the likelihood of independent observations corresponds to minimizing negative log likelihood.

**Check yourself:** If the slope is +4 and the learning rate is 0.1, what is the next parameter starting from 2? Answer: 1.6.

---


## Where this fits

In Lessons 2 and 3 you fitted linear and logistic regression. Both make predictions using parameters; **a learning algorithm must also define what makes one set of parameters better than another**. That definition is the *objective function*. Optimization then searches for parameters minimizing it.

By the end, you should be able to derive a gradient, implement gradient descent from scratch, explain logistic cross-entropy, diagnose divergence, and distinguish a statistically valid objective from a product-appropriate decision criterion.

## 4.1 Model, loss, cost, optimizer: four distinct objects

For a training set $\{(x^{(i)},y^{(i)})\}_{i=1}^m$:

| Element | Question answered | Example |
|---|---|---|
| Hypothesis/model $f_\theta(x)$ | What do we predict? | Rider's predicted 30-day bookings |
| Per-example loss $\ell(y,\hat y)$ | How wrong is this prediction? | Squared error |
| Cost/objective $J(\theta)$ | How bad is the model overall? | Average training loss + regularization |
| Optimization algorithm | How do parameters improve? | Gradient descent, L-BFGS |

The general problem is

$$
\boxed{\theta^*=\underset{\theta}{\arg\min}\ J(\theta)}.
$$

Here $\theta$ is a vector containing unknown parameters; $J$ maps candidate parameters to a numerical cost; $\arg\min$ returns the **parameter choice**, whereas $\min_\theta J(\theta)$ returns the minimum **cost**.

**Hand calculation:** If $J(\theta)=(\theta-3)^2+1$, then $J(0)=10$, $J(2)=2$, and $J(3)=1$. Hence $\theta^*=3$ while the minimum cost is 1.

> **Memorize:** Parameters are the *answer to the optimization*; the loss value measures *how good that answer is*.

## 4.2 Squared-error loss: why linear regression uses it

For $m$ observations and $n$ features, a linear model predicts

$$
f_{\mathbf w,b}(\mathbf x^{(i)})=\mathbf w^\top\mathbf x^{(i)}+b =\sum_{j=1}^{n}w_jx_j^{(i)}+b.
$$

Here $w_j$ is the coefficient of feature $j$, $x_j^{(i)}$ its value for observation $i$, and $b$ the intercept. A standard Andrew Ng-style convention defines the cost

$$
\boxed{J(\mathbf w,b)=\frac{1}{2m}\sum_{i=1}^{m} (f_{\mathbf w,b}(\mathbf x^{(i)})-y^{(i)})^2}.
$$

The factor $1/2$ is a convenience: differentiation cancels the 2. It **does not** change the minimizing parameters. Some libraries report MSE with $1/m$ instead.

If actual bookings are $(2,5,8)$ and predictions are $(3,4,6)$, residuals (prediction minus actual) are $(1,-1,-2)$. Sum of squared errors is 6, MSE is 2, and the half-MSE cost above equals 1.

**Why squared loss?** It is differentiable, convex in linear-model parameters, and strongly penalizes large misses. Under a Gaussian conditional-noise model with constant variance, minimizing squared error is also maximum likelihood estimation of the mean parameters.

**Limitation:** Bookings and spend are skewed and sometimes zero-inflated. Large outliers can dominate squared loss. Depending on the target and decisions, investigate MAE, Huber loss, count likelihoods, or transformed targets instead of choosing MSE automatically.

## 4.3 Derive the gradient instead of memorizing it

For one feature:

$$
J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}(wx^{(i)}+b-y^{(i)})^2.
$$

Define the error $e^{(i)}=wx^{(i)}+b-y^{(i)}$. Using the chain rule,

$$
\frac{\partial J}{\partial w} =\frac{1}{m}\sum_{i=1}^{m}e^{(i)}x^{(i)},\; \frac{\partial J}{\partial b} =\frac{1}{m}\sum_{i=1}^{m}e^{(i)}.
$$

**Interpretation:** A positive error means overprediction. If that observation also has a large positive feature value, it pushes the slope gradient upward, telling gradient descent to lower $w$.

For $m=2$, take $(x,y)=(1,2),(2,3)$ and initial $w=0,b=0$.

- Errors: $e^{(1)}=-2$, $e^{(2)}=-3$.
- Slope gradient: $[(-2)(1)+(-3)(2)]/2=-4$.
- Intercept gradient: $(-2-3)/2=-2.5$.
- With learning rate $\alpha=0.1$, **simultaneous** updates yield $w=0.4$ and $b=0.25$.

The next step must compute both new gradients using the *same* current parameter values, not update $w$ before calculating the gradient for $b$.

For many features, using a design matrix $X$ with rows $\mathbf x^{(i)\top}$ and $\mathbf e=X\mathbf w+b\mathbf1-\mathbf y$,

$$
\nabla_{\mathbf w}J=\frac{X^\top\mathbf e}{m}, \; \frac{\partial J}{\partial b}=\frac{\mathbf1^\top\mathbf e}{m}.
$$

This is why **vectorization** is so valuable in NumPy: operations on the full array replace slow explicit Python loops.

## 4.4 Gradient descent, geometry, and convergence

<img src="assets/gradient_descent.svg" width="700" alt="Correctly plotted quadratic loss curve and the sequential gradient descent iterates approaching theta equals three.">

The general update is

$$
\boxed{\theta^{(t+1)}=\theta^{(t)}-\alpha\nabla J(\theta^{(t)})}.
$$

$\nabla J$ is a vector of partial derivatives, pointing in the direction of greatest *local increase*; subtracting it moves downhill for sufficiently small $\alpha$.

~~~text
Cost J
  │    ● initial
  │     ╲
  │      ●
  │       ╲__ ● → ● optimum
  └────────────────── parameters θ
~~~

For $J(\theta)=(\theta-3)^2+1$, derivative $J'(\theta)=2(\theta-3)$. From $\theta_0=0$ with $\alpha=0.25$:

| Iteration | $\theta_t$ | $J(\theta_t)$ |
|---:|---:|---:|
| 0 | 0 | 10 |
| 1 | 1.5 | 3.25 |
| 2 | 2.25 | 1.5625 |
| 3 | 2.625 | 1.140625 |

A small learning rate makes slow progress; an overly large rate can oscillate or diverge. In the quadratic example, $\alpha>1$ causes divergence unless initialized exactly at 3; $\alpha=1$ oscillates without approaching it.

**How to debug a learning algorithm:**
1. Plot cost versus iteration; it should usually decrease for full-batch gradient descent with an appropriate rate.
2. Print gradient norms; exploding gradients suggest instability, vanishing gradients may indicate flat regions.
3. Check feature magnitudes and parameter initialization.
4. Verify the gradient numerically before blaming optimization.

A finite-difference gradient check for parameter $\theta_j$ is

$$
\frac{\partial J}{\partial\theta_j} \approx\frac{J(\theta+h\mathbf e_j)-J(\theta-h\mathbf e_j)}{2h},
$$

where $\mathbf e_j$ is a unit vector and $h$ is a small perturbation, such as $10^{-5}$. This is a **debugging check**, not a preferred training algorithm.

## 4.5 Feature scaling and efficient optimization

A narrow elongated cost contour makes gradient descent zig-zag. When one feature is measured in dollars and another in percentages, the numerical conditioning can become poor.

A common standardization is

$$
z_j=\frac{x_j-\mu_j}{s_j},
$$

where $\mu_j$ and $s_j$ are the training mean and standard deviation for feature $j$. Fit these quantities **on training data only** and reuse them for validation and inference.

| Method | Uses | Typical trade-off |
|---|---|---|
| Batch gradient descent | All $m$ rows per step | Stable gradient, expensive for huge data |
| Stochastic gradient descent | One row per step | Fast noisy updates |
| Mini-batch gradient descent | $B$ rows | Practical compute/noise balance |
| L-BFGS / Newton-type | Curvature estimates | Often good for moderate convex problems |
| Adam | Adaptive first/second moments | Common in neural networks; needs tuning |

Linear regression with squared loss is convex in $\mathbf w,b$. Logistic regression with cross-entropy and linear logits is convex too, although separability without regularization can prevent a finite minimizer. Neural network optimization is generally nonconvex.

## 4.6 Why logistic regression needs cross-entropy

Logistic regression predicts $p^{(i)}=\sigma(\mathbf w^\top\mathbf x^{(i)}+b)$ with $\sigma(z)=1/(1+e^{-z})$. Its per-example binary cross-entropy is

$$
\ell(y,p)=-[y\log p+(1-y)\log(1-p)].
$$

If $y=1$ and $p=0.9$, loss is $-\log(0.9)\approx0.105$; predicting $p=0.1$ costs $-\log(0.1)\approx2.303$. A confidently wrong prediction is penalized strongly.

For the average cross-entropy over $m$ independent labeled examples:

$$
J(\mathbf w,b)=-\frac1m\sum_{i=1}^m [y^{(i)}\log p^{(i)}+(1-y^{(i)})\log(1-p^{(i)})].
$$

This comes from the **Bernoulli likelihood**, not an arbitrary preference for logarithms. Differentiating through the sigmoid gives the elegant gradient

$$
\frac{\partial J}{\partial w_j}=\frac1m\sum_i(p^{(i)}-y^{(i)})x_j^{(i)}, \; \frac{\partial J}{\partial b}=\frac1m\sum_i(p^{(i)}-y^{(i)}).
$$

The formulas resemble linear regression, but the prediction errors now use *probabilities*. In numerical code, use stable "loss from logits" implementations or clipping; naive $\log(0)$ causes infinities.

## 4.7 Beyond training loss: regularization and decision value

The optimization objective can include a penalty:

$$
J_{\text{total}}(\theta)=J_{\text{data}}(\theta)+\lambda\Omega(\theta).
$$

$\Omega$ discourages complexity and $\lambda\ge0$ controls its strength. We will derive this properly in Lesson 06.

At Lyft, a cross-entropy-optimized model may rank likely coupon redeemers accurately. That does **not** establish a coupon's causal incrementality or maximize bookings per coupon dollar. **Prediction loss, statistical calibration, and business policy value are different criteria.**

## 4.8 Hands-on: gradient descent from scratch

~~~python
import numpy as np

x = np.array([1., 2., 3., 4.])
y = np.array([2., 3., 4., 5.])
w, b, lr = 0., 0., 0.05
history = []

for step in range(300):
    err = w * x + b - y
    cost = (err @ err) / (2 * len(x))
    dw = np.mean(err * x)
    db = np.mean(err)
    history.append(cost)
    w_new = w - lr * dw
    b_new = b - lr * db
    w, b = w_new, b_new

print("w,b:", w, b, "cost:", history[-1])
# Extension: graph history and compare lr=0.005, 0.05 and 0.5.
# Extension: finite-difference-check dw and db.
~~~

Expected limiting solution is $w=1,b=1$; the exact 300-step values depend on step size and conditioning.

**Challenge:** Make the observations noisy and add a single large outlier. Compare MSE with MAE. Which has greater sensitivity to that outlier, and why?

## 4.9 Interview corner — answer before revealing

1. **Why is the cost often divided by $2m$?** Because its derivative becomes cleaner; the scaling leaves the optimizer's minimizer unchanged.
2. **Why does a convex cost matter?** Every local minimum is global; this does not by itself guarantee finite optimizer convergence or a unique minimum.
3. **Why is logistic cross-entropy preferred to square loss for standard logistic regression?** It matches the Bernoulli probabilistic model and produces a convex objective for linear logits.
4. **How would you debug training loss that suddenly becomes NaN?** Inspect step size, feature scales, extreme logits, invalid logarithms, data types, missing values, and gradient magnitudes.
5. **Do minimum training loss and best targeting policy coincide?** No. Predictive fit does not encode treatment effects, costs, or capacity.

### Memorize

**Cost $\neq$ optimization $\neq$ business value.** Remember the chain rule for the OLS gradient, the gradient update, why the factor $1/2$ appears, and why logistic regression uses log loss.

### Transition to Lesson 05

Even if optimization perfectly minimizes training loss, a model may perform badly on new riders or in a future product release. [Next: Model validation →](Lesson05_Model_Validation.md)

---
**Further reading:** [Andrew Ng / DeepLearning.AI Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction). This is an original companion explanation, not reproduced course material.