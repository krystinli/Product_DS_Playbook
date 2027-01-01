# Lesson 4 — Loss Functions & Gradient Descent

**Machine Learning 101 · Mathematical foundations · 20–30 minutes**

## Study progress checklist

Check off each section as you finish it. Click any section title to jump directly to it. To save your progress, edit this Markdown file and commit the checkbox changes (`[ ]` → `[x]`).

- [ ] [4.1 The three building blocks of machine learning](#41-the-three-building-blocks-of-machine-learning)
- [ ] [4.2 Let's train a tiny model from scratch](#42-lets-train-a-tiny-model-from-scratch)
- [ ] [4.3 What is a loss function?](#43-what-is-a-loss-function)
- [ ] [4.4 Visualizing the cost function](#44-visualizing-the-cost-function)
- [ ] [4.5 What is a gradient?](#45-what-is-a-gradient)
- [ ] [4.6 Gradient descent: the learning algorithm](#46-gradient-descent-the-learning-algorithm)
- [ ] [4.7 The learning rate](#47-the-learning-rate)
- [ ] [4.8 What if we have multiple features?](#48-what-if-we-have-multiple-features)
- [ ] [4.9 Why feature scaling matters](#49-why-feature-scaling-matters)
- [ ] [4.10 How does logistic regression learn?](#410-how-does-logistic-regression-learn)
- [ ] [4.11 Do we always need gradient descent?](#411-do-we-always-need-gradient-descent)
- [ ] [4.12 What happens with millions of observations?](#412-what-happens-with-millions-of-observations)
- [ ] [4.13 Convex versus non-convex optimization](#413-convex-versus-non-convex-optimization)
- [ ] [4.14 Hands-on Python: implement gradient descent yourself](#414-hands-on-python-implement-gradient-descent-yourself)
- [ ] [4.15 Things to memorize](#415-things-to-memorize)
- [ ] [4.16 Interview preparation](#416-interview-preparation)
- [ ] [4.17 Knowledge checkpoint](#417-knowledge-checkpoint)

---

In Lessons 2 and 3, we learned how linear regression predicts continuous outcomes and how logistic regression predicts probabilities.

But we left one fundamental question unanswered: **How does a machine actually learn the best coefficients?**

When we run \`model.fit(X, y)\` in Python, what is happening behind the scenes? Today we'll open that black box.

## 4.1 The three building blocks of machine learning

Almost every supervised learning algorithm consists of three components.

<img src="assets/lesson04_training_loop.svg" width="700" alt="The training loop: model makes predictions, loss measures mistakes, optimizer adjusts weights, and the cycle repeats.">

Imagine we're building a model at Lyft to predict a rider's future ride frequency.

| Component | Purpose | Example |
|---|---|---|
| Model | How do we predict? | Linear regression |
| Loss function | How wrong are we? | Squared error |
| Optimizer | How do we improve? | Gradient descent |

These are separate components. We can change the optimizer without necessarily changing the model or loss function. This distinction becomes increasingly important when we move into gradient boosting and neural networks.

## 4.2 Let's train a tiny model from scratch

Imagine we have three Lyft riders. We want to predict their rides next week based on rides last week.

| Rider | Last week (\`x\`) | Next week (\`y\`) |
|---|---:|---:|
| A | 1 | 2 |
| B | 2 | 4 |
| C | 3 | 6 |

<img src="assets/lesson04_three_riders.svg" width="700" alt="Three rider observations: (1,2), (2,4), and (3,6), lying on a line with slope two.">

To keep things simple, our model has only one parameter, $w$, and no intercept.

$$
\hat y=wx
$$

We can see that the ideal coefficient is 2. But imagine the computer doesn't know that. It starts with an initial guess of $w=0$. The model makes its first predictions.

| Rider | Actual | Predicted | Error (prediction minus actual) |
|---|---:|---:|---:|
| A | 2 | 0 | −2 |
| B | 4 | 0 | −4 |
| C | 6 | 0 | −6 |

Our model is terrible right now. But how do we communicate that to the computer mathematically? We need a **loss function**.

## 4.3 What is a loss function?

A loss function converts a prediction mistake into a numerical penalty. For linear regression, a common choice is squared error:

$$
L(y,\hat y)=(y-\hat y)^2
$$

Here, $y$ is the actual outcome, $\hat y$ the prediction and $L$ the penalty.

Why square the error? Positive and negative errors cannot cancel, and large mistakes receive a bigger penalty.

<img src="assets/lesson04_loss_comparison.svg" width="700" alt="Squared error rises quadratically with prediction error while absolute error rises linearly.">

| Prediction mistake | Absolute error | Squared error |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 2 | 4 |
| 3 | 3 | 9 |
| 10 | 10 | 100 |

This explains why ordinary least squares is sensitive to outliers.

### Loss versus cost

A useful distinction is that **loss** refers to one observation, **cost** aggregates losses across the dataset, and **objective** can also include regularization penalties.

Andrew Ng commonly uses this cost function for linear regression:

$$
J(w)=\frac{1}{2m}\sum_{i=1}^{m}(wx^{(i)}-y^{(i)})^2
$$

| Symbol | Meaning |
|---|---|
| $J(w)$ | Total cost at coefficient $w$ |
| $m$ | Number of training observations |
| $i$ | Observation index |
| $x^{(i)}$ | Input for observation $i$ |
| $y^{(i)}$ | Actual outcome for observation $i$ |
| $wx^{(i)}$ | Predicted outcome |
| $\sum$ | Add the losses across observations |

The factor $1/m$ averages over riders. The extra factor $1/2$ makes differentiation cleaner, without changing the optimal coefficient.

For our initial model, with $w=0$:

$$
J(0)=\frac{1}{6}\left[(0-2)^2+(0-4)^2+(0-6)^2\right]
$$

$$
=\frac{4+16+36}{6}\approx9.33
$$

Now we have a number describing how bad the model is. But what should we change?

## 4.4 Visualizing the cost function

Try several coefficients and calculate the corresponding cost:

| Coefficient $w$ | Cost $J(w)$ |
|---:|---:|
| 0 | 9.33 |
| 0.5 | 5.25 |
| 1 | 2.33 |
| 1.5 | 0.58 |
| 2 | 0 |
| 2.5 | 0.58 |
| 3 | 2.33 |
| 4 | 9.33 |

<img src="assets/lesson04_cost_space.svg" width="700" alt="Prediction space shows three data points and a fitted line; cost space shows a quadratic objective minimized at w equals two.">

There are **two different spaces**:

- **Prediction space** shows how well the model fits observations.
- **Cost space** shows how good or bad each possible model is.

Gradient descent operates in cost space. It searches for the coefficient yielding the lowest cost.

$$
w^*=\arg\min_w J(w)
$$

Read this as: find the value of $w$ that minimizes $J(w)$.

The **minimum** is the lowest cost; the **argmin** is the parameter value at which we achieve it.

$$
\min_w J(w)=0
$$

$$
\arg\min_w J(w)=2
$$

### Quick experiment

Move through $w=0,1,1.5,2,3$ by hand. What happens to cost as you approach 2? What happens after you pass 2? You should see a bowl-shaped curve whose lowest point is at 2.

## 4.5 What is a gradient?

Before learning gradient descent, let's understand the calculus behind it.

Imagine standing on a hill. You want to reach the bottom, but can only see the slope immediately around you. The slope tells you which direction is downhill.

<img src="assets/lesson04_slope_directions.svg" width="700" alt="Quadratic valley: negative derivative on the left, zero derivative at the minimum, and positive derivative on the right.">

In calculus, a derivative measures how quickly a function changes when we change its input:

$$
\frac{dJ}{dw}
$$

This expression asks: **If I increase $w$ by a tiny amount, how does the cost change?**

| Derivative | Meaning | To reduce cost |
|---|---|---|
| Negative | Cost decreases as $w$ increases | Increase $w$ |
| Positive | Cost increases as $w$ increases | Decrease $w$ |
| Zero | Locally flat | No first-order update |

With multiple parameters, a **gradient** collects the partial derivatives into a vector. For now, we'll keep one coefficient.

## 4.6 Gradient descent: the learning algorithm

We now know how to measure mistakes and determine which direction reduces them.

Gradient descent combines these ideas:

$$
w:=w-\alpha\frac{dJ}{dw}
$$

- $w$: current coefficient.
- $\alpha$: **learning rate**, controlling step size.
- $dJ/dw$: slope of the cost at our current position.
- $:=$: update the stored value.

The minus sign is important: the gradient points toward increasing cost, so we move in the opposite direction.

### Deriving the gradient

Recall:

$$
J(w)=\frac{1}{2m}\sum_{i=1}^{m}(wx^{(i)}-y^{(i)})^2
$$

Using the chain rule:

$$
\frac{d}{dw}(wx-y)^2=2(wx-y)x
$$

The factor $2(wx-y)$ comes from differentiating the square; the additional $x$ comes from differentiating the expression inside the square.

Therefore:

$$
\frac{dJ}{dw}=\frac{1}{m}\sum_{i=1}^{m}(wx^{(i)}-y^{(i)})x^{(i)}
$$

Notice how the factor of 2 cancels with the one-half in the cost.

### Training iteration 1

Start with $w=0$ and $\alpha=0.1$.

$$
\frac{dJ}{dw}=\frac{(-2)(1)+(-4)(2)+(-6)(3)}{3}=-\frac{28}{3}\approx-9.33
$$

The negative gradient says to increase $w$:

$$
w_{\mathrm{new}}=0-0.1(-9.33)\approx0.9333
$$

The machine has just learned something: it measured mistakes and moved its coefficient in the right direction.

### Training iteration 2

Using the new coefficient, compute the gradient again:

$$
\frac{dJ}{dw}\approx-4.9778
$$

$$
w_{\mathrm{new}}=0.9333-0.1(-4.9778)\approx1.4311
$$

We are closer to the optimum of 2.

<img src="assets/lesson04_gradient_steps.svg" width="700" alt="Five successive gradient descent steps approaching the minimum of the cost curve at w equals two.">

| Iteration | Coefficient $w$ | Cost $J(w)$ |
|---:|---:|---:|
| 0 | 0.0000 | 9.3333 |
| 1 | 0.9333 | 2.6548 |
| 2 | 1.4311 | 0.7552 |
| 3 | 1.6966 | 0.2148 |
| 4 | 1.8382 | 0.0611 |
| 5 | 1.9137 | 0.0174 |

Even with a constant learning rate, steps naturally become smaller near the minimum because the gradient becomes smaller.

## 4.7 The learning rate

The learning rate controls how aggressively the model updates its parameters. Imagine three people walking down a hill: one takes tiny steps, another reasonable steps, and the third enormous leaps.

<img src="assets/lesson04_learning_rates.svg" width="700" alt="Three objective-versus-iteration curves: small learning rate decreases slowly, appropriate rate converges, excessive rate diverges.">

| Learning rate | Behavior |
|---|---|
| Too small | Slow learning |
| Appropriate | Converges toward a minimum |
| Too large | Overshoots, oscillates or diverges |

**Try it yourself:** For our three-rider model, compare $\alpha=0.01$, $0.1$ and $0.45$. Starting at $w=0$, update repeatedly using the gradient formula. With $0.45$, the coefficient jumps across the optimum and farther away.

Plotting training cost against iteration is a practical debugging technique. If loss grows or becomes nonfinite, check the learning rate, gradient signs, feature scales and data.

## 4.8 What if we have multiple features?

A realistic Lyft activation model might include days since signup, price-check history, payment status and acquisition channel.

$$
\hat y=w_1x_1+w_2x_2+\cdots+w_nx_n+b
$$

Represent the coefficients as a vector:

$$
\mathbf w=\begin{bmatrix}w_1\\w_2\\\vdots\\w_n\end{bmatrix}
$$

And the gradient as a vector of partial derivatives:

$$
\nabla_{\mathbf w}J=\begin{bmatrix}\frac{\partial J}{\partial w_1}\\\frac{\partial J}{\partial w_2}\\\vdots\\\frac{\partial J}{\partial w_n}\end{bmatrix}
$$

The symbol $\partial$ means a **partial derivative**: how cost changes with one coefficient while the other coefficients are fixed.

<img src="assets/lesson04_cost_contours.svg" width="700" alt="Elliptical contours of equal cost for two coefficients, with gradient descent approaching the minimum.">

The update generalizes naturally:

$$
\mathbf w:=\mathbf w-\alpha\nabla_{\mathbf w}J
$$

Each coefficient receives an update based on its partial derivative. Importantly, gradients for all coefficients must be calculated from the **same current parameter values** before the update.

The core idea stays the same whether we have two coefficients or billions.

## 4.9 Why feature scaling matters

Imagine two input features:

| Feature | Typical range |
|---|---:|
| Weekly ride frequency | 0–20 |
| Annual bookings | $0–$20,000 |

Different numerical scales can create a badly conditioned cost surface, steep in one parameter direction but shallow in another.

<img src="assets/lesson04_feature_scaling.svg" width="700" alt="Before scaling, elongated contours create zigzag optimization; after scaling, more circular contours permit direct progress.">

A common solution is **standardization**:

$$
x_{\mathrm{scaled}}=\frac{x-\mu}{\sigma}
$$

Here $\mu$ is the training mean and $\sigma$ the training standard deviation.

Suppose annual bookings are $1,500, the mean $1,000 and the standard deviation $500$:

$$
x_{\mathrm{scaled}}=\frac{1500-1000}{500}=1
$$

The rider is one standard deviation above average.

Scaling often improves optimization for regression, neural networks and distance-based methods such as K-means. Fit the scaler on **training data only**, then apply it to validation and test data.

## 4.10 How does logistic regression learn?

Now connect this lesson to Lesson 3.

Linear regression predicts:

$$
\hat y=wx+b
$$

Logistic regression transforms the linear score into a probability:

$$
z=wx+b
$$

$$
\hat p=\frac{1}{1+e^{-z}}
$$

The learning framework remains the same, but the prediction and loss functions change.

<img src="assets/lesson04_linear_logistic.svg" width="700" alt="Linear regression predicts a continuous response using squared error; logistic regression predicts a probability using sigmoid and cross-entropy.">

### Why a different loss function?

If a rider activates, we want a high predicted probability. If they do not, we want a low one. Binary cross-entropy (log loss) is

$$
L(y,p)=-[y\ln p+(1-y)\ln(1-p)]
$$

For an activated rider ($y=1$):

$$
L=-\ln p
$$

For one who does not activate ($y=0$):

$$
L=-\ln(1-p)
$$

Only one term contributes for each observation.

| Actual outcome | Predicted activation probability | Log loss |
|---|---:|---:|
| Activated ($y=1$) | 0.9 | 0.105 |
| Activated ($y=1$) | 0.1 | 2.303 |
| Not activated ($y=0$) | 0.1 | 0.105 |
| Not activated ($y=0$) | 0.9 | 2.303 |

**Try it:** Calculate $-\ln(0.01)$. Why is a confidently incorrect 1% prediction penalized so heavily if the rider actually activates?

### An elegant connection

For logistic regression with cross-entropy, the gradient with respect to coefficient $w_j$ is

$$
\frac{\partial J}{\partial w_j}=\frac{1}{m}\sum_{i=1}^{m}(\hat p^{(i)}-y^{(i)})x_j^{(i)}
$$

Compare the linear-regression gradient:

$$
\frac{\partial J}{\partial w_j}=\frac{1}{m}\sum_{i=1}^{m}(\hat y^{(i)}-y^{(i)})x_j^{(i)}
$$

The structures are almost identical. What differs is how predictions are generated and how error is measured.

## 4.11 Do we always need gradient descent?

No. Two broad approaches are **analytical solutions** and **numerical optimization**.

### Analytical solutions

Under appropriate rank conditions, least squares has a closed-form solution:

$$
\hat{\mathbf w}=(X^\top X)^{-1}X^\top\mathbf y
$$

Here $X$ is the feature matrix, $\mathbf y$ the target vector, and $X^\top$ the transpose of $X$. In practice, algorithms usually use QR or SVD rather than explicitly forming an inverse.

### Numerical optimization

Iteratively improve the parameters rather than solving directly. Logistic regression generally does not have a closed-form coefficient solution and uses algorithms such as gradient descent, Newton's method or L-BFGS.

| Model | Typical optimization |
|---|---|
| Ordinary least squares | Linear algebra or gradient-based |
| Logistic regression | Numerical |
| Ridge regression | Linear algebra or numerical |
| Lasso regression | Coordinate descent or related iterative methods |
| Neural networks | Gradient-based |

This is why different scikit-learn models expose different solver options.

## 4.12 What happens with millions of observations?

Our tiny example uses all three riders to compute every update. This is **batch gradient descent**.

For datasets with millions of rows, using every observation before each update can be expensive.

<img src="assets/lesson04_batch_types.svg" width="700" alt="Batch gradient descent uses all observations per update, stochastic uses one, and mini-batch uses a subset.">

| Method | Data used per update | Main trade-off |
|---|---|---|
| Batch gradient descent | All observations | Accurate gradient, expensive updates |
| Stochastic gradient descent | One observation | Cheap, noisy |
| Mini-batch gradient descent | A small subset | Balances efficiency and noise |

An **epoch** is one full pass through the training data. With one million observations and a mini-batch size of 1,000, there are 1,000 parameter updates per epoch, assuming the data are processed once in full.

Modern neural network training often uses mini-batches and optimizers such as SGD with momentum or Adam.

## 4.13 Convex versus non-convex optimization

The ordinary linear regression cost curve is bowl-shaped. Not all ML cost landscapes are so simple.

<img src="assets/lesson04_convexity.svg" width="700" alt="A convex objective has no suboptimal local minima; a non-convex objective may have several local minima.">

A **local minimum** is better than nearby solutions. A **global minimum** is the best solution across the entire parameter space.

For a differentiable convex objective, any local minimum is global. With appropriate conditions and step sizes, gradient descent can converge to an optimum. Neural network objectives are generally non-convex, so initialization and optimization choices matter.

## 4.14 Hands-on Python: implement gradient descent yourself

Before relying on scikit-learn, build the learning algorithm with NumPy:

~~~python
import numpy as np

# Training data
x = np.array([1, 2, 3])
y = np.array([2, 4, 6])

# Initialize parameters
w = 0.0
alpha = 0.1
m = len(x)

for i in range(20):
    # 1. Make predictions
    y_hat = w * x

    # 2. Calculate mistakes
    error = y_hat - y

    # 3. Calculate cost
    cost = np.sum(error ** 2) / (2 * m)

    # 4. Calculate gradient
    gradient = np.mean(error * x)

    print(i, round(w, 4), round(cost, 4))

    # 5. Update coefficient
    w = w - alpha * gradient
~~~

This is the essence of model training.

**Challenge A:** Change the learning rate to \`0.01\`, \`0.1\` and \`0.45\`. Explain the behavior.

**Challenge B:** Change the targets to \`[3, 6, 9]\`. Can the algorithm discover the new slope?

**Challenge C:** Plot cost against iteration using Matplotlib.

## 4.15 Things to memorize

| Concept | Equation | Meaning |
|---|---|---|
| Optimization objective | $\theta^*=\arg\min_\theta J(\theta)$ | Find parameters minimizing objective |
| Linear regression cost | $J=\frac{1}{2m}\sum_i(\hat y^{(i)}-y^{(i)})^2$ | Half-mean-squared error |
| Gradient descent | $\theta:=\theta-\alpha\nabla_\theta J$ | Move opposite the gradient |
| Binary cross-entropy | $L=-[y\ln p+(1-y)\ln(1-p)]$ | Penalize incorrect probabilities |
| Standardization | $x'=(x-\mu)/\sigma$ | Put features on comparable scales |

**Core distinction:** **Model ≠ Loss function ≠ Optimizer**. What we predict, how we measure mistakes, and how we improve the model are different things.

## 4.16 Interview preparation

These are original interview-style questions—not verified questions from a specific employer.

1. **Why subtract the gradient?** It points in the direction of steepest local increase in cost; subtracting moves downhill.
2. **Why scale features?** Very different scales can produce poorly conditioned objectives, slowing convergence.
3. **Why no ordinary OLS-style closed form for logistic regression?** The sigmoid-based likelihood produces nonlinear parameter equations.
4. **Epoch versus iteration?** One full data pass versus one parameter update.
5. **Training loss rises repeatedly: what do you inspect?** Learning rate, gradient computation, update direction, feature scaling and numerical stability.
6. **Does zero gradient guarantee global optimum?** No. A stationary point may be a local minimum, maximum or saddle. For a differentiable convex function, a stationary point is a global minimum.

## 4.17 Knowledge checkpoint

**1.** If the current coefficient is 2, gradient −4 and learning rate 0.1, what's next?  
**Answer:** $2-0.1(-4)=2.4$.

**2.** Why do steps shrink near the quadratic minimum with constant learning rate?  
**Answer:** The gradient approaches zero.

**3.** A rider actually activates. Which probability produces larger log loss: 0.99 or 0.01?  
**Answer:** 0.01, because $-\ln(0.01)$ is large.

**4.** With 10,000 observations and mini-batches of 100, how many updates per epoch?  
**Answer:** 100.

**5.** Can linear regression, logistic regression and neural networks all use gradient-based optimizers?  
**Answer:** Yes.

---

## Next — Lesson 5: Model Validation, Bias & Variance

Today we learned how to reduce error **on the data used for training**. But what if a model becomes *too good* at memorizing that data?

<img src="assets/lesson04_next_overfitting.svg" width="700" alt="Underfitting, appropriate fit and overfitting curves drawn through a sample of data points.">

Imagine an activation model with excellent historical fit but terrible predictions on next month's signups. In [Lesson 5](Lesson05_Model_Validation.md), we'll learn to diagnose why and choose between collecting data, adding features, simplifying the model and regularizing it.

*This Markdown version preserves the full educational sequence of the interactive chat lesson. Static diagrams replace the interactive controls and the knowledge check includes written answers.*
