# Lesson 04 — Loss functions and optimization

## From regression to learning

In linear regression we predicted a continuous outcome; in logistic regression we predicted a probability. Both require a way to judge predictions and adjust parameters. The loss defines what good means; optimization determines how to get there.

### 4.1 Objective functions

$$\theta^*=\arg\min_\theta J(\theta)$$

Here $\theta$ is the vector of trainable parameters, $J$ is the objective, and $\arg\min$ returns the parameter values, not the minimum loss. For $J(\theta)=(\theta-3)^2+1$, the optimum is $\theta^*=3$ and the minimum loss is 1.

For regression, use mean squared error (MSE):

$$J(w,b)=\frac{1}{n}\sum_{i=1}^n(y_i-wx_i-b)^2$$

$n$ counts observations, $x_i$ is the feature, $y_i$ is the target, and $w,b$ are slope and intercept. Errors of 2 and -4 give MSE $(4+16)/2=10$. Squaring penalizes large errors. MAE instead averages absolute errors; it is less sensitive to extreme observations.

For binary classification, use binary cross-entropy:

$$J=-\frac1n\sum_{i=1}^n[y_i\log p_i+(1-y_i)\log(1-p_i)]$$

$p_i$ is the predicted positive probability and $y_i$ is 0 or 1. A positive observation predicted at 0.9 has loss 0.105; at 0.1 it has loss 2.303. Confident mistakes are expensive.

### 4.2 Gradient descent

$$\theta_{t+1}=\theta_t-\alpha\nabla J(\theta_t)$$

$t$ is the iteration, $\alpha$ is the learning rate, and the gradient is the vector of partial derivatives. Subtracting it moves locally downhill.

For the quadratic above, $J'(\theta)=2(\theta-3)$. Starting at 0 with learning rate 0.25 gives 1.5, then 2.25, then 2.625. Loss falls from 10 to 3.25 to 1.5625 to 1.140625.

| Learning rate | Behavior |
|---|---|
| Too small | Slow convergence |
| Appropriate | Steady decrease |
| Too large | Overshoot or divergence |

Batch gradient descent uses all observations; stochastic uses one; mini-batch uses a subset. Feature scaling can improve conditioning and speed. Convex objectives have no suboptimal local minima; nonconvex objectives do not offer that guarantee.

### Product application

For rider activation, cross-entropy trains a probability model. Coupon allocation is a separate decision problem: a high activation probability is not necessarily a high incremental response.

### Python lab

~~~python
theta = 0.
for t in range(10):
    loss = (theta - 3)**2 + 1
    print(t, theta, loss)
    theta -= .25 * 2 * (theta - 3)
~~~

Try learning rates 0.01, 0.5 and 1.1. Explain why the last diverges.

### Memorize and interview practice

- Loss measures prediction quality; objective may also include penalties.
- Gradient points toward steepest local increase; subtract it to descend.
- Interview-style question: Why does feature scaling help gradient descent? Answer: it can reduce disparities in curvature, allowing more effective step sizes.

**Next:** A small training loss is not proof of good future predictions. We need independent evaluation.

[Back to chapter](./README.md)
