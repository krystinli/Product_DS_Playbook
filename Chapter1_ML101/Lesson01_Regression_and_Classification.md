# Lesson 1: Linear Regression, Logistic Regression & Classification

## 1. Start with the prediction problem

Supervised learning learns a relationship between input features and observed target labels. Two common supervised learning tasks are regression and classification.

~~~mermaid
graph TD
 A[Supervised Learning] --> B[Regression: numeric target]
 A --> C[Classification: categorical target]
 B --> D[Linear Regression]
 C --> E[Logistic Regression]
 C --> F[Decision Trees, SVMs, Neural Networks]
~~~

| Business question | Target | Task |
|---|---|---|
| How much will a customer spend next month? | Dollar amount | Regression |
| Will a new customer make a purchase within 7 days? | Yes or no | Binary classification |
| Which subscription plan will a customer choose? | Basic, Plus, Premium | Multiclass classification |

**Classification is a type of prediction problem. Logistic regression is one model that can solve it.** Linear regression is typically used to predict a numeric outcome.

## 2. Linear regression: predicting a number

Suppose a product data scientist wants to predict monthly customer spending using the number of purchases made last month.

$$
\hat{y}=\beta_0+\beta_1 x
$$

- $x$: input feature (previous month's purchase count).
- $\hat{y}$: predicted spending.
- $\beta_0$: intercept, or predicted spending when $x=0$.
- $\beta_1$: slope, or change in predicted spending for one additional purchase.

For an illustrative fitted model:

$$
\hat{y}=10+5x
$$

A customer with four previous purchases has predicted spending of $10+5(4)=30$ dollars.

Ordinary least squares estimates the coefficients by minimizing squared prediction errors:

$$
\min_{\beta_0,\beta_1}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

Here $n$ is the number of observations, $y_i$ is the actual outcome, and $\hat{y}_i$ is its prediction. For example, if actual spending is 35 dollars and the prediction is 30 dollars, that observation contributes $25$ to the sum of squared errors.

## 3. Why not use linear regression for classification?

Now suppose the target is whether a new customer activates within seven days: $y=1$ if activated and $y=0$ otherwise.

Because the conditional mean of a binary target equals its probability of being 1, a linear regression on binary outcomes can be interpreted as a linear probability model. However, its predictions are not constrained to the interval from zero to one.

For example, consider the illustrative linear probability model:

$$
\hat{p}=0.2+0.15x
$$

At $x=2$, it predicts 50%. At $x=6$, it predicts 110%, which is not a valid probability.

We need a transformation that maps any real-valued score to a valid probability.

## 4. Logistic regression: predicting a probability

Logistic regression starts with the same linear predictor as linear regression:

$$
z=\beta_0+\beta_1x
$$

It then applies the sigmoid function:

$$
p=P(Y=1\mid X=x)=\frac{1}{1+e^{-z}}
$$

Here $z$ is the linear score, $p$ is the predicted probability of the positive outcome, $Y$ is the binary target, $X$ is the feature, and $e$ is Euler's number.

The sigmoid maps every finite real-valued score to a probability strictly between zero and one.

~~~mermaid
graph LR
 A[Input features] --> B[Linear score z]
 B --> C[Sigmoid]
 C --> D[Probability p]
 D --> E[Decision threshold]
 E --> F[Predicted class]
~~~

Consider the illustrative model $z=-2+x$:

| Feature $x$ | Score $z$ | Probability $p$ |
|---:|---:|---:|
| 0 | -2 | 11.9% |
| 1 | -1 | 26.9% |
| 2 | 0 | 50.0% |
| 3 | 1 | 73.1% |
| 4 | 2 | 88.1% |

For $x=3$:

$$
z=-2+3=1
$$

$$
p=\frac{1}{1+e^{-1}}\approx0.731
$$

The model estimates a 73.1% probability of activation, not a guarantee that activation will occur.

### Why is it called logistic regression?

Although it is commonly used for classification, it models the **log-odds** of the positive outcome as a linear function of the features:

$$
\ln\left(\frac{p}{1-p}\right)=\beta_0+\beta_1x
$$

The ratio $p/(1-p)$ is the odds, and $\ln$ is the natural logarithm. For example, a probability of 80% corresponds to odds of 4 and log-odds of $\ln(4)\approx1.386$.

Logistic regression is typically fitted by maximum likelihood, equivalently minimizing binary cross-entropy, rather than ordinary least squares.

## 5. Classification: turning probabilities into decisions

A probability is not the same as a class label. To make a binary prediction, choose a threshold $t$:

$$
\hat{y}=
\begin{cases}
1 & p\geq t\\
0 & p<t
\end{cases}
$$

Here $\hat{y}$ is the predicted class. At a threshold of 0.5, a customer with a predicted probability of 0.731 is classified as likely to activate. At a threshold of 0.8, the same customer is classified as negative.

The best threshold depends on business costs and benefits, not simply on the default value of 0.5. A model may also be used to rank customers without assigning class labels.

**Product DS application:** A churn model may estimate a customer's probability of churning. A marketing team could use that probability to prioritize outreach, but high churn risk alone does not imply that a coupon will prevent churn. That requires estimating incremental treatment effects.

## 6. Compare the three concepts

| Dimension | Linear regression | Logistic regression | Classification |
|---|---|---|---|
| What is it? | Statistical model | Statistical model | Prediction task |
| Typical target | Numeric | Binary (standard form) | Categorical |
| Output | Numeric estimate | Probability | Class label |
| Core relationship | Linear conditional mean | Linear log-odds | Depends on model |
| Typical fitting objective | Squared error (OLS) | Binary cross-entropy | Depends on model |
| Other models | Ridge, regression trees | Regularized logistic regression | Trees, SVMs, neural networks |

Both models can share the same linear predictor, but differ in how that predictor relates to the outcome. Logistic regression with a fixed threshold has a linear decision boundary in the original feature space when the predictor is linear in those features.

## 7. Things to remember

- Regression and classification are supervised learning tasks.
- Linear regression typically predicts numeric outcomes.
- Logistic regression estimates class probabilities using a sigmoid applied to a linear score.
- A decision threshold converts a probability into a binary class prediction.
- Logistic regression is one of many classification models.
- Predictive associations are not necessarily causal effects.

## 8. Hands-on Python exercise

Run the following code to compare predictions from illustrative models with fixed coefficients (these are not fitted to data).

~~~python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 8, 200)
linear = 0.2 + 0.15 * x
logistic = 1 / (1 + np.exp(-(-2 + x)))

plt.plot(x, linear, label="Linear probability model")
plt.plot(x, logistic, label="Logistic regression")
plt.axhline(0, color="gray", linestyle=":")
plt.axhline(1, color="gray", linestyle=":")
plt.axhline(0.5, color="gray", linestyle="--", label="Threshold")
plt.xlabel("Feature x")
plt.ylabel("Predicted probability")
plt.legend()
plt.show()
~~~

Try changing the threshold to 0.8. Which customers change predicted classes? Why does the sigmoid remain bounded while the linear model does not?

## 9. Interview questions

1. Why is logistic regression called regression when it is used for classification?
2. Can linear regression be used for binary outcomes? What are its limitations?
3. What is the difference between a predicted probability and a predicted class?
4. Why might a Product Data Scientist choose a classification threshold other than 0.5?

## Next lesson

We will study linear regression in greater depth, including model assumptions, coefficient interpretation, residuals, and the least-squares objective.

*All business examples and numerical coefficients in this lesson are illustrative.*
