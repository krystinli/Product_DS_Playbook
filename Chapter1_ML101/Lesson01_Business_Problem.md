# Lesson 1: Linear Regression

### 1. Start with the Business Problem
ML is the science of making computers learn without programming them explicitly. For example, Netflix recommendation system predicts user's preference for movies based on past ratings. When facing a modelling problem, a DS should not immediately jump into choosing an algorithm. Instead, the first question should always be:

**Q: What business problem are we trying to solve, and what decision are we trying to make?**
<img width="1700" src="https://github.com/user-attachments/assets/08ec50b9-2500-440f-a239-3b0208499625" />

Consider a simple example where we want to use historical stock market data to inform an investment decision. Depending on how we formulate the problem, we may arrive at very different modeling approaches.

| Business question | Modeling objective | Problem type |
|---|---|---|
| What will the stock price be tomorrow? | Predict a numerical value | Regression |
| Will the stock price rise tomorrow or not? | Predict a binary outcome | Binary classification |
| Will the stock go up, remain stable, or go down? | Predict one of three categories | Multiclass classification |

Notice that all three questions originate from the same business context, potentially use the same input data, but require different modeling approaches.

This is why **problem formulation comes before model selection**. Understanding the desired outcome helps us determine the target variable, select an appropriate algorithm, define evaluation metrics, and ultimately assess whether the model creates business value. The most sophisticated model is not necessarily the most valuable one. A good model addresses the right problem and helps people make better decisions.

<img width="1500" src="https://github.com/user-attachments/assets/4b719e94-7cc0-45b2-98b9-7c00ccdaed97" />


Now that we understand how a business question shapes a modeling problem, let's explore two fundamental types of supervised learning: **regression and classification**.

## 2. Supervised Learning: Regression vs. Classification

Now that we understand the importance of defining the business problem, let's explore how different prediction problems translate into machine learning models.

<img src="assets/supervised_learning_tree.svg"
     width="500"
     alt="Supervised Learning Tree">

Supervised learning is a branch of machine learning in which a model learns from historical data with known outcomes.

Depending on the nature of the target variable, supervised learning can be broadly divided into two common tasks:

- **Regression:** Predict a numerical outcome, such as tomorrow's stock price.
- **Classification:** Predict a categorical outcome, such as whether tomorrow's stock price will rise.

An important distinction is that regression and classification describe **what we are trying to predict**, while linear regression and logistic regression describe **how we model the prediction**.

Despite its name, logistic regression is commonly used for classification.

This distinction will become clearer as we explore the mathematical relationship between the two algorithms.

## 3. Linear Regression: Predicting a Number

In the previous section, we learned that regression is a supervised learning task where the target variable is numerical. Linear regression is one of the simplest and most fundamental models for solving this type of problem.

### 3.1 The intuition behind linear regression

Continuing with our stock market example, suppose we want to predict tomorrow's closing stock price based on today's closing price.

We collect historical observations, where each observation contains today's stock price and the following trading day's stock price.

The objective of linear regression is to find a straight line that best captures the relationship between these two variables.

<img src="assets/linear_regression_scatter.svg" width="500" alt="Scatterplot of synthetic stock prices with a fitted linear regression line">

*Illustrative synthetic data, not actual stock market observations.*

Each dot represents a historical observation. The line represents the relationship learned by the model.

Once we have learned this relationship, we can use it to predict an unknown future outcome.

### 3.2 Mathematical representation

The mathematical representation of simple linear regression is:

$$
\boxed{\hat{y}=\beta_0+\beta_1x}
$$

| Symbol | Definition |
|---|---|
| $x$ | Independent variable (feature) |
| $\hat{y}$ | Predicted value of the target variable |
| $\beta_0$ | Intercept |
| $\beta_1$ | Slope (regression coefficient) |

The intercept determines the vertical position of the line, while the slope determines how much the predicted outcome changes for every one-unit increase in the feature.

For example, suppose our fitted model is:

$$
\hat{y}=10+0.9x
$$

If today's stock price is $110, tomorrow's predicted stock price is:

$$
\hat{y}=10+0.9(110)=109
$$

<img src="assets/linear_regression_equation.svg" width="500" alt="Regression line showing an intercept of 10 and a predicted price of 109 for an input price of 110">

The model predicts a closing price of $109.

### 3.3 How does the model learn?

So far, we have assumed that we already know the intercept and slope. In reality, these parameters are unknown and must be estimated from historical data.

There are infinitely many possible straight lines. How do we determine which one best represents our observations?

First, we introduce the concept of a **residual** — the difference between an observed value and its predicted value.

$$
e_i=y_i-\hat{y}_i
$$

<img src="assets/linear_regression_residuals.svg" width="500" alt="Observed values, fitted predictions and vertical residuals">

A positive residual means the model underestimated the outcome. A negative residual means it overestimated the outcome.

We want to find a line that minimizes these prediction errors across our training observations.

### 3.4 The objective function: Ordinary Least Squares

The most common method for fitting linear regression is **Ordinary Least Squares (OLS)**.

OLS finds the intercept and slope that minimize the sum of squared residuals.

$$
\boxed{
\min_{\beta_0,\beta_1}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

Where:

- $n$ is the number of training observations.
- $y_i$ is the actual outcome for observation $i$.
- $\hat{y}_i$ is the predicted outcome.
- $\beta_0,\beta_1$ are the parameters we want to estimate.

Why square the residuals? Squaring prevents positive and negative errors from cancelling each other out and penalizes larger errors more heavily.

**Numerical example**

Suppose we have three historical observations and their corresponding predictions.

| Observation | Actual | Predicted | Residual | Squared residual |
|---|---:|---:|---:|---:|
| 1 | $100 | $98 | 2 | 4 |
| 2 | $110 | $113 | −3 | 9 |
| 3 | $120 | $119 | 1 | 1 |
| Total | | | 0 | **14** |

Although the sum of residuals is zero, the predictions are not perfect.

The sum of squared errors (SSE) is:

$$
\mathrm{SSE}=2^2+(-3)^2+1^2=14
$$

OLS searches for the parameters that produce the smallest possible SSE.

<img src="assets/linear_regression_ols.svg" width="500" alt="OLS fitted line compared with an alternative line using synthetic observations">

The solid line minimizes squared residuals for these observations. If the training observations change, the optimal intercept and slope may change as well.

### 3.5 From simple to multiple linear regression

In practice, a numerical outcome rarely depends on just one variable.

Tomorrow's stock price may be associated with today's stock price, trading volume, recent market returns and other information available at prediction time.

We can extend simple linear regression to incorporate multiple features.

$$
\boxed{
\hat{y}=\beta_0+\sum_{j=1}^{p}\beta_jx_j
}
$$

<img src="assets/multiple_linear_regression.svg" width="500" alt="Multiple input features feeding into linear regression to produce one numerical prediction">

Here, $p$ represents the number of features, and each feature has its own regression coefficient.

Each coefficient represents the change in the predicted outcome for a one-unit increase in its corresponding feature, **holding all other features constant**. This is not necessarily a causal effect.

### 3.6 Linear regression in Product Data Science

Beyond stock price prediction, linear regression has many practical applications in technology companies.

| Business problem | Input features | Target variable |
|---|---|---|
| Rideshare demand forecasting | Historical demand, weather, holidays | Daily ride volume |
| Social media engagement | Historical activity, content consumption | Watch time |
| Customer value prediction | Purchase history, tenure, frequency | Future customer spending |
| Marketing forecasting | Historical spending, seasonality | Revenue |

Linear regression is often a useful starting point because it is relatively simple, interpretable and computationally efficient. It can also serve as a baseline against which more complex models are evaluated.

However, fitting historical data well does not guarantee accurate future predictions. In particular, stock price prediction requires chronological validation, careful handling of data leakage and comparison against a naive baseline, such as predicting tomorrow's price to equal today's price.

### 3.7 Key concepts to remember

| Concept | Key takeaway |
|---|---|
| Linear regression | Models a numerical outcome using a linear combination of features |
| Intercept | Predicted outcome when all features equal zero |
| Coefficient | Change in prediction per unit increase in a feature, holding others constant |
| Residual | Difference between actual and predicted values |
| OLS | Minimizes the sum of squared residuals |
| Multiple linear regression | Extends the model to multiple features |

---

### Transition to Section 4

Linear regression allows us to predict numerical values. But what if we change our original business question?

Instead of asking:

*What will tomorrow's stock price be?*

We now ask:

*What is the probability that tomorrow's stock price will increase?*

Linear regression produces predictions that are not constrained to the interval between zero and one. This creates a fundamental problem when predicting probabilities.

This limitation motivates our next topic: **Logistic Regression — Predicting a Probability.**
