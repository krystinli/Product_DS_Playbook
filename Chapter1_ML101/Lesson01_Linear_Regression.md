## 1. Start with the Business Problem
ML is the science of making computers learn without programming them explicitly. For example, Netflix recommendation system predicts user's preference for movies based on past ratings. When facing a modelling problem, a DS should not immediately jump into choosing an algorithm. Instead, the first question should always be:

**Q: What business problem are we trying to solve, and what decision are we trying to make?**
<img width="1000" src="https://github.com/user-attachments/assets/08ec50b9-2500-440f-a239-3b0208499625" />

Consider a simple example where we want to use historical stock market data to inform an investment decision. Depending on how we formulate the problem, we may arrive at very different modeling approaches.

| Business question | Modeling objective | Problem type |
|---|---|---|
| What will the stock price be tomorrow? | Predict a numerical value | Regression |
| Will the stock price rise tomorrow or not? | Predict a binary outcome | Binary classification |
| Will the stock go up, remain stable, or go down? | Predict one of three categories | Multiclass classification |

Notice that all three questions originate from the same business context, potentially use the same input data, but require different modeling approaches.

This is why **problem formulation comes before model selection**. Understanding the desired outcome helps us determine the target variable, select an appropriate algorithm, define evaluation metrics, and ultimately assess whether the model creates business value. The most sophisticated model is not necessarily the most valuable one. A good model addresses the right problem and helps people make better decisions.

<img width="700" src="https://github.com/user-attachments/assets/4b719e94-7cc0-45b2-98b9-7c00ccdaed97" /> 

<br /> 
<br />

## 2. Supervised Learning: Regression vs. Classification
Now that we understand how a business question shapes a modeling problem, let's explore 2 fundamental types of supervised learning: **regression vs. classification**:

| Business question | Target | Task |
|---|---|---|
| How much will a customer spend next month? | Dollar amount | Regression |
| Will a new customer make a purchase within 7 days? | Yes or no | Binary classification |
| Which subscription plan will a customer choose? | Basic, Plus, Premium | Multiclass classification |

<br />
<img width="800" src="https://github.com/user-attachments/assets/029f8308-4a2d-4f6c-a64f-ce6130e45adf" />

**Supervised learning** is a branch of machine learning in which a model **learns from historical data with known outcomes**. It is learning from giving the "right ansnwers". The goals is to learn a general rule or function that maps inputs to outputs. The function is general enough and we try to minimize some err metrics on a held-out dataset. Depending on the nature of the target variable, supervised learning can be broadly divided into 2 common tasks:

- **Regression:** Predict a numerical outcome, such as tomorrow's stock price.
- **Classification:** Predict a categorical outcome, such as whether tomorrow's stock price will rise.
- Others: SVM, neural networks, decision trees, random forests, and gradient boosted machines

An important distinction is that regression and classification describe **what we are trying to predict**, while linear regression and logistic regression describe **how we model the prediction** (function). Despite its name, logistic regression is commonly used for classification.

<img width="700" src="https://github.com/user-attachments/assets/abfc78ad-f52c-4ce3-9234-0a5eb85e734d" /> 

<br /> 
<br />

## 3. Linear Regression: Predicting a Number
In the previous section, we learned that regression is a supervised learning task where the target variable is numerical. Linear regression is one of the simplest and most fundamental models for solving this type of problem.

### Intuition 
Continuing with our stock market example, suppose we want to predict tomorrow's closing stock price based on today's closing price. We collect historical observations, where each observation contains today's stock price and the following trading day's stock price. The objective of linear regression is to find a straight line that best captures the relationship between these 2 variables:

<img width="600" src="https://github.com/user-attachments/assets/2dba893f-794e-404c-b6fc-e6ac44636594" />
<img src="assets/linear_regression_scatter.svg" width="400" alt="Scatterplot of synthetic stock prices with a fitted linear regression line">

Each dot represents a historical observation. The line represents the relationship learned by the model. Once we have learned this relationship, we can use it to predict an unknown future outcome. The mathematical representation of simple linear regression is:

$$
\boxed{\hat{y}=\beta_0+\beta_1x}
$$

| Symbol | Definition |
|---|---|
| $x$ | Independent variable (feature) |
| $\hat{y}$ | Predicted value of the target variable |
| $\beta_0$ | Intercept |
| $\beta_1$ | Slope (regression coefficient) |

The intercept determines the vertical position of the line, while the slope determines how much the predicted outcome changes for every one-unit increase in the feature. For example, suppose our fitted model is:

$$
\hat{y}=10+0.9x
$$

If today's stock price is $110, tomorrow's predicted stock price is:

$$
\hat{y}=10+0.9(110)=109
$$

<img src="assets/linear_regression_equation.svg" width="500" alt="Regression line showing an intercept of 10 and a predicted price of 109 for an input price of 110">

The model predicts a closing price of $109.

### 3.1 How does the model learn?
So far, we have assumed that we already know the intercept and slope. In reality, these parameters are unknown and must be estimated from historical data. There are infinitely many possible straight lines. How do we determine which one best represents our observations?

First, we introduce the concept of a **residual** — the difference between an observed value and its predicted value.

$$
e_i=y_i-\hat{y}_i
$$

<img src="assets/linear_regression_residuals.svg" width="500" alt="Observed values, fitted predictions and vertical residuals">
<img width="600" src="https://github.com/user-attachments/assets/2001ba40-8861-47c4-81dc-9070ab5b10a7" />

A positive residual means the model underestimated the outcome. A negative residual means it overestimated the outcome. We want to find a line that minimizes these prediction errors across our training observations.

### 3.2 The objective function: Ordinary Least Squares 
The most common method for fitting linear regression is **Ordinary Least Squares (OLS)**. OLS finds the intercept and slope that minimize the sum of squared residuals.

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

**Numerical example**: Suppose we have 3 historical observations and their corresponding predictions.

| Observation | Actual | Predicted | Residual | Squared residual |
|---|---:|---:|---:|---:|
| 1 | $100 | $98 | 2 | 4 |
| 2 | $110 | $113 | −3 | 9 |
| 3 | $120 | $119 | 1 | 1 |
| Total | | | 0 | **14** |

Although the sum of residuals is zero, the predictions are not perfect. The sum of squared errors (SSE) is:

$$
\mathrm{SSE}=2^2+(-3)^2+1^2=14
$$

OLS searches for the parameters that produce the smallest possible SSE. The solid line minimizes squared residuals for these observations:

<img src="assets/linear_regression_ols.svg" width="500" alt="OLS fitted line compared with an alternative line using synthetic observations">
<img width="600" src="https://github.com/user-attachments/assets/16f43d98-2fcb-452e-95c4-7a8e61efb813" />

### 3.3 Multiple Linear Regression
In practice, a numerical outcome rarely depends on just one variable. Tomorrow's stock price may be associated with today's stock price, trading volume, recent market returns and other information available at prediction time. We can extend simple linear regression to incorporate multiple features.

$$
\boxed{
\hat{y}=\beta_0+\sum_{j=1}^{p}\beta_jx_j
}
$$

<img width="700" src="https://github.com/user-attachments/assets/f53b1718-1963-43fc-b00d-51ebe3d09f80" />
<img src="assets/multiple_linear_regression.svg" width="500" alt="Multiple input features feeding into linear regression to produce one numerical prediction">

Here, $p$ represents the number of features, and each feature has its own regression coefficient. Each coefficient represents the change in the predicted outcome for a 1-unit increase in its corresponding feature, **holding all other features constant**. This is not necessarily a causal effect.

<br />

### Key concepts to remember 🔑
| Concept | Key takeaway |
|---|---|
| Linear regression | Models a numerical outcome using a linear combination of features |
| Intercept | Predicted outcome when all features equal zero |
| Coefficient | Change in prediction per unit increase in a feature, holding others constant |
| Residual | Difference between actual and predicted values |
| OLS | Minimizes the sum of squared residuals |
| Multiple linear regression | Extends the model to multiple features |

Linear regression is often a useful starting point because it is relatively simple, interpretable and computationally efficient. It can also serve as a baseline against which more complex models are evaluated. However, fitting historical data well does not guarantee accurate future predictions. In particular, stock price prediction requires chronological validation, careful handling of data leakage and comparison against a naive baseline, such as predicting tomorrow's price to equal today's price.

<br />

### Traditional programming vs. ML 🤖
- Traditional programming looks like: `DATA + RULES -> PROGRAM -> ANSWER`
- You explicitly write the rules like:
  - if push_permission == 1: score += 10;
  - if platform == "iOS": score += 5

But suppose you don't know the rules. Instead you have thousands of examples where you know what happened.
- ML flips the problem: `DATA + ANSWERS -> LEARNING ALGORITHM -> RULES`
- The model discovers a useful mapping from inputs to outcomes.

<img width="1000" src="https://github.com/user-attachments/assets/6e9c301e-1bcf-440b-8d5c-79fa3f1785a8" />

Here's the mental model I want you to carry through the entire course:
- ML is fundamentally: Use historical examples to find a function that generalizes to examples you haven't seen yet.
- The last part — “you haven't seen yet” — is crucial
- Because I can build a model that perfectly predicts my training dataset: `Training accuracy = 100% 🎉` and is absolutely terrible on new users.
- That's **overfitting**, and it leads to one of the central ideas in ML:
  - We don't actually care how well the model explains the past.
  - We care how well it predicts the future. 💡

