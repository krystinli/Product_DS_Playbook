# Lesson 1: Linear Regression, Logistic Regression & Classification

## 1. Start with the Business Problem

When facing a modeling problem, a Data Scientist should not immediately jump into choosing an algorithm. Instead, the first question should always be:

**What business problem are we trying to solve, and what decision are we trying to make?**

<img width="1942" height="809" alt="image" src="https://github.com/user-attachments/assets/08ec50b9-2500-440f-a239-3b0208499625" />


Consider a simple example where we want to use historical stock market data to inform an investment decision. Depending on how we formulate the problem, we may arrive at very different modeling approaches.

| Business question | Modeling objective | Problem type |
|---|---|---|
| What will the stock price be tomorrow? | Predict a numerical value | Regression |
| Will the stock price rise tomorrow or not? | Predict a binary outcome | Binary classification |
| Will the stock go up, remain stable, or go down? | Predict one of three categories | Multiclass classification |

Notice that all three questions originate from the same business context, potentially use the same input data, but require different modeling approaches.

This is why **problem formulation comes before model selection**. Understanding the desired outcome helps us determine the target variable, select an appropriate algorithm, define evaluation metrics, and ultimately assess whether the model creates business value.

The most sophisticated model is not necessarily the most valuable one. A good model addresses the right problem and helps people make better decisions.

---

Now that we understand how a business question shapes a modeling problem, let's explore two fundamental types of supervised learning: **regression and classification**.

## 2. Supervised Learning: Regression vs. Classification

Now that we understand the importance of defining the business problem, let's explore how different prediction problems translate into machine learning models.

![Supervised learning tree: regression and classification, with illustrative plots and example algorithms.](assets/supervised_learning_tree.svg)

Supervised learning is a branch of machine learning in which a model learns from historical data with known outcomes.

Depending on the nature of the target variable, supervised learning can be broadly divided into two common tasks:

- **Regression:** Predict a numerical outcome, such as tomorrow's stock price.
- **Classification:** Predict a categorical outcome, such as whether tomorrow's stock price will rise.

An important distinction is that regression and classification describe **what we are trying to predict**, while linear regression and logistic regression describe **how we model the prediction**.

Despite its name, logistic regression is commonly used for classification.

This distinction will become clearer as we explore the mathematical relationship between the two algorithms.
