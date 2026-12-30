# Lesson 2: Direct Method (DM)

[Chapter index](README.md) · [Previous](Lesson01_Foundations.md) · [Next](Lesson03_Inverse_Propensity_Scoring.md)

## From missing outcomes to predictions
Train a regression model on historical $(X,A,R)$ to estimate $\hat q(x,a)$. An S-learner uses action as a feature; a T-learner fits separate models by action. Predict each supported action for every held-out rider.

$$\widehat V_{\mathrm{DM}}(\pi)=\frac1n\sum_{i=1}^n\sum_{a\in\mathcal A}\pi(a\mid X_i)\hat q(X_i,a).$$

Here $n$ is evaluation sample size, $\hat q$ is predicted conditional reward, and $\pi$ supplies target action probabilities. For deterministic actions $d(X_i)$, the inner sum reduces to $\hat q(X_i,d(X_i))$.

## Worked example
| Rider | Predicted no coupon | Predicted 25% | Target |
|---|---:|---:|---|
| A | 10 | 12 | 0% |
| B | 4 | 11 | 25% |
| C | 6 | 9 | 25% |

DM = $(10+11+9)/3=10$. Baseline = $(10+4+6)/3=6.67$; gain = $3.33$ per rider.

~~~python
import numpy as np
q = np.array([[10,12],[4,11],[6,9]])
target = np.array([0,1,1])
value = q[np.arange(len(q)), target].mean()
gain = value - q[:,0].mean()
~~~

## Pitfalls
Predictive accuracy on historically chosen actions does not guarantee correct counterfactual predictions. Rare actions, unobserved confounding, extrapolation, leakage and policy selection on the evaluation set can bias results. Train on one split, tune on another, and evaluate a frozen policy on untouched data. With observational logs, conditional exchangeability is needed.

## Remember and practice
DM is model-based and can have low variance but systematic bias. Change rider C's target to no coupon: value becomes $9$. Next: use known randomization probabilities rather than relying exclusively on outcome predictions.
