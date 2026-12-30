# Lesson 5: Doubly Robust (DR)

[Chapter index](README.md) · [Previous](Lesson04_Self_Normalized_IPS.md) · [Next](Lesson06_Assumptions_and_Uncertainty.md)

## Motivation
DM may be biased if predictions are wrong; IPS can be noisy. Doubly Robust (DR) uses DM as a baseline and corrects errors using observed outcomes.

$$\widehat V_{\mathrm{DR}}=\frac1n\sum_{i=1}^n\left[\sum_a\pi(a\mid X_i)\hat q(X_i,a)+w_i(R_i-\hat q(X_i,A_i))\right].$$

The first term is predicted target reward; the second is the propensity-weighted residual for the historical action. The correction is zero for nonmatching deterministic actions.

## Worked example
| Row | Logged | Target | Propensity | Observed | Prediction logged | Prediction target |
|---|---|---|---:|---:|---:|---:|
| 1 | 0 | 0 | .5 | 10 | 8 | 8 |
| 2 | 1 | 0 | .5 | 8 | 9 | 6 |
| 3 | 1 | 1 | .5 | 14 | 12 | 12 |
| 4 | 0 | 1 | .5 | 5 | 4 | 9 |

DM = $(8+6+12+9)/4=8.75$. Corrections = $(4+0+4+0)/4=2$. DR = 10.75.

~~~python
import numpy as np
pred_target = np.array([8,6,12,9])
pred_logged = np.array([8,9,12,4])
r = np.array([10,8,14,5])
w = np.array([2,0,2,0])
dr = np.mean(pred_target + w*(r-pred_logged))
~~~

## Why doubly robust?
With true reward model $q$ and estimated propensity $\hat\mu$, the conditional bias is

$$\sum_a \pi(a\mid x)\left(1-\frac{\mu(a\mid x)}{\hat\mu(a\mid x)}\right)(\hat q(x,a)-q(x,a)).$$

It vanishes if either nuisance model is correct, subject to identification, overlap and suitable estimation conditions. This does not fix unmeasured confounding or unsupported actions. Cross-fitting helps avoid overfitting nuisance models.

## Remember
DR = DM + weighted residual. It is not guaranteed to have lower variance in every dataset. Next: audit assumptions and uncertainty.
