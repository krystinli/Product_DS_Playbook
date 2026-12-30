# Lesson 4: Self-Normalized IPS

[Chapter index](README.md) · [Previous](Lesson03_Inverse_Propensity_Scoring.md) · [Next](Lesson05_Doubly_Robust.md)

## Motivation
IPS is unbiased with correct known propensities and a fixed target under standard sampling assumptions, but realized weights need not average to one. Self-normalized IPS (SNIPS) adjusts for this random denominator.

$$\widehat V_{\mathrm{SNIPS}}=\frac{\sum_i w_iR_i}{\sum_i w_i}.$$

$w_i=\pi(A_i\mid X_i)/\mu(A_i\mid X_i)$. This is undefined when all weights are zero. It is generally biased in finite samples but consistent under suitable conditions.

## Worked example
Suppose four observations have weights $(4,0,0,0)$ and rewards $(12,8,7,6)$. IPS and SNIPS both equal 12. If the first weight is 8 instead, IPS equals 24 while SNIPS remains 12. Normalization mitigates denominator fluctuation but does not create information.

## Effective sample size
$$\mathrm{ESS}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.$$
ESS measures weight concentration, not a guaranteed equivalent independent sample size. The example has ESS = 1 regardless of the first weight.

~~~python
import numpy as np
w = np.array([8.,0.,0.,0.])
r = np.array([12.,8.,7.,6.])
snips = np.dot(w,r)/w.sum()
ess = w.sum()**2/np.dot(w,w)
~~~

## Practical checks
Inspect maximum weight, quantiles, overlap by action and segment, and ESS. Weight clipping trades variance for bias; report sensitivity to clipping instead of presenting it as unbiased. For coupon allocation, compare diagnostics for each candidate budget.

## Practice
Weights $(2,2,0,0)$ have ESS 2. Next: combine predictions with reweighted residuals.
