# Lesson 3: Inverse Propensity Scoring (IPS)

[Chapter index](README.md) · [Previous](Lesson02_Direct_Method.md) · [Next](Lesson04_Self_Normalized_IPS.md)

## Reweight logged feedback
If historical randomization assigns an action with probability 0.25, observations of that action represent roughly four eligible decisions. IPS corrects the difference between logging and target action distributions.

$$w_i=\frac{\pi(A_i\mid X_i)}{\mu(A_i\mid X_i)},\qquad
\widehat V_{\mathrm{IPS}}=\frac1n\sum_{i=1}^n w_i R_i.$$

$w_i$ is the importance weight; $R_i$ is observed reward. For a deterministic target, nonmatching actions receive weight zero. The denominator remains the full evaluation sample size.

## Why it works
Conditioning on context and summing over logging actions:

$$E_\mu[wR\mid X=x]=\sum_a\mu(a\mid x)\frac{\pi(a\mid x)}{\mu(a\mid x)}q(x,a)=\sum_a\pi(a\mid x)q(x,a).$$

This requires consistency, conditional exchangeability, overlap and correct propensities.

## Worked example
| Row | Logged action | Target action | Propensity | Reward | Weight |
|---|---|---|---:|---:|---:|
| 1 | 0 | 0 | .5 | 10 | 2 |
| 2 | 1 | 0 | .5 | 8 | 0 |
| 3 | 1 | 1 | .5 | 14 | 2 |
| 4 | 0 | 1 | .5 | 5 | 0 |

IPS = $(20+0+28+0)/4=12$.

~~~python
import numpy as np
a = np.array([0,1,1,0])
d = np.array([0,0,1,1])
r = np.array([10,8,14,5])
p = np.full(4,.5)
w = (a == d)/p
ips = np.mean(w*r)
~~~

## Remember
Use actual assignment probabilities, not redemption rates. For adaptive logging, record the probability at decision time. Rare matching actions can cause enormous weights and unstable estimates.

## Practice
If a matching action has propensity .02, its weight is 50. Next: normalize weights to stabilize estimates.
