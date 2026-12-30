# Lesson 8: Offline Policy Optimization

[Chapter index](README.md) · [Previous](Lesson07_Coupon_Policy_Evaluation.md) · [Next](Lesson09_Sequential_OPE.md)

## From evaluation to optimization
We now choose a policy that maximizes expected incremental bookings subject to a spend constraint $b$.

$$\max_\pi E_X\left[\sum_a\pi(a\mid X)g(X,a)\right]\quad\text{subject to}\quad E_X\left[\sum_a\pi(a\mid X)c(X,a)\right]\le b.$$

$g(x,a)=q_B(x,a)-q_B(x,0)$ is predicted incremental bookings and $c(x,a)=q_C(x,a)-q_C(x,0)$ is predicted incremental cost.

Introduce a nonnegative multiplier $\lambda$ (marginal value of budget in bookings per cost dollar):

$$d_\lambda(x)=\arg\max_a\{g(x,a)-\lambda c(x,a)\}.$$

Larger $\lambda$ penalizes spending more. This is a Lagrangian relaxation; exact discrete budgets may require mixtures or constrained optimization.

## Worked example
| Segment | 10% gain/cost | 25% gain/cost |
|---|---|---|
| A | 2 / 1 | 3 / 3 |
| B | 4 / 1 | 9 / 3 |

At $\lambda=2$, A scores 0 and -3; no coupon also scores 0. B scores 2 and 3, so choose 25%. With a lower $\lambda=1$, A scores 1 and 0, so choose 10%; B scores 3 and 6, so choose 25%.

~~~python
import numpy as np
g = np.array([[0,2,3],[0,4,9]])
c = np.array([[0,1,3],[0,1,3]])
for lam in [0,1,2,4]:
    a = (g-lam*c).argmax(axis=1)
    print(lam, g[np.arange(2),a].mean(), c[np.arange(2),a].mean())
~~~

## Remember
Optimize on training/validation; evaluate frozen policies on held-out randomized data. A predicted frontier is not an experimentally verified frontier. Next: consider decisions that unfold over time.
