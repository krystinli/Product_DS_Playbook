# Lesson 10 — From prediction to causal ML and uplift

## From propensity to incrementality

A rider with a high predicted activation probability may activate without a coupon. The targeting question is not simply who will activate, but who will activate because of the coupon.

### 10.1 Potential outcomes

$$\tau(x)=E[Y(1)-Y(0)\mid X=x]$$

$Y(1)$ and $Y(0)$ are potential outcomes under treatment and control; $X$ is pre-treatment context; $\tau(x)$ is the conditional average treatment effect (CATE). Only one potential outcome is observed per rider.

| Segment | Control activation | Treatment activation | Uplift |
|---|---:|---:|---:|
| A | 70% | 72% | 2 pp |
| B | 20% | 35% | 15 pp |

Segment A has higher treated propensity, but B has higher incremental activation.

Random assignment supports identification of average effects. For observational data, conditional exchangeability, positivity and consistency are key assumptions; interference requires additional care.

### 10.2 S-learner and T-learner

S-learner fits one outcome model $m(x,t)$ with treatment as a feature, then estimates $m(x,1)-m(x,0)$. T-learner fits separate treatment and control models:

$$\hat\tau(x)=\hat m_1(x)-\hat m_0(x)$$

$\hat m_t$ predicts the conditional mean under arm $t$. If predictions are 0.35 and 0.20, estimated uplift is 0.15. S-learners may shrink treatment interactions; T-learners may be noisy when one arm has little data.

### 10.3 Policy evaluation

Rank by expected incremental value net of incremental cost, not necessarily uplift alone. Use held-out randomized data for evaluation; compare cumulative incremental outcomes across score groups, Qini/uplift curves and policy value. Avoid using post-treatment variables as targeting features.

For logged randomized actions with known propensity:

$$\hat V(\pi)=\frac1n\sum_{i=1}^n\frac{\mathbf1\{A_i=\pi(X_i)\}R_i}{e(A_i\mid X_i)}$$

$\pi$ is a deterministic target policy, $A_i$ the logged action, $R_i$ observed reward and $e$ logging probability. The indicator equals one for matching actions. With two rows, one matching action with reward 4 and propensity 0.5, and one mismatch, estimated value is $(8+0)/2=4$. Overlap is required; small propensities inflate variance.

### Python lab

~~~python
from sklearn.ensemble import HistGradientBoostingRegressor
# t_train: randomized treatment indicator; y_train: outcome
m0 = HistGradientBoostingRegressor(random_state=42)
m1 = HistGradientBoostingRegressor(random_state=42)
m0.fit(X_train[t_train == 0], y_train[t_train == 0])
m1.fit(X_train[t_train == 1], y_train[t_train == 1])
uplift = m1.predict(X_val) - m0.predict(X_val)
~~~

On independent randomized validation data, bin by predicted uplift and compare treatment-control means within bins. Report uncertainty and cost.

### Memorize and interview practice

- Propensity predicts behavior; uplift predicts incremental change.
- Interview-style question: Can a highly accurate churn model identify optimal coupon recipients? Not necessarily; churn risk does not identify treatment responsiveness.
- Next reading: Chapter 10 OPE, for IPS, doubly robust evaluation and policy comparison.

**Capstone:** Simulate a randomized coupon experiment, fit propensity and uplift models, compare targeting policies at equal spend, and report incremental bookings, uncertainty and guardrails. 

[Back to chapter](./README.md)
