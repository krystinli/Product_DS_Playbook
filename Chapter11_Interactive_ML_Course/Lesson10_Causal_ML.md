# Lesson 10 — Causal ML, Uplift Modeling & Policy Evaluation

> **Level:** Experienced Product/Decision DS · **Study:** 50–65 minutes + capstone  
> **Prerequisite:** [Lesson 09: Model Evaluation](Lesson09_Model_Evaluation.md)  
> **Curriculum note:** Causal ML/uplift is a Product DS extension **beyond** the core Andrew Ng Machine Learning Specialization, not a claim that this topic is a module of that official specialization.

## 10.0 The final conceptual transition: prediction → intervention

Previous lessons focused on predicting which riders take rides, churn, or engage. But a Product/Decision DS often needs to select an *action*: should we give a rider 10% off, communicate without an incentive, or do nothing?

A rider can have high conversion probability with or without treatment. Giving that rider a coupon may waste money. Our new target is **how much the action changes the outcome**, not simply the observed outcome.

### Learning objectives

By the end, explain potential outcomes, distinguish ATE from CATE and propensity, identify assumptions, implement S/T/X-learners conceptually, understand doubly robust evaluation and offline policy value, and translate uplift into cost-constrained decisions.

## 10.1 The fundamental problem of causal inference

For rider $i$ define two potential outcomes:

$$
Y_i(1)=\text{outcome if rider }i\text{ receives the coupon},
$$

$$
Y_i(0)=\text{outcome if rider }i\text{ does not receive the coupon}.
$$

The individual treatment effect is

$$
\tau_i=Y_i(1)-Y_i(0).
$$

The fundamental difficulty: for each rider, we observe **only one** potential outcome.

With treatment indicator $T_i\in\{0,1\}$, the observed outcome is

$$
Y_i=T_iY_i(1)+(1-T_i)Y_i(0).
$$

Therefore, even a perfectly accurate prediction model of observed $Y$ is not enough to know $\tau_i$.

### Average and conditional effects

$$
ATE=E[Y(1)-Y(0)]
$$

is the **average treatment effect** in a target population.

$$
\boxed{\tau(x)=E[Y(1)-Y(0)\mid X=x]}
$$

is the **conditional average treatment effect** (CATE), also called an uplift function. $X$ contains pre-treatment user features; $\tau(x)$ is the expected incremental response for similar users.

**Worked example**

| Rider segment | Control ride rate | Coupon ride rate | Incremental lift |
|---|---:|---:|---:|
| A: Frequent travelers | 70% | 72% | +2 percentage points |
| B: Occasional travelers | 20% | 35% | +15 percentage points |
| C: Deep churn | 2% | 3% | +1 percentage point |

A regular propensity model ranking treated conversion would prioritize A. An uplift policy prioritizes B if value and cost are comparable. There may be no reason to spend on A despite its high baseline ride probability.

### ATE calculation

<img src="assets/uplift_vs_propensity.svg" width="700" alt="Contrasting higher coupon conversion in segment A with much higher treatment uplift in segment B.">

Suppose a randomized experiment has 10,000 riders per arm; 2,700 ride in treatment and 2,400 in control. Difference in mean outcomes is $0.27-0.24=0.03$, or **+3 percentage points**. This is the estimated population-average effect for the randomized study cohort, assuming the experiment and measurement are valid. It is not automatically each rider's effect.

## 10.2 Why randomized experiments are powerful

Let $T$ be the assigned offer and $X$ be pretreatment covariates. Randomization aims to make treatment independent of potential outcomes:

$$
T\perp\!\!\!\perp\big(Y(0),Y(1)\big).
$$

Under correct randomization, measurement, sufficient sample size and no major interference, treatment-control mean differences identify ATE.

For **observational** treatment assignment, identification typically requires conditional exchangeability:

$$
\{Y(0),Y(1)\}\perp\!\!\!\perp T\mid X,
$$

along with *positivity* (both actions possible for compared covariate values) and *consistency* (the recorded action corresponds to the intervention being studied).

### Where product experiments get tricky

- **Interference:** One rider's treatment changes another rider's experience through pricing, supply or network effects.
- **Noncompliance/exposure:** Assignment differs from actually seeing or redeeming a coupon.
- **Post-treatment bias:** Conditioning on whether someone price-checked after seeing a coupon can distort assignment comparisons.
- **Unequal assignment:** Stratified or targeted experiments may use known assignment probabilities.
- **Timing and seasonality:** Travel patterns change over time; model both treatment and control consistently.
- **Power:** A subgroup CATE estimate can be noisy even when overall ATE is precisely estimated.

**Lyft example:** If we precommunicate an offer and then analyze only riders who opened the offer screen, that group is selected *after treatment*. Comparing such subgroups naively can compromise causal interpretation.

## 10.3 Propensity prediction vs. response/uplift prediction

Three functions often get conflated:

$$
m_0(x)=E[Y\mid T=0,X=x],
$$

$$
m_1(x)=E[Y\mid T=1,X=x],
$$

$$
\tau(x)=m_1(x)-m_0(x).
$$

$m_0$ predicts untreated outcomes; $m_1$ treated outcomes. Their difference estimates conditional effect if identification assumptions hold.

**Important:** The *treatment propensity* in causal inference has a different meaning:

$$
e(x)=P(T=1\mid X=x).
$$

It measures the probability of receiving treatment (the logging/randomization mechanism), **not** the probability of the ride outcome and **not** uplift.

In randomized experiments, $e(x)$ is specified by design. In observational studies it must usually be estimated and cannot fix unmeasured confounding by itself.

## 10.4 S-learner, T-learner and X-learner

These approaches use standard supervised learning algorithms as building blocks (including forests and boosted trees from Lessons 07–08).

### S-learner — a single outcome model

Fit a model including treatment as a feature:

$$
\hat m(x,t)\approx E[Y\mid X=x,T=t],
$$

then estimate

$$
\hat\tau_S(x)=\hat m(x,1)-\hat m(x,0).
$$

**Advantages:** Simple pipeline, information sharing across arms.  
**Risks:** Strong regularization or an inflexible model may ignore treatment; interactions with treatment must be learnable.

### T-learner — two outcome models

Train separate models:

$$
\hat m_1(x)\approx E[Y\mid X=x,T=1],\qquad
\hat m_0(x)\approx E[Y\mid X=x,T=0],
$$

and subtract:

$$
\hat\tau_T(x)=\hat m_1(x)-\hat m_0(x).
$$

**Worked example:** For a particular feature profile, control model predicts 0.20 and treatment model 0.35. Estimated uplift is 0.15, or +15 percentage points.

**Advantages:** Flexible arm-specific patterns.  
**Risks:** Small treatment groups or rare outcomes make separate models noisy; two prediction errors accumulate in their difference.

### X-learner — impute effects then learn them

An X-learner first fits both outcome functions, then forms imputed individual treatment-effect proxies:

$$
D_i^{(1)}=Y_i-\hat m_0(X_i)\quad\text{for treated }i,
$$

$$
D_i^{(0)}=\hat m_1(X_i)-Y_i\quad\text{for control }i.
$$

Fit separate effect models to the two sets of pseudo-outcomes and combine them using a weighting strategy. This can be useful for imbalanced treatment assignments and heterogeneous effects, though its validity still depends on identification and good nuisance models.

### Comparison

| Learner | Models fit | Main strength | Main limitation |
|---|---|---|---|
| S | One outcome model including treatment | Simple, pools data | Can ignore treatment |
| T | Two arm-specific outcome models | Flexible heterogeneity | High variance if arm small |
| X | Arm-specific outcomes + imputed effects | Exploits arm imbalance | More modeling complexity |
| Doubly robust / R-style approaches | Outcomes + treatment propensity | Helps reduce nuisance model bias | Requires overlap, careful estimation |

**Interview trap:** A larger treatment-response prediction does not by itself establish a better CATE model. Evaluate uplift with independent experimental data.

## 10.5 A practical problem: uplift labels are unobservable

We cannot directly calculate the true $\tau_i$ for each rider, so ordinary per-rider MSE against "true uplift" cannot be computed.

Instead, rank users by predicted uplift, partition into bins, and estimate the **treatment-control difference in each bin** using randomized holdout data. For a score decile $d$:

$$
\widehat\tau_d
=\bar Y_{T=1,d}-\bar Y_{T=0,d}.
$$

For a binary outcome, each term is an observed ride rate in that treatment arm and score bin. Apply randomization weights if the assignment design is unequal.

**Illustrative evaluation:**

| Predicted-uplift decile | Treatment ride rate | Control ride rate | Estimated uplift |
|---|---:|---:|---:|
| Top 10% | 27% | 12% | +15 pp |
| Middle | 20% | 16% | +4 pp |
| Bottom 10% | 18% | 20% | -2 pp |

This is exactly what a useful targeting model should reveal: high-lift riders rank above low- or negative-lift riders. Include uncertainty intervals; small bins can be noisy.

**Qini and uplift curves** summarize cumulative incremental response as we target progressively more riders. They must be constructed using valid treatment/control comparisons and appropriate normalization; merely plotting cumulative observed conversions for the treated group is not a causal uplift curve.

## 10.6 From uplift to a coupon decision

If a coupon costs $C_i$ in expectation and each incremental ride contributes economic value $V_i$, a simplified per-rider value is

$$
\Delta U_i=V_i\tau(X_i)-E[\text{coupon cost}\mid X_i,T_i=1].
$$

$V_i$ is value per incremental outcome, $\tau(X_i)$ is treatment-induced change in outcome probability, and expected coupon cost may include *infra-marginal spend*—discounts paid to riders who would have ridden anyway.

**Important:** Expected coupon redemption cost is not simply the cost of incremental rides. A coupon may be redeemed on baseline rides, making cost per incremental booking much worse than its apparent discount amount.

### Budget-constrained policy

Choose an action $a_i\in\{0,1\}$ for each eligible rider:

$$
\max_{a_1,\ldots,a_N}\sum_{i=1}^{N}a_i\Delta U_i
\quad\text{subject to}\quad
\sum_{i=1}^{N}a_i C_i\le B.
$$

$B$ is the spending budget, $N$ the population, $a_i=1$ means targeting rider $i$, and $C_i$ is expected cost. This is a stylized knapsack-like policy. If costs are uniform and there are no other constraints, rank by estimated net benefit. When costs vary, a simple ratio ranking can be a useful heuristic, but may not solve the exact discrete optimization.

**Lyft resurrection connection:** Compare candidate variants against the existing **cost–incremental bookings frontier**, not against only one incumbent campaign. Distinguish observed test-arm effects from modeled counterfactuals; respect efficiency guardrails and segment comparability.

## 10.7 Offline policy evaluation (OPE): evaluate before launching

Suppose historic randomized experiments logged user features $X_i$, action $A_i$, reward $R_i$, and probability $e(A_i\mid X_i)$ of the logged action.

For a deterministic proposed policy $\pi(X)$, the inverse propensity score (IPS) estimate is

$$
\boxed{
\hat V_{\mathrm{IPS}}(\pi)=
\frac1N\sum_{i=1}^N
\frac{\mathbf1\{A_i=\pi(X_i)\}R_i}{e(A_i\mid X_i)}
}.
$$

- $\pi(X_i)$ is the action the new policy would choose.
- $\mathbf1\{\cdot\}$ equals 1 when logged and proposed actions match.
- $e(A_i\mid X_i)$ is the historical probability of the logged action.
- $R_i$ is the observed reward, such as adjusted bookings net of coupon costs.

### Why weighting works

When the logged policy chooses an action only 20% of the time, matching observations represent a larger group that the new policy would treat consistently. Their importance weight becomes $1/0.2=5$.

**Example:** Two equally weighted logged observations: rider A matches the new policy, with reward 4 and logging probability 0.5; rider B mismatches. IPS value is $(4/0.5+0)/2=4$.

### IPS failure modes

1. **No overlap (positivity):** If the old policy never chose a target action for some feature group, data cannot identify that policy's value there.
2. **Large weights:** Very small propensities create high variance.
3. **Logging bias:** Missing, incorrect, or post-action propensity records invalidate estimates.
4. **Reward misdefinition:** Optimizing booked rides without coupon cost may select an unprofitable policy.
5. **Changing action semantics:** An offer delivered with different UX or terms is not necessarily the same intervention.

### Doubly robust (DR) evaluation

Combining a reward model $\hat q(x,a)\approx E[R\mid X=x,A=a]$ with importance weighting gives

$$
\hat V_{\mathrm{DR}}(\pi)=\frac1N\sum_{i=1}^N
\left[
\hat q(X_i,\pi(X_i))
+\frac{\mathbf1\{A_i=\pi(X_i)\}}{e(A_i\mid X_i)}
\left(R_i-\hat q(X_i,A_i)\right)
\right].
$$

The first term predicts new-policy value; the second corrects errors using matching logged observations. Under suitable assumptions (including consistency, conditional exchangeability, overlap and correct specifications), DR can be consistent if either the outcome model or propensity model is correct. It is **not** immune to unmeasured confounding or unsupported actions. Use cross-fitting or independent folds to limit nuisance-model overfitting.

**Bridge to repository:** See [Chapter 10 — OPE](../Chapter10_OPE/) for a dedicated sequence on counterfactual policy evaluation.

## 10.8 Python project: simulated randomized coupon test

The code below creates **synthetic data** with known heterogeneous treatment effects. It is not Lyft user data.

~~~python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 12000
recency = rng.uniform(0, 1, n)
airport_history = rng.binomial(1, .3, n)
X = pd.DataFrame({
    "recency": recency,
    "airport_history": airport_history
})
# Randomized treatment assignment: 50/50
t = rng.binomial(1, .5, n)

# Simulated control outcome, plus heterogeneous additive effect
baseline = 0.08 + 0.12 * airport_history + 0.05 * (1-recency)
true_uplift = 0.01 + 0.12 * (recency > .5) * (airport_history == 0)
p = np.clip(baseline + t * true_uplift, 0, 1)
y = rng.binomial(1, p)

train_idx, val_idx = train_test_split(
    np.arange(n), test_size=.3, random_state=21
)
m0 = HistGradientBoostingRegressor(
    max_iter=150, max_leaf_nodes=10, random_state=42
)
m1 = HistGradientBoostingRegressor(
    max_iter=150, max_leaf_nodes=10, random_state=42
)
m0.fit(X.iloc[train_idx][t[train_idx] == 0],
       y[train_idx][t[train_idx] == 0])
m1.fit(X.iloc[train_idx][t[train_idx] == 1],
       y[train_idx][t[train_idx] == 1])

uplift_hat = m1.predict(X.iloc[val_idx]) - m0.predict(X.iloc[val_idx])
val = pd.DataFrame({
    "uplift_hat": uplift_hat,
    "treatment": t[val_idx],
    "outcome": y[val_idx]
})
val["bin"] = pd.qcut(
    val["uplift_hat"].rank(method="first"), q=5, labels=False
)
for group, d in val.groupby("bin"):
    treated = d.loc[d.treatment == 1, "outcome"]
    control = d.loc[d.treatment == 0, "outcome"]
    if len(treated) and len(control):
        print(group, "n=", len(d),
              "observed uplift=", treated.mean() - control.mean())
~~~

**Why regression learners for a binary target?** They estimate conditional means; a binary-outcome classifier using predict_proba could also be used. T-learners are a baseline, not necessarily the best estimator.

### Extension: compare three policies

1. Randomly offer coupons to 10% of eligible riders.
2. Offer to the 10% with highest **observed ride propensity**.
3. Offer to the 10% with highest **estimated uplift**.

Compare *incremental value at equal budget* on an independent evaluation sample. In the simulation you can use the known true uplift as a diagnostic, but in real data you must estimate incremental outcomes from randomized comparisons or valid OPE methods.

**Deliverable:** One chart for incremental rides by cumulative budget; a table of uncertainty and estimated coupon cost; a 30-second recommendation that states identification limitations.

## 10.9 Interview-style questions

**Q1. Why isn't a churn propensity model enough to target retention coupons?** It predicts churn, not which churn is preventable by treatment.

**Q2. What does randomization identify?** Under the experimental design's assumptions, differences in average outcomes identify average causal effects for the randomized population; it doesn't reveal every individual's effect.

**Q3. Why can't we calculate uplift MSE per rider?** We observe only one potential outcome for each rider; individual causal labels are unavailable.

**Q4. S-learner vs T-learner?** S uses one outcome model including treatment; T fits separate models by arm. The best depends on sample size and heterogeneity.

**Q5. Why is inverse propensity weighting unstable under rare actions?** Weights $1/e$ become large, amplifying noise.

**Q6. What would prevent a new real-time flash-coupon policy from being evaluated using historical logs?** Lack of action overlap, missing decision-time features, incorrect logging probabilities, or different intervention semantics.

**Q7. If your top uplift decile has no measured positive lift, what do you check?** Evaluation uncertainty, randomized holdout, segment size, label maturity, model leakage, treatment heterogeneity and action definitions.

## 10.10 Your 30-second Staff DS decision framework

> **Decision:** Which intervention, for which users, and at what cost?  
> **Identification:** Randomized experiment, valid observational assumptions, or supported logged policy?  
> **Model:** Predict the *difference* between treated and untreated outcomes.  
> **Validation:** Independent uplift-by-decile, policy value, uncertainty and drift.  
> **Action:** Target if incremental value exceeds cost and guardrails; test before broad rollout.

### Things to memorize

1. Potential outcomes: $Y(1),Y(0)$.
2. CATE: $\tau(x)=E[Y(1)-Y(0)\mid X=x]$.
3. Treatment propensity $e(x)=P(T=1\mid X=x)$ is **not** outcome propensity.
4. S/T/X-learners estimate heterogeneous effects using supervised learners.
5. IPS requires action overlap and correct logging probabilities.
6. Doubly robust estimators combine outcome modeling and propensity correction.
7. **AUC is not uplift. Incremental bookings per dollar, valid identification and uncertainty determine the decision.**

### Course capstone

Build a two-stage coupon targeting prototype: (a) pre-intent communication or base offer; (b) a constrained upgrade after real-time rider intent. Define actions, logging propensities, state-dependent features, treatment effects, OPE assumptions and a safe online experimental plan. Compare policies on a matched **incremental bookings–coupon cost frontier**, with a no-coupon baseline.

---
**Further reading:** [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) for predictive ML foundations; [Causal Inference: The Mixtape](https://mixtape.scunning.com/) for causal identification; [Chapter 10 OPE](../Chapter10_OPE/) for the policy-evaluation deep dive. This chapter is a Product DS extension, independently authored.