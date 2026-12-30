# Lesson 6: Assumptions and Uncertainty

[Chapter index](README.md) · [Previous](Lesson05_Doubly_Robust.md) · [Next](Lesson07_Coupon_Policy_Evaluation.md)

## What makes OPE credible?
1. Consistency: observed reward equals the potential reward for the assigned, well-defined action.
2. Conditional exchangeability: $R(a)\perp A\mid X$; randomized assignment usually supports this.
3. Positivity: $\pi(a\mid x)>0$ implies $\mu(a\mid x)>0$.
4. Comparable population, reward horizon and environment; no relevant interference unless explicitly modeled.

Randomized exploration is especially useful because known propensities remove the need to estimate them.

## Diagnostics and uncertainty
For a fixed policy and independent evaluation observations, write an estimator as the mean of scores $Z_i$ (e.g. DR scores).

$$\widehat{\mathrm{SE}}=\frac{s_Z}{\sqrt n},\qquad
\mathrm{CI}_{95\%}\approx\bar Z\pm1.96\widehat{\mathrm{SE}}.$$

$s_Z$ is sample standard deviation, $n$ sample size. With $n=10{,}000$, $s_Z=4$, and $\bar Z=0.20$, SE = 0.04 and interval = [0.122, 0.278]. For repeated rider decisions, cluster by rider; for geo experiments, respect geographic assignment. Use paired policy score differences for policy comparisons. Ratio metrics need a joint bootstrap or appropriate delta method; near-zero denominators are unstable.

## Failure scenarios
A new coupon never appeared in exploration: no nonparametric identification. A future ride price is used as if known at initial assignment: leakage. Marketplace spillovers alter prices or supply: historical outcomes may not transport to full rollout. Choosing the highest estimated policy on a test set: winner's curse.

## Checklist
Freeze policies before final evaluation; verify logged action probabilities and eligibility; inspect ESS and weights; compare DM/IPS/SNIPS/DR; validate against known experiment arms; assess temporal drift; report intervals and limitations.

## Practice
If a coupon has zero probability for a segment, neither DR nor IPS can identify its value there. Next: extend evaluation to business outcomes and spend.
