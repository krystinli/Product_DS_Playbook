# Lesson 1: Foundations

[Chapter index](README.md) · [Next](Lesson02_Direct_Method.md)

## Why evaluate offline?
A product team has historical randomized coupon data but wants to estimate the performance of a personalized allocation before spending money on another experiment. Offline policy evaluation (OPE) estimates the value of a new decision rule from logged feedback. It screens policies; online experiments still validate impact.

## Policy and logged data
A policy maps context to action probabilities: $\pi(a\mid x)=P(A=a\mid X=x)$. Here $X$ is pre-decision rider context, $A$ is a coupon action, and $R$ is eight-day bookings. The logging policy $\mu$ generated the data; the target policy $\pi$ is the proposed rule. Record $(X_i,A_i,R_i,p_i)$ with $p_i=\mu(A_i\mid X_i)$.

| Rider | No coupon | 10% | 25% | 50% |
|---|---:|---:|---:|---:|
| A | 20 | ? | ? | ? |
| B | ? | 30 | ? | ? |
| C | ? | ? | 45 | ? |
| D | ? | ? | ? | 60 |

Only the chosen action is observed. A new policy cannot simply look up all its outcomes.

## The estimand
Let $q(x,a)=E[R(a)\mid X=x]$ denote the conditional mean potential reward. Under identification assumptions:

$$V(\pi)=E_X\left[\sum_{a\in\mathcal A}\pi(a\mid X)q(X,a)\right].$$

The action set is $\mathcal A$; the expectation averages over the target population. A deterministic policy chooses one action with probability one.

| Segment (50% each) | 0% | 10% | 25% | 50% |
|---|---:|---:|---:|---:|
| Low sensitivity | 20 | 22 | 23 | 24 |
| High sensitivity | 5 | 9 | 16 | 20 |

Illustrative conditional means, in dollars. Assigning 10% and 25% respectively yields $(22+16)/2=19$. No coupon yields $12.50$, so incremental bookings are $6.50$ per rider. With costs $0.80$ and $2.00$, average cost is $1.40$, and cost per incremental booking dollar is $1.40/6.50=0.215$.

## Remember
Policy is a decision rule, not an outcome model. OPE estimates an average counterfactual, not each person's exact missing outcome. DM predicts, IPS reweights, DR combines both.

## Practice
Calculate the value of offering 50% to everyone. Answer: $22$, or $9.50$ incremental. Next: predict the missing conditional means with Direct Method.
