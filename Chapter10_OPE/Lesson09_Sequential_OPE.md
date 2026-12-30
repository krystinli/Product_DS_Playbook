# Lesson 9: Sequential OPE

[Chapter index](README.md) · [Previous](Lesson08_Offline_Policy_Optimization.md) · [Next](Lesson10_Python_Capstone.md)

## Why stacking is different
An initial coupon can change whether a rider opens the app, which fares they see, and whether a subsequent flash coupon is offered. These later variables are affected by earlier actions. A single-step model cannot treat them as baseline context.

A trajectory has histories $H_t$, actions $A_t$, and rewards $R_t$. A policy chooses $\pi_t(a\mid H_t)$; the logging policy is $\mu_t$.

$$W_t=\prod_{s=1}^{t}\frac{\pi_s(A_s\mid H_s)}{\mu_s(A_s\mid H_s)},\qquad
\widehat V_{\mathrm{PDIS}}=\frac1n\sum_i\sum_{t=1}^{T}\gamma^{t-1}W_{it}R_{it}.$$

$T$ is decision horizon, $\gamma$ is discount factor (use 1 for undiscounted fixed-horizon bookings), and $W_t$ is cumulative importance weight. Sequential exchangeability and positivity must hold at each relevant history.

## Worked example
Two decisions, both matching the target, with logged probabilities .5 and .25. Then $W_1=2$, $W_2=8$. For rewards 1 and 3 and $\gamma=1$, the trajectory contribution is $2(1)+8(3)=26$. If the second action does not match, $W_2=0$ but the first reward remains weighted by 2. Large trajectory weights explain why sequential evaluation is difficult.

## Practical alternative
Randomize complete strategies upfront (e.g. batch-only versus batch plus flash under a pre-specified fare threshold). Treat the assigned strategy as one action and measure intention-to-treat reward over a fixed horizon. This avoids estimating each intermediate decision but requires exploration coverage of the complete strategy. Data from an unconditional flash strategy cannot by itself establish the value of a new threshold without further assumptions or appropriate second-stage randomization.

## Remember
Do not condition initial treatment-effect estimates on post-treatment sessions or fare. Sequential DR and fitted Q evaluation are advanced alternatives. Next: integrate the single-step estimators in a reproducible project.
