# Lesson 7: Coupon Policy Evaluation

[Chapter index](README.md) · [Previous](Lesson06_Assumptions_and_Uncertainty.md) · [Next](Lesson08_Offline_Policy_Optimization.md)

## Evaluate reward and cost together
A coupon policy is not successful merely because bookings increase. Estimate bookings $B$ and coupon cost $C$ separately using the same OPE method and population. Let $\pi_0$ be no coupon and $\pi_b$ an incumbent.

$$G(\pi)=V_B(\pi)-V_B(\pi_0),\qquad K(\pi)=V_C(\pi)-V_C(\pi_0).$$

$$\mathrm{Efficiency}(\pi)=\frac{K(\pi)}{G(\pi)},\quad G(\pi)>0.$$

All values are expected dollars per eligible rider. Compare against incumbent using paired differences as well.

## Illustrative frontier
| Policy | Incremental cost | Incremental bookings | Cost / gain |
|---|---:|---:|---:|
| None | 0 | 0 | — |
| A | .04 | .12 | .333 |
| B | .08 | .21 | .381 |
| C | .12 | .26 | .462 |
| D | .09 | .19 | .474 |

D is dominated by B (higher cost, lower gain). Marginal gain per dollar from A to B is $(.21-.12)/(.08-.04)=2.25$; B to C is 1.25. A, B and C are on the upper concave hull with no coupon. Random mixtures can interpolate between policies when the environment permits.

## Production workflow
Use random exploration data for supported strategies, estimate outcome and cost models on training data, build policies on validation data, then estimate paired reward/cost differences on an untouched test set. Bootstrap rider clusters jointly for gain, cost and efficiency. Plot confidence intervals and compare the frontier at matched spend.

## Practice
At a budget of .10, a 50/50 mixture of B and C yields expected gain .235 under linear mixing. Next: optimize the allocation rather than manually selecting policies.
