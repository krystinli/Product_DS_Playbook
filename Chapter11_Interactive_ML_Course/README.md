# Chapter 11 — Machine Learning 101: In-Depth Field Course

**For experienced Product/Decision Data Scientists** · **Primary format:** standalone Markdown textbooks · **Level:** foundational theory → Staff-level applications

This is an **independently written, more comprehensive companion course** inspired by the teaching progression in Andrew Ng's Machine Learning course / modern [Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) (Stanford Online + DeepLearning.AI). It includes the mathematical intuition, step-by-step derivations, bias/variance diagnostics, information gain and tree ensembles emphasized there, plus advanced Product DS decision science. **It is not a reproduction or official adaptation** of the course's transcripts, exercises or notebooks.

We are intentionally skipping Lessons 01–03 because those were previously studied. Lessons 04–10 are complete original chapters built around the earlier ten-lesson plan.

## Start here

| Lesson | Topic | Topics to master |
|---|---|---|
| [04 — Loss and Optimization](Lesson04_Loss_and_Optimization.md) | How models learn | Half-MSE; cost vs parameters; OLS gradient derivation; logistic cross-entropy; vectorization; feature scaling; numerical gradient checks |
| [05 — Model Validation](Lesson05_Model_Validation.md) | How we know whether they work | Train/CV/test; K-fold and temporal splits; **bias versus variance**; **learning curves**; **error analysis**; leakage and dataset mismatch |
| [06 — Regularization](Lesson06_Regularization.md) | How we prevent overfitting | **L2 derivation**, L1/L2/Elastic Net; regularized logistic gradients; scaling; hyperparameter diagnosis; early stopping |
| [07 — Trees and Random Forests](Lesson07_Trees_and_Random_Forests.md) | How nonlinear models partition data | **Entropy and information gain**; Gini; threshold selection; pruning; **bagging**; bootstrap, OOB, forest variance |
| [08 — Gradient Boosting](Lesson08_Gradient_Boosting.md) | How ensembles correct errors | **Residual boosting**; negative gradients; logistic logits; second-order updates; **XGBoost**; tuning and early stopping |
| [09 — Features and Evaluation](Lesson09_Model_Evaluation.md) | How to evaluate for product decisions | Prediction contracts; precision/recall; ROC/PR; calibration; threshold utility; error slicing; **softmax, neural networks, SVM, K-means, PCA, anomaly detection and recommenders** |
| [10 — Causal ML and Uplift](Lesson10_Causal_ML.md) | How to choose actions, not just predict | Potential outcomes, ATE/CATE; S-/T-/X-learners; uplift evaluation; **IPS and doubly robust OPE**; cost-aware targeting |

**Estimated workload:** approximately 5–7 hours of reading plus Python labs and a capstone. Each numbered lesson is deliberately longer than a five-minute flashcard. Read it in small sections instead of rushing the formulas.

## Teaching design

Each chapter uses its own diagrams where helpful (five clean SVG illustrations are stored under [assets](assets/)). The figures use explicit adjustable Markdown HTML image widths.

Every chapter follows a cumulative sequence:

1. **Previously learned → new problem.** Explain why the next method exists.
2. **Intuition and product question.** Make the problem tangible before the math.
3. **Formal equation.** Explain notation and what the objective measures.
4. **Worked numerical example.** Calculate values by hand before coding.
5. **Algorithm/diagnostics.** Learn when the technique works and where it breaks.
6. **Lyft, Meta or Capital One use case.** Translate method into product decisions.
7. **Python lab and interview drills.** Reproduce, diagnose and justify decisions.
8. **Memorization and transition.** Summarize the core insight and bridge to the next lesson.

### Mathematical notation

Math is written using GitHub-supported LaTeX in inline $...$ and display $$...$$. Use conventional notation in lessons (e.g. $e^x$, $\sum_i$, $\partial J/\partial w$); reserve code syntax for Python samples.

## How to study as a Product DS

- **Pass 1 — Intuition:** Explain the method to a PM in one minute.
- **Pass 2 — Mathematical depth:** Derive one key formula and calculate the numerical example without looking.
- **Pass 3 — Implementation:** Run the Python lab; change a hyperparameter and explain why results move.
- **Pass 4 — Staff-level judgment:** Specify population, leakage controls, relevant business metric, assumptions, risks and shipping criterion.

### Suggested capstone

Use a synthetic rider activation or coupon dataset to compare:

1. Logistic regression → Ridge-regularized logistic regression.
2. Decision tree → random forest → gradient-boosted trees.
3. Rank-quality metrics versus calibration and expected policy value.
4. Predictive propensity targeting versus experimental uplift targeting.

Deliver an **executive summary under 30 seconds**, a supporting technical notebook and a table of limitations. Treat simulated results as illustrations, never as real Lyft or Meta measurements.

## Relationship to Andrew Ng's courses

| Official-course concept | In this field course |
|---|---|
| Linear and logistic cost functions, gradient descent | Lesson 04 (building on earlier Lessons 02–03) |
| Evaluation, high bias/high variance, learning curves and ML advice | Lessons 05–06 |
| Regularization for linear and logistic regression | Lesson 06 |
| Entropy/information gain, decision trees, forests, boosted trees | Lessons 07–08 |
| Neural network forward propagation, nonlinearity and softmax | Lesson 09 overview; **not** a full neural-network course |
| Data-centric error analysis and realistic evaluation design | Lessons 05 and 09 |
| Causal uplift and offline policy evaluation | Lesson 10 — **our Product DS extension**, not part of the official core specialization |

For deeper study, consult the original course itself:
- [Machine Learning Specialization — overview](https://www.coursera.org/specializations/machine-learning-introduction)
- [Advanced Learning Algorithms — decision trees and ensembles](https://www.coursera.org/learn/advanced-learning-algorithms/)
- [Machine Learning Yearning — ML project strategy](https://www.deeplearning.ai/resources/machine-learning-yearning/)

## Repository notes and limitations

- The original standalone [interactive HTML version](index.html) is retained as an **archive**. The seven linked Markdown files are the current primary reading material.
- Lessons 04–10 are **new, original synthesis** of the earlier curriculum; they are not a recovered verbatim August 22 transcript and do not include official paid course notebooks.
- Python labs are instructional and expect datasets or arrays prepared as described. Use a reproducible environment to run them. They should not be interpreted as production-ready pipelines without tests.
- Product use cases are **synthetic or conceptual**; no company-confidential user data is included.
- Interview questions are **original interview-style practice**, not claimed to have appeared in any named employer's interview.

```
Continue with Lesson X. Use the same comprehensive first-principles teaching style, with interactive visuals, mathematical derivations, worked examples and Product DS applications.
```
