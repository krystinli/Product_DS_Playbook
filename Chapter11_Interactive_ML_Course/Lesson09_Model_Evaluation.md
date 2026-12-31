# Lesson 09 — Feature engineering and model evaluation

## From predictive models to product decisions

We now have several algorithms. Choosing among them requires a clear prediction target, valid features and metrics aligned with the decision.

### 9.1 Feature engineering

Define the prediction timestamp and observation window. Build recency, frequency, monetary value, ratios and contextual features using only available information. Handle missingness explicitly; fit transformations on training data. Monitor drift, missing rates and feature availability in production.

### 9.2 Classification metrics

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN}$$

$TP$ is true positives, $FP$ false positives and $FN$ false negatives. If 100 flagged riders include 30 actual positives, with 60 positives in total, precision is 30% and recall is 50%.

$$F_1=\frac{2PR}{P+R}$$

$P,R$ denote precision and recall. In this example F1 is 0.375. ROC-AUC measures ranking across thresholds (equivalently positive-negative ordering with half credit for ties); PR-AUC focuses on positive-class retrieval and depends on prevalence. Calibration asks whether predicted probabilities agree with observed frequencies.

### 9.3 Decision thresholds

For a simplified binary decision with benefit $B$ for a true positive and cost $C$ for a false positive, expected net value is $pB-(1-p)C$. Act when:

$$p>\frac{C}{B+C}$$

Here $p$ is calibrated probability. If benefit is 9 and cost is 1, the threshold is 0.1. This assumes zero payoff for not acting and constant payoffs; capacity and heterogeneous costs change the rule.

For coupons, response probability alone is insufficient because some riders would ride without treatment.

### Product case

For fraud review, prioritize expected avoided loss under review capacity rather than accuracy. For rider activation, report calibration and lift by score decile, then test the actual targeting policy.

### Python lab

~~~python
from sklearn.metrics import precision_score, recall_score, roc_auc_score
p = model.predict_proba(X_val)[:, 1]
print("AUC", roc_auc_score(y_val, p))
for t in [.1, .3, .5, .7]:
    pred = p >= t
    print(t, precision_score(y_val, pred, zero_division=0),
          recall_score(y_val, pred, zero_division=0))
~~~

### Memorize and interview practice

- Ranking, calibration and business utility are distinct.
- Interview-style question: Why is 99% accuracy misleading at 1% prevalence? Predicting everyone negative achieves 99% accuracy with zero recall.

**Next:** Prediction tells us who is likely to act. Causal ML asks whose behavior changes because of our action.

[Back to chapter](./README.md)
