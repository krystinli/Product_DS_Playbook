# Lesson 05 — Model validation

## From fitting to generalization

Optimization minimizes training loss. Validation asks whether the fitted model works on unseen data.

### 5.1 Train, validation and test

Train estimates parameters; validation chooses hyperparameters; test estimates final generalization performance. Repeatedly tuning against the test set turns it into a validation set.

$$\widehat R=\frac1m\sum_{i=1}^m L(y_i,\hat f(x_i))$$

$m$ is the number of held-out observations, $L$ is per-observation loss and $\hat f$ is the trained predictor. If held-out squared errors are 1, 4 and 9, estimated risk is $14/3$.

### 5.2 Cross-validation

$$CV=\frac1K\sum_{k=1}^K R_k$$

$K$ is the number of folds and $R_k$ is the held-out loss for fold $k$. With equal-sized folds and losses 0.2, 0.3, 0.4, CV loss is 0.3. For unequal folds, weight by fold size if estimating per-row loss.

| Split | Appropriate use |
|---|---|
| Random | Approximately exchangeable independent rows |
| Grouped | Multiple observations per rider |
| Temporal | Predicting future behavior |
| Stratified | Preserve class proportions when appropriate |

Fit imputers, scalers and feature selection inside each training fold. Leakage occurs when information unavailable at prediction time enters features or preprocessing.

### 5.3 Product case

Predict 28-day rider churn at day zero. A feature counting rides during the next 7 days leaks future information. A random session split can also place the same rider in train and test. Use an as-of feature snapshot and a chronological holdout, with label windows fully observed and appropriate gaps where needed.

### Python lab

~~~python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
# X and y must be sorted chronologically; labels must be mature.
model = make_pipeline(StandardScaler(), LogisticRegression())
cv = TimeSeriesSplit(n_splits=5)
scores = -cross_val_score(model, X, y, cv=cv,
                          scoring="neg_log_loss")
print(scores.mean())
~~~

### Memorize and interview practice

- Data leakage is a mismatch between training information and deployment information.
- Interview-style question: Why can random CV overstate performance for a growth model? Answer: temporal drift, repeated riders and future information can make validation artificially easy.

**Next:** When training performance is much better than validation, controlling model complexity becomes important.

[Back to chapter](./README.md)
