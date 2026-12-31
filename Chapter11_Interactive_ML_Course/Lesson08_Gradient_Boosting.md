# Lesson 08 — Gradient boosting

## From parallel trees to sequential correction

Random forests average independently trained trees. Gradient boosting constructs an additive model one learner at a time.

### 8.1 Additive learning

$$F_m(x)=F_{m-1}(x)+\eta h_m(x)$$

$F_m$ is the ensemble after round $m$, $h_m$ is the new weak learner (including any fitted step size), and $\eta$ is the learning rate.

For squared loss, the negative gradient is the residual $y_i-F_{m-1}(x_i)$. Fit the next tree to these residuals. For other differentiable losses, fit to the corresponding negative gradients rather than raw residuals.

Example: actual bookings are 10, current prediction is 6, and the next tree predicts a correction of 3. With learning rate 0.2, the updated prediction is 6.6. The residual falls from 4 to 3.4.

~~~text
Baseline prediction → residuals → fit small tree
       ↑                              |
       └──── add scaled correction ───┘
~~~

### 8.2 Hyperparameters

| Parameter | Effect |
|---|---|
| Learning rate | Size of each correction |
| Number of rounds | Number of sequential learners |
| Depth / leaf count | Interaction complexity |
| Minimum leaf size | Limits fitting tiny groups |
| Subsampling | Can reduce variance |
| Early stopping | Stop when validation no longer improves |

XGBoost, LightGBM and CatBoost implement related boosting methods with different engineering and regularization choices. For binary logistic loss the additive score is on the log-odds scale; sigmoid converts it to probability.

### Product case

Predict Reels engagement from viewer history, content type and context. Boosted trees can capture nonlinear interactions, but ranking quality, probability calibration and online product impact must be evaluated separately.

### Python lab

~~~python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
for depth in [2, 4, 6]:
    model = HistGradientBoostingClassifier(
        max_depth=depth, learning_rate=.05,
        max_iter=200, early_stopping=False, random_state=42)
    model.fit(X_train, y_train)
    print(depth, log_loss(y_val, model.predict_proba(X_val)))
~~~

Use the external validation set to select complexity. Do not tune on the final test set.

### Memorize and interview practice

- Boosting performs stagewise optimization in function space.
- Interview-style question: Why can a smaller learning rate need more trees? Each tree contributes a smaller correction.

**Next:** Better model fit is useful only if the evaluation metric matches the business decision.

[Back to chapter](./README.md)
