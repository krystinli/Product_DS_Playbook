# Lesson 06 — Overfitting and regularization

## From validation to complexity control

Validation exposes overfitting. Regularization changes the training objective to discourage unnecessarily complex models.

### 6.1 Bias and variance

For squared loss at a fixed feature vector, assuming independent zero-mean outcome noise:

$$E[(Y-\hat f(x))^2]=\text{Bias}^2+\text{Variance}+\sigma^2$$

Bias is the difference between the average fitted prediction and the true conditional mean; variance is how much fitted predictions vary across training samples; $\sigma^2$ is irreducible conditional noise. If the three components are 4, 9 and 2, expected error is 15.

A simple model may underfit; a flexible model may fit noise. The best complexity is chosen using held-out data.

### 6.2 Ridge and Lasso

$$J_{\text{Ridge}}=J_{\text{data}}+\lambda\sum_{j=1}^p w_j^2$$

$$J_{\text{Lasso}}=J_{\text{data}}+\lambda\sum_{j=1}^p |w_j|$$

$p$ is the number of penalized coefficients, $w_j$ is coefficient $j$, and $\lambda$ controls penalty strength. Intercepts are usually not penalized. For weights (3,4) and $\lambda=0.1$, Ridge adds 2.5 and Lasso adds 0.7 to the data loss. These penalties are not directly comparable at equal numerical lambda.

Ridge shrinks coefficients; Lasso can set coefficients exactly to zero. Elastic Net combines both. Standardize features so units do not arbitrarily determine penalty strength.

### Product case

A Capital One-style credit risk model has overlapping utilization features. Ridge can stabilize predictions, while Lasso can yield a sparse model but may select unstable representatives among correlated features. Neither resolves confounding.

### Python lab

~~~python
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
for alpha in [.01, .1, 1, 10]:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    mse = -cross_val_score(model, X, y, cv=5,
                           scoring="neg_mean_squared_error").mean()
    print(alpha, mse)
~~~

Use continuous outcomes and an appropriate splitter. Compare train and validation curves.

### Memorize and interview practice

- Regularization trades bias for potentially lower variance.
- Interview-style question: Does regularization guarantee better test performance? No; too much penalty causes underfitting.
- Ridge is L2; Lasso is L1. Library-specific objective scaling matters.

**Next:** Linear models can represent nonlinearities with engineered features, but trees discover many interactions automatically.

[Back to chapter](./README.md)
