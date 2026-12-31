# Lesson 07 — Decision trees and random forests

## From coefficients to partitions

Linear models combine features using coefficients. Trees instead partition the feature space into regions with similar outcomes.

### 7.1 Decision trees

A classification tree can select splits by reducing Gini impurity:

$$G=1-\sum_{k=1}^C p_k^2$$

$C$ is the number of classes and $p_k$ is the fraction in class $k$. A 50/50 binary node has impurity 0.5; a pure node has zero.

$$\Delta G=G_P-\frac{n_L}{n_P}G_L-\frac{n_R}{n_P}G_R$$

$P,L,R$ denote parent and children; $n$ counts rows. If a balanced parent splits into equally sized children with positive rates 0.2 and 0.8, each child has Gini 0.32 and the gain is 0.18.

~~~text
Airport intent in last 180 days?
├── Yes → High baseline propensity
└── No  → Recent region change?
          ├── Yes → Medium propensity
          └── No  → Low propensity
~~~

Regression trees typically minimize within-node squared error and predict the leaf mean. Deep trees can overfit; control depth and minimum leaf size.

### 7.2 Random forests

Train trees on bootstrap samples and randomly select candidate features at splits. Average predictions:

$$\hat f(x)=\frac1B\sum_{b=1}^B T_b(x)$$

$B$ is number of trees, $T_b(x)$ is tree $b$'s prediction. Predictions 0.2, 0.4, 0.6 average to 0.4. Averaging reduces variance most when individual errors are not highly correlated. Random feature selection helps decorrelate trees.

### Product case

Segment airport riders using travel recency, home-region mismatch and prior ride behavior. Trees capture interactions without manually specifying every cross-feature term. Feature importance is predictive, not causal; impurity importance can favor high-cardinality features.

### Python lab

~~~python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
model = RandomForestClassifier(n_estimators=200,
    min_samples_leaf=30, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print(log_loss(y_val, model.predict_proba(X_val)))
~~~

Compare a single tree against the forest on the same validation set.

### Memorize and interview practice

- Bagging trains learners separately and aggregates them.
- Interview-style question: Why randomly sample features? To reduce correlation among trees and improve the variance reduction from averaging.

**Next:** Instead of fitting trees independently, boosting builds each new tree to correct the current ensemble.

[Back to chapter](./README.md)
