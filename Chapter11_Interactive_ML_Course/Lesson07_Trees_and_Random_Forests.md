# Lesson 7 — Decision Trees & Random Forests

**Machine Learning 101 · 35–45 minutes + Python lab**

## Study progress checklist

Check off each section as you finish it. Click any section title to jump directly to it. To save your progress, edit this Markdown file and commit the checkbox changes (`[ ]` → `[x]`).

- [ ] [7.1 What is a decision tree?](#71-what-is-a-decision-tree)
- [ ] [7.2 Anatomy of a tree](#72-anatomy-of-a-tree)
- [ ] [7.3 Prediction playground](#73-prediction-playground)
- [ ] [7.4 Decision boundaries](#74-decision-boundaries)
- [ ] [7.5 Node purity](#75-node-purity)
- [ ] [7.6 Entropy: measuring uncertainty](#76-entropy-measuring-uncertainty)
- [ ] [7.7 Why logarithms?](#77-why-logarithms)
- [ ] [7.8 Information gain](#78-information-gain)
- [ ] [7.9 Worked example: rider split](#79-worked-example-rider-split)
- [ ] [7.10 Split laboratory](#710-split-laboratory)
- [ ] [7.11 Gini impurity](#711-gini-impurity)
- [ ] [7.12 Continuous features](#712-continuous-features)
- [ ] [7.13 Recursive partitioning](#713-recursive-partitioning)
- [ ] [7.14 Continuous predictions](#714-continuous-predictions)
- [ ] [7.15 Why a leaf predicts the mean](#715-why-a-leaf-predicts-the-mean)
- [ ] [7.16 Variance reduction](#716-variance-reduction)
- [ ] [7.17 Why trees overfit](#717-why-trees-overfit)
- [ ] [7.18 Tree regularization](#718-tree-regularization)
- [ ] [7.19 Pre-pruning and post-pruning](#719-pre-pruning-and-post-pruning)
- [ ] [7.20 The problem with one tree](#720-the-problem-with-one-tree)
- [ ] [7.21 Ensemble learning](#721-ensemble-learning)
- [ ] [7.22 Bootstrap sampling](#722-bootstrap-sampling)
- [ ] [7.23 Derive the 63.2% result](#723-derive-the-632-result)
- [ ] [7.24 Bagging](#724-bagging)
- [ ] [7.25 Why averaging reduces variance](#725-why-averaging-reduces-variance)
- [ ] [7.26 Correlated ensemble variance](#726-correlated-ensemble-variance)
- [ ] [7.27 Random feature selection](#727-random-feature-selection)
- [ ] [7.28 Complete forest algorithm](#728-complete-forest-algorithm)
- [ ] [7.29 Out-of-bag evaluation](#729-out-of-bag-evaluation)
- [ ] [7.30 Forest hyperparameters](#730-forest-hyperparameters)
- [ ] [7.31 Feature importance](#731-feature-importance)
- [ ] [7.32 Lyft resurrection targeting](#732-lyft-resurrection-targeting)
- [ ] [7.33 Propensity versus uplift](#733-propensity-versus-uplift)
- [ ] [7.34 Capital One credit risk](#734-capital-one-credit-risk)
- [ ] [7.35 Meta Reels engagement](#735-meta-reels-engagement)
- [ ] [7.36 Train trees and forests](#736-train-trees-and-forests)
- [ ] [7.37 Visualize learned splits](#737-visualize-learned-splits)
- [ ] [7.38 Hyperparameter tuning](#738-hyperparameter-tuning)
- [ ] [7.39 Practice checklist](#739-practice-checklist)
- [ ] [7.40 Model comparison](#740-model-comparison)
- [ ] [7.41 Things to memorize](#741-things-to-memorize)
- [ ] [7.42 Common misconceptions](#742-common-misconceptions)
- [ ] [7.43 Interview questions](#743-interview-questions)
- [ ] [7.44 Knowledge checkpoint](#744-knowledge-checkpoint)

---

[Previous: Regularization](Lesson06_Regularization.md) | [Next: Gradient Boosting](Lesson08_Gradient_Boosting.md)

In previous lessons we learned how regression models estimate coefficients, gradient descent optimizes them, and regularization controls complexity. Today we learn a different framework: a sequence of decisions that partitions a population instead of a global weighted function.

<img src="assets/lesson07_tree.svg" width="700" alt="Illustrative rider return decision tree">

# Part I — Decision tree foundations

## 7.1 What is a decision tree?

A decision tree is a supervised learning algorithm that recursively divides observations into smaller, increasingly homogeneous groups based on features. Imagine predicting whether a churned Lyft rider returns within seven days from price checks, historical rides, recency and coupon usage. A tree can learn that historical rides matter differently depending on recent intent, without manually engineering interaction terms.

## 7.2 Anatomy of a tree

| Term | Meaning |
|---|---|
| Root | Entire training population |
| Internal node | Group being split |
| Split | Feature-based decision rule |
| Branch | Outcome of a split |
| Leaf | Terminal group producing a prediction |
| Depth | Number of edges from root to node |

Classification leaves typically predict positive-class proportions. Squared-error regression leaves predict mean outcomes.

## 7.3 Prediction playground

Follow this illustrative, already-trained tree:

- Recent price check? Yes: lifetime rides at least 10 → 60% return probability; otherwise 30%.
- Recent price check? No: recency at most 60 days → 20%; otherwise 5%.

The root contains 1,000 riders; the price-check branch contains 400, split into two groups of 200. The other branch contains 600, split into two groups of 300.

| Price check | Lifetime rides | Recency | Predicted return |
|---|---:|---:|---:|
| Yes | 12 | 45 | 60% |
| Yes | 9 | 45 | 30% |
| No | 12 | 45 | 20% |
| No | 12 | 61 | 5% |

Predictions change abruptly at thresholds. Features can matter only in a particular branch.

## 7.4 Decision boundaries

Without nonlinear features, logistic regression has a linear decision boundary. Standard trees create axis-aligned rectangular regions, approximating complex boundaries with sufficient depth. This flexibility introduces overfitting risk.

<img src="assets/lesson07_boundaries.svg" width="700" alt="Linear versus axis-aligned classification boundaries">

# Part II — How trees learn

## 7.5 Node purity

A pure node contains one class; an impure node contains a mixture. For ten riders, ten returns means pure, eight returns means mostly pure, and five returns means maximum binary impurity. Trees seek splits that reduce weighted child impurity.

## 7.6 Entropy: measuring uncertainty

$$
H(p)=-p\log_2p-(1-p)\log_2(1-p)
$$

Here $p$ is the positive-class proportion, $1-p$ is the negative proportion and $H$ is entropy in bits. Use the limiting convention $0\log_2 0=0$.

<img src="assets/lesson07_impurity.svg" width="700" alt="Entropy and Gini impurity curves">

For 80 returns out of 100 riders:

$$
H(0.8)=-0.8\log_2(0.8)-0.2\log_2(0.2)=0.7219
$$

| Positive proportion | Entropy (bits) |
|---:|---:|
| 0 | 0 |
| 0.2 | 0.722 |
| 0.5 | 1 |
| 0.8 | 0.722 |
| 1 | 0 |

Uncertainty is greatest when both outcomes are equally likely.

## 7.7 Why logarithms?

Information associated with a probability-$p$ event is $I(p)=-\log_2p$. A certain event conveys zero bits; a 50% event conveys one bit; 25% conveys two bits; 12.5% conveys three bits.

Independent-event information adds:

$$
-\log_2(p_1p_2)=-\log_2p_1-\log_2p_2
$$

Entropy is expected information. For $K$ classes:

$$
H=-\sum_{k=1}^{K}p_k\log_2p_k
$$

## 7.8 Information gain

Information gain measures uncertainty eliminated by a split. Weight child entropies by their sample sizes:

$$
IG=H_P-\left(\frac{n_L}{n}H_L+\frac{n_R}{n}H_R\right)
$$

$H_P,H_L,H_R$ are parent and child entropies; $n=n_L+n_R$. The best candidate maximizes gain subject to constraints.

## 7.9 Worked example: rider split

Ten riders, five returned. Parent entropy equals one bit. Price-check split creates two equally sized groups: four of five returned on one side, one of five on the other. Both child entropies equal approximately 0.722.

$$
IG=1-\left(\frac5{10}0.722+\frac5{10}0.722\right)=0.278
$$

<img src="assets/lesson07_split.svg" width="700" alt="Ten riders split into two groups with four and one returns">

| Candidate | Weighted entropy | Gain |
|---|---:|---:|
| Recent price check | 0.722 | 0.278 |
| Lifetime rides at least 10 | 0.971 | 0.029 |
| Previous coupon use | 1.000 | 0 |

The price-check split wins among these illustrative candidates.

## 7.10 Split laboratory

Allocate five positive and five negative observations between children. Calculate child proportions, entropies and weighted gain. Try left-node counts (positive, negative) of (3,2), (4,1), (5,0). Gains are approximately 0.029, 0.278 and 1 respectively. Empty children are invalid. A perfect split eliminates all parent uncertainty.

## 7.11 Gini impurity

$$
G=1-\sum_{k=1}^{K}p_k^2
$$

For binary classification:

$$
G(p)=1-p^2-(1-p)^2=2p(1-p)
$$

Two independent class draws match with probability $p^2+(1-p)^2$; subtract from one to get the probability of different labels.

| Property | Entropy | Gini |
|---|---|---|
| Binary maximum | 1 | 0.5 |
| Minimum | 0 | 0 |
| Computation | Logarithms | Squares |
| Typical algorithm | ID3, C4.5 variants | CART |

Both favor purity, though they need not choose identical splits.

## 7.12 Continuous features

Sort distinct feature values and evaluate thresholds between adjacent values.

| Days since last ride | Returned |
|---:|---:|
| 10 | 1 |
| 20 | 1 |
| 35 | 1 |
| 50 | 0 |
| 70 | 1 |
| 90 | 0 |
| 110 | 0 |
| 150 | 0 |

Between 35 and 50, candidate threshold is $(35+50)/2=42.5$. Evaluate candidates 15, 27.5, 42.5, 60, 80, 100, 130 using information gain. For 42.5, left has three positives, right has one positive and four negatives; gain is $1-(5/8)H(0.2)\approx0.549$. For 80, the opposite split has the same gain.

<img src="assets/lesson07_threshold.svg" width="700" alt="Continuous recency threshold with positive and negative labels">

## 7.13 Recursive partitioning

Repeat split search within each child until a stopping criterion is reached.

~~~mermaid
flowchart TD
A[Training observations] --> B[Evaluate candidate splits]
B --> C[Choose best local impurity reduction]
C --> D[Left child]
C --> E[Right child]
D --> F{Stop?}
E --> G{Stop?}
F -->|Yes| H[Leaf prediction]
G -->|Yes| I[Leaf prediction]
F -->|No| J[Repeat splitting]
G -->|No| K[Repeat splitting]
~~~

This is greedy optimization: maximizing immediate improvement does not guarantee the globally best tree.

# Part III — Regression trees

## 7.14 Continuous predictions

Predict future rides, bookings or Meta Reels watch time. Squared-error regression trees group similar numerical outcomes and produce piecewise-constant predictions.

<img src="assets/lesson07_regression.svg" width="700" alt="Piecewise constant regression tree">

## 7.15 Why a leaf predicts the mean

For outcomes 2, 4 and 6, choose a constant $c$ minimizing

$$
L(c)=\sum_{i=1}^{n}(y_i-c)^2
$$

Differentiate:

$$
\frac{dL}{dc}=-2\sum_{i=1}^{n}(y_i-c)
$$

Set to zero, giving $\sum_i y_i-nc=0$. Therefore:

$$
c^*=\frac1n\sum_{i=1}^{n}y_i=\bar y
$$

| Constant prediction | SSE |
|---:|---:|
| 2 | 20 |
| 3 | 11 |
| 4 | 8 |
| 5 | 11 |
| 6 | 20 |

The mean minimizes squared loss. This connects to Lesson 4: the objective is familiar, but we learn partitions and leaf constants rather than regression coefficients.

## 7.16 Variance reduction

Within-node variance is $V_P=\frac1n\sum_i(y_i-\bar y_P)^2$. Choose splits maximizing

$$
\Delta V=V_P-\frac{n_L}{n}V_L-\frac{n_R}{n}V_R
$$

For outcomes [1,2,3,7,8,9], the parent mean is five and variance is $58/6=9.667$. Split into [1,2,3] and [7,8,9]. Child means are 2 and 8, and both variances are $2/3$. Weighted variance reduction equals nine.

# Part IV — Preventing overfitting

## 7.17 Why trees overfit

Shallow trees may underfit; deep trees can memorize incidental patterns. A single-observation leaf can perfectly describe its training label but estimate future outcomes poorly.

<img src="assets/lesson07_depth.svg" width="700" alt="Training error decreases while validation error eventually increases with depth">

| Maximum depth | Train error | Validation error |
|---:|---:|---:|
| 1 | 29% | 31% |
| 2 | 23% | 25% |
| 3 | 18% | 21% |
| 4 | 13% | 20% |
| 5 | 9% | 22% |
| 6 | 5% | 25% |
| 7 | 2% | 29% |
| 8 | 0% | 33% |

These are illustrative. Depth four minimizes validation error.

## 7.18 Tree regularization

| Parameter | Purpose |
|---|---|
| max_depth | Limit depth |
| min_samples_split | Minimum observations to attempt split |
| min_samples_leaf | Minimum observations per leaf |
| max_leaf_nodes | Limit terminal groups |
| min_impurity_decrease | Require weighted improvement |
| ccp_alpha | Cost-complexity pruning |

A leaf with five riders and five returns does not reliably establish a 100% true return rate. Larger minimum leaves stabilize estimates.

## 7.19 Pre-pruning and post-pruning

Pre-pruning stops growth early; post-pruning grows a larger tree and removes branches with insufficient benefit.

$$
R_\alpha(T)=R(T)+\alpha|T|
$$

$R(T)$ is weighted leaf impurity or error, $|T|$ the number of leaves, and $\alpha$ penalty strength. Just as in Lesson 6, we balance fit against complexity.

<img src="assets/lesson07_pruning.svg" width="700" alt="Large tree compared with a pruned tree">

# Part V — Random forests

## 7.20 The problem with one tree

A small change to training data can change the root split and much of the resulting tree. This high variance motivates combining many trees.

## 7.21 Ensemble learning

An ensemble combines predictions from multiple models. For five return probabilities 70%, 40%, 60%, 80%, 50%, their average is 60%. Random forests create diversity through bootstrap samples and random candidate features.

<img src="assets/lesson07_forest.svg" width="700" alt="Independently trained trees aggregate predictions">

## 7.22 Bootstrap sampling

Draw $n$ observations with replacement from $n$ original observations. Some repeat and others are absent.

Example: original riders 1–10; draws [1,3,3,5,7,7,7,8,9,10]. Unique riders: seven; out-of-bag riders: 2,4,6. Each tree gets another random sample.

## 7.23 Derive the 63.2% result

One draw misses a given observation with probability $1-1/n$. Independent draws yield

$$
P(\text{never selected})=\left(1-\frac1n\right)^n
$$

As $n$ increases, this approaches $e^{-1}\approx0.368$. Its complement is

$$
1-e^{-1}\approx0.632
$$

A bootstrap sample of 100,000 draws has approximately 63,200 distinct riders in expectation; 36,800 are out-of-bag.

<img src="assets/lesson07_bootstrap.svg" width="700" alt="Expected unique in-bag and out-of-bag proportions">

## 7.24 Bagging

Bootstrap aggregating trains $B$ trees independently and averages:

$$
\hat f_{\mathrm{bag}}(\mathbf x)=\frac1B\sum_{b=1}^{B}\hat f_b(\mathbf x)
$$

Regression predictions [3,5,4,8,5] average to five. Classification may use votes or average class probabilities; scikit-learn forests use the latter.

## 7.25 Why averaging reduces variance

For independent predictions, each with variance $\sigma^2$:

$$
\mathrm{Var}(\bar T)=\frac1{B^2}\sum_{b=1}^{B}\mathrm{Var}(T_b)=\frac{\sigma^2}{B}
$$

Scaling a random variable by a constant squares that constant in its variance. Independence removes covariance terms. With 100 independent trees, variance falls to 1% of one tree's variance. Actual forest trees are correlated.

## 7.26 Correlated ensemble variance

Assume equal individual variances and equal pairwise correlation $\rho$. There are $B(B-1)/2$ unique covariance pairs, each with covariance $\rho\sigma^2$.

$$
\mathrm{Var}\left(\sum_b T_b\right)=\sum_b\mathrm{Var}(T_b)+2\sum_{i<j}\mathrm{Cov}(T_i,T_j)
$$

Divide by $B^2$:

$$
\mathrm{Var}(\bar T)=\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
$$

$$
\boxed{\mathrm{Var}(\bar T)=\sigma^2\left[\rho+\frac{1-\rho}{B}\right]}
$$

The shared variance floor is $\rho\sigma^2$; averaging shrinks the remaining component.

<img src="assets/lesson07_variance.svg" width="700" alt="Ensemble variance decreases toward correlation-dependent floors">

For individual variance one:

| Trees | Correlation | Ensemble variance |
|---:|---:|---:|
| 100 | 0.3 | 0.307 |
| 200 | 0.3 | 0.3035 |
| 100 | 0.1 | 0.109 |
| 100 | 0 | 0.01 |

Once the forest is large, reducing correlation may be more valuable than adding trees.

## 7.27 Random feature selection

If recent intent dominates prediction, ordinary bagged trees may repeatedly choose that feature at their roots. At each node, random forests sample a subset of candidate features. For classification, a common default is approximately $\sqrt p$, where $p$ is feature count: nine features gives three candidates. Regression defaults vary; scikit-learn's regressor uses all features by default.

Example features: intent, ride frequency, recency, coupon history, airport usage, region, tenure, average fare, payment type. Randomly select three at each node and search for the best split among them.

Fewer candidate features may reduce correlation but weaken individual trees.

## 7.28 Complete forest algorithm

For each tree: bootstrap observations, recursively split using random candidate feature subsets, and produce leaf predictions. Aggregate all trees. Trees can train in parallel, unlike boosting.

# Part VI — Evaluation

## 7.29 Out-of-bag evaluation

For each training rider, aggregate predictions only from trees that did not train on that rider.

| Tree | Rider in training? | OOB contribution |
|---|---|---:|
| 1 | Yes | Excluded |
| 2 | No | 0.6 |
| 3 | Yes | Excluded |
| 4 | No | 0.4 |
| 5 | No | 0.5 |

OOB prediction = $(0.6+0.4+0.5)/3=0.5$. Repeat for training observations and compute metrics. OOB does not replace temporal validation, group-aware evaluation or an untouched final test set after tuning.

## 7.30 Forest hyperparameters

| Parameter | Effect |
|---|---|
| n_estimators | Number of trees |
| max_features | Diversity versus individual strength |
| max_depth | Individual complexity |
| min_samples_leaf | Leaf stability |
| bootstrap | Sampling with replacement |
| max_samples | Sample size |
| class_weight | Relative class weights |

More trees generally stabilize a conventional forest; marginal gains diminish.

## 7.31 Feature importance

Mean decrease in impurity sums weighted reductions from nodes splitting on feature $j$:

$$
I_j=\sum_{t:v(t)=j}\frac{n_t}{N}\Delta I_t
$$

Here $t$ is a node, $v(t)$ its splitting feature, $n_t/N$ the fraction reaching it, and $\Delta I_t$ the impurity decrease. Forests aggregate and normalize across trees.

Permutation importance measures evaluation performance lost when shuffling a feature. Example baseline validation AUC 0.810:

| Feature | AUC drop |
|---|---:|
| Recent price checks | 0.071 |
| Recency | 0.052 |
| Lifetime rides | 0.032 |
| Coupon history | 0.018 |
| Airport usage | 0.009 |
| Region | 0.003 |

MDI may favor high-cardinality variables. Correlated substitutes can make permutation importance small. Neither establishes causality.

# Part VII — Product DS applications

## 7.32 Lyft resurrection targeting

Predict seven-day return using recency, prior 90-day frequency, recent intent, redemption history, airport use and tenure. Trees discover conditional effects without explicit interaction features.

| Model | Illustrative validation AUC |
|---|---:|
| Logistic regression | 0.74 |
| Ridge logistic | 0.76 |
| Decision tree | 0.71 |
| Random forest | 0.81 |

Higher return-prediction AUC does not establish better coupon targeting.

## 7.33 Propensity versus uplift

| Segment | Without coupon | With coupon | Incremental return |
|---|---:|---:|---:|
| A | 80% | 82% | 2 pp |
| B | 20% | 35% | 15 pp |
| C | 5% | 6% | 1 pp |

Propensity ranks A, B, C. Uplift ranks B, A, C assuming equal costs and value. Treatment effects are hypothetical and require causal identification. Lesson 10 develops this distinction.

## 7.34 Capital One credit risk

Forests can capture nonlinear relationships and interactions among utilization, balance and payment history. Evaluate calibration, explainability, fairness, governance and extrapolation alongside AUC. A Staff-level DS recommends a model that meets decision-system requirements.

## 7.35 Meta Reels engagement

Predict watching beyond 30 seconds using watch history, duration, category and creator engagement. A forest may stabilize interactions learned by individual trees, serving as a tabular baseline rather than necessarily replacing specialized ranking architectures.

# Part VIII — Python implementation

## 7.36 Train trees and forests

Generate synthetic rider data with nonlinear thresholds and an interaction.

~~~python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 10000
df = pd.DataFrame({
    "recency": rng.integers(1, 365, n),
    "lifetime_rides": rng.poisson(15, n),
    "price_checks": rng.poisson(2, n),
    "coupon_history": rng.binomial(1, 0.3, n)
})
logit = (
    -2 + 1.5 * (df["price_checks"] >= 3)
    + 0.8 * (df["recency"] <= 60)
    + 1.2 * ((df["price_checks"] >= 3) & (df["lifetime_rides"] >= 15))
    + 0.3 * df["coupon_history"]
)
p = 1 / (1 + np.exp(-logit))
df["returned"] = rng.binomial(1, p)
~~~

Train and evaluate:

~~~python
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss

X = df.drop(columns="returned")
y = df["returned"]
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)
models = {
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "Deep tree": DecisionTreeClassifier(random_state=42),
    "Regularized tree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=30, random_state=42
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20,
        max_features="sqrt", random_state=42, n_jobs=-1
    )
}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    results.append({
        "model": name,
        "train_auc": roc_auc_score(y_train, p_train),
        "val_auc": roc_auc_score(y_val, p_val),
        "val_log_loss": log_loss(y_val, p_val)
    })
print(pd.DataFrame(results))
~~~

Compare generalization gaps and the effect of regularizing depth and leaf size.

## 7.37 Visualize learned splits

~~~python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(18, 8))
plot_tree(
    models["Regularized tree"], feature_names=X.columns,
    class_names=["Not returned", "Returned"],
    max_depth=2, filled=True, rounded=True
)
plt.show()
~~~

Inspect whether learned thresholds resemble the synthetic generating process. Finite samples and noise can lead to differences.

## 7.38 Hyperparameter tuning

~~~python
from sklearn.model_selection import GridSearchCV
param_grid = {
    "max_depth": [3, 5, 10, None],
    "min_samples_leaf": [5, 20, 50],
    "max_features": ["sqrt", 1.0]
}
search = GridSearchCV(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
    param_grid=param_grid, scoring="roc_auc", cv=5, n_jobs=-1
)
search.fit(X_dev, y_dev)
print(search.best_params_, search.best_score_)
p_test = search.best_estimator_.predict_proba(X_test)[:, 1]
print("Test AUC:", roc_auc_score(y_test, p_test))
print("Test log loss:", log_loss(y_test, p_test))
~~~

This example tunes the forest family. Fix modeling choices before test evaluation. For actual rider models use point-in-time features, mature labels and appropriate temporal/group splits.

## 7.39 Practice checklist

- [ ] Compare depth 1,3,5,10 and unlimited.
- [ ] Plot training and validation AUC against depth.
- [ ] Compare 10,50,100,300 trees.
- [ ] Change max_features and observe performance.
- [ ] Add ten noise features and inspect importance.
- [ ] Engineer the true interaction for logistic regression and compare.
- [ ] Evaluate calibration as well as AUC.
- [ ] Enable OOB scoring and compare with validation accuracy.

# Part IX — Consolidation

## 7.40 Model comparison

| Property | Linear/logistic | Decision tree | Random forest |
|---|---|---|---|
| Learns | Coefficients | Rules | Ensemble of rules |
| Nonlinearity | Engineered features | Automatic | Automatic |
| Interactions | Usually engineered | Automatic | Automatic |
| Scaling | Often important | Usually unnecessary | Usually unnecessary |
| Interpretation | Relatively high | High if shallow | Lower |
| Variance | Often lower | Often high | Reduced by averaging |
| Extrapolation | Model dependent | Poor | Poor |
| Training | Optimization | Greedy splits | Independent trees |

## 7.41 Things to memorize

- Entropy: $H=-\sum_k p_k\log_2p_k$.
- Information gain: parent entropy minus weighted child entropy.
- Gini: $G=1-\sum_kp_k^2$.
- Squared-error regression leaf: mean outcome.
- Bootstrap unique fraction: $1-e^{-1}\approx63.2\%$.
- Ensemble variance: $\sigma^2[\rho+(1-\rho)/B]$.
- Random forest: bootstrap samples + random feature subsets + aggregation.

## 7.42 Common misconceptions

A forest is not one deep tree; it does not always beat logistic regression. Correlated errors create a variance floor. Feature importance is not causal importance. Trees benefit from regularization. OOB cannot automatically address drift or group dependence. Forest probabilities require calibration checks.

## 7.43 Interview questions

Original interview-style practice; not attributed to a specific employer.

<details><summary>1. How does a tree learn?</summary>

Greedy candidate split search, weighted impurity reduction, recursive partitioning and stopping criteria.

</details>
<details><summary>2. Entropy versus information gain?</summary>

Entropy measures node uncertainty; gain measures its weighted reduction after splitting.

</details>
<details><summary>3. Why high tree variance?</summary>

Small training changes alter early splits and many subsequent decisions.

</details>
<details><summary>4. Why does a forest reduce variance?</summary>

Averaging imperfectly correlated predictions cancels some fluctuations; randomness encourages diversity.

</details>
<details><summary>5. Derive 63.2%.</summary>

The complement of the probability of never selecting one observation in n draws approaches one minus e to the negative one.

</details>
<details><summary>6. Bagging versus random forest?</summary>

Forests additionally randomize candidate features at each split.

</details>
<details><summary>7. Why no scaling?</summary>

Positive rescaling preserves feature ordering and candidate partitions.

</details>
<details><summary>8. What if max_features is too small?</summary>

Trees may become diverse but weak when informative features are often unavailable.

</details>
<details><summary>9. Diagnose forest overfitting.</summary>

Compare representative validation to training, inspect depth and leaf sizes, audit leakage and temporal stability.

</details>
<details><summary>10. Ship higher AUC for coupons?</summary>

Not solely on AUC. Check calibration, latency, stability, utility and causal incremental effects.

</details>

## 7.44 Knowledge checkpoint

| Question | Answer |
|---|---|
| Binary node with 50% positives: entropy? | 1 bit |
| Parent entropy 1; equal children 0.2 and 0.6: gain? | 0.6 |
| Regression leaf [2,4,9]: prediction? | 5 |
| Near-zero training error and high validation error? | Likely high variance |
| Large bootstrap absent fraction? | 36.8% |
| 100 independent trees, variance four each: average variance? | 0.04 |
| Variance one and correlation 0.4: limiting ensemble variance? | 0.4 |
| Why random features? | Reduce tree correlation |
| High permutation importance implies? | Model predictive reliance, not causality |
| Which ensemble sequentially corrects errors? | Gradient boosting |

## Next — Lesson 8: Gradient Boosting

Random forests learn independent trees and average. Boosting trains sequentially, adding corrections to earlier predictions. Next we connect gradient descent from Lesson 4 with regression trees, residual learning, functional gradients, GBM, XGBoost, shrinkage and early stopping.

<img src="assets/lesson07_boosting_bridge.svg" width="700" alt="Parallel forest learning versus sequential boosting">

[Continue to Lesson 8](Lesson08_Gradient_Boosting.md)

*Independent instructional notes based on the chat lesson. Business results and schematic figures are illustrative. Interactive controls have been adapted to static figures, tables and exercises. Python lab has not been executed.*
