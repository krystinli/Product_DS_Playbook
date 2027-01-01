# Lesson 07 — Decision Trees, Information Gain & Random Forests

> **Level:** Experienced Product/Decision DS · **Study:** 40–55 minutes + lab  
> **Prerequisite:** [Lesson 06: Regularization](Lesson06_Regularization.md)

## Start here — Learn a tree by sorting ten riders

<img src="assets/first_principles_07.svg" width="700" alt="Learn a tree by sorting ten riders">

A decision tree is a sequence of questions. Imagine ten riders, five of whom activate. Before asking anything, predicting the outcome is difficult. Ask whether each rider has added a payment method. Suppose four of five riders who have added one activate, while only one of five without one activates. Both resulting groups are more predictable than the original group.

A node is a group of observations. A split divides that group. A leaf is a terminal group that produces a prediction. For a classification leaf containing four activators and one non-activator, the simplest predicted probability is 4/5 = 0.8.

Entropy measures uncertainty, not error directly. A fair coin is maximally uncertain; a coin that always lands heads has no uncertainty. Information gain measures how much uncertainty disappears after asking a question. A split that creates a tiny pure group and leaves everyone else mixed may not help much, which is why child impurity is weighted by sample count.

A forest trains many trees on slightly different data and candidate features. Imagine three trees predicting 0.2, 0.5 and 0.8 for one rider. Their average is 0.5. Averaging can cancel independent mistakes; if all trees make identical mistakes, it cannot help. Bootstrap sampling means drawing training rows with replacement, so some rows appear multiple times and others are omitted.

**Check yourself:** A tree predicts 100% activation in a leaf with one rider. Should you trust that probability? Not without more evidence; minimum leaf size helps prevent such unstable predictions.

---


## Why trees belong after regularization

Linear models represent interactions using explicitly supplied terms such as rider recency × airport intent. A decision tree learns **if–then partitions** and can capture such interactions without requiring us to enumerate them in advance. But unrestricted trees have high variance, so the overfitting and regularization ideas from the previous lesson are central.

Andrew Ng's modern specialization emphasizes *entropy, information gain, one-hot handling, tree ensembles, random forests and boosted trees*. We'll develop each concept from first principles, plus practical product diagnostics.

## 7.1 A decision tree is a recursive rule system

Suppose we want to predict whether a rider will have an airport pickup next month. Candidate features include airport intent history, last ride recency, home-region changes, and travel season.

~~~text
Airport intent in last 180 days?
   ├── YES:  Recent airport pickup?
   │         ├── YES → High predicted propensity
   │         └── NO  → Medium predicted propensity
   └── NO:   Home-region mismatch?
             ├── YES → Medium predicted propensity
             └── NO  → Low predicted propensity
~~~

At each split, a tree partitions rows into child nodes. It selects feature and threshold rules that improve a measure of node purity (classification) or lower within-node loss (regression).

**What is learned?** Split features, cut points, tree structure and terminal-leaf predictions. The number of splits is model complexity.

## 7.2 Entropy: uncertainty in a classification node

For a node containing $C$ possible outcome classes, entropy is

$$
\boxed{H=-\sum_{k=1}^{C}p_k\log_2 p_k}.
$$

Here $p_k$ is the share of samples belonging to class $k$, and $0\log 0$ is defined as zero by continuity. Entropy is in **bits**, because we use base-2 logs.

For a binary node with 50% positive and 50% negative:

$$
H=-0.5\log_2(0.5)-0.5\log_2(0.5)=1.
$$

For a pure node, e.g., 100% positive, entropy is $0$. The maximum is at balanced classes; a mixed node has greater uncertainty.

| Positive share | Binary entropy (bits) | Interpretation |
|---:|---:|---|
| 0.00 | 0 | Pure negative |
| 0.20 | 0.722 | Mostly negative |
| 0.50 | 1.000 | Maximum uncertainty |
| 0.80 | 0.722 | Mostly positive |
| 1.00 | 0 | Pure positive |

**Product interpretation:** If a leaf contains equal numbers of activating and non-activating riders, predicting a single class is highly uncertain. If nearly every rider activates, the leaf is much more homogeneous.

## 7.3 Information gain: choosing the best split

A split is attractive when it reduces entropy in a *weighted* sense:

$$
\boxed{ IG=H(\text{parent}) -\frac{m_L}{m_P}H(\text{left}) -\frac{m_R}{m_P}H(\text{right}) }.
$$

$m_P$ is the number of rows in the parent; $m_L$ and $m_R$ are counts in the two children. We weight child entropies because a split that isolates one row should not get the same credit as a split organizing half the population.

### Worked split example

A parent node has 10 riders: 5 activate and 5 do not. Thus parent entropy is 1 bit.

A proposed binary split creates:
- **Left:** 5 riders, 4 positive / 1 negative → positive share 0.8 and entropy $\approx0.722$.
- **Right:** 5 riders, 1 positive / 4 negative → positive share 0.2 and entropy $\approx0.722$.

Hence

$$
IG=1-\frac5{10}(0.722)-\frac5{10}(0.722)\approx0.278\text{ bits}.
$$

We prefer a different candidate split if it yields higher gain, subject to leaf-size and other constraints.

### A subtle limitation

Pure information gain can favor high-cardinality categorical variables if an algorithm permits many-way splits. Tree algorithms handle this differently, and certain methods use gain-ratio-like corrections, constraints, one-hot encoding or ordered split search. Don't assume all tree implementations behave identically.

## 7.4 Gini impurity: an alternative

<img src="assets/entropy_gini.svg" width="700" alt="Plots of binary entropy and Gini impurity against the positive class share, each peaking at one half.">

Another common classification criterion is

$$
\boxed{G=1-\sum_{k=1}^{C}p_k^2}.
$$

For a 50/50 binary node, Gini $=0.5$; for an 80/20 node, Gini $=1-(0.64+0.04)=0.32$.

The weighted impurity reduction for the worked example is $0.5-0.5(0.32)-0.5(0.32)=0.18$.

**Entropy and Gini are not the same number** and may occasionally select different splits, but both reward child purity. scikit-learn's DecisionTreeClassifier supports both criteria.

## 7.5 Numerical, categorical and missing features

- **Numerical:** Test candidate thresholds, e.g. ride count $\le3$ versus $>3$.
- **Categorical:** One-hot encoding creates binary indicators; some algorithms support categories natively.
- **Missing values:** A missing value is not automatically zero. Implementations may route missing values explicitly or require imputation.
- **Feature scaling:** A monotonic rescaling of a numerical feature preserves its ordering and possible threshold partitions, so standardization is usually unnecessary for trees.

### Regression trees: a different impurity measure

For numeric outcome $y$ (e.g., monthly bookings), a leaf typically predicts its mean $\bar y_L$. Squared-error criterion is the sum of squared deviations:

$$
SSE_L=\sum_{i\in L}(y_i-\bar y_L)^2.
$$

If leaf bookings are $(1,2,6)$, leaf mean is 3 and SSE is $(1-3)^2+(2-3)^2+(6-3)^2=14$.

A good split reduces the sum of child SSEs. This explains why regression trees predict step functions rather than smooth slopes.

## 7.6 Overfitting and tree-specific regularization

A tree with enough depth can isolate individual training rows, obtaining nearly zero training error but unstable out-of-sample predictions.

| Hyperparameter | Why it matters |
|---|---|
| max_depth | Caps sequential split complexity |
| min_samples_leaf | Avoids tiny unreliable leaves |
| min_samples_split | Requires enough rows to split |
| max_leaf_nodes | Limits number of terminal regions |
| ccp_alpha | Cost-complexity pruning penalty |
| max_features | Limits features considered at each split |

**Cost-complexity pruning** balances tree fit and number of leaves:

$$
J(T)=R(T)+\alpha |T|,
$$

where $R(T)$ is a chosen training risk or impurity, $|T|$ is the count of leaves, and $\alpha$ penalizes complex trees. The precise normalization depends on implementation.

## 7.7 Why bagging helps: the variance problem

A deep tree is unstable: small changes in training data can alter early splits, producing different predictions. **Bootstrap aggregating (bagging)** fits many trees to bootstrap samples drawn with replacement, then aggregates their predictions:

$$
\boxed{\hat f_{\text{bag}}(x)=\frac1B\sum_{b=1}^B T_b(x).}
$$

$B$ is the number of trees, and $T_b(x)$ is tree $b$'s prediction. For predicted probabilities $(0.2,0.5,0.8)$, the average is $0.5$.

If each tree has variance $\sigma^2$ and distinct trees have pairwise correlation $\rho$ (stylized equal-variance setting), variance of their average is

$$
\mathrm{Var}(\bar T)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
$$

When $\rho$ is close to 1, even thousands of trees provide little averaging benefit. **Random forests** therefore reduce correlation using randomly sampled candidate features at splits in addition to bootstrap samples.

~~~text
Training data
  ├── bootstrap sample A → Tree A ──┐
  ├── bootstrap sample B → Tree B ──┼── Average / vote
  └── bootstrap sample C → Tree C ──┘
               ↑ feature subsampling at each split
~~~

## 7.8 Out-of-bag and feature importance

Each bootstrap sample omits approximately 36.8% of unique training rows on average for large $m$. Rows excluded from a particular tree can serve as **out-of-bag** (OOB) observations for that tree. Aggregating OOB predictions provides an internal validation estimate for many random-forest implementations.

**OOB does not replace time-aware validation.** An OOB prediction for Monday's ride can still rely on Wednesday's observations when the whole training pool spans time.

Impurity-based feature importance often favors continuous or high-cardinality predictors and measures predictive split use—not causality. Permutation importance on an appropriate held-out set is often preferable, but correlated features complicate interpretation because replacing one can leave redundant substitutes.

## 7.9 Product DS case: airport ride segmentation

**Goal:** Predict which riders will initiate an airport ride in the next 28 days.

**Features at decision time:** time since last airport intent, airport PU/DO history, home-region mismatch, current rider engagement, seasonal calendar.

A tree can uncover interactions:
- No recent airport intent + newly relocated rider → moderate probability.
- Frequent past airport trips + recent ride → high probability.

A random forest can improve stability over one deep tree; however, **propensity to ride is not incremental coupon responsiveness**. This distinction becomes central in Lesson 10.

**Operational concerns:** sparsity for rare airport events, drift between travel seasons, repeated riders, calibration, explainability for stakeholder decisions, and consistent feature availability at serving time.

## 7.10 Python lab: compare tree and forest

~~~python
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss

tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                              random_state=42)
forest = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                min_samples_leaf=50, oob_score=True,
                                random_state=42, n_jobs=-1)
for name, model in [("tree", tree), ("forest", forest)]:
    model.fit(X_train, y_train)
    p = model.predict_proba(X_val)[:, 1]
    print(name, "AUC:", roc_auc_score(y_val, p),
          "log loss:", log_loss(y_val, p))
print(export_text(tree, feature_names=list(feature_names)))
print("OOB:", forest.oob_score_)
~~~

Assumes binary labels, no target leakage, and numeric/encoded inputs; forest's OOB score defaults to accuracy rather than AUC. Use a chronological validation set if forecasting next month's riders.

**Mini-project:** Train tree depth values 2, 4, 8, unrestricted; plot train vs validation log loss. Then compare a constrained random forest. Examine feature importance and identify one misleading interpretation.

## 7.11 Interview drill

1. **What does information gain calculate?** Reduction in expected class uncertainty, weighted by child sample sizes.
2. **Why can a single tree overfit?** Recursive splits fit increasingly small samples and react strongly to noise.
3. **How does a forest differ from bagging identical trees?** Random-forest-style feature subsampling decorrelates trees.
4. **Can a forest eliminate bias?** No guarantee; averaging primarily targets variance.
5. **Why may OOB performance overstate future deployment performance?** Random bootstrap omission does not respect temporal drift or entity groups.
6. **Does feature importance mean causal impact?** No; predictive association is not an intervention effect.

### Things to memorize

**Entropy** uses $-\sum p\log_2p$; **Gini** uses $1-\sum p^2$; **information gain** subtracts weighted child impurity. Trees fit flexible partition rules; ensembles reduce their instability. **Bagging = parallel average; boosting = sequential correction.**

### Bridge to Lesson 08

We improved unstable trees by averaging many separately trained trees. What if each new tree instead *corrected the mistakes* of the current ensemble? [Next: Gradient Boosting →](Lesson08_Gradient_Boosting.md)

---
**Further reading:** [Advanced Learning Algorithms — Andrew Ng / DeepLearning.AI](https://www.coursera.org/learn/advanced-learning-algorithms). Independently written companion notes.