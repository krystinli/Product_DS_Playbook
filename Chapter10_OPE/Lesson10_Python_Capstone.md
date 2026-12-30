# Lesson 10: Python Capstone

[Chapter index](README.md) · [Previous](Lesson09_Sequential_OPE.md)

## Goal
Simulate randomized coupon exploration, fit reward and cost S-learners, optimize a policy on validation data, and evaluate it on held-out data with DM, IPS, SNIPS and DR. Compare with the known simulation truth. This is synthetic, not employer data.

## Run the example
Requires numpy and scikit-learn. The action indices represent no coupon, 10%, 25% and 50%.

~~~python
import numpy as np
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(42)
n, k = 30000, 4
x = rng.uniform(0, 1, n)
a = rng.integers(k, size=n)
p = np.full(n, 1/k)
gain = x[:,None]*np.array([0,2,5,7])
q = 4 + 6*x[:,None] + gain
c = (0.4+0.6*x[:,None])*np.array([0,.6,1.6,3.2])
r = q[np.arange(n),a] + rng.normal(0,2,n)
cost = c[np.arange(n),a]
train, val, test = np.split(rng.permutation(n), [15000,22000])

def features(x,a):
    return np.column_stack([x,np.eye(k)[a]])

def fit(y):
    return RandomForestRegressor(
        n_estimators=100,min_samples_leaf=60,random_state=42
    ).fit(features(x[train],a[train]),y[train])

def predict(model,idx):
    return np.column_stack([
        model.predict(features(x[idx],np.full(len(idx),j)))
        for j in range(k)
    ])

mr, mc = fit(r), fit(cost)
rv, cv = predict(mr,val), predict(mc,val)
budget = .8
candidates = []
for lam in np.linspace(0,10,101):
    d = (rv-lam*cv).argmax(axis=1)
    j = np.arange(len(val))
    if cv[j,d].mean() <= budget:
        candidates.append((rv[j,d].mean(),lam))
lam = max(candidates)[1] if candidates else np.inf
rt, ct = predict(mr,test), predict(mc,test)
d = (rt-lam*ct).argmax(axis=1) if np.isfinite(lam) else np.zeros(len(test),int)
j = np.arange(len(test))

def evaluate(y,pred,d):
    w = (a[test]==d)/p[test]
    obs = y[test]
    dm = pred[j,d]
    dr = dm+w*(obs-pred[j,a[test]])
    return dict(DM=dm.mean(),IPS=np.mean(w*obs),
                SNIPS=np.dot(w,obs)/w.sum() if w.sum() else np.nan,
                DR=dr.mean(),ESS=w.sum()**2/np.dot(w,w) if w.sum() else 0,
                scores=dr)

b = evaluate(r,rt,d)
base = evaluate(r,rt,np.zeros(len(test),int))
spend = evaluate(cost,ct,d)
delta = b['scores']-base['scores']
se = delta.std(ddof=1)/np.sqrt(len(delta))
print({m:b[m] for m in ['DM','IPS','SNIPS','DR','ESS']})
print('gain',delta.mean(),'95% CI',delta.mean()+np.array([-1,1])*1.96*se)
print('cost',spend['DR'],'true gain',gain[test,d].mean())
print('true cost',c[test,d].mean())
~~~

## Exercises
Change logging to a nonuniform randomized policy and record actual propensities. Reduce exploration of 50% and inspect ESS. Vary budgets and plot estimated versus true cost–gain curves. Keep a separate untouched final test set when selecting among many policies. Add a paired bootstrap for cost and gain.

## Interview prompts
Explain why IPS divides by all observations. Derive DR's correction. Explain why a new unsupported action cannot be evaluated nonparametrically. Describe a launch decision when DR suggests an improvement but the confidence interval includes zero.

## Further reading
- Dudík, Langford and Li (2011), Doubly Robust Policy Evaluation and Learning.
- Swaminathan and Joachims (2015), Counterfactual Risk Minimization.
- Jiang and Li (2016), Doubly Robust Off-policy Value Evaluation for Reinforcement Learning.
- Saito et al. (2020), Open Bandit Dataset and Pipeline.

## Final takeaway
Separate outcome prediction, policy optimization, offline evaluation and online validation. The purpose is better business decisions, not merely a better predictive model.
