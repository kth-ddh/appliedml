"""
Ensemble engine for the decision-trees-and-ensembles lecture.

Majority voting and the effect of correlated errors, the instability of single trees,
bagging and out-of-bag error, the bias/variance effect of bagging vs boosting,
AdaBoost and gradient boosting step by step, decision boundaries of different
ensembles, and feature importance on a clinical dataset.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import binom, norm
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, BaggingRegressor, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .decision_tree_engine import generate_tree_data

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]
CLASS_COLORS = ["#EF4444", "#4F46E5"]
REGION_SCALE = [[0, "#FEE2E2"], [0.5, "#F5F5F5"], [1, "#E0E7FF"]]


def _style(fig, **kwargs):
    kwargs.setdefault("margin", dict(t=110))
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB', zeroline=False)
    fig.update_yaxes(gridcolor='#E5E7EB', zeroline=False)
    return fig


def _boundary(fig, model, X, y, row, col, grid=150, sizes=None, proba=True):
    """Shaded decision regions of a fitted classifier plus the data points."""
    xs = np.linspace(X[:, 0].min() - 0.4, X[:, 0].max() + 0.4, grid)
    ys = np.linspace(X[:, 1].min() - 0.4, X[:, 1].max() + 0.4, grid)
    gx, gy = np.meshgrid(xs, ys)
    G = np.c_[gx.ravel(), gy.ravel()]
    z = model.predict_proba(G)[:, 1] if proba and hasattr(model, "predict_proba") else model.predict(G)
    fig.add_trace(go.Contour(x=xs, y=ys, z=z.reshape(gx.shape), colorscale=REGION_SCALE, showscale=False,
                             zmin=0, zmax=1, line=dict(width=0), hoverinfo='skip', contours=dict(coloring='fill'),
                             showlegend=False),
                  row=row, col=col)
    fig.add_trace(go.Contour(x=xs, y=ys, z=z.reshape(gx.shape), showscale=False, hoverinfo='skip',
                             contours=dict(start=0.5, end=0.5, coloring='none'), line=dict(color='#111827', width=2),
                             showlegend=False),
                  row=row, col=col)
    for c in (0, 1):
        m = y == c
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode='markers', showlegend=False,
                                 marker=dict(color=CLASS_COLORS[c], size=(sizes[m] if sizes is not None else 6),
                                             line=dict(width=0.5, color='white'), opacity=0.9)), row=row, col=col)
    fig.update_xaxes(showticklabels=False, range=[xs[0], xs[-1]], row=row, col=col)
    fig.update_yaxes(showticklabels=False, range=[ys[0], ys[-1]], row=row, col=col)


# ---------------------------------------------------------------------
# Why ensembles work: majority voting
# ---------------------------------------------------------------------
def majority_vote_error(eps, n):
    """Error of a majority vote of n independent classifiers that are each wrong with probability eps
    (n odd): the probability that more than half of them are wrong."""
    return binom.sf(n // 2, n, eps)


def plot_majority_vote(ns=(1, 5, 11, 25, 101)):
    """Ensemble error vs the error of each member, for different ensemble sizes (independent errors)."""
    eps = np.linspace(0, 1, 201)
    fig = go.Figure()
    for k, n in enumerate(ns):
        fig.add_trace(go.Scatter(x=eps, y=majority_vote_error(eps, n), mode='lines', name=f"n = {n}" + (
            " (a single model)" if n == 1 else ""), line=dict(color=PALETTE[k], width=3, dash='dash' if n == 1 else None)))
    fig.add_vline(x=0.5, line=dict(color='#6B7280', dash='dot'), annotation_text="random guessing",
                  annotation_position="top left")
    fig.add_vrect(x0=0, x1=0.5, fillcolor='#ECFDF5', opacity=0.5, line_width=0)
    fig.add_annotation(x=0.25, y=0.9, text="members better than chance:<br>the vote is <b>better</b> than each member",
                       showarrow=False, font=dict(size=12))
    fig.add_annotation(x=0.75, y=0.15, text="members worse than chance:<br>the vote is <b>worse</b>", showarrow=False,
                       font=dict(size=12))
    fig.update_xaxes(title_text="error of each individual classifier ε", range=[0, 1])
    fig.update_yaxes(title_text="error of the majority vote", range=[0, 1.02])
    return _style(fig, title=dict(text="<b>Majority voting with independent errors</b>", font=dict(size=16)),
                  legend=dict(x=0.02, y=0.6))


def correlated_vote_accuracy(n, p=0.6, rho=0.0, trials=20000, seed=0):
    """
    Simulated accuracy of a majority vote of n classifiers that are each right with probability p,
    where any two classifiers' errors are correlated with strength rho (via a shared latent factor).
    """
    rng = np.random.default_rng(seed)
    thr = norm.ppf(p)
    shared = rng.standard_normal((trials, 1))
    own = rng.standard_normal((trials, n))
    z = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own
    correct = z < thr
    return float((correct.sum(1) > n / 2).mean())


def plot_correlation_effect(p=0.6, rhos=(0.0, 0.1, 0.3, 0.6, 1.0), ns=(1, 3, 5, 11, 21, 51, 101)):
    """Majority-vote accuracy vs ensemble size, for different correlations between the members' errors."""
    fig = go.Figure()
    for k, rho in enumerate(rhos):
        acc = [correlated_vote_accuracy(n, p, rho) for n in ns]
        fig.add_trace(go.Scatter(x=list(ns), y=acc, mode='lines+markers', name=f"correlation {rho:g}",
                                 line=dict(color=PALETTE[k], width=3), marker=dict(size=8)))
    fig.add_hline(y=p, line=dict(color='#6B7280', dash='dot'), annotation_text=f"one model: {p:.0%}",
                  annotation_position="bottom right")
    fig.update_xaxes(type='log', title_text="number of models in the vote")
    fig.update_yaxes(title_text="accuracy of the majority vote", range=[0.5, 1.01], tickformat=".0%")
    return _style(fig, title=dict(text=f"<b>Diversity matters</b><br><span style='font-size:12px;color:gray'>Each model is "
                                       f"right {p:.0%} of the time. Correlated models make the same mistakes together.</span>",
                                  font=dict(size=16)), legend=dict(x=0.02, y=0.98))


# ---------------------------------------------------------------------
# Trees are unstable -> bagging
# ---------------------------------------------------------------------
def plot_tree_instability(n_trees=4, seed=0):
    """Fully grown trees trained on different bootstrap samples of the same data: very different boundaries."""
    X, y = generate_tree_data("moons", 200, noise=0.3, seed=seed)
    rng = np.random.default_rng(seed)
    fig = make_subplots(rows=1, cols=n_trees, horizontal_spacing=0.02,
                        subplot_titles=[f"Bootstrap sample {i + 1}" for i in range(n_trees)])
    for j in range(n_trees):
        idx = rng.integers(0, len(X), len(X))
        tree = DecisionTreeClassifier(random_state=0).fit(X[idx], y[idx])
        _boundary(fig, tree, X[idx], y[idx], 1, j + 1, proba=False)
    return _style(fig, title=dict(text="<b>One algorithm, four slightly different samples, four different trees</b>",
                                  font=dict(size=16)))


def plot_bagging_regression(n_trees=25, seed=0):
    """
    Left: one fully grown regression tree. Right: many trees on bootstrap samples (thin) and their
    average, the bagged prediction (bold), against the true function (dashed).
    """
    rng = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * x) + 0.3 * x
    x = np.sort(rng.uniform(-3, 3, 60))
    y = f(x) + rng.normal(0, 0.35, len(x))
    xg = np.linspace(-3, 3, 400)
    preds = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(x), len(x))
        preds.append(DecisionTreeRegressor(random_state=0).fit(x[idx, None], y[idx]).predict(xg[:, None]))
    preds = np.array(preds)
    single = DecisionTreeRegressor(random_state=0).fit(x[:, None], y).predict(xg[:, None])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.06,
                        subplot_titles=("One fully grown tree: follows every noisy point",
                                        f"Bagging: the average of {n_trees} trees on bootstrap samples"))
    for c, (curves, bold) in enumerate([([], single), (preds, preds.mean(0))], start=1):
        for i, p in enumerate(curves):
            fig.add_trace(go.Scatter(x=xg, y=p, mode='lines', line=dict(color=PALETTE[2], width=1), opacity=0.35,
                                     showlegend=(c == 2 and i == 0), name='individual trees', hoverinfo='skip'),
                          row=1, col=c)
        fig.add_trace(go.Scatter(x=x, y=y, mode='markers', marker=dict(color=PALETTE[0], size=6), showlegend=(c == 1),
                                 name='training data'), row=1, col=c)
        fig.add_trace(go.Scatter(x=xg, y=f(xg), mode='lines', line=dict(color='#111827', dash='dash', width=2),
                                 showlegend=(c == 1), name='true function'), row=1, col=c)
        fig.add_trace(go.Scatter(x=xg, y=bold, mode='lines', line=dict(color=PALETTE[3], width=3.5),
                                 name='prediction' if c == 1 else 'bagged average', showlegend=True), row=1, col=c)
        fig.update_yaxes(range=[-2.6, 2.6], row=1, col=c)
    return _style(fig, title=dict(text="<b>Averaging smooths away the variance of individual trees</b>",
                                  font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5))


def bias_variance_of_ensembles(n_datasets=60, n_samples=60, noise=0.35, seed=0):
    """
    Measures bias^2 and variance (averaged over x) for four regressors by training each on many
    independent datasets: a deep tree, bagged deep trees, a stump, and boosted stumps.
    """
    rng = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * x) + 0.3 * x
    xg = np.linspace(-2.8, 2.8, 200)
    models = {
        "Single deep tree": lambda: DecisionTreeRegressor(random_state=0),
        "Bagging: 50 deep trees": lambda: BaggingRegressor(DecisionTreeRegressor(), n_estimators=50, random_state=0),
        "Single stump (depth 1)": lambda: DecisionTreeRegressor(max_depth=1),
        "Boosting: 200 stumps": lambda: GradientBoostingRegressor(max_depth=1, n_estimators=200, learning_rate=0.1,
                                                                  random_state=0),
    }
    preds = {k: [] for k in models}
    for _ in range(n_datasets):
        x = rng.uniform(-3, 3, n_samples)
        y = f(x) + rng.normal(0, noise, n_samples)
        for k, make in models.items():
            preds[k].append(make().fit(x[:, None], y).predict(xg[:, None]))
    out = {}
    for k, p in preds.items():
        p = np.array(p)
        out[k] = {"bias2": float(((p.mean(0) - f(xg)) ** 2).mean()), "variance": float(p.var(0).mean())}
    return out


def plot_bias_variance_of_ensembles(result=None):
    result = result or bias_variance_of_ensembles()
    names = list(result)
    fig = go.Figure()
    for key, label, color in [("bias2", "Bias²", "#60A5FA"), ("variance", "Variance", "#0F766E")]:
        vals = [result[n][key] for n in names]
        fig.add_trace(go.Bar(y=names, x=vals, name=label, orientation='h', marker_color=color,
                             text=[f"{v:.3f}" for v in vals], textposition='inside'))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="contribution to expected test error (MSE)")
    return _style(fig, barmode='stack', title=dict(
        text="<b>Bagging cuts variance, boosting cuts bias</b><br><span style='font-size:12px;color:gray'>"
             "Each model trained on 60 independent datasets; noise (not shown) is the same for all</span>",
        font=dict(size=16)), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))


def plot_oob_error(max_trees=300, seed=0):
    """Random forest: out-of-bag error and test error as trees are added."""
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sizes = [15, 25, 40, 60, 100, 150, 200, 300]   # fewer trees leave some points never out-of-bag
    sizes = [s for s in sizes if s <= max_trees]
    oob, test = [], []
    rf = RandomForestClassifier(warm_start=True, oob_score=True, random_state=seed, n_jobs=-1)
    for n in sizes:
        rf.set_params(n_estimators=n).fit(Xtr, ytr)
        oob.append(1 - rf.oob_score_)
        test.append(1 - rf.score(Xte, yte))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sizes, y=oob, mode='lines+markers', name='out-of-bag error (training data only)',
                             line=dict(color=PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=sizes, y=test, mode='lines+markers', name='error on a held-out test set',
                             line=dict(color=PALETTE[3], width=3, dash='dash')))
    fig.update_xaxes(title_text="number of trees", type='log')
    fig.update_yaxes(title_text="misclassification rate", tickformat=".1%")
    return _style(fig, title=dict(text="<b>Random forest on breast-cancer data: out-of-bag error tracks test error</b>",
                                  font=dict(size=16)), legend=dict(x=0.55, y=0.98))


# ---------------------------------------------------------------------
# Boosting step by step
# ---------------------------------------------------------------------
def adaboost_rounds(X, y, n_rounds=10):
    """
    AdaBoost with decision stumps, implemented by hand so every round can be shown.
    Labels y in {0, 1}. Returns per-round weights (before fitting), stumps, errors and alphas.
    """
    ys = np.where(y == 1, 1, -1)
    w = np.full(len(X), 1 / len(X))
    rounds = []
    for _ in range(n_rounds):
        stump = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
        pred = np.where(stump.predict(X) == 1, 1, -1)
        err = float(np.clip(w[pred != ys].sum() / w.sum(), 1e-10, 1 - 1e-10))
        alpha = 0.5 * np.log((1 - err) / err)
        rounds.append({"weights": w.copy(), "stump": stump, "error": err, "alpha": alpha})
        w = w * np.exp(-alpha * ys * pred)
        w = w / w.sum()
    return rounds


class _AdaEnsemble:
    """Weighted vote of the first r stumps, exposing predict_proba for plotting."""
    def __init__(self, rounds):
        self.rounds = rounds

    def predict_proba(self, Z):
        s = sum(r["alpha"] * np.where(r["stump"].predict(Z) == 1, 1, -1) for r in self.rounds)
        p = 1 / (1 + np.exp(-2 * s))
        return np.c_[1 - p, p]


def plot_adaboost_rounds(show=(1, 2, 3), final=20, seed=2):
    """
    Panels 1–3: the stump fitted in rounds 1, 2, 3, with each point drawn at a size proportional to its
    weight. Last panel: the weighted vote of `final` stumps.
    """
    X, y = generate_tree_data("moons", 80, noise=0.25, seed=seed)
    rounds = adaboost_rounds(X, y, final)
    titles = [f"Round {r}<br><sup>weighted error {rounds[r - 1]['error']:.2f}, "
              f"vote weight α = {rounds[r - 1]['alpha']:.2f}</sup>" for r in show] + [f"Weighted vote of {final} stumps"]
    fig = make_subplots(rows=1, cols=len(show) + 1, horizontal_spacing=0.02, subplot_titles=titles)
    for j, r in enumerate(show, start=1):
        w = rounds[r - 1]["weights"]
        sizes = 4 + 26 * np.sqrt(w / w.max())
        _boundary(fig, rounds[r - 1]["stump"], X, y, 1, j, sizes=sizes, proba=False)
    _boundary(fig, _AdaEnsemble(rounds), X, y, 1, len(show) + 1)
    return _style(fig, title=dict(text="<b>AdaBoost: each round focuses on the points the previous rounds got wrong</b>"
                                       "<br><span style='font-size:12px;color:gray'>Point size = weight going into that "
                                       "round</span>", font=dict(size=16)))


def plot_gradient_boosting_stages(stages=(1, 5, 25, 200), seed=0):
    """
    Gradient boosting with depth-2 trees on 1D data. Top: the prediction after m trees.
    Bottom: the residuals that the next tree will be trained on.
    """
    rng = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * x) + 0.3 * x
    x = np.sort(rng.uniform(-3, 3, 80))
    y = f(x) + rng.normal(0, 0.3, len(x))
    gb = GradientBoostingRegressor(max_depth=2, n_estimators=max(stages), learning_rate=0.1, random_state=0)
    gb.fit(x[:, None], y)
    xg = np.linspace(-3, 3, 400)
    staged_grid = list(gb.staged_predict(xg[:, None]))
    staged_train = list(gb.staged_predict(x[:, None]))
    fig = make_subplots(rows=2, cols=len(stages), shared_xaxes=True, vertical_spacing=0.08, horizontal_spacing=0.03,
                        row_heights=[0.62, 0.38],
                        subplot_titles=[f"After {m} tree{'s' if m > 1 else ''}" for m in stages] + [""] * len(stages))
    for j, m in enumerate(stages, start=1):
        fig.add_trace(go.Scatter(x=x, y=y, mode='markers', marker=dict(color=PALETTE[0], size=5), showlegend=False),
                      row=1, col=j)
        fig.add_trace(go.Scatter(x=xg, y=staged_grid[m - 1], mode='lines', line=dict(color=PALETTE[3], width=3),
                                 showlegend=False), row=1, col=j)
        res = y - staged_train[m - 1]
        fig.add_trace(go.Bar(x=x, y=res, marker_color=PALETTE[2], showlegend=False, width=0.05), row=2, col=j)
        fig.update_yaxes(range=[-2.6, 2.6], showticklabels=(j == 1), row=1, col=j)
        fig.update_yaxes(range=[-1.6, 1.6], showticklabels=(j == 1), row=2, col=j)
    fig.update_yaxes(title_text="prediction", row=1, col=1)
    fig.update_yaxes(title_text="residual", row=2, col=1)
    return _style(fig, title=dict(text="<b>Gradient boosting: each new tree is fitted to what is still unexplained</b>",
                                  font=dict(size=16)))


# ---------------------------------------------------------------------
# Comparing ensembles
# ---------------------------------------------------------------------
def ensemble_models(seed=0):
    tree = DecisionTreeClassifier(random_state=seed)
    return {
        "Single tree": tree,
        "Bagging (100 trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "AdaBoost (stumps)": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200,
                                                random_state=seed),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=seed),
        "Stacking": StackingClassifier(
            estimators=[("rf", RandomForestClassifier(n_estimators=100, random_state=seed)),
                        ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed))),
                        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(15)))],
            final_estimator=LogisticRegression(), cv=5),
    }


def plot_ensemble_boundaries(seed=0):
    """Decision regions of a single tree and five ensembles on the same noisy moons, with test accuracy."""
    X, y = generate_tree_data("moons", 500, noise=0.35, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=seed)
    models = ensemble_models(seed)
    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.02, vertical_spacing=0.1,
                        subplot_titles=[" "] * len(models))
    for k, (name, m) in enumerate(models.items()):
        m.fit(Xtr, ytr)
        r, c = k // 3 + 1, k % 3 + 1
        _boundary(fig, m, Xtr, ytr, r, c)
        fig.layout.annotations[k].text = f"{name}<br><sup>test accuracy {m.score(Xte, yte):.1%}</sup>"
    return _style(fig, title=dict(text="<b>Same data, different ensembles</b>", font=dict(size=16)))


def compare_on_breast_cancer(seed=0, cv=5):
    """Cross-validated accuracy of a single tree, logistic regression and the ensembles on breast-cancer data."""
    X, y = load_breast_cancer(return_X_y=True)
    models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
              **ensemble_models(seed)}
    rows = []
    for name, m in models.items():
        s = cross_val_score(m, X, y, cv=cv)
        rows.append((name, s.mean(), s.std()))
    return rows


def plot_breast_cancer_comparison(rows=None):
    rows = rows or compare_on_breast_cancer()
    rows = sorted(rows, key=lambda r: r[1])
    fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation='h',
                           error_x=dict(type='data', array=[r[2] for r in rows], color='#374151'),
                           marker_color=[PALETTE[3] if r[0] == "Single tree" else PALETTE[0] for r in rows],
                           text=[f"{r[1]:.1%}" for r in rows], textposition='inside', insidetextanchor='end'))
    fig.update_xaxes(range=[0.85, 1.0], tickformat=".0%", title_text="5-fold cross-validated accuracy (± 1 sd)")
    return _style(fig, title=dict(text="<b>Breast-cancer diagnosis (Wisconsin data, 569 patients, 30 features)</b>",
                                  font=dict(size=16)))


def plot_feature_importance(top=10, seed=0):
    """Random-forest impurity importance vs permutation importance on held-out data (breast-cancer data)."""
    data = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.3, random_state=seed,
                                          stratify=data.target)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    perm = permutation_importance(rf, Xte, yte, n_repeats=20, random_state=seed, n_jobs=-1)
    order = np.argsort(rf.feature_importances_)[-top:]
    names = data.feature_names[order]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=("Impurity importance (from training)", "Permutation importance (on test data)"))
    fig.add_trace(go.Bar(y=names, x=rf.feature_importances_[order], orientation='h', marker_color=PALETTE[0],
                         showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(y=names, x=perm.importances_mean[order], orientation='h', marker_color=PALETTE[1],
                         error_x=dict(type='data', array=perm.importances_std[order]), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="mean decrease in impurity", row=1, col=1)
    fig.update_xaxes(title_text="drop in accuracy when shuffled", row=1, col=2)
    return _style(fig, title=dict(text="<b>Which features does the forest rely on?</b> (top 10 by impurity importance)",
                                  font=dict(size=16)))
