"""
Ethics engine: concrete technical methods for the five principles of AI ethics, on small simulated or bundled data.

- Beneficence:      decision-curve analysis (net benefit of acting on a model).
- Non-maleficence:  selective prediction (abstain when unsure), differential privacy (Laplace mechanism),
                    membership inference (privacy leakage of an overfit model).
- Autonomy:         deferral to a human for uncertain cases (same machinery as selective prediction).
- Explicability:    global importance (coefficients vs permutation), a local explanation of one prediction,
                    and counterfactual recourse (smallest actionable change that flips a decision).
Fairness (justice) lives in fairness_engine.py. Used by slides/ethics.qmd.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]


def _style(fig, **kwargs):
    kwargs.setdefault("margin", dict(t=100))
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB', zeroline=False)
    fig.update_yaxes(gridcolor='#E5E7EB', zeroline=False)
    return fig


def _title(main, sub=None):
    text = f"<b>{main}</b>"
    if sub:
        text += f"<br><span style='font-size:13px;color:gray'>{sub}</span>"
    return dict(text=text, font=dict(size=17))


# ==========================================
# A SIMULATED CARDIOVASCULAR RISK MODEL
# ==========================================
FEATURES = ["age", "bmi", "systolic_bp", "exercise_h_per_week", "smoker"]
ACTIONABLE = {"bmi": -1.0, "systolic_bp": -1.0, "exercise_h_per_week": +1.0}   # direction that lowers risk


def make_cardio_data(n=6000, seed=0):
    rng = np.random.RandomState(seed)
    age = rng.uniform(30, 80, n)
    bmi = rng.normal(27, 4.5, n).clip(16, 50)
    sbp = (110 + 0.5 * (age - 30) + 0.8 * (bmi - 25) + rng.normal(0, 12, n)).clip(90, 210)
    ex = rng.gamma(2.0, 1.5, n).clip(0, 15)
    smoker = (rng.rand(n) < 0.2).astype(float)
    z = -10.5 + 0.075 * age + 0.06 * bmi + 0.025 * sbp - 0.18 * ex + 0.8 * smoker
    y = (rng.rand(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame(dict(age=age, bmi=bmi, systolic_bp=sbp, exercise_h_per_week=ex, smoker=smoker, event=y))


def cardio_model(seed=0):
    df = make_cardio_data(seed=seed)
    tr, te = train_test_split(df, test_size=0.4, stratify=df.event, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[FEATURES], tr.event)
    return model, tr, te


# ==========================================
# BENEFICENCE: DECISION-CURVE ANALYSIS
# ==========================================
def net_benefit(y, p, thresholds):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def plot_net_benefit(seed=0):
    model, tr, te = cardio_model(seed)
    p = model.predict_proba(te[FEATURES])[:, 1]
    ts = np.linspace(0.02, 0.6, 59)
    prev = te.event.mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=net_benefit(te.event, p, ts), name="act on the model", line=dict(color=PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=ts, y=prev - (1 - prev) * ts / (1 - ts), name="treat everyone", line=dict(color=PALETTE[2], width=3, dash='dash')))
    fig.add_trace(go.Scatter(x=ts, y=np.zeros_like(ts), name="treat no one", line=dict(color='gray', width=2)))
    return _style(fig, title=_title("Does acting on the model do more good than the alternatives?",
                                    f"Decision-curve analysis for a simulated cardiovascular risk model (event rate {prev:.0%})"),
                  xaxis=dict(title="risk threshold for treating (how bad a missed event is relative to unnecessary treatment)", tickformat='.0%'),
                  yaxis=dict(title="net benefit (true positives per patient, minus weighted false positives)", range=[-0.05, prev * 1.15]),
                  legend=dict(x=0.6, y=0.95, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# NON-MALEFICENCE / AUTONOMY: SELECTIVE PREDICTION
# ==========================================
def selective_prediction(seed=0):
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=seed)
    p = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    conf = np.abs(p - 0.5)
    order = np.argsort(-conf)
    correct = ((p >= 0.5).astype(int) == yte)[order]
    cov = np.arange(1, len(yte) + 1) / len(yte)
    acc = np.cumsum(correct) / np.arange(1, len(yte) + 1)
    return cov, acc, correct


def plot_selective_prediction(seed=0):
    cov, acc, correct = selective_prediction(seed)
    n_err = int((~correct).sum())
    fig = go.Figure(go.Scatter(x=cov, y=1 - acc, line=dict(color=PALETTE[0], width=3), name="error rate on the cases the model keeps"))
    for c in (0.9, 0.8):
        k = int(c * len(cov)) - 1
        fig.add_trace(go.Scatter(x=[cov[k]], y=[1 - acc[k]], mode='markers+text', marker=dict(size=11, color=PALETTE[3]),
                                 text=[f"keep {c:.0%}: error {1 - acc[k]:.1%}, defer {len(cov) - k - 1} to a clinician"],
                                 textposition='top left', showlegend=False))
    return _style(fig, title=_title("Let the model abstain when it is unsure, and defer to a person",
                                    f"Breast-cancer data, logistic regression: {n_err} errors when it must decide every case"),
                  xaxis=dict(title="coverage (share of cases the model decides; the rest go to a clinician)", tickformat='.0%', autorange='reversed'),
                  yaxis=dict(title="error rate", tickformat='.1%', rangemode='tozero'), showlegend=False)


# ==========================================
# NON-MALEFICENCE: PRIVACY
# ==========================================
def plot_laplace_mechanism(true_count=42, epsilons=(0.1, 0.5, 1.0, 5.0), draws=4000, seed=0):
    """Release a count with epsilon-differential privacy: add Laplace noise with scale sensitivity / epsilon."""
    rng = np.random.RandomState(seed)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.1,
                        subplot_titles=["Released answers to “how many patients in the study have condition X?”",
                                        "Typical error vs privacy budget ε"])
    for eps, col in zip(epsilons, PALETTE):
        noisy = true_count + rng.laplace(0, 1 / eps, draws)
        fig.add_trace(go.Histogram(x=noisy, xbins=dict(start=0, end=84, size=1), histnorm='probability', name=f"ε = {eps}",
                                   marker_color=col, opacity=0.55), row=1, col=1)
    e = np.logspace(-2, 1, 50)
    fig.add_trace(go.Scatter(x=e, y=1 / e, line=dict(color='black', width=3), showlegend=False), row=1, col=2)
    fig.add_vline(x=true_count, line_dash='dash', line_color='gray', row=1, col=1)
    fig.update_xaxes(title_text="released count (true value 42)", row=1, col=1)
    fig.update_xaxes(title_text="ε (log scale)", type='log', row=1, col=2)
    fig.update_yaxes(title_text="mean absolute error", type='log', row=1, col=2)
    return _style(fig, barmode='overlay', title=_title("Differential privacy: noise calibrated so no single patient changes the answer much",
                                                       "One patient changes a count by at most 1, so Laplace noise of scale 1/ε hides any individual"),
                  legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.85)'))


def membership_inference(seed=0):
    d = make_cardio_data(n=1000, seed=seed + 1)            # a noisy task, where memorising is possible
    X, y = d[FEATURES].to_numpy(), d.event.to_numpy()
    Xin, Xout, yin, yout = X[:500], X[500:], y[:500], y[500:]
    out = {}
    for name, m in [("Overfit random forest (deep trees)", RandomForestClassifier(200, min_samples_leaf=1, random_state=seed)),
                    ("Regularised logistic regression", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)))]:
        m.fit(Xin, yin)
        cin = m.predict_proba(Xin)[np.arange(len(yin)), yin]
        cout = m.predict_proba(Xout)[np.arange(len(yout)), yout]
        thr = np.median(np.r_[cin, cout])
        guess_acc = 0.5 * (np.mean(cin > thr) + np.mean(cout <= thr))
        out[name] = (cin, cout, guess_acc)
    return out


def plot_membership_inference(seed=0):
    res = membership_inference(seed)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=[f"{k}: attacker guesses membership {v[2]:.0%} correctly" for k, v in res.items()])
    for c, (k, (cin, cout, _)) in enumerate(res.items(), start=1):
        fig.add_trace(go.Histogram(x=cin, xbins=dict(start=0.0, end=1.0, size=0.025), histnorm='probability', marker_color=PALETTE[3],
                                   opacity=0.6, name="patients in the training data", showlegend=c == 1), row=1, col=c)
        fig.add_trace(go.Histogram(x=cout, xbins=dict(start=0.0, end=1.0, size=0.025), histnorm='probability', marker_color=PALETTE[0],
                                   opacity=0.6, name="patients not in the training data", showlegend=c == 1), row=1, col=c)
        fig.update_xaxes(title_text="model's confidence in the true label", row=1, col=c)
    return _style(fig, barmode='overlay', title=_title("Membership inference: was this patient in the training data?",
                                                       "500 patients in the training data, 500 not. The attacker guesses \"member\" when the model is more confident than usual (50% = no leak)."),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


# ==========================================
# EXPLICABILITY
# ==========================================
def plot_global_importance(seed=0):
    model, tr, te = cardio_model(seed)
    coef = model[-1].coef_[0]
    perm = permutation_importance(model, te[FEATURES], te.event, scoring='roc_auc', n_repeats=20, random_state=seed)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.15,
                        subplot_titles=["Standardised coefficients (log-odds per SD)", "Permutation importance (drop in test AUC)"])
    fig.add_trace(go.Bar(y=FEATURES, x=coef, orientation='h', marker_color=[PALETTE[3] if v > 0 else PALETTE[1] for v in coef],
                         showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(y=FEATURES, x=perm.importances_mean, orientation='h', marker_color=PALETTE[0],
                         error_x=dict(type='data', array=perm.importances_std), showlegend=False), row=1, col=2)
    for c in (1, 2):
        fig.update_yaxes(autorange='reversed', row=1, col=c)
    return _style(fig, title=_title("Global explanations: which inputs drive the model overall?",
                                    "Red: raises risk, green: lowers it. Permutation importance works for any model: shuffle one input, see how much performance drops."))


def local_explanation(patient_idx=0, seed=0):
    """Exact additive explanation of a logistic regression in log-odds: coefficient × standardised deviation from the average patient
    (for a linear model with independent features this equals the SHAP value)."""
    model, tr, te = cardio_model(seed)
    sc, lr = model[0], model[-1]
    x = te[FEATURES].iloc[[patient_idx]]
    z = sc.transform(x)[0]
    contrib = lr.coef_[0] * z
    base = lr.intercept_[0]
    return x.iloc[0], contrib, base, model.predict_proba(x)[0, 1]


def plot_local_explanation(patient_idx=11, seed=0):
    x, contrib, base, p = local_explanation(patient_idx, seed)
    labels = [f"{f} = {x[f]:.0f}" if f != "smoker" else f"smoker = {'yes' if x[f] else 'no'}" for f in FEATURES]
    fig = go.Figure(go.Waterfall(orientation='h', y=["average patient"] + labels + ["this patient"],
                                 x=[base] + list(contrib) + [0], measure=["absolute"] + ["relative"] * len(FEATURES) + ["total"],
                                 increasing=dict(marker_color=PALETTE[3]), decreasing=dict(marker_color=PALETTE[1]),
                                 totals=dict(marker_color=PALETTE[0]), connector=dict(line=dict(color='#CBD5E1'))))
    fig.update_yaxes(autorange='reversed')
    return _style(fig, title=_title(f"Local explanation: why does this patient get a predicted risk of {p:.0%}?",
                                    "Contribution of each input to the log-odds, relative to an average patient (additive, so the bars sum to the prediction)"),
                  xaxis_title="log-odds of a cardiovascular event", showlegend=False)


def recourse(patient_idx=11, threshold=0.2, seed=0, step=0.05, max_steps=400):
    """Greedy counterfactual: repeatedly change the actionable input with the largest risk reduction per standardised unit,
    within plausible bounds, until the predicted risk falls below the threshold."""
    model, tr, te = cardio_model(seed)
    x = te[FEATURES].iloc[[patient_idx]].copy()
    sd = tr[FEATURES].std()
    bounds = {"bmi": (22, 60), "systolic_bp": (120, 220), "exercise_h_per_week": (0, 7)}   # realistic targets, not just any value
    path = [(0, model.predict_proba(x)[0, 1], x.iloc[0].copy())]
    for k in range(max_steps):
        p0 = model.predict_proba(x)[0, 1]
        if p0 < threshold:
            break
        best, best_p = None, p0
        for f, d in ACTIONABLE.items():
            x2 = x.copy()
            x2[f] = np.clip(x2[f] + d * step * sd[f], *bounds[f])
            p2 = model.predict_proba(x2)[0, 1]
            if p2 < best_p:
                best, best_p = f, p2
        if best is None:
            break
        x[best] = np.clip(x[best] + ACTIONABLE[best] * step * sd[best], *bounds[best])
        path.append((k + 1, best_p, x.iloc[0].copy()))
    return path


def recourse_table(patient_idx=11, threshold=0.2, seed=0):
    """Rows (input, now, counterfactual) for the recourse path."""
    path = recourse(patient_idx, threshold, seed)
    start, end = path[0][2], path[-1][2]
    return [(f, float(start[f]), float(end[f])) for f in FEATURES], path[0][1], path[-1][1]


def plot_recourse(patient_idx=11, threshold=0.2, seed=0, show_table=True):
    path = recourse(patient_idx, threshold, seed)
    start, end = path[0][2], path[-1][2]
    rows = [(f, start[f], end[f]) for f in FEATURES]
    if show_table:
        fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12, specs=[[{}, {"type": "table"}]],
                            subplot_titles=["Predicted risk along the counterfactual path", "What would have to change"])
    else:
        fig = make_subplots(rows=1, cols=1, subplot_titles=["Predicted risk along the counterfactual path"])
    fig.add_trace(go.Scatter(x=[s for s, _, _ in path], y=[p for _, p, _ in path], mode='lines', line=dict(color=PALETTE[0], width=3),
                             showlegend=False), row=1, col=1)
    fig.add_hline(y=threshold, line_dash='dash', line_color=PALETTE[3], annotation_text=f"decision threshold {threshold:.0%}",
                  annotation_position='top right', row=1, col=1)
    if show_table:
        fig.add_trace(go.Table(header=dict(values=["<b>input</b>", "<b>now</b>", "<b>counterfactual</b>"], fill_color='#EEF2FF', font=dict(size=15)),
                               cells=dict(values=[[r[0] for r in rows], [f"{r[1]:.1f}" for r in rows],
                                                  [(f"<b>{r[2]:.1f}</b>" if abs(r[2] - r[1]) > 1e-6 else f"{r[2]:.1f}") for r in rows]],
                                          font=dict(size=15), height=32)), row=1, col=2)
    fig.update_xaxes(title_text="small steps (only actionable inputs: BMI, blood pressure, exercise)", row=1, col=1)
    fig.update_yaxes(title_text="predicted risk", tickformat='.0%', row=1, col=1)
    return _style(fig, title=_title("Counterfactual explanation and recourse",
                                    "“Your predicted risk would fall below the threshold if …”: age and smoking history are held fixed"))
