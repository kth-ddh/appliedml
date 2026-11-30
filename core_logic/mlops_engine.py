"""
MLOps engine: figures for the MLOps / MLflow lecture.

The experiment-tracking figures read run data exported from a real MLflow (3.1) tracking store
(core_logic/data/mlflow_*.csv), so the slides do not need MLflow installed to render.
The monitoring figures simulate a deployed clinical model under dataset shift.
Used by slides/mlops.qmd.
"""
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]
DATA = os.path.join(os.path.dirname(__file__), "data")


def _style(fig, **kwargs):
    kwargs.setdefault("margin", dict(t=110))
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
# DIAGRAMS
# ==========================================
def plot_hidden_debt():
    """After Sculley et al. (2015): the ML code is a small box in the middle of a large system."""
    boxes = [("Configuration", 0, 3, 3.2, 4), ("Data collection", 3.3, 3, 7.4, 4), ("Data verification", 7.5, 3, 10, 4),
             ("Feature extraction", 0, 1.6, 3.2, 2.9), ("ML code", 4.6, 1.95, 5.9, 2.55), ("Monitoring", 7.5, 1.6, 10, 2.9),
             ("Machine resource management", 0, 0, 3.2, 1.5), ("Analysis tools", 3.3, 0, 5.3, 1.5),
             ("Process management", 5.4, 0, 7.4, 1.5), ("Serving infrastructure", 7.5, 0, 10, 1.5)]
    fig = go.Figure()
    for name, x0, y0, x1, y1 in boxes:
        ml = name == "ML code"
        fig.add_shape(type='rect', x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color='white', width=3),
                      fillcolor=PALETTE[3] if ml else '#E0E7FF')
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"<b>{name}</b>" if ml else name, showarrow=False,
                           font=dict(size=16 if not ml else 15, color='white' if ml else '#1E1B4B'))
    fig.update_xaxes(visible=False, range=[-0.1, 10.1]); fig.update_yaxes(visible=False, range=[-0.1, 4.1])
    return _style(fig, title=_title("Only a small fraction of a real ML system is the ML code",
                                    "After Sculley et al. (2015), “Hidden Technical Debt in Machine Learning Systems” (box sizes are illustrative)"),
                  margin=dict(t=90, b=10, l=10, r=10))


def plot_lifecycle():
    steps = ["Data:<br>collect, version,<br>validate", "Train:<br>experiments,<br>tracking", "Evaluate:<br>held-out data,<br>baselines",
             "Register:<br>versioned model,<br>model card", "Deploy:<br>batch or<br>real-time", "Monitor:<br>drift, performance,<br>feedback"]
    n = len(steps)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    x, y = 1.6 * np.cos(ang), np.sin(ang)
    fig = go.Figure()
    for i in range(n):
        j = (i + 1) % n
        fig.add_annotation(x=x[j] * 0.78 + x[i] * 0.22, y=y[j] * 0.78 + y[i] * 0.22, ax=x[i] * 0.78 + x[j] * 0.22, ay=y[i] * 0.78 + y[j] * 0.22,
                           xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=3, arrowwidth=3, arrowcolor='#94A3B8')
    fig.add_trace(go.Scatter(x=x, y=y, mode='markers', marker=dict(size=120, color=PALETTE[:n], opacity=0.9), hoverinfo='skip', showlegend=False))
    for i in range(n):
        fig.add_annotation(x=x[i], y=y[i], text=steps[i], showarrow=False, font=dict(size=14, color='white'))
    fig.add_annotation(x=0, y=0, text="<b>MLflow</b><br>tracks runs, data,<br>models, versions", showarrow=False, font=dict(size=16, color='#1E1B4B'))
    fig.update_xaxes(visible=False, range=[-2.3, 2.3]); fig.update_yaxes(visible=False, range=[-1.45, 1.45], scaleanchor='x')
    return _style(fig, title=_title("The machine learning lifecycle is a loop, not a line"), margin=dict(t=70, b=10, l=10, r=10))


# ==========================================
# EXPERIMENT TRACKING (real MLflow runs)
# ==========================================
def load_sweep():
    df = pd.read_csv(os.path.join(DATA, "mlflow_sweep_runs.csv"))
    df.columns = [c.rsplit(".", 1)[-1] for c in df.columns]
    return df.sort_values("cv_auc", ascending=True)


def plot_sweep_runs():
    df = load_sweep()
    best = df["cv_auc"].idxmax()
    colors = [PALETTE[1] if i == best else (PALETTE[0] if m == "logistic_regression" else PALETTE[2]) for i, m in zip(df.index, df["model"])]
    fig = go.Figure(go.Bar(y=df["runName"], x=df["cv_auc"], orientation='h', marker_color=colors,
                           error_x=dict(type='data', array=df["cv_auc_std"], color='#475569'),
                           text=[f"{v:.4f}" for v in df["cv_auc"]], textposition='inside', insidetextanchor='end',
                           textfont=dict(color='white')))
    return _style(fig, title=_title("Eight runs from one sweep, read back with mlflow.search_runs()",
                                    "5-fold cross-validated ROC AUC on the training set (bars: ± one standard deviation). Green: the run we would pick."),
                  xaxis=dict(title="cv_auc", range=[0.96, 1.0]), margin=dict(t=110, l=320))


def plot_metric_history():
    h = pd.read_csv(os.path.join(DATA, "mlflow_sgd_history.csv"))
    fig = go.Figure()
    for key, name, col in [("train_acc", "train_acc", PALETTE[0]), ("test_acc", "test_acc", PALETTE[3])]:
        d = h[h.metric == key]
        fig.add_trace(go.Scatter(x=d.step, y=d.value, mode='lines+markers', name=name, line=dict(color=col, width=3)))
    return _style(fig, title=_title("Metrics logged with step=epoch become curves in the MLflow UI",
                                    "SGD logistic regression, 20 epochs, breast-cancer data"),
                  xaxis_title="step (epoch)", yaxis=dict(title="accuracy", tickformat='.0%'),
                  legend=dict(x=0.75, y=0.1, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# MONITORING: DATASET SHIFT
# ==========================================
def _patients(n, rng, age_shift=0.0, prevalence_shift=0.0, concept_shift=0.0):
    age = rng.normal(60 + age_shift, 12, n)
    creat = rng.normal(1.0, 0.3, n)
    lact = rng.normal(1.5, 0.6, n)
    z = -8.6 + 0.06 * age + 1.8 * creat + (0.9 - concept_shift) * lact + prevalence_shift
    y = (rng.rand(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.c_[age, creat, lact], y


def simulate_drift(months=36, age_shift=8.0, prevalence_shift=0.7, concept_month=18, concept_strength=0.8, seed=0):
    """A risk model trained on month 0; afterwards the population ages (by age_shift years over the period), the outcome
    becomes more common (prevalence_shift in log-odds) and, from concept_month, one predictor loses its meaning
    (its coefficient falls by up to concept_strength)."""
    rng = np.random.RandomState(seed)
    Xtr, ytr = _patients(5000, rng)
    model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    rows = []
    ref_age = Xtr[:, 0]
    for m in range(months + 1):
        t = m / months
        cs = concept_strength * max(0, (m - concept_month) / max(1, months - concept_month))
        X, y = _patients(2000, rng, age_shift=age_shift * t, prevalence_shift=prevalence_shift * t, concept_shift=cs)
        p = model.predict_proba(X)[:, 1]
        bins = np.quantile(ref_age, np.linspace(0, 1, 11)); bins[0], bins[-1] = -np.inf, np.inf
        e = np.histogram(ref_age, bins)[0] / len(ref_age)
        a = np.histogram(X[:, 0], bins)[0] / len(X)
        psi = float(np.sum((a - e) * np.log((a + 1e-6) / (e + 1e-6))))
        rows.append(dict(month=m, auc=roc_auc_score(y, p), observed=y.mean(), expected=p.mean(), psi_age=psi))
    out = pd.DataFrame(rows)
    out.attrs.update(concept_month=concept_month, concept_strength=concept_strength)
    return out


def plot_drift(df=None):
    d = simulate_drift() if df is None else df
    cm = d.attrs.get("concept_month", 18)
    show_concept = d.attrs.get("concept_strength", 0.8) > 0 and cm < d.month.max()
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Discrimination: ROC AUC each month", "Calibration: observed vs predicted event rate"])
    fig.add_trace(go.Scatter(x=d.month, y=d.auc, mode='lines+markers', line=dict(color=PALETTE[0], width=3), name="AUC"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.month, y=d.observed, mode='lines+markers', line=dict(color='black', width=3), name="observed rate"), row=1, col=2)
    fig.add_trace(go.Scatter(x=d.month, y=d.expected, mode='lines+markers', line=dict(color=PALETTE[3], width=3, dash='dot'), name="mean predicted risk"), row=1, col=2)
    for c in (1, 2):
        if show_concept:
            fig.add_vline(x=cm, line_dash='dash', line_color='gray', row=1, col=c)
        fig.update_xaxes(title_text="months since deployment", row=1, col=c)
    if show_concept:
        fig.add_annotation(x=cm, y=d.auc.max(), text="new lab assay:<br>one predictor changes meaning", showarrow=False, xanchor='left', xshift=6,
                           font=dict(size=12), row=1, col=1)
    fig.update_yaxes(tickformat='.0%', row=1, col=2)
    return _style(fig, title=_title("A deployed risk model, never retrained (simulation)",
                                    "Patients get older and sicker from month 0; at month 18 a predictor's relation to the outcome weakens"),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


def plot_psi(df=None):
    d = simulate_drift() if df is None else df
    fig = go.Figure(go.Bar(x=d.month, y=d.psi_age, marker_color=[PALETTE[1] if v < 0.1 else (PALETTE[2] if v < 0.25 else PALETTE[3]) for v in d.psi_age]))
    for v, lbl in [(0.1, "0.1: watch"), (0.25, "0.25: investigate")]:
        fig.add_hline(y=v, line_dash='dash', line_color='gray', annotation_text=lbl, annotation_position='top left')
    return _style(fig, title=_title("Drift alarm on one input: population stability index of patient age",
                                    "Compares this month's age distribution with the training data, in 10 bins. Rules of thumb: below 0.1 stable, above 0.25 a real shift."),
                  xaxis_title="months since deployment", yaxis_title="PSI")
