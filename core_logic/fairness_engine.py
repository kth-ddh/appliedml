"""
Fairness engine: group fairness metrics for a clinical risk model, and the main sources of unfairness
discussed in the ethics lecture (different base rates, measurement bias, label bias, under-representation),
with two mitigation methods (pre-processing by reweighing, post-processing by group thresholds).

All data are simulated. Group B stands for any patient group that is smaller, measured less accurately
(e.g. pulse oximeters over-estimate oxygen saturation in patients with darker skin; Sjoding et al., 2020)
or under-diagnosed in the recorded labels (e.g. cost used as a proxy for need; Obermeyer et al., 2019).
Used by demo_app (Fairness workspace) and notebooks/day02_fairness.ipynb.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

GROUP_COLORS = {"A": "#4F46E5", "B": "#F59E0B"}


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
# DATA
# ==========================================
def make_fairness_data(n=8000, frac_b=0.25, base_rate_gap=0.0, measurement_bias=0.0, label_bias=0.0, seed=0):
    """Simulated patients with two risk factors and a group label.

    - base_rate_gap: extra log-odds of disease in group B (B is sicker on average when > 0).
    - measurement_bias: in group B the second risk factor is recorded this many units too low
      (the device makes B patients look healthier than they are).
    - label_bias: fraction of group B's true cases missing from the recorded label (under-diagnosis).
    Columns: group, x1, x2_true, x2 (as measured), y_true (true condition), y (recorded label).
    """
    rng = np.random.RandomState(seed)
    group = np.where(rng.rand(n) < frac_b, "B", "A")
    x1 = rng.normal(0, 1, n)
    x2_true = rng.normal(0, 1, n)
    z = -1.6 + 1.2 * x1 + 1.0 * x2_true + base_rate_gap * (group == "B")
    y_true = (rng.rand(n) < 1 / (1 + np.exp(-z))).astype(int)
    x2 = x2_true - measurement_bias * (group == "B") + rng.normal(0, 0.1, n)
    missed = (group == "B") & (y_true == 1) & (rng.rand(n) < label_bias)
    y = np.where(missed, 0, y_true)
    return pd.DataFrame(dict(group=group, x1=x1, x2_true=x2_true, x2=x2, y_true=y_true, y=y))


def split(df, test_size=0.4, seed=0):
    return train_test_split(df, test_size=test_size, stratify=df["group"] + df["y"].astype(str), random_state=seed)


def features(df, use_group=False):
    X = df[["x1", "x2"]].to_numpy()
    if use_group:
        X = np.c_[X, (df["group"] == "B").astype(float)]
    return X


def train_model(train, use_group=False, sample_weight=None):
    """Logistic regression on the recorded label y."""
    return LogisticRegression().fit(features(train, use_group), train["y"], sample_weight=sample_weight)


def reweighing_weights(train):
    """Kamiran & Calders (2012): weight each (group, label) cell so group and label look independent."""
    w = np.ones(len(train))
    for g in train["group"].unique():
        for c in (0, 1):
            m = ((train["group"] == g) & (train["y"] == c)).to_numpy()
            if m.sum():
                w[m] = (train["group"] == g).mean() * (train["y"] == c).mean() / m.mean()
    return w


# ==========================================
# METRICS
# ==========================================
def group_metrics(y, p, group, thresholds=0.5):
    """Per-group confusion-matrix metrics. thresholds: one number, or a dict {group: threshold}."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    rows = []
    for g in sorted(np.unique(group)):
        m = group == g
        t = thresholds[g] if isinstance(thresholds, dict) else thresholds
        yy, pp = y[m], p[m]
        pred = pp >= t
        tp, fp = np.sum(pred & (yy == 1)), np.sum(pred & (yy == 0))
        fn, tn = np.sum(~pred & (yy == 1)), np.sum(~pred & (yy == 0))
        div = lambda a, b: a / b if b else np.nan
        rows.append(dict(group=g, n=int(m.sum()), threshold=t, base_rate=yy.mean(), mean_predicted=pp.mean(),
                         selection_rate=pred.mean(), TPR=div(tp, tp + fn), FPR=div(fp, fp + tn), PPV=div(tp, tp + fp),
                         FNR=div(fn, tp + fn), accuracy=(tp + tn) / len(yy),
                         AUC=roc_auc_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan))
    return pd.DataFrame(rows).set_index("group")


def fairness_gaps(metrics):
    """Differences between groups (B − A) for the common fairness criteria."""
    a, b = metrics.loc["A"], metrics.loc["B"]
    return pd.Series({
        "demographic parity (selection rate)": b.selection_rate - a.selection_rate,
        "equal opportunity (TPR)": b.TPR - a.TPR,
        "false positive rate": b.FPR - a.FPR,
        "equalised odds (max of TPR, FPR gaps)": max(abs(b.TPR - a.TPR), abs(b.FPR - a.FPR)),
        "predictive parity (PPV)": b.PPV - a.PPV,
        "calibration in the large (mean predicted − base rate)": (b.mean_predicted - b.base_rate) - (a.mean_predicted - a.base_rate),
    })


def threshold_for_tpr(y, p, target_tpr):
    """Smallest threshold that still reaches the target true positive rate."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    k = max(1, int(np.ceil(target_tpr * len(pos))))
    return float(pos[k - 1])


def equal_opportunity_thresholds(y, p, group, target_tpr=0.8):
    """Post-processing: a separate threshold per group so that every group has the same TPR."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    return {g: threshold_for_tpr(y[group == g], p[group == g], target_tpr) for g in sorted(np.unique(group))}


# ==========================================
# PLOTS
# ==========================================
METRIC_LABELS = {"selection_rate": "flagged as high risk", "TPR": "sick patients caught (TPR)",
                 "FPR": "healthy patients flagged (FPR)", "PPV": "flags that are correct (PPV)",
                 "base_rate": "actually sick (base rate)"}


def plot_group_metrics(metrics, title="Error rates by group"):
    fig = go.Figure()
    for g in metrics.index:
        vals = [metrics.loc[g, k] for k in METRIC_LABELS]
        fig.add_trace(go.Bar(x=list(METRIC_LABELS.values()), y=vals, name=f"group {g} (n = {metrics.loc[g, 'n']:,})",
                             marker_color=GROUP_COLORS.get(g), text=[f"{v:.2f}" for v in vals], textposition='outside'))
    return _style(fig, barmode='group', title=_title(title), yaxis=dict(range=[0, 1.1], title="rate"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_score_distributions(y, p, group):
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["patients without the condition", "patients with the condition"], horizontal_spacing=0.08)
    for c, lab in [(1, 0), (2, 1)]:
        for g in ["A", "B"]:
            m = (group == g) & (y == lab)
            fig.add_trace(go.Histogram(x=p[m], xbins=dict(start=0, end=1, size=0.04), histnorm='probability', name=f"group {g}",
                                       marker_color=GROUP_COLORS[g], opacity=0.6, showlegend=c == 1), row=1, col=c)
        fig.update_xaxes(title_text="predicted risk", range=[0, 1], row=1, col=c)
    return _style(fig, barmode='overlay', title=_title("Predicted risk by group"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_group_roc(y, p, group):
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    fig = go.Figure()
    for g in ["A", "B"]:
        m = group == g
        fpr, tpr, _ = roc_curve(y[m], p[m])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"group {g}: AUC {roc_auc_score(y[m], p[m]):.2f}",
                                 line=dict(color=GROUP_COLORS[g], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), showlegend=False))
    return _style(fig, title=_title("ROC curve by group", "A lower curve means the model separates sick from healthy patients less well in that group"),
                  xaxis_title="false positive rate", yaxis_title="true positive rate", legend=dict(x=0.55, y=0.08))


def plot_calibration_by_group(y, p, group, bins=8):
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), name="perfect calibration"))
    edges = np.linspace(0, 1, bins + 1)
    for g in ["A", "B"]:
        m = group == g
        idx = np.clip(np.digitize(p[m], edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            sel = idx == b
            if sel.sum() >= 15:
                xs.append(p[m][sel].mean()); ys.append(y[m][sel].mean())
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines+markers', name=f"group {g}", line=dict(color=GROUP_COLORS[g], width=3)))
    return _style(fig, title=_title("Calibration by group", "Points below the diagonal: the model over-estimates risk for that group; above: under-estimates it"),
                  xaxis=dict(title="predicted risk", range=[0, 1]), yaxis=dict(title="observed rate", range=[0, 1]), legend=dict(x=0.02, y=0.98))


def plot_threshold_tradeoff(y, p, group, marks=None):
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    ts = np.linspace(0.02, 0.98, 97)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["true positive rate", "false positive rate"], horizontal_spacing=0.08)
    for g in ["A", "B"]:
        m = group == g
        tpr = [np.mean(p[m][y[m] == 1] >= t) for t in ts]
        fpr = [np.mean(p[m][y[m] == 0] >= t) for t in ts]
        fig.add_trace(go.Scatter(x=ts, y=tpr, name=f"group {g}", line=dict(color=GROUP_COLORS[g], width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=ts, y=fpr, showlegend=False, line=dict(color=GROUP_COLORS[g], width=3)), row=1, col=2)
        if marks and g in marks:
            for c in (1, 2):
                fig.add_vline(x=marks[g], line_dash='dot', line_color=GROUP_COLORS[g], row=1, col=c)
    for c in (1, 2):
        fig.update_xaxes(title_text="threshold", row=1, col=c)
        fig.update_yaxes(range=[0, 1.02], row=1, col=c)
    return _style(fig, title=_title("Moving the threshold moves both error rates", "Dotted lines: the thresholds currently in use for each group"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def label_bias_audit(label_biases=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6), seed=0):
    """Train (with the group as a feature, as models often can infer it) on recorded labels with increasing
    under-diagnosis in group B; audit group B against the recorded labels and against the true condition."""
    rows = []
    for lb in label_biases:
        df = make_fairness_data(label_bias=lb, seed=seed)
        tr, te = split(df, seed=seed)
        p = train_model(tr, use_group=True).predict_proba(features(te, use_group=True))[:, 1]
        for lab in ("y", "y_true"):
            m = group_metrics(te[lab], p, te["group"])
            rows.append(dict(label_bias=lb, audited_against="recorded labels" if lab == "y" else "true condition",
                             calibration_B=m.loc["B", "mean_predicted"] - m.loc["B", "base_rate"],
                             TPR_A=m.loc["A", "TPR"], TPR_B=m.loc["B", "TPR"]))
    return pd.DataFrame(rows)


def plot_label_bias(audit=None):
    a = label_bias_audit() if audit is None else audit
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Group B: mean predicted risk − observed rate", "Group B: sick patients the model flags (TPR)"])
    for lab, col, dash in [("recorded labels", "#94A3B8", 'dot'), ("true condition", "#EF4444", None)]:
        d = a[a.audited_against == lab]
        fig.add_trace(go.Scatter(x=d.label_bias, y=d.calibration_B, mode='lines+markers', name=f"checked against {lab}",
                                 line=dict(color=col, width=3, dash=dash)), row=1, col=1)
        fig.add_trace(go.Scatter(x=d.label_bias, y=d.TPR_B, mode='lines+markers', showlegend=False,
                                 line=dict(color=col, width=3, dash=dash)), row=1, col=2)
    for c in (1, 2):
        fig.update_xaxes(title_text="share of group B's true cases missing from the labels", tickformat='.0%', row=1, col=c)
    fig.add_hline(y=0, line_color='gray', row=1, col=1)
    fig.update_yaxes(tickformat='.0%', row=1, col=1)
    fig.update_yaxes(tickformat='.0%', range=[0, 0.6], row=1, col=2)
    return _style(fig, title=_title("Label bias hides itself",
                                    "Audited against the recorded labels, the model looks perfectly calibrated for group B. Against the true condition, it under-estimates their risk."),
                  legend=dict(orientation='h', y=-0.25, x=0.5, xanchor='center'))
