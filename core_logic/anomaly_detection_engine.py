"""
Anomaly detection engine for the unsupervised-learning lecture.

Generates a 2D dataset with known anomalies (a global outlier, a pair of nearby outliers and
a local outlier beside a dense cluster), scores it with statistical, distance-based,
density-based, isolation-based and boundary-based detectors, and draws the plots used in
the lecture. Every score is oriented so that HIGHER = MORE ANOMALOUS.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .clustering_engine import load_digit_data

NORMAL = "#4F46E5"
ANOMALY = "#EF4444"
SCORE_SCALE = "Inferno"


def _style(fig, **kwargs):
    kwargs.setdefault("margin", dict(t=110))  # room for the title above subplot titles
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB', zeroline=False)
    fig.update_yaxes(gridcolor='#E5E7EB', zeroline=False)
    return fig


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def make_anomaly_data(seed=0):
    """
    Returns X, y (1 = anomaly) and a dict of named points for annotation:
      A: a sparse, spread-out normal cluster
      D: a small, dense normal cluster
      C: a global outlier far from everything
      P: two outliers close to each other (they 'hide' each other from 1-NN distance)
      L: a local outlier: close to the dense cluster in absolute terms, but far for that cluster
    """
    rng = np.random.default_rng(seed)
    A = rng.normal([0, 0], 0.9, (60, 2))
    D = rng.normal([5, 0], 0.22, (60, 2))
    C = np.array([[2.5, 4.6]])
    P = np.array([[-2.6, 3.6], [-2.35, 3.8]])
    L = np.array([[5.0, 1.35]])
    X = np.vstack([A, D, C, P, L])
    y = np.r_[np.zeros(len(A) + len(D)), np.ones(4)].astype(int)
    n = len(A) + len(D)
    names = {"C": n, "P": n + 1, "L": n + 3, "A": None, "D": None}
    return X, y, names


# ---------------------------------------------------------------------
# Detectors: fit on X, return (scores for X, function scoring new points)
# ---------------------------------------------------------------------
def score_mahalanobis(X):
    """Statistical: robust (MCD) Mahalanobis distance from the bulk of the data, assuming one Gaussian blob."""
    mcd = MinCovDet(random_state=0).fit(X)
    f = lambda Z: np.sqrt(mcd.mahalanobis(Z))
    return f(X), f


def score_knn(X, k=5):
    """Distance-based: distance to the k-th nearest neighbour."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    own = nn.kneighbors(X)[0][:, -1]                         # +1 because each point is its own nearest neighbour
    f = lambda Z: NearestNeighbors(n_neighbors=k).fit(X).kneighbors(Z)[0][:, -1]
    return own, f


def score_lof(X, k=10):
    """Density-based: Local Outlier Factor, a point's density relative to its neighbours' (≈1 = normal)."""
    own = -LocalOutlierFactor(n_neighbors=k).fit(X).negative_outlier_factor_
    nov = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(X)
    return own, lambda Z: -nov.score_samples(Z)


def score_isolation_forest(X, seed=0):
    """Isolation-based: points that random splits isolate quickly are anomalous."""
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(X)
    f = lambda Z: -iso.score_samples(Z)
    return f(X), f


def score_ocsvm(X, nu=0.05, gamma=0.5):
    """Boundary-based: One-Class SVM learns a boundary around the normal data."""
    oc = OneClassSVM(nu=nu, gamma=gamma).fit(X)
    f = lambda Z: -oc.decision_function(Z)
    return f(X), f


DETECTORS = {
    "Mahalanobis (statistical)": score_mahalanobis,
    "k-NN distance (k = 5)": lambda X: score_knn(X, 5),
    "LOF (k = 10)": lambda X: score_lof(X, 10),
    "Isolation Forest": score_isolation_forest,
    "One-Class SVM": score_ocsvm,
}


def evaluate(y, scores):
    """ROC-AUC and average precision of an anomaly score against known labels."""
    return roc_auc_score(y, scores), average_precision_score(y, scores)


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------
def plot_outlier_types(seed=0):
    """Global, contextual and collective anomalies, side by side."""
    rng = np.random.default_rng(seed)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Global: far from everything",
                                        "Contextual: normal value, wrong time",
                                        "Collective: each value normal, the pattern is not"))
    # Global
    pts = rng.normal(0, 1, (150, 2))
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode='markers', marker=dict(color=NORMAL, size=6, opacity=0.6),
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=[4.2], y=[3.8], mode='markers', marker=dict(color=ANOMALY, size=14, symbol='diamond'),
                             showlegend=False), row=1, col=1)
    # Contextual: daily temperature over two years, one warm day in mid-winter
    days = np.arange(730)
    temp = 8 - 12 * np.cos(2 * np.pi * (days - 15) / 365) + rng.normal(0, 2, len(days))
    odd = 380
    temp[odd] = 17
    fig.add_trace(go.Scatter(x=days, y=temp, mode='lines', line=dict(color=NORMAL, width=1), showlegend=False),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=[odd], y=[temp[odd]], mode='markers', marker=dict(color=ANOMALY, size=12, symbol='diamond'),
                             showlegend=False), row=1, col=2)
    fig.add_annotation(x=odd, y=temp[odd], text="17 °C in January", ax=40, ay=-30, row=1, col=2)
    fig.add_hrect(y0=15, y1=21, fillcolor='#FEF3C7', opacity=0.5, line_width=0, row=1, col=2)
    fig.add_annotation(x=180, y=21.5, text="17 °C is normal in summer", showarrow=False, font=dict(size=11),
                       row=1, col=2)
    # Collective: ECG-like trace with a flat segment
    t = np.linspace(0, 10, 2000)
    beat = np.exp(-((t % 1 - 0.3) ** 2) / 0.0008) * 1.0 - 0.15 * np.exp(-((t % 1 - 0.36) ** 2) / 0.001) \
        + 0.2 * np.exp(-((t % 1 - 0.6) ** 2) / 0.004)
    sig = beat + rng.normal(0, 0.02, len(t))
    flat = (t > 5.05) & (t < 7.0)
    sig[flat] = 0.02 + rng.normal(0, 0.02, flat.sum())
    fig.add_trace(go.Scatter(x=t, y=sig, mode='lines', line=dict(color=NORMAL, width=1), showlegend=False),
                  row=1, col=3)
    fig.add_vrect(x0=5.05, x1=7.0, fillcolor=ANOMALY, opacity=0.12, line_width=0, row=1, col=3)
    fig.add_annotation(x=6.0, y=1.05, text="missing beats", showarrow=False, font=dict(color=ANOMALY), row=1, col=3)
    fig.update_xaxes(title_text="feature 1", row=1, col=1)
    fig.update_yaxes(title_text="feature 2", row=1, col=1)
    fig.update_xaxes(title_text="day", row=1, col=2)
    fig.update_yaxes(title_text="temperature (°C)", row=1, col=2)
    fig.update_xaxes(title_text="time (s)", row=1, col=3)
    fig.update_yaxes(title_text="ECG signal", row=1, col=3)
    return _style(fig, title=dict(text="<b>Three kinds of anomaly</b>", font=dict(size=16)))


def _annotate_named(fig, X, names, row=None, col=None):
    kw = dict(row=row, col=col) if row else {}
    for label, idx in names.items():
        if idx is not None:
            fig.add_annotation(x=X[idx, 0], y=X[idx, 1], text=f"<b>{label}</b>", showarrow=False, yshift=14,
                               font=dict(size=13, color='#111827'), **kw)
    fig.add_annotation(x=0, y=-2.6, text="<b>A</b> (sparse)", showarrow=False, font=dict(size=12), **kw)
    fig.add_annotation(x=5, y=-0.9, text="<b>D</b> (dense)", showarrow=False, font=dict(size=12), **kw)


def plot_point_scores(X, y, names, detectors, cols=None):
    """Each point coloured by its anomaly score (darker/brighter = more anomalous), one panel per detector."""
    titles = list(detectors)
    cols = cols or len(titles)
    fig = make_subplots(rows=1, cols=cols, horizontal_spacing=0.04, subplot_titles=[" "] * cols)
    for j, (title, fn) in enumerate(detectors.items(), start=1):
        s, _ = fn(X)
        auc, ap = evaluate(y, s)
        rank = s.argsort().argsort() / (len(s) - 1)          # colour by rank so panels are comparable
        fig.add_trace(go.Scatter(x=X[:, 0], y=X[:, 1], mode='markers', showlegend=False,
                                 marker=dict(color=rank, colorscale=SCORE_SCALE, size=9, cmin=0, cmax=1,
                                             line=dict(width=0.5, color='#374151'),
                                             showscale=(j == cols),
                                             colorbar=dict(title="score<br>rank", tickvals=[0, 1],
                                                           ticktext=["normal", "anomalous"]))),
                      row=1, col=j)
        top = np.argsort(s)[-4:]
        fig.add_trace(go.Scatter(x=X[top, 0], y=X[top, 1], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(size=20, color='rgba(0,0,0,0)', line=dict(width=2, color=ANOMALY))),
                      row=1, col=j)
        fig.layout.annotations[j - 1].text = f"{title}<br><sup>ROC-AUC {auc:.2f} · AP {ap:.2f}</sup>"
        _annotate_named(fig, X, names, 1, j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)
    return _style(fig, title=dict(text="<b>Anomaly scores per point</b> (red rings: the 4 highest scores; "
                                       "true anomalies are C, both P points and L)", font=dict(size=15)))


def plot_score_landscapes(X, y, names, detectors=None, grid=120):
    """
    The score each detector would give to ANY point in the plane (filled contours), with the data
    on top. This shows what each method thinks 'normal' looks like.
    """
    detectors = detectors or DETECTORS
    n = len(detectors)
    xs = np.linspace(X[:, 0].min() - 1.5, X[:, 0].max() + 1.5, grid)
    ys = np.linspace(X[:, 1].min() - 1.5, X[:, 1].max() + 1.5, grid)
    gx, gy = np.meshgrid(xs, ys)
    G = np.c_[gx.ravel(), gy.ravel()]
    fig = make_subplots(rows=1, cols=n, horizontal_spacing=0.02, subplot_titles=[" "] * n)
    for j, (title, fn) in enumerate(detectors.items(), start=1):
        s, f = fn(X)
        auc, ap = evaluate(y, s)
        z = f(G)
        z = (z.argsort().argsort() / (len(z) - 1)).reshape(gx.shape)
        fig.add_trace(go.Contour(x=xs, y=ys, z=z, colorscale=SCORE_SCALE, showscale=(j == n), ncontours=14,
                                 line=dict(width=0), opacity=0.85, hoverinfo='skip',
                                 colorbar=dict(title="score", tickvals=[0, 1], ticktext=["normal", "anomalous"])),
                      row=1, col=j)
        fig.add_trace(go.Scatter(x=X[y == 0, 0], y=X[y == 0, 1], mode='markers', showlegend=(j == 1), name='normal',
                                 marker=dict(color='white', size=5, line=dict(width=0.8, color='#111827'))),
                      row=1, col=j)
        fig.add_trace(go.Scatter(x=X[y == 1, 0], y=X[y == 1, 1], mode='markers', showlegend=(j == 1),
                                 name='true anomaly', marker=dict(color='#22D3EE', size=10, symbol='diamond',
                                                                  line=dict(width=1, color='#111827'))),
                      row=1, col=j)
        fig.layout.annotations[j - 1].text = f"{title}<br><sup>ROC-AUC {auc:.2f} · AP {ap:.2f}</sup>"
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)
    return _style(fig, title=dict(text="<b>What each detector considers normal</b> (dark = normal, bright = anomalous)",
                                  font=dict(size=15)),
                  legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5))


def _isolate(X, target, rng, bounds, max_depth=50):
    """Random axis-aligned splits until `target` is alone. Returns the list of split segments."""
    idx = np.arange(len(X))
    (x0, x1), (y0, y1) = bounds
    segs = []
    for _ in range(max_depth):
        if len(idx) <= 1:
            break
        dim = rng.integers(2)
        lo, hi = X[idx, dim].min(), X[idx, dim].max()
        if hi - lo < 1e-9:
            break
        cut = rng.uniform(lo, hi)
        if dim == 0:
            segs.append(((cut, cut), (y0, y1)))
            keep = X[idx, 0] < cut if X[target, 0] < cut else X[idx, 0] >= cut
            x0, x1 = (x0, cut) if X[target, 0] < cut else (cut, x1)
        else:
            segs.append(((x0, x1), (cut, cut)))
            keep = X[idx, 1] < cut if X[target, 1] < cut else X[idx, 1] >= cut
            y0, y1 = (y0, cut) if X[target, 1] < cut else (cut, y1)
        idx = idx[keep]
    return segs


def plot_isolation_paths(seed=3):
    """Random splits needed to isolate a normal point vs an anomaly: the anomaly is isolated much sooner."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (120, 2)), [[3.6, 3.2]]])
    normal_i = int(np.argmin(np.linalg.norm(X[:-1], axis=1)))
    targets = [(normal_i, "a normal point"), (len(X) - 1, "an anomaly")]
    bounds = ((X[:, 0].min() - 0.3, X[:, 0].max() + 0.3), (X[:, 1].min() - 0.3, X[:, 1].max() + 0.3))
    # average path length over many random trees, for the subtitle
    avg = {t: np.mean([len(_isolate(X, t, np.random.default_rng(s), bounds)) for s in range(300)]) for t, _ in targets}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.06, subplot_titles=[" ", " "])
    for j, (t, label) in enumerate(targets, start=1):
        segs = _isolate(X, t, np.random.default_rng(seed + j), bounds)
        for (sx, sy) in segs:
            fig.add_trace(go.Scatter(x=sx, y=sy, mode='lines', line=dict(color='#9CA3AF', width=1.2),
                                     showlegend=False, hoverinfo='skip'), row=1, col=j)
        fig.add_trace(go.Scatter(x=X[:, 0], y=X[:, 1], mode='markers', showlegend=False,
                                 marker=dict(color=NORMAL, size=5, opacity=0.6)), row=1, col=j)
        fig.add_trace(go.Scatter(x=[X[t, 0]], y=[X[t, 1]], mode='markers', showlegend=False,
                                 marker=dict(color=ANOMALY, size=14, symbol='diamond', line=dict(width=1, color='#111827'))),
                      row=1, col=j)
        fig.layout.annotations[j - 1].text = (f"Isolating {label}: {len(segs)} splits in this tree"
                                              f"<br><sup>average over 300 random trees: {avg[t]:.1f} splits</sup>")
        fig.update_xaxes(range=bounds[0], showticklabels=False, row=1, col=j)
        fig.update_yaxes(range=bounds[1], showticklabels=False, row=1, col=j)
    return _style(fig, title=dict(text="<b>Isolation Forest: anomalies are easy to separate</b>", font=dict(size=16)))


def plot_pca_reconstruction_anomalies(n_components=8, top=8):
    """
    Representation-based detection: compress the digit images with PCA, reconstruct them, and flag
    the images that reconstruct worst. Left: histogram of reconstruction errors. Right: the worst images.
    """
    X, y, images = load_digit_data()
    pca = PCA(n_components=n_components).fit(X)
    recon = pca.inverse_transform(pca.transform(X))
    err = ((X - recon) ** 2).mean(1)
    worst = np.argsort(err)[-top:][::-1]
    fig = make_subplots(rows=2, cols=top // 2 + 2, specs=[[{"rowspan": 2, "colspan": 2}, None]
                                                            + [{}] * (top // 2), [None, None] + [{}] * (top // 2)],
                        horizontal_spacing=0.02, vertical_spacing=0.12,
                        subplot_titles=["Reconstruction error of all 1,797 images"]
                        + [f"digit {y[i]}<br><sup>error {err[i]:.0f}</sup>" for i in worst])
    fig.add_trace(go.Histogram(x=err, nbinsx=50, marker_color=NORMAL, showlegend=False), row=1, col=1)
    fig.add_vline(x=err[worst[-1]], line=dict(color=ANOMALY, dash='dash'), row=1, col=1,
                  annotation_text=f"top {top}", annotation_position="top right")
    for k, i in enumerate(worst):
        r, c = k // (top // 2) + 1, k % (top // 2) + 3
        fig.add_trace(go.Heatmap(z=images[i][::-1], colorscale='Greys', showscale=False, hoverinfo='skip'), row=r, col=c)
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, row=r, col=c)
    fig.update_xaxes(title_text="mean squared reconstruction error", row=1, col=1)
    fig.update_yaxes(title_text="images", row=1, col=1)
    return _style(fig, title=dict(text=f"<b>Anomalies by reconstruction error</b> (PCA with {n_components} of 64 "
                                       "components)", font=dict(size=16)))
