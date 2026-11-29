"""
Clustering engine for the unsupervised-learning lecture.

k-means step by step, initialization and outlier sensitivity, choosing k, silhouettes,
hierarchical clustering and dendrograms, DBSCAN, distance measures, the curse of
dimensionality, and PCA / t-SNE projections.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.datasets import make_blobs, make_moons, make_circles, load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899", "#84CC16",
           "#14B8A6", "#F97316"]
NOISE_COLOR = "#9CA3AF"


def _style(fig, **kwargs):
    kwargs.setdefault("margin", dict(t=110))  # room for the title above subplot titles
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB', zeroline=False)
    fig.update_yaxes(gridcolor='#E5E7EB', zeroline=False)
    return fig


def _color(label):
    return NOISE_COLOR if label < 0 else PALETTE[int(label) % len(PALETTE)]


def _scatter_labels(fig, X, labels, row=None, col=None, size=6, showlegend=False, names=None):
    """Adds one scatter trace per cluster label (label -1 = noise, drawn grey)."""
    kw = dict(row=row, col=col) if row else {}
    for lab in np.unique(labels):
        m = labels == lab
        name = (names or {}).get(lab, "noise" if lab < 0 else f"cluster {lab}")
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode='markers', name=name, showlegend=showlegend,
                                 marker=dict(color=_color(lab), size=size, opacity=0.8,
                                             symbol='x' if lab < 0 else 'circle')), **kw)


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def make_cluster_data(kind="blobs", n_samples=500, seed=0):
    """
    Synthetic 2D datasets with different cluster shapes:
    'blobs' (round, well separated), 'moons', 'circles', 'aniso' (stretched blobs) and
    'varied' (blobs of very different spread).
    """
    if kind == "blobs":
        X, _ = make_blobs(n_samples, centers=[[-4, 2], [0, 4], [3, -1], [-2, -3], [4, 3.5]],
                          cluster_std=0.8, random_state=seed)
    elif kind == "moons":
        X, _ = make_moons(n_samples, noise=0.07, random_state=seed)
    elif kind == "circles":
        X, _ = make_circles(n_samples, noise=0.05, factor=0.45, random_state=seed)
    elif kind == "aniso":
        X, _ = make_blobs(n_samples, centers=3, random_state=170)
        X = X @ np.array([[0.6, -0.64], [-0.41, 0.85]])
    elif kind == "varied":
        X, _ = make_blobs(n_samples, centers=[[-3, 0], [2, 2], [3, -3]], cluster_std=[1.6, 0.35, 0.6],
                          random_state=seed)
    else:
        raise ValueError(kind)
    return StandardScaler().fit_transform(X)


# ---------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------
def kmeans_steps(X, k, seed=0, max_iter=20):
    """
    Runs Lloyd's algorithm by hand and records every step.
    Returns a list of dicts with the centroids, the assignments and the inertia
    (within-cluster sum of squared distances) after each assignment step.
    """
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)].copy()
    steps = []
    for it in range(max_iter):
        d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(1)
        inertia = float(d2[np.arange(len(X)), labels].sum())
        steps.append({"iteration": it, "centroids": centroids.copy(), "labels": labels, "inertia": inertia})
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centroids[j] for j in range(k)])
        if np.allclose(new, centroids):
            break
        centroids = new
    return steps


def plot_kmeans_steps(X, steps, show=None, cols=4):
    """Panels of the k-means iterations: points coloured by assignment, centroids as stars,
    arrows showing where each centroid moves next."""
    show = show or sorted({0, 1, 2, len(steps) - 1})
    rows = int(np.ceil(len(show) / cols))
    titles = [f"Iteration {steps[i]['iteration']}" + (" (converged)" if i == len(steps) - 1 else "")
              + f"<br><sup>inertia = {steps[i]['inertia']:.1f}</sup>" for i in show]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.03, vertical_spacing=0.12)
    for n, i in enumerate(show):
        r, c = n // cols + 1, n % cols + 1
        s = steps[i]
        _scatter_labels(fig, X, s["labels"], r, c, size=5)
        cen = s["centroids"]
        fig.add_trace(go.Scatter(x=cen[:, 0], y=cen[:, 1], mode='markers', showlegend=False,
                                 marker=dict(symbol='star', size=18, color=[_color(j) for j in range(len(cen))],
                                             line=dict(width=2, color='#111827'))), row=r, col=c)
        if i + 1 < len(steps):
            nxt = steps[i + 1]["centroids"]
            for a, b in zip(cen, nxt):
                if np.linalg.norm(b - a) > 1e-3:
                    fig.add_annotation(x=b[0], y=b[1], ax=a[0], ay=a[1], xref=f"x{n + 1 if n else ''}",
                                       yref=f"y{n + 1 if n else ''}", axref=f"x{n + 1 if n else ''}",
                                       ayref=f"y{n + 1 if n else ''}", showarrow=True, arrowhead=2,
                                       arrowwidth=2, arrowcolor='#111827')
        fig.update_xaxes(showticklabels=False, row=r, col=c)
        fig.update_yaxes(showticklabels=False, row=r, col=c)
    return _style(fig, title=dict(text="<b>k-means, step by step</b>", font=dict(size=16)))


def plot_kmeans_inits(X, k=5, seeds=(0, 3, 7), cols=None):
    """Same data, same k, different random starting centroids: different local optima."""
    fig = make_subplots(rows=1, cols=len(seeds), horizontal_spacing=0.03,
                        subplot_titles=[" " for _ in seeds])
    for j, seed in enumerate(seeds, start=1):
        km = KMeans(k, init="random", n_init=1, max_iter=300, random_state=seed).fit(X)
        _scatter_labels(fig, X, km.labels_, 1, j, size=5)
        fig.add_trace(go.Scatter(x=km.cluster_centers_[:, 0], y=km.cluster_centers_[:, 1], mode='markers',
                                 showlegend=False, marker=dict(symbol='star', size=16, color='#111827')), row=1, col=j)
        fig.layout.annotations[j - 1].text = f"Random start #{seed}<br><sup>inertia = {km.inertia_:.1f}</sup>"
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)
    return _style(fig, title=dict(text=f"<b>k-means with k = {k}: the result depends on the starting centroids</b>",
                                  font=dict(size=16)))


def plot_kmeans_outlier(seed=0):
    """Two clear clusters and one extreme point: with k = 2, k-means may give a centroid to the outlier."""
    rng = np.random.default_rng(seed)
    A = rng.normal([0, 0], 0.5, (25, 2))
    B = rng.normal([3, 0], 0.5, (25, 2))
    X = np.vstack([A, B, [[14, 0.5]]])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.06,
                        subplot_titles=("k-means, k = 2: the outlier grabs a centroid",
                                        "After removing the outlier: the natural clusters"))
    for j, data in enumerate([X, X[:-1]], start=1):
        km = KMeans(2, n_init=10, random_state=0).fit(data)
        _scatter_labels(fig, data, km.labels_, 1, j, size=8)
        fig.add_trace(go.Scatter(x=km.cluster_centers_[:, 0], y=km.cluster_centers_[:, 1], mode='markers',
                                 showlegend=False, marker=dict(symbol='star', size=18, color='#111827')), row=1, col=j)
        fig.update_xaxes(range=[-2, 15.5], row=1, col=j)
        fig.update_yaxes(range=[-2.5, 2.5], row=1, col=j)
    fig.add_annotation(x=14, y=0.5, text="outlier", showarrow=True, ay=-40, row=1, col=1)
    return _style(fig, title=dict(text="<b>k-means is sensitive to outliers</b>", font=dict(size=16)))


def plot_algorithm_comparison(kinds=("blobs", "aniso", "moons", "circles"), seed=0):
    """
    Rows: datasets with different shapes. Columns: k-means, agglomerative (Ward and single
    linkage) and DBSCAN. Shows which assumption each algorithm makes about cluster shape.
    """
    params = {"blobs": dict(k=5, eps=0.2), "aniso": dict(k=3, eps=0.25), "moons": dict(k=2, eps=0.25),
              "circles": dict(k=2, eps=0.3)}
    algos = ["k-means", "Agglomerative (Ward)", "Agglomerative (single link)", "DBSCAN"]
    fig = make_subplots(rows=len(kinds), cols=len(algos), column_titles=algos, horizontal_spacing=0.02,
                        vertical_spacing=0.02)
    for r, kind in enumerate(kinds, start=1):
        X = make_cluster_data(kind, 400, seed)
        p = params[kind]
        labels = [KMeans(p["k"], n_init=10, random_state=0).fit_predict(X),
                  AgglomerativeClustering(p["k"], linkage="ward").fit_predict(X),
                  AgglomerativeClustering(p["k"], linkage="single").fit_predict(X),
                  DBSCAN(eps=p["eps"], min_samples=5).fit_predict(X)]
        for c, lab in enumerate(labels, start=1):
            _scatter_labels(fig, X, lab, r, c, size=4)
            fig.update_xaxes(showticklabels=False, row=r, col=c)
            fig.update_yaxes(showticklabels=False, row=r, col=c)
    return _style(fig, title=dict(text="<b>Different algorithms, different assumptions about shape</b>",
                                  font=dict(size=16)), margin=dict(t=110))


# ---------------------------------------------------------------------
# Choosing k and evaluating clusters
# ---------------------------------------------------------------------
def elbow_and_silhouette(X, k_range=range(2, 11), seed=0):
    """Inertia (for the elbow method) and mean silhouette score for each k."""
    ks, inertia, sil = list(k_range), [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    return ks, inertia, sil


def plot_elbow_and_silhouette(X, k_range=range(2, 11), seed=0):
    ks, inertia, sil = elbow_and_silhouette(X, k_range, seed)
    best = ks[int(np.argmax(sil))]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Elbow method: inertia vs k", "Mean silhouette score vs k"))
    fig.add_trace(go.Scatter(x=ks, y=inertia, mode='lines+markers', line=dict(color=PALETTE[0], width=3),
                             marker=dict(size=9), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=ks, y=sil, mode='lines+markers', line=dict(color=PALETTE[1], width=3),
                             marker=dict(size=9), showlegend=False), row=1, col=2)
    for c in (1, 2):
        fig.add_vline(x=best, line=dict(color='#6B7280', dash='dot'), row=1, col=c)
    fig.update_xaxes(title_text="number of clusters k", dtick=1)
    fig.update_yaxes(title_text="inertia (within-cluster SS)", row=1, col=1)
    fig.update_yaxes(title_text="silhouette", row=1, col=2)
    return _style(fig, title=dict(text=f"<b>Choosing k</b><br><span style='font-size:12px;color:gray'>"
                                       f"Both point to k = {best}</span>", font=dict(size=16)))


def plot_silhouette_diagram(X, k, seed=0):
    """Per-point silhouette values, grouped by cluster, next to the clustering itself."""
    labels = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    s = silhouette_samples(X, labels)
    avg = s.mean()
    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55], horizontal_spacing=0.08,
                        subplot_titles=(f"Silhouette of every point (k = {k})", "The clustering"))
    y0 = 0
    for lab in range(k):
        vals = np.sort(s[labels == lab])
        ys = np.arange(y0, y0 + len(vals))
        fig.add_trace(go.Bar(x=vals, y=ys, orientation='h', marker_color=_color(lab), marker_line_width=0,
                             width=1.0, showlegend=False), row=1, col=1)
        y0 += len(vals) + 10
    fig.add_vline(x=avg, line=dict(color=PALETTE[3], dash='dash'), row=1, col=1,
                  annotation_text=f"mean = {avg:.2f}", annotation_position="top right")
    fig.update_xaxes(title_text="silhouette s(i)", range=[-0.2, 1], row=1, col=1)
    fig.update_yaxes(showticklabels=False, title_text="points, grouped by cluster", row=1, col=1)
    _scatter_labels(fig, X, labels, 1, 2, size=5)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    return _style(fig, bargap=0, title=dict(text="<b>Silhouette analysis</b>", font=dict(size=16)))


# ---------------------------------------------------------------------
# Hierarchical clustering
# ---------------------------------------------------------------------
def plot_dendrogram_with_cut(X, method="ward", n_clusters=3):
    """
    Left: the dendrogram (merge height = distance between merged clusters), with a horizontal
    cut that yields `n_clusters`. Right: the resulting clusters.
    """
    Z = linkage(X, method=method)
    labels = fcluster(Z, n_clusters, criterion="maxclust") - 1
    cut = (Z[-n_clusters, 2] + Z[-n_clusters + 1, 2]) / 2
    d = dendrogram(Z, no_plot=True, color_threshold=cut)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.07,
                        subplot_titles=(f"Dendrogram ({method} linkage)", f"Cutting it gives {n_clusters} clusters"))
    for xs, ys, color in zip(d["icoord"], d["dcoord"], d["color_list"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', showlegend=False, hoverinfo='skip',
                                 line=dict(color='#374151' if color in ("C0", "b") else '#4F46E5', width=1.5)),
                      row=1, col=1)
    fig.add_hline(y=cut, line=dict(color=PALETTE[3], dash='dash', width=2), row=1, col=1,
                  annotation_text="cut", annotation_position="top left")
    fig.update_xaxes(showticklabels=False, title_text="data points", row=1, col=1)
    fig.update_yaxes(title_text="merge distance (height)", row=1, col=1)
    _scatter_labels(fig, X, labels, 1, 2, size=7)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    return _style(fig, title=dict(text="<b>Hierarchical (agglomerative) clustering</b>", font=dict(size=16)))


def plot_linkage_comparison(seed=0):
    """Single, complete, average and Ward linkage on the same awkward dataset."""
    rng = np.random.default_rng(seed)
    Xm, _ = make_moons(300, noise=0.06, random_state=seed)
    blob = rng.normal([2.6, -0.9], 0.15, (60, 2))
    bridge = np.c_[np.linspace(1.1, 2.4, 12), np.linspace(-0.4, -0.85, 12)]
    X = StandardScaler().fit_transform(np.vstack([Xm, blob, bridge]))
    methods = ["single", "complete", "average", "ward"]
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.02,
                        subplot_titles=["Single link (closest pair)", "Complete link (farthest pair)",
                                        "Average link", "Ward (min. variance)"])
    for j, m in enumerate(methods, start=1):
        lab = AgglomerativeClustering(3, linkage=m).fit_predict(X)
        _scatter_labels(fig, X, lab, 1, j, size=5)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)
    return _style(fig, title=dict(text="<b>How \"closest clusters\" is defined changes the result (3 clusters each)</b>",
                                  font=dict(size=16)))


# ---------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------
def dbscan_point_types(X, eps, min_samples):
    """Labels from DBSCAN plus a type for each point: 'core', 'border' or 'noise'."""
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    kind = np.full(len(X), "border", dtype=object)
    kind[db.core_sample_indices_] = "core"
    kind[db.labels_ == -1] = "noise"
    return db.labels_, kind


def plot_dbscan(X, eps=0.2, min_samples=5, n_circles=3):
    """DBSCAN result with core points (large), border points (small, ringed) and noise (grey x).
    A few eps-neighbourhoods are drawn to show what 'dense' means."""
    labels, kind = dbscan_point_types(X, eps, min_samples)
    fig = go.Figure()
    t = np.linspace(0, 2 * np.pi, 60)
    core_idx = np.where(kind == "core")[0]
    border_idx = np.where(kind == "border")[0]
    pick = list(core_idx[:: max(1, len(core_idx) // n_circles)][:n_circles]) + list(border_idx[:1])
    for i in pick:
        fig.add_trace(go.Scatter(x=X[i, 0] + eps * np.cos(t), y=X[i, 1] + eps * np.sin(t), mode='lines',
                                 line=dict(color='#111827', width=1, dash='dot'), showlegend=False, hoverinfo='skip'))
    for k, sym, size, name in [("core", "circle", 9, "core point"), ("border", "circle-open", 9, "border point"),
                               ("noise", "x", 9, "noise")]:
        m = kind == k
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode='markers', name=name,
                                 marker=dict(symbol=sym, size=size, line=dict(width=2),
                                             color=[_color(l) for l in labels[m]])))
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    fig.update_yaxes(scaleanchor="x")
    return _style(fig, title=dict(text=f"<b>DBSCAN</b> (eps = {eps}, MinPts = {min_samples})<br>"
                                       f"<span style='font-size:12px;color:gray'>{n_clusters} clusters, "
                                       f"{int((kind == 'noise').sum())} noise points. Dotted circles: eps-neighbourhoods"
                                       f"</span>", font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))


def plot_k_distance(X, k=5):
    """Sorted distance to each point's k-th nearest neighbour, with the 'knee' marked as a suggested eps."""
    d = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1]
    d = np.sort(d)
    x = np.arange(len(d))
    # knee = point farthest from the straight line joining the first and last points
    p1, p2 = np.array([0, d[0]]), np.array([len(d) - 1, d[-1]])
    dist = np.abs(np.cross(p2 - p1, np.c_[x, d] - p1)) / np.linalg.norm(p2 - p1)
    knee = int(np.argmax(dist))
    fig = go.Figure(go.Scatter(x=x, y=d, mode='lines', line=dict(color=PALETTE[0], width=3), showlegend=False))
    fig.add_trace(go.Scatter(x=[knee], y=[d[knee]], mode='markers+text', text=[f"  eps ≈ {d[knee]:.2f}"],
                             textposition='middle left', marker=dict(size=13, color=PALETTE[3]), showlegend=False))
    fig.add_hline(y=d[knee], line=dict(color=PALETTE[3], dash='dot'))
    fig.update_xaxes(title_text="points, sorted by k-distance")
    fig.update_yaxes(title_text=f"distance to {k}-th nearest neighbour")
    return _style(fig, title=dict(text=f"<b>k-distance graph (k = MinPts = {k})</b>", font=dict(size=16)))


# ---------------------------------------------------------------------
# Distances and dimensionality
# ---------------------------------------------------------------------
def plot_minkowski_unit_balls(ps=(0.5, 1, 2, np.inf)):
    """All points at distance 1 from the origin, for different Minkowski p."""
    t = np.linspace(0, 2 * np.pi, 400)
    u = np.c_[np.cos(t), np.sin(t)]
    fig = go.Figure()
    names = {0.5: "p = 0.5 (not a true metric)", 1: "p = 1 (Manhattan)", 2: "p = 2 (Euclidean)",
             np.inf: "p = ∞ (Chebyshev)"}
    for k, p in enumerate(ps):
        norm = np.abs(u).max(1) if np.isinf(p) else (np.abs(u) ** p).sum(1) ** (1 / p)
        pts = u / norm[:, None]
        fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode='lines', name=names.get(p, f"p = {p}"),
                                 line=dict(color=PALETTE[k], width=3)))
    fig.update_xaxes(range=[-1.25, 1.25], zeroline=True, zerolinecolor='#9CA3AF')
    fig.update_yaxes(range=[-1.25, 1.25], scaleanchor="x", zeroline=True, zerolinecolor='#9CA3AF')
    return _style(fig, title=dict(text="<b>\"Distance = 1\" under different Minkowski p</b>", font=dict(size=16)),
                  legend=dict(x=1.02, y=1))


def plot_distance_concentration(dims=(2, 5, 10, 20, 50, 100, 200, 500, 1000), n=500, seed=0):
    """
    As dimension grows, the nearest and farthest neighbours of a point end up almost the same
    distance away, so 'nearest' stops meaning much.
    """
    rng = np.random.default_rng(seed)
    ratio = []
    for d in dims:
        X = rng.uniform(size=(n, d))
        q = rng.uniform(size=d)
        dist = np.linalg.norm(X - q, axis=1)
        ratio.append((dist.max() - dist.min()) / dist.min())
    fig = go.Figure(go.Scatter(x=list(dims), y=ratio, mode='lines+markers', line=dict(color=PALETTE[3], width=3),
                               marker=dict(size=9), showlegend=False))
    fig.update_xaxes(type='log', title_text="number of dimensions")
    fig.update_yaxes(type='log', title_text="(farthest − nearest) / nearest")
    return _style(fig, title=dict(text="<b>Distances concentrate in high dimensions</b>", font=dict(size=16)))


# ---------------------------------------------------------------------
# Representation learning: PCA and t-SNE on handwritten digits
# ---------------------------------------------------------------------
def load_digit_data():
    """8×8 handwritten digit images (1,797 samples, 64 pixel features), bundled with scikit-learn."""
    d = load_digits()
    return d.data, d.target, d.images


def plot_digit_examples(n=10):
    X, y, images = load_digit_data()
    idx = [int(np.where(y == k)[0][0]) for k in range(n)]
    fig = make_subplots(rows=1, cols=n, horizontal_spacing=0.01, subplot_titles=[str(y[i]) for i in idx])
    for j, i in enumerate(idx, start=1):
        fig.add_trace(go.Heatmap(z=images[i][::-1], colorscale='Greys', showscale=False, hoverinfo='skip'),
                      row=1, col=j)
        fig.update_xaxes(visible=False, row=1, col=j)
        fig.update_yaxes(visible=False, row=1, col=j, scaleanchor=f"x{j if j > 1 else ''}")
    return _style(fig, title=dict(text="<b>Each image is a point in 64-dimensional space</b> (one dimension per pixel)",
                                  font=dict(size=15)))


def plot_pca_digits():
    """Left: cumulative explained variance. Right: the digits projected onto the first two components."""
    X, y, _ = load_digit_data()
    pca = PCA().fit(X)
    Z = pca.transform(X)[:, :2]
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.searchsorted(cum, 0.9) + 1)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.08,
                        subplot_titles=("Cumulative explained variance", "First two principal components"))
    fig.add_trace(go.Scatter(x=np.arange(1, 65), y=cum, mode='lines', line=dict(color=PALETTE[0], width=3),
                             showlegend=False), row=1, col=1)
    fig.add_hline(y=0.9, line=dict(color='#6B7280', dash='dot'), row=1, col=1)
    fig.add_vline(x=n90, line=dict(color=PALETTE[3], dash='dot'), row=1, col=1,
                  annotation_text=f"{n90} of 64 components → 90%", annotation_position="bottom right")
    for k in range(10):
        m = y == k
        fig.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1], mode='markers', name=str(k),
                                 marker=dict(color=PALETTE[k], size=4, opacity=0.7)), row=1, col=2)
    fig.update_xaxes(title_text="number of components", row=1, col=1)
    fig.update_yaxes(title_text="fraction of variance", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(title_text="PC 1", row=1, col=2)
    fig.update_yaxes(title_text="PC 2", row=1, col=2)
    return _style(fig, title=dict(text="<b>PCA on handwritten digits</b> (labels used only for colour)",
                                  font=dict(size=16)), legend=dict(title="digit", itemsizing='constant'))


def plot_tsne_digits(seed=0):
    """t-SNE embedding of the digits: a non-linear map that preserves local neighbourhoods."""
    X, y, _ = load_digit_data()
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(X)
    fig = go.Figure()
    for k in range(10):
        m = y == k
        fig.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1], mode='markers', name=str(k),
                                 marker=dict(color=PALETTE[k], size=4, opacity=0.75)))
        c = np.median(Z[m], axis=0)
        fig.add_annotation(x=c[0], y=c[1], text=f"<b>{k}</b>", showarrow=False,
                           font=dict(size=18, color='#111827'), bgcolor='rgba(255,255,255,0.7)')
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return _style(fig, title=dict(text="<b>t-SNE on handwritten digits</b> (labels used only for colour)",
                                  font=dict(size=16)), legend=dict(title="digit", itemsizing='constant'))
