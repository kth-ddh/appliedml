"""
Neural network engine: neurons, perceptrons, multilayer perceptrons, gradient descent and backpropagation.

Everything is written in plain numpy so the mathematics is visible. Functions return Plotly figures
and are used by slides/architectures.qmd.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import make_moons, make_circles, make_blobs, load_digits
from sklearn.model_selection import train_test_split

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]
CLASS_COLORS = ["#EF4444", "#4F46E5"]
REGION_SCALE = [[0, "#FEE2E2"], [0.5, "#F5F5F5"], [1, "#E0E7FF"]]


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
# ACTIVATION FUNCTIONS
# ==========================================
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


ACTIVATIONS = {
    "step": (lambda z: (z >= 0).astype(float), lambda z: np.zeros_like(z)),
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)),
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
}


def plot_activation_functions(names=("step", "sigmoid", "tanh", "relu")):
    """Each activation (top) and its derivative (bottom)."""
    z = np.linspace(-5, 5, 801)
    labels = {"step": "Step (perceptron)", "sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "ReLU"}
    fig = make_subplots(rows=2, cols=len(names), subplot_titles=[labels[n] for n in names] + [""] * len(names),
                        vertical_spacing=0.14, horizontal_spacing=0.05, row_heights=[0.55, 0.45])
    for i, n in enumerate(names, start=1):
        f, df = ACTIVATIONS[n]
        fig.add_trace(go.Scatter(x=z, y=f(z), line=dict(color=PALETTE[0], width=3), name="activation", showlegend=i == 1), row=1, col=i)
        fig.add_trace(go.Scatter(x=z, y=df(z), line=dict(color=PALETTE[3], width=3), name="derivative (slope)", showlegend=i == 1), row=2, col=i)
        fig.update_xaxes(title_text="z", row=2, col=i)
    fig.update_yaxes(title_text="g(z)", row=1, col=1)
    fig.update_yaxes(title_text="g′(z)", row=2, col=1)
    return _style(fig, title=_title("Activation functions and their slopes",
                                    "Learning needs a slope: the step has none, the sigmoid's is at most 0.25, ReLU's is 1 for every positive input"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


# ==========================================
# PERCEPTRON
# ==========================================
def make_separable_data(n=60, seed=5):
    X, y = make_blobs(n_samples=n, centers=[[-1.2, -1.0], [1.2, 1.0]], cluster_std=0.6, random_state=seed)
    return X, y


def perceptron_history(X, y, epochs=10, lr=1.0, seed=0):
    """Rosenblatt's rule: for every misclassified point, w <- w + lr * (y - y_hat) * x. Returns weights after each epoch."""
    rng = np.random.RandomState(seed)
    w, b = np.array([-0.8, 0.6]), 0.5          # start from a deliberately bad line
    hist = [(w.copy(), b, int(np.sum(((X @ w + b) >= 0) != y)))]
    for _ in range(epochs):
        for i in rng.permutation(len(y)):
            pred = float(X[i] @ w + b >= 0)
            w += lr * (y[i] - pred) * X[i]
            b += lr * (y[i] - pred)
        hist.append((w.copy(), b, int(np.sum(((X @ w + b) >= 0) != y))))
    return hist


def plot_perceptron_learning(epochs_to_show=(0, 1, 3), seed=5):
    """Decision boundary of the perceptron after a few epochs of Rosenblatt's learning rule."""
    X, y = make_separable_data(seed=seed)
    hist = perceptron_history(X, y, epochs=max(epochs_to_show), seed=0)
    fig = make_subplots(rows=1, cols=len(epochs_to_show), horizontal_spacing=0.05,
                        subplot_titles=[("Random start" if e == 0 else f"After {e} epoch{'s' if e != 1 else ''}") +
                                        f": {hist[e][2]} mistake{'s' if hist[e][2] != 1 else ''}" for e in epochs_to_show])
    xs = np.linspace(-4, 4, 50)
    for i, e in enumerate(epochs_to_show, start=1):
        w, b, _ = hist[e]
        for c in (0, 1):
            fig.add_trace(go.Scatter(x=X[y == c, 0], y=X[y == c, 1], mode='markers', showlegend=False,
                                     marker=dict(color=CLASS_COLORS[c], size=9, line=dict(width=1, color='white'))), row=1, col=i)
        if abs(w[1]) > 1e-9:
            fig.add_trace(go.Scatter(x=xs, y=-(w[0] * xs + b) / w[1], line=dict(color='black', width=3), showlegend=False), row=1, col=i)
        fig.update_xaxes(range=[-4, 4], title_text="x₁", row=1, col=i)
        fig.update_yaxes(range=[-4, 4], row=1, col=i)
    fig.update_yaxes(title_text="x₂", row=1, col=1)
    return _style(fig, title=_title("The perceptron learns its weights from mistakes",
                                    "Each misclassified point nudges the line towards classifying it correctly"))


# ==========================================
# XOR
# ==========================================
XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])


def plot_xor(steep=20.0):
    """XOR: no single line works in input space, but two hidden units (OR and AND) make it linearly separable."""
    h1 = lambda X: sigmoid(steep * (X[:, 0] + X[:, 1] - 0.5))   # OR
    h2 = lambda X: sigmoid(steep * (X[:, 0] + X[:, 1] - 1.5))   # AND
    out = lambda X: sigmoid(steep * (h1(X) - h2(X) - 0.5))      # OR and not AND
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=["Input space: no line separates the classes",
                                        "Hidden space: (h₁, h₂) = (OR, AND)", "The network's boundary in input space"])
    g = np.linspace(-0.5, 1.5, 200)
    gx, gy = np.meshgrid(g, g)
    G = np.c_[gx.ravel(), gy.ravel()]
    fig.add_trace(go.Contour(x=g, y=g, z=out(G).reshape(gx.shape), colorscale=REGION_SCALE, showscale=False,
                             contours=dict(start=0.5, end=0.5, size=1, coloring='fill'), line=dict(width=2, color='black'),
                             hoverinfo='skip', showlegend=False), row=1, col=3)
    H = np.c_[h1(XOR_X), h2(XOR_X)]
    for col, P in [(1, XOR_X), (2, H), (3, XOR_X)]:
        for c in (0, 1):
            fig.add_trace(go.Scatter(x=P[XOR_Y == c, 0], y=P[XOR_Y == c, 1], mode='markers',
                                     marker=dict(color=CLASS_COLORS[c], size=20, line=dict(width=2, color='white')),
                                     name=f"XOR = {c}", showlegend=col == 1), row=1, col=col)
    fig.add_trace(go.Scatter(x=[-0.2, 1.2], y=[-0.7, 0.7], line=dict(color='black', width=3, dash='dash'),
                             showlegend=False), row=1, col=2)
    fig.add_annotation(x=0.98, y=0.08, text="(0,1) and (1,0)<br>both land here", showarrow=False, font=dict(size=13), row=1, col=2)
    for col in (1, 2, 3):
        fig.update_xaxes(range=[-0.5, 1.5], row=1, col=col)
        fig.update_yaxes(range=[-0.5, 1.5], scaleanchor=f"x{'' if col == 1 else col}", row=1, col=col)
    fig.update_xaxes(title_text="x₁", row=1, col=1); fig.update_yaxes(title_text="x₂", row=1, col=1)
    fig.update_xaxes(title_text="h₁ = OR(x₁, x₂)", row=1, col=2); fig.update_yaxes(title_text="h₂ = AND(x₁, x₂)", row=1, col=2)
    fig.update_xaxes(title_text="x₁", row=1, col=3)
    return _style(fig, title=_title("XOR: why one layer is not enough, and how a hidden layer fixes it",
                                    "The hidden layer re-represents the inputs so that a single line can finish the job"),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


# ==========================================
# NETWORK DIAGRAMS
# ==========================================
def plot_network_diagram(layers=(3, 5, 5, 2), labels=None, max_nodes=8, title="A fully connected feed-forward network"):
    """Draw a fully connected network. Layers with more than max_nodes units are drawn truncated with a ⋮."""
    labels = labels or (["Input"] + [f"Hidden {i}" for i in range(1, len(layers) - 1)] + ["Output"])
    fig = go.Figure()
    pos = []
    for li, n in enumerate(layers):
        shown = min(n, max_nodes)
        ys = np.linspace(1, -1, shown) * (shown - 1) / (max_nodes - 1) if shown > 1 else np.array([0.0])
        pos.append((li, ys, n > max_nodes))
    ex, ey = [], []
    for (l1, y1, _), (l2, y2, _) in zip(pos[:-1], pos[1:]):
        for a in y1:
            for b in y2:
                ex += [l1, l2, None]; ey += [a, b, None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode='lines', line=dict(color='rgba(100,116,139,0.35)', width=1), hoverinfo='skip', showlegend=False))
    colors = [PALETTE[1]] + [PALETTE[0]] * (len(layers) - 2) + [PALETTE[3]]
    for (li, ys, trunc), n, col, lab in zip(pos, layers, colors, labels):
        fig.add_trace(go.Scatter(x=[li] * len(ys), y=ys, mode='markers', hoverinfo='skip', showlegend=False,
                                 marker=dict(size=26, color=col, line=dict(width=2, color='white'))))
        if trunc:
            fig.add_annotation(x=li, y=0, text="<b>⋮</b>", showarrow=False, font=dict(size=28), bgcolor='white')
        fig.add_annotation(x=li, y=-1.28, text=f"<b>{lab}</b><br>{n:,} units", showarrow=False, font=dict(size=15))
    fig.update_xaxes(visible=False, range=[-0.4, len(layers) - 0.6])
    fig.update_yaxes(visible=False, range=[-1.5, 1.15])
    return _style(fig, title=_title(title), margin=dict(t=70, b=20, l=20, r=20))


def count_parameters(layers):
    """Weights plus biases of a fully connected network."""
    return int(sum(a * b + b for a, b in zip(layers[:-1], layers[1:])))


# ==========================================
# A SMALL MULTILAYER PERCEPTRON IN NUMPY
# ==========================================
class MLP:
    """Fully connected network trained with (mini-batch) gradient descent and backpropagation.
    output: 'sigmoid' (binary, cross-entropy loss), 'softmax' (multi-class, cross-entropy) or 'linear' (regression, MSE)."""

    def __init__(self, sizes, activation="relu", output="sigmoid", seed=0, init_scale=None):
        rng = np.random.RandomState(seed)
        self.sizes, self.activation, self.output = list(sizes), activation, output
        gain = init_scale or (np.sqrt(2.0) if activation == "relu" else 1.0)
        self.W = [rng.randn(a, b) * gain / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    # ----- forward -----
    def _out(self, z):
        if self.output == "sigmoid":
            return sigmoid(z)
        if self.output == "softmax":
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        return z

    def forward(self, X):
        g = ACTIVATIONS[self.activation][0]
        A, Z = [X], []
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = A[-1] @ W + b
            Z.append(z)
            A.append(self._out(z) if l == len(self.W) - 1 else g(z))
        return A, Z

    def predict(self, X):
        return self.forward(X)[0][-1]

    def _target(self, y):
        if self.output == "softmax":
            return np.eye(self.sizes[-1])[y]
        return y.reshape(-1, 1).astype(float)

    def loss(self, X, y):
        P, T = self.predict(X), self._target(y)
        if self.output == "linear":
            return float(np.mean((P - T) ** 2))
        P = np.clip(P, 1e-12, 1 - 1e-12)
        if self.output == "sigmoid":
            return float(-np.mean(T * np.log(P) + (1 - T) * np.log(1 - P)))
        return float(-np.mean(np.sum(T * np.log(P), axis=1)))

    def accuracy(self, X, y):
        P = self.predict(X)
        pred = P.argmax(axis=1) if self.output == "softmax" else (P[:, 0] >= 0.5).astype(int)
        return float(np.mean(pred == y))

    # ----- backward -----
    def gradients(self, X, y):
        """Backpropagation. Returns lists dW, db with the same shapes as W, b."""
        dg = ACTIVATIONS[self.activation][1]
        A, Z = self.forward(X)
        n = len(X)
        delta = (A[-1] - self._target(y)) / n          # output error (sigmoid+CE, softmax+CE; MSE up to a factor 2)
        if self.output == "linear":
            delta = 2 * delta
        dW, db = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            dW[l] = A[l].T @ delta
            db[l] = delta.sum(axis=0)
            if l > 0:
                delta = (delta @ self.W[l].T) * dg(Z[l - 1])
        return dW, db

    def fit(self, X, y, epochs=100, lr=0.1, batch_size=None, momentum=0.0, X_val=None, y_val=None, seed=0):
        rng = np.random.RandomState(seed)
        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        hist = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
        n = len(X)
        bs = batch_size or n
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, bs):
                bi = idx[s:s + bs]
                dW, db = self.gradients(X[bi], y[bi])
                for l in range(len(self.W)):
                    vW[l] = momentum * vW[l] - lr * dW[l]
                    vb[l] = momentum * vb[l] - lr * db[l]
                    self.W[l] += vW[l]
                    self.b[l] += vb[l]
            hist["loss"].append(self.loss(X, y))
            if self.output != "linear":
                hist["acc"].append(self.accuracy(X, y))
            if X_val is not None:
                hist["val_loss"].append(self.loss(X_val, y_val))
                if self.output != "linear":
                    hist["val_acc"].append(self.accuracy(X_val, y_val))
        return hist


def _boundary_trace(model, X, pad=0.6, grid=160):
    x0 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, grid)
    x1 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, grid)
    gx, gy = np.meshgrid(x0, x1)
    P = model.predict(np.c_[gx.ravel(), gy.ravel()])[:, 0].reshape(gx.shape)
    return go.Contour(x=x0, y=x1, z=P, colorscale=REGION_SCALE, showscale=False, zmin=0, zmax=1,
                      contours=dict(start=0.5, end=0.5, size=1, coloring='fill'), line=dict(width=2, color='black'),
                      hoverinfo='skip', showlegend=False)


def plot_hidden_units_capacity(hidden=(0, 2, 4, 32), dataset="circles", seed=0):
    """Decision boundaries of networks with more and more hidden units on a non-linear problem."""
    if dataset == "circles":
        X, y = make_circles(n_samples=300, noise=0.1, factor=0.45, random_state=seed)
    else:
        X, y = make_moons(n_samples=300, noise=0.2, random_state=seed)
    titles = []
    models = []
    for h in hidden:
        sizes = [2, 1] if h == 0 else [2, h, 1]
        m = MLP(sizes, activation="tanh", output="sigmoid", seed=seed)
        m.fit(X, y, epochs=1500, lr=0.5)
        models.append(m)
        titles.append(("No hidden layer" if h == 0 else f"{h} hidden units") + f": {m.accuracy(X, y):.0%}")
    fig = make_subplots(rows=1, cols=len(hidden), subplot_titles=titles, horizontal_spacing=0.04)
    for i, m in enumerate(models, start=1):
        fig.add_trace(_boundary_trace(m, X), row=1, col=i)
        for c in (0, 1):
            fig.add_trace(go.Scatter(x=X[y == c, 0], y=X[y == c, 1], mode='markers', showlegend=False,
                                     marker=dict(color=CLASS_COLORS[c], size=6, line=dict(width=0.5, color='white'))), row=1, col=i)
        fig.update_xaxes(showticklabels=False, row=1, col=i)
        fig.update_yaxes(showticklabels=False, row=1, col=i)
    return _style(fig, title=_title("More hidden units, more flexible boundaries",
                                    "One hidden layer of tanh units, trained with gradient descent and backpropagation. Titles give training accuracy."))


def plot_trained_mlp(dataset="circles", hidden=(8,), activation="tanh", lr=0.5, epochs=500, batch_size=None, noise=0.15, seed=0):
    """Train an MLP on a 2-D toy dataset; return a figure with the decision boundary and the loss curves."""
    if dataset == "circles":
        X, y = make_circles(n_samples=400, noise=noise, factor=0.45, random_state=seed)
    elif dataset == "moons":
        X, y = make_moons(n_samples=400, noise=noise, random_state=seed)
    else:
        X = np.random.RandomState(seed).uniform(-1, 1, (400, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
        X = X + np.random.RandomState(seed + 1).normal(0, noise, X.shape)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed)
    sizes = [2, *[h for h in hidden if h > 0], 1]
    m = MLP(sizes, activation=activation, output="sigmoid", seed=seed)
    h = m.fit(Xtr, ytr, epochs=epochs, lr=lr, batch_size=batch_size, X_val=Xte, y_val=yte, seed=seed)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.1,
                        subplot_titles=[f"Decision boundary: train {m.accuracy(Xtr, ytr):.0%}, test {m.accuracy(Xte, yte):.0%}",
                                        "Cross-entropy loss during training"])
    fig.add_trace(_boundary_trace(m, X), row=1, col=1)
    for c in (0, 1):
        fig.add_trace(go.Scatter(x=Xtr[ytr == c, 0], y=Xtr[ytr == c, 1], mode='markers', showlegend=False,
                                 marker=dict(color=CLASS_COLORS[c], size=6, line=dict(width=0.5, color='white'))), row=1, col=1)
        fig.add_trace(go.Scatter(x=Xte[yte == c, 0], y=Xte[yte == c, 1], mode='markers', showlegend=False,
                                 marker=dict(color=CLASS_COLORS[c], size=8, symbol='x')), row=1, col=1)
    ep = np.arange(1, epochs + 1)
    fig.add_trace(go.Scatter(x=ep, y=h["loss"], name="training", line=dict(color=PALETTE[0], width=3)), row=1, col=2)
    fig.add_trace(go.Scatter(x=ep, y=h["val_loss"], name="test", line=dict(color=PALETTE[3], width=3)), row=1, col=2)
    fig.update_xaxes(title_text="epoch", row=1, col=2)
    fig.update_yaxes(type='log', row=1, col=2)
    return _style(fig, title=_title(f"Network {'–'.join(map(str, sizes))} ({count_parameters(sizes)} parameters), {activation}, learning rate {lr}",
                                    "Dots: training points. Crosses: test points."),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_universal_approximation(n_units=(3, 10, 50), seed=0):
    """A sum of shifted, scaled ReLU units approximating a smooth curve."""
    rng = np.random.RandomState(seed)
    x = np.linspace(0, 1, 400)
    target = np.sin(2 * np.pi * x) + 0.5 * np.sin(6 * np.pi * x) * x
    fig = make_subplots(rows=1, cols=len(n_units), horizontal_spacing=0.05,
                        subplot_titles=[f"{n} hidden ReLU units" for n in n_units])
    for i, n in enumerate(n_units, start=1):
        knots = np.sort(rng.uniform(0, 1, n)) if n > 3 else np.array([0.25, 0.5, 0.75])
        H = np.maximum(0, x[:, None] - knots[None, :])
        H = np.c_[np.ones_like(x), x, H]
        coef, *_ = np.linalg.lstsq(H, target, rcond=None)
        fit = H @ coef
        if n <= 10:
            for j in range(2, H.shape[1]):
                fig.add_trace(go.Scatter(x=x, y=H[:, j] * coef[j], line=dict(color='rgba(139,92,246,0.45)', width=1.5),
                                         showlegend=False, hoverinfo='skip'), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=target, line=dict(color='gray', width=3, dash='dash'), name="target function",
                                 showlegend=i == 1), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=fit, line=dict(color=PALETTE[0], width=3), name="network output (sum of units)",
                                 showlegend=i == 1), row=1, col=i)
        fig.update_yaxes(range=[-2, 2], row=1, col=i)
        fig.update_xaxes(title_text="x", row=1, col=i)
    return _style(fig, title=_title("Every hidden unit adds one 'bend'; enough bends approximate any curve",
                                    "Thin purple lines: individual units (each a scaled ReLU). Blue: their weighted sum."),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


# ==========================================
# GRADIENT DESCENT
# ==========================================
def _gd_1d(f, df, x0, lr, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - lr * df(xs[-1]))
        if abs(xs[-1]) > 1e3:
            break
    return np.array(xs)


def plot_gradient_descent_1d():
    """Left: different starting points reach different minima. Right: the effect of the learning rate."""
    f = lambda x: x ** 4 - 3 * x ** 2 + x
    df = lambda x: 4 * x ** 3 - 6 * x + 1
    g = lambda x: x ** 2
    dg = lambda x: 2 * x
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["Where you start decides which valley you end in (η = 0.02)",
                                        "The learning rate η decides how you get there (cost = w²)"])
    x = np.linspace(-2.1, 2.1, 400)
    fig.add_trace(go.Scatter(x=x, y=f(x), line=dict(color='gray', width=3), showlegend=False), row=1, col=1)
    for x0, col in [(-2.0, PALETTE[0]), (1.9, PALETTE[3])]:
        xs = _gd_1d(f, df, x0, 0.02, 40)
        fig.add_trace(go.Scatter(x=xs, y=f(xs), mode='lines+markers', line=dict(color=col, width=2), marker=dict(size=7),
                                 name=f"start at w = {x0}: ends at {xs[-1]:.2f}", legendgroup='a'), row=1, col=1)
    x = np.linspace(-1.6, 1.6, 300)
    fig.add_trace(go.Scatter(x=x, y=g(x), line=dict(color='gray', width=3), showlegend=False), row=1, col=2)
    for lr, col in [(0.05, PALETTE[2]), (0.3, PALETTE[1]), (0.9, PALETTE[5]), (1.05, PALETTE[3])]:
        xs = _gd_1d(g, dg, 1.4, lr, 12 if lr < 1 else 5)
        lbl = {0.05: "too small: slow", 0.3: "about right", 0.9: "large: zig-zags", 1.05: "too large: diverges"}[lr]
        fig.add_trace(go.Scatter(x=xs, y=g(xs), mode='lines+markers', line=dict(color=col, width=2), marker=dict(size=7),
                                 name=f"η = {lr}: {lbl}", legendgroup='b'), row=1, col=2)
    fig.update_xaxes(title_text="weight w", row=1, col=1)
    fig.update_xaxes(title_text="weight w", range=[-1.7, 1.7], row=1, col=2)
    fig.update_yaxes(title_text="cost C(w)", row=1, col=1)
    fig.update_yaxes(range=[-0.1, 2.6], row=1, col=2)
    return _style(fig, title=_title("Gradient descent in one dimension: w ← w − η · dC/dw"),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


def plot_gradient_descent_2d(steps=30):
    """A long, narrow valley: plain gradient descent zig-zags, momentum glides along the valley floor."""
    a, b = 1.0, 12.0
    grad = lambda p: np.array([a * p[0], b * p[1]])
    def run(lr, mom):
        p, v, path = np.array([-4.5, 1.6]), np.zeros(2), []
        for _ in range(steps + 1):
            path.append(p.copy())
            v = mom * v - lr * grad(p)
            p = p + v
        return np.array(path)
    x = np.linspace(-5, 1.5, 200); yv = np.linspace(-2, 2, 200)
    gx, gy = np.meshgrid(x, yv)
    fig = go.Figure(go.Contour(x=x, y=yv, z=0.5 * (a * gx ** 2 + b * gy ** 2), colorscale='Greys', showscale=False,
                               contours=dict(coloring='lines'), line=dict(width=1), ncontours=25, hoverinfo='skip'))
    for lr, mom, col, name in [(0.02, 0.0, PALETTE[2], "small η: crawls"), (0.155, 0.0, PALETTE[3], "large η: zig-zags across the valley"),
                               (0.02, 0.85, PALETTE[1], "small η + momentum: builds up speed along the valley")]:
        P = run(lr, mom)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', line=dict(color=col, width=2.5),
                                 marker=dict(size=6), name=f"{name} (η = {lr}{', β = ' + str(mom) if mom else ''})"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', marker=dict(symbol='star', size=18, color='black'), name="minimum"))
    return _style(fig, title=_title(f"Two weights, {steps} steps each, on a long narrow valley",
                                    "Contours are lines of equal cost; the gradient always points straight uphill, across the contours"),
                  xaxis=dict(title="weight w₁", range=[-5, 1.5]), yaxis=dict(title="weight w₂", range=[-2, 2]),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def plot_batch_size_comparison(epochs=40, seed=0):
    """Training loss per epoch for full-batch, mini-batch and stochastic gradient descent on the same network."""
    X, y = make_moons(n_samples=512, noise=0.2, random_state=seed)
    fig = go.Figure()
    for bs, lr, col, name in [(None, 0.5, PALETTE[0], "Full batch (512 per step: 1 step per epoch)"),
                              (32, 0.5, PALETTE[1], "Mini-batch (32 per step: 16 steps per epoch)"),
                              (1, 0.05, PALETTE[3], "Stochastic (1 per step: 512 steps per epoch)")]:
        m = MLP([2, 16, 16, 1], activation="relu", output="sigmoid", seed=seed)
        h = m.fit(X, y, epochs=epochs, lr=lr, batch_size=bs, seed=seed)
        fig.add_trace(go.Scatter(x=np.arange(1, epochs + 1), y=h["loss"], mode='lines+markers', name=name,
                                 line=dict(color=col, width=3), marker=dict(size=5)))
    return _style(fig, title=_title("How many examples per step? Same network, same number of passes over the data",
                                    "Network 2–16–16–1 on 512 'moons' points; cross-entropy loss on the training set after each epoch"),
                  xaxis_title="Epoch (one pass over all training data)", yaxis=dict(title="Training loss", type='log'),
                  legend=dict(x=0.45, y=0.98, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# BACKPROPAGATION
# ==========================================
def tiny_network_example(x=(1.0, 0.5), target=1.0):
    """A 2-2-1 sigmoid network with fixed weights: forward values, and the gradient of the squared error for every weight."""
    x = np.array(x)
    W1 = np.array([[0.5, -0.4], [0.3, 0.8]])    # W1[i, j]: input i -> hidden j
    b1 = np.array([0.1, -0.1])
    W2 = np.array([0.7, -0.6])
    b2 = 0.2
    z1 = x @ W1 + b1; h = sigmoid(z1)
    z2 = h @ W2 + b2; yhat = sigmoid(z2)
    C = 0.5 * (yhat - target) ** 2
    d2 = (yhat - target) * yhat * (1 - yhat)          # dC/dz2
    dW2 = d2 * h; db2 = d2
    d1 = d2 * W2 * h * (1 - h)                        # dC/dz1
    dW1 = np.outer(x, d1); db1 = d1
    return dict(x=x, W1=W1, b1=b1, W2=W2, b2=b2, z1=z1, h=h, z2=z2, yhat=yhat, C=C, target=target,
                d2=d2, dW2=dW2, db2=db2, d1=d1, dW1=dW1, db1=db1)


def plot_backprop_example():
    """Forward pass (values on the nodes) and backward pass (gradients on the edges) of a 2-2-1 network."""
    r = tiny_network_example()
    P = {"x1": (0, 0.6), "x2": (0, -0.6), "h1": (1, 0.6), "h2": (1, -0.6), "y": (2, 0)}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.06,
                        subplot_titles=["Forward pass: compute every activation, then the cost",
                                        "Backward pass: send the error back, get ∂C/∂w for every weight"])
    edges = [("x1", "h1", r["W1"][0, 0], r["dW1"][0, 0]), ("x1", "h2", r["W1"][0, 1], r["dW1"][0, 1]),
             ("x2", "h1", r["W1"][1, 0], r["dW1"][1, 0]), ("x2", "h2", r["W1"][1, 1], r["dW1"][1, 1]),
             ("h1", "y", r["W2"][0], r["dW2"][0]), ("h2", "y", r["W2"][1], r["dW2"][1])]
    node_fwd = {"x1": f"x₁ = {r['x'][0]:.2f}", "x2": f"x₂ = {r['x'][1]:.2f}", "h1": f"h₁ = {r['h'][0]:.3f}",
                "h2": f"h₂ = {r['h'][1]:.3f}", "y": f"ŷ = {r['yhat']:.3f}"}
    node_bwd = {"x1": "x₁", "x2": "x₂", "h1": f"δ₁ = {r['d1'][0]:+.4f}", "h2": f"δ₂ = {r['d1'][1]:+.4f}",
                "y": f"δ = {r['d2']:+.4f}"}
    # label positions: (fraction along edge, vertical offset)
    lab_pos = {("x1", "h1"): (0.5, 0.09), ("x2", "h2"): (0.5, -0.09), ("x1", "h2"): (0.2, -0.02),
               ("x2", "h1"): (0.2, 0.02), ("h1", "y"): (0.5, 0.12), ("h2", "y"): (0.5, -0.12)}
    node_lab = {"x1": (-0.3, 0.6, 'right'), "x2": (-0.3, -0.6, 'right'), "h1": (1, 0.88, 'center'),
                "h2": (1, -0.88, 'center'), "y": (2, -0.28, 'center')}
    for col, nodes in [(1, node_fwd), (2, node_bwd)]:
        for a, b, w, dw in edges:
            (xa, ya), (xb, yb) = P[a], P[b]
            fig.add_trace(go.Scatter(x=[xa, xb], y=[ya, yb], mode='lines', hoverinfo='skip', showlegend=False,
                                     line=dict(color='#94A3B8' if col == 1 else PALETTE[3], width=2)), row=1, col=col)
            t, off = lab_pos[(a, b)]
            txt = f"w = {w:+.1f}" if col == 1 else f"{dw:+.4f}"
            fig.add_annotation(x=xa + t * (xb - xa) + (0.12 if t < 0.3 else 0), y=ya + t * (yb - ya) + off, text=txt,
                               showarrow=False, font=dict(size=13, color='#334155' if col == 1 else '#B91C1C'),
                               bgcolor='rgba(255,255,255,0.9)', row=1, col=col)
        for k, (xx, yy) in P.items():
            fig.add_trace(go.Scatter(x=[xx], y=[yy], mode='markers', hoverinfo='skip', showlegend=False,
                                     marker=dict(size=42, color=PALETTE[1] if k.startswith("x") else (PALETTE[0] if k.startswith("h") else PALETTE[3]),
                                                 line=dict(width=2, color='white'))), row=1, col=col)
            lx, ly, anchor = node_lab[k]
            fig.add_annotation(x=lx if k.startswith("x") else xx, y=ly, text=f"<b>{nodes[k]}</b>", showarrow=False,
                               xanchor=anchor, font=dict(size=14), row=1, col=col)
        fig.update_xaxes(visible=False, range=[-1.0, 2.5], row=1, col=col)
        fig.update_yaxes(visible=False, range=[-1.05, 1.05], row=1, col=col)
    fig.add_annotation(x=2.0, y=0.62, text=f"target t = {r['target']:.0f}<br>C = ½(ŷ − t)² = {r['C']:.4f}", showarrow=False,
                       font=dict(size=14), row=1, col=1)
    fig.add_annotation(x=2.0, y=0.62, text="δ = (ŷ − t)·ŷ(1 − ŷ)<br>red numbers: ∂C/∂w", showarrow=False, font=dict(size=14), row=1, col=2)
    return _style(fig, title=_title("Backpropagation on a 2–2–1 network with sigmoid units",
                                    "Every gradient is (error arriving at a unit) × (activation feeding the weight)"),
                  margin=dict(t=110, b=20))


def gradient_check(seed=0):
    """Compare backpropagation gradients with finite differences on a small random network."""
    X, y = make_moons(n_samples=50, noise=0.2, random_state=seed)
    m = MLP([2, 5, 3, 1], activation="tanh", output="sigmoid", seed=seed)
    dW, _ = m.gradients(X, y)
    rows, eps = [], 1e-5
    for l, (i, j) in [(0, (0, 0)), (0, (1, 3)), (1, (2, 1)), (2, (0, 0)), (2, (2, 0))]:
        old = m.W[l][i, j]
        m.W[l][i, j] = old + eps; cp = m.loss(X, y)
        m.W[l][i, j] = old - eps; cm = m.loss(X, y)
        m.W[l][i, j] = old
        rows.append((f"layer {l + 1}, w[{i},{j}]", dW[l][i, j], (cp - cm) / (2 * eps)))
    return rows


def plot_gradient_check(seed=0):
    rows = gradient_check(seed)
    fig = go.Figure(go.Table(
        header=dict(values=["<b>Weight</b>", "<b>Backpropagation</b>", "<b>Nudge-and-measure</b><br>(C(w+ε) − C(w−ε)) / 2ε"],
                    fill_color='#EEF2FF', font=dict(size=16), height=44),
        cells=dict(values=[[r[0] for r in rows], [f"{r[1]:+.8f}" for r in rows], [f"{r[2]:+.8f}" for r in rows]],
                   font=dict(size=16), height=36, fill_color='white')))
    return _style(fig, title=_title("Backpropagation gives the same gradients as nudging each weight, in one pass",
                                    "A 2–5–3–1 network on 50 points. Nudging needs two extra passes per weight; backprop gets all of them at once."),
                  margin=dict(t=90, b=10))


def plot_vanishing_gradients(depth=10, width=32, seed=0):
    """Size of the gradient reaching each layer of a deep network at initialisation: sigmoid vs ReLU."""
    rng = np.random.RandomState(seed)
    X = rng.randn(256, width)
    y = rng.randint(0, 2, 256)
    fig = go.Figure()
    for act, col in [("sigmoid", PALETTE[3]), ("tanh", PALETTE[2]), ("relu", PALETTE[1])]:
        m = MLP([width] * depth + [1], activation=act, output="sigmoid", seed=seed)
        dW, _ = m.gradients(X, y)
        norms = [np.linalg.norm(d) for d in dW]
        fig.add_trace(go.Scatter(x=np.arange(1, depth + 1), y=norms, mode='lines+markers', name=act,
                                 line=dict(color=col, width=3), marker=dict(size=9)))
    return _style(fig, title=_title(f"Vanishing gradients in a {depth}-layer network at initialisation",
                                    "Each sigmoid layer multiplies the backward signal by at most 0.25; early layers barely learn"),
                  xaxis=dict(title="Layer (1 = closest to the input)", dtick=1),
                  yaxis=dict(title="Size of the gradient for that layer's weights", type='log', exponentformat='power'),
                  legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# HANDWRITTEN DIGITS
# ==========================================
def digits_split(seed=0, n_train=None):
    d = load_digits()
    X = d.data / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, d.target, test_size=0.3, stratify=d.target, random_state=seed)
    if n_train:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
    return Xtr, Xte, ytr, yte


def plot_digit_inputs(n=8, seed=0):
    """A few 8x8 digits, and how one of them becomes a vector of 64 input activations."""
    d = load_digits()
    idx = np.random.RandomState(seed).choice(len(d.target), n, replace=False)
    fig = make_subplots(rows=2, cols=n, specs=[[{}] * n, [{"colspan": n}] + [None] * (n - 1)],
                        row_heights=[0.6, 0.4], vertical_spacing=0.12,
                        subplot_titles=[f"label {d.target[i]}" for i in idx] + ["The first image as 64 input activations (pixel brightness, 0 to 1)"])
    for k, i in enumerate(idx, start=1):
        fig.add_trace(go.Heatmap(z=d.images[i][::-1], colorscale='Greys', showscale=False, hoverinfo='skip'), row=1, col=k)
        fig.update_xaxes(visible=False, row=1, col=k)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k if k > 1 else ''}", row=1, col=k)
    fig.add_trace(go.Heatmap(z=[d.data[idx[0]] / 16], colorscale='Greys', showscale=False, xgap=1), row=2, col=1)
    fig.update_yaxes(visible=False, row=2, col=1)
    fig.update_xaxes(title_text="input unit 1 … 64", row=2, col=1)
    return _style(fig, title=_title("Handwritten digits: 8 × 8 pixels = 64 inputs, 10 classes",
                                    "scikit-learn's digits dataset (1,797 images), a small cousin of MNIST (28 × 28 = 784 inputs)"))


def train_digits_network(hidden=(16, 16), epochs=60, lr=0.5, batch_size=32, n_train=None, seed=0):
    Xtr, Xte, ytr, yte = digits_split(seed, n_train)
    m = MLP([64, *hidden, 10], activation="relu", output="softmax", seed=seed)
    h = m.fit(Xtr, ytr, epochs=epochs, lr=lr, batch_size=batch_size, X_val=Xte, y_val=yte, seed=seed)
    return m, h, (Xtr, Xte, ytr, yte)


def plot_digits_training(hidden=(16, 16), epochs=60, seed=0):
    """Loss and accuracy curves of a 64-16-16-10 network trained with mini-batch gradient descent."""
    m, h, _ = train_digits_network(hidden, epochs=epochs, seed=seed)
    ep = np.arange(1, epochs + 1)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Cross-entropy loss", "Accuracy"], horizontal_spacing=0.09)
    for key, name, col in [("loss", "training", PALETTE[0]), ("val_loss", "test", PALETTE[3])]:
        fig.add_trace(go.Scatter(x=ep, y=h[key], name=name, line=dict(color=col, width=3)), row=1, col=1)
    for key, name, col in [("acc", "training", PALETTE[0]), ("val_acc", "test", PALETTE[3])]:
        fig.add_trace(go.Scatter(x=ep, y=h[key], showlegend=False, line=dict(color=col, width=3)), row=1, col=2)
    fig.update_xaxes(title_text="Epoch", row=1, col=1); fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(type='log', row=1, col=1)
    fig.update_yaxes(tickformat='.0%', row=1, col=2)
    sizes = [64, *hidden, 10]
    return _style(fig, title=_title(f"Training a {'–'.join(map(str, sizes))} network on digits ({count_parameters(sizes):,} weights and biases)",
                                    f"Mini-batches of 32, learning rate 0.5. Final test accuracy {h['val_acc'][-1]:.1%}."),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_overfitting_network(n_train=200, epochs=400, seed=0):
    """A large network on few training images: training loss keeps falling, test loss turns around."""
    m, h, (Xtr, Xte, ytr, yte) = train_digits_network((128, 128), epochs=epochs, lr=0.1, batch_size=32, n_train=n_train, seed=seed)
    ep = np.arange(1, epochs + 1)
    best = int(np.argmin(h["val_loss"]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ep, y=h["loss"], name="training loss", line=dict(color=PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=ep, y=h["val_loss"], name="test loss", line=dict(color=PALETTE[3], width=3)))
    fig.add_vline(x=best + 1, line_dash='dash', line_color='gray',
                  annotation_text=f"lowest test loss (epoch {best + 1}): stop here", annotation_position='top right')
    sizes = [64, 128, 128, 10]
    return _style(fig, title=_title(f"{count_parameters(sizes):,} parameters, {n_train} training images",
                                    f"Training loss falls towards zero; test loss bottoms out at epoch {best + 1} and then creeps back up"),
                  xaxis_title="Epoch", yaxis=dict(title="Cross-entropy loss", type='log'),
                  legend=dict(x=0.7, y=0.98, bgcolor='rgba(255,255,255,0.85)'))


def plot_first_layer_weights(n_show=16, seed=0):
    """What do hidden units look for? The incoming weights of first-layer units, drawn as 8x8 images."""
    m, h, _ = train_digits_network((n_show, 16), epochs=60, seed=seed)
    W = m.W[0]
    cols = 8
    rows = int(np.ceil(n_show / cols))
    fig = make_subplots(rows=rows, cols=cols, horizontal_spacing=0.01, vertical_spacing=0.04)
    lim = np.abs(W).max()
    for k in range(n_show):
        r, c = k // cols + 1, k % cols + 1
        fig.add_trace(go.Heatmap(z=W[:, k].reshape(8, 8)[::-1], colorscale='RdBu', zmid=0, zmin=-lim, zmax=lim,
                                 showscale=False, hoverinfo='skip'), row=r, col=c)
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k + 1 if k else ''}", row=r, col=c)
    return _style(fig, title=_title("What the first hidden layer looks for",
                                    "Each square is one hidden unit's 64 incoming weights. Blue: brightness here excites the unit. Red: it inhibits it."))
