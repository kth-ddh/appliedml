import numpy as np
import plotly.graph_objects as go
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def generate_bias_variance_data(n_samples=100, noise=0.2):
    """Generates sine wave data with noise."""
    X = np.linspace(0, 2 * np.pi, n_samples).reshape(-1, 1)
    y = np.sin(X).flatten() + np.random.normal(0, noise, n_samples)
    return X, y

def compute_bias_variance_errors(X_train, y_train, X_test, y_test, max_degree=10):
    """Computes MSE for training and testing sets across different polynomial degrees."""
    degrees = range(1, max_degree + 1)
    train_errors = []
    test_errors = []

    for degree in degrees:
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X_train, y_train)
        
        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)
        
        train_errors.append(mean_squared_error(y_train, train_preds))
        test_errors.append(mean_squared_error(y_test, test_preds))
        
    return list(degrees), train_errors, test_errors

def plot_bias_variance_tradeoff(degrees, train_errors, test_errors):
    """Returns a Plotly figure showing the error curves."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=degrees, y=train_errors, mode='lines+markers',
                             name='Training Error', line=dict(color='blue')))
    
    fig.add_trace(go.Scatter(x=degrees, y=test_errors, mode='lines+markers',
                             name='Testing Error', line=dict(color='red')))
    
    fig.update_layout(
        title="Bias-Variance Tradeoff",
        xaxis_title="Polynomial Degree (Complexity)",
        yaxis_title="Mean Squared Error (MSE)",
        legend_title="Error Type"
    )
    
    return fig


# =====================================================================
# Bias-variance decomposition by simulation
# ---------------------------------------------------------------------
# We know the true function f(x) here, so we can do what is impossible
# with real data: draw many independent training sets, fit a model to
# each, and measure bias^2, variance and noise directly.
# =====================================================================
from plotly.subplots import make_subplots

COLORS = {
    "error": "#EF4444",
    "bias": "#60A5FA",
    "variance": "#0F766E",
    "noise": "#F59E0B",
    "train": "#4F46E5",
    "test": "#EF4444",
    "fit": "#F97316",
}


def _style(fig, **kwargs):
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB')
    fig.update_yaxes(gridcolor='#E5E7EB')
    return fig


def true_function(x):
    """The 'true' relationship f(x) that generates the data (unknown in practice)."""
    x = np.asarray(x, dtype=float)
    return 0.7 * np.cos(1.5 * np.pi * x)


def sample_dataset(n_samples=20, noise=0.25, seed=None):
    """Draws one training set: x ~ Uniform(0, 1), y = f(x) + Gaussian noise with std `noise`."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n_samples))
    y = true_function(x) + rng.normal(0, noise, n_samples)
    return x.reshape(-1, 1), y


def fit_polynomial(X, y, degree):
    """Fits a polynomial regression of the given degree (degree 0 = predict the mean)."""
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)
    return model


def simulate_realizations(degree, n_datasets=200, n_samples=30, noise=0.25, seed=0, n_grid=200):
    """
    Trains the same model on `n_datasets` independent training sets.
    Returns the evaluation grid and a (n_datasets, n_grid) array of predictions:
    each row is one 'realization' of the fitted model.
    """
    x_grid = np.linspace(0, 1, n_grid)
    preds = np.empty((n_datasets, n_grid))
    for d in range(n_datasets):
        X, y = sample_dataset(n_samples, noise, seed=seed + d)
        preds[d] = fit_polynomial(X, y, degree).predict(x_grid.reshape(-1, 1))
    return x_grid, preds


def decompose_error(x_grid, preds, noise):
    """
    Pointwise decomposition of the expected test error:
        Error(x) = Bias^2(x) + Variance(x) + Noise
    Bias^2(x)   = (average prediction - true value)^2
    Variance(x) = average squared distance of a prediction from the average prediction
    Noise       = sigma^2, the variance of the noise in y
    """
    mean_pred = preds.mean(axis=0)
    bias2 = (mean_pred - true_function(x_grid)) ** 2
    variance = preds.var(axis=0)
    noise2 = np.full_like(x_grid, noise ** 2)
    return {"bias2": bias2, "variance": variance, "noise": noise2,
            "error": bias2 + variance + noise2, "mean_pred": mean_pred}


def decomposition_vs_complexity(degrees=range(0, 11), n_datasets=200, n_samples=30, noise=0.25, seed=0):
    """
    Averages bias^2, variance and noise over x for each polynomial degree.
    Also *measures* the test error directly on fresh noisy test points, to show that
    the measured error matches the sum of the three parts.
    """
    rng = np.random.default_rng(seed + 10_000)
    out = {"degrees": list(degrees), "bias2": [], "variance": [], "noise": [], "error": [], "measured": []}
    for deg in degrees:
        x_grid, preds = simulate_realizations(deg, n_datasets, n_samples, noise, seed)
        parts = decompose_error(x_grid, preds, noise)
        y_test = true_function(x_grid) + rng.normal(0, noise, preds.shape)
        for key in ["bias2", "variance", "noise", "error"]:
            out[key].append(float(parts[key].mean()))
        out["measured"].append(float(np.mean((y_test - preds) ** 2)))
    return out


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------
def plot_fit_with_mse(X_train, y_train, degree, X_test=None, y_test=None, title=None):
    """
    Left: training data, the fitted curve and residual lines (to the test points if given,
    otherwise to the training points). Right: train (and test) MSE as bars.
    """
    model = fit_polynomial(X_train, y_train, degree)
    x_line = np.linspace(0, 1, 300).reshape(-1, 1)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.72, 0.28], horizontal_spacing=0.08,
                        subplot_titles=("", "Mean-Squared Error"))

    show_test = X_test is not None and y_test is not None
    Xr, yr = (X_test, y_test) if show_test else (X_train, y_train)
    pr = model.predict(Xr)
    for i, (xi, yi, pi) in enumerate(zip(Xr.ravel(), yr, pr)):
        fig.add_trace(go.Scatter(x=[xi, xi], y=[yi, pi], mode='lines',
                                 line=dict(color='#374151', width=1.5, dash='dot'),
                                 showlegend=(i == 0), name='Residuals', hoverinfo='skip'), row=1, col=1)

    fig.add_trace(go.Scatter(x=x_line.ravel(), y=model.predict(x_line), mode='lines',
                             name=f'Degree {degree} fit', line=dict(color=COLORS["fit"], width=4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=X_train.ravel(), y=y_train, mode='markers', name='Train data',
                             marker=dict(color=COLORS["train"], size=11, line=dict(width=1.5, color='white'))),
                  row=1, col=1)
    if show_test:
        fig.add_trace(go.Scatter(x=X_test.ravel(), y=y_test, mode='markers', name='Test data',
                                 marker=dict(color=COLORS["test"], size=11, line=dict(width=1.5, color='white'))),
                      row=1, col=1)

    labels = ["Train"]
    values = [mean_squared_error(y_train, model.predict(X_train))]
    colors = [COLORS["train"]]
    if show_test:
        labels.append("Test")
        values.append(mean_squared_error(y_test, model.predict(X_test)))
        colors.append(COLORS["test"])
    fig.add_trace(go.Bar(y=labels, x=values, orientation='h', marker_color=colors, showlegend=False,
                         text=[f"{v:.3f}" for v in values], textposition='auto'), row=1, col=2)

    fig.update_yaxes(range=[-1.6, 1.6], title_text="y", row=1, col=1)
    fig.update_xaxes(range=[-0.02, 1.02], title_text="x", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    fig.update_xaxes(title_text="MSE", row=1, col=2)
    return _style(fig, title=dict(text=title or f"<b>Polynomial fit, degree {degree}</b>", font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))


def plot_realizations_and_decomposition(degree, n_datasets=200, n_samples=30, noise=0.25, seed=0,
                                        n_show=20, title=None):
    """
    Top: `n_show` fitted curves from independent training sets (faint), their average (bold)
    and the true function (dashed). Bottom: the pointwise decomposition
    Error(x) = Bias^2(x) + Variance(x) + Noise.
    """
    x_grid, preds = simulate_realizations(degree, n_datasets, n_samples, noise, seed)
    parts = decompose_error(x_grid, preds, noise)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45],
                        subplot_titles=(f"{n_show} realizations (one per training set)",
                                        "Expected test error at each x"))
    for i in range(min(n_show, n_datasets)):
        fig.add_trace(go.Scatter(x=x_grid, y=preds[i], mode='lines', line=dict(color=COLORS["fit"], width=1.5),
                                 opacity=0.35, showlegend=(i == 0), name='Fitted model (one training set)',
                                 hoverinfo='skip'), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=parts["mean_pred"], mode='lines', name='Average prediction E[f̂(x)]',
                             line=dict(color='#9A3412', width=4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=true_function(x_grid), mode='lines', name='True function f(x)',
                             line=dict(color='#111827', width=3, dash='dash')), row=1, col=1)

    for key, name in [("error", "Error"), ("bias2", "Bias²"), ("variance", "Variance"), ("noise", "Noise")]:
        fig.add_trace(go.Scatter(x=x_grid, y=parts[key], mode='lines', name=name,
                                 line=dict(color=COLORS["bias" if key == "bias2" else key], width=4)), row=2, col=1)

    avg = {k: parts[k].mean() for k in ["bias2", "variance", "noise", "error"]}
    subtitle = (f"Averaged over x: Error {avg['error']:.3f} = Bias² {avg['bias2']:.3f} "
                f"+ Variance {avg['variance']:.3f} + Noise {avg['noise']:.3f}")
    fig.update_yaxes(range=[-1.6, 1.6], title_text="y", row=1, col=1)
    fig.update_yaxes(range=[0, max(0.4, min(1.2, float(np.percentile(parts["error"], 90)) * 1.3))],
                     title_text="squared error", row=2, col=1)
    fig.update_xaxes(title_text="x", row=2, col=1)
    return _style(fig, title=dict(text=f"<b>{title or f'Degree {degree} model'}</b><br>"
                                       f"<span style='font-size:12px;color:gray'>{subtitle}</span>",
                                  font=dict(size=16)),
                  margin=dict(t=110),
                  legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5))


def plot_decomposition_vs_complexity(result, current_degree=None):
    """
    The classic U-curve: Bias^2 falls, Variance rises, Noise stays flat, and their sum
    (the expected test error) is lowest in between. Dots show the directly measured test error.
    """
    d = result["degrees"]
    fig = go.Figure()
    for key, name in [("error", "Error (Bias² + Variance + Noise)"), ("bias2", "Bias²"),
                      ("variance", "Variance"), ("noise", "Noise")]:
        fig.add_trace(go.Scatter(x=d, y=result[key], mode='lines+markers', name=name,
                                 line=dict(color=COLORS["bias" if key == "bias2" else key], width=4),
                                 marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=d, y=result["measured"], mode='markers', name='Measured test error',
                             marker=dict(symbol='x', size=12, color='#111827')))

    best = d[int(np.argmin(result["error"]))]
    fig.add_vline(x=best, line=dict(color='#6B7280', dash='dot'),
                  annotation_text=f"best degree = {best}", annotation_position="top")
    if current_degree is not None:
        fig.add_vline(x=current_degree, line=dict(color='#4F46E5', width=2),
                      annotation_text="your model", annotation_position="bottom right")
    # Very complex models can have enormous variance; cap the axis so the U-shape stays readable
    ymax = max(result["error"][0], 3 * min(result["error"])) * 1.5
    fig.add_annotation(x=d[0], y=ymax * 0.95, text="← underfitting<br>(high bias)", showarrow=False,
                       xanchor='left', font=dict(color=COLORS["bias"], size=13))
    fig.add_annotation(x=d[-1], y=ymax * 0.95, text="overfitting →<br>(high variance)", showarrow=False,
                       xanchor='right', font=dict(color=COLORS["variance"], size=13))
    fig.update_yaxes(range=[0, ymax], title_text="Expected test error (MSE)")
    fig.update_xaxes(title_text="Model complexity (polynomial degree)", dtick=1)
    return _style(fig, title=dict(text="<b>Bias–Variance Tradeoff</b>", font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))


def plot_decomposition_bars(result, degrees_to_show=(1, 4, 9), labels=None):
    """Stacked horizontal bars: how much of each model's test error is bias, variance and noise."""
    labels = labels or [f"Degree {d}" for d in degrees_to_show]
    idx = [result["degrees"].index(d) for d in degrees_to_show]
    fig = go.Figure()
    for key, name in [("bias2", "Bias²"), ("variance", "Variance"), ("noise", "Noise")]:
        vals = [result[key][i] for i in idx]
        fig.add_trace(go.Bar(y=labels, x=vals, name=name, orientation='h',
                             marker_color=COLORS["bias" if key == "bias2" else key],
                             text=[f"{v:.3f}" for v in vals], textposition='inside'))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Expected test error (MSE)")
    return _style(fig, barmode='stack', title=dict(text="<b>Where does the test error come from?</b>",
                                                   font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))


def plot_dartboard(seed=1, n_shots=12):
    """
    The dartboard analogy: the bullseye is the true value, each dart is one model trained
    on a different dataset. Bias = how far the average dart is from the centre;
    variance = how spread out the darts are.
    """
    rng = np.random.default_rng(seed)
    cases = [("Low bias, low variance", 0.0, 0.12), ("Low bias, high variance", 0.0, 0.45),
             ("High bias, low variance", 0.75, 0.12), ("High bias, high variance", 0.75, 0.45)]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[c[0] for c in cases],
                        horizontal_spacing=0.05, vertical_spacing=0.1)
    t = np.linspace(0, 2 * np.pi, 200)
    for k, (name, offset, spread) in enumerate(cases):
        r, c = k // 2 + 1, k % 2 + 1
        for radius, fill in [(1.5, '#F3F4F6'), (1.0, '#E5E7EB'), (0.5, '#D1D5DB'), (0.15, '#EF4444')]:
            fig.add_trace(go.Scatter(x=radius * np.cos(t), y=radius * np.sin(t), mode='lines', fill='toself',
                                     fillcolor=fill, line=dict(color='#9CA3AF', width=1), showlegend=False,
                                     hoverinfo='skip'), row=r, col=c)
        hits = rng.normal(0, spread, (n_shots, 2)) + np.array([offset * 0.7, offset * 0.7])
        fig.add_trace(go.Scatter(x=hits[:, 0], y=hits[:, 1], mode='markers', showlegend=False,
                                 marker=dict(symbol='x', size=11, color='#1E3A8A', line=dict(width=2))),
                      row=r, col=c)
        fig.update_xaxes(range=[-1.6, 1.6], visible=False, row=r, col=c)
        fig.update_yaxes(range=[-1.6, 1.6], visible=False, scaleanchor=f"x{k + 1 if k else ''}", row=r, col=c)
    return _style(fig, title=dict(text="<b>Bias vs Variance: the dartboard</b>", font=dict(size=16)))


def plot_learning_curves(degrees=(1, 4, 12), sizes=(10, 15, 20, 30, 50, 80, 120, 200),
                         noise=0.25, n_repeats=50, seed=0):
    """
    Train and test error as a function of training-set size, one panel per model.
    More data shrinks the gap (variance) but cannot lower the floor set by bias + noise.
    """
    rng = np.random.default_rng(seed)
    X_test, y_test = sample_dataset(1000, noise, seed=seed + 99_999)
    fig = make_subplots(rows=1, cols=len(degrees), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f"Degree {d}" for d in degrees])
    for j, deg in enumerate(degrees, start=1):
        tr, te = [], []
        for n in sizes:
            a, b = [], []
            for _ in range(n_repeats):
                X, y = sample_dataset(n, noise, seed=int(rng.integers(1e9)))
                m = fit_polynomial(X, y, deg)
                a.append(mean_squared_error(y, m.predict(X)))
                b.append(mean_squared_error(y_test, m.predict(X_test)))
            tr.append(np.median(a))
            te.append(np.median(b))
        fig.add_trace(go.Scatter(x=list(sizes), y=tr, mode='lines+markers', name='Training error',
                                 line=dict(color=COLORS["train"], width=3), showlegend=(j == 1)), row=1, col=j)
        fig.add_trace(go.Scatter(x=list(sizes), y=te, mode='lines+markers', name='Test error',
                                 line=dict(color=COLORS["test"], width=3), showlegend=(j == 1)), row=1, col=j)
        fig.add_hline(y=noise ** 2, line=dict(color=COLORS["noise"], dash='dot'), row=1, col=j)
        fig.update_xaxes(type='log', title_text="training set size", row=1, col=j)
    fig.update_yaxes(range=[0, 0.4], title_text="MSE (median of repeats)", row=1, col=1)
    fig.add_annotation(xref="paper", yref="y", x=1.0, y=noise ** 2, text="noise floor σ²", showarrow=False,
                       xanchor='right', yanchor='bottom', font=dict(color=COLORS["noise"]))
    return _style(fig, title=dict(text="<b>Learning curves</b>", font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1))
