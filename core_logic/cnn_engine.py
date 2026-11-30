"""
CNN engine: double descent, convolution, pooling, and transposed convolution ("deconvolution").

Plain numpy/scipy so every operation is visible. Functions return Plotly figures and are used by slides/cnn.qmd.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import convolve2d, correlate2d
from sklearn.datasets import load_sample_image, load_digits

LIGHT_DIV = [[0, '#F87171'], [0.5, '#FFFFFF'], [1, '#60A5FA']]
PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]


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
# DOUBLE DESCENT
# ==========================================
def plot_linear_systems():
    """Under-determined vs over-determined linear systems, and the minimum-norm solution."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Fewer parameters than equations: 10 = 2x and 10 = 5x",
                                        "More parameters than equations: 10 = 2x + 4y"])
    x = np.linspace(0, 6, 300)
    rss = (10 - 2 * x) ** 2 + (10 - 5 * x) ** 2
    x_ols = (2 * 10 + 5 * 10) / (2 ** 2 + 5 ** 2)
    fig.add_trace(go.Scatter(x=x, y=rss, line=dict(color=PALETTE[0], width=3), name="residual sum of squares"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[x_ols], y=[(10 - 2 * x_ols) ** 2 + (10 - 5 * x_ols) ** 2], mode='markers+text',
                             marker=dict(size=13, color=PALETTE[3]), text=[f"least squares: x = {x_ols:.2f}"],
                             textposition='bottom right', showlegend=False), row=1, col=1)
    for xs, lbl in [(5, "solves 10 = 2x"), (2, "solves 10 = 5x")]:
        fig.add_vline(x=xs, line_dash='dot', line_color='gray', row=1, col=1)
        fig.add_annotation(x=xs, y=340, text=lbl, showarrow=False, xanchor='left', xshift=4, font=dict(size=13), row=1, col=1)
    xx = np.linspace(-1, 6, 100)
    fig.add_trace(go.Scatter(x=xx, y=(10 - 2 * xx) / 4, line=dict(color=PALETTE[1], width=3),
                             name="every point on this line fits perfectly (RSS = 0)"), row=1, col=2)
    a = np.array([2.0, 4.0])
    mn = 10 * a / (a @ a)
    lam = np.logspace(2, -3, 30)
    ridge = np.array([10 * a / (a @ a + l) for l in lam])
    fig.add_trace(go.Scatter(x=ridge[:, 0], y=ridge[:, 1], mode='lines+markers', marker=dict(size=4),
                             line=dict(color=PALETTE[2], width=2), name="ridge solutions as λ → 0"), row=1, col=2)
    fig.add_trace(go.Scatter(x=[mn[0]], y=[mn[1]], mode='markers+text', marker=dict(size=14, color=PALETTE[3]),
                             text=[f"minimum-norm solution ({mn[0]:.1f}, {mn[1]:.1f})"], textposition='middle right',
                             showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', marker=dict(size=9, color='black'), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="x", row=1, col=1); fig.update_yaxes(title_text="RSS", row=1, col=1)
    fig.update_xaxes(title_text="x", range=[-1, 6], row=1, col=2)
    fig.update_yaxes(title_text="y", range=[-0.6, 3.2], scaleanchor='x2', row=1, col=2)
    return _style(fig, title=_title("Too few parameters: no exact solution. Too many: infinitely many.",
                                    "With many perfect fits, we need a rule to pick one. The smallest (minimum-norm) solution is ridge regression with λ → 0."),
                  margin=dict(t=130), legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def _target(x):
    return np.sin(2 * np.pi * x) + 0.3 * x


def random_feature_fit(p, n_train=20, noise=0.5, seed=0, x_test=None):
    """Least squares on p random ReLU 'hinge' features max(0, ±(x − c)) with random knots c.
    np.linalg.pinv gives the ordinary least-squares fit when p < n and the minimum-norm interpolating fit when p > n."""
    rng = np.random.RandomState(seed)
    x = np.linspace(-0.95, 0.95, n_train) + rng.uniform(-0.02, 0.02, n_train)
    y = _target(x) + noise * rng.randn(n_train)
    frng = np.random.RandomState(1000 + seed)
    c = frng.uniform(-1, 1, p)
    sg = frng.choice([-1, 1], p)
    F = lambda z: np.maximum(0, sg * (z[:, None] - c)) / np.sqrt(p)
    coef = np.linalg.pinv(F(x), rcond=1e-12) @ y
    x_test = np.linspace(-1, 1, 400) if x_test is None else x_test
    return x, y, x_test, F(x_test) @ coef, coef, F(x) @ coef


def double_descent_curve(ps=None, n_train=20, noise=0.5, seeds=100):
    ps = ps or [2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 40, 60, 100, 200, 500, 2000]
    x_test = np.linspace(-1, 1, 400)
    train, test, norm = [], [], []
    for p in ps:
        tr, te, nm = [], [], []
        for s in range(seeds):
            x, y, _, pred, coef, fit = random_feature_fit(p, n_train, noise, s, x_test)
            tr.append(np.mean((fit - y) ** 2)); te.append(np.mean((pred - _target(x_test)) ** 2)); nm.append(np.linalg.norm(coef))
        train.append(np.median(tr)); test.append(np.median(te)); norm.append(np.median(nm))
    return dict(ps=np.array(ps), train=np.array(train), test=np.array(test), norm=np.array(norm), n=n_train)


def plot_double_descent(result=None):
    r = result or double_descent_curve()
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.1,
                        subplot_titles=["Error vs number of parameters", "Size of the fitted weights ‖w‖"])
    fig.add_trace(go.Scatter(x=r["ps"], y=np.maximum(r["train"], 1e-2), name="training error (0 beyond the threshold, drawn at the floor)",
                             line=dict(color=PALETTE[0], width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=r["ps"], y=r["test"], name="test error", line=dict(color=PALETTE[3], width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=r["ps"], y=r["norm"], showlegend=False, line=dict(color=PALETTE[2], width=3)), row=1, col=2)
    for c in (1, 2):
        fig.add_vline(x=r["n"], line_dash='dash', line_color='gray', row=1, col=c)
        fig.update_xaxes(type='log', title_text="number of parameters p (log scale)", row=1, col=c)
        fig.update_yaxes(type='log', row=1, col=c)
    fig.update_yaxes(range=[-2.05, np.log10(max(r["test"]) * 3)], row=1, col=1)
    fig.add_annotation(x=np.log10(r["n"]), y=np.log10(max(r["test"]) * 1.9), text=f"interpolation threshold<br>p = n = {r['n']}",
                       showarrow=False, font=dict(size=13), row=1, col=1)
    fig.add_annotation(x=np.log10(4), y=np.log10(max(r["test"]) * 1.3), text="classical regime<br>(bias–variance U)", showarrow=False, yshift=-40, row=1, col=1)
    fig.add_annotation(x=np.log10(300), y=np.log10(max(r["test"]) * 1.3), text="over-parameterised regime", showarrow=False, yshift=-40, row=1, col=1)
    fig.update_yaxes(title_text="mean squared error (log scale)", row=1, col=1)
    return _style(fig, title=_title(f"Double descent: {r['n']} training points, p random ReLU features, least squares",
                                    "Median over 100 noisy datasets. Beyond p = n every model fits the training data exactly; least squares picks the minimum-norm one."),
                  legend=dict(orientation='h', y=-0.2, x=0.3, xanchor='center'))


def plot_interpolating_fits(ps=(8, 20, 2000), seed=3):
    labels = {ps[0]: "under-parameterised", ps[1]: "at the threshold (p = n)", ps[2]: "heavily over-parameterised"}
    fig = make_subplots(rows=1, cols=len(ps), horizontal_spacing=0.05,
                        subplot_titles=[f"p = {p}: {labels[p]}" for p in ps])
    for i, p in enumerate(ps, start=1):
        x, y, xt, pred, _, _ = random_feature_fit(p, seed=seed)
        fig.add_trace(go.Scatter(x=xt, y=_target(xt), line=dict(color='gray', dash='dash', width=2), name="true function",
                                 showlegend=i == 1), row=1, col=i)
        fig.add_trace(go.Scatter(x=xt, y=pred, line=dict(color=PALETTE[0], width=3), name="fitted model", showlegend=i == 1), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=y, mode='markers', marker=dict(color=PALETTE[3], size=9), name="training points",
                                 showlegend=i == 1), row=1, col=i)
        fig.update_yaxes(range=[-3, 3], row=1, col=i)
    return _style(fig, title=_title("The same 20 noisy points, three model sizes"),
                  legend=dict(orientation='h', y=-0.12, x=0.5, xanchor='center'))


# ==========================================
# CONVOLUTION
# ==========================================
def plot_conv1d_hospital(plan=(3, 2, 1), patients=(1, 2, 3, 4, 5)):
    """Medicine used per day = convolution of the treatment plan with the daily arrivals."""
    plan, patients = np.array(plan), np.array(patients)
    total = np.convolve(plan, patients)
    days = [f"day {d + 1}" for d in range(len(total))]
    fig = go.Figure()
    for j, n in enumerate(patients):
        contrib = np.zeros(len(total))
        contrib[j:j + len(plan)] = n * plan
        fig.add_trace(go.Bar(x=days, y=contrib, name=f"{n} patient{'s' if n > 1 else ''} arriving on day {j + 1}",
                             marker_color=PALETTE[j % len(PALETTE)]))
    fig.add_trace(go.Scatter(x=days, y=total, mode='text', text=[f"<b>{v}</b>" for v in total], textposition='top center',
                             textfont=dict(size=18), showlegend=False))
    return _style(fig, barmode='stack',
                  title=_title(f"np.convolve({list(plan)}, {list(patients)}) = {list(total)}",
                               "Each arrival cohort follows the plan 3 → 2 → 1 doses; the daily total adds the overlapping cohorts"),
                  yaxis=dict(title="doses of medicine used", range=[0, total.max() * 1.18]),
                  legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center'))


EXAMPLE_IMAGE = np.array([[1, 0, 0, 0, 0, 1],
                          [0, 1, 0, 0, 1, 0],
                          [0, 0, 1, 1, 0, 0],
                          [1, 0, 0, 0, 1, 0],
                          [0, 1, 0, 0, 1, 0],
                          [0, 0, 1, 0, 1, 0]])
FILTER_DIAG = np.array([[1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
FILTER_VERT = np.array([[-1, 1, -1], [-1, 1, -1], [-1, 1, -1]])


def _grid(fig, M, row, col, colorscale, zmid=None, highlight=None, fmt="{:d}", font=16):
    z = np.asarray(M, dtype=float)
    fig.add_trace(go.Heatmap(z=z, colorscale=colorscale, zmid=zmid, showscale=False, xgap=2, ygap=2, hoverinfo='skip'), row=row, col=col)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            fig.add_annotation(x=j, y=i, text=fmt.format(int(z[i, j]) if fmt == "{:d}" else z[i, j]), showarrow=False,
                               font=dict(size=font, color='black'), row=row, col=col)
    if highlight is not None:
        (r0, c0, h, w) = highlight
        fig.add_shape(type='rect', x0=c0 - 0.5, x1=c0 + w - 0.5, y0=r0 - 0.5, y1=r0 + h - 0.5,
                      line=dict(color=PALETTE[3], width=4), row=row, col=col)
    fig.update_yaxes(autorange='reversed', visible=False, scaleanchor=f"x{'' if (row, col) == (1, 1) else col}", row=row, col=col)
    fig.update_xaxes(visible=False, row=row, col=col)


def plot_convolution_step(pos=(0, 0)):
    """6x6 image, 3x3 filter, and the resulting 4x4 feature map with the current window highlighted."""
    out = correlate2d(EXAMPLE_IMAGE, FILTER_DIAG, mode='valid')
    r, c = pos
    val = int((EXAMPLE_IMAGE[r:r + 3, c:c + 3] * FILTER_DIAG).sum())
    fig = make_subplots(rows=1, cols=3, column_widths=[0.4, 0.22, 0.38], horizontal_spacing=0.06,
                        subplot_titles=["Input image (6 × 6)", "Filter (3 × 3): learned weights", "Feature map (4 × 4)"])
    _grid(fig, EXAMPLE_IMAGE, 1, 1, [[0, 'white'], [1, '#C7D2FE']], highlight=(r, c, 3, 3))
    _grid(fig, FILTER_DIAG, 1, 2, [[0, '#FECACA'], [1, '#BBF7D0']])
    _grid(fig, out, 1, 3, LIGHT_DIV, zmid=0, highlight=(r, c, 1, 1))
    return _style(fig, title=_title(f"Slide the filter, multiply element-wise, add up: window at row {r + 1}, column {c + 1} gives {val}",
                                    "High values mean 'this patch looks like the filter' (here: a diagonal stroke)"),
                  margin=dict(t=110, b=10))


def plot_two_feature_maps():
    """Two filters give two feature maps: a 2 x 4 x 4 output."""
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.05, column_widths=[0.2, 0.3, 0.2, 0.3],
                        subplot_titles=["Filter 1: diagonal", "Feature map 1", "Filter 2: vertical", "Feature map 2"])
    _grid(fig, FILTER_DIAG, 1, 1, [[0, '#FECACA'], [1, '#BBF7D0']])
    _grid(fig, correlate2d(EXAMPLE_IMAGE, FILTER_DIAG, mode='valid'), 1, 2, LIGHT_DIV, zmid=0)
    _grid(fig, FILTER_VERT, 1, 3, [[0, '#FECACA'], [1, '#BBF7D0']])
    _grid(fig, correlate2d(EXAMPLE_IMAGE, FILTER_VERT, mode='valid'), 1, 4, LIGHT_DIV, zmid=0)
    return _style(fig, title=_title("Each filter produces its own feature map",
                                    "Two filters on the same 6 × 6 image give an output of 2 channels × 4 × 4"), margin=dict(t=110, b=10))


def _gray_sample(size=200):
    img = load_sample_image("china.jpg").mean(axis=2) / 255.0
    return img[100:100 + size, 180:180 + size]


FILTER_BANK = {
    "vertical edges": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
    "horizontal edges": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    "blur": np.ones((5, 5)) / 25,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
}


def plot_filters_on_photo():
    img = _gray_sample()
    names = list(FILTER_BANK)
    fig = make_subplots(rows=1, cols=len(names) + 1, horizontal_spacing=0.015, subplot_titles=["original"] + names)
    panels = [img] + [convolve2d(img, FILTER_BANK[n], mode='same', boundary='symm') for n in names]
    for k, P in enumerate(panels, start=1):
        if k in (2, 3):
            P = np.abs(P)
        fig.add_trace(go.Heatmap(z=P[::-1], colorscale='Greys_r' if k not in (2, 3) else 'Greys', showscale=False, hoverinfo='skip'), row=1, col=k)
        fig.update_xaxes(visible=False, row=1, col=k)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k if k > 1 else ''}", row=1, col=k)
    return _style(fig, title=_title("Hand-designed 3 × 3 and 5 × 5 filters on a photograph",
                                    "Classical image processing designs these filters by hand. A CNN learns its own, from data."),
                  margin=dict(t=100, b=10))


def plot_max_pooling():
    fm = correlate2d(EXAMPLE_IMAGE, FILTER_DIAG, mode='valid')
    pooled = fm.reshape(2, 2, 2, 2).max(axis=(1, 3))
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.12,
                        subplot_titles=["Feature map (4 × 4), split into 2 × 2 blocks", "After 2 × 2 max pooling (2 × 2)"])
    _grid(fig, fm, 1, 1, LIGHT_DIV, zmid=0)
    cols = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[5]]
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        fig.add_shape(type='rect', x0=2 * j - 0.5, x1=2 * j + 1.5, y0=2 * i - 0.5, y1=2 * i + 1.5,
                      line=dict(color=cols[k], width=5), row=1, col=1)
    _grid(fig, pooled, 1, 2, LIGHT_DIV, zmid=0, font=20)
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        fig.add_shape(type='rect', x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color=cols[k], width=5), row=1, col=2)
    return _style(fig, title=_title("Max pooling keeps the strongest response in each block",
                                    "No weights to learn. The map shrinks 4×, and small shifts of the pattern no longer matter."),
                  margin=dict(t=110, b=10))


def conv_output_size(n, k, p=0, s=1):
    return (n + 2 * p - k) // s + 1


def plot_parameter_counts():
    """Parameters needed to map a 3-channel image to 32 feature maps: fully connected vs convolutional."""
    sizes = [28, 64, 128, 224]
    fc = [(n * n * 3) * (n * n * 32) for n in sizes]
    conv = [3 * 3 * 3 * 32 + 32 for _ in sizes]
    xs = [f"{n} × {n} × 3" for n in sizes]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=fc, name="fully connected layer (every pixel to every output unit)", marker_color=PALETTE[3],
                         text=[f"{v:.1e}" for v in fc], textposition='outside'))
    fig.add_trace(go.Bar(x=xs, y=conv, name="convolutional layer (32 filters of 3 × 3 × 3)", marker_color=PALETTE[1],
                         text=[f"{v:,}" for v in conv], textposition='outside'))
    return _style(fig, barmode='group', title=_title("Parameters to produce 32 feature maps of the same size as the input",
                                                     "A convolutional layer's size does not depend on the image size at all"),
                  xaxis_title="input image", yaxis=dict(title="number of weights (log scale)", type='log', range=[2, 13.5], exponentformat='power'),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_translation_equivariance(shift=2):
    """Shift the input, and the feature map shifts with it: the same filter finds the pattern anywhere."""
    d = load_digits()
    img = np.pad(d.images[d.target == 7][0] / 16.0, 3)
    shifted = np.roll(img, shift, axis=1)
    k = FILTER_BANK["horizontal edges"]
    a, b = correlate2d(img, k, mode='same'), correlate2d(shifted, k, mode='same')
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.03,
                        subplot_titles=["digit", "its feature map (horizontal edges)", f"digit shifted {shift} pixels right", "feature map, shifted too"])
    for k_, P in enumerate([img, a, shifted, b], start=1):
        fig.add_trace(go.Heatmap(z=P[::-1], colorscale='Greys' if k_ in (1, 3) else 'RdBu', zmid=None if k_ in (1, 3) else 0,
                                 showscale=False, hoverinfo='skip'), row=1, col=k_)
        fig.update_xaxes(visible=False, row=1, col=k_)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k_ if k_ > 1 else ''}", row=1, col=k_)
    return _style(fig, title=_title("Weight sharing: the same detector works everywhere in the image"), margin=dict(t=90, b=10))


# ==========================================
# TRANSPOSED CONVOLUTION ("DECONVOLUTION")
# ==========================================
def transposed_conv2d(x, k, stride=2):
    """Each input value stamps a scaled copy of the kernel into the output; overlapping stamps add up."""
    n, m = x.shape
    kh, kw = k.shape
    out = np.zeros(((n - 1) * stride + kh, (m - 1) * stride + kw))
    for i in range(n):
        for j in range(m):
            out[i * stride:i * stride + kh, j * stride:j * stride + kw] += x[i, j] * k
    return out


def plot_transposed_convolution():
    x = np.array([[1, 2], [3, 4]])
    k = np.array([[1, 1, 0], [1, 2, 1], [0, 1, 1]])
    out = transposed_conv2d(x, k, stride=2)
    fig = make_subplots(rows=1, cols=4, column_widths=[0.13, 0.17, 0.3, 0.4], horizontal_spacing=0.05,
                        subplot_titles=["Input (2 × 2)", "Kernel (3 × 3)", "Input value 4 stamps 4 × kernel", "Output (5 × 5): stamps added up"])
    _grid(fig, x, 1, 1, [[0, '#E0E7FF'], [1, '#6366F1']], highlight=(1, 1, 1, 1), font=20)
    _grid(fig, k, 1, 2, [[0, '#FEF3C7'], [1, '#F59E0B']], font=18)
    stamp = np.zeros_like(out)
    stamp[2:5, 2:5] = 4 * k
    _grid(fig, stamp, 1, 3, [[0, 'white'], [1, '#FCA5A5']], highlight=(2, 2, 3, 3), font=15)
    _grid(fig, out, 1, 4, [[0, 'white'], [1, '#818CF8']], font=15)
    for r0 in (0, 2):
        for c0 in (0, 2):
            fig.add_shape(type='rect', x0=c0 - 0.5, x1=c0 + 2.5, y0=r0 - 0.5, y1=r0 + 2.5,
                          line=dict(color='rgba(239,68,68,0.6)', width=2, dash='dot'), row=1, col=4)
    return _style(fig, title=_title("Transposed convolution: a learned way to make feature maps bigger",
                                    "Stride 2: each input value places a scaled copy of the kernel two pixels apart; where copies overlap, they add"),
                  margin=dict(t=110, b=10))


def plot_checkerboard(n=6):
    """How many kernel stamps land on each output pixel: uneven overlap (kernel 3, stride 2) causes checkerboard artefacts."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["kernel 3 × 3, stride 2: uneven overlap", "kernel 4 × 4, stride 2: even overlap (away from the border)"])
    for c, kk in [(1, 3), (2, 4)]:
        cover = transposed_conv2d(np.ones((n, n)), np.ones((kk, kk)), stride=2)
        _grid(fig, cover, 1, c, [[0, 'white'], [1, '#4F46E5']], font=11)
    return _style(fig, title=_title("Checkerboard artefacts",
                                    "Each number counts how many stamps overlap on that output pixel. Constant input, yet the output varies in a grid pattern unless the kernel size is divisible by the stride."),
                  margin=dict(t=110, b=10))


def plot_upsampling_methods(factor=4):
    """Shrink a photo, then enlarge it again with three methods."""
    img = _gray_sample(160)
    small = img.reshape(160 // factor, factor, 160 // factor, factor).mean(axis=(1, 3))
    nearest = np.kron(small, np.ones((factor, factor)))
    tri = np.r_[np.arange(1, factor + 1), np.arange(factor - 1, 0, -1)] / factor
    bil_k = np.outer(tri, tri)                                   # transposed conv with a fixed bilinear kernel
    bil = transposed_conv2d(small, bil_k, stride=factor)[factor // 2:factor // 2 + 160, factor // 2:factor // 2 + 160]
    rng = np.random.RandomState(0)
    rand_k = bil_k + 0.6 * rng.randn(*bil_k.shape) * bil_k.max()
    rnd = transposed_conv2d(small, rand_k, stride=factor)[factor // 2:factor // 2 + 160, factor // 2:factor // 2 + 160]
    panels = [("original (160 × 160)", img), (f"downsampled ({160 // factor} × {160 // factor})", small),
              ("nearest neighbour: copy pixels", nearest), ("transposed conv, bilinear kernel", bil),
              ("transposed conv, untrained (random) kernel", rnd)]
    fig = make_subplots(rows=1, cols=len(panels), horizontal_spacing=0.015, subplot_titles=[p[0] for p in panels])
    for k, (_, P) in enumerate(panels, start=1):
        fig.add_trace(go.Heatmap(z=P[::-1], colorscale='Greys_r', showscale=False, hoverinfo='skip'), row=1, col=k)
        fig.update_xaxes(visible=False, row=1, col=k)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k if k > 1 else ''}", row=1, col=k)
    return _style(fig, title=_title("Getting back to full resolution",
                                    "A decoder learns its upsampling kernels during training; before training they produce noise and grid artefacts"),
                  margin=dict(t=100, b=10))


def wiener_deconvolve(blurred, kernel, nsr=0.01):
    """Classical deconvolution: undo a known blur in the frequency domain, damping frequencies the blur destroyed."""
    H = np.fft.fft2(kernel, s=blurred.shape)
    G = np.fft.fft2(blurred)
    F = np.conj(H) / (np.abs(H) ** 2 + nsr) * G
    return np.real(np.fft.ifft2(F))


def plot_classical_deconvolution(noise=0.005, seed=0):
    img = _gray_sample(200)
    k = np.zeros((9, 9)); k[4, :] = 1 / 9                      # horizontal motion blur
    rng = np.random.RandomState(seed)
    H = np.fft.fft2(k, s=img.shape)
    blurred = np.real(np.fft.ifft2(np.fft.fft2(img) * H)) + noise * rng.randn(*img.shape)
    naive = wiener_deconvolve(blurred, k, nsr=1e-6)
    wien = wiener_deconvolve(blurred, k, nsr=0.01)
    panels = [("original", img), ("blurred (camera shake) + a little noise", blurred),
              ("naive inverse: noise explodes", np.clip(naive, -0.5, 1.5)), ("Wiener deconvolution", wien)]
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.015, subplot_titles=[p[0] for p in panels])
    for c, (_, P) in enumerate(panels, start=1):
        fig.add_trace(go.Heatmap(z=P[::-1], colorscale='Greys_r', showscale=False, hoverinfo='skip'), row=1, col=c)
        fig.update_xaxes(visible=False, row=1, col=c)
        fig.update_yaxes(visible=False, scaleanchor=f"x{c if c > 1 else ''}", row=1, col=c)
    return _style(fig, title=_title("'Deconvolution' in signal processing: undoing a known blur",
                                    "This is what microscopes, telescopes and MRI reconstruction mean by deconvolution. It is not what a 'deconv' layer does."),
                  margin=dict(t=100, b=10))
