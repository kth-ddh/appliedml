"""
Sequence engine: recurrent networks (RNN, LSTM) in plain numpy, time-series forecasting with LSTMs,
and figures for network design choices and gradient descent optimisers.

Used by slides/rnn_lstm.qmd. Everything is numpy so each equation is visible; the models are small
enough to train in seconds.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


# ==========================================
# RECURRENT NETWORKS IN NUMPY
# ==========================================
class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads, clip=5.0):
        self.t += 1
        norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-12))           # gradient clipping
        for k in self.p:
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


class LSTM:
    """Single-layer LSTM with a linear read-out at every time step. Input X: (batch, T, D). Output: (batch, T, out)."""

    def __init__(self, n_in, n_hidden, n_out=1, seed=0, forget_bias=1.0):
        rng = np.random.RandomState(seed)
        H = n_hidden
        s = 1 / np.sqrt(n_in + H)
        self.H = H
        self.p = {"W": rng.uniform(-s, s, (n_in + H, 4 * H)), "b": np.zeros(4 * H),
                  "V": rng.uniform(-1 / np.sqrt(H), 1 / np.sqrt(H), (H, n_out)), "c": np.zeros(n_out)}
        self.p["b"][H:2 * H] = forget_bias                # start by remembering

    def forward(self, X, keep=False):
        B, T, D = X.shape
        H, W, b = self.H, self.p["W"], self.p["b"]
        h, c = np.zeros((B, H)), np.zeros((B, H))
        cache, Y, hs, cs, gates = [], [], [], [], []
        for t in range(T):
            xh = np.concatenate([X[:, t], h], axis=1)
            z = xh @ W + b
            i, f, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H]), sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            cache.append((xh, i, f, o, g, c, c_new))
            h, c = h_new, c_new
            Y.append(h @ self.p["V"] + self.p["c"])
            if keep:
                hs.append(h); cs.append(c); gates.append((i, f, o))
        self._cache = cache
        Y = np.stack(Y, axis=1)
        if keep:
            return Y, dict(h=np.stack(hs, 1), c=np.stack(cs, 1), i=np.stack([q[0] for q in gates], 1),
                           f=np.stack([q[1] for q in gates], 1), o=np.stack([q[2] for q in gates], 1))
        return Y

    def backward(self, dY):
        """Backpropagation through time. dY: (batch, T, out) gradient of the loss w.r.t. the outputs."""
        H, W, V = self.H, self.p["W"], self.p["V"]
        grads = {k: np.zeros_like(v) for k, v in self.p.items()}
        B = dY.shape[0]
        dh_next, dc_next = np.zeros((B, H)), np.zeros((B, H))
        for t in range(len(self._cache) - 1, -1, -1):
            xh, i, f, o, g, c_prev, c = self._cache[t]
            h = o * np.tanh(c)
            grads["V"] += h.T @ dY[:, t]
            grads["c"] += dY[:, t].sum(0)
            dh = dY[:, t] @ V.T + dh_next
            do = dh * np.tanh(c)
            dc = dh * o * (1 - np.tanh(c) ** 2) + dc_next
            di, df, dg = dc * g, dc * c_prev, dc * i
            dc_next = dc * f
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            grads["W"] += xh.T @ dz
            grads["b"] += dz.sum(0)
            dh_next = (dz @ W.T)[:, -H:]
        return grads


class SimpleRNN:
    """Elman RNN: h_t = tanh(W [x_t, h_{t-1}] + b), linear read-out."""

    def __init__(self, n_in, n_hidden, n_out=1, seed=0):
        rng = np.random.RandomState(seed)
        H = n_hidden
        self.H = H
        self.p = {"W": rng.randn(n_in + H, H) / np.sqrt(n_in + H), "b": np.zeros(H),
                  "V": rng.randn(H, n_out) / np.sqrt(H), "c": np.zeros(n_out)}

    def forward(self, X, keep=False):
        B, T, D = X.shape
        h = np.zeros((B, self.H))
        self._cache, Y = [], []
        for t in range(T):
            xh = np.concatenate([X[:, t], h], axis=1)
            h = np.tanh(xh @ self.p["W"] + self.p["b"])
            self._cache.append((xh, h))
            Y.append(h @ self.p["V"] + self.p["c"])
        return np.stack(Y, axis=1)

    def backward(self, dY):
        H = self.H
        grads = {k: np.zeros_like(v) for k, v in self.p.items()}
        dh_next = np.zeros((dY.shape[0], H))
        for t in range(len(self._cache) - 1, -1, -1):
            xh, h = self._cache[t]
            grads["V"] += h.T @ dY[:, t]
            grads["c"] += dY[:, t].sum(0)
            dh = dY[:, t] @ self.p["V"].T + dh_next
            dz = dh * (1 - h ** 2)
            grads["W"] += xh.T @ dz
            grads["b"] += dz.sum(0)
            dh_next = (dz @ self.p["W"].T)[:, -H:]
        return grads


def train_sequence_model(model, X, Y, mask=None, epochs=60, lr=0.01, batch_size=32, X_val=None, Y_val=None,
                         mask_val=None, seed=0):
    """Mean squared error on the time steps selected by mask (default: all). Returns train/val loss history."""
    rng = np.random.RandomState(seed)
    opt = Adam(model.p, lr=lr)
    mask = np.ones(Y.shape[:2]) if mask is None else mask
    hist = {"loss": [], "val_loss": []}

    def mse(Xa, Ya, Ma):
        P = model.forward(Xa)
        return float((((P - Ya) ** 2)[..., 0] * Ma).sum() / Ma.sum())
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            bi = idx[s:s + batch_size]
            P = model.forward(X[bi])
            M = mask[bi][..., None]
            dY = 2 * (P - Y[bi]) * M / M.sum()
            opt.step(model.backward(dY))
        hist["loss"].append(mse(X, Y, mask))
        if X_val is not None:
            mv = np.ones(Y_val.shape[:2]) if mask_val is None else mask_val
            hist["val_loss"].append(mse(X_val, Y_val, mv))
    return hist


def gradient_check(seed=0):
    """Backpropagation through time vs finite differences for a tiny LSTM."""
    rng = np.random.RandomState(seed)
    m = LSTM(2, 3, 1, seed=seed)
    X, Y = rng.randn(4, 6, 2), rng.randn(4, 6, 1)
    loss = lambda: float(((m.forward(X) - Y) ** 2).sum())
    m.forward(X)
    g = m.backward(2 * (m.forward(X) - Y))
    out, eps = [], 1e-6
    for k, idx in [("W", (0, 1)), ("W", (3, 7)), ("b", (5,)), ("V", (2, 0))]:
        old = m.p[k][idx]
        m.p[k][idx] = old + eps; lp = loss()
        m.p[k][idx] = old - eps; lm = loss()
        m.p[k][idx] = old
        out.append((k, idx, g[k][idx], (lp - lm) / (2 * eps)))
    return out


# ==========================================
# VANISHING AND EXPLODING GRADIENTS
# ==========================================
def plot_gradient_through_time(steps=50, H=32, seed=0):
    """How much does the state k steps ago influence the current state? Norm of the product of Jacobians."""
    rng = np.random.RandomState(seed)
    fig = go.Figure()
    for scale, col in [(0.6, PALETTE[3]), (1.0, PALETTE[2]), (1.6, PALETTE[5])]:
        W = rng.randn(H, H) / np.sqrt(H) * scale
        h = np.zeros(H)
        J = np.eye(H)
        norms = []
        for _ in range(steps):
            h = np.tanh(W @ h + rng.randn(H) * 0.5)
            J = (np.diag(1 - h ** 2) @ W) @ J
            norms.append(np.linalg.norm(J, 2))
        fig.add_trace(go.Scatter(x=np.arange(1, steps + 1), y=norms, mode='lines', line=dict(color=col, width=3),
                                 name=f"simple RNN, recurrent weights × {scale}"))
    fig.add_trace(go.Scatter(x=np.arange(1, steps + 1), y=0.97 ** np.arange(1, steps + 1), mode='lines',
                             line=dict(color=PALETTE[1], width=3, dash='dash'), name="LSTM cell path with forget gate f = 0.97"))
    return _style(fig, title=_title("How strongly does a state k steps back affect today's state?",
                                    "Backpropagation through time multiplies one Jacobian per step: the signal shrinks or blows up geometrically"),
                  xaxis_title="steps back in time (k)", yaxis=dict(title="size of ∂h_t / ∂h_(t−k)", type='log', exponentformat='power'),
                  legend=dict(x=0.02, y=0.02, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# TIME SERIES WITH LSTMS
# ==========================================
def make_step_count_series(n_days=730, seed=0):
    """Two years of synthetic daily step counts (thousands): weekly rhythm, seasonal swing, slow trend, autocorrelated noise."""
    rng = np.random.RandomState(seed)
    t = np.arange(n_days)
    weekly = np.array([0.6, 0.4, 0.5, 0.3, 0.8, 2.2, -1.2])[t % 7]
    season = 1.4 * np.sin(2 * np.pi * (t - 80) / 365.25)
    trend = 0.0015 * t
    noise = np.zeros(n_days)
    for k in range(1, n_days):
        noise[k] = 0.6 * noise[k - 1] + rng.randn() * 0.7
    return t, 8 + weekly + season + trend + noise


def make_windows(series, lookback=28, horizon=1):
    X, y = [], []
    for s in range(len(series) - lookback - horizon + 1):
        X.append(series[s:s + lookback]); y.append(series[s + lookback + horizon - 1])
    return np.array(X), np.array(y)


def plot_windowing(lookback=14, n_show=4):
    t, y = make_step_count_series()
    t, y = t[:60], y[:60]
    fig = make_subplots(rows=n_show, cols=1, shared_xaxes=True, vertical_spacing=0.03)
    for k in range(n_show):
        s = k * 3
        fig.add_trace(go.Scatter(x=t, y=y, mode='lines', line=dict(color='#CBD5E1', width=2), showlegend=False), row=k + 1, col=1)
        fig.add_trace(go.Scatter(x=t[s:s + lookback], y=y[s:s + lookback], mode='lines+markers', line=dict(color=PALETTE[0], width=3),
                                 marker=dict(size=5), name=f"input window ({lookback} days)", showlegend=k == 0), row=k + 1, col=1)
        fig.add_trace(go.Scatter(x=[t[s + lookback]], y=[y[s + lookback]], mode='markers', marker=dict(color=PALETTE[3], size=13, symbol='star'),
                                 name="target (next day)", showlegend=k == 0), row=k + 1, col=1)
        fig.update_yaxes(showticklabels=False, title_text=f"sample {k + 1}", row=k + 1, col=1)
    fig.update_xaxes(title_text="day", row=n_show, col=1)
    return _style(fig, title=_title("Turning one long series into many supervised examples",
                                    "Slide a window along the series: the window is the input sequence, the next value is the target"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_time_split():
    t, y = make_step_count_series()
    n = len(t)
    a, b = int(n * 0.7), int(n * 0.85)
    fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4], vertical_spacing=0.14,
                        subplot_titles=["Split by time, never at random", "Walk-forward (expanding window) validation"])
    for (s, e, name, col) in [(0, a, "training", PALETTE[0]), (a, b, "validation", PALETTE[1]), (b, n, "test", PALETTE[3])]:
        fig.add_trace(go.Scatter(x=t[s:e], y=y[s:e], mode='lines', line=dict(color=col, width=1.8), name=name), row=1, col=1)
    for k in range(4):
        tr_end = int(n * (0.4 + 0.12 * k))
        va_end = tr_end + int(n * 0.12)
        fig.add_trace(go.Bar(x=[tr_end], y=[f"fold {k + 1}"], base=0, orientation='h', marker_color=PALETTE[0], showlegend=False), row=2, col=1)
        fig.add_trace(go.Bar(x=[va_end - tr_end], y=[f"fold {k + 1}"], base=tr_end, orientation='h', marker_color=PALETTE[1], showlegend=False), row=2, col=1)
    fig.update_yaxes(title_text="steps per day (1000s)", row=1, col=1)
    fig.update_yaxes(autorange='reversed', row=2, col=1)
    fig.update_xaxes(title_text="day", range=[0, n], row=2, col=1)
    return _style(fig, barmode='overlay', title=_title("Two years of daily step counts (synthetic)",
                                                       "Weekly rhythm, seasons, a slow trend and day-to-day noise that carries over"),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def forecast_experiment(lookback=28, hidden=16, epochs=60, seed=0):
    """One-step-ahead forecasts on the test period: naive, seasonal naive, linear autoregression and an LSTM."""
    t, y = make_step_count_series(seed=seed)
    n = len(y)
    a, b = int(n * 0.7), int(n * 0.85)
    mu, sd = y[:a].mean(), y[:a].std()
    z = (y - mu) / sd
    X, Y = make_windows(z, lookback)
    tgt_idx = np.arange(lookback, n)
    tr, va, te = tgt_idx < a, (tgt_idx >= a) & (tgt_idx < b), tgt_idx >= b
    # linear autoregression on the same window (least squares)
    A = np.c_[X, np.ones(len(X))]
    coef, *_ = np.linalg.lstsq(A[tr], Y[tr], rcond=None)
    ar = A @ coef
    # LSTM: many-to-one, score only the last step
    Xs = X[..., None]
    Ys = np.zeros((len(X), lookback, 1)); Ys[:, -1, 0] = Y
    M = np.zeros((len(X), lookback)); M[:, -1] = 1
    model = LSTM(1, hidden, 1, seed=seed)
    hist = train_sequence_model(model, Xs[tr], Ys[tr], M[tr], epochs=epochs, lr=0.005, X_val=Xs[va], Y_val=Ys[va], mask_val=M[va], seed=seed)
    lstm = model.forward(Xs)[:, -1, 0]
    naive = X[:, -1]
    seasonal = X[:, -7]
    preds = {"Naive (yesterday)": naive, "Seasonal naive (same day last week)": seasonal,
             "Linear autoregression (28 days)": ar, "LSTM (28 days, 16 units)": lstm}
    back = lambda v: v * sd + mu
    res = {k: float(np.mean(np.abs(back(v[te]) - back(Y[te])))) for k, v in preds.items()}
    return dict(t=t, y=y, test_idx=tgt_idx[te], preds={k: back(v[te]) for k, v in preds.items()}, mae=res, hist=hist,
                model=model, z=z, mu=mu, sd=sd, coef=coef, lookback=lookback, split=(a, b))


def plot_forecast_comparison(res=None):
    r = res or forecast_experiment()
    fig = make_subplots(rows=1, cols=2, column_widths=[0.64, 0.36], horizontal_spacing=0.1,
                        subplot_titles=["One-step-ahead forecasts on the test period (first 8 weeks)", "Mean absolute error, whole test period"])
    ti = r["test_idx"][:56]
    fig.add_trace(go.Scatter(x=ti, y=r["y"][ti], mode='lines+markers', line=dict(color='black', width=2), marker=dict(size=4), name="actual"), row=1, col=1)
    cols = [PALETTE[2], PALETTE[5], PALETTE[0], PALETTE[3]]
    for (k, v), col in zip(r["preds"].items(), cols):
        if "Naive (" in k:
            continue
        fig.add_trace(go.Scatter(x=ti, y=v[:56], mode='lines', line=dict(color=col, width=2.5), name=k), row=1, col=1)
    names = list(r["mae"])
    fig.add_trace(go.Bar(y=names, x=[r["mae"][k] for k in names], orientation='h', marker_color=cols, showlegend=False,
                         text=[f"{r['mae'][k]:.2f}" for k in names], textposition='outside'), row=1, col=2)
    fig.update_xaxes(title_text="day", row=1, col=1)
    fig.update_yaxes(title_text="steps (1000s)", row=1, col=1)
    fig.update_xaxes(title_text="thousand steps per day", range=[0, max(r["mae"].values()) * 1.3], row=1, col=2)
    fig.update_yaxes(autorange='reversed', row=1, col=2)
    return _style(fig, title=_title("Does the LSTM beat simple baselines?",
                                    "All models see the same 28 days of history; the LSTM and the linear model are fitted on the training years only"),
                  legend=dict(orientation='h', y=-0.18, x=0.32, xanchor='center'))


def plot_recursive_forecast(res=None, horizon=42):
    """Multi-step forecasting by feeding predictions back in: errors compound."""
    r = res or forecast_experiment()
    z, mu, sd, L = r["z"], r["mu"], r["sd"], r["lookback"]
    a, b = r["split"]
    start = b
    hist = list(z[start - L:start])
    lstm_f, ar_f = [], []
    h_l, h_a = hist[:], hist[:]
    for _ in range(horizon):
        p = r["model"].forward(np.array(h_l[-L:])[None, :, None])[0, -1, 0]
        lstm_f.append(p); h_l.append(p)
        q = float(np.r_[h_a[-L:], 1] @ r["coef"])
        ar_f.append(q); h_a.append(q)
    days = np.arange(start, start + horizon)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(start - 56, start + horizon), y=r["y"][start - 56:start + horizon], mode='lines+markers',
                             line=dict(color='black', width=2), marker=dict(size=4), name="actual"))
    fig.add_trace(go.Scatter(x=days, y=np.array(ar_f) * sd + mu, mode='lines', line=dict(color=PALETTE[0], width=3), name="linear autoregression"))
    fig.add_trace(go.Scatter(x=days, y=np.array(lstm_f) * sd + mu, mode='lines', line=dict(color=PALETTE[3], width=3), name="LSTM"))
    fig.add_vline(x=start - 0.5, line_dash='dash', line_color='gray', annotation_text="forecast starts", annotation_position='top left')
    return _style(fig, title=_title(f"Forecasting {horizon} days ahead by feeding each prediction back in",
                                    "The linear model keeps the weekly rhythm; the LSTM's own predictions quickly settle to a flat average. Neither can predict the day-to-day noise far ahead."),
                  xaxis_title="day", yaxis_title="steps (1000s)", legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def make_heart_rate_data(n_seq=60, T=240, seed=0):
    """Synthetic interval training: power (W) in blocks; heart rate follows with a lag and slowly drifts upward (fatigue)."""
    rng = np.random.RandomState(seed)
    P, HR = np.zeros((n_seq, T)), np.zeros((n_seq, T))
    for s in range(n_seq):
        p = np.zeros(T); k = 0
        while k < T:
            d = rng.randint(10, 40)
            p[k:k + d] = rng.choice([60, 120, 180, 240, 300])
            k += d
        hr, drift = 70.0, 0.0
        fit = rng.uniform(0.8, 1.2)
        for t in range(T):
            target = 60 + 0.35 * p[t] * fit + drift
            hr += (target - hr) / 12.0
            drift += 0.0004 * p[t] / 10
            HR[s, t] = hr + rng.randn() * 1.0
        P[s] = p
    return P, HR


def heart_rate_experiment(hidden=16, epochs=60, seed=0):
    P, HR = make_heart_rate_data(seed=seed)
    Xs = ((P - 180) / 90)[..., None]
    Ys = ((HR - 130) / 30)[..., None]
    tr, te = slice(0, 48), slice(48, 60)
    model = LSTM(1, hidden, 1, seed=seed)
    hist = train_sequence_model(model, Xs[tr], Ys[tr], epochs=epochs, lr=0.01, batch_size=8, X_val=Xs[te], Y_val=Ys[te], seed=seed)
    pred, states = model.forward(Xs[te], keep=True)
    A = np.c_[P[tr].ravel(), np.ones(P[tr].size)]
    lin, *_ = np.linalg.lstsq(A, HR[tr].ravel(), rcond=None)
    return dict(P=P[te], HR=HR[te], lstm=pred[..., 0] * 30 + 130, linear=P[te] * lin[0] + lin[1], states=states, hist=hist)


def plot_heart_rate(res=None, k=0):
    r = res or heart_rate_experiment()
    T = r["P"].shape[1]
    t = np.arange(T)
    mae_l = np.mean(np.abs(r["lstm"] - r["HR"]))
    mae_lin = np.mean(np.abs(r["linear"] - r["HR"]))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.3, 0.7], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=t, y=r["P"][k], line=dict(color=PALETTE[2], width=2, shape='hv'), name="power (input)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=r["HR"][k], line=dict(color='black', width=2), name="heart rate (actual)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=r["linear"][k], line=dict(color=PALETTE[0], width=2.5, dash='dot'),
                             name=f"linear model on current power (MAE {mae_lin:.1f} bpm)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=r["lstm"][k], line=dict(color=PALETTE[3], width=3),
                             name=f"LSTM on the power history (MAE {mae_l:.1f} bpm)"), row=2, col=1)
    fig.update_yaxes(title_text="W", row=1, col=1)
    fig.update_yaxes(title_text="beats per minute", row=2, col=1)
    fig.update_xaxes(title_text="time (10-second steps)", row=2, col=1)
    return _style(fig, title=_title("Sequence-to-sequence: heart rate from power during interval training (synthetic, unseen sessions)",
                                    "Heart rate lags behind changes in power and drifts upward with fatigue: the output depends on the history, not just the present"),
                  legend=dict(orientation='h', y=-0.12, x=0.5, xanchor='center'))


def plot_lstm_states(res=None, k=0, units=3):
    """What the trained LSTM keeps in its cell: cell states and forget gates over one session."""
    r = res or heart_rate_experiment()
    st = r["states"]
    t = np.arange(r["P"].shape[1])
    corr = [abs(np.corrcoef(st["c"][k, :, j], r["HR"][k])[0, 1]) for j in range(st["c"].shape[2])]
    top = np.argsort(corr)[::-1][:units]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=["input: power", f"cell states c_t of {units} units", "forget gates f_t of the same units"])
    fig.add_trace(go.Scatter(x=t, y=r["P"][k], line=dict(color=PALETTE[2], width=2, shape='hv'), showlegend=False), row=1, col=1)
    for n, j in enumerate(top):
        col = PALETTE[[0, 3, 1, 5][n % 4]]
        fig.add_trace(go.Scatter(x=t, y=st["c"][k, :, j], line=dict(color=col, width=2.5), name=f"unit {j}"), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=st["f"][k, :, j], line=dict(color=col, width=2), showlegend=False), row=3, col=1)
    fig.update_yaxes(range=[0, 1.05], row=3, col=1)
    fig.update_xaxes(title_text="time (10-second steps)", row=3, col=1)
    return _style(fig, title=_title("Inside the trained LSTM",
                                    "Cell states rise and fall smoothly with the effort. Forget gates of 0.6–0.9 give each unit a memory of roughly 3–10 steps, matching how slowly heart rate responds."),
                  legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


# ==========================================
# NETWORK DESIGN
# ==========================================
def plot_modern_activations():
    z = np.linspace(-4, 4, 400)
    acts = {"ReLU": np.maximum(0, z), "Leaky ReLU (0.1)": np.where(z > 0, z, 0.1 * z),
            "ELU": np.where(z > 0, z, np.exp(z) - 1),
            "GELU": 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))),
            "SiLU / Swish": z * sigmoid(z)}
    fig = go.Figure()
    for (k, v), col in zip(acts.items(), PALETTE):
        fig.add_trace(go.Scatter(x=z, y=v, name=k, line=dict(color=col, width=3)))
    return _style(fig, title=_title("ReLU and its smoother relatives",
                                    "All are close to the identity for positive inputs; they differ in how they treat negative ones"),
                  xaxis_title="z", yaxis=dict(title="g(z)", range=[-1.5, 4]), legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.85)'))


def plot_initialisation(depth=10, width=256, seed=0):
    """Spread of activations layer by layer in a deep ReLU network, for three weight scales."""
    rng = np.random.RandomState(seed)
    X = rng.randn(500, width)
    fig = go.Figure()
    for name, scale, col in [("too small (std 0.01)", lambda n: 0.01, PALETTE[2]),
                             ("Glorot / Xavier: std = √(1/n)", lambda n: np.sqrt(1 / n), PALETTE[0]),
                             ("He: std = √(2/n)", lambda n: np.sqrt(2 / n), PALETTE[1]),
                             ("too large (std 0.1)", lambda n: 0.1, PALETTE[3])]:
        a = X; stds = []
        for _ in range(depth):
            a = np.maximum(0, a @ (rng.randn(width, width) * scale(width)))
            stds.append(a.std())
        fig.add_trace(go.Scatter(x=np.arange(1, depth + 1), y=stds, mode='lines+markers', name=name, line=dict(color=col, width=3)))
    return _style(fig, title=_title(f"Initialisation decides whether signals survive {depth} ReLU layers",
                                    f"Standard deviation of the activations at each layer; {width} units per layer, n = inputs per unit"),
                  xaxis=dict(title="layer", dtick=1), yaxis=dict(title="std of activations (log scale)", type='log', exponentformat='power'),
                  legend=dict(x=0.02, y=0.02, bgcolor='rgba(255,255,255,0.85)'))


def plot_normalisation_effect(steps=40):
    """Unscaled features give a long, narrow cost valley; standardised features give a round bowl."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["Features on very different scales", "Standardised features"])
    for c, a, b, lr in [(1, 1.0, 25.0, 0.075), (2, 1.0, 1.4, 0.6)]:
        x = np.linspace(-3, 3, 200); y = np.linspace(-3, 3, 200)
        gx, gy = np.meshgrid(x, y)
        fig.add_trace(go.Contour(x=x, y=y, z=0.5 * (a * gx ** 2 + b * gy ** 2), colorscale='Greys', showscale=False,
                                 contours=dict(coloring='lines'), ncontours=20, hoverinfo='skip'), row=1, col=c)
        p, path = np.array([-2.8, 2.2]), []
        for _ in range(steps):
            path.append(p.copy()); p = p - lr * np.array([a * p[0], b * p[1]])
        P = np.array(path)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', line=dict(color=PALETTE[3], width=2.5), marker=dict(size=5),
                                 showlegend=False), row=1, col=c)
        fig.update_xaxes(range=[-3, 3], title_text="weight 1", row=1, col=c)
        fig.update_yaxes(range=[-3, 3], scaleanchor=f"x{'' if c == 1 else c}", row=1, col=c)
    return _style(fig, title=_title(f"Why normalise the inputs? {steps} gradient descent steps on each cost surface",
                                    "With unscaled features the largest stable learning rate is tiny along the flat direction, so progress crawls"))


def lr_range_test(lrs=None, seed=0):
    from .neural_network_engine import MLP
    from sklearn.datasets import make_moons
    X, y = make_moons(400, noise=0.2, random_state=seed)
    lrs = np.logspace(-4, 1.3, 40) if lrs is None else lrs
    losses = []
    for lr in lrs:
        m = MLP([2, 32, 32, 1], activation="relu", output="sigmoid", seed=seed)
        h = m.fit(X, y, epochs=5, lr=lr, batch_size=32, seed=seed)
        losses.append(h["loss"][-1] if np.isfinite(h["loss"][-1]) else np.nan)
    return np.array(lrs), np.array(losses)


def plot_lr_range_test():
    lrs, losses = lr_range_test()
    losses = np.where(np.isnan(losses) | (losses > 3), 3, losses)
    best = lrs[int(np.nanargmin(losses))]
    fig = go.Figure(go.Scatter(x=lrs, y=losses, mode='lines+markers', line=dict(color=PALETTE[0], width=3)))
    fig.add_vline(x=best, line_dash='dash', line_color=PALETTE[1], annotation_text=f"lowest loss at η ≈ {best:.2g}", annotation_position='top left')
    return _style(fig, title=_title("A learning-rate range test",
                                    "Train briefly (5 epochs) at each learning rate and plot the loss. Too small: nothing happens. Too large: training blows up."),
                  xaxis=dict(title="learning rate η (log scale)", type='log'), yaxis=dict(title="training loss after 5 epochs", range=[0, 3.1]))


# ==========================================
# OPTIMISERS
# ==========================================
def _cost(p):
    """An elongated, slightly curved valley (scaled Rosenbrock-like)."""
    x, y = p
    return 0.5 * x ** 2 + 5 * (y - 0.3 * x ** 2) ** 2


def _grad(p):
    x, y = p
    return np.array([x - 6 * x * (y - 0.3 * x ** 2), 10 * (y - 0.3 * x ** 2)])


DEFAULT_LR = {"SGD": 0.08, "Momentum": 0.04, "Nesterov": 0.04, "Adagrad": 0.5, "RMSProp": 0.08, "Adam": 0.3}   # best of a grid search per method


def run_optimiser(name, steps=80, start=(-3.0, 3.5), lr=None):
    lr = DEFAULT_LR[name] if lr is None else lr
    p = np.array(start, dtype=float)
    v = np.zeros(2); s = np.zeros(2); m = np.zeros(2)
    path = [p.copy()]
    for t in range(1, steps + 1):
        if name == "SGD":
            p = p - lr * _grad(p)
        elif name == "Momentum":
            v = 0.9 * v - lr * _grad(p); p = p + v
        elif name == "Nesterov":
            g = _grad(p + 0.9 * v); v = 0.9 * v - lr * g; p = p + v
        elif name == "Adagrad":
            g = _grad(p); s += g ** 2; p = p - lr * g / (np.sqrt(s) + 1e-8)
        elif name == "RMSProp":
            g = _grad(p); s = 0.9 * s + 0.1 * g ** 2; p = p - lr * g / (np.sqrt(s) + 1e-8)
        elif name == "Adam":
            g = _grad(p); m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g ** 2
            mh, sh = m / (1 - 0.9 ** t), s / (1 - 0.999 ** t)
            p = p - lr * mh / (np.sqrt(sh) + 1e-8)
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e3:
            break
        path.append(p.copy())
    return np.array(path)


OPTIMISERS = ["SGD", "Momentum", "Nesterov", "Adagrad", "RMSProp", "Adam"]


def plot_optimiser_paths(steps=80):
    x = np.linspace(-3.5, 3.5, 220); y = np.linspace(-1.5, 4.5, 220)
    gx, gy = np.meshgrid(x, y)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.08,
                        subplot_titles=["Paths on a curved valley (minimum at the star)", "Cost per step"])
    fig.add_trace(go.Contour(x=x, y=y, z=np.log1p(_cost((gx, gy))), colorscale='Greys', showscale=False,
                             contours=dict(coloring='lines'), ncontours=25, hoverinfo='skip'), row=1, col=1)
    for name, col in zip(OPTIMISERS, PALETTE):
        P = run_optimiser(name, steps)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', marker=dict(size=3), line=dict(color=col, width=2.5),
                                 name=name, legendgroup=name), row=1, col=1)
        fig.add_trace(go.Scatter(x=np.arange(len(P)), y=[_cost(q) for q in P], line=dict(color=col, width=2.5), showlegend=False,
                                 legendgroup=name), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', marker=dict(symbol='star', size=16, color='black'), showlegend=False), row=1, col=1)
    fig.update_xaxes(title_text="w₁", range=[-3.5, 3.5], row=1, col=1)
    fig.update_yaxes(title_text="w₂", range=[-1.5, 4.5], row=1, col=1)
    fig.update_xaxes(title_text="step", row=1, col=2)
    fig.update_yaxes(title_text="cost (log scale)", type='log', row=1, col=2)
    return _style(fig, title=_title(f"Six optimisers, {steps} steps each, same starting point",
                                    "Each learning rate is the best of a grid search. Adagrad stalls because its steps keep shrinking. On real networks the ranking depends on the problem."),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


# ---------- Figures for the optimiser algorithms ----------
def plot_gd_variants(updates=40, seed=0):
    """Full-batch, mini-batch and stochastic gradient descent on linear-regression loss contours, same number of updates."""
    rng = np.random.RandomState(seed)
    n = 200
    x = rng.uniform(-1, 3, n)
    y = 1.5 + 2.0 * x + rng.randn(n) * 0.8
    X = np.c_[np.ones(n), x]
    loss = lambda w: np.mean((X @ w - y) ** 2)
    w0 = np.linspace(-3, 5, 160); w1 = np.linspace(-1.5, 4.5, 160)
    G0, G1 = np.meshgrid(w0, w1)
    Z = np.array([[loss(np.array([a, b])) for a in w0] for b in w1])
    fig = go.Figure(go.Contour(x=w0, y=w1, z=np.log(Z), colorscale='Greys', showscale=False, contours=dict(coloring='lines'),
                               ncontours=22, hoverinfo='skip'))
    for bs, lr, col, name in [(n, 0.08, PALETTE[0], "full batch (200 examples per step)"), (16, 0.08, PALETTE[1], "mini-batch (16 per step)"),
                              (1, 0.04, PALETTE[3], "stochastic (1 per step)")]:
        w = np.array([-2.5, -1.0]); path = [w.copy()]
        order = np.concatenate([rng.permutation(n) for _ in range(updates * bs // n + 2)])
        for k in range(updates):
            bi = order[k * bs:(k + 1) * bs]
            g = 2 * X[bi].T @ (X[bi] @ w - y[bi]) / len(bi)
            w = w - lr * g; path.append(w.copy())
        P = np.array(path)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', marker=dict(size=4), line=dict(color=col, width=2.5), name=name))
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    fig.add_trace(go.Scatter(x=[best[0]], y=[best[1]], mode='markers', marker=dict(symbol='star', size=16, color='black'), name="least-squares solution"))
    return _style(fig, title=_title(f"{updates} updates each: how many examples per gradient estimate?",
                                    "Fitting a straight line y = w₀ + w₁x to 200 points. Noisier gradients make a wobblier path, but each step is far cheaper."),
                  xaxis=dict(title="intercept w₀", range=[-3, 5]), yaxis=dict(title="slope w₁", range=[-1.5, 4.5]),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def _valley_path(lr, beta=0.0, nesterov=False, steps=40, a=1.0, b=12.0, start=(-4.5, 1.6)):
    grad = lambda p: np.array([a * p[0], b * p[1]])
    p, v, path = np.array(start), np.zeros(2), []
    for _ in range(steps + 1):
        path.append(p.copy())
        g = grad(p + beta * v) if nesterov else grad(p)
        v = beta * v - lr * g
        p = p + v
    return np.array(path)


def plot_momentum_comparison(steps=40):
    x = np.linspace(-5, 1.5, 200); y = np.linspace(-2, 2, 200)
    gx, gy = np.meshgrid(x, y)
    fig = go.Figure(go.Contour(x=x, y=y, z=0.5 * (gx ** 2 + 12 * gy ** 2), colorscale='Greys', showscale=False,
                               contours=dict(coloring='lines'), ncontours=22, hoverinfo='skip'))
    for lr, beta, nest, col, name in [(0.15, 0.0, False, PALETTE[3], "SGD (η = 0.15): zig-zags across the valley"),
                                      (0.03, 0.9, False, PALETTE[1], "momentum (η = 0.03, β = 0.9): overshoots, then settles"),
                                      (0.03, 0.9, True, PALETTE[0], "Nesterov (η = 0.03, β = 0.9): brakes earlier")]:
        P = _valley_path(lr, beta, nest, steps)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode='lines+markers', marker=dict(size=5), line=dict(color=col, width=2.5), name=name))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', marker=dict(symbol='star', size=16, color='black'), showlegend=False))
    return _style(fig, title=_title(f"{steps} steps on a long, narrow valley"),
                  xaxis=dict(title="w₁", range=[-5, 1.5]), yaxis=dict(title="w₂", range=[-2, 2]),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'), margin=dict(t=70))


def _arrow(fig, x0, y0, x1, y1, color, text=None, row=1, col=1, dash=False, tx=0, ty=0):
    xr = 'x' if col == 1 else f'x{col}'
    yr = 'y' if col == 1 else f'y{col}'
    fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref=xr, yref=yr, axref=xr, ayref=yr, showarrow=True, arrowhead=3,
                       arrowsize=1.4, arrowwidth=3, arrowcolor=color, text="")
    if text:
        fig.add_annotation(x=(x0 + x1) / 2 + tx, y=(y0 + y1) / 2 + ty, xref=xr, yref=yr, text=text, showarrow=False,
                           font=dict(size=14, color=color), bgcolor='rgba(255,255,255,0.85)')


def plot_nesterov_vectors():
    """Labelled vector picture: classical momentum vs Nesterov's look-ahead step."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["Classical momentum", "Nesterov momentum"])
    w = (0.0, 0.0)
    v = (3.0, 1.2)            # previous velocity (scaled by β)
    g_here = (0.2, -1.2)      # −η∇C at the current point
    g_ahead = (-0.5, -0.9)    # −η∇C at the look-ahead point
    # classical
    _arrow(fig, *w, w[0] + g_here[0], w[1] + g_here[1], PALETTE[3], "−η∇C(w)<br>gradient here", 1, 1, tx=-0.7)
    _arrow(fig, *w, *v, PALETTE[2], "βv: momentum", 1, 1, ty=0.35)
    _arrow(fig, *w, v[0] + g_here[0], v[1] + g_here[1], PALETTE[1], "update", 1, 1, ty=-0.35)
    # Nesterov
    _arrow(fig, *w, *v, PALETTE[2], "1. jump: βv", 1, 2, ty=0.35)
    _arrow(fig, *v, v[0] + g_ahead[0], v[1] + g_ahead[1], PALETTE[3], "2. gradient at the<br>look-ahead point", 1, 2, tx=1.0)
    _arrow(fig, *w, v[0] + g_ahead[0], v[1] + g_ahead[1], PALETTE[1], "3. update", 1, 2, ty=-0.35)
    for c in (1, 2):
        fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers+text', text=["w"], textposition='bottom left',
                                 marker=dict(size=12, color='black'), showlegend=False), row=1, col=c)
        fig.update_xaxes(visible=False, range=[-1.5, 4.5], row=1, col=c)
        fig.update_yaxes(visible=False, range=[-1.8, 2.0], row=1, col=c)
    return _style(fig, title=_title("Where is the gradient measured?",
                                    "Nesterov first moves along the momentum, then corrects using the slope where it is about to land"),
                  margin=dict(t=110, b=10))


def plot_effective_learning_rates(steps=300, seed=0):
    """Per-weight effective learning rate η/√s for a frequently and a rarely active feature."""
    rng = np.random.RandomState(seed)
    g_freq = 1.0 + 0.3 * rng.randn(steps)
    g_rare = np.where(rng.rand(steps) < 0.05, 1.0, 0.0)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["Adagrad: η / √(sum of all past g²)", "RMSProp: η / √(decaying average of g²)"])
    for c, method in [(1, "adagrad"), (2, "rmsprop")]:
        for g, name, col in [(g_freq, "frequent feature (gradient at every step)", PALETTE[0]),
                             (g_rare, "rare feature (gradient at 5% of steps)", PALETTE[3])]:
            s, eff = 0.0, []
            for gt in g:
                s = s + gt ** 2 if method == "adagrad" else 0.9 * s + 0.1 * gt ** 2
                eff.append(0.1 / (np.sqrt(s) + 1e-3))
            fig.add_trace(go.Scatter(x=np.arange(1, steps + 1), y=eff, line=dict(color=col, width=2.5), name=name, showlegend=c == 1), row=1, col=c)
        fig.update_yaxes(type='log', title_text="effective learning rate" if c == 1 else None, row=1, col=c)
        fig.update_xaxes(title_text="step", row=1, col=c)
    return _style(fig, title=_title("Each weight gets its own step size",
                                    "Both give the rare feature larger steps. Adagrad's steps only ever shrink. RMSProp forgets old gradients: steady for the frequent feature, and large again for the rare one after quiet spells."),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def plot_adam_bias_correction(steps=60, seed=0):
    rng = np.random.RandomState(seed)
    g = 0.5 + 0.2 * rng.randn(steps)
    b1, b2 = 0.9, 0.999
    m = s = 0.0
    M, Mh, R, Rh = [], [], [], []
    for t, gt in enumerate(g, start=1):
        m = b1 * m + (1 - b1) * gt; s = b2 * s + (1 - b2) * gt ** 2
        mh, sh = m / (1 - b1 ** t), s / (1 - b2 ** t)
        M.append(m); Mh.append(mh); R.append(m / (np.sqrt(s) + 1e-8)); Rh.append(mh / (np.sqrt(sh) + 1e-8))
    t = np.arange(1, steps + 1)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=["First moment: average gradient", "Step size m / √s (in units of η)"])
    fig.add_trace(go.Scatter(x=t, y=g, mode='markers', marker=dict(color='#94A3B8', size=5), name="gradients g_t"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=M, line=dict(color=PALETTE[3], width=3), name="without bias correction"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=Mh, line=dict(color=PALETTE[1], width=3), name="with bias correction"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=R, line=dict(color=PALETTE[3], width=3), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=Rh, line=dict(color=PALETTE[1], width=3), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="step t", row=1, col=1); fig.update_xaxes(title_text="step t", row=1, col=2)
    fig.update_yaxes(type='log', row=1, col=2)
    return _style(fig, title=_title("Adam's bias correction",
                                    "m and s start at zero. Uncorrected, m is too small at first and s far too small (β₂ = 0.999), so early steps come out the wrong size."),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def plot_lr_schedules(epochs=100, base=1e-3):
    e = np.arange(epochs)
    step = base * np.where(e < 50, 1, np.where(e < 75, 0.1, 0.01))
    cosine = base * 0.5 * (1 + np.cos(np.pi * e / epochs))
    warm = np.where(e < 5, base * (e + 1) / 5, base * 0.5 * (1 + np.cos(np.pi * (e - 5) / (epochs - 5))))
    fig = go.Figure()
    for y, name, col in [(np.full(epochs, base), "constant", '#94A3B8'), (step, "step decay (÷10 at epochs 50 and 75)", PALETTE[0]),
                         (cosine, "cosine decay", PALETTE[1]), (warm, "linear warm-up (5 epochs) + cosine", PALETTE[3])]:
        fig.add_trace(go.Scatter(x=e, y=y, line=dict(color=col, width=3, shape='hv' if 'step' in name else 'linear'), name=name))
    return _style(fig, title=_title("Learning-rate schedules", "Large steps early to make progress, small steps late to settle into a minimum"),
                  xaxis_title="epoch", yaxis=dict(title="learning rate η", tickformat='.0e'),
                  legend=dict(x=0.55, y=0.98, bgcolor='rgba(255,255,255,0.85)'))
