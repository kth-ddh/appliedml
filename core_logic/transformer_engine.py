"""
Transformer engine: scaled dot-product attention, masking, multi-head bookkeeping, positional encodings
(sinusoidal and rotary), sampling temperature, byte-pair-encoding tokenisation, parameter counts and scaling laws.

Plain numpy so every step is visible. Used by slides/transformers.qmd.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]
BLUES = [[0, 'white'], [1, '#4F46E5']]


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


def softmax(z, axis=-1, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - np.nanmax(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.nansum(e, axis=axis, keepdims=True)


def attention(Q, K, V, causal=False):
    d = Q.shape[-1]
    S = Q @ K.T / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones_like(S)) == 1, S, -np.inf)
    A = softmax(S, axis=-1)
    return A @ V, A, S


# ==========================================
# ATTENTION, STEP BY STEP
# ==========================================
def _heat(fig, M, labels_x, labels_y, row, col, fmt="{:.2f}", scale=BLUES, zmin=None, zmax=None, size=12):
    txt = [[("−∞" if np.isneginf(v) else fmt.format(v)) for v in r] for r in M]
    Z = np.where(np.isneginf(M), np.nan, M)
    fig.add_trace(go.Heatmap(z=Z, x=labels_x, y=labels_y, colorscale=scale, showscale=False, zmin=zmin, zmax=zmax,
                             text=txt, texttemplate="%{text}", textfont=dict(size=size), xgap=2, ygap=2, hoverinfo='skip'), row=row, col=col)
    fig.update_yaxes(autorange='reversed', row=row, col=col)


def plot_attention_steps(seed=3):
    """Scores, masked scores, softmax weights and the output, for a 5-token sentence."""
    toks = ["the", "runner", "drinks", "cold", "water"]
    rng = np.random.RandomState(seed)
    d = 4
    X = rng.randn(5, 8)
    Wq, Wk, Wv = rng.randn(8, d) * 0.6, rng.randn(8, d) * 0.6, rng.randn(8, d) * 0.6
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(d)
    Sm = np.where(np.tril(np.ones_like(S)) == 1, S, -np.inf)
    A = softmax(Sm, axis=-1)
    O = A @ V
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.05, column_widths=[0.27, 0.27, 0.27, 0.19],
                        subplot_titles=["1. Scores QKᵀ / √d", "2. Causal mask: no peeking ahead", "3. Softmax: each row sums to 1",
                                        "4. Output = weights × V"])
    _heat(fig, S, toks, toks, 1, 1, scale=[[0, '#FCA5A5'], [0.5, 'white'], [1, '#93C5FD']], zmin=-np.abs(S).max(), zmax=np.abs(S).max())
    _heat(fig, Sm, toks, toks, 1, 2, scale=[[0, '#FCA5A5'], [0.5, 'white'], [1, '#93C5FD']], zmin=-np.abs(S).max(), zmax=np.abs(S).max())
    _heat(fig, A, toks, toks, 1, 3, zmin=0, zmax=1)
    _heat(fig, O, [f"dim {i + 1}" for i in range(d)], toks, 1, 4, scale=[[0, '#FCA5A5'], [0.5, 'white'], [1, '#93C5FD']],
          zmin=-np.abs(O).max(), zmax=np.abs(O).max())
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="key (attended to)", row=1, col=c)
    fig.update_yaxes(title_text="query (updating)", row=1, col=1)
    return _style(fig, title=_title("Scaled dot-product attention with a causal mask, on a 5-token sentence",
                                    "Random weights, d = 4. Row i shows how token i gathers information from tokens 1 … i."),
                  margin=dict(t=110, b=20))


def plot_pronoun_attention():
    """Hand-built queries and keys: 'it' attends to the animal or the road depending on the last word."""
    feats = ["animate", "inanimate", "pronoun", "tired", "wide"]
    lex = {"the": [0, 0, 0, 0, 0], "chicken": [1, 0, 0, 0, 0], "didn't": [0, 0, 0, 0, 0], "cross": [0, 0, 0, 0, 0],
           "road": [0, 1, 0, 0, 0], "because": [0, 0, 0, 0, 0], "it": [0, 0, 1, 0, 0], "was": [0, 0, 0, 0, 0],
           "too": [0, 0, 0, 0, 0], "tired": [0, 0, 0, 1, 0], "wide": [0, 0, 0, 0, 1]}
    # key: what kind of thing am I?  query of 'it': what kind of thing am I looking for, given the context word
    Wk = np.zeros((5, 2)); Wk[0, 0] = 1; Wk[1, 1] = 1
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.28,
                        subplot_titles=["“… because it was too tired”", "“… because it was too wide”"])
    for r, last in enumerate(["tired", "wide"], start=1):
        toks = ["the", "chicken", "didn't", "cross", "the", "road", "because", "it", "was", "too", last]
        X = np.array([lex[t] for t in toks], dtype=float)
        # the query for 'it' is built from its own features plus a summary of the sentence (here: the adjective)
        ctx = X.sum(axis=0)
        q_it = 4 * np.array([ctx[3], ctx[4]])          # tired -> look for animate, wide -> look for inanimate
        K = X @ Wk
        scores = K @ q_it / np.sqrt(2)
        w = softmax(scores)
        fig.add_trace(go.Heatmap(z=[w], x=list(range(len(toks))), y=["it →"],
                                 colorscale=BLUES, zmin=0, zmax=1, showscale=False, text=[[f"{v:.2f}" for v in w]],
                                 texttemplate="%{text}", textfont=dict(size=14), xgap=3, hoverinfo='skip'), row=r, col=1)
        fig.update_xaxes(tickvals=list(range(len(toks))), ticktext=toks, tickfont=dict(size=15), row=r, col=1)
    return _style(fig, title=_title("Which word does “it” refer to? Attention weights of the token “it”",
                                    "Toy example with hand-set weights: the query asks for an animate thing when the sentence says tired, an inanimate one when it says wide"),
                  margin=dict(t=110, b=10))


def plot_scaling_by_sqrt_d(dims=(4, 16, 64, 256, 1024), n=10, trials=400, seed=0):
    """Why divide by √d: unscaled dot products grow with d and push softmax towards a one-hot."""
    rng = np.random.RandomState(seed)
    out = {"unscaled": [], "scaled": []}
    for d in dims:
        mx_u, mx_s = [], []
        for _ in range(trials):
            q, K = rng.randn(d), rng.randn(n, d)
            s = K @ q
            mx_u.append(softmax(s).max()); mx_s.append(softmax(s / np.sqrt(d)).max())
        out["unscaled"].append(np.mean(mx_u)); out["scaled"].append(np.mean(mx_s))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(dims), y=out["unscaled"], mode='lines+markers', name="softmax(q·k)", line=dict(color=PALETTE[3], width=3)))
    fig.add_trace(go.Scatter(x=list(dims), y=out["scaled"], mode='lines+markers', name="softmax(q·k / √d)", line=dict(color=PALETTE[1], width=3)))
    fig.add_hline(y=1 / n, line_dash='dot', line_color='gray', annotation_text="uniform over 10 keys", annotation_position='bottom right')
    return _style(fig, title=_title("Why the √d? Largest attention weight among 10 random keys",
                                    "Dot products of random d-dimensional vectors have variance d. Unscaled, the softmax saturates and its gradients vanish."),
                  xaxis=dict(title="dimension d of queries and keys", type='log'), yaxis=dict(title="largest attention weight", range=[0, 1.05]),
                  legend=dict(x=0.02, y=0.6, bgcolor='rgba(255,255,255,0.85)'))


# ==========================================
# POSITION
# ==========================================
def sinusoidal_pe(T=64, d=64):
    pos = np.arange(T)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / (10000 ** (2 * i / d))
    pe = np.zeros((T, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe


def plot_positional_encoding(T=64, d=64):
    pe = sinusoidal_pe(T, d)
    sim = pe @ pe[20]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42], horizontal_spacing=0.1,
                        subplot_titles=[f"Sinusoidal encodings: {T} positions × {d} dimensions", "Similarity of each position to position 20"])
    fig.add_trace(go.Heatmap(z=pe, colorscale='RdBu', zmid=0, showscale=False, hoverinfo='skip'), row=1, col=1)
    fig.update_yaxes(autorange='reversed', title_text="position in the sequence", row=1, col=1)
    fig.update_xaxes(title_text="dimension (low → high: fast → slow waves)", row=1, col=1)
    fig.add_trace(go.Scatter(x=np.arange(T), y=sim, line=dict(color=PALETTE[0], width=3), showlegend=False), row=1, col=2)
    fig.add_vline(x=20, line_dash='dot', line_color='gray', row=1, col=2)
    fig.update_xaxes(title_text="position", row=1, col=2); fig.update_yaxes(title_text="dot product", row=1, col=2)
    return _style(fig, title=_title("Telling the model where each token is",
                                    "Each position gets a unique pattern of sine and cosine waves of different frequencies; nearby positions get similar patterns"))


def plot_rope(theta=0.45):
    """Rotary embeddings: rotate each 2-D pair of query/key dimensions by an angle proportional to the position."""
    q0, k0 = np.array([1.0, 0.25]), np.array([0.8, 0.6])
    rot = lambda v, p: np.array([[np.cos(p * theta), -np.sin(p * theta)], [np.sin(p * theta), np.cos(p * theta)]]) @ v
    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55], horizontal_spacing=0.1,
                        subplot_titles=["The same query and key at two pairs of positions", "q·k depends only on the distance m − n"])
    for (m, n), col in [((2, 1), PALETTE[0]), ((6, 5), PALETTE[3])]:
        q, k = rot(q0, m), rot(k0, n)
        for v, name, dash in [(q, f"query at position {m}", None), (k, f"key at position {n}", 'dot')]:
            fig.add_trace(go.Scatter(x=[0, v[0]], y=[0, v[1]], mode='lines+markers', line=dict(color=col, width=4, dash=dash),
                                     marker=dict(size=[0, 10]), name=name), row=1, col=1)
    offsets = np.arange(-8, 9)
    for start, col in [(0, PALETTE[0]), (10, PALETTE[3]), (30, PALETTE[1])]:
        vals = [rot(q0, start + o) @ rot(k0, start) for o in offsets]
        fig.add_trace(go.Scatter(x=offsets, y=vals, mode='lines+markers', line=dict(color=col, width=2.5), name=f"key at position {start}"), row=1, col=2)
    fig.update_xaxes(range=[-1.3, 1.3], row=1, col=1); fig.update_yaxes(range=[-1.3, 1.3], scaleanchor='x', row=1, col=1)
    fig.update_xaxes(title_text="relative position m − n", row=1, col=2); fig.update_yaxes(title_text="q·k", row=1, col=2)
    return _style(fig, title=_title("Rotary position embeddings (RoPE)",
                                    "Rotating by position makes the attention score depend on how far apart two tokens are, not on where they are: the three curves coincide"),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


# ==========================================
# TOKENS AND OUTPUTS
# ==========================================
def train_bpe(words, n_merges=30):
    """Byte-pair encoding: start from characters and repeatedly merge the most frequent adjacent pair."""
    vocab = {tuple(w) + ("_",): c for w, c in words.items()}
    merges = []
    for _ in range(n_merges):
        pairs = {}
        for sym, c in vocab.items():
            for a, b in zip(sym[:-1], sym[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + c
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append((best, pairs[best]))
        new = {}
        for sym, c in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new[tuple(out)] = c
        vocab = new
    return merges


def bpe_tokenize(word, merges):
    sym = list(word) + ["_"]
    for (a, b), _ in merges:
        i, out = 0, []
        while i < len(sym):
            if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(sym[i]); i += 1
        sym = out
    return sym


BPE_CORPUS = {"train": 40, "training": 35, "trained": 20, "trainer": 10, "run": 40, "running": 30, "runner": 25, "runners": 15,
              "heart": 30, "heartbeat": 8, "rate": 30, "rates": 10, "cardio": 12, "cardiology": 6, "cardiologist": 4,
              "test": 25, "testing": 15, "tested": 12, "rest": 20, "resting": 15}


def plot_bpe(n_merges=40):
    merges = train_bpe(BPE_CORPUS, n_merges)
    words = ["training", "runners", "heartbeat", "cardiologist", "retrained", "restingrate", "tachycardia"]
    rows = [[w, "  |  ".join(t.replace("_", "␣") for t in bpe_tokenize(w, merges))] for w in words]
    first = ", ".join(f"{a}+{b}" .replace("_", "␣") for (a, b), _ in merges[:12])
    fig = go.Figure(go.Table(columnwidth=[1.2, 4],
                             header=dict(values=["<b>Word</b>", f"<b>Tokens after {n_merges} merges</b>"], fill_color='#EEF2FF',
                                         font=dict(size=17), height=40, align='left'),
                             cells=dict(values=list(map(list, zip(*rows))), font=dict(size=17), height=40, align='left')))
    return _style(fig, title=_title("Byte-pair encoding learned from a tiny sports and medicine vocabulary",
                                    f"First merges: {first} …   (␣ marks the end of a word)"), margin=dict(t=100, b=10))


def plot_temperature(Ts=(0.5, 1.0, 2.0)):
    words = ["water", "juice", "coffee", "milk", "tea", "beer", "rain", "sand"]
    logits = np.array([3.2, 2.4, 1.9, 1.6, 1.2, 0.3, -0.5, -1.5])
    fig = make_subplots(rows=1, cols=len(Ts), horizontal_spacing=0.05, subplot_titles=[f"temperature T = {T}" for T in Ts])
    for c, T in enumerate(Ts, start=1):
        p = softmax(logits, T=T)
        fig.add_trace(go.Bar(x=words, y=p, marker_color=PALETTE[[3, 0, 1][c - 1]], text=[f"{v:.2f}" for v in p], textposition='outside',
                             showlegend=False), row=1, col=c)
        fig.update_yaxes(range=[0, 1.05], row=1, col=c)
    fig.update_yaxes(title_text="probability of next token", row=1, col=1)
    return _style(fig, title=_title("“After the race, the runner drank a glass of …”: sampling the next token",
                                    "p = softmax(logits / T). Low T: nearly always the top choice. High T: more varied, and more often wrong."))


def gpt2_parameters(d=768, layers=12, vocab=50257, ctx=1024):
    emb = vocab * d + ctx * d
    attn = 4 * d * d + 4 * d
    mlp = 2 * 4 * d * d + 4 * d + d
    norms = 2 * 2 * d
    return dict(embeddings=emb, attention=layers * attn, mlp=layers * mlp, layernorm=layers * norms + 2 * d)


def plot_parameter_breakdown():
    p = gpt2_parameters()
    total = sum(p.values())
    names = {"embeddings": "token + position embeddings", "attention": "attention (Q, K, V, output) × 12 layers",
             "mlp": "MLP blocks × 12 layers", "layernorm": "layer norms"}
    fig = go.Figure(go.Bar(y=[names[k] for k in p], x=[v / 1e6 for v in p.values()], orientation='h',
                           marker_color=[PALETTE[2], PALETTE[0], PALETTE[1], '#94A3B8'],
                           text=[f"{v / 1e6:.1f} M ({v / total:.0%})" for v in p.values()], textposition='outside'))
    fig.update_yaxes(autorange='reversed')
    return _style(fig, title=_title(f"Where the parameters are: GPT-2 small, {total / 1e6:.0f} million in total",
                                    "12 layers, model width d = 768, 12 heads, vocabulary 50,257, context 1,024 tokens. Each MLP holds twice the weights of the attention in its layer."),
                  xaxis=dict(title="millions of parameters", range=[0, max(p.values()) / 1e6 * 1.35]), margin=dict(t=110, l=20))


def plot_attention_cost(lengths=(512, 2048, 8192, 32768, 131072)):
    mem = [n * n * 2 / 2 ** 20 for n in lengths]     # one fp16 n×n score matrix, in MiB
    fig = go.Figure(go.Bar(x=[f"{n:,}" for n in lengths], y=mem, marker_color=PALETTE[0],
                           text=[f"{m:,.1f} MiB" if m < 1024 else f"{m / 1024:,.0f} GiB" for m in mem], textposition='outside'))
    return _style(fig, title=_title("Attention compares every token with every other: cost grows with n²",
                                    "Memory for one n × n attention matrix (one head, one layer, 16-bit numbers). Long-context models need tricks such as FlashAttention."),
                  xaxis_title="context length n (tokens)", yaxis=dict(title="memory (MiB, log scale)", type='log', range=[-0.5, 5.5]))


def plot_scaling_law():
    """Kaplan et al. (2020): test loss vs non-embedding parameters, L(N) = (N_c / N)^alpha."""
    N = np.logspace(5, 11.5, 100)
    L = (8.8e13 / N) ** 0.076
    fig = go.Figure(go.Scatter(x=N, y=L, line=dict(color=PALETTE[0], width=3), name="L(N) = (N_c / N)^0.076"))
    for n, name in [(1.24e8, "GPT-2 small"), (1.5e9, "GPT-2 XL"), (1.75e11, "GPT-3")]:
        fig.add_trace(go.Scatter(x=[n], y=[(8.8e13 / n) ** 0.076], mode='markers+text', text=[name], textposition='top right',
                                 marker=dict(size=11, color=PALETTE[3]), showlegend=False))
    return _style(fig, title=_title("Scaling laws: loss falls as a power law in model size",
                                    "Fitted curve from Kaplan et al. (2020), with enough data and compute for each size; GPT models placed by parameter count for orientation"),
                  xaxis=dict(title="parameters N (log scale)", type='log'), yaxis=dict(title="test loss (nats per token, log scale)", type='log'),
                  legend=dict(x=0.6, y=0.95))
