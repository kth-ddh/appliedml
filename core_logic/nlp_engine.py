"""
NLP engine: text preprocessing, the vector space model with tf-idf, retrieval evaluation, and word embeddings
(co-occurrence + SVD, and skip-gram with negative sampling) in plain numpy / scikit-learn.

Used by slides/ir_nlp.qmd.
"""
import re
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.decomposition import PCA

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
# A SMALL DOCUMENT COLLECTION
# ==========================================
DOCS = [
    "Runners who train at altitude increase their red blood cell count.",
    "Altitude training improves endurance performance in elite runners.",
    "Heart rate variability is used to monitor training load in athletes.",
    "Patients with heart failure have reduced heart rate variability.",
    "Blood pressure medication reduces the risk of a heart attack.",
    "Elite cyclists monitor their power output and heart rate during training.",
    "A low red blood cell count can indicate anaemia in patients.",
    "Concussion in football players requires careful medical monitoring.",
]
QUERY = "monitoring heart rate in athletes"
RELEVANT = {2, 5, 7}          # judged relevant to the query (0-based)


def simple_stem(word):
    """A tiny suffix-stripping stemmer in the spirit of Porter's first steps (for illustration only)."""
    for suf, rep in [("sses", "ss"), ("ies", "i"), ("ational", "ate"), ("ization", "ize"), ("ing", ""), ("ed", ""),
                     ("ment", ""), ("ers", "er"), ("s", "")]:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: len(word) - len(suf)] + rep
    return word


def preprocess(text, stem=True):
    tokens = re.findall(r"[A-Za-z]+", text)
    lower = [t.lower() for t in tokens]
    nostop = [t for t in lower if t not in ENGLISH_STOP_WORDS]
    return dict(tokens=tokens, lower=lower, nostop=nostop, stems=[simple_stem(t) for t in nostop] if stem else nostop)


def plot_preprocessing(text="Elite cyclists monitor their power output and heart rate during training."):
    p = preprocess(text)
    steps = [("Raw text", text), ("Tokenise", " | ".join(p["tokens"])), ("Lower-case", " | ".join(p["lower"])),
             ("Remove stop words", " | ".join(p["nostop"])), ("Stem", " | ".join(p["stems"]))]
    fig = go.Figure(go.Table(columnwidth=[1, 5],
                             header=dict(values=["<b>Step</b>", "<b>Result</b>"], fill_color='#EEF2FF', font=dict(size=17), height=40, align='left'),
                             cells=dict(values=[[s[0] for s in steps], [s[1] for s in steps]], font=dict(size=17), height=46, align='left',
                                        fill_color=[['white', '#F9FAFB'] * 3])))
    return _style(fig, title=_title("From text to index terms", "Each step merges forms that should match, at the risk of merging some that should not"),
                  margin=dict(t=90, b=10))


def _analyzer(text):
    return preprocess(text)["stems"]


def tfidf_matrix(docs=DOCS):
    vec = TfidfVectorizer(analyzer=_analyzer, norm='l2', smooth_idf=True)
    X = vec.fit_transform(docs)
    return vec, X


def plot_tfidf_matrix(n_terms=18):
    vec, X = tfidf_matrix()
    terms = np.array(vec.get_feature_names_out())
    dfreq = np.asarray((X > 0).sum(axis=0)).ravel()
    order = np.argsort(-dfreq, kind='stable')[:n_terms]
    Z = X[:, order].toarray()
    fig = go.Figure(go.Heatmap(z=Z, x=[f"{terms[i]}<br>(df {dfreq[i]})" for i in order], y=[f"D{i + 1}" for i in range(Z.shape[0])],
                               colorscale=[[0, 'white'], [1, '#4F46E5']], showscale=True, colorbar=dict(title="tf-idf"),
                               text=np.where(Z > 0, np.round(Z, 2).astype(str), ""), texttemplate="%{text}", textfont=dict(size=11)))
    fig.update_yaxes(autorange='reversed')
    sparsity = 1 - X.nnz / (X.shape[0] * X.shape[1])
    return _style(fig, title=_title(f"The document–term matrix: {X.shape[0]} documents × {X.shape[1]} terms, {sparsity:.0%} zeros",
                                    "Showing the terms that appear in the most documents. Common terms (high df) get lower weights."),
                  margin=dict(t=110, b=40))


def plot_vector_space(query="heart rate and blood pressure"):
    """Documents and a query as vectors in a two-term space; similarity is the cosine of the angle."""
    terms = ["heart", "blood"]
    def vec(text):
        st = preprocess(text)["stems"]
        return np.array([st.count(t) for t in terms], dtype=float)
    groups = {}
    for i, d in enumerate(DOCS):
        v = vec(d)
        if v.sum() > 0:
            groups.setdefault(tuple(v), []).append(f"D{i + 1}")
    q = vec(query)
    fig = go.Figure()
    for v, names in groups.items():
        fig.add_annotation(x=v[0], y=v[1], ax=0, ay=0, xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=2,
                           arrowwidth=2.5, arrowcolor=PALETTE[0])
        cos = (np.array(v) @ q) / (np.linalg.norm(v) * np.linalg.norm(q))
        fig.add_annotation(x=v[0], y=v[1], text=f"{', '.join(names)} (cos {cos:.2f})", showarrow=False, xanchor='left', xshift=10,
                           yshift=12, font=dict(size=15, color=PALETTE[0]))
    fig.add_annotation(x=q[0] * 0.92, y=q[1] * 0.92, ax=0, ay=0, xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=2,
                       arrowwidth=5, arrowcolor=PALETTE[3], opacity=0.6)
    fig.add_annotation(x=q[0] * 0.5, y=q[1] * 0.5, text=f"query: “{query}”", showarrow=False, xanchor='left', xshift=12, yshift=-8,
                       font=dict(size=15, color=PALETTE[3]))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', marker=dict(size=8, color='black'), showlegend=False))
    return _style(fig, title=_title("Documents and queries are vectors in term space",
                                    "Axes: how often each term occurs (2 of the vocabulary's 39 dimensions). Same direction = similar content, whatever the length."),
                  xaxis=dict(title="count of 'heart'", range=[-0.2, 3.0], dtick=1), yaxis=dict(title="count of 'blood'", range=[-0.2, 1.5], dtick=1,
                                                                                            scaleanchor='x'))


def retrieval_scores(query=QUERY):
    vec, X = tfidf_matrix()
    q = vec.transform([query])
    return (X @ q.T).toarray().ravel()          # rows are L2-normalised, so this is the cosine similarity


def plot_retrieval(query=QUERY):
    """Rank the documents for a query. Precision/recall are shown only for the query with known relevance judgements."""
    s = retrieval_scores(query)
    order = np.argsort(-s)
    judged = query == QUERY
    rel = np.array([i in RELEVANT for i in order])
    labels = [f"D{i + 1}: {DOCS[i][:48]}…" for i in order]
    colors = [PALETTE[1] if r else '#CBD5E1' for r in rel] if judged else [PALETTE[0] if v > 0 else '#CBD5E1' for v in s[order]]
    if judged:
        fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.12,
                            subplot_titles=[f"Ranking for the query “{query}”", "Precision and recall in the top k"])
    else:
        fig = make_subplots(rows=1, cols=1, subplot_titles=[f"Ranking for the query “{query}”"])
    fig.add_trace(go.Bar(y=labels, x=s[order], orientation='h', marker_color=colors,
                         text=[f"{v:.2f}" for v in s[order]], textposition='outside', showlegend=False), row=1, col=1)
    fig.update_yaxes(autorange='reversed', row=1, col=1)
    fig.update_xaxes(title_text="cosine similarity (tf-idf)", range=[0, max(max(s), 0.05) * 1.25], row=1, col=1)
    if judged:
        k = np.arange(1, len(order) + 1)
        prec = np.cumsum(rel) / k
        rec = np.cumsum(rel) / len(RELEVANT)
        fig.add_trace(go.Scatter(x=k, y=prec, mode='lines+markers', name="precision@k", line=dict(color=PALETTE[0], width=3)), row=1, col=2)
        fig.add_trace(go.Scatter(x=k, y=rec, mode='lines+markers', name="recall@k", line=dict(color=PALETTE[3], width=3)), row=1, col=2)
        fig.update_xaxes(title_text="k (documents returned)", dtick=1, row=1, col=2)
        fig.update_yaxes(range=[0, 1.05], row=1, col=2)
        sub = "Green: documents a person judged relevant. D8 (monitoring football players) shares only 'monitor' with the query, so it ranks below D4, which is about patients."
    else:
        sub = "Documents sharing no terms with the query (after stemming and stop-word removal) score 0."
    return _style(fig, title=_title("Retrieval: rank documents by similarity to the query", sub),
                  legend=dict(x=0.75, y=0.15, bgcolor='rgba(255,255,255,0.85)'), margin=dict(t=110, l=20))


# ==========================================
# WORD EMBEDDINGS
# ==========================================
CATEGORIES = {
    "athletes": ["runner", "cyclist", "swimmer", "athlete"],
    "clinicians": ["doctor", "nurse", "physiotherapist", "surgeon"],
    "foods": ["rice", "pasta", "bread", "banana"],
    "drinks": ["water", "juice", "milk", "coffee"],
    "medicines": ["insulin", "aspirin", "ibuprofen", "antibiotics"],
    "sports": ["running", "cycling", "swimming", "rowing"],
}
CAT_OF = {w: c for c, ws in CATEGORIES.items() for w in ws}


def make_sentences(n=6000, seed=0):
    """Sentences from simple templates: who does what with which kinds of things."""
    rng = np.random.RandomState(seed)
    C = CATEGORIES
    pick = lambda c: C[c][rng.randint(len(C[c]))]
    templates = [
        lambda: ["the", pick("athletes"), "trains", "for", pick("sports")],
        lambda: ["the", pick("athletes"), "eats", pick("foods"), "after", pick("sports")],
        lambda: ["the", pick("athletes"), "drinks", pick("drinks"), "after", pick("sports")],
        lambda: ["the", pick("clinicians"), "prescribes", pick("medicines"), "to", "the", "patient"],
        lambda: ["the", "patient", "takes", pick("medicines"), "with", pick("drinks")],
        lambda: ["the", pick("clinicians"), "examines", "the", pick("athletes")],
        lambda: ["patients", "eat", pick("foods"), "and", "drink", pick("drinks")],
        lambda: ["the", pick("clinicians"), "recommends", pick("sports"), "and", pick("foods")],
    ]
    return [templates[rng.randint(len(templates))]() for _ in range(n)]


def skipgram_pairs(sentences, vocab, window=2):
    idx = {w: i for i, w in enumerate(vocab)}
    pairs = []
    for s in sentences:
        ids = [idx[w] for w in s]
        for i, c in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    pairs.append((c, ids[j]))
    return np.array(pairs)


def train_skipgram(sentences=None, dim=16, window=2, neg=5, epochs=4, lr=0.2, batch=256, seed=0):
    """Skip-gram with negative sampling (Mikolov et al., 2013) with two embedding matrices, trained by mini-batch SGD.
    Each word's gradient is averaged over its occurrences in the batch, so training is stable for any window size."""
    sentences = sentences or make_sentences(seed=seed)
    counts = {}
    for s in sentences:
        for w in s:
            counts[w] = counts.get(w, 0) + 1
    vocab = sorted(counts, key=lambda w: -counts[w])
    freq = np.array([counts[w] for w in vocab], dtype=float) ** 0.75
    freq /= freq.sum()
    pairs = skipgram_pairs(sentences, vocab, window)
    rng = np.random.RandomState(seed)
    V = len(vocab)
    W_in = (rng.rand(V, dim) - 0.5) / dim        # embedding matrix (target words)
    W_out = np.zeros((V, dim))                   # context matrix
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    losses = []
    for ep in range(epochs):
        rng.shuffle(pairs)
        tot = 0.0
        for s in range(0, len(pairs), batch):
            b = pairs[s:s + batch]
            t, c = b[:, 0], b[:, 1]
            negs = rng.choice(V, size=(len(b), neg), p=freq)
            vt = W_in[t]                                           # (B, d)
            ctx = np.concatenate([c[:, None], negs], axis=1)      # (B, 1+neg)
            vc = W_out[ctx]                                        # (B, 1+neg, d)
            score = np.einsum('bd,bkd->bk', vt, vc)
            label = np.zeros_like(score); label[:, 0] = 1
            p = sig(score)
            tot += -np.sum(np.log(np.where(label == 1, p, 1 - p) + 1e-9))
            g = (p - label)                                        # dL/dscore
            grad_t = np.einsum('bk,bkd->bd', g, vc)
            grad_c = np.einsum('bk,bd->bkd', g, vt)
            # A frequent word appears many times in one batch; summing all its gradients would give it
            # a step many times larger than lr (and diverge for wide windows), so average them per word.
            for W, rows, grads in [(W_in, t, grad_t), (W_out, ctx.ravel(), grad_c.reshape(-1, dim))]:
                acc = np.zeros_like(W)
                np.add.at(acc, rows, grads)
                n = np.bincount(rows, minlength=V)[:, None]
                W -= lr * acc / np.maximum(n, 1)
        losses.append(tot / len(pairs))
    return dict(vocab=vocab, W=W_in, C=W_out, losses=losses, counts=counts)


def _cos(A):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    return An @ An.T


def nearest(model, word, k=3):
    v = model["vocab"]; S = _cos(model["W"])
    i = v.index(word)
    order = [j for j in np.argsort(-S[i]) if j != i][:k]
    return [(v[j], S[i, j]) for j in order]


def plot_embedding_map(model=None):
    m = model or train_skipgram()
    words = [w for w in m["vocab"] if w in CAT_OF]
    E = m["W"][[m["vocab"].index(w) for w in words]]
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    P = PCA(2, random_state=0).fit_transform(E)
    fig = go.Figure()
    for (cat, ws), col in zip(CATEGORIES.items(), PALETTE):
        ix = [words.index(w) for w in ws]
        fig.add_trace(go.Scatter(x=P[ix, 0], y=P[ix, 1], mode='markers+text', text=ws,
                                 textposition=['top left', 'top right', 'bottom left', 'bottom right'],
                                 marker=dict(size=13, color=col), textfont=dict(size=14, color=col), name=cat))
    return _style(fig, title=_title("Word vectors learned by skip-gram, projected to 2-D with PCA",
                                    "Nobody told the model which words are foods or medicines. It only saw which words appear near which."),
                  xaxis=dict(title="PC 1", showticklabels=False), yaxis=dict(title="PC 2", showticklabels=False),
                  legend=dict(orientation='h', y=-0.12, x=0.5, xanchor='center'))


def plot_similarity_matrices(model=None):
    m = model or train_skipgram()
    words = ["runner", "cyclist", "doctor", "nurse", "rice", "pasta", "water", "juice", "insulin", "aspirin"]
    E = m["W"][[m["vocab"].index(w) for w in words]]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["One-hot vectors: every pair of words is equally unrelated", "Learned embeddings (16 dimensions)"])
    for c, S in [(1, np.eye(len(words))), (2, _cos(E))]:
        fig.add_trace(go.Heatmap(z=S, x=words, y=words, zmin=-1, zmax=1, colorscale='RdBu', reversescale=True, showscale=c == 2,
                                 text=np.round(S, 1).astype(str), texttemplate="%{text}", textfont=dict(size=11),
                                 colorbar=dict(title="cosine")), row=1, col=c)
        fig.update_yaxes(autorange='reversed', row=1, col=c)
    return _style(fig, title=_title("Cosine similarity between word vectors"), margin=dict(t=90))


def cooccurrence(sentences=None, window=2):
    sentences = sentences or make_sentences()
    vocab = sorted({w for s in sentences for w in s})
    idx = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(vocab), len(vocab)))
    for s in sentences:
        for i, w in enumerate(s):
            for j in range(max(0, i - window), min(len(s), i + window + 1)):
                if j != i:
                    M[idx[w], idx[s[j]]] += 1
    return vocab, M


def plot_cooccurrence_svd():
    """Count-based embeddings: positive PMI of the co-occurrence matrix, reduced with SVD (the idea behind LSA and GloVe)."""
    vocab, M = cooccurrence()
    tot = M.sum()
    pw = M.sum(1, keepdims=True) / tot
    pmi = np.log((M / tot + 1e-12) / (pw @ pw.T))
    ppmi = np.maximum(pmi, 0)
    U, S, _ = np.linalg.svd(ppmi)
    E = U[:, :10] * S[:10]
    words = [w for w in vocab if w in CAT_OF]
    show = ["runner", "cyclist", "doctor", "nurse", "rice", "pasta", "water", "milk", "insulin", "aspirin", "running", "rowing"]
    ix = [vocab.index(w) for w in show]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.1,
                        subplot_titles=["Co-occurrence counts (window ±2), selected words", "SVD of the PPMI matrix, first 2 dimensions"])
    fig.add_trace(go.Heatmap(z=M[np.ix_(ix, ix)], x=show, y=show, colorscale=[[0, 'white'], [1, '#4F46E5']], showscale=False,
                             text=M[np.ix_(ix, ix)].astype(int).astype(str), texttemplate="%{text}", textfont=dict(size=10)), row=1, col=1)
    fig.update_yaxes(autorange='reversed', row=1, col=1)
    Ew = E[[vocab.index(w) for w in words]]
    Ew = Ew / np.linalg.norm(Ew, axis=1, keepdims=True)
    P = PCA(2, random_state=0).fit_transform(Ew)
    for (cat, ws), col in zip(CATEGORIES.items(), PALETTE):
        j = [words.index(w) for w in ws]
        fig.add_trace(go.Scatter(x=P[j, 0], y=P[j, 1], mode='markers+text', text=ws, marker=dict(size=11, color=col),
                                 textposition=['top left', 'top right', 'bottom left', 'bottom right'],
                                 textfont=dict(size=12, color=col), name=cat), row=1, col=2)
    fig.update_xaxes(showticklabels=False, row=1, col=2); fig.update_yaxes(showticklabels=False, row=1, col=2)
    return _style(fig, title=_title("Count-based embeddings: count, re-weight, compress",
                                    "Words used in the same contexts get similar rows in the co-occurrence matrix, and so similar compressed vectors"),
                  legend=dict(orientation='h', y=-0.14, x=0.75, xanchor='center'))


def plot_skipgram_loss(model=None):
    m = model or train_skipgram()
    fig = go.Figure(go.Scatter(x=np.arange(1, len(m["losses"]) + 1), y=m["losses"], mode='lines+markers', line=dict(color=PALETTE[0], width=3)))
    return _style(fig, title=_title("Skip-gram training loss"), xaxis_title="epoch", yaxis_title="loss per pair")


def plot_nearest_neighbours(model=None, words=("runner", "doctor", "rice", "water", "insulin", "cycling")):
    m = model or train_skipgram()
    rows = [[w, ", ".join(f"{n} ({s:.2f})" for n, s in nearest(m, w, 3))] for w in words]
    fig = go.Figure(go.Table(columnwidth=[1, 4],
                             header=dict(values=["<b>Word</b>", "<b>Three nearest words (cosine similarity)</b>"], fill_color='#EEF2FF',
                                         font=dict(size=17), height=40, align='left'),
                             cells=dict(values=list(map(list, zip(*rows))), font=dict(size=17), height=40, align='left')))
    return _style(fig, title=_title("Nearest neighbours in the learned embedding space"), margin=dict(t=70, b=10))
