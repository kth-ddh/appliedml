import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.datasets import make_moons, make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, auc
from .logistic_regression_engine import generate_logistic_data

# ==========================================
# PART 1: DATASET SPLITS
# ==========================================
def generate_split_data(n_samples=250, seed=42):
    """Generates synthetic 2D blobs classification data."""
    X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.2, center_box=(-2.0, 2.0), random_state=seed)
    y = y % 2
    return X, y

def plot_split_partitions(X, y, train_p=0.6, val_p=0.2, test_p=0.2, seed=42):
    """
    Partitions the dataset and generates a 2D scatter plot showing split partitions in distinct colors.
    """
    total = len(X)
    train_count = int(total * train_p)
    val_count = int(total * val_p)
    test_count = total - train_count - val_count
    
    # Shuffle and split
    indices = np.arange(total)
    np.random.RandomState(seed).shuffle(indices)
    
    train_idx = indices[:train_count]
    val_idx = indices[train_count:train_count+val_count]
    test_idx = indices[train_count+val_count:]
    
    fig = go.Figure()
    
    # Add Train Trace
    fig.add_trace(go.Scatter(
        x=X[train_idx, 0], y=X[train_idx, 1],
        mode='markers',
        name=f'Train Split ({train_p*100:.0f}%, N={train_count})',
        marker=dict(color='#4F46E5', size=8, line=dict(width=0.5, color='black'))
    ))
    
    # Add Val Trace
    if val_count > 0:
        fig.add_trace(go.Scatter(
            x=X[val_idx, 0], y=X[val_idx, 1],
            mode='markers',
            name=f'Validation Split ({val_p*100:.0f}%, N={val_count})',
            marker=dict(color='#10B981', size=8, line=dict(width=0.5, color='black'))
        ))
        
    # Add Test Trace
    if test_count > 0:
        fig.add_trace(go.Scatter(
            x=X[test_idx, 0], y=X[test_idx, 1],
            mode='markers',
            name=f'Test Split ({test_p*100:.0f}%, N={test_count})',
            marker=dict(color='#EF4444', size=8, line=dict(width=0.5, color='black'))
        ))
        
    fig.update_layout(
        title=dict(
            text=f"<b>Dataset Splitting Partitions</b><br><span style='font-size:12px;color:gray'>Total N: {total} | Splits: Train {train_count} / Val {val_count} / Test {test_count}</span>",
            font=dict(size=16)
        ),
        xaxis=dict(title="Feature X₁", gridcolor='#E5E7EB'),
        yaxis=dict(title="Feature X₂", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='closest',
        legend=dict(bgcolor='rgba(255,255,255,0.8)', yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    return fig

# ==========================================
# PART 2: PRECISION, RECALL & F1
# ==========================================
def fit_metrics_model(X, y):
    """Fits a simple Logistic Regression model and returns predictions."""
    model = LogisticRegression(random_state=42)
    model.fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    return model, y_probs

def compute_metrics(y_true, y_probs, threshold):
    """Computes Confusion Matrix, Precision, Recall, and F1."""
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Avoid division by zero
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return int(tp), int(fp), int(tn), int(fn), precision, recall, f1

def plot_confusion_matrix(tp, fp, tn, fn):
    """Generates an annotated Plotly heat map representing the confusion matrix."""
    z = [[tn, fp],
         [fn, tp]]
    x = ['Predicted Class 0 (Negative)', 'Predicted Class 1 (Positive)']
    y = ['True Class 0 (Negative)', 'True Class 1 (Positive)']
    
    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        colorscale=[[0.0, '#F3F4F6'], [1.0, '#EEF2FF']],
        showscale=False
    ))
    
    # Add numerical annotations inside blocks
    for i in range(2):
        for j in range(2):
            label_color = '#1E1B4B' if z[i][j] > 0 else 'gray'
            fig.add_annotation(
                x=x[j], y=y[i],
                text=f"<b>{z[i][j]}</b>",
                showarrow=False,
                font=dict(size=24, color=label_color)
            )
            
    fig.update_layout(
        title="<b>Confusion Matrix Heatmap</b>",
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(t=50, b=40, l=40, r=40),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    return fig

def plot_pr_tradeoff_curve(y_true, y_probs, current_threshold):
    """Plots the Precision-Recall curve with threshold values."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    
    # Find closest threshold index
    closest_idx = np.argmin(np.abs(thresholds - current_threshold))
    curr_p = precisions[closest_idx]
    curr_r = recalls[closest_idx]
    
    fig = go.Figure()
    
    # Plot curves
    fig.add_trace(go.Scatter(x=thresholds, y=precisions[:-1], name='Precision', line=dict(color='#10B981', width=3)))
    fig.add_trace(go.Scatter(x=thresholds, y=recalls[:-1], name='Recall', line=dict(color='#EF4444', width=3)))
    
    # Highlight threshold dot
    fig.add_trace(go.Scatter(
        x=[current_threshold], y=[curr_p],
        mode='markers', name='Current Precision',
        marker=dict(color='#047857', size=12, symbol='circle')
    ))
    fig.add_trace(go.Scatter(
        x=[current_threshold], y=[curr_r],
        mode='markers', name='Current Recall',
        marker=dict(color='#B91C1C', size=12, symbol='circle')
    ))
    
    fig.update_layout(
        title=dict(
            text=f"<b>Precision-Recall Trade-off</b><br><span style='font-size:12px;color:gray'>Threshold: {current_threshold:.2f} | Precision: {curr_p:.3f} | Recall: {curr_r:.3f}</span>",
            font=dict(size=15)
        ),
        xaxis=dict(title="Classification Probability Threshold", gridcolor='#E5E7EB'),
        yaxis=dict(title="Metric Value", gridcolor='#E5E7EB', range=[-0.05, 1.05]),
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
    )
    return fig

# ==========================================
# PART 3: CROSS-VALIDATION
# ==========================================
def plot_kfold_folds(n_splits=5):
    """Renders a beautiful visual chart representing K-Fold cross-validation folds."""
    fig = go.Figure()
    
    # Total conceptual units of the dataset
    units = 100
    segment_size = units / n_splits
    
    for split_idx in range(n_splits):
        val_start = split_idx * segment_size
        val_end = (split_idx + 1) * segment_size
        
        # We will represent folds using horizontal blocks
        # Train segments (left of validation, and right of validation)
        # Left train segment
        if val_start > 0:
            fig.add_trace(go.Bar(
                y=[f"Fold {split_idx + 1}"],
                x=[val_start],
                orientation='h',
                marker=dict(color='#4F46E5', line=dict(color='white', width=1)),
                showlegend=(split_idx == 0),
                name="Train Fold Blocks",
                hoverinfo='text',
                hovertext=f"Train block: 0% to {val_start:.0f}%"
            ))
            
        # Validation segment
        fig.add_trace(go.Bar(
            y=[f"Fold {split_idx + 1}"],
            x=[segment_size],
            orientation='h',
            marker=dict(color='#10B981', line=dict(color='white', width=1)),
            showlegend=(split_idx == 0),
            name="Validation Fold Block",
            hoverinfo='text',
            hovertext=f"Validation block: {val_start:.0f}% to {val_end:.0f}%"
        ))
        
        # Right train segment
        if val_end < units:
            fig.add_trace(go.Bar(
                y=[f"Fold {split_idx + 1}"],
                x=[units - val_end],
                orientation='h',
                marker=dict(color='#4F46E5', line=dict(color='white', width=1)),
                showlegend=False,
                hoverinfo='text',
                hovertext=f"Train block: {val_end:.0f}% to 100%"
            ))
            
    fig.update_layout(
        title=dict(
            text=f"<b>K-Fold Cross-Validation splits grid</b><br><span style='font-size:12px;color:gray'>Splits: {n_splits} | Alternating Training & Validation folds</span>",
            font=dict(size=16)
        ),
        barmode='stack',
        xaxis=dict(title="Dataset Partition Percentage (%)", range=[0, 100], gridcolor='#E5E7EB'),
        yaxis=dict(autorange="reversed"),
        plot_bgcolor='white',
        paper_bgcolor='white',
        height=350,
        margin=dict(t=80, b=40, l=80, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
    )
    return fig

# ==========================================
# PART 4: ROC-AUC CURVES
# ==========================================
def generate_roc_data(class_separation=1.5, seed=42):
    """
    Generates data where the user can vary class separation to see ROC-AUC changes.
    More separation = higher AUC.
    """
    np.random.seed(seed)
    # Centers separation determines task complexity
    X, y = make_blobs(n_samples=300, centers=[[-class_separation/2, 0], [class_separation/2, 0]], cluster_std=1.0, random_state=seed)
    return X, y

def plot_roc_curve(y_true, y_probs, current_threshold):
    """
    Plots the ROC Curve, shades the AUC area, and overlays the current operating threshold.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    # Find operating point coordinates
    closest_idx = np.argmin(np.abs(thresholds - current_threshold))
    curr_fpr = fpr[closest_idx]
    curr_tpr = tpr[closest_idx]
    
    fig = go.Figure()
    
    # Shade AUC Area under the curve
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        fill='tozeroy',
        fillcolor='rgba(99, 102, 241, 0.1)',
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='#4F46E5', width=3)
    ))
    
    # 45-degree diagonal representing random guessing
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Guessing (AUC = 0.500)',
        line=dict(color='gray', width=2, dash='dash')
    ))
    
    # Current threshold point overlay
    fig.add_trace(go.Scatter(
        x=[curr_fpr], y=[curr_tpr],
        mode='markers',
        name=f'Operating Point (Threshold: {current_threshold:.2f})',
        marker=dict(color='#EF4444', size=12, symbol='circle', line=dict(color='white', width=1.5))
    ))
    
    fig.update_layout(
        title=dict(
            text=f"<b>Receiver Operating Characteristic (ROC) Curve</b><br><span style='font-size:12px;color:gray'>FPR (False Positive Rate) vs TPR (True Positive Rate) | AUC: {roc_auc:.3f}</span>",
            font=dict(size=16)
        ),
        xaxis=dict(title="False Positive Rate (FPR) / (1 - Specificity)", gridcolor='#E5E7EB', range=[-0.02, 1.02]),
        yaxis=dict(title="True Positive Rate (TPR) / Sensitivity / Recall", gridcolor='#E5E7EB', range=[-0.02, 1.02]),
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(bgcolor='rgba(255,255,255,0.8)', yanchor="bottom", y=0.01, xanchor="right", x=0.99)
    )
    return fig, roc_auc


# ==========================================
# LECTURE FIGURES (used by slides/model_evaluation.qmd)
# ==========================================
from plotly.subplots import make_subplots
from scipy.stats import norm
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.calibration import calibration_curve
from sklearn.model_selection import (KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit,
                                     cross_val_score)
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             balanced_accuracy_score, recall_score, precision_score, f1_score,
                             matthews_corrcoef, brier_score_loss)

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6", "#EC4899"]
NEG_COLOR, POS_COLOR = "#4F46E5", "#EF4444"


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


def logistic_population(n, intercept=-1.8, copies=0, seed=0):
    """Patients whose outcome truly follows a logistic model of 4 risk factors (so logistic regression is well specified).
    `copies` appends noisy duplicates of the risk factors, creating correlated features."""
    rng = np.random.RandomState(seed)
    Z = rng.randn(n, 4)
    p = 1 / (1 + np.exp(-(Z @ np.array([1.2, -0.9, 0.7, 0.5]) + intercept)))
    y = (rng.rand(n) < p).astype(int)
    X = np.hstack([Z] + [Z + 0.3 * rng.randn(n, 4) for _ in range(copies)])
    return X, y


def heldout_scores(n_samples=8000, intercept=-1.8, seed=0):
    """Fit logistic regression on half the patients; return test labels and predicted probabilities (about 23% positive)."""
    X, y = logistic_population(n_samples, intercept=intercept, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr)
    return yte, model.predict_proba(Xte)[:, 1]


# ---------- Splits and resampling ----------
def plot_split_variability(n_samples=120, n_repeats=300, seed=0):
    """Test accuracy from many random 70/30 splits versus 5-fold CV estimates, on a small sample."""
    X_all, y_all = load_breast_cancer(return_X_y=True)
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y_all), n_samples, replace=False)
    X, y = X_all[idx], y_all[idx]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    single, cv = [], []
    for r in range(n_repeats):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=r)
        single.append(model.fit(Xtr, ytr).score(Xte, yte))
        if r < 100:
            cv.append(cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r)).mean())
    single, cv = np.array(single), np.array(cv)
    fig = go.Figure()
    bins = dict(start=0.80, end=1.005, size=0.0125)
    fig.add_trace(go.Histogram(x=single, xbins=bins, histnorm='probability', name=f"One 70/30 split (sd = {single.std():.3f})",
                               marker_color=PALETTE[3], opacity=0.6))
    fig.add_trace(go.Histogram(x=cv, xbins=bins, histnorm='probability', name=f"5-fold CV average (sd = {cv.std():.3f})",
                               marker_color=PALETTE[0], opacity=0.7))
    return _style(fig, barmode='overlay',
                  title=_title(f"The same model, the same {n_samples} patients, different random splits",
                               f"Logistic regression on a breast-cancer subsample. Single-split accuracy ranges from "
                               f"{single.min():.2f} to {single.max():.2f}."),
                  xaxis_title="Estimated accuracy", yaxis_title="Fraction of repeats",
                  legend=dict(x=0.01, y=0.98, bgcolor='rgba(255,255,255,0.8)'))


def plot_cv_schemes(n=30, n_splits=5):
    """Grid view of KFold, StratifiedKFold, GroupKFold and TimeSeriesSplit on the same ordered sample."""
    y = np.array([0] * 24 + [1] * 6)                 # 20% positives, sorted by class
    groups = np.repeat(np.arange(10), 3)             # 10 patients x 3 recordings
    X = np.zeros((n, 1))
    schemes = [("K-fold (no shuffle)", KFold(n_splits), None),
               ("Stratified K-fold", StratifiedKFold(n_splits), None),
               ("Group K-fold (patients)", GroupKFold(n_splits), groups),
               ("Time-series split", TimeSeriesSplit(n_splits), None)]
    colors = ['#4F46E5', '#10B981', '#E5E7EB', '#FCA5A5', '#991B1B', '#FDE68A', '#D97706']
    scale = []
    for i, c in enumerate(colors):
        scale += [[i / len(colors), c], [(i + 1) / len(colors), c]]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s[0] for s in schemes],
                        vertical_spacing=0.16, horizontal_spacing=0.06)
    rows_lbl = ["class", "patient"] + [f"split {i + 1}" for i in range(n_splits)]
    for k, (name, cv, g) in enumerate(schemes):
        z = np.full((n_splits + 2, n), 2.0)
        z[0] = 3 + y
        z[1] = 5 + (groups % 2)
        for s, (tr, va) in enumerate(cv.split(X, y, groups)):
            z[s + 2, tr] = 0
            z[s + 2, va] = 1
        r, c = k // 2 + 1, k % 2 + 1
        fig.add_trace(go.Heatmap(z=z, y=rows_lbl, x=np.arange(n), colorscale=scale, zmin=0, zmax=len(colors),
                                 showscale=False, xgap=1, ygap=2, hoverinfo='skip'), row=r, col=c)
        fig.update_yaxes(autorange='reversed', row=r, col=c)
        fig.update_xaxes(showticklabels=False, row=r, col=c)
    for lbl, col in [("train", colors[0]), ("validation", colors[1]), ("unused", colors[2]),
                     ("negative", colors[3]), ("positive", colors[4])]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=lbl,
                                 marker=dict(symbol='square', size=14, color=col)))
    return _style(fig, title=_title("Four ways to cut the same 30 recordings into 5 folds",
                                    "24 negatives then 6 positives; 10 patients with 3 recordings each; rows are folds, columns are samples"),
                  legend=dict(orientation='h', y=-0.05, x=0.5, xanchor='center'))


def plot_leakage_feature_selection(n=60, p=5000, k=20, repeats=8, seed=0):
    """Pure-noise data: selecting features before CV looks excellent, selecting inside CV gives chance."""
    rng = np.random.RandomState(seed)
    wrong, right = [], []
    for r in range(repeats):
        X = rng.randn(n, p)
        y = rng.permutation(np.repeat([0, 1], n // 2))
        cv = StratifiedKFold(5, shuffle=True, random_state=r)
        Xs = SelectKBest(f_classif, k=k).fit_transform(X, y)
        wrong.append(cross_val_score(KNeighborsClassifier(3), Xs, y, cv=cv).mean())
        pipe = make_pipeline(SelectKBest(f_classif, k=k), KNeighborsClassifier(3))
        right.append(cross_val_score(pipe, X, y, cv=cv).mean())
    fig = go.Figure()
    for i, (name, vals, col) in enumerate([("Select features on all data,<br>then cross-validate", wrong, PALETTE[3]),
                                           ("Select features inside each fold<br>(pipeline)", right, PALETTE[1])]):
        fig.add_trace(go.Bar(x=[name], y=[np.mean(vals)], marker_color=col, opacity=0.8, showlegend=False,
                             text=[f"{np.mean(vals):.0%}"], textposition='outside', textfont=dict(size=18)))
        fig.add_trace(go.Scatter(x=[name] * len(vals), y=vals, mode='markers', showlegend=False,
                                 marker=dict(color='black', size=7, opacity=0.6)))
    fig.add_hline(y=0.5, line_dash='dash', line_color='gray', annotation_text="chance (labels are random)",
                  annotation_position='top right')
    return _style(fig, title=_title(f"Leakage: {n} patients, {p:,} random features, random labels",
                                    f"Keep the {k} features most correlated with the label, then 3-NN. Dots are {repeats} repeats."),
                  yaxis=dict(range=[0, 1.1], title="Cross-validated accuracy", tickformat='.0%'))


def plot_group_leakage(n_subjects=24, records=20, repeats=6, seed=0):
    """Repeated recordings per subject: record-wise CV vs subject-wise CV vs truly new subjects."""
    def make(rng, n_sub):
        lab = rng.permutation(np.repeat([0, 1], n_sub // 2))
        finger = rng.randn(n_sub, 8) * 1.5
        X = np.vstack([finger[s] + 0.8 * lab[s] + rng.randn(records, 8) * 0.6 for s in range(n_sub)])
        y = np.repeat(lab, records)
        g = np.repeat(np.arange(n_sub), records)
        return X, y, g
    rng = np.random.RandomState(seed)
    res = {"Record-wise CV<br>(recordings shuffled)": [], "Subject-wise CV<br>(GroupKFold)": [],
           "Brand-new subjects<br>(the truth)": []}
    for r in range(repeats):
        X, y, g = make(rng, n_subjects)
        rf = RandomForestClassifier(200, random_state=r, n_jobs=-1)
        res["Record-wise CV<br>(recordings shuffled)"].append(
            cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=r)).mean())
        res["Subject-wise CV<br>(GroupKFold)"].append(cross_val_score(rf, X, y, groups=g, cv=GroupKFold(5)).mean())
        Xn, yn, _ = make(rng, 40)
        res["Brand-new subjects<br>(the truth)"].append(rf.fit(X, y).score(Xn, yn))
    fig = go.Figure()
    for (name, vals), col in zip(res.items(), [PALETTE[3], PALETTE[1], PALETTE[0]]):
        fig.add_trace(go.Bar(x=[name], y=[np.mean(vals)], marker_color=col, opacity=0.8, showlegend=False,
                             text=[f"{np.mean(vals):.0%}"], textposition='outside', textfont=dict(size=18)))
        fig.add_trace(go.Scatter(x=[name] * len(vals), y=vals, mode='markers', showlegend=False,
                                 marker=dict(color='black', size=7, opacity=0.6)))
    fig.add_hline(y=0.5, line_dash='dash', line_color='gray', annotation_text="chance", annotation_position='top right')
    return _style(fig, title=_title(f"{n_subjects} athletes, {records} recordings each: who is in the validation fold?",
                                    "Each athlete has a personal 'fingerprint' in the signals. Random forest; dots are repeats."),
                  yaxis=dict(range=[0, 1.12], title="Estimated accuracy", tickformat='.0%'))


def plot_selection_optimism(n=80, p=30, max_configs=100, repeats=8, seed=0):
    """Random labels: the best CV score over many configurations creeps above chance; nested CV does not."""
    rng = np.random.RandomState(seed)
    sizes = [1, 5, 20, 50, max_configs]
    flat, nested = {m: [] for m in sizes}, {m: [] for m in sizes}
    for r in range(repeats):
        X = rng.randn(n, p)
        y = rng.permutation(np.repeat([0, 1], n // 2))
        configs = [(rng.choice(p, 4, replace=False), int(rng.randint(1, 16))) for _ in range(max_configs)]

        def cv_scores(Xa, ya, cv):
            return np.array([cross_val_score(KNeighborsClassifier(kk), Xa[:, f], ya, cv=cv).mean()
                             for f, kk in configs])
        inner = StratifiedKFold(5, shuffle=True, random_state=r)
        full = cv_scores(X, y, inner)
        outer = StratifiedKFold(5, shuffle=True, random_state=100 + r)
        outer_inner = []
        for tr, te in outer.split(X, y):
            s = cv_scores(X[tr], y[tr], inner)
            outer_inner.append((tr, te, s))
        for m in sizes:
            flat[m].append(full[:m].max())
            accs = []
            for tr, te, s in outer_inner:
                f, kk = configs[int(np.argmax(s[:m]))]
                accs.append(KNeighborsClassifier(kk).fit(X[tr][:, f], y[tr]).score(X[te][:, f], y[te]))
            nested[m].append(np.mean(accs))
    x = [str(m) for m in sizes]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[np.mean(flat[m]) for m in sizes], mode='lines+markers', name="Best CV score (tune and report on the same folds)",
                             line=dict(color=PALETTE[3], width=3), marker=dict(size=10)))
    fig.add_trace(go.Scatter(x=x, y=[np.mean(nested[m]) for m in sizes], mode='lines+markers', name="Nested CV (tune inside, report outside)",
                             line=dict(color=PALETTE[1], width=3), marker=dict(size=10)))
    fig.add_hline(y=0.5, line_dash='dash', line_color='gray', annotation_text="truth: 50% (labels are random)",
                  annotation_position='bottom right')
    return _style(fig, title=_title("The more models you try, the luckier the best one looks",
                                    f"{n} samples with random labels; each configuration is a k-NN on a random 4-feature subset. Mean of {repeats} repeats."),
                  xaxis_title="Number of configurations compared", yaxis=dict(title="Reported accuracy", tickformat='.0%', range=[0.35, 0.8]),
                  legend=dict(x=0.01, y=0.98, bgcolor='rgba(255,255,255,0.8)'))


# ---------- Confusion matrix, thresholds and imbalance ----------
def plot_score_threshold(thresholds=(0.0, 1.0), sep=2.0):
    """Two class score densities, one threshold per panel, with TN/FP/FN/TP regions shaded."""
    x = np.linspace(-4, 6, 600)
    neg, pos = norm.pdf(x, 0, 1), norm.pdf(x, sep, 1)
    titles = []
    for t in thresholds:
        sens, spec = 1 - norm.cdf(t, sep, 1), norm.cdf(t, 0, 1)
        titles.append(f"Threshold = {t:g}: sensitivity {sens:.0%}, specificity {spec:.0%}")
    fig = make_subplots(rows=1, cols=len(thresholds), subplot_titles=titles, horizontal_spacing=0.06)
    for i, t in enumerate(thresholds, start=1):
        show = i == 1
        for mask, dens, col, name in [(x < t, neg, 'rgba(79,70,229,0.35)', "TN"), (x >= t, neg, 'rgba(245,158,11,0.55)', "FP"),
                                      (x < t, pos, 'rgba(139,92,246,0.45)', "FN"), (x >= t, pos, 'rgba(239,68,68,0.45)', "TP")]:
            fig.add_trace(go.Scatter(x=x[mask], y=dens[mask], fill='tozeroy', fillcolor=col, line=dict(width=0),
                                     name=name, showlegend=show, legendgroup=name), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=neg, line=dict(color=NEG_COLOR, width=2.5), name="healthy (negative)",
                                 showlegend=show, legendgroup='n'), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=pos, line=dict(color=POS_COLOR, width=2.5), name="disease (positive)",
                                 showlegend=show, legendgroup='p'), row=1, col=i)
        fig.add_vline(x=t, line_width=3, line_color='black', row=1, col=i)
        fig.update_xaxes(title_text="Model score", row=1, col=i)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    return _style(fig, title=_title("A threshold turns a score into a decision",
                                    "Everything right of the line is called positive. Moving the line trades FN for FP."),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


def plot_accuracy_paradox(prevalence=0.03, seed=0):
    """Rare-positive data: an 'always negative' model wins on accuracy and loses on everything else."""
    X, y = make_classification(n_samples=8000, n_features=8, n_informative=5, class_sep=1.0,
                               weights=[1 - prevalence], flip_y=0.0, random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=seed)
    models = {"Always 'healthy'": DummyClassifier(strategy='most_frequent'),
              "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
              "Logistic regression, balanced weights": make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced'))}
    metrics = {"Accuracy": accuracy_score, "Balanced accuracy": balanced_accuracy_score,
               "Recall": recall_score, "Precision": lambda a, b: precision_score(a, b, zero_division=0),
               "F1": f1_score, "MCC": matthews_corrcoef}
    fig = go.Figure()
    for (name, m), col in zip(models.items(), [PALETTE[2], PALETTE[0], PALETTE[1]]):
        pred = m.fit(Xtr, ytr).predict(Xte)
        vals = [f(yte, pred) for f in metrics.values()]
        fig.add_trace(go.Bar(x=list(metrics), y=vals, name=name, marker_color=col,
                             text=[f"{v:.2f}" for v in vals], textposition='outside'))
    return _style(fig, barmode='group',
                  title=_title(f"Only {prevalence:.0%} of patients are positive",
                               f"Test set of {len(yte):,} patients, {int(yte.sum())} of them positive"),
                  yaxis=dict(range=[0, 1.12], title="Score"), legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'))


def plot_ppv_vs_prevalence(sens=0.90, spec=0.95):
    """Bayes' rule: with the same test, PPV collapses as the condition becomes rare."""
    prev = np.logspace(-3, np.log10(0.5), 300)
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
    npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prev, y=ppv, name="PPV (precision): P(disease | positive)", line=dict(color=POS_COLOR, width=3)))
    fig.add_trace(go.Scatter(x=prev, y=npv, name="NPV: P(healthy | negative)", line=dict(color=NEG_COLOR, width=3)))
    for p, lbl in [(0.01, "screening, 1%"), (0.3, "specialist clinic, 30%")]:
        v = sens * p / (sens * p + (1 - spec) * (1 - p))
        fig.add_trace(go.Scatter(x=[p], y=[v], mode='markers+text', text=[f"{lbl}: PPV {v:.0%}"], textposition='middle right',
                                 marker=dict(size=13, color='black'), showlegend=False, textfont=dict(size=14)))
    return _style(fig, title=_title(f"Same test everywhere: sensitivity {sens:.0%}, specificity {spec:.0%}",
                                    "What a positive result means depends on how common the condition is"),
                  xaxis=dict(type='log', title="Prevalence (log scale)", tickformat='.1%'),
                  yaxis=dict(title="Probability", range=[0, 1.05], tickformat='.0%'),
                  legend=dict(x=0.5, y=0.25, bgcolor='rgba(255,255,255,0.85)'))


def plot_threshold_costs(costs=((1, 1), (1, 10)), seed=0):
    """Expected cost per patient vs threshold, for different false-negative / false-positive cost ratios."""
    yte, p = heldout_scores(seed=seed)
    ts = np.linspace(0.01, 0.99, 99)
    fig = go.Figure()
    for (cfp, cfn), col in zip(costs, [PALETTE[0], PALETTE[3], PALETTE[1]]):
        cost = np.array([(cfp * ((p >= t) & (yte == 0)).sum() + cfn * ((p < t) & (yte == 1)).sum()) / len(yte) for t in ts])
        best = ts[np.argmin(cost)]
        fig.add_trace(go.Scatter(x=ts, y=cost, name=f"a missed case costs {cfn}× a false alarm", line=dict(color=col, width=3)))
        fig.add_trace(go.Scatter(x=[best], y=[cost.min()], mode='markers+text', marker=dict(size=13, color=col),
                                 text=[f"best t ≈ {best:.2f} (theory {cfp / (cfp + cfn):.2f})"],
                                 textposition='top right' if best < 0.3 else 'top center',
                                 showlegend=False, textfont=dict(size=14, color=col)))
    return _style(fig, title=_title("Choosing the threshold from the costs of mistakes",
                                    f"Held-out predictions from a logistic regression on {len(yte):,} patients, {yte.mean():.0%} positive"),
                  xaxis_title="Threshold t", yaxis_title="Average cost per patient",
                  legend=dict(x=0.5, y=0.98, xanchor='center', bgcolor='rgba(255,255,255,0.85)'))


# ---------- ROC and PR curves ----------
def plot_roc_separation(seps=(0.5, 1.5, 3.0), n=2000, seed=0):
    """Score densities (top) and ROC curves (bottom) for increasing class separation."""
    rng = np.random.RandomState(seed)
    fig = make_subplots(rows=2, cols=len(seps), vertical_spacing=0.16, horizontal_spacing=0.06,
                        row_heights=[0.4, 0.6], subplot_titles=[f"separation = {s}" for s in seps] + [""] * len(seps))
    x = np.linspace(-4, 7, 400)
    for i, s in enumerate(seps, start=1):
        fig.add_trace(go.Scatter(x=x, y=norm.pdf(x, 0, 1), line=dict(color=NEG_COLOR, width=2.5), name="negative", showlegend=i == 1, legendgroup='n'), row=1, col=i)
        fig.add_trace(go.Scatter(x=x, y=norm.pdf(x, s, 1), line=dict(color=POS_COLOR, width=2.5), name="positive", showlegend=i == 1, legendgroup='p'), row=1, col=i)
        scores = np.r_[rng.randn(n), rng.randn(n) + s]
        y = np.r_[np.zeros(n), np.ones(n)]
        fpr, tpr, _ = roc_curve(y, scores)
        a = roc_auc_score(y, scores)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, fill='tozeroy', fillcolor='rgba(79,70,229,0.12)', line=dict(color=PALETTE[0], width=3),
                                 showlegend=False), row=2, col=i)
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), showlegend=False), row=2, col=i)
        fig.add_annotation(x=0.6, y=0.25, text=f"<b>AUC = {a:.2f}</b>", showarrow=False, font=dict(size=18), row=2, col=i)
        fig.update_xaxes(title_text="False positive rate", range=[0, 1], row=2, col=i)
        fig.update_yaxes(range=[0, 1.02], row=2, col=i)
    fig.update_yaxes(title_text="True positive rate", row=2, col=1)
    return _style(fig, title=_title("More separated scores, higher ROC curve",
                                    "Top: score distributions of the two classes. Bottom: the ROC curve traced by sweeping the threshold."),
                  legend=dict(orientation='h', y=-0.1, x=0.5, xanchor='center'))


def plot_roc_vs_pr_imbalance(prevalences=(0.5, 0.1, 0.01), sep=1.5, n_pos=1000, seed=0):
    """Same score distributions, different prevalence: ROC unchanged, precision-recall collapses."""
    rng = np.random.RandomState(seed)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["ROC curve", "Precision–recall curve"], horizontal_spacing=0.09)
    for prev, col in zip(prevalences, [PALETTE[0], PALETTE[2], PALETTE[3]]):
        n_neg = int(n_pos * (1 - prev) / prev)
        scores = np.r_[rng.randn(n_neg), rng.randn(n_pos) + sep]
        y = np.r_[np.zeros(n_neg), np.ones(n_pos)]
        fpr, tpr, _ = roc_curve(y, scores)
        prec, rec, _ = precision_recall_curve(y, scores)
        lbl = f"prevalence {prev:.0%}"
        fig.add_trace(go.Scatter(x=fpr, y=tpr, line=dict(color=col, width=3), name=f"{lbl}: AUC {roc_auc_score(y, scores):.2f}",
                                 legendgroup=lbl), row=1, col=1)
        fig.add_trace(go.Scatter(x=rec, y=prec, line=dict(color=col, width=3), name=f"{lbl}: AP {average_precision_score(y, scores):.2f}",
                                 legendgroup=lbl), row=1, col=2)
        fig.add_trace(go.Scatter(x=[0, 1], y=[prev, prev], line=dict(color=col, dash='dot', width=1.5), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), showlegend=False), row=1, col=1)
    fig.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="True positive rate (recall)", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=2)
    return _style(fig, title=_title("The same classifier at three prevalences",
                                    "Score distributions are identical; only the number of negatives changes. Dotted lines: precision of random guessing."),
                  legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center'))


# ---------- Calibration, regression, uncertainty ----------
def plot_calibration(seed=0):
    """Reliability diagram and predicted-probability histograms for three models."""
    X, y = logistic_population(6000, intercept=0.0, copies=2, seed=seed)   # 4 risk factors, each measured 3 times
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=seed)
    models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
              "Naive Bayes": GaussianNB(),
              "Random forest": RandomForestClassifier(300, min_samples_leaf=5, random_state=seed, n_jobs=-1)}
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.1,
                        subplot_titles=["Reliability diagram", "How often each probability is predicted"])
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), name="perfectly calibrated"), row=1, col=1)
    for (name, m), col in zip(models.items(), [PALETTE[0], PALETTE[3], PALETTE[1]]):
        p = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        frac, mean_pred = calibration_curve(yte, p, n_bins=10)
        fig.add_trace(go.Scatter(x=mean_pred, y=frac, mode='lines+markers', line=dict(color=col, width=3),
                                 name=f"{name} (Brier {brier_score_loss(yte, p):.3f}, AUC {roc_auc_score(yte, p):.2f})",
                                 legendgroup=name), row=1, col=1)
        fig.add_trace(go.Histogram(x=p, xbins=dict(start=0, end=1, size=0.05), marker_color=col, opacity=0.5,
                                   showlegend=False, legendgroup=name), row=1, col=2)
    fig.update_xaxes(title_text="Predicted probability", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="Observed fraction positive", range=[0, 1], row=1, col=1)
    fig.update_xaxes(title_text="Predicted probability", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    return _style(fig, barmode='overlay', title=_title("When the model says 70%, does it happen 70% of the time?", "Similar AUCs, very different probabilities. Naive Bayes counts the three correlated copies of each risk factor as independent evidence."),
                  legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))


def plot_regression_metrics(seed=0):
    """Predicted vs measured, and how MAE and RMSE react to a single large error."""
    rng = np.random.RandomState(seed)
    truth = rng.uniform(35, 65, 60)
    pred = truth + rng.randn(60) * 3
    def m(t, p):
        e = p - t
        return np.abs(e).mean(), np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Predicted vs measured VO₂max (ml/kg/min)", "One athlete's prediction goes badly wrong"])
    mae, rmse, r2 = m(truth, pred)
    fig.add_trace(go.Scatter(x=truth, y=pred, mode='markers', marker=dict(color=PALETTE[0], size=9), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=[33, 67], y=[33, 67], line=dict(color='gray', dash='dash'), showlegend=False), row=1, col=1)
    fig.add_annotation(x=36, y=64, xanchor='left', text=f"MAE = {mae:.1f}<br>RMSE = {rmse:.1f}<br>R² = {r2:.2f}",
                       showarrow=False, align='left', font=dict(size=16), row=1, col=1)
    errs = [0, 10, 20, 30]
    maes, rmses = [], []
    for e in errs:
        p2 = pred.copy(); p2[0] = truth[0] + e
        a, b, _ = m(truth, p2); maes.append(a); rmses.append(b)
    xs = [f"+{e}" for e in errs]
    fig.add_trace(go.Bar(x=xs, y=maes, name="MAE", marker_color=PALETTE[1], text=[f"{v:.1f}" for v in maes], textposition='outside'), row=1, col=2)
    fig.add_trace(go.Bar(x=xs, y=rmses, name="RMSE", marker_color=PALETTE[3], text=[f"{v:.1f}" for v in rmses], textposition='outside'), row=1, col=2)
    fig.update_xaxes(title_text="Measured", row=1, col=1)
    fig.update_yaxes(title_text="Predicted", row=1, col=1)
    fig.update_xaxes(title_text="Error on one of 60 athletes (ml/kg/min)", row=1, col=2)
    fig.update_yaxes(title_text="Metric value", range=[0, max(rmses) * 1.2], row=1, col=2)
    return _style(fig, barmode='group', title=_title("Regression metrics"),
                  legend=dict(x=0.6, y=0.95, bgcolor='rgba(255,255,255,0.85)'))


def plot_bootstrap_comparison(n_test=120, n_boot=2000, seed=0):
    """Bootstrap the test set: AUC uncertainty of two models and of their difference.
    Model B really is better (it uses all four risk factors, A drops the weakest), but the test set is small."""
    X, y = logistic_population(1200 + n_test, intercept=0.0, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    pa = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr[:, :3], ytr).predict_proba(Xte[:, :3])[:, 1]
    pb = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    rng = np.random.RandomState(seed)
    A, B = [], []
    for _ in range(n_boot):
        i = rng.randint(0, n_test, n_test)
        if yte[i].min() == yte[i].max():
            continue
        A.append(roc_auc_score(yte[i], pa[i])); B.append(roc_auc_score(yte[i], pb[i]))
    A, B = np.array(A), np.array(B)
    D = B - A
    lo, hi = np.percentile(D, [2.5, 97.5])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["AUC of each model, over bootstrap resamples of the test set",
                                        f"Difference (B − A): 95% CI [{lo:+.3f}, {hi:+.3f}]"])
    for vals, name, col in [(A, f"Model A, 3 risk factors: AUC {roc_auc_score(yte, pa):.3f}", PALETTE[0]),
                            (B, f"Model B, 4 risk factors: AUC {roc_auc_score(yte, pb):.3f}", PALETTE[1])]:
        fig.add_trace(go.Histogram(x=vals, nbinsx=40, marker_color=col, opacity=0.6, name=name), row=1, col=1)
    fig.add_trace(go.Histogram(x=D, nbinsx=40, marker_color=PALETTE[5], opacity=0.7, showlegend=False), row=1, col=2)
    for v in (lo, hi):
        fig.add_vline(x=v, line_dash='dot', line_color='black', row=1, col=2)
    fig.add_vline(x=0, line_width=3, line_color=PALETTE[3], row=1, col=2)
    fig.update_xaxes(title_text="AUC", row=1, col=1)
    fig.update_xaxes(title_text="AUC difference", row=1, col=2)
    fig.update_yaxes(title_text="Bootstrap resamples", row=1, col=1)
    return _style(fig, barmode='overlay', title=_title(f"Is the better-looking model really better? ({n_test} test patients)"),
                  legend=dict(orientation='h', y=-0.2, x=0.25, xanchor='center'))



# ==========================================
# DEMO-APP HELPERS (held-out evaluation)
# ==========================================
def split_indices(n, train_p=0.6, val_p=0.2, seed=42):
    """Same shuffling as plot_split_partitions: returns train, validation and test indices."""
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    n_tr, n_va = int(n * train_p), int(n * val_p)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def plot_split_model_selection(X, y, train_p=0.6, val_p=0.2, seed=42, ks=range(1, 41)):
    """Fit k-NN on the training split for many k, pick k on validation, report test accuracy once."""
    tr, va, te = split_indices(len(y), train_p, val_p, seed)
    ks = list(ks)
    train_acc, val_acc = [], []
    for k in ks:
        m = KNeighborsClassifier(min(k, len(tr))).fit(X[tr], y[tr])
        train_acc.append(m.score(X[tr], y[tr]))
        val_acc.append(m.score(X[va], y[va]))
    best_k = ks[int(np.argmax(val_acc))]
    test_acc = KNeighborsClassifier(best_k).fit(X[tr], y[tr]).score(X[te], y[te])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=train_acc, name="Training accuracy", line=dict(color='#4F46E5', width=3)))
    fig.add_trace(go.Scatter(x=ks, y=val_acc, name="Validation accuracy (used to choose k)", line=dict(color='#10B981', width=3)))
    fig.add_trace(go.Scatter(x=[best_k], y=[test_acc], mode='markers+text', name="Test accuracy of the chosen model (computed once)",
                             marker=dict(color='#EF4444', size=14, symbol='star'), text=[f"test {test_acc:.2f}"],
                             textposition='bottom center'))
    fig.add_vline(x=best_k, line_dash='dot', line_color='#10B981')
    _style(fig, title=_title(f"Choosing k on the validation set: best k = {best_k}",
                             f"Train {len(tr)} / validation {len(va)} / test {len(te)} points"),
           xaxis_title="k (number of neighbours)", yaxis=dict(title="Accuracy", tickformat='.0%'),
           legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'))
    return fig, dict(best_k=best_k, val_acc=max(val_acc), test_acc=test_acc, train_acc=train_acc[ks.index(best_k)])


def generate_imbalanced_data(n_samples=2000, prevalence=0.5, class_sep=1.0, seed=0):
    """Binary classification data with a chosen fraction of positives."""
    prevalence = float(np.clip(prevalence, 0.01, 0.99))
    X, y = make_classification(n_samples=n_samples, n_features=4, n_informative=3, n_redundant=0,
                               n_clusters_per_class=1, class_sep=class_sep, weights=[1 - prevalence],
                               flip_y=0.02, random_state=seed)
    return X, y


def fit_heldout_model(X, y, test_size=0.4, seed=0):
    """Fit scaled logistic regression on a training split; return test labels and predicted probabilities."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr)
    return model, yte, model.predict_proba(Xte)[:, 1]


def threshold_metrics(y_true, y_probs, threshold):
    """All the confusion-matrix metrics at one threshold, as a dict."""
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b > 0 else float('nan')
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    prec = div(tp, tp + fp)
    return dict(tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn), accuracy=div(tp + tn, len(y_true)),
                sensitivity=sens, specificity=spec, precision=prec, npv=div(tn, tn + fn),
                f1=div(2 * tp, 2 * tp + fp + fn), balanced_accuracy=(sens + spec) / 2,
                mcc=matthews_corrcoef(y_true, y_pred))


def plot_cv_fold_scores(n_splits=5, n_samples=120, seed=0):
    """Run stratified K-fold on a breast-cancer subsample and show each fold's accuracy and the mean."""
    X_all, y_all = load_breast_cancer(return_X_y=True)
    idx = np.random.RandomState(seed).choice(len(y_all), n_samples, replace=False)
    X, y = X_all[idx], y_all[idx]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    scores = cross_val_score(model, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed))
    fig = go.Figure(go.Bar(x=[f"Fold {i + 1}" for i in range(n_splits)], y=scores, marker_color='#10B981',
                           text=[f"{v:.2f}" for v in scores], textposition='outside', name="validation fold"))
    fig.add_hline(y=scores.mean(), line_color='#4F46E5', line_width=3,
                  annotation_text=f"mean {scores.mean():.3f} ± {scores.std(ddof=1) / np.sqrt(n_splits):.3f} (SE)",
                  annotation_position='top left')
    _style(fig, title=_title(f"{n_splits}-fold cross-validation on {n_samples} patients",
                             "Logistic regression, breast-cancer data. Each bar is scored on a fold the model never saw."),
           yaxis=dict(range=[max(0, scores.min() - 0.15), 1.05], title="Accuracy"), showlegend=False)
    return fig, scores
