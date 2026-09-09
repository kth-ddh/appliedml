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

def plot_split_partitions(X, y, train_p=0.6, val_p=0.2, test_p=0.2):
    """
    Partitions the dataset and generates a 2D scatter plot showing split partitions in distinct colors.
    """
    total = len(X)
    train_count = int(total * train_p)
    val_count = int(total * val_p)
    test_count = total - train_count - val_count
    
    # Shuffle and split
    indices = np.arange(total)
    np.random.seed(42)
    np.random.shuffle(indices)
    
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
