import numpy as np
import plotly.graph_objects as go
from sklearn.datasets import make_blobs, make_moons
from sklearn.linear_model import LogisticRegression

def generate_logistic_data(dataset_type="separable", n_samples=200, noise=0.15, seed=42):
    """
    Generates dataset suitable for Logistic Regression.
    - 'separable': Linearly separable blobs.
    - 'overlapping': Linearly overlapping blobs.
    - 'moons': Slightly non-linear moons.
    """
    np.random.seed(seed)
    if dataset_type == "separable":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=0.7, center_box=(-2.5, 2.5), random_state=seed)
        y = y % 2
    elif dataset_type == "overlapping":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.6, center_box=(-1.5, 1.5), random_state=seed)
        y = y % 2
    elif dataset_type == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    else:
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.0, random_state=seed)
        y = y % 2
    return X, y

def fit_logistic_model(X, y, C=1.0, penalty="l2"):
    """
    Fits a Logistic Regression model. Uses 'liblinear' solver to support L1 and L2 penalties.
    """
    model = LogisticRegression(C=C, penalty=penalty, solver='liblinear', random_state=42)
    model.fit(X, y)
    return model

def plot_logistic_boundary(X, y, model, C=1.0, penalty="l2"):
    """
    Computes predictions grid and draws decision boundaries with continuous probability contours.
    """
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150),
                         np.linspace(y_min, y_max, 150))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # Predict probabilities for class 1
    Z_prob = model.predict_proba(grid_points)[:, 1]
    Z = Z_prob.reshape(xx.shape)
    
    fig = go.Figure()
    
    # Background probability contour
    fig.add_trace(go.Contour(
        x=np.linspace(x_min, x_max, 150),
        y=np.linspace(y_min, y_max, 150),
        z=Z,
        showscale=True,
        opacity=0.4,
        colorscale='RdBu',
        zmin=0.0,
        zmax=1.0,
        colorbar=dict(title="P(Class 1)", title_side="right"),
        hoverinfo='skip'
    ))
    
    # Dash threshold line where P = 0.5
    fig.add_trace(go.Contour(
        x=np.linspace(x_min, x_max, 150),
        y=np.linspace(y_min, y_max, 150),
        z=Z,
        showscale=False,
        contours=dict(start=0.5, end=0.5, coloring='none'),
        line=dict(color='black', width=2, dash='dash'),
        hoverinfo='skip'
    ))
    
    # Plot data points
    unique_classes = np.unique(y)
    marker_colors = ['#EF4444', '#4F46E5']  # Class 0: Red, Class 1: Blue
    class_names = ["Class 0", "Class 1"]
    
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        fig.add_trace(go.Scatter(
            x=X[mask, 0], y=X[mask, 1],
            mode='markers',
            name=class_names[int(cls) % len(class_names)],
            marker=dict(
                color=marker_colors[int(cls) % len(marker_colors)],
                size=8,
                opacity=0.85,
                line=dict(width=1, color='#1F2937')
            )
        ))
        
    score = model.score(X, y)
    
    fig.update_layout(
        title=dict(
            text=f"<b>Logistic Regression Decision Boundary</b><br><span style='font-size:12px;color:gray'>Train accuracy: {score:.3f} | C={C} | Penalty={penalty.upper()}</span>",
            font=dict(size=16)
        ),
        xaxis=dict(title="Feature 1 (X₁)", gridcolor='#E5E7EB'),
        yaxis=dict(title="Feature 2 (X₂)", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='closest',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor='rgba(255,255,255,0.8)')
    )
    return fig

def plot_sigmoid():
    """
    Plots the sigmoid function sigma(z) = 1 / (1 + e^-z), marking the 0.5 decision threshold.
    z is the linear score w^T x + b (the log-odds).
    """
    z = np.linspace(-8, 8, 400)
    p = 1 / (1 + np.exp(-z))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z, y=p, mode='lines', name='σ(z)', line=dict(color='#4F46E5', width=4)))
    fig.add_hline(y=0.5, line=dict(color='#6B7280', dash='dash'),
                  annotation_text="threshold p = 0.5", annotation_position="top left")
    fig.add_vline(x=0, line=dict(color='#6B7280', dash='dot'),
                  annotation_text="z = 0 (decision boundary)", annotation_position="bottom right")
    fig.add_annotation(x=5, y=0.9, text="predict class 1", showarrow=False, font=dict(color='#4F46E5', size=14))
    fig.add_annotation(x=-5, y=0.1, text="predict class 0", showarrow=False, font=dict(color='#EF4444', size=14))
    fig.update_layout(
        title=dict(text="<b>The Sigmoid Function</b><br><span style='font-size:12px;color:gray'>Squashes any linear score z = βᵀx + β₀ into a probability</span>",
                   font=dict(size=16)),
        xaxis=dict(title="Linear score z = βᵀx + β₀ (log-odds)", gridcolor='#E5E7EB'),
        yaxis=dict(title="p = σ(z)", gridcolor='#E5E7EB', range=[-0.05, 1.05]),
        plot_bgcolor='white', paper_bgcolor='white', showlegend=False,
    )
    return fig
