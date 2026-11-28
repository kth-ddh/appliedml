import numpy as np
import plotly.graph_objects as go
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.svm import SVC

def generate_svm_data(dataset_type="separable", n_samples=200, noise=0.15, seed=42):
    """
    Generates datasets to illustrate Support Vector Machine performance.
    - 'separable': Linearly separable clusters.
    - 'overlapping': Clusters that overlap linearly.
    - 'moons': Crescent-shaped non-linear boundaries.
    - 'circles': Concentric non-linear boundaries.
    """
    np.random.seed(seed)
    if dataset_type == "separable":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=0.7, center_box=(-2.5, 2.5), random_state=seed)
        y = y % 2
    elif dataset_type == "overlapping":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.7, center_box=(-1.5, 1.5), random_state=seed)
        y = y % 2
    elif dataset_type == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    elif dataset_type == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.4, random_state=seed)
    else:
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.0, random_state=seed)
        y = y % 2
    return X, y

def fit_svm_model(X, y, kernel="linear", C=1.0, gamma="scale", degree=3):
    """
    Fits a Support Vector Classifier (SVC).
    """
    degree_val = int(degree)
    model = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree_val, probability=True, random_state=42)
    model.fit(X, y)
    return model

def plot_svm_boundary(X, y, model, highlight_support_vectors=True, kernel="linear", C=1.0, gamma="scale", degree=3,
                      show_margins=False):
    """
    Computes dense predictions and renders the SVM decision boundary with contour overlays
    and circular support vector markers.

    With show_margins=True, the boundary is drawn from the SVM's own decision function
    (f(x) = 0, solid) together with the margin edges (f(x) = ±1, dotted), instead of the
    P = 0.5 line from the Platt-scaled probabilities.
    """
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150),
                         np.linspace(y_min, y_max, 150))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # Predict probabilities for soft boundaries
    Z_prob = model.predict_proba(grid_points)[:, 1]
    Z = Z_prob.reshape(xx.shape)
    
    fig = go.Figure()
    
    # Render contour probability space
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
    
    if show_margins:
        D = model.decision_function(grid_points).reshape(xx.shape)
        # Decision boundary f(x) = 0
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, 150),
            y=np.linspace(y_min, y_max, 150),
            z=D,
            showscale=False,
            contours=dict(start=0, end=0, coloring='none'),
            line=dict(color='black', width=3),
            name='Decision boundary f(x) = 0',
            showlegend=True,
            hoverinfo='skip'
        ))
        # Margin edges f(x) = -1 and f(x) = +1
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, 150),
            y=np.linspace(y_min, y_max, 150),
            z=D,
            showscale=False,
            contours=dict(start=-1, end=1, size=2, coloring='none'),
            line=dict(color='black', width=2, dash='dot'),
            name='Margin f(x) = ±1',
            showlegend=True,
            hoverinfo='skip'
        ))
    else:
        # Hard threshold margin boundary line
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, 150),
            y=np.linspace(y_min, y_max, 150),
            z=Z,
            showscale=False,
            contours=dict(start=0.5, end=0.5, coloring='none'),
            line=dict(color='black', width=2, dash='dash'),
            hoverinfo='skip'
        ))
    
    # Scatter training data points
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
        
    # Draw green rings around support vectors
    if highlight_support_vectors and hasattr(model, 'support_vectors_'):
        sv = model.support_vectors_
        if len(sv) > 0:
            fig.add_trace(go.Scatter(
                x=sv[:, 0], y=sv[:, 1],
                mode='markers',
                name='Support Vectors',
                marker=dict(
                    color='rgba(0,0,0,0)',
                    size=14,
                    line=dict(width=1.5, color='#10B981'),
                ),
                hoverinfo='text',
                hovertext='Support Vector'
            ))
            
    score = model.score(X, y)
    hyperparams_str = f"Kernel={kernel.upper()} | C={C}"
    if kernel == "rbf":
        hyperparams_str += f" | Gamma={gamma}"
    elif kernel == "poly":
        hyperparams_str += f" | Degree={degree}"
        
    fig.update_layout(
        title=dict(
            text=f"<b>Support Vector Machine Boundary</b><br><span style='font-size:12px;color:gray'>Train accuracy: {score:.3f} | {hyperparams_str}</span>",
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
