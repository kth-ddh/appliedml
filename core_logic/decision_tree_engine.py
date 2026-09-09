import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import make_moons, make_circles, make_blobs
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

def generate_tree_data(dataset_type="moons", n_samples=300, noise=0.2, seed=42):
    """
    Generates synthetic 2D datasets for classification or 1D datasets for regression.
    """
    np.random.seed(seed)
    if dataset_type == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
        return X, y
    elif dataset_type == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=seed)
        return X, y
    elif dataset_type == "blobs":
        X, y = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.2, random_state=seed)
        return X, y
    elif dataset_type == "regression_step":
        # Generate 1D step-like data for regression
        X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
        y = np.sign(X).flatten() * 2.0 + np.sin(X.flatten() * 2.0) + np.random.normal(0, 0.4, n_samples)
        return X, y
    else:
        # Default fallback
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
        return X, y

def fit_tree_model(X, y, task_type="classification", max_depth=None, min_samples_split=2, criterion="gini"):
    """
    Fits a DecisionTreeClassifier or DecisionTreeRegressor.
    """
    # Clean up max_depth input from slider (if depth is 0 or very large, treat as None/unlimited)
    if max_depth is not None and (max_depth == 0 or max_depth < 1):
        depth_val = None
    else:
        depth_val = max_depth

    if task_type == "classification":
        # Validate classifier criteria
        if criterion not in ["gini", "entropy", "log_loss"]:
            criterion = "gini"
        model = DecisionTreeClassifier(
            max_depth=depth_val,
            min_samples_split=int(min_samples_split),
            criterion=criterion,
            random_state=42
        )
    else:
        # Validate regressor criteria
        if criterion not in ["squared_error", "absolute_error", "friedman_mse", "poisson"]:
            criterion = "squared_error"
        model = DecisionTreeRegressor(
            max_depth=depth_val,
            min_samples_split=int(min_samples_split),
            criterion=criterion,
            random_state=42
        )
        
    model.fit(X, y)
    return model

def plot_tree_decision_boundary(X, y, model, max_depth=None, min_samples_split=2, criterion="gini"):
    """
    Computes meshgrid predictions and renders a premium Plotly contours plot for classification.
    """
    # Define grid boundaries
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # Predict probabilities or classes
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)
    
    # Premium color palettes for distinct classes
    colorscale = [[0.0, '#EEF2FF'], [0.5, '#ECFDF5'], [1.0, '#FEF2F2']]
    
    fig = go.Figure()
    
    # Add decision regions using contour
    fig.add_trace(go.Contour(
        x=np.linspace(x_min, x_max, 100),
        y=np.linspace(y_min, y_max, 100),
        z=Z,
        showscale=False,
        opacity=0.45,
        colorscale='Viridis',
        contours=dict(start=0, end=len(np.unique(y))-1, size=1),
        hoverinfo='skip'
    ))
    
    # Scatter plot of raw data points
    unique_classes = np.unique(y)
    marker_colors = ['#4F46E5', '#10B981', '#EF4444', '#F59E0B']
    
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        fig.add_trace(go.Scatter(
            x=X[mask, 0], y=X[mask, 1],
            mode='markers',
            name=f'Class {cls}',
            marker=dict(
                color=marker_colors[idx % len(marker_colors)],
                size=8,
                opacity=0.85,
                line=dict(width=1, color='#1F2937')
            )
        ))

    # Construct clean title
    depth_str = f"Max Depth: {max_depth}" if max_depth else "Max Depth: Unlimited"
    fig.update_layout(
        title=dict(
            text=f"<b>Decision Tree Classifier</b><br><span style='font-size:12px;color:gray'>{depth_str} | Split criterion: {criterion} | Min samples split: {min_samples_split}</span>",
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

def plot_tree_regression_fit(X, y, model, max_depth=None, min_samples_split=2, criterion="squared_error"):
    """
    Renders step function fit for Decision Tree Regressor.
    """
    X_smooth = np.linspace(X.min() - 0.2, X.max() + 0.2, 500).reshape(-1, 1)
    y_pred = model.predict(X_smooth)
    
    fig = go.Figure()
    
    # Scatter plot of data points
    fig.add_trace(go.Scatter(
        x=X.flatten(), y=y,
        mode='markers',
        name='Training Data',
        marker=dict(color='#4F46E5', size=8, opacity=0.75, line=dict(width=1, color='#312E81'))
    ))
    
    # Step predictions
    depth_str = f"Max Depth: {max_depth}" if max_depth else "Max Depth: Unlimited"
    fig.add_trace(go.Scatter(
        x=X_smooth.flatten(), y=y_pred,
        mode='lines',
        name=f'Tree Step Fit ({depth_str})',
        line=dict(color='#EF4444', width=3, shape='hv')  # 'hv' specifies horizontal-vertical stair steps
    ))
    
    fig.update_layout(
        title=dict(
            text=f"<b>Decision Tree Regressor (Staircase Fit)</b><br><span style='font-size:12px;color:gray'>{depth_str} | Criterion: {criterion} | Min samples split: {min_samples_split}</span>",
            font=dict(size=16)
        ),
        xaxis=dict(title="Feature (X)", gridcolor='#E5E7EB'),
        yaxis=dict(title="Target (y)", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='closest',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor='rgba(255,255,255,0.8)')
    )
    return fig
