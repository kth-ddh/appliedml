import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

def generate_regression_data(n_samples=100, noise=2.0, seed=42):
    """Generates synthetic 1D nonlinear data for polynomial and regularization visualization."""
    np.random.seed(seed)
    # Generate X between -3 and 3
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    # Target function: a true cubic relationship
    y_true = 0.5 * (X.flatten() ** 3) - X.flatten() ** 2 + 0.5 * X.flatten() + 1.0
    y = y_true + np.random.normal(0, noise, n_samples)
    return X, y

def generate_collinear_data(n_samples=100, n_features=8, noise=1.5, seed=42):
    """
    Generates synthetic data with high collinearity to show Lasso vs Ridge feature selection.
    X_1 and X_2 are the only true informative features.
    X_3 to X_8 are highly correlated copies of X_1 and X_2.
    """
    np.random.seed(seed)
    # Two base features
    X_base = np.random.normal(0, 1, (n_samples, 2))
    
    # Highly correlated columns
    X_corr = []
    for i in range(n_features - 2):
        # Add slight random noise to base features to create high correlation
        base_col = X_base[:, i % 2]
        corr_col = base_col + np.random.normal(0, 0.05, n_samples)
        X_corr.append(corr_col.reshape(-1, 1))
        
    X = np.hstack([X_base] + X_corr)
    # True relationship depends only on feature 0 and feature 1
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + np.random.normal(0, noise, n_samples)
    return X, y

def fit_regression_model(X, y, model_type="Linear", degree=1, alpha=1.0, l1_ratio=0.5):
    """
    Fits standard OLS, Ridge, Lasso, or ElasticNet models with polynomial expansions.
    """
    # Select the model base
    if model_type == "Linear" or alpha == 0:
        base_model = LinearRegression()
    elif model_type == "Ridge":
        base_model = Ridge(alpha=alpha, random_state=42)
    elif model_type == "Lasso":
        base_model = Lasso(alpha=alpha, max_iter=10000, random_state=42)
    elif model_type == "ElasticNet":
        base_model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42)
    else:
        base_model = LinearRegression()

    # Create pipeline with standard scaler and polynomial features
    # Regularization is sensitive to feature scaling, so scaling is critical.
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        base_model
    )
    model.fit(X, y)
    return model

def plot_regression_fit(X, y, model, model_type="Linear", degree=1, alpha=1.0, X_test=None, y_test=None):
    """
    Generates a Plotly figure showing the data points and the fitted regression curve.
    Metrics in the title are computed on the training data. If X_test and y_test are
    given, the held-out points are drawn too and the test MSE is shown alongside.
    """
    # Predict over a smooth interval for visualization
    X_smooth = np.linspace(X.min() - 0.2, X.max() + 0.2, 300).reshape(-1, 1)
    y_pred = model.predict(X_smooth)

    fig = go.Figure()

    # Scatter of raw data
    fig.add_trace(go.Scatter(
        x=X.flatten(), y=y,
        mode='markers',
        name='Training Data',
        marker=dict(color='#4F46E5', size=8, opacity=0.75, line=dict(width=1, color='#312E81')),
    ))

    if X_test is not None and y_test is not None:
        fig.add_trace(go.Scatter(
            x=X_test.flatten(), y=y_test,
            mode='markers',
            name='Test Data (held out)',
            marker=dict(color='#F59E0B', size=8, symbol='diamond', opacity=0.85, line=dict(width=1, color='#92400E')),
        ))

    # Fitted curve
    label = f"{model_type} Fit (Degree {degree})"
    if model_type in ["Ridge", "Lasso", "ElasticNet"] and alpha > 0:
        label += f" [α={alpha}]"
        
    fig.add_trace(go.Scatter(
        x=X_smooth.flatten(), y=y_pred,
        mode='lines',
        name=label,
        line=dict(color='#EF4444', width=3)
    ))

    # Compute metrics for title
    y_train_pred = model.predict(X)
    mse = np.mean((y - y_train_pred) ** 2)
    r2 = model.score(X, y)
    metrics = f"Train MSE: {mse:.3f} | Train R²: {r2:.3f}"
    if X_test is not None and y_test is not None:
        test_mse = np.mean((y_test - model.predict(X_test)) ** 2)
        metrics += f" | Test MSE: {test_mse:.3f}"

    fig.update_layout(
        title=dict(
            text=f"<b>{model_type} Regression (Degree {degree})</b><br><span style='font-size:12px;color:gray'>{metrics}</span>",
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

def plot_coefficient_shrinkage(X, y, model_type="Ridge"):
    """
    Fits models across a grid of alphas and plots how coefficients shrink.
    This demonstrates feature selection (Lasso) vs parameter contraction (Ridge).
    """
    alphas = np.logspace(-4, 2, 50)
    coefs = []
    
    # Scale features first so regularization is balanced
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    for alpha in alphas:
        if model_type == "Ridge":
            clf = Ridge(alpha=alpha, random_state=42)
        elif model_type == "Lasso":
            clf = Lasso(alpha=alpha, max_iter=10000, random_state=42)
        else:
            clf = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=10000, random_state=42)
            
        clf.fit(X_scaled, y)
        coefs.append(clf.coef_)
        
    coefs = np.array(coefs)
    
    fig = go.Figure()
    
    # Colors for the features (X_1 and X_2 are true, others are correlated)
    colors = ['#10B981', '#10B981'] + ['#F59E0B'] * (X.shape[1] - 2)
    names = [f"True Feature X{i+1}" if i < 2 else f"Collinear Feature X{i+1}" for i in range(X.shape[1])]
    
    for i in range(X.shape[1]):
        fig.add_trace(go.Scatter(
            x=alphas, y=coefs[:, i],
            mode='lines+markers',
            name=names[i],
            line=dict(color=colors[i], width=2),
            marker=dict(size=4)
        ))
        
    fig.update_layout(
        title=dict(
            text=f"<b>{model_type} Coefficient Path (Regularization Shrinkage)</b><br><span style='font-size:12px;color:gray'>As α increases, coefficients shrink. Observe how Lasso zeroes out features!</span>",
            font=dict(size=15)
        ),
        xaxis=dict(
            title="Regularization Strength (α)",
            type="log",
            gridcolor='#E5E7EB',
            tickformat="e"
        ),
        yaxis=dict(title="Standardized Coefficient Weight", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='x unified',
        legend=dict(bgcolor='rgba(255,255,255,0.8)')
    )
    return fig

def generate_simple_linear_data(n_samples=15, slope=2.0, intercept=5.0, noise=3.0, outlier=False, seed=42):
    """
    Generates synthetic 1D linear data.
    If outlier is True, replaces the last sample with a massive outlier.
    """
    np.random.seed(seed)
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    y = slope * X.flatten() + intercept + np.random.normal(0, noise, n_samples)
    if outlier:
        # Add a major outlier
        y[-1] = y[-1] - 25.0
    return X, y

def fit_simple_regression_loss(X, y, loss_type="MSE"):
    """
    Fits a simple linear model y = beta_1 * x + beta_0 by minimizing MSE or MAE.
    Returns beta = [intercept, slope]
    """
    from scipy.optimize import minimize
    X_flat = X.flatten()
    y_flat = y.flatten()
    
    def loss_fn(beta):
        intercept, slope = beta
        predictions = slope * X_flat + intercept
        if loss_type == "MSE":
            return np.mean((y_flat - predictions) ** 2)
        elif loss_type == "MAE":
            return np.mean(np.abs(y_flat - predictions))
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
            
    # Initial guess
    init_guess = [np.mean(y_flat), 0.0]
    res = minimize(loss_fn, init_guess, method="Nelder-Mead")
    return res.x

def plot_simple_linear_fit_with_residuals(X, y, beta, loss_type="MSE"):
    """
    Plots the simple linear regression fit, showing residuals (vertical error lines).
    """
    intercept, slope = beta
    X_flat = X.flatten()
    y_flat = y.flatten()
    
    # Calculate predictions
    y_pred = slope * X_flat + intercept
    
    # Calculate losses
    mse = np.mean((y_flat - y_pred) ** 2)
    mae = np.mean(np.abs(y_flat - y_pred))
    
    fig = go.Figure()
    
    # Add vertical residual lines first
    show_legend = True
    for xi, yi, ypi in zip(X_flat, y_flat, y_pred):
        fig.add_trace(go.Scatter(
            x=[xi, xi], y=[yi, ypi],
            mode='lines',
            line=dict(color='gray', width=1.5, dash='dash'),
            showlegend=show_legend,
            name='Residuals (Errors)',
            hoverinfo='skip'
        ))
        show_legend = False
        
    # Add scatter plot of actual data
    fig.add_trace(go.Scatter(
        x=X_flat, y=y_flat,
        mode='markers',
        name='Actual Data',
        marker=dict(color='#4F46E5', size=10, line=dict(width=1, color='#312E81'))
    ))
    
    # Add regression line
    X_line = np.linspace(X_flat.min() - 0.5, X_flat.max() + 0.5, 100)
    y_line = slope * X_line + intercept
    fig.add_trace(go.Scatter(
        x=X_line, y=y_line,
        mode='lines',
        name=f'{loss_type}-Minimizing Line',
        line=dict(color='#EF4444', width=3)
    ))
    
    fig.update_layout(
        title=dict(
            text=f"<b>Linear Regression (Minimized {loss_type})</b><br><span style='font-size:12px;color:gray'>Formula: y = {slope:.2f}*x + {intercept:.2f} | MSE: {mse:.3f} | MAE: {mae:.3f}</span>",
            font=dict(size=16)
        ),
        xaxis=dict(title="Feature (x)", gridcolor='#E5E7EB'),
        yaxis=dict(title="Target (y)", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='closest',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor='rgba(255,255,255,0.8)')
    )
    return fig

def plot_loss_surface(X, y, current_slope, current_intercept, loss_type="MSE"):
    """
    Plots a 2D contour map of the Loss Surface (MSE or MAE) as a function of Slope and Intercept.
    Overlays a red marker representing the current user coordinates.
    """
    X_flat = X.flatten()
    y_flat = y.flatten()
    
    # Fit the optimal model to locate the minimum
    from scipy.optimize import minimize
    def opt_loss_fn(beta):
        intercept, slope = beta
        preds = slope * X_flat + intercept
        if loss_type == "MSE":
            return np.mean((y_flat - preds) ** 2)
        else:
            return np.mean(np.abs(y_flat - preds))
            
    res = minimize(opt_loss_fn, [np.mean(y_flat), 0.0], method="Nelder-Mead")
    opt_intercept, opt_slope = res.x
    
    # Generate grid bounds around optimal solution
    slope_range = np.linspace(opt_slope - 4.0, opt_slope + 4.0, 50)
    intercept_range = np.linspace(opt_intercept - 8.0, opt_intercept + 8.0, 50)
    
    slopes, intercepts = np.meshgrid(slope_range, intercept_range)
    losses = np.zeros_like(slopes)
    
    for i in range(slopes.shape[0]):
        for j in range(slopes.shape[1]):
            w = slopes[i, j]
            b = intercepts[i, j]
            preds = w * X_flat + b
            if loss_type == "MSE":
                losses[i, j] = np.mean((y_flat - preds) ** 2)
            else:
                losses[i, j] = np.mean(np.abs(y_flat - preds))
                
    fig = go.Figure()
    
    # Contour plot of loss values
    fig.add_trace(go.Contour(
        x=slope_range,
        y=intercept_range,
        z=losses,
        colorscale='Viridis',
        contours=dict(showlabels=True),
        colorbar=dict(title=f"{loss_type} Loss"),
        hoverinfo='skip'
    ))
    
    # Highlight global minimum point (optimal)
    fig.add_trace(go.Scatter(
        x=[opt_slope],
        y=[opt_intercept],
        mode='markers',
        name='Optimal Minimum',
        marker=dict(color='#10B981', size=12, symbol='star', line=dict(color='white', width=1))
    ))
    
    # Highlight current manual operating point
    fig.add_trace(go.Scatter(
        x=[current_slope],
        y=[current_intercept],
        mode='markers',
        name='Your Fit',
        marker=dict(color='#EF4444', size=14, symbol='circle', line=dict(color='white', width=2))
    ))
    
    fig.update_layout(
        title=dict(
            text=f"<b>{loss_type} Loss Surface</b><br><span style='font-size:12px;color:gray'>Goal: Navigate the Red Dot to the Star (Global Minimum)</span>",
            font=dict(size=15)
        ),
        xaxis=dict(title="Slope (Weight / w)", gridcolor='#E5E7EB'),
        yaxis=dict(title="Intercept (Bias / b)", gridcolor='#E5E7EB'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(bgcolor='rgba(255,255,255,0.8)', yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    return fig



def plot_regularization_geometry(beta_ols=(2.0, 0.6), budget=1.0):
    """
    Side-by-side view of why Lasso gives exact zeros and Ridge does not.

    Each panel shows elliptical contours of the RSS loss around the unpenalized
    OLS solution, the constraint region (L2 circle or L1 diamond) of size `budget`,
    and the constrained optimum: the first point where an RSS contour touches the region.
    """
    from plotly.subplots import make_subplots

    b_ols = np.array(beta_ols, dtype=float)
    # Correlated features give tilted elliptical RSS contours
    A = np.array([[1.0, 0.6], [0.6, 1.0]])

    def rss(b):
        d = b - b_ols
        return d @ A @ d

    # Points on the boundary of each constraint region
    t = np.linspace(0, 2 * np.pi, 4000)
    boundaries = {
        "L2": budget * np.c_[np.cos(t), np.sin(t)],
        "L1": budget * np.c_[np.cos(t), np.sin(t)] / (np.abs(np.cos(t)) + np.abs(np.sin(t)))[:, None],
    }

    grid = np.linspace(-1.6, 3.0, 200)
    B1, B2 = np.meshgrid(grid, grid)
    D1, D2 = B1 - b_ols[0], B2 - b_ols[1]
    Z = A[0, 0] * D1 ** 2 + 2 * A[0, 1] * D1 * D2 + A[1, 1] * D2 ** 2

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=("Ridge (L2): circle → shrinks, rarely zero",
                                        "Lasso (L1): diamond → corners give exact zeros"))

    for col, key in enumerate(["L2", "L1"], start=1):
        pts = boundaries[key]
        losses = np.array([rss(p) for p in pts])
        best = pts[np.argmin(losses)]
        level = losses.min()

        fig.add_trace(go.Contour(
            x=grid, y=grid, z=Z,
            contours=dict(coloring='lines', start=level, end=level * 9, size=level * 2),
            line=dict(width=1.5), colorscale=[[0, '#6B7280'], [1, '#6B7280']],
            showscale=False, hoverinfo='skip', showlegend=False,
        ), row=1, col=col)
        # Contour that just touches the constraint region
        fig.add_trace(go.Contour(
            x=grid, y=grid, z=Z,
            contours=dict(coloring='none', start=level, end=level, size=1),
            line=dict(width=3, color='#EF4444'),
            showscale=False, hoverinfo='skip', showlegend=False,
        ), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=np.append(pts[:, 0], pts[0, 0]), y=np.append(pts[:, 1], pts[0, 1]),
            mode='lines', fill='toself', fillcolor='rgba(79,70,229,0.15)',
            line=dict(color='#4F46E5', width=2), name='Constraint region',
            showlegend=(col == 1), hoverinfo='skip',
        ), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=[b_ols[0]], y=[b_ols[1]], mode='markers+text',
            marker=dict(color='#111827', size=10), text=["OLS β̂"], textposition='top right',
            name='Unpenalized OLS solution', showlegend=(col == 1),
        ), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=[best[0]], y=[best[1]], mode='markers+text',
            marker=dict(color='#10B981', size=14, symbol='star', line=dict(color='white', width=1)),
            text=[f"({best[0]:.2f}, {best[1]:.2f})"], textposition='bottom right',
            name='Regularized solution', showlegend=(col == 1),
        ), row=1, col=col)

        fig.update_xaxes(title_text="β₁", range=[-1.6, 3.0], zeroline=True, zerolinecolor='#111827',
                         gridcolor='#E5E7EB', row=1, col=col)
        fig.update_yaxes(title_text="β₂", range=[-1.6, 3.0], zeroline=True, zerolinecolor='#111827',
                         gridcolor='#E5E7EB', scaleanchor=f"x{'' if col == 1 else col}", row=1, col=col)

    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
    )
    return fig
