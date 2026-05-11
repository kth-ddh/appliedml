import numpy as np
import plotly.graph_objects as go
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def generate_bias_variance_data(n_samples=100, noise=0.2):
    """Generates sine wave data with noise."""
    X = np.linspace(0, 2 * np.pi, n_samples).reshape(-1, 1)
    y = np.sin(X).flatten() + np.random.normal(0, noise, n_samples)
    return X, y

def compute_bias_variance_errors(X_train, y_train, X_test, y_test, max_degree=10):
    """Computes MSE for training and testing sets across different polynomial degrees."""
    degrees = range(1, max_degree + 1)
    train_errors = []
    test_errors = []

    for degree in degrees:
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X_train, y_train)
        
        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)
        
        train_errors.append(mean_squared_error(y_train, train_preds))
        test_errors.append(mean_squared_error(y_test, test_preds))
        
    return list(degrees), train_errors, test_errors

def plot_bias_variance_tradeoff(degrees, train_errors, test_errors):
    """Returns a Plotly figure showing the error curves."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=degrees, y=train_errors, mode='lines+markers',
                             name='Training Error', line=dict(color='blue')))
    
    fig.add_trace(go.Scatter(x=degrees, y=test_errors, mode='lines+markers',
                             name='Testing Error', line=dict(color='red')))
    
    fig.update_layout(
        title="Bias-Variance Tradeoff",
        xaxis_title="Polynomial Degree (Complexity)",
        yaxis_title="Mean Squared Error (MSE)",
        legend_title="Error Type"
    )
    
    return fig
