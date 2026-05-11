import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

def generate_regression_data(n_samples=100, noise=10, slope=2, intercept=5):
    """Generates synthetic 1D data for regression."""
    X = np.linspace(0, 10, n_samples).reshape(-1, 1)
    y = slope * X.flatten() + intercept + np.random.normal(0, noise, n_samples)
    return X, y

def run_regression_and_plot(X, y, degree=1):
    """Runs polynomial regression and returns a Plotly figure."""
    # Create a pipeline that performs polynomial features then linear regression
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y.reshape(-1, 1))
    
    # Predict for smooth line visualization
    X_plot = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_plot = model.predict(X_plot)

    # Create Plotly Figure
    fig = px.scatter(x=X.flatten(), y=y, labels={'x': 'Feature', 'annot': 'Target'},
                     title=f"Polynomial Regression (degree={degree})")
    
    # Add the regression line
    fig.add_trace(go.Scatter(x=X_plot.flatten(), y=y_plot.flatten(), mode='lines', 
                             name=f'Degree {degree} Fit', line=dict(color='red')))
    
    return fig, model
