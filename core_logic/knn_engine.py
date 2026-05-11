import numpy as np
import plotly.express as px
from sklearn.datasets import make_blobs
from sklearn.neighbors import KNeighborsClassifier

def generate_data(n_samples=300):
    """Generates synthetic 2D data for classification."""
    X, y = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.5, random_state=42)
    return X, y

def run_knn_and_plot(k, X, y):
    """Runs KNN and returns a Plotly figure."""
    model = KNeighborsClassifier(n_neighbors=int(k))
    model.fit(X, y)
    
    # Predict boundaries for visualization
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min()-1, X[:, 0].max()+1, 100),
                         np.linspace(X[:, 1].min()-1, X[:, 1].max()+1, 100))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    # Create Plotly Figure
    fig = px.scatter(x=X[:, 0], y=X[:, 1], color=y.astype(str), 
                     title=f"KNN Decision Boundary (k={int(k)})",
                     labels={'x': 'Feature 1', 'y': 'Feature 2'})
    
    # Add contour/boundary effect using contours from Z
    fig.add_trace(px.density_contour(x=xx.flatten(), y=yy.flatten(), z=Z.flatten()).data[0])
    
    return fig, model
