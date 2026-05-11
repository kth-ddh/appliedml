import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

def generate_kmeans_data(n_samples=300, centers=3, cluster_std=1.0, random_state=42):
    """Generates synthetic 2D data for clustering."""
    X, y = make_blobs(n_samples=n_samples, centers=centers, cluster_std=cluster_std, random_state=random_state)
    return X, y

def run_kmeans_and_plot(X, n_clusters):
    """Runs K-Means and returns a Plotly figure."""
    kmeans = KMeans(n_clusters=int(n_clusters), n_init='auto', random_state=42)
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    # Create Plotly Figure
    fig = px.scatter(x=X[:, 0], y=X[:, 1], color=labels.astype(str),
                     title=f"K-Means Clustering (k={int(n_clusters)})",
                     labels={'x': 'Feature 1', 'y': 'Feature 2'},
                     color_continuous_scale=px.colors.qualitative.Safe)
    
    # Add centroids to the plot using graph_objects for better control
    fig.add_trace(
        go.Scatter(
            x=centroids[:, 0],
            y=centroids[:, 1],
            mode='markers',
            marker=dict(color='black', size=15, symbol='x', line=dict(width=2, color='white')),
            name='Centroids'
        )
    )
    
    return fig, kmeans
