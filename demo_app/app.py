import streamlit as st
import sys
import os

# This line allows Streamlit to find the core_logic folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core_logic.knn_engine import generate_data, run_knn_and_plot
import streamlit as st

st.set_page_config(page_title="KNN Interactive Demo")

st.title("🤖 KNN Explorer")
st.write("Adjust the slider to see how the number of neighbors ($K$) affects the decision boundary.")

# Setup data
X, y = generate_data()

# Sidebar Controls
st.sidebar.header("Hyperparameters")
k_value = st.sidebar.slider("Number of Neighbors (K)", min_value=1, max_value=20, value=3)

# Execution
fig, model = run_knn_and_plot(k_value, X, y)

# Display Plot
st.plotly_chart(fig, use_container_width=True)

st.info(f"Currently viewing K={k_value}. Notice how a small K makes the boundary 'wiggly' (overfitting), while a large K makes it smoother (underfitting).")
