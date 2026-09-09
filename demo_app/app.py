import streamlit as st
import numpy as np
import sys
import os
from sklearn.preprocessing import StandardScaler

# Allow Streamlit to find the core_logic folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import core logic engines
from core_logic.knn_engine import generate_data as generate_knn_data, run_knn_and_plot
from core_logic.regression_regularization_engine import (
    generate_regression_data,
    generate_collinear_data,
    fit_regression_model,
    plot_regression_fit,
    plot_coefficient_shrinkage,
    generate_simple_linear_data,
    fit_simple_regression_loss,
    plot_simple_linear_fit_with_residuals,
    plot_loss_surface
)
from core_logic.decision_tree_engine import (
    generate_tree_data,
    fit_tree_model,
    plot_tree_decision_boundary,
    plot_tree_regression_fit
)
from core_logic.logistic_regression_engine import (
    generate_logistic_data,
    fit_logistic_model,
    plot_logistic_boundary
)
from core_logic.svm_engine import (
    generate_svm_data,
    fit_svm_model,
    plot_svm_boundary
)
from core_logic.model_evaluation_engine import (
    generate_split_data,
    plot_split_partitions,
    fit_metrics_model,
    compute_metrics,
    plot_confusion_matrix,
    plot_pr_tradeoff_curve,
    plot_kfold_folds,
    generate_roc_data,
    plot_roc_curve
)

# Set page configuration with a premium look
st.set_page_config(
    page_title="Applied ML Interactive Workspace",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling for HSL color system and rounded containers
st.markdown("""
<style>
    .reportview-container {
        background: #F9FAFB;
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .header-style {
        font-family: 'Inter', sans-serif;
        color: #1E1B4B;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .subheader-style {
        color: #4F46E5;
        font-weight: 600;
        margin-bottom: 1.5rem;
    }
    .info-card {
        background-color: #EEF2FF;
        border-left: 5px solid #6366F1;
        padding: 1.2rem;
        border-radius: 8px;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        color: #312E81;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# Main Title Header
st.markdown("<h1 class='header-style'>🎓 Applied Machine Learning & Data Mining</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader-style'>Interactive Sandbox: Decoupling Mathematical Logic from UI Presentation</p>", unsafe_allow_html=True)

# Sidebar Navigation Mode
st.sidebar.markdown("### 🛠️ Workspace Selection")
mode = st.sidebar.selectbox(
    "Choose an algorithm or tool to explore:",
    [
        "🤖 K-Nearest Neighbors (KNN)",
        "📈 Regression & Regularization (L1/L2)",
        "🌳 Decision Trees (Classification/Regression)",
        "📊 Logistic Regression",
        "🛡️ Support Vector Machines (SVM)",
        "📊 Train / Val / Test Splits",
        "🎯 Precision & Recall Explorer",
        "🔄 K-Fold Cross-Validation",
        "📈 ROC-AUC Curves"
    ]
)

st.sidebar.markdown("---")

# ==========================================
# WORKSPACE 1: K-NEAREST NEIGHBORS
# ==========================================
if mode == "🤖 K-Nearest Neighbors (KNN)":
    st.header("🤖 K-Nearest Neighbors Explorer")
    st.markdown("""
    Explore how the value of **K** (the number of neighbors considered) defines the model's decision boundaries.
    * **Low K** (e.g. K=1) fits the training data extremely closely, capturing noise (High Variance / Overfitting).
    * **High K** averages over larger neighborhoods, resulting in smooth boundaries (High Bias / Underfitting).
    """)

    # Sidebar parameters
    st.sidebar.header("KNN Hyperparameters")
    k_value = st.sidebar.slider("Number of Neighbors (K)", min_value=1, max_value=25, value=5)
    
    # Generate and run existing KNN engine
    X, y = generate_knn_data(n_samples=300)
    fig, model = run_knn_and_plot(k_value, X, y)
    
    # Canvas Layout
    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 💡 KNN Analysis
        * **Current K**: `{k_value}`
        * **Boundary complexity**: {"Extremely High (overfitting)" if k_value <= 2 else "Smooth & Stable" if k_value < 15 else "Oversimplified (underfitting)"}
        * **Decision rule**: Voting scheme where a point gets assigned to the majority class among its closest `{k_value}` neighbors in Euclidean distance.
        """)
        st.markdown("<div class='info-card'><b>Key takeaway</b>: Lowering K shifts the model towards high-variance, raising K shifts it towards high-bias. Finding the golden 'elbow' minimizes test error.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 2: REGRESSION & REGULARIZATION
# ==========================================
elif mode == "📈 Regression & Regularization (L1/L2)":
    st.header("📈 Regression & Regularization Workspace")
    
    # Sidebar sub-mode selection
    st.sidebar.markdown("### 🔍 Workspace Sub-Mode")
    sub_mode = st.sidebar.radio(
        "Explore Style:",
        ["⚙️ Automated Regularized Fits", "🎮 Manual Parameter Playground"]
    )
    st.sidebar.markdown("---")

    if sub_mode == "⚙️ Automated Regularized Fits":
        st.markdown("""
        Explore how **Polynomial Degree** increases model capacity, and how regularization techniques penalize large weights to prevent overfitting.
        * **L2 Ridge**: Shrinks coefficients smoothly towards zero but keeps all features (quadratic penalty: $\\alpha \\sum \\beta^2$).
        * **L1 Lasso**: Performs feature selection by shrinking coefficients to exactly zero (absolute penalty: $\\alpha \\sum |\\beta|$).
        * **ElasticNet**: Blends L1 and L2 penalties using the **L1 Ratio** parameter.
        """)

        # Sidebar parameters for Automated Fit
        st.sidebar.header("Dataset Options")
        noise = st.sidebar.slider("Data Noise Level", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
        
        st.sidebar.header("Model Hyperparameters")
        model_type = st.sidebar.selectbox("Regularization Type", ["Linear", "Ridge", "Lasso", "ElasticNet"])
        degree = st.sidebar.slider("Polynomial Degree", min_value=1, max_value=10, value=3)
        
        alpha = 0.0
        l1_ratio = 0.5
        if model_type != "Linear":
            alpha = st.sidebar.selectbox("Regularization Strength (α)", [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0], index=5)
            if model_type == "ElasticNet":
                l1_ratio = st.sidebar.slider("L1 Ratio (0 = L2 Ridge, 1 = L1 Lasso)", min_value=0.0, max_value=1.0, value=0.5, step=0.1)

        # Generate & Fit
        X_reg, y_reg = generate_regression_data(n_samples=80, noise=noise)
        model_reg = fit_regression_model(X_reg, y_reg, model_type=model_type, degree=degree, alpha=alpha, l1_ratio=l1_ratio)
        fig_fit = plot_regression_fit(X_reg, y_reg, model_reg, model_type=model_type, degree=degree, alpha=alpha)

        X_col, y_col = generate_collinear_data(n_samples=100, noise=1.5)
        fig_shrinkage = plot_coefficient_shrinkage(X_col, y_col, model_type=model_type if model_type != "Linear" else "Ridge")

        # Layout
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_fit, use_container_width=True)
            st.markdown(f"""
            ### 📈 Fitting Analysis
            * **Degree**: `{degree}` | **Model**: `{model_type}` {"[α=" + str(alpha) + "]" if model_type != "Linear" else ""}
            * Notice how a high polynomial degree (e.g. 7+) with `Linear` regression (OLS) creates extreme waves at the boundary edges (overfitting).
            * Applying `Ridge` or `Lasso` with an $\\alpha > 0.01$ stabilizes the fitted curve by shrinking high-order polynomial parameters.
            """)
        with col2:
            st.plotly_chart(fig_shrinkage, use_container_width=True)
            st.markdown("""
            ### 🧬 Collinearity & Coefficient Paths
            * This chart displays the standardized parameter weights of a model fitted on collinear features.
            * **Lasso (L1)**: Notice how features drop to **exactly 0** as $\\alpha$ increases. Lasso performs feature selection!
            * **Ridge (L2)**: Standardized weights contract smoothly but asymptotially approach zero without being set to exactly zero.
            """)

        st.markdown("<div class='info-card'><b>Theoretical Insight</b>: Regularization shrinks weights by modifying the loss function. Regularization is extremely sensitive to feature scaling, which is why our core engine automatically implements standard scaling before fitting models!</div>", unsafe_allow_html=True)

    else:
        # Manual parameter playground
        st.markdown("""
        ### 🎮 Manual Parameter Playground (Google ML Crash Course Style)
        Manually adjust the **Slope (Weight / $w$)** and **Intercept (Bias / $b$)** of a regression line to minimize the cost functions.
        * **Residuals (Dashed Lines)**: Show the vertical errors $y_i - \\hat{y}_i$.
        * **Loss Surface Contour**: Visualizes the loss landscape. **Your goal is to drag the Red Dot into the Star (the global minimum).**
        * **Outlier Impact**: Toggle the outlier dataset to see how MSE (L2) loss is dragged towards it, while MAE (L1) loss remains robust!
        """)

        # Sidebar manual parameters
        st.sidebar.header("Dataset Options")
        dataset_type = st.sidebar.selectbox("Linear Dataset", ["Standard Linear Data", "Linear Data with Outlier"])
        
        st.sidebar.header("Loss Configuration")
        loss_type = st.sidebar.radio("Loss Metric", ["MSE (L2 Loss)", "MAE (L1 Loss)"])
        loss_key = "MSE" if "MSE" in loss_type else "MAE"

        # Fit target model to determine slider boundaries
        X_simple, y_simple = generate_simple_linear_data(n_samples=15, slope=2.0, intercept=5.0, noise=3.0, outlier=(dataset_type == "Linear Data with Outlier"))
        opt_intercept, opt_slope = fit_simple_regression_loss(X_simple, y_simple, loss_type=loss_key)

        st.sidebar.header("Manual Parameters")
        w_val = st.sidebar.slider("Slope (Weight / w)", min_value=float(np.round(opt_slope - 4.0, 1)), max_value=float(np.round(opt_slope + 4.0, 1)), value=0.0, step=0.1)
        b_val = st.sidebar.slider("Intercept (Bias / b)", min_value=float(np.round(opt_intercept - 8.0, 1)), max_value=float(np.round(opt_intercept + 8.0, 1)), value=0.0, step=0.2)

        # Plot fits
        fig_fit_man = plot_simple_linear_fit_with_residuals(X_simple, y_simple, [b_val, w_val], loss_type=loss_key)
        fig_surf = plot_loss_surface(X_simple, y_simple, w_val, b_val, loss_type=loss_key)

        # Render plots side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_fit_man, use_container_width=True)
        with col2:
            st.plotly_chart(fig_surf, use_container_width=True)

        # Calculated loss cards
        y_flat = y_simple.flatten()
        preds = w_val * X_simple.flatten() + b_val
        curr_mse = np.mean((y_flat - preds) ** 2)
        curr_mae = np.mean(np.abs(y_flat - preds))

        opt_preds = opt_slope * X_simple.flatten() + opt_intercept
        opt_mse = np.mean((y_flat - opt_preds) ** 2)
        opt_mae = np.mean(np.abs(y_flat - opt_preds))

        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric("📏 L2 Loss (MSE)", f"{curr_mse:.3f}", delta=f"{curr_mse - opt_mse:.3f}", delta_color="inverse")
        with m_col2:
            st.metric("📐 L1 Loss (MAE)", f"{curr_mae:.3f}", delta=f"{curr_mae - opt_mae:.3f}", delta_color="inverse")
        with m_col3:
            st.metric("⭐ Minimum Loss Achievable", f"{opt_mse:.3f} (MSE) | {opt_mae:.3f} (MAE)")

        st.markdown(f"""
        * **Optimal parameters for this dataset**: Slope = `{opt_slope:.2f}`, Intercept = `{opt_intercept:.2f}`.
        * Observe how the **MSE (L2)** loss surface has a smooth paraboloid shape.
        * Observe how the **MAE (L1)** loss surface is sharper at the minimum.
        * Notice that when the **outlier dataset** is loaded, the OLS/MSE optimal parameters are heavily dragged away from the bulk of the data.
        """)

# ==========================================
# WORKSPACE 3: DECISION TREES
# ==========================================
elif mode == "🌳 Decision Trees (Classification/Regression)":
    st.header("🌳 Decision Tree Explorer")
    st.markdown("""
    Explore how Decision Trees recursively partition feature space into rectangular subdivisions.
    * **Classification Trees**: Split the feature space to maximize purity (minimizing Gini Impurity or Entropy).
    * **Regression Trees**: Segment feature space into steps that minimize Mean Squared Error (MSE).
    * Trees are highly prone to **overfitting** when `Max Depth` is unlimited, resulting in thin, highly specific branches that memorize noise.
    """)

    # Sidebar parameters
    st.sidebar.header("Task Selection")
    task_type = st.sidebar.selectbox("Model Task", ["Classification", "Regression"])
    
    st.sidebar.header("Dataset Options")
    if task_type == "Classification":
        dataset_type = st.sidebar.selectbox("Data Pattern", ["moons", "circles", "blobs"])
        noise_dt = st.sidebar.slider("Noise Level", 0.0, 0.8, 0.2, 0.05)
    else:
        dataset_type = "regression_step"
        noise_dt = st.sidebar.slider("Noise Level", 0.1, 2.0, 0.4, 0.1)

    st.sidebar.header("Tree Hyperparameters")
    # Max depth with slider and option to set as Unlimited
    use_unlimited = st.sidebar.checkbox("Unlimited Max Depth", value=False)
    if use_unlimited:
        max_depth = None
    else:
        max_depth = st.sidebar.slider("Max Tree Depth", min_value=1, max_value=12, value=4)

    min_samples_split = st.sidebar.slider("Minimum Samples per Split", min_value=2, max_value=40, value=2)
    
    if task_type == "Classification":
        criterion = st.sidebar.selectbox("Splitting Criterion", ["gini", "entropy", "log_loss"])
    else:
        criterion = st.sidebar.selectbox("Splitting Criterion", ["squared_error", "absolute_error"])

    # Generate Data & Fit model
    X_dt, y_dt = generate_tree_data(dataset_type=dataset_type, n_samples=300, noise=noise_dt)
    model_dt = fit_tree_model(
        X_dt, y_dt,
        task_type=task_type.lower(),
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        criterion=criterion
    )

    # Render Visuals
    col1, col2 = st.columns([3, 1])
    with col1:
        if task_type == "Classification":
            fig_dt = plot_tree_decision_boundary(X_dt, y_dt, model_dt, max_depth=max_depth, min_samples_split=min_samples_split, criterion=criterion)
        else:
            fig_dt = plot_tree_regression_fit(X_dt, y_dt, model_dt, max_depth=max_depth, min_samples_split=min_samples_split, criterion=criterion)
        st.plotly_chart(fig_dt, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 🌳 Tree Complexity
        * **Current Max Depth**: `{max_depth if max_depth else 'Unlimited'}`
        * **Minimum Samples to Split**: `{min_samples_split}`
        * **Task**: `{task_type}`
        """)
        if task_type == "Classification":
            st.markdown("""
            * **Boundary Nature**: Note how decision tree borders are always **axis-aligned** (horizontal/vertical lines). This is because the splits are made on one single feature at a time!
            * **Overfitting**: An unlimited depth tree creates specific isolated 'islands' to capture singular outliers.
            """)
        else:
            st.markdown("""
            * **Staircase Fit**: Notice that the tree fits the continuous target using discrete stair steps. 
            * A decision tree regressor predicts the constant mean value of all training points that land inside that particular leaf leaf region.
            """)
        st.markdown("<div class='info-card'><b>Pruning strategy</b>: Controlling Max Depth or increasing Min Samples Split prevents the tree from splitting recursively down to tiny leaf sizes, improving generalization.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 4: LOGISTIC REGRESSION
# ==========================================
elif mode == "📊 Logistic Regression":
    st.header("📊 Logistic Regression Explorer")
    st.markdown("""
    Explore **Logistic Regression**, a fundamental linear model used for binary classification.
    * It maps a linear hyperplane combination of features to class probabilities using the **Sigmoid function**.
    * Shading displays the continuous probability gradient of the prediction space ($P(y=1)$).
    * The dashed line represents the exact **decision threshold** where $P(y=1) = 0.5$.
    """)

    # Sidebar inputs
    st.sidebar.header("Dataset Options")
    dataset_type = st.sidebar.selectbox("Data Pattern", ["separable", "overlapping", "moons"])
    noise = st.sidebar.slider("Dataset Noise Level", min_value=0.01, max_value=0.8, value=0.15, step=0.05)
    
    st.sidebar.header("Model Hyperparameters")
    penalty = st.sidebar.selectbox("Regularization Penalty", ["l2", "l1"])
    C = st.sidebar.selectbox("Inverse Regularization Strength (C)\n(Small C = Strong Penalty)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], index=3)

    # Generate, Scale, and Fit
    X_raw, y_cls = generate_logistic_data(dataset_type=dataset_type, n_samples=250, noise=noise)
    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_raw)
    model_lr = fit_logistic_model(X_cls, y_cls, C=C, penalty=penalty)

    # Render Visuals
    fig_lr = plot_logistic_boundary(X_cls, y_cls, model_lr, C=C, penalty=penalty)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig_lr, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 📊 Logistic Analysis
        * **Geometry**: `{dataset_type.capitalize()}`
        * **Penalty**: `{penalty.upper()}` | **Strength (C)**: `{C}`
        * **Regularization effect**:
          * A **small C** forces weights towards 0, making the sigmoid slope shallower (high bias).
          * A **large C** permits weights to grow to fit the points tightly, making the probability transition sharp and steep (high variance).
        """)
        st.markdown("<div class='info-card'><b>Loss Metric</b>: Logistic Regression minimizes Cross-Entropy Loss. Because regularization penalizes absolute or squared weights, features must be standardized so penalties are balanced.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 5: SUPPORT VECTOR MACHINES (SVM)
# ==========================================
elif mode == "🛡️ Support Vector Machines (SVM)":
    st.header("🛡️ Support Vector Machines Explorer")
    st.markdown("""
    Explore **Support Vector Machines (SVM)**, a classifier that separates classes by maximizing the margin gap.
    * **Support Vectors**: The highlighted circles denote the boundary points that directly construct the margin hyperplane.
    * **Kernel Trick**: Map non-linear distributions (like moons or circles) into a higher-dimensional space where they become linearly separable.
    """)

    # Sidebar inputs
    st.sidebar.header("Dataset Options")
    dataset_type = st.sidebar.selectbox("Data Pattern", ["separable", "overlapping", "moons", "circles"])
    noise = st.sidebar.slider("Dataset Noise Level", min_value=0.01, max_value=0.8, value=0.15, step=0.05)
    
    st.sidebar.header("SVM Hyperparameters")
    kernel = st.sidebar.selectbox("Kernel Function", ["linear", "rbf", "poly"])
    C = st.sidebar.selectbox("Margin Constraint Cost (C)\n(Small C = Softer Margin)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], index=3)
    
    gamma_val = "scale"
    degree_val = 3
    if kernel == "rbf":
        gamma_val = st.sidebar.slider("RBF Gamma (Kernel Width)", min_value=0.05, max_value=10.0, value=1.0, step=0.05)
    elif kernel == "poly":
        degree_val = st.sidebar.slider("Polynomial Degree", min_value=1, max_value=5, value=3)

    highlight_support_vectors = st.sidebar.checkbox("Highlight Support Vectors", value=True)

    # Generate, Scale, and Fit
    X_raw, y_cls = generate_svm_data(dataset_type=dataset_type, n_samples=250, noise=noise)
    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_raw)
    model_svm = fit_svm_model(X_cls, y_cls, kernel=kernel, C=C, gamma=gamma_val, degree=degree_val)

    # Render Visuals
    fig_svm = plot_svm_boundary(
        X_cls, y_cls, model_svm,
        highlight_support_vectors=highlight_support_vectors,
        kernel=kernel, C=C, gamma=gamma_val, degree=degree_val
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig_svm, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 🛡️ Margin Analysis
        * **Kernel**: `{kernel.upper()}` | **Cost (C)**: `{C}`
        * **Support Vectors count**: `{len(model_svm.support_) if hasattr(model_svm, 'support_') else 'N/A'}` (out of 250 points)
        * **Hyperparameter Insights**:
          * **Linear Kernel**: Draws straight axis hyperplanes. Fails completely on concentric circles.
          * **RBF Kernel**: Can shape complex closed boundary loops. Higher **Gamma** yields highly localized boundary curves.
          * **Cost C**: Large C strictly punishes margin violations (fewer support vectors, wiggly boundary). Small C tolerates violations (more support vectors, smoother boundary).
        """)
        st.markdown("<div class='info-card'><b>Maximum Margin</b>: An SVM is unique because moving points *outside* the support vector boundary does not affect the decision line at all! Only the support vectors influence the fit.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 6: TRAIN / VAL / TEST SPLITS
# ==========================================
elif mode == "📊 Train / Val / Test Splits":
    st.header("📊 Dataset Partitions Explorer")
    st.markdown("""
    Explore how datasets are divided into **Training**, **Validation**, and **Testing** subsets.
    * **Training Set**: Used to fit model parameters ($\beta$ weights, tree structures, etc.).
    * **Validation Set**: Used to evaluate hyperparameters ($K$ neighbors, tree depth, regularization $\\alpha$, SVM kernels). It guides model selection and prevents overfitting to train data.
    * **Test Set**: Completely isolated during development. Evaluates the selected model's true final generalization capability.
    """)

    # Sidebar inputs
    st.sidebar.header("Partition Proportions")
    train_p = st.sidebar.slider("Training Proportion", 0.40, 0.90, 0.60, 0.05)
    
    # Validation proportions must respect (1.0 - train_p) leaving at least 5% for test
    max_val_p = float(np.round(0.95 - train_p, 2))
    val_p = st.sidebar.slider("Validation Proportion", 0.05, max_val_p, min(0.20, max_val_p), 0.05)
    
    test_p = float(np.round(1.0 - train_p - val_p, 2))
    
    st.sidebar.markdown(f"""
    **Current Split Split Ratios**:
    * **Train**: `{train_p*100:.0f}%`
    * **Validation**: `{val_p*100:.0f}%`
    * **Test**: `{test_p*100:.0f}%`
    """)

    # Generate and plot Splits
    X_raw, y_raw = generate_split_data(n_samples=250)
    fig_splits = plot_split_partitions(X_raw, y_raw, train_p=train_p, val_p=val_p, test_p=test_p)

    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig_splits, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 📊 Split Distribution
        * **Total dataset samples**: `250`
        * **Training Count**: `{int(250*train_p)}`
        * **Validation Count**: `{int(250*val_p)}`
        * **Testing Count**: `{int(250*test_p)}`
        """)
        st.markdown("<div class='info-card'><b>Leakage Alert</b>: Never look at or evaluate on your Test set until model selection is 100% complete! Doing so results in <b>data leakage</b>, giving an overly optimistic estimate of your model's real-world capability.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 7: PRECISION & RECALL EXPLORER
# ==========================================
elif mode == "🎯 Precision & Recall Explorer":
    st.header("🎯 Precision & Recall Threshold Explorer")
    st.markdown("""
    Explore the fundamental trade-off between **Precision** and **Recall** by shifting the classification probability threshold.
    * **Precision**: *Of all positive predictions, how many were actually positive?* (Minimizes False Positives, e.g. spam detection).
    * **Recall (Sensitivity)**: *Of all actual positive samples, how many did we find?* (Minimizes False Negatives, e.g. medical diagnosis).
    * **F1 Score**: The harmonic mean of Precision and Recall, providing a balanced metric for imbalanced classes.
    """)

    # Sidebar inputs
    st.sidebar.header("Threshold Parameters")
    threshold = st.sidebar.slider("Classification Threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
    
    st.sidebar.header("Dataset Options")
    noise = st.sidebar.slider("Dataset Noise Level", min_value=0.05, max_value=0.80, value=0.25, step=0.05)

    # Generate, Scale, Fit
    X_raw, y_raw = generate_logistic_data(dataset_type="moons", n_samples=300, noise=noise)
    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_raw)
    
    model, y_probs = fit_metrics_model(X_cls, y_raw)
    tp, fp, tn, fn, precision, recall, f1 = compute_metrics(y_raw, y_probs, threshold)

    # Plots
    fig_matrix = plot_confusion_matrix(tp, fp, tn, fn)
    fig_pr = plot_pr_tradeoff_curve(y_raw, y_probs, threshold)

    # Render layout
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_pr, use_container_width=True)
    with col2:
        st.plotly_chart(fig_matrix, use_container_width=True)
        
    # Metrics breakdown columns below
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("🎯 Precision (TP / TP+FP)", f"{precision:.3f}", help="Precision = True Positives / (True Positives + False Positives). Low threshold = High False Positives = Low Precision.")
    with m_col2:
        st.metric("🩺 Recall (Sensitivity) (TP / TP+FN)", f"{recall:.3f}", help="Recall = True Positives / (True Positives + False Negatives). High threshold = High False Negatives = Low Recall.")
    with m_col3:
        st.metric("⚖️ F1 Score (Harmonic Mean)", f"{f1:.3f}", help="F1 = 2 * (Precision * Recall) / (Precision + Recall). Balance score.")
        
    st.markdown("<div class='info-card'><b>The Trade-off</b>: Notice that as you **increase the threshold**, Recall falls because you become more conservative (predicting fewer positives), but Precision generally rises. Finding the optimal threshold depends on the cost associated with False Positives versus False Negatives.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 8: K-FOLD CROSS-VALIDATION
# ==========================================
elif mode == "🔄 K-Fold Cross-Validation":
    st.header("🔄 K-Fold Cross-Validation Workspace")
    st.markdown("""
    Explore how **K-Fold Cross-Validation** provides a robust, low-variance evaluation of model generalization.
    * Instead of relying on a single static train/validation partition (which might suffer from splitting luck), we split the dataset into $K$ equally-sized folds.
    * We train $K$ separate times: in each iteration, we train on $K-1$ folds and validate on the remaining single fold.
    * The final performance score is the **average** of these $K$ separate validation results.
    """)

    # Sidebar inputs
    st.sidebar.header("CV Parameters")
    n_splits = st.sidebar.slider("Number of splits (K Folds)", min_value=2, max_value=10, value=5)

    # Plot visual partition block
    fig_cv = plot_kfold_folds(n_splits=n_splits)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig_cv, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 🔄 K-Fold Analysis
        * **Number of splits (K)**: `{n_splits}`
        * **Total Iterations**: `{n_splits}` separate training runs.
        * **Validation partition size**: `{100/n_splits:.1f}%` of the dataset per fold.
        """)
        st.markdown("<div class='info-card'><b>Why use K-Fold?</b>: While computationally more expensive (you must train the model $K$ times), it ensures every single data sample is used for validation exactly once, giving a highly reliable, low-variance performance estimate.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE 9: ROC-AUC CURVES
# ==========================================
elif mode == "📈 ROC-AUC Curves":
    st.header("📈 ROC-AUC Curves Workspace")
    st.markdown("""
    Explore the **Receiver Operating Characteristic (ROC)** curve and its **Area Under the Curve (AUC)** score.
    * **ROC Curve**: Plots the **True Positive Rate (TPR / Sensitivity)** against the **False Positive Rate (FPR / 1-Specificity)** across *all* possible probability thresholds.
    * **AUC Score**: Measures the model's capacity to distinguish between classes. 
      * $\\text{AUC} = 1.0$: Perfect classifier.
      * $\\text{AUC} = 0.5$: Random guessing (represented by the diagonal dashed line).
    """)

    # Sidebar inputs
    st.sidebar.header("Classification Complexity")
    class_separation = st.sidebar.slider("Class Separation (Difficulty)", min_value=0.1, max_value=4.0, value=1.5, step=0.1, help="Higher separation = cleaner boundaries = higher AUC.")
    
    st.sidebar.header("Threshold Operating Point")
    threshold = st.sidebar.slider("Classification Threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01, help="Adjust the threshold to see the operating point move along the ROC curve.")

    # Generate, Scale, Fit, ROC
    X_raw, y_raw = generate_roc_data(class_separation=class_separation)
    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_raw)
    
    model, y_probs = fit_metrics_model(X_cls, y_raw)
    fig_roc, auc_val = plot_roc_curve(y_raw, y_probs, threshold)

    col1, col2 = st.columns([3, 1])
    with col1:
        st.plotly_chart(fig_roc, use_container_width=True)
    with col2:
        st.markdown(f"""
        ### 📈 ROC-AUC Analysis
        * **AUC Score**: `{auc_val:.3f}`
        * **Model Quality**: {"Excellent (Separation is clear)" if auc_val >= 0.9 else "Good (Stable separation)" if auc_val >= 0.8 else "Fair (Moderate overlap)" if auc_val >= 0.6 else "Poor / Random Guessing"}
        * **Red Operating Dot**: Displays the exact True Positive Rate and False Positive Rate at your chosen probability threshold of `{threshold:.2f}`.
        """)
        st.markdown("<div class='info-card'><b>AUC Property</b>: The AUC is equal to the probability that a randomly chosen positive instance is ranked higher by the classifier than a randomly chosen negative instance. It is completely independent of the classification threshold!</div>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style='text-align: center; color: gray; font-size: 0.8em;'>
    CM1001, CM2007, CM2011 Course Assets
</div>
""", unsafe_allow_html=True)
