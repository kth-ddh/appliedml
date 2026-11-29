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
from core_logic.bias_variance_engine import (
    sample_dataset,
    plot_fit_with_mse,
    plot_realizations_and_decomposition,
    decomposition_vs_complexity,
    plot_decomposition_vs_complexity,
    plot_learning_curves
)
from core_logic.eda_engine import (
    generate_messy_dataset,
    clean_dataset,
    imputation_summary,
    iqr_fences,
    plot_category_cleanup,
    plot_missing_values,
    plot_imputation_comparison,
    plot_distribution,
    plot_skew_comparison,
    plot_outliers_iqr,
    plot_correlation_heatmap,
    plot_scatter_relation,
    plot_box_by_category,
    plot_anscombe
)
from core_logic.model_evaluation_engine import (
    generate_split_data,
    plot_split_partitions,
    plot_split_model_selection,
    plot_split_variability,
    plot_kfold_folds,
    plot_cv_fold_scores,
    plot_cv_schemes,
    plot_group_leakage,
    plot_leakage_feature_selection,
    plot_selection_optimism,
    generate_imbalanced_data,
    fit_heldout_model,
    threshold_metrics,
    plot_confusion_matrix,
    plot_pr_tradeoff_curve,
    plot_ppv_vs_prevalence,
    plot_threshold_costs,
    plot_roc_curve,
    plot_roc_vs_pr_imbalance,
    plot_calibration,
)
from sklearn.metrics import average_precision_score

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
        # Foundations, then in the order of the lectures
        "📊 Train / Val / Test Splits",                       # Day 3: lab 1
        "🤖 K-Nearest Neighbors (KNN)",                        # Day 3: lab 1
        "📈 Regression & Regularization (L1/L2)",              # Day 4: supervised learning
        "📊 Logistic Regression",                              # Day 4
        "🛡️ Support Vector Machines (SVM)",                    # Day 4
        "🌳 Decision Trees (Classification/Regression)",       # Day 4 (and day 6: ensembles)
        "⚖️ Bias–Variance Tradeoff",                           # Day 5: bias-variance & EDA
        "🔍 Exploratory Data Analysis",                        # Day 5
        "🔄 K-Fold Cross-Validation",                          # Day 7: model evaluation
        "🎯 Precision & Recall Explorer",                      # Day 7
        "📈 ROC-AUC Curves",                                   # Day 7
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
# WORKSPACE: TRAIN / VAL / TEST SPLITS
# ==========================================
elif mode == "📊 Train / Val / Test Splits":
    st.header("📊 Train, Validation and Test Splits")
    st.markdown(r"""
    Each subset has one job:
    * **Training set**: fits the model's parameters (coefficients, tree splits, neighbours).
    * **Validation set**: compares models and chooses hyperparameters (here, $k$ in k-NN).
    * **Test set**: estimates the performance of the *final* model, **once**, at the very end.
    """)

    st.sidebar.header("Partition Proportions")
    train_p = st.sidebar.slider("Training proportion", 0.40, 0.90, 0.60, 0.05)
    max_val_p = float(np.round(0.95 - train_p, 2))
    val_p = st.sidebar.slider("Validation proportion", 0.05, max_val_p, min(0.20, max_val_p), 0.05)
    test_p = float(np.round(1.0 - train_p - val_p, 2))
    split_seed = st.sidebar.number_input("Shuffle seed (a different random split)", 0, 999, 42)
    st.sidebar.markdown(f"**Train** `{train_p:.0%}` · **Validation** `{val_p:.0%}` · **Test** `{test_p:.0%}`")

    X_raw, y_raw = generate_split_data(n_samples=250)
    tab_split, tab_select, tab_luck = st.tabs(["The split", "Choosing a model", "How lucky is one split?"])

    with tab_split:
        st.plotly_chart(plot_split_partitions(X_raw, y_raw, train_p=train_p, val_p=val_p, test_p=test_p,
                                              seed=int(split_seed)), use_container_width=True)
        st.markdown("<div class='info-card'><b>Rule</b>: the test points must play no part in building the model: "
                    "not in fitting, not in choosing hyperparameters, not in scaling or feature selection.</div>",
                    unsafe_allow_html=True)

    with tab_select:
        fig_sel, info = plot_split_model_selection(X_raw, y_raw, train_p=train_p, val_p=val_p, seed=int(split_seed))
        st.plotly_chart(fig_sel, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Training accuracy (chosen k)", f"{info['train_acc']:.2f}")
        c2.metric("Best validation accuracy", f"{info['val_acc']:.2f}")
        c3.metric("Test accuracy (reported)", f"{info['test_acc']:.2f}")
        st.markdown("<div class='info-card'><b>Why the test score differs</b>: the best validation score was "
                    "<i>selected</i> as the maximum of 40 noisy numbers, so it tends to be optimistic. The test set, "
                    "untouched during the choice, gives the honest estimate. Change the seed to see both move.</div>",
                    unsafe_allow_html=True)

    with tab_luck:
        @st.cache_data(show_spinner="Repeating the split hundreds of times...")
        def _split_variability():
            return plot_split_variability()
        st.plotly_chart(_split_variability(), use_container_width=True)
        st.markdown("<div class='info-card'><b>Small data, big luck</b>: with 120 patients, one 70/30 split can "
                    "report almost anything. Cross-validation averages over folds and is far more stable "
                    "(next workspace).</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE: K-FOLD CROSS-VALIDATION
# ==========================================
elif mode == "🔄 K-Fold Cross-Validation":
    st.header("🔄 K-Fold Cross-Validation")
    st.markdown(r"""
    Cut the data into $K$ folds. Train on $K-1$ folds, score the remaining one, repeat $K$ times, and average.
    Every sample is used for validation exactly once. *How* the folds are cut matters as much as $K$.
    """)

    st.sidebar.header("CV Parameters")
    n_splits = st.sidebar.slider("Number of folds (K)", min_value=2, max_value=10, value=5)
    cv_seed = st.sidebar.number_input("Shuffle seed", 0, 999, 0)

    tab_folds, tab_scores, tab_schemes, tab_leak = st.tabs(
        ["The folds", "Scores per fold", "Group, stratified & time splits", "Leakage"])

    with tab_folds:
        st.plotly_chart(plot_kfold_folds(n_splits=n_splits), use_container_width=True)
        st.markdown(f"Each validation fold holds **{100 / n_splits:.0f}%** of the data; each model trains on "
                    f"**{100 * (n_splits - 1) / n_splits:.0f}%**. {n_splits} models are trained, then thrown away: "
                    "the final model is refitted on all the data.")

    with tab_scores:
        fig_cvs, scores = plot_cv_fold_scores(n_splits=n_splits, seed=int(cv_seed))
        st.plotly_chart(fig_cvs, use_container_width=True)
        st.markdown(f"Fold scores range from **{scores.min():.2f}** to **{scores.max():.2f}**. Any one of them alone "
                    "would be a single-split estimate; the average is what you report, with its spread.")

    with tab_schemes:
        st.plotly_chart(plot_cv_schemes(n_splits=5), use_container_width=True)
        st.markdown("""
| Your data | Use |
|---|---|
| Independent samples | K-fold (shuffled) |
| Rare positive class | Stratified K-fold |
| Several samples per patient / athlete / hospital | Group K-fold |
| Ordered in time | Time-series split |
""")

    with tab_leak:
        @st.cache_data(show_spinner="Running cross-validation many times...")
        def _leakage(which):
            return {"group": plot_group_leakage, "selection": plot_leakage_feature_selection,
                    "tuning": plot_selection_optimism}[which]()
        demo = st.radio("Leakage demo", ["Several recordings per athlete", "Feature selection before CV",
                                         "Tuning and reporting on the same folds"], horizontal=True)
        key = {"Several recordings per athlete": "group", "Feature selection before CV": "selection",
               "Tuning and reporting on the same folds": "tuning"}[demo]
        st.plotly_chart(_leakage(key), use_container_width=True)
        st.markdown({
            "group": "Shuffled folds put the same athlete in training and validation; the model recognises the person. "
                     "Only **GroupKFold** matches performance on new athletes.",
            "selection": "The labels are random, yet picking features with all the labels first reports high accuracy. "
                         "Put every learned step **inside a pipeline** so it is refitted in each fold.",
            "tuning": "The best of many configurations looks better than chance even on random labels. "
                      "**Nested cross-validation** reports the honest number.",
        }[key])

# ==========================================
# WORKSPACE: PRECISION & RECALL
# ==========================================
elif mode == "🎯 Precision & Recall Explorer":
    st.header("🎯 Confusion Matrix, Precision & Recall")
    st.markdown("""
    A logistic regression is trained on 60% of the data and **every number below is computed on the held-out 40%**.
    Move the threshold to trade false negatives for false positives, and the prevalence to see what
    rare positives do to accuracy and precision.
    """)

    st.sidebar.header("Threshold")
    threshold = st.sidebar.slider("Classification threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
    st.sidebar.header("Data")
    prevalence = st.sidebar.slider("Prevalence (fraction positive)", 0.02, 0.50, 0.30, 0.01)
    pr_sep = st.sidebar.slider("Class separation", 0.3, 2.5, 1.0, 0.1)

    X_raw, y_raw = generate_imbalanced_data(n_samples=2000, prevalence=prevalence, class_sep=pr_sep)
    _, y_test, p_test = fit_heldout_model(X_raw, y_raw)
    mt = threshold_metrics(y_test, p_test, threshold)

    tab_cm, tab_base, tab_cost = st.tabs(["Threshold & metrics", "What a positive result means", "Choosing the threshold"])

    with tab_cm:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_pr_tradeoff_curve(y_test, p_test, threshold), use_container_width=True)
        with col2:
            st.plotly_chart(plot_confusion_matrix(mt["tp"], mt["fp"], mt["tn"], mt["fn"]), use_container_width=True)
        fmt = lambda v: "n/a" if np.isnan(v) else f"{v:.3f}"
        r1 = st.columns(4)
        r1[0].metric("Accuracy", fmt(mt["accuracy"]))
        r1[1].metric("Sensitivity / recall", fmt(mt["sensitivity"]), help="TP / (TP + FN)")
        r1[2].metric("Specificity", fmt(mt["specificity"]), help="TN / (TN + FP)")
        r1[3].metric("Precision / PPV", fmt(mt["precision"]), help="TP / (TP + FP)")
        r2 = st.columns(4)
        r2[0].metric("NPV", fmt(mt["npv"]), help="TN / (TN + FN)")
        r2[1].metric("F1", fmt(mt["f1"]))
        r2[2].metric("Balanced accuracy", fmt(mt["balanced_accuracy"]))
        r2[3].metric("MCC", fmt(mt["mcc"]))
        st.markdown(f"<div class='info-card'><b>Accuracy paradox</b>: a model that always predicts 'negative' would "
                    f"score {1 - y_test.mean():.1%} accuracy on this test set. Lower the prevalence and compare that "
                    f"with the sensitivity and precision above.</div>", unsafe_allow_html=True)

    with tab_base:
        c1, c2 = st.columns(2)
        b_sens = c1.slider("Test sensitivity", 0.50, 0.99, 0.90, 0.01)
        b_spec = c2.slider("Test specificity", 0.50, 0.99, 0.95, 0.01)
        st.plotly_chart(plot_ppv_vs_prevalence(sens=b_sens, spec=b_spec), use_container_width=True)
        st.markdown("Bayes' rule: when the condition is rare, the false positives from the large healthy group "
                    "outnumber the true positives, even for a good test.")

    with tab_cost:
        ratio = st.slider("A missed case (FN) costs this many false alarms (FP)", 1, 20, 10)
        st.plotly_chart(plot_threshold_costs(costs=((1, 1), (1, ratio))), use_container_width=True)
        st.markdown(f"With calibrated probabilities the cost-minimising threshold is "
                    f"$t^* = c_{{FP}} / (c_{{FP}} + c_{{FN}}) = 1/{1 + ratio} \\approx {1 / (1 + ratio):.2f}$. "
                    "Choose it on validation data, never on the test set.")

# ==========================================
# WORKSPACE: ROC & PR CURVES
# ==========================================
elif mode == "📈 ROC-AUC Curves":
    st.header("📈 ROC, Precision–Recall and Calibration")
    st.markdown(r"""
    * **ROC curve**: true positive rate against false positive rate, over every threshold.
    * **AUC**: the probability that a random positive gets a higher score than a random negative. $0.5$ is guessing, $1.0$ is perfect.
    * All curves are computed on a **held-out** test set.
    """)

    st.sidebar.header("Data")
    class_separation = st.sidebar.slider("Class separation", min_value=0.1, max_value=3.0, value=0.5, step=0.1,
                                         help="Higher separation = less overlap = higher AUC.")
    roc_prev = st.sidebar.slider("Prevalence (fraction positive)", 0.02, 0.50, 0.50, 0.01)
    st.sidebar.header("Operating Point")
    threshold = st.sidebar.slider("Classification threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01)

    X_raw, y_raw = generate_imbalanced_data(n_samples=3000, prevalence=roc_prev, class_sep=class_separation)
    _, y_test, p_test = fit_heldout_model(X_raw, y_raw)

    tab_roc, tab_imb, tab_cal = st.tabs(["ROC curve", "ROC vs precision–recall", "Calibration"])

    with tab_roc:
        fig_roc, auc_val = plot_roc_curve(y_test, p_test, threshold)
        col1, col2 = st.columns([3, 1])
        with col1:
            st.plotly_chart(fig_roc, use_container_width=True)
        with col2:
            mt = threshold_metrics(y_test, p_test, threshold)
            st.metric("AUC (test set)", f"{auc_val:.3f}")
            st.metric("Average precision", f"{average_precision_score(y_test, p_test):.3f}",
                      help=f"Chance level = prevalence = {y_test.mean():.2f}")
            st.metric("Sensitivity at threshold", f"{mt['sensitivity']:.3f}")
            st.metric("False positive rate at threshold", f"{1 - mt['specificity']:.3f}")
        st.markdown("<div class='info-card'><b>Try this</b>: lower the prevalence. The ROC curve and AUC barely "
                    "move, but average precision drops sharply. The next tab shows why.</div>", unsafe_allow_html=True)

    with tab_imb:
        st.plotly_chart(plot_roc_vs_pr_imbalance(sep=class_separation), use_container_width=True)
        st.markdown("ROC divides by the *true* classes, so it ignores how many negatives there are. Precision divides "
                    "by the *predicted* positives, so it collapses when positives are rare. Use precision–recall "
                    "curves when positives are rare and false alarms are costly.")

    with tab_cal:
        @st.cache_data(show_spinner="Fitting three models...")
        def _calibration():
            return plot_calibration()
        st.plotly_chart(_calibration(), use_container_width=True)
        st.markdown("Similar AUCs, different probabilities. AUC only checks the **ranking**; calibration checks "
                    "whether a predicted 70% really happens 70% of the time.")

# ==========================================
# WORKSPACE: BIAS-VARIANCE TRADEOFF
# ==========================================
elif mode == "⚖️ Bias–Variance Tradeoff":
    st.header("⚖️ Bias–Variance Tradeoff Explorer")
    st.markdown("""
    The expected test error of a model splits into three parts: **Error = Bias² + Variance + Noise**.
    Because this demo knows the true function, it can train the same model on many independent
    training sets and measure each part directly.
    * **Bias²**: how far the *average* fitted curve is from the truth (systematic error, underfitting).
    * **Variance**: how much the fitted curve changes from one training set to the next (overfitting).
    * **Noise**: randomness in the data itself. No model can remove it.
    """)

    st.sidebar.header("Model")
    bv_degree = st.sidebar.slider("Polynomial Degree (Complexity)", 0, 10, 3)
    st.sidebar.header("Data")
    bv_noise = st.sidebar.slider("Noise level (σ)", 0.05, 0.60, 0.25, 0.05)
    bv_n = st.sidebar.slider("Training points per dataset", 15, 100, 30, 5)
    bv_datasets = st.sidebar.slider("Number of training sets simulated", 20, 200, 100, 20)

    @st.cache_data(show_spinner="Training models on many datasets...")
    def _tradeoff(noise, n_samples, n_datasets):
        return decomposition_vs_complexity(range(0, 11), n_datasets=n_datasets, n_samples=n_samples, noise=noise)

    tab1, tab2, tab3 = st.tabs(["One training set", "Many training sets", "Complexity & data size"])

    with tab1:
        X_tr, y_tr = sample_dataset(bv_n, bv_noise, seed=1)
        X_te, y_te = sample_dataset(bv_n, bv_noise, seed=2)
        st.plotly_chart(plot_fit_with_mse(X_tr, y_tr, bv_degree, X_te, y_te), use_container_width=True)
        st.markdown("<div class='info-card'><b>Train vs test</b>: raise the degree and watch the training error "
                    "fall towards zero while the test error eventually climbs. One training set can't tell you "
                    "<i>why</i>; the next tab can.</div>", unsafe_allow_html=True)

    with tab2:
        fig_real = plot_realizations_and_decomposition(bv_degree, n_datasets=bv_datasets, n_samples=bv_n,
                                                       noise=bv_noise)
        fig_real.update_layout(height=750)
        st.plotly_chart(fig_real, use_container_width=True)
        st.markdown("<div class='info-card'><b>Reading the plot</b>: tightly bunched curves that miss the dashed "
                    "truth mean <b>high bias</b>. Curves that hug the truth on average but scatter wildly mean "
                    "<b>high variance</b>.</div>", unsafe_allow_html=True)

    with tab3:
        result = _tradeoff(bv_noise, bv_n, bv_datasets)
        st.plotly_chart(plot_decomposition_vs_complexity(result, current_degree=bv_degree), use_container_width=True)
        best = result["degrees"][int(np.argmin(result["error"]))]
        st.markdown(f"Best degree for this noise level and data size: **{best}**. "
                    "Try more training points: the variance curve flattens and the best degree moves right.")
        if st.checkbox("Show learning curves (slower)"):
            st.plotly_chart(plot_learning_curves(noise=bv_noise), use_container_width=True)

# ==========================================
# WORKSPACE: EXPLORATORY DATA ANALYSIS
# ==========================================
elif mode == "🔍 Exploratory Data Analysis":
    st.header("🔍 Exploratory Data Analysis Workbench")
    st.markdown("""
    Work through a messy dataset of **apartment listings** the way you would at the start of a real project:
    **clean** it, find out **where and why values are missing**, compare **imputation** strategies, then
    **summarize distributions** and **explore relations**. The data is synthetic and deliberately flawed.
    """)

    st.sidebar.header("Dataset")
    eda_seed = st.sidebar.number_input("Random seed (new seed = new dataset)", 0, 9999, 42, 1)
    eda_n = st.sidebar.slider("Number of listings", 100, 1000, 300, 50)
    apply_cleaning = st.sidebar.checkbox("Apply cleaning steps", value=True,
                                         help="Standardize labels, drop duplicates, set impossible values to missing.")

    eda_raw = generate_messy_dataset(n_samples=eda_n, seed=int(eda_seed))
    eda_clean, eda_log = clean_dataset(eda_raw)
    eda_df = eda_clean if apply_cleaning else eda_raw
    numeric_cols = [c for c in eda_df.select_dtypes("number").columns]

    t_clean, t_missing, t_impute, t_dist, t_rel = st.tabs(
        ["🧹 Cleaning", "🕳️ Missing values", "🩹 Imputation", "📊 Distributions", "🔗 Relations"])

    with t_clean:
        st.subheader("First look")
        st.dataframe(eda_raw.head(10), use_container_width=True)
        col1, col2 = st.columns([3, 2])
        with col1:
            st.plotly_chart(plot_category_cleanup(eda_raw, eda_clean), use_container_width=True)
        with col2:
            st.markdown("**What cleaning changed**")
            st.markdown("\n".join(f"- {line}" for line in eda_log))
            st.markdown("**Summary statistics** (currently " + ("cleaned" if apply_cleaning else "raw") + " data)")
            st.dataframe(eda_df.describe().round(1), use_container_width=True)
        st.markdown("<div class='info-card'><b>Try this</b>: untick <i>Apply cleaning steps</i> and look at the "
                    "minimum and maximum of <code>area_m2</code> and <code>age_years</code>. Which values are "
                    "impossible?</div>", unsafe_allow_html=True)

    with t_missing:
        st.plotly_chart(plot_missing_values(eda_df), use_container_width=True)
        miss_by = eda_df.assign(_m=eda_df["age_years"].isna()).groupby(
            eda_df["district"].str.strip().str.title())["_m"].mean().mul(100).round(1)
        st.markdown("**% of `age_years` missing, by district**")
        st.bar_chart(miss_by)
        st.markdown("""
        * `area_m2` is missing **completely at random** (MCAR): no pattern.
        * `age_years` is missing **at random** (MAR): far more often in one district, as the chart shows.
        * `floor` is missing **not at random** (MNAR): sellers on high floors tend to leave it blank, so the
          missingness depends on the hidden value itself. You can't see this in the data alone.
        """)

    with t_impute:
        col1, col2 = st.columns([1, 3])
        with col1:
            imp_col = st.selectbox("Column to impute", ["age_years", "area_m2", "floor"])
            imp_strats = st.multiselect("Strategies to compare", ["mean", "median", "knn"],
                                        default=["mean", "median", "knn"])
            imp_k = st.slider("KNN: number of neighbours (k)", 1, 25, 5)
        with col2:
            if imp_strats:
                st.plotly_chart(plot_imputation_comparison(eda_df, imp_col, tuple(imp_strats), n_neighbors=imp_k),
                                use_container_width=True)
                st.dataframe(imputation_summary(eda_df, imp_col, tuple(imp_strats), n_neighbors=imp_k),
                             use_container_width=True)
            else:
                st.info("Pick at least one strategy.")
        st.markdown("<div class='info-card'><b>What to notice</b>: mean and median imputation pile every gap onto "
                    "one value, so the standard deviation shrinks. KNN borrows values from similar rows and keeps "
                    "the shape. In a real project, fit any imputer on the <b>training split only</b>.</div>",
                    unsafe_allow_html=True)

    with t_dist:
        col1, col2 = st.columns([1, 3])
        with col1:
            dist_col = st.selectbox("Variable", numeric_cols, index=numeric_cols.index("price_kSEK"))
            show_log = st.checkbox("Compare with log transform")
            iqr_k = st.slider("IQR fence multiplier (k)", 0.5, 3.0, 1.5, 0.25,
                              help="Outliers are values below Q1 − k·IQR or above Q3 + k·IQR.")
        with col2:
            st.plotly_chart(plot_distribution(eda_df, dist_col), use_container_width=True)
            if show_log:
                st.plotly_chart(plot_skew_comparison(eda_df, dist_col), use_container_width=True)
            st.plotly_chart(plot_outliers_iqr(eda_df, dist_col, k=iqr_k), use_container_width=True)
        lo, hi = iqr_fences(eda_df[dist_col].dropna(), iqr_k)
        st.markdown(f"Fences for `{dist_col}` with k = {iqr_k}: **{lo:,.1f}** to **{hi:,.1f}**. "
                    "A flagged value is a prompt to investigate, not an automatic delete.")

    with t_rel:
        st.plotly_chart(plot_correlation_heatmap(eda_df), use_container_width=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            rel_x = st.selectbox("x-axis", numeric_cols, index=numeric_cols.index("area_m2"))
        with col2:
            rel_y = st.selectbox("y-axis", numeric_cols, index=numeric_cols.index("price_kSEK"))
        with col3:
            rel_color = st.selectbox("Colour by", ["(none)", "district", "balcony", "rooms"])
        if rel_x == rel_y:
            st.info("Pick two different variables.")
        else:
            st.plotly_chart(plot_scatter_relation(eda_df, rel_x, rel_y, None if rel_color == "(none)" else rel_color),
                            use_container_width=True)
        box_num = st.selectbox("Box plot: numeric variable by district", numeric_cols,
                               index=numeric_cols.index("price_kSEK"))
        st.plotly_chart(plot_box_by_category(eda_df, box_num, "district"), use_container_width=True)
        with st.expander("Why you should always plot: Anscombe's quartet"):
            st.plotly_chart(plot_anscombe(), use_container_width=True)
            st.markdown("Four datasets with the same mean, variance, correlation and regression line, "
                        "and four completely different stories.")

st.sidebar.markdown("""
<div style='text-align: center; color: gray; font-size: 0.8em;'>
    CM1001, CM2007, CM2011 Course Assets
</div>
""", unsafe_allow_html=True)
