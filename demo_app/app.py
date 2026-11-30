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
from core_logic.fairness_engine import (
    make_fairness_data, split as fair_split, features as fair_features, train_model as train_fair_model,
    reweighing_weights, group_metrics, fairness_gaps, equal_opportunity_thresholds, plot_group_metrics,
    plot_score_distributions, plot_group_roc, plot_calibration_by_group, plot_threshold_tradeoff,
    label_bias_audit, plot_label_bias,
)
from core_logic.neural_network_engine import (
    plot_trained_mlp, plot_activation_functions, plot_gradient_descent_1d, plot_gradient_descent_2d,
)
from core_logic.mlops_engine import simulate_drift, plot_drift, plot_psi
from core_logic.cnn_engine import (
    double_descent_curve, plot_double_descent, plot_convolution_step, plot_two_feature_maps, plot_filters_on_photo,
    plot_translation_equivariance, plot_max_pooling, plot_transposed_convolution, plot_checkerboard, plot_upsampling_methods,
)
from core_logic.sequence_engine import (
    plot_gradient_through_time, forecast_experiment, plot_forecast_comparison, plot_recursive_forecast,
    heart_rate_experiment, plot_heart_rate, plot_lstm_states, plot_optimiser_paths, plot_lr_schedules,
)
from core_logic.nlp_engine import (
    QUERY as NLP_QUERY, DOCS as NLP_DOCS, CAT_OF as NLP_CAT_OF, plot_retrieval, plot_tfidf_matrix, plot_vector_space,
    train_skipgram, plot_embedding_map, nearest,
)
from core_logic.transformer_engine import (
    plot_attention_steps, plot_pronoun_attention, plot_scaling_by_sqrt_d, plot_temperature, plot_positional_encoding,
    plot_rope, plot_bpe, bpe_tokenize, train_bpe, BPE_CORPUS, plot_parameter_breakdown,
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
        # Foundations, then in the order of the lectures
        "📊 Train / Val / Test Splits",                       # Day 3: lab 1
        "🤝 Fairness & Bias",                                  # Day 2: ethics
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
        "🧠 Neural Networks",                                  # Day 8: architectures
        "📡 Model Monitoring & Drift",                         # Day 9: MLOps
        "🔲 CNNs & Double Descent",                            # Day 10
        "🔁 RNNs & Time Series",                               # Day 11
        "📚 Retrieval & Embeddings",                           # Day 12
        "🤖 Attention & Transformers",                         # Day 13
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

# ==========================================
# WORKSPACE: FAIRNESS & BIAS (Day 2)
# ==========================================
elif mode == "🤝 Fairness & Bias":
    st.header("🤝 Fairness & Bias in a Clinical Risk Model")
    st.markdown("""
    A logistic regression predicts which patients have a condition, from two risk factors. Patients belong to
    **group A** or **group B**. Use the sidebar to introduce the sources of unfairness from the ethics lecture and
    watch the **error rates per group**. All data are simulated.
    """)
    st.sidebar.header("Data")
    f_frac = st.sidebar.slider("Share of patients in group B", 0.05, 0.5, 0.25, 0.05)
    f_base = st.sidebar.slider("Group B is sicker (extra log-odds)", 0.0, 1.5, 0.0, 0.1,
                               help="Different base rates between groups.")
    f_meas = st.sidebar.slider("Measurement bias in group B", 0.0, 2.0, 0.0, 0.1,
                               help="The second risk factor is recorded too low for group B, so they look healthier.")
    f_label = st.sidebar.slider("Label bias: share of group B's cases never diagnosed", 0.0, 0.6, 0.0, 0.05)
    st.sidebar.header("Model")
    f_use_group = st.sidebar.checkbox("Give the model the group as a feature", False)
    f_mitig = st.sidebar.selectbox("Mitigation", ["None", "Reweighing (pre-processing)",
                                                  "Equal true positive rates (post-processing)"])
    f_thr = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.30, 0.05)

    @st.cache_data(show_spinner="Training the model...")
    def _fair(frac, base, meas, label, use_group, mitig, thr):
        df = make_fairness_data(frac_b=frac, base_rate_gap=base, measurement_bias=meas, label_bias=label)
        tr, te = fair_split(df)
        w = reweighing_weights(tr) if mitig.startswith("Reweighing") else None
        p = train_fair_model(tr, use_group=use_group, sample_weight=w).predict_proba(fair_features(te, use_group))[:, 1]
        thresholds = thr
        if mitig.startswith("Equal"):
            target = group_metrics(te["y"], p, te["group"], thr).loc["A", "TPR"]
            thresholds = equal_opportunity_thresholds(te["y"], p, te["group"], target)
        return te, p, thresholds

    te_f, p_f, thr_f = _fair(f_frac, f_base, f_meas, f_label, f_use_group, f_mitig, f_thr)
    m_rec = group_metrics(te_f["y"], p_f, te_f["group"], thr_f)
    m_true = group_metrics(te_f["y_true"], p_f, te_f["group"], thr_f)

    t1, t2, t3, t4, t5 = st.tabs(["Error rates", "Scores & ROC", "Calibration", "Thresholds", "Label bias"])
    with t1:
        st.plotly_chart(plot_group_metrics(m_true, "Error rates by group, checked against the true condition"),
                        use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Gaps between groups (B − A), true condition**")
            st.dataframe(fairness_gaps(m_true).round(3).rename("gap"))
        with c2:
            st.markdown("**Thresholds in use**")
            st.write({g: round(v, 3) for g, v in (thr_f.items() if isinstance(thr_f, dict) else {"A": thr_f, "B": thr_f}.items())})
            if f_label > 0:
                st.markdown("**Same metrics against the recorded labels** (what an audit would see)")
                st.dataframe(m_rec[["base_rate", "TPR", "FPR", "PPV"]].round(3))
        st.markdown("<div class='info-card'><b>Try this</b>: add measurement bias and watch group B's true positive rate "
                    "fall. Then try the two mitigations, and giving the model the group. Which gaps close, and which open?</div>",
                    unsafe_allow_html=True)
    with t2:
        st.plotly_chart(plot_score_distributions(te_f["y_true"], p_f, te_f["group"]), use_container_width=True)
        st.plotly_chart(plot_group_roc(te_f["y_true"], p_f, te_f["group"]), use_container_width=True)
    with t3:
        st.plotly_chart(plot_calibration_by_group(te_f["y_true"], p_f, te_f["group"]), use_container_width=True)
        st.markdown("When base rates differ, a model that is calibrated for both groups **cannot** also have equal false "
                    "positive and false negative rates (unless it is perfect). Fairness criteria conflict; choosing one is a value judgement.")
    with t4:
        st.plotly_chart(plot_threshold_tradeoff(te_f["y_true"], p_f, te_f["group"],
                                                thr_f if isinstance(thr_f, dict) else {"A": thr_f, "B": thr_f}),
                        use_container_width=True)
    with t5:
        @st.cache_data(show_spinner="Training models with increasing label bias...")
        def _lb():
            return label_bias_audit()
        st.plotly_chart(plot_label_bias(_lb()), use_container_width=True)
        st.markdown("If group B's illness is under-recorded, a model trained and **audited on the recorded labels** looks "
                    "fair and calibrated, while it systematically under-estimates group B's real risk (Obermeyer et al., 2019).")

# ==========================================
# WORKSPACE: NEURAL NETWORKS (Day 8)
# ==========================================
elif mode == "🧠 Neural Networks":
    st.header("🧠 Neural Networks & Gradient Descent")
    st.markdown("Train a small multilayer perceptron (written in numpy) and see what its hidden units buy you.")
    st.sidebar.header("Network")
    nn_data = st.sidebar.selectbox("Dataset", ["circles", "moons", "xor"])
    nn_layers = st.sidebar.selectbox("Hidden layers", [0, 1, 2], index=1)
    nn_units = st.sidebar.slider("Units per hidden layer", 1, 32, 8)
    nn_act = st.sidebar.selectbox("Activation", ["tanh", "relu", "sigmoid"])
    nn_lr = st.sidebar.select_slider("Learning rate", [0.01, 0.05, 0.1, 0.5, 1.0, 3.0], value=0.5)
    nn_epochs = st.sidebar.slider("Epochs", 50, 2000, 500, 50)

    @st.cache_data(show_spinner="Training...")
    def _mlp(data, layers, units, act, lr, epochs):
        return plot_trained_mlp(data, hidden=tuple([units] * layers), activation=act, lr=lr, epochs=epochs)

    t1, t2, t3 = st.tabs(["Train a network", "Activation functions", "Gradient descent"])
    with t1:
        st.plotly_chart(_mlp(nn_data, nn_layers, nn_units, nn_act, nn_lr, nn_epochs), use_container_width=True)
        st.markdown("<div class='info-card'><b>Try this</b>: with 0 hidden layers the network is logistic regression. "
                    "Add one hidden layer and increase the units until the circles are separated. Then set a learning rate of 3: "
                    "what happens to the loss? Switch to sigmoid units in two layers and compare how fast the loss falls.</div>",
                    unsafe_allow_html=True)
    with t2:
        st.plotly_chart(plot_activation_functions(), use_container_width=True)
    with t3:
        st.plotly_chart(plot_gradient_descent_1d(), use_container_width=True)
        st.plotly_chart(plot_gradient_descent_2d(), use_container_width=True)

# ==========================================
# WORKSPACE: MONITORING & DRIFT (Day 9)
# ==========================================
elif mode == "📡 Model Monitoring & Drift":
    st.header("📡 Monitoring a Deployed Model")
    st.markdown("""
    A clinical risk model is trained once and then left in use for three years while the patient population changes.
    Choose how the world changes and watch discrimination, calibration and an input-drift alarm.
    """)
    st.sidebar.header("How the population changes")
    d_age = st.sidebar.slider("Patients get older by (years, over 3 years)", 0.0, 15.0, 8.0, 1.0)
    d_prev = st.sidebar.slider("Outcome becomes more common (log-odds)", 0.0, 1.5, 0.7, 0.1)
    d_cstr = st.sidebar.slider("Concept shift: predictor loses its meaning (strength)", 0.0, 1.0, 0.8, 0.1)
    d_cmon = st.sidebar.slider("Concept shift starts in month", 0, 35, 18)

    @st.cache_data(show_spinner="Simulating three years of patients...")
    def _drift(age, prev, cstr, cmon):
        return simulate_drift(age_shift=age, prevalence_shift=prev, concept_month=cmon, concept_strength=cstr)

    dd = _drift(d_age, d_prev, d_cstr, d_cmon)
    st.plotly_chart(plot_drift(dd), use_container_width=True)
    st.plotly_chart(plot_psi(dd), use_container_width=True)
    st.markdown("<div class='info-card'><b>Try this</b>: set the age shift to 0 and keep the concept shift. The drift alarm "
                "on age stays quiet while performance degrades: input monitoring cannot see a change in P(y | x). "
                "You also need outcome data, even if it arrives late.</div>", unsafe_allow_html=True)

# ==========================================
# WORKSPACE: CNNs & DOUBLE DESCENT (Day 10)
# ==========================================
elif mode == "🔲 CNNs & Double Descent":
    st.header("🔲 Convolution, Pooling, Deconvolution & Double Descent")
    t1, t2, t3, t4 = st.tabs(["Double descent", "Convolution", "Filters on a photo", "Pooling & upsampling"])
    with t1:
        c1, c2 = st.columns(2)
        dd_n = c1.slider("Training points n", 10, 40, 20, 5)
        dd_noise = c2.slider("Label noise", 0.0, 1.0, 0.5, 0.1)

        @st.cache_data(show_spinner="Fitting models of every size...")
        def _dd(n, noise):
            return double_descent_curve(n_train=n, noise=noise, seeds=40)
        st.plotly_chart(plot_double_descent(_dd(dd_n, dd_noise)), use_container_width=True)
        st.markdown("The test error peaks where the number of parameters equals the number of training points. "
                    "Set the noise to 0: does the peak survive?")
    with t2:
        c1, c2 = st.columns(2)
        cv_r = c1.slider("Window row", 0, 3, 0)
        cv_c = c2.slider("Window column", 0, 3, 0)
        st.plotly_chart(plot_convolution_step((cv_r, cv_c)), use_container_width=True)
        st.plotly_chart(plot_two_feature_maps(), use_container_width=True)
    with t3:
        st.plotly_chart(plot_filters_on_photo(), use_container_width=True)
        st.plotly_chart(plot_translation_equivariance(st.slider("Shift the digit by (pixels)", 1, 4, 2)), use_container_width=True)
    with t4:
        st.plotly_chart(plot_max_pooling(), use_container_width=True)
        st.plotly_chart(plot_transposed_convolution(), use_container_width=True)
        st.plotly_chart(plot_checkerboard(), use_container_width=True)
        st.plotly_chart(plot_upsampling_methods(st.select_slider("Upsampling factor", [2, 4, 8], value=4)), use_container_width=True)

# ==========================================
# WORKSPACE: RNNs, LSTMs & TIME SERIES (Day 11)
# ==========================================
elif mode == "🔁 RNNs & Time Series":
    st.header("🔁 Recurrent Networks, Time Series & Optimisers")
    t1, t2, t3, t4 = st.tabs(["Gradients through time", "Forecasting", "Heart rate (seq-to-seq)", "Optimisers"])
    with t1:
        st.plotly_chart(plot_gradient_through_time(steps=st.slider("Steps back in time", 10, 100, 50, 10)), use_container_width=True)
    with t2:
        c1, c2, c3 = st.columns(3)
        fc_look = c1.slider("Lookback (days)", 7, 56, 28, 7)
        fc_hidden = c2.slider("LSTM units", 4, 32, 16, 4)
        fc_epochs = c3.slider("Epochs", 10, 80, 40, 10)

        @st.cache_data(show_spinner="Training the LSTM (a few seconds)...")
        def _fc(look, hidden, epochs):
            return forecast_experiment(lookback=look, hidden=hidden, epochs=epochs)
        fc = _fc(fc_look, fc_hidden, fc_epochs)
        st.plotly_chart(plot_forecast_comparison(fc), use_container_width=True)
        st.plotly_chart(plot_recursive_forecast(fc), use_container_width=True)
        st.markdown("<div class='info-card'><b>Always compare with baselines</b>: on this mostly linear series a linear "
                    "autoregression is hard to beat. Does any LSTM setting change that?</div>", unsafe_allow_html=True)
    with t3:
        c1, c2 = st.columns(2)
        hr_hidden = c1.slider("LSTM units ", 4, 32, 16, 4)
        hr_epochs = c2.slider("Epochs ", 10, 80, 60, 10)

        @st.cache_data(show_spinner="Training the LSTM on interval sessions (about 10 seconds)...")
        def _hr(hidden, epochs):
            return heart_rate_experiment(hidden=hidden, epochs=epochs)
        hr = _hr(hr_hidden, hr_epochs)
        st.plotly_chart(plot_heart_rate(hr, k=st.slider("Test session", 0, 11, 0)), use_container_width=True)
        st.plotly_chart(plot_lstm_states(hr), use_container_width=True)
    with t4:
        st.plotly_chart(plot_optimiser_paths(steps=st.slider("Steps", 20, 200, 80, 20)), use_container_width=True)
        st.plotly_chart(plot_lr_schedules(), use_container_width=True)

# ==========================================
# WORKSPACE: RETRIEVAL & EMBEDDINGS (Day 12)
# ==========================================
elif mode == "📚 Retrieval & Embeddings":
    st.header("📚 Information Retrieval & Word Embeddings")
    t1, t2, t3 = st.tabs(["Search", "tf-idf", "Word embeddings"])
    with t1:
        q = st.text_input("Query", NLP_QUERY)
        st.plotly_chart(plot_retrieval(q), use_container_width=True)
        st.markdown("The collection: " + " ".join(f"**D{i + 1}** {d}" for i, d in enumerate(NLP_DOCS)))
    with t2:
        st.plotly_chart(plot_tfidf_matrix(st.slider("Terms shown", 8, 30, 18)), use_container_width=True)
        st.plotly_chart(plot_vector_space(), use_container_width=True)
    with t3:
        c1, c2, c3 = st.columns(3)
        sg_win = c1.slider("Context window", 1, 6, 2)
        sg_dim = c2.select_slider("Dimensions", [2, 4, 8, 16, 32], value=16)
        sg_ep = c3.slider("Epochs ", 1, 8, 4)

        @st.cache_data(show_spinner="Training skip-gram (a few seconds)...")
        def _sg(win, dim, ep):
            return train_skipgram(window=win, dim=dim, epochs=ep)
        sg = _sg(sg_win, sg_dim, sg_ep)
        st.plotly_chart(plot_embedding_map(sg), use_container_width=True)
        word = st.selectbox("Nearest neighbours of", sorted(w for w in sg["vocab"] if w in NLP_CAT_OF))
        st.table({"word": [n for n, _ in nearest(sg, word, 5)], "cosine": [round(s, 3) for _, s in nearest(sg, word, 5)]})

# ==========================================
# WORKSPACE: ATTENTION & TRANSFORMERS (Day 13)
# ==========================================
elif mode == "🤖 Attention & Transformers":
    st.header("🤖 Attention & Transformers")
    t1, t2, t3, t4 = st.tabs(["Attention", "Next-token sampling", "Positions", "Tokenisation"])
    with t1:
        st.plotly_chart(plot_attention_steps(seed=st.slider("Random weights (seed)", 0, 20, 3)), use_container_width=True)
        st.plotly_chart(plot_pronoun_attention(), use_container_width=True)
        st.plotly_chart(plot_scaling_by_sqrt_d(), use_container_width=True)
    with t2:
        temp = st.slider("Temperature", 0.1, 3.0, 1.0, 0.1)
        st.plotly_chart(plot_temperature(Ts=(temp,)), use_container_width=True)
    with t3:
        c1, c2 = st.columns(2)
        pe_T = c1.slider("Positions", 16, 128, 64, 16)
        pe_d = c2.select_slider("Dimensions", [16, 32, 64, 128], value=64)
        st.plotly_chart(plot_positional_encoding(pe_T, pe_d), use_container_width=True)
        st.plotly_chart(plot_rope(theta=st.slider("RoPE angle per position", 0.1, 1.0, 0.45, 0.05)), use_container_width=True)
    with t4:
        n_merges = st.slider("Number of BPE merges", 0, 60, 40)
        st.plotly_chart(plot_bpe(n_merges), use_container_width=True)
        word = st.text_input("Tokenise a word", "cardiorunner")
        st.write(" | ".join(t.replace("_", "") for t in bpe_tokenize(word.lower(), train_bpe(BPE_CORPUS, n_merges)) if t != "_"))
        st.plotly_chart(plot_parameter_breakdown(), use_container_width=True)

st.sidebar.markdown("""
<div style='text-align: center; color: gray; font-size: 0.8em;'>
    CM1001, CM2007, CM2011 Course Assets
</div>
""", unsafe_allow_html=True)
