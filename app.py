import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import sys 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, mean_squared_error, r2_score, recall_score, 
    precision_score, f1_score, mean_absolute_error, classification_report, 
    roc_auc_score, log_loss, median_absolute_error, confusion_matrix,
    matthews_corrcoef, cohen_kappa_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder
import time 

# Import SHAP and LIME libraries (REQUIRES: pip install shap lime)
try:
    import shap
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    # If not installed, we disable advanced plots
    LIME_AVAILABLE = False
    shap = None
    lime_tabular = None


# Import fuzzywuzzy for robust typo tolerance (requires local installation: pip install fuzzywuzzy python-Levenshtein)
try:
    import fuzzywuzzy.fuzz as fuzz
except ImportError:
    st.error("FUZZY MATCHING ERROR: Please install fuzzywuzzy and python-Levenshtein locally.")
    # Define a dummy function to prevent errors if running without the library
    class DummyFuzz:
        def ratio(self, a, b):
            return 0
        def partial_ratio(self, a, b):
            return 0
    fuzz = DummyFuzz()


# Apply a professional style globally
sns.set_theme(style="whitegrid", palette="deep") 

# --- 1. CONFIGURATION AND INITIAL STATE ---

st.set_page_config(layout="wide")

# Initialize Session State for memory
if 'df' not in st.session_state:
    st.session_state.df = None
if 'df_clean' not in st.session_state:
    st.session_state.df_clean = None
if 'tsa_mode' not in st.session_state:
    st.session_state.tsa_mode = False
if 'time_col_name' not in st.session_state:
    st.session_state.time_col_name = None
if 'current_ts_series' not in st.session_state:
    st.session_state.current_ts_series = None
if 'column_metadata' not in st.session_state: 
    st.session_state.column_metadata = {}

# --- 2. CORE UTILITY FUNCTIONS ---

@st.cache_data(show_spinner=False)
def upload_data(uploaded_file):
    """Loads the data and prepares the initial state."""
    
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Error: Unsupported file format.")
            return None
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None
    
    # Resetting flags/state variables
    st.session_state.tsa_mode = False
    st.session_state.time_col_name = None
    st.session_state.column_metadata = {}
    
    # --- Time Series/Metadata Detection Logic ---
    actual_date_cols = []
    for col in df.columns:
        if any(key in col.lower() for key in ['date', 'time', 'timestamp', 'txn', 'dt', 'day', 'month']):
            converted_col = pd.to_datetime(df[col], errors='coerce')
            if df[col].notna().sum() > 0 and converted_col.notna().sum() / df[col].notna().sum() > 0.8:
                df[col] = converted_col
                actual_date_cols.append(col)

        # Store detailed metadata for visualization logic
        if pd.api.types.is_numeric_dtype(df[col]):
            st.session_state.column_metadata[col] = 'Numeric'
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            st.session_state.column_metadata[col] = 'Time'
        elif df[col].nunique() < 50 or pd.api.types.is_object_dtype(df[col]):
            st.session_state.column_metadata[col] = 'Categorical'
        else:
            st.session_state.column_metadata[col] = 'Other'


    has_numeric_data = df.select_dtypes(include=np.number).shape[1] > 0
    
    if actual_date_cols and has_numeric_data:
        st.session_state.time_col_name = actual_date_cols[0]
        st.session_state.tsa_mode = True 
        st.success(f"✅ Data uploaded ({df.shape[0]} rows, {df.shape[1]} cols).")
        st.info(f"✨ A potential Time Series Index (**{st.session_state.time_col_name}**) was found. Please confirm below.")
    else:
        st.session_state.tsa_mode = False
        st.success(f"✅ Data uploaded ({df.shape[0]} rows, {df.shape[1]} cols). Proceeding to General Analytics.")

    st.session_state.df = df
    st.session_state.df_clean = df.copy()
    return df


def generate_summary(data):
    """Generates summary statistics."""
    st.subheader("📊 Data Summary Report")

    # 1. Dimensions and Types
    st.write(f"**Dimensions:** {data.shape[0]} rows, {data.shape[1]} columns.")
    st.dataframe(data.dtypes.rename("Data Type"), use_container_width=True)

    # 2. Missing Values Check
    missing_values = data.isnull().sum()
    total_missing = missing_values.sum()
    
    if total_missing > 0:
        st.warning(f"⚠️ Total Missing Values Detected: **{total_missing}**.")
        st.dataframe(missing_values[missing_values > 0].rename("Missing Count"), use_container_width=True)
        st.write("Bot recommends running **Cleaning/Anomaly** treatment.")
    else:
        st.info("✅ No missing values found in the dataset.")

    # 3. Statistical Summary
    col1, col2 = st.columns(2)
    numeric_cols = data.select_dtypes(include=['number'])
    categorical_cols = data.select_dtypes(exclude=['number', 'datetime'])
    
    if not numeric_cols.empty:
        desc = numeric_cols.agg(['mean', 'median', 'std']).T
        col1.markdown("**Numeric Statistics**")
        col1.dataframe(desc, use_container_width=True)

    if not categorical_cols.empty:
        desc = categorical_cols.agg(['nunique']).T
        col2.markdown("**Categorical Statistics**")
        col2.dataframe(desc, use_container_width=True)
        
    st.divider()


def handle_data_quality():
    """Performs missing value imputation and outlier capping."""
    data = st.session_state.df_clean.copy()
    
    with st.spinner("Processing data cleaning and anomaly detection..."):
        # 1. Missing Value Imputation
        missing_count_before = data.isnull().sum().sum()
        if missing_count_before > 0:
            for col in data.columns:
                if data[col].isnull().sum() > 0:
                    if pd.api.types.is_numeric_dtype(data[col]):
                        data[col].fillna(data[col].median(), inplace=True)
                    elif pd.api.types.is_object_dtype(data[col]) or data[col].nunique() < 20: 
                        data[col].fillna(data[col].mode()[0], inplace=True)
        
        # 2. Anomaly Detection/Treatment (IQR)
        outliers_treated = 0
        for col in data.select_dtypes(include=np.number).columns:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_count = len(data[(data[col] < lower_bound) | (data[col] > upper_bound)])
            if outlier_count > 0:
                data[col] = np.where(data[col] > upper_bound, upper_bound, data[col])
                data[col] = np.where(data[col] < lower_bound, lower_bound, data[col])
                outliers_treated += outlier_count
        
    st.session_state.df_clean = data
    st.success("🎉 Data Cleaning & Anomaly Treatment Complete! (This step handles missing target values.)")
    st.write(f"Missing values imputed: **{missing_count_before}**")
    st.write(f"Outliers capped (IQR method): **{outliers_treated}**")


def rmsle(y_true, y_pred):
    """Root Mean Squared Logarithmic Error"""
    # Clip predictions to prevent errors with log(negative number)
    y_pred = np.clip(y_pred, 0, np.inf) 
    return np.sqrt(np.mean(np.power(np.log1p(y_pred) - np.log1p(y_true), 2)))


def suggest_ml_model(data):
    """
    Suggests ML models using a robust scikit-learn comparison pipeline.
    """
    st.subheader("🧠 AutoML Model Suggestion (Scikit-learn)")
    
    with st.sidebar:
        st.markdown("### AutoML Setup")
        if data is None or data.empty:
            st.warning("Upload data first.")
            return

        target_column = st.selectbox("Target Column", data.columns)
        
        # Simple task type detection based on target cardinality
        n_unique = data[target_column].nunique()
        if n_unique <= 20 and n_unique > 1:
            task_type_prompt = st.radio("Task Type", ('Classification', 'Regression'), index=0)
        else:
            task_type_prompt = st.radio("Task Type", ('Classification', 'Regression'), index=1)


        if 'run_automol' not in st.session_state:
            st.session_state['run_automol'] = False
            
        if st.button("Run Model Comparison"):
            st.session_state['run_automol'] = True
            st.rerun()
        
    if st.session_state.get('run_automol'):
        with st.spinner(f"Preparing data and comparing models for {task_type_prompt}..."):
            
            # 1. Prepare Data for Scikit-learn
            df = data.copy()
            
            # CRITICAL: Drop rows where the target value is missing
            df = df.dropna(subset=[target_column]) 
            
            # Define Features (X) and Target (y)
            X = df.drop(columns=[target_column] + [col for col, dtype in st.session_state.column_metadata.items() if dtype == 'Time'], errors='ignore')
            y = df[target_column]

            # Store feature names for SHAP/LIME
            feature_names = X.columns.tolist()

            # Handle Categorical features via Label Encoding
            for col in X.select_dtypes(include=['object', 'category']).columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                
            # Final check for missing values in features (should be minimal after initial cleaning)
            X = X.fillna(X.median())
            
            # Convert X to numpy array for SHAP/LIME compatibility
            X_array = X.values

            if X.shape[0] < 10:
                st.error("Not enough clean data to train a model.")
                st.session_state['run_automol'] = False
                return
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            y_test_array = y_test.values

            # 2. Define Models and Metrics
            model_results = []
            
            if task_type_prompt == 'Classification':
                # CLASSIFICATION MODELS (5 MODELS)
                models = [
                    ('Random Forest Classifier', RandomForestClassifier(random_state=42)),
                    ('Logistic Regression', LogisticRegression(random_state=42, max_iter=1000)),
                    ('Gradient Boosting Classifier', GradientBoostingClassifier(random_state=42)),
                    ('Decision Tree', DecisionTreeClassifier(random_state=42)),
                    ('K-Nearest Neighbors', KNeighborsClassifier())
                ]
                
                # --- CLASSIFICATION METRICS ---
                def classify_metrics(y_true, y_pred, y_prob):
                    metrics = {
                        'Accuracy': accuracy_score(y_true, y_pred),
                        'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                        'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                        'F1 Score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
                        'Log Loss': log_loss(y_true, y_prob) if y_prob.shape[1] > 1 else log_loss(y_true, y_prob[:, 1]),
                        'Kappa': cohen_kappa_score(y_true, y_pred), 
                        'MCC': matthews_corrcoef(y_true, y_pred) 
                    }
                    if y_prob.shape[1] == 2: # Binary classification for AUC
                        metrics['AUC-ROC'] = roc_auc_score(y_true, y_prob[:, 1], multi_class='raise')
                    return metrics
                
                sort_metric = 'Accuracy'
            else: 
                # REGRESSION MODELS (5 MODELS)
                models = [
                    ('Random Forest Regressor', RandomForestRegressor(random_state=42)),
                    ('Gradient Boosting Regressor', GradientBoostingRegressor(random_state=42)),
                    ('Linear Regression', LinearRegression()),
                    ('Ridge Regression', Ridge(random_state=42)),
                    ('K-Nearest Neighbors Regressor', KNeighborsRegressor())
                ]
                
                # --- REGRESSION METRICS ---
                metrics_func = lambda y_true, y_pred: {
                    'R2': r2_score(y_true, y_pred), 
                    'MSE': mean_squared_error(y_true, y_pred),
                    'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
                    'MAE': mean_absolute_error(y_true, y_pred),
                    'Median AE': median_absolute_error(y_true, y_pred),
                    'RMSLE': rmsle(y_true, y_pred)
                }
                sort_metric = 'R2'

            # 3. Compare Models
            for name, model in models:
                start_time = time.time()
                try:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    
                    if task_type_prompt == 'Classification':
                        if hasattr(model, 'predict_proba'):
                            y_prob = model.predict_proba(X_test)
                            scores = classify_metrics(y_test, y_pred, y_prob)
                        else: # Handle models without predict_proba 
                            scores = classify_metrics(y_test, y_pred, np.zeros((len(y_pred), y_test.nunique()))) 
                    else:
                        scores = metrics_func(y_test, y_pred)

                    # Simulate Cross-Validation for a more robust score (optional, but good practice)
                    cv_score = np.mean(cross_val_score(model, X, y, cv=3, scoring=sort_metric.lower(), error_score='raise'))

                    tt_sec = time.time() - start_time
                    
                    model_results.append({
                        'Model': name, 
                        f'CV {sort_metric}': f"{cv_score:.4f}",
                        **{k: f"{v:.4f}" for k, v in scores.items()}, 
                        'TT(Sec)': f"{tt_sec:.3f}", 
                        'Estimator': model,
                        'Y_Pred': y_pred
                    })
                except Exception as e:
                    model_results.append({'Model': name, 'Error': f"Training failed: {e}"})

            # 4. Display Results
            results_df = pd.DataFrame(model_results).sort_values(by=f'CV {sort_metric}', ascending=False).reset_index(drop=True)
            
            st.success("✅ Model Comparison Complete!")

            st.markdown(f"### 🏆 Top {len(models)} Model Metrics")
            st.dataframe(results_df.drop(columns=['Estimator', 'Y_Pred'], errors='ignore'), use_container_width=True)

            # 5. Diagnostic Visualization for the Best Model
            best_result = results_df.iloc[0]
            best_model_name = best_result['Model']
            best_estimator = best_result['Estimator']
            y_pred_best = best_result['Y_Pred']

            st.markdown(f"### ✨ Best Model Diagnostics: **{best_model_name}**")
            
            col_a, col_b = st.columns(2)

            # --- REGRESSION PLOTS ---
            if task_type_prompt == 'Regression':
                # PLOT 1: Residuals Plot (Model-Specific Diagnostic)
                with col_a:
                    st.markdown("#### Residuals Plot")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    residuals = y_test - y_pred_best
                    sns.scatterplot(x=y_pred_best, y=residuals, ax=ax)
                    ax.hlines(0, xmin=min(y_pred_best), xmax=max(y_pred_best), color='red', linestyles='--')
                    ax.set_xlabel("Predicted Values")
                    ax.set_ylabel("Residuals (Actual - Predicted)")
                    ax.set_title("Residuals Analysis")
                    st.pyplot(fig) # Explicitly pass fig

                # PLOT 2: Actual vs. Predicted (Visual Fit)
                with col_b:
                    st.markdown("#### Actual vs. Predicted")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.scatterplot(x=y_test, y=y_pred_best, ax=ax)
                    ax.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', lw=2)
                    ax.set_xlabel("Actual Values")
                    ax.set_ylabel("Predicted Values")
                    ax.set_title("Model Fit Check")
                    st.pyplot(fig) # Explicitly pass fig
            
            # --- CLASSIFICATION PLOTS ---
            else: 
                # PLOT 1: Confusion Matrix (Visual Diagnostic)
                with col_a:
                    st.markdown("#### Confusion Matrix")
                    cm = confusion_matrix(y_test, y_pred_best)
                    cm_df = pd.DataFrame(cm, index=y.unique(), columns=y.unique())
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
                    ax.set_title("Confusion Matrix")
                    ax.set_ylabel("True Label")
                    ax.set_xlabel("Predicted Label")
                    st.pyplot(fig) # Explicitly pass fig
                
                # PLOT 2: Feature Importance (if available, for tree-based models)
                if hasattr(best_estimator, 'feature_importances_'):
                    with col_b:
                        st.markdown("#### Feature Importance")
                        
                        feature_importance = pd.Series(best_estimator.feature_importances_, index=X.columns)
                        feature_importance = feature_importance.sort_values(ascending=False).head(10)

                        fig, ax = plt.subplots(figsize=(6, 4))
                        sns.barplot(x=feature_importance.values, y=feature_importance.index, ax=ax, palette="viridis")
                        ax.set_title(f"Top 10 Feature Importance for {best_model_name}")
                        st.pyplot(fig) # Explicitly pass fig
                
                # REPORT: Classification Report (Text Diagnostic - Always available)
                st.markdown("#### Classification Report")
                report = classification_report(y_test, y_pred_best, output_dict=True, zero_division=0)
                report_df = pd.DataFrame(report).transpose().round(4)
                st.dataframe(report_df)
            
            st.markdown("---")
            st.markdown("### 6. Model Interpretability (SHAP/LIME)")
            
            # --- SHAP Global Interpretability ---
            if LIME_AVAILABLE and hasattr(best_estimator, 'feature_importances_'):
                st.markdown("#### SHAP Global Feature Importance")
                try:
                    # SHAP needs the background data for explanation
                    explainer = shap.TreeExplainer(best_estimator)
                    shap_values = explainer.shap_values(X_test)
                    
                    # Create the figure object explicitly for SHAP plot
                    plt.figure()
                    if task_type_prompt == 'Classification':
                        # For multi-class, use the absolute mean for the first class for simplicity.
                        if isinstance(shap_values, list):
                            shap.summary_plot(shap_values[0], X_test, feature_names=feature_names, plot_type="bar", show=False)
                        else:
                            shap.summary_plot(shap_values, X_test, feature_names=feature_names, plot_type="bar", show=False)
                    else:
                        shap.summary_plot(shap_values, X_test, feature_names=feature_names, plot_type="bar", show=False)

                    st.pyplot(plt.gcf(), bbox_inches='tight') # Pass the global figure
                    plt.clf()
                except Exception as e:
                     st.warning(f"SHAP Plot Failed (Model/Data incompatibility): {e}")

            # --- LIME Local Interpretability (Explaining the first instance) ---
            if LIME_AVAILABLE:
                st.markdown("#### LIME Local Explanation (First Test Instance)")
                try:
                    # LIME Setup
                    explainer = lime_tabular.LimeTabularExplainer(
                        training_data=X_train.values,
                        feature_names=feature_names,
                        class_names=y.unique().astype(str) if task_type_prompt == 'Classification' else ['Target'],
                        mode='classification' if task_type_prompt == 'Classification' else 'regression'
                    )
                    
                    # Explain the first instance in the test set
                    instance_index = 0
                    test_instance = X_test.iloc[instance_index].values
                    
                    # Ensure prediction function returns class labels or probabilities
                    if task_type_prompt == 'Classification':
                        predict_fn = best_estimator.predict_proba
                    else:
                        predict_fn = best_estimator.predict
                        
                    explanation = explainer.explain_instance(
                        test_instance,
                        predict_fn,
                        num_features=5
                    )
                    
                    st.text(f"Explaining instance where Actual Target is: {y_test_array[instance_index]}")
                    
                    # Convert LIME plot to Streamlit compatible object
                    fig = explanation.as_pyplot_figure()
                    st.pyplot(fig) # Pass the figure explicitly
                    plt.close(fig)
                        
                except Exception as e:
                    st.warning(f"LIME Plot Failed (Check target variable format/type): {e}")
            
            
            st.session_state['run_automol'] = False


# --- 3. VISUALIZATION FUNCTIONS (TSA & GENERAL) ---

def get_column_metadata(col_name):
    """Retrieves the stored type for a column."""
    return st.session_state.column_metadata.get(col_name, 'Other')


def generate_visualization(data, column_info=None):
    """Generates plots based on data types and visualization classification rules."""
    
    st.subheader("--- Visualization Suggestions (Data-Driven) ---")
    
    plotted_successfully = False
    # Check if the prompt was a specific column request (i.e., not just 'visualize' or '2')
    col1_req, col2_req, plot_type = column_info
    is_specific_request = col1_req is not None and col1_req.lower() not in ['visualization', 'visualize', '2']
    
    # Use the cased column names stored in session state
    col1 = col1_req 
    col2 = col2_req 
    
    if col1 is None and col2 is None:
        # Fall through to Auto-Suggestion Plots (3.)
        pass

    # --- Start Plotting Logic ---
    
    # 1. TIME SERIES PLOT (HIGH PRIORITY if in TSA mode)
    if st.session_state.tsa_mode and (not is_specific_request or plot_type == 'ts'):
        time_col_name = st.session_state.time_col_name
        numeric_cols = data.select_dtypes(include=np.number).columns
        
        if len(numeric_cols) == 0:
            st.warning("Time Series Mode active but no numeric data found to plot.")
            return

        target_col = numeric_cols[0] # Fallback default
        
        # If user specified a column, use it if it's numeric
        if col1 and col1 != time_col_name and col1 in data.columns and pd.api.types.is_numeric_dtype(data[col1]):
            target_col = col1
        elif col2 and col2 != time_col_name and col2 in data.columns and pd.api.types.is_numeric_dtype(data[col2]):
            target_col = col2

        # Prepare data for plotting
        temp_df = data.copy()
        
        # CRITICAL: Ensure the time column is the index for plotting
        if time_col_name in temp_df.columns and temp_df.index.name != time_col_name:
            temp_df = temp_df.set_index(time_col_name).sort_index()

        # Generate the Time Series Plot (Matplotlib)
        fig, ax = plt.subplots(figsize=(12, 5))
        temp_df[target_col].plot(ax=ax, linewidth=2.5, marker='o', markersize=4, linestyle='-')
        ax.set_title(f'Time Series Plot: {target_col} over Time (Styled)', fontsize=16, fontweight='bold')
        ax.set_xlabel(time_col_name, fontsize=12)
        ax.set_ylabel(target_col, fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig) # Explicitly pass fig
        return

    # 2. CUSTOM PLOT GENERATION (General Mode - Robust Bivariate/Univariate)
    if is_specific_request:
        
        if not col1:
             st.warning("Could not identify the requested column(s).")
             # Fall through to auto-suggestions
        else:
            
            # Retrieve types using the *actual* cased column names
            type1 = get_column_metadata(col1)
            type2 = get_column_metadata(col2) if col2 else 'Unknown'
            
            # Use st.columns for better plot layout flexibility
            col_A, col_B = st.columns(2)
            
            try:
                if col2 is None:
                    # A. UNIVARIATE PLOT
                    with col_A:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        if type1 == 'Numeric' or plot_type == 'hist':
                            sns.histplot(data[col1], kde=True, ax=ax, bins=30, line_kws={'linewidth': 3})
                            ax.set_title(f'Distribution: {col1} (Histogram)', fontsize=14, fontweight='bold')
                            plotted_successfully = True
                        elif type1 == 'Categorical' or plot_type == 'bar':
                            top_n = data[col1].value_counts().iloc[:15]
                            sns.countplot(data=data, x=col1, order=top_n.index, ax=ax, saturation=0.7)
                            ax.set_title(f'Frequency: {col1} (Count Plot) - Top {len(top_n)}', fontsize=14, fontweight='bold')
                            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
                            plotted_successfully = True
                        
                        if plotted_successfully:
                            plt.tight_layout()
                            st.pyplot(fig) # Explicitly pass fig
                
                elif col2:
                    # B. BIVARIATE PLOT

                    # --- CRITICAL FIX: Prioritize Time Series Plotting ---
                    if (type1 == 'Time' and type2 == 'Numeric') or (type1 == 'Numeric' and type2 == 'Time'):
                        
                        time_col = col1 if type1 == 'Time' else col2
                        num_col = col2 if type1 == 'Time' else col1

                        fig, ax = plt.subplots(figsize=(12, 5)) 
                        temp_df = data.copy()
                        
                        # CRITICAL: If the time column isn't already the index, set it for plotting
                        if time_col in temp_df.columns and temp_df.index.name != time_col:
                            temp_df.set_index(time_col, inplace=True)
                        
                        temp_df[num_col].plot(ax=ax, linewidth=2.5, marker='o', markersize=4, linestyle='-')
                        ax.set_title(f'Time Series Plot: {num_col} over {time_col}', fontsize=16, fontweight='bold')
                        ax.set_xlabel(time_col, fontsize=12)
                        ax.set_ylabel(num_col, fontsize=12)
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plotted_successfully = True
                        return # Execute Time Series plot and exit visualization function.
                    
                    # --- End of Time Series Fix ---

                    
                    if type1 == 'Numeric' and type2 == 'Numeric':
                        # Numeric vs Numeric -> Scatter Plot
                        fig, ax = plt.subplots(figsize=(8, 5))
                        sns.regplot(x=data[col1], y=data[col2], scatter_kws={'alpha':0.6, 's': 30}, line_kws={'color': 'red'}, ax=ax)
                        ax.set_title(f'Relationship: {col1} vs {col2} (Scatter/Regression)', fontsize=16, fontweight='bold')
                        plt.tight_layout()
                        st.pyplot(fig) # Explicitly pass fig
                        plotted_successfully = True
                    
                    elif (type1 == 'Categorical' and type2 == 'Numeric') or (type1 == 'Numeric' and type2 == 'Categorical'):
                        # Categorical vs Numeric -> Multiple Distribution Plots (Enhanced Plotting)
                        cat_col = col1 if type1 == 'Categorical' else col2
                        num_col = col2 if type1 == 'Categorical' else col1
                        
                        st.markdown(f"### Distribution Analysis: {num_col} by {cat_col}")
                        
                        # Plot 1: Box Plot (Standard)
                        with col_A:
                            fig_box, ax_box = plt.subplots(figsize=(6, 4))
                            sns.boxplot(x=data[cat_col], y=data[num_col], ax=ax_box, linewidth=1.5, fliersize=3, palette="pastel")
                            ax_box.set_title(f'1. Box Plot', fontsize=14, fontweight='bold')
                            ax_box.set_xticklabels(ax_box.get_xticklabels(), rotation=45, ha='right')
                            plt.tight_layout()
                            st.pyplot(fig_box) # Explicitly pass fig_box

                        # Plot 2: Violin Plot (Density) - Used if 'box' is not the specific request
                        with col_B:
                            fig_violin, ax_violin = plt.subplots(figsize=(6, 4))
                            sns.violinplot(x=data[cat_col], y=data[num_col], ax=ax_violin, inner="quartile", palette="deep")
                            ax_violin.set_title(f'2. Violin Plot', fontsize=14, fontweight='bold')
                            ax_violin.set_xticklabels(ax_violin.get_xticklabels(), rotation=45, ha='right')
                            plt.tight_layout()
                            st.pyplot(fig_violin) # Explicitly pass fig_violin

                        # Plot 3: Bar Plot (Mean Comparison) - MOVED OUTSIDE CONDITIONAL BLOCK
                        st.markdown("#### Mean Comparison (Bar Plot)")
                        fig_bar, ax_bar = plt.subplots(figsize=(10, 5))
                        sns.barplot(x=data[cat_col], y=data[num_col], ax=ax_bar, capsize=0.1, errwidth=1, palette="viridis")
                        ax_bar.set_title(f'Mean {num_col} by {cat_col} (Bar Plot w/ CI)', fontsize=16, fontweight='bold')
                        ax_bar.set_xticklabels(ax_bar.get_xticklabels(), rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig_bar) # Explicitly pass fig_bar
                        
                        plotted_successfully = True
                    
                    elif type1 == 'Categorical' and type2 == 'Categorical':
                        # Categorical vs Categorical -> Grouped Bar Chart (Counts)
                        col_count, col_heat = st.columns(2)
                        
                        with col_count:
                            st.markdown("#### Grouped Bar Chart (Counts)")
                            fig_bar, ax_bar = plt.subplots(figsize=(6, 4))
                            sns.countplot(data=data, x=col1, hue=col2, ax=ax_bar)
                            ax_bar.set_title(f'Counts: {col1} by {col2}', fontsize=14, fontweight='bold')
                            ax_bar.set_xlabel(col1, fontsize=10)
                            ax_bar.set_ylabel('Count', fontsize=10)
                            ax_bar.set_xticklabels(ax_bar.get_xticklabels(), rotation=45, ha='right')
                            plt.tight_layout()
                            st.pyplot(fig_bar) # Explicitly pass fig_bar
                        
                        with col_heat:
                            # Heatmap (Proportions)
                            st.markdown("#### Relationship Heatmap (Proportions)")
                            ct = pd.crosstab(data[col1], data[col2], normalize='index')
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.heatmap(ct, annot=True, fmt=".2f", cmap="Blues", ax=ax, linewidths=.5, linecolor='lightgray')
                            ax.set_title(f'Relationship: {col1} vs {col2} (Heatmap)', fontsize=14, fontweight='bold')
                            ax.set_xlabel(col2, fontsize=10)
                            ax.set_ylabel(col1, fontsize=10)
                            plt.tight_layout()
                            st.pyplot(fig) # Explicitly pass fig
                        
                        plotted_successfully = True

                if plotted_successfully:
                    st.info(f"Custom Plot generated for: {col1} {'' if not col2 else 'vs '+col2}")
                    return
                else:
                    st.warning(f"❌ Cannot generate a specialized plot for the requested columns/types.")

            except Exception as e:
                st.error(f"Error plotting custom visualization. Check if columns exist and are correct: {e}")
                
            
    # 3. AUTO-SUGGESTION PLOTS (Run if command was generic OR custom plot failed)
    
    # ... (Auto-suggestion logic remains the same)
    if not plotted_successfully:
        
        st.markdown("---")
        st.subheader("Auto-Generated Plot Suggestions:")
        
        numeric_cols = [col for col, dtype in st.session_state.column_metadata.items() if dtype == 'Numeric']
        categorical_cols = [col for col, dtype in st.session_state.column_metadata.items() if dtype == 'Categorical']

        col_left, col_right = st.columns(2)
        
        # Plot 1: Numeric Distribution (Univariate)
        if len(numeric_cols) >= 1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.histplot(data[numeric_cols[0]], kde=True, ax=ax1, bins=25, line_kws={'linewidth': 3})
            ax1.set_title(f'1. Distribution Plot: {numeric_cols[0]}', fontsize=14)
            col_left.pyplot(fig1) # Explicitly pass fig1
        else:
            col_left.info("No numeric columns for Distribution Plot.")

        # Plot 2: Numeric vs Numeric Relationship (Bivariate)
        if len(numeric_cols) >= 2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.scatterplot(x=data[numeric_cols[0]], y=data[numeric_cols[1]], ax=ax2, alpha=0.7)
            ax2.set_title(f'2. Relationship: {numeric_cols[0]} vs {numeric_cols[1]}', fontsize=14)
            col_right.pyplot(fig2) # Explicitly pass fig2
        else:
            col_right.info("Need at least two numeric columns for a Scatter Plot.")

        # Final Suggestions List 
        st.markdown("---")
        if categorical_cols and numeric_cols:
            st.info(f"**💡 Tip:** Try specific commands like: `visualize {categorical_cols[0]} vs {numeric_cols[0]} bar`")
        st.info("To request a specific plot, use commands like: `visualize NumericCol`, `visualize CatCol vs NumCol`.")


# --- 4. MAIN STREAMLIT APPLICATION LAYOUT ---

# Define core commands and their associated concept keywords for dynamic NLP.
DYNAMIC_CONCEPT_MAP = {
    'SUMMARY': ['summary', 'describe', 'overview', 'report', 'details', 'variables', 'stats', 'data to me', 'dimensions', 'description'],
    'CLEANING': ['clean', 'impute', 'anomaly', 'quality', 'prepare', 'data prep', 'fix', 'missing value', 'outliers', 'handling'],
    'AUTOML': ['automl', 'model', 'predict', 'classification', 'regression', 'machine learning', 'ml', 'suggest model', 'best algorithm'],
    'UPLOAD_NEW': ['upload', 'new data', 'new file', 'load', 'reset'],
    'EXIT': ['exit', 'quit', 'stop', 'close']
}
CORE_COMMANDS = {key.lower(): key for key in DYNAMIC_CONCEPT_MAP.keys()} 
FUZZY_THRESHOLD = 65 

# CRITICAL FIX: Map common visualization keywords to a standard plot type
PLOT_TYPE_SYNONYMS = {
    'scatter': 'reg', 'regression': 'reg',
    'bar': 'bar', 'count': 'bar', 'group': 'bar',
    'box': 'box', 'violin': 'box', 'dist': 'hist',
    'histogram': 'hist', 'distribution': 'hist',
    'heatmap': 'heatmap', 'matrix': 'heatmap',
    'ts': 'ts', 'time': 'ts', 'series': 'ts'
}

def find_best_column_in_prompt(prompt_tokens, data_columns):
    """
    Finds the best matching column name within a list of prompt tokens,
    and returns the best match (cased name) and the index/length of the matched phrase.
    """
    best_col = None
    best_score = 0
    
    # Normalize columns for quick matching
    lower_cols = [col.lower() for col in data_columns]
    
    # Iterate through all possible multi-word phrases in the prompt (up to 3 words)
    for length in range(3, 0, -1):
        for i in range(len(prompt_tokens) - length + 1):
            phrase = " ".join(prompt_tokens[i : i + length])
            
            # Check against all known column names
            for exact_col, lower_col in zip(data_columns, lower_cols):
                # Use partial_ratio to handle cases where the column name is part of the prompt
                score = fuzz.partial_ratio(phrase, lower_col)
                
                # If partial match is too low, check for exact/ratio match
                if score < 70:
                    score = fuzz.ratio(phrase, lower_col)

                if score > best_score and score >= 85: # Require high score for column match
                    best_score = score
                    best_col = exact_col
                    return best_col, i, length
                    
    return None, -1, 0


def interpret_prompt(prompt):
    """
    Implements dynamic command interpretation using tokenization for robust visualization
    and enhanced fuzzy/partial ratio checking for natural language commands.
    """
    prompt_lower = prompt.lower().strip()
    
    # --- 1. VISUALIZE Command (Dynamic Token-based Analysis) ---
    
    if st.session_state.df is None:
        return 'UNKNOWN', None
        
    # 1. Tokenize the prompt for analysis (handles spaces, commas, etc.)
    tokens = [t.strip() for t in re.split(r'[\s,]+', prompt_lower) if t.strip()]
    data_columns = list(st.session_state.df.columns)
    
    # Include all plot type synonyms in the trigger check 
    vis_trigger_words = ['visualize', 'plot', 'show', 'graph', 'compare', '2'] + list(PLOT_TYPE_SYNONYMS.keys())
    
    # Flag to check if we should look for columns
    if any(t in tokens for t in vis_trigger_words):
        
        col1 = None
        col2 = None
        plot_type = None
        
        # A. Find columns
        matched_cols = []
        
        # Use a copy of tokens and column names for iterative matching
        working_tokens = list(tokens)
        working_cols = list(data_columns)
        
        # Find Col 1
        c1, c1_idx, c1_len = find_best_column_in_prompt(working_tokens, working_cols)
        if c1:
            col1 = c1
            matched_cols.append(c1)
            
            # Remove tokens corresponding to Col 1 and remove Col 1 from search list
            del working_tokens[c1_idx : c1_idx + c1_len]
            working_cols.remove(c1)

            # Find Col 2
            c2, _, _ = find_best_column_in_prompt(working_tokens, working_cols)
            if c2:
                col2 = c2
                matched_cols.append(c2)

        # B. Find plot type (anywhere in the prompt)
        for token in tokens:
            # Check for synonyms and explicit plot names
            for synonym, plot_key in PLOT_TYPE_SYNONYMS.items():
                if token.startswith(synonym) and fuzz.partial_ratio(synonym, token) > 80:
                    plot_type = plot_key
                    break
            if plot_type:
                break
        
        # If any column was successfully identified, trigger VISUALIZE
        if col1 or col2:
             # Return the *original* cased column names
            return 'VISUALIZE', (col1, col2, plot_type)
        
        # If visualization was requested, but no columns found (e.g., just 'visualize')
        if 'visualize' in prompt_lower or 'plot' in prompt_lower:
             return 'VISUALIZE', ('visualization', None, None) 
        
    # --- 2. DYNAMIC CONCEPT MATCHING (Enhanced NLP for core commands) ---
    
    # Check explicitly known numerical/simple keywords first for better UX
    if '1' in prompt_lower: return 'SUMMARY', None
    if '3' in prompt_lower: return 'CLEANING', None
    if '4' in prompt_lower: return 'AUTOML', None

    best_match = 'UNKNOWN'
    max_confidence = 0
    
    # Iterate through all command concepts and use partial_ratio for dynamic matching
    for command, concepts in DYNAMIC_CONCEPT_MAP.items():
        for concept in concepts:
            # Calculate how well the short concept string matches any part of the long prompt string
            confidence = fuzz.partial_ratio(concept, prompt_lower)
            
            # We choose the one with the highest confidence score.
            if confidence > max_confidence:
                max_confidence = confidence
                best_match = command
    
    # Only return a match if the confidence is high enough
    if max_confidence >= FUZZY_THRESHOLD:
        return best_match, None
    
    # --- Fallback: Original Simple Fuzzy Check on the first word (Least likely) ---
    max_similarity = 0
    command_word = prompt_lower.split()[0] if prompt_lower else ''

    for target_word, command_key in CORE_COMMANDS.items():
        sim = fuzz.ratio(command_word, target_word.lower())
        if sim > max_similarity:
            max_similarity = sim
            best_match = command_key

    if max_similarity >= FUZZY_THRESHOLD:
        return best_match, None

    return 'UNKNOWN', None


def main_app():
    st.title("🤖 Augmented Analytics Bot (Streamlit)")

    # --- Sidebar: File Upload and State Management ---
    with st.sidebar:
        st.header("1. Data Ingestion")
        uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

        if uploaded_file is not None:
            upload_data(uploaded_file)
        
        # TSA Confirmation Logic
        if st.session_state.df is not None and st.session_state.time_col_name:
            st.markdown("---")
            st.markdown("### Time Series Mode Detected")
            
            tsa_confirm = st.radio(f"Process as Time Series (Index: {st.session_state.time_col_name})?", ('No', 'Yes'))
            
            if tsa_confirm == 'Yes':
                st.session_state.tsa_mode = True
                
                # Finalize index setup only when confirmed
                if st.session_state.df_clean.index.name != st.session_state.time_col_name:
                    # Defensive programming: ensure the time column is present before setting index
                    if st.session_state.time_col_name in st.session_state.df_clean.columns:
                        st.session_state.df_clean = st.session_state.df_clean.set_index(st.session_state.time_col_name).sort_index()
                    else:
                        st.warning(f"Time column '{st.session_state.time_col_name}' not found after cleaning. Disabling TSA mode.")
                        st.session_state.tsa_mode = False
                        
                if st.session_state.tsa_mode:
                    st.success("Time Series Mode Active.")
            else:
                st.session_state.tsa_mode = False
                st.info("General Analytics Mode Active.")

    # --- CRITICAL FIX: If data is None after the sidebar processing, stop here ---
    if st.session_state.df is None:
        st.info("Upload a dataset to begin.")
        return 


    # --- Main Content: Command Interface ---
    
    # This block is now guaranteed to run ONLY if st.session_state.df is NOT None.
    st.header("2. Analysis Command Center")

    # Chat interface for prompt simulation
    user_prompt = st.text_input(
        "Enter a command:",
        placeholder="e.g., show me a bar chart of Region and Sales, visualize Age vs Salary"
    )
    
    # Display available commands
    st.markdown("""
        **Available Commands (Try natural language!):**
        1. `SUMMARY` (e.g., *describe the data to me*)
        2. `VISUALIZE` (e.g., *show me a scatter plot of Age and Salary*)
        3. `CLEANING` (e.g., *perform missing value handling*)
        4. `AUTOML` (e.g., *suggest a machine learning model*)
    """)
    
    st.markdown("---")

    if user_prompt:
        command, column_info = interpret_prompt(user_prompt)
        data_to_use = st.session_state.df_clean if st.session_state.df_clean is not None else st.session_state.df

        if command == 'SUMMARY':
            generate_summary(data_to_use)
            
        elif command == 'VISUALIZE':
            generate_visualization(data_to_use, column_info)
            
        elif command == 'CLEANING':
            handle_data_quality()
            
        elif command == 'AUTOML':
            suggest_ml_model(data_to_use)
            
        elif command == 'UPLOAD_NEW':
            # Reset state and prompt user to upload new file in the sidebar
            st.session_state.df = None
            st.session_state.df_clean = None
            st.session_state.tsa_mode = False
            st.success("State reset. Please upload the new file in the sidebar.")
            
        elif command == 'EXIT':
            st.stop()
            
        else:
            st.error(f"❌ Command **'{user_prompt}'** not recognized. Try one of the supported commands or their variations.")
    
    # Display sample data for verification (This line is now safe)
    st.subheader("Raw Data Preview")
    st.dataframe(st.session_state.df.head(), use_container_width=True)


if __name__ == "__main__":
    main_app()