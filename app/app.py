# import sys
# import os

# # 🔥 Add project root to path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# import streamlit as st
# import pandas as pd
# import numpy as np

# from src.ga.genetic_algorithm import GeneticAlgorithm
# from src.preprocessing.feature_filter import filter_features
# from src.models.model_evaluator import evaluate_models
# from src.visualization.plots import plot_feature_importance

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler


# # ===============================
# # 🧠 Preprocessing Function
# # ===============================
# def preprocess_data(df, target_column):
#     import pandas as pd
#     from sklearn.impute import SimpleImputer
#     from sklearn.preprocessing import StandardScaler

#     # Drop useless columns
#     df = df.drop(columns=["id"], errors="ignore")
#     df = df.drop(columns=[col for col in df.columns if "Unnamed" in col], errors="ignore")

#     # Encode categorical columns
#     for col in df.columns:
#         if df[col].dtype == "object":
#             df[col] = df[col].astype("category").cat.codes

#     # Split
#     X = df.drop(columns=[target_column]).values
#     y = df[target_column].values

#     # Handle missing values
#     imputer = SimpleImputer(strategy="mean")
#     X = imputer.fit_transform(X)

#     # Scale
#     scaler = StandardScaler()
#     X = scaler.fit_transform(X)

#     return X, y


# # ===============================
# # 🌐 UI
# # ===============================
# st.title("🧬 Genetic Algorithm Feature Selection System")

# uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

# if uploaded_file:
#     df = pd.read_csv(uploaded_file)

#     st.subheader("📊 Dataset Preview")
#     st.write(df.head())

#     target_column = st.selectbox("Select Target Column", df.columns)

#     if st.button("🚀 Run Feature Selection"):

#         # Preprocess
#         X, y = preprocess_data(df, target_column)

#         st.write("Original Shape:", X.shape)

#         # Filter
#         top_k = min(20, X.shape[1])
#         filtered_indices = filter_features(X, y, top_k=top_k)
#         X_filtered = X[:, filtered_indices]

#         st.write("After Filter Shape:", X_filtered.shape)

#         # GA
#         ga = GeneticAlgorithm(X_filtered, y, population_size=10, generations=5)
#         best_chromosome, best_fitness, history = ga.run()

#         selected_local = np.where(best_chromosome == 1)[0]
#         final_features = filtered_indices[selected_local]

#         st.success(f"Best Fitness: {best_fitness:.4f}")
#         st.write("Selected Features:", final_features)

#         # Model comparison
#         X_selected = X[:, final_features]
#         results = evaluate_models(X_selected, y)

#         st.subheader("🤖 Model Performance")
#         for model, score in results.items():
#             st.write(f"{model}: {score:.4f}")

#         best_model = max(results, key=results.get)
#         st.success(f"🏆 Best Model: {best_model}")

#         # Plot fitness history
#         st.subheader("📈 Fitness Evolution")
#         st.line_chart([float(x) for x in history])

#         # Feature importance
#         st.subheader("📊 Feature Importance")
#         plot_feature_importance(X, y, final_features)


# import sys
# import os

# # 🔥 Add project root to path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# import streamlit as st
# import pandas as pd
# import numpy as np

# from src.ga.genetic_algorithm import GeneticAlgorithm
# from src.preprocessing.feature_filter import filter_features
# from src.models.model_evaluator import evaluate_models
# from src.visualization.plots import plot_feature_importance

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler


# # ===============================
# # 🧠 Preprocessing Function
# # ===============================
# def preprocess_data(df, target_column):

#     # Drop unnecessary columns
#     df = df.drop(columns=["id"], errors="ignore")
#     df = df.drop(columns=[col for col in df.columns if "Unnamed" in col], errors="ignore")

#     # Encode categorical columns
#     for col in df.columns:
#         if df[col].dtype == "object":
#             df[col] = df[col].astype("category").cat.codes

#     # Split features and target
#     X = df.drop(columns=[target_column]).values
#     y = df[target_column].values

#     # Handle missing values
#     imputer = SimpleImputer(strategy="mean")
#     X = imputer.fit_transform(X)

#     # Scale features
#     scaler = StandardScaler()
#     X = scaler.fit_transform(X)

#     return X, y


# # ===============================
# # 🌐 Streamlit UI
# # ===============================
# st.set_page_config(page_title="GA Feature Selection", layout="wide")

# st.title("🧬 Genetic Algorithm Feature Selection System")

# uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])


# if uploaded_file:

#     df = pd.read_csv(uploaded_file)

#     st.subheader("📊 Dataset Preview")
#     st.dataframe(df.head())

#     target_column = st.selectbox("Select Target Column", df.columns)

#     if st.button("🚀 Run Feature Selection"):

#         # ===============================
#         # 🧠 Preprocessing
#         # ===============================
#         X, y = preprocess_data(df, target_column)

#         st.write("📌 Original Shape:", X.shape)

#         # ===============================
#         # 🔍 Filter Selection
#         # ===============================
#         top_k = min(20, X.shape[1])
#         filtered_indices = filter_features(X, y, top_k=top_k)

#         X_filtered = X[:, filtered_indices]

#         st.write("📌 After Filter Shape:", X_filtered.shape)

#         # ===============================
#         # 🧬 Genetic Algorithm
#         # ===============================
#         ga = GeneticAlgorithm(X_filtered, y, population_size=10, generations=5)
#         best_chromosome, best_fitness, history = ga.run()

#         selected_local = np.where(best_chromosome == 1)[0]
#         final_features = filtered_indices[selected_local]

#         # ===============================
#         # 📊 Results
#         # ===============================
#         st.success(f"🏆 Best Fitness: {best_fitness:.4f}")

#         st.write("📌 Selected Feature Indices:", final_features)

#         # 🔥 Number of selected features
#         st.write("🔢 Total Selected Features:", len(final_features))

#         # 🔥 Feature reduction %
#         original_features = X.shape[1]
#         selected_features = len(final_features)

#         reduction = ((original_features - selected_features) / original_features) * 100
#         st.write(f"📉 Feature Reduction: {reduction:.2f}%")

#         # ===============================
#         # 🤖 Model Comparison
#         # ===============================
#         X_selected = X[:, final_features]

#         results = evaluate_models(X_selected, y)
#         # Console (optional)
#         print("Accuracy using selected features:", results)

# # Streamlit display
#         st.subheader("📊 Accuracy using Selected Features")

#         for model, score in results.items():
#             st.write(f"{model}: {score:.4f}")

#         st.subheader("🤖 Model Performance")

#         for model, score in results.items():
#             st.write(f"{model}: {score:.4f}")

#         best_model = max(results, key=results.get)
#         st.success(f"🏆 Best Model: {best_model}")

#         best_model = max(results, key=results.get)
#         best_score = results[best_model]

#         st.success(f"🏆 Best Model: {best_model} ({best_score:.4f})")

#         # ===============================
#         # 📈 Fitness Evolution
#         # ===============================
#         st.subheader("📈 Fitness Evolution")
#         st.line_chart([float(x) for x in history])

#         # ===============================
#         # 📊 Feature Importance
#         # ===============================
#         st.subheader("📊 Feature Importance")

#         fig = plot_feature_importance(X, y, final_features)
#         st.pyplot(fig)


import time

import sys
import os

# 🔥 Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np

from src.ga.genetic_algorithm import GeneticAlgorithm
from src.preprocessing.feature_filter import filter_features
from src.models.model_evaluator import evaluate_models
from src.visualization.plots import plot_feature_importance

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ===============================
# 🧠 Preprocessing Function
# ===============================
def preprocess_data(df, target_column):

    df = df.drop(columns=["id"], errors="ignore")
    df = df.drop(columns=[col for col in df.columns if "Unnamed" in col], errors="ignore")

    # Encode categorical
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype("category").cat.codes

    X = df.drop(columns=[target_column]).values
    y = df[target_column].values

    # Handle missing values
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y


# ===============================
# 🌐 UI
# ===============================
st.set_page_config(page_title="GA Feature Selection", layout="wide")

st.title("🧬 Genetic Algorithm Feature Selection System")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])


if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    target_column = st.selectbox("Select Target Column", df.columns)

    if st.button("🚀 Run Feature Selection"):

        # ===============================
        # 🧠 Preprocessing
        # ===============================
        X, y = preprocess_data(df, target_column)

        st.write("📌 Original Shape:", X.shape)

        # ===============================
        # 🔍 Filter Selection
        # ===============================
        top_k = min(20, X.shape[1])
        filtered_indices = filter_features(X, y, top_k=top_k)

        X_filtered = X[:, filtered_indices]

        st.write("📌 After Filter Shape:", X_filtered.shape)

        # ===============================
        # ⏱️ Baseline Timing (No GA)
        # ===============================
        start_baseline = time.time()

        # Use filtered features directly (no GA)
        X_baseline = X_filtered
        baseline_results = evaluate_models(X_baseline, y)

        end_baseline = time.time()

        baseline_time = end_baseline - start_baseline

       # ===============================
# 🧬 Genetic Algorithm Timing
# ===============================
        start_ga = time.time()

        ga = GeneticAlgorithm(X_filtered, y, population_size=10, generations=5)
        best_chromosome, best_fitness, history = ga.run()

        end_ga = time.time()
        ga_time = end_ga - start_ga

# 🔥 IMPORTANT: Extract selected features (you were missing this)
        selected_local = np.where(best_chromosome == 1)[0]
        final_features = filtered_indices[selected_local]

        # ===============================
        # 📊 Results Summary
        # ===============================
        st.success(f"🏆 Best Fitness: {best_fitness:.4f}")

        st.write("📌 Selected Feature Indices:", final_features)

        # 🔥 Feature Reduction
        original_features = X.shape[1]
        selected_features = len(final_features)

        reduction = ((original_features - selected_features) / original_features) * 100

        st.markdown(f"""
        ### 📉 Feature Reduction Summary
        - Original Features: **{original_features}**
        - Selected Features: **{selected_features}**
        - Reduction: **{reduction:.2f}%**
        """)

        # ===============================
        # 🤖 Model Evaluation
        # ===============================
        X_selected = X[:, final_features]

        results = evaluate_models(X_selected, y)

        # Console print (optional)
        print("Accuracy using selected features:", results)

        st.subheader("📊 Accuracy using Selected Features")

        for model, score in results.items():
            st.write(f"{model}: {score:.4f}")

        # Best model
        best_model = max(results, key=results.get)
        best_score = results[best_model]

        st.success(f"🏆 Best Model: {best_model} ({best_score:.4f})")

        # ===============================
        # 📈 Fitness Evolution
        # ===============================
        st.subheader("📈 Fitness Evolution")

        clean_history = [float(x) for x in history]
        st.line_chart(clean_history)

        # ===============================
        # 📊 Feature Importance
        # ===============================
        st.subheader("📊 Feature Importance")

        fig = plot_feature_importance(X, y, final_features)
        st.pyplot(fig)


        # ===============================
        # ⏱️ Time Comparison
        # ===============================
        st.subheader("⏱️ Time Comparison")

        st.markdown(f"""
        - ⏱️ Without GA (Baseline): **{baseline_time:.2f} sec**
        - ⏱️ With GA: **{ga_time:.2f} sec**
        - ⚡ Overhead of GA: **{(ga_time - baseline_time):.2f} sec**
        """)


        st.write(f"⚡ Speed vs Performance Trade-off: GA adds {(ga_time - baseline_time):.2f}s but reduces features significantly")